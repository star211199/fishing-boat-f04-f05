#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""F04/F05 保守融合门控（零第三方依赖，可直接放进 RK3588 板端工程）。

定位：这是空间方案里 P0「证据参与决策」的第一步落地，不是新模型。
它只做一件事——当第二路证据与模型结论明显矛盾时，把结论降级为 review：

- 绝不把 review/normal 升级成 alarm/mismatch（不会新增误报）；
- 默认 mode="shadow"：只记录 fusion 字段、不改原决策，先在真实数据上
  统计「会被降级多少、降得对不对」，阈值校准后再切 mode="enforce"；
- 所有阈值集中在 FusionConfig，验收时按实船数据调，不要凭经验值上线。

覆盖三处现有缺口：
1. F04 evidence（SSIM/变化面积/边缘消失）此前只展示、不参与决策；
2. F04 屏蔽类只有视觉一路，北斗遥测信号正常时应降级复核；
3. F05 只看 top-1 是否在许可证内，忽略许可证类型的总概率质量
   （如拖网 0.60 / 刺网(许可) 0.35 直接 mismatch，其实模型很犹豫）。
另外提供多参考图概率聚合与带时间窗的时序确认（原 F04Monitor 无时间窗，
相隔很久的帧也能凑满连续确认）。
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence


@dataclass
class FusionConfig:
    # F04：alarm 但画面几乎没变 -> 证据矛盾
    alarm_contradict_ssim: float = 0.97
    alarm_contradict_change: float = 0.01
    alarm_contradict_edge_loss: float = 0.05
    # F04：normal 但画面变化很大 -> 可能漏检，降级复核（不直接报警）
    normal_suspect_change: float = 0.25
    normal_suspect_edge_loss: float = 0.45
    normal_suspect_ssim: float = 0.55
    # F04 屏蔽：遥测信号正常且视觉置信度低于此值 -> review
    shield_telemetry_ok_max_conf: float = 0.75
    # F05：mismatch 但许可证类型概率质量达到此值 -> review
    f05_licensed_mass_review: float = 0.35
    # 多参考图：top-1 一致率低于此值 -> 建议 review
    multi_ref_min_agreement: float = 0.5


def _check_mode(mode: str) -> None:
    if mode not in ("shadow", "enforce"):
        raise ValueError('mode must be "shadow" or "enforce"')


# ---------------------------------------------------------------------------
# F04：证据一致性门控
# ---------------------------------------------------------------------------

def apply_f04_evidence_gate(
    result: Dict[str, Any],
    mode: str = "shadow",
    cfg: Optional[FusionConfig] = None,
    telemetry_signal_ok: Optional[bool] = None,
) -> Dict[str, Any]:
    """对 F04Service.predict_arrays 的结果做证据一致性检查。

    telemetry_signal_ok: 北斗遥测信号是否正常（True/False/None=无遥测）。
    返回新 dict（不修改入参），新增 result["fusion"] 记录判定过程。
    """
    _check_mode(mode)
    cfg = cfg or FusionConfig()
    out = copy.deepcopy(result)
    ev = out.get("evidence") or {}
    status, decision = out.get("status"), out.get("decision")
    reasons: List[str] = []

    ssim = ev.get("ssim")
    change = ev.get("change_area_ratio")
    edge_loss = ev.get("edge_disappearance")
    aligned = bool(ev.get("aligned", False))

    if decision == "alarm" and aligned:
        if (ssim is not None and change is not None and edge_loss is not None
                and ssim >= cfg.alarm_contradict_ssim
                and change <= cfg.alarm_contradict_change
                and edge_loss <= cfg.alarm_contradict_edge_loss):
            reasons.append(
                f"模型判{status}但画面几乎未变"
                f"(ssim={ssim}, change={change}, edge_loss={edge_loss})")
        if (status == "屏蔽" and telemetry_signal_ok is True
                and float(out.get("confidence", 0)) < cfg.shield_telemetry_ok_max_conf):
            reasons.append("模型判屏蔽但北斗遥测信号正常，缺第二路证据")

    if decision == "normal" and aligned:
        suspect = (
            (change is not None and change >= cfg.normal_suspect_change)
            or (edge_loss is not None and edge_loss >= cfg.normal_suspect_edge_loss)
            or (ssim is not None and ssim <= cfg.normal_suspect_ssim)
        )
        if suspect:
            reasons.append(
                f"模型判正常但画面变化显著"
                f"(ssim={ssim}, change={change}, edge_loss={edge_loss})，可能漏检")

    action = "downgrade_to_review" if reasons else "keep"
    out["fusion"] = {
        "mode": mode,
        "action": action,
        "reasons": reasons,
        "original_status": status,
        "original_decision": decision,
        "telemetry_signal_ok": telemetry_signal_ok,
    }
    if reasons and mode == "enforce":
        out["status"] = "review"
        out["status_en"] = "review"
        out["decision"] = "review"
        out["event"] = "F04_REVIEW"
        out["level"] = "low"
    return out


# ---------------------------------------------------------------------------
# F04：多参考图概率聚合
# ---------------------------------------------------------------------------

def aggregate_reference_probs(
    probs_list: Sequence[Dict[str, float]],
    weights: Optional[Sequence[float]] = None,
    cfg: Optional[FusionConfig] = None,
) -> Dict[str, Any]:
    """把同一当前图对多张参考图的 5 类概率加权聚合。

    weights 建议用参考图选择分（ORB 分数+时段/天气加分）归一化前的原始分。
    返回聚合概率、top-1 一致率与是否建议 review；不直接产出告警。
    """
    cfg = cfg or FusionConfig()
    if not probs_list:
        raise ValueError("probs_list 为空")
    w = list(weights) if weights is not None else [1.0] * len(probs_list)
    if len(w) != len(probs_list) or any(x < 0 for x in w) or sum(w) <= 0:
        raise ValueError("weights 必须与 probs_list 等长、非负且总和大于 0")
    total_w = float(sum(w))
    agg: Dict[str, float] = {}
    tops: List[str] = []
    for probs, wi in zip(probs_list, w):
        if not probs:
            raise ValueError("probs_list 中存在空概率 dict")
        tops.append(max(probs, key=probs.get))
        for k, v in probs.items():
            agg[k] = agg.get(k, 0.0) + wi * float(v)
    agg = {k: v / total_w for k, v in agg.items()}
    s = sum(agg.values())
    if s > 0:
        agg = {k: v / s for k, v in agg.items()}
    label = max(agg, key=agg.get)
    agreement = sum(1 for t in tops if t == label) / len(tops)
    ordered = sorted(agg.values(), reverse=True)
    margin = ordered[0] - ordered[1] if len(ordered) > 1 else ordered[0]
    return {
        "probs": {k: round(v, 4) for k, v in agg.items()},
        "label": label,
        "confidence": round(agg[label], 4),
        "margin": round(margin, 4),
        "n_refs": len(probs_list),
        "top1_agreement": round(agreement, 4),
        "suggest_review": agreement < cfg.multi_ref_min_agreement,
    }


# ---------------------------------------------------------------------------
# F05：许可证概率质量门控
# ---------------------------------------------------------------------------

def licensed_probability_mass(probs: Dict[str, float],
                              licensed_types: Iterable[str]) -> float:
    """许可证登记类型在模型概率中的总质量（许可证仍不进模型特征）。"""
    return float(sum(float(probs.get(t, 0.0)) for t in licensed_types))


def apply_f05_licensed_mass_gate(
    prediction: Dict[str, Any],
    decision: Dict[str, Any],
    licensed_types: Iterable[str],
    mode: str = "shadow",
    cfg: Optional[FusionConfig] = None,
) -> Dict[str, Any]:
    """对 evaluate_once 的 decision dict 做概率质量检查。

    mismatch 但许可证类型总概率 >= 阈值，说明模型在「合法/不合法」
    之间明显犹豫，降级 review 交人工/连续窗口确认，而不是直接告警。
    """
    _check_mode(mode)
    cfg = cfg or FusionConfig()
    out = copy.deepcopy(decision)
    probs = prediction.get("probs") or {}
    mass = licensed_probability_mass(probs, licensed_types)
    reasons: List[str] = []
    if out.get("decision") == "mismatch" and mass >= cfg.f05_licensed_mass_review:
        reasons.append(
            f"预测{prediction.get('pred')}不在许可证内，但许可证类型"
            f"总概率={mass:.3f} >= {cfg.f05_licensed_mass_review}，模型犹豫")
    out["fusion"] = {
        "mode": mode,
        "action": "downgrade_to_review" if reasons else "keep",
        "reasons": reasons,
        "licensed_probability_mass": round(mass, 4),
        "original_decision": decision.get("decision"),
    }
    if reasons and mode == "enforce":
        out["decision"] = "review"
        out["level"] = "low"
        out["event"] = "F05_REVIEW"
        out["reason"] = "；".join(reasons)
    return out


# ---------------------------------------------------------------------------
# 时序确认（带时间窗，替代无时间窗的连续计数）
# ---------------------------------------------------------------------------

class TemporalConfirmer:
    """连续 confirm 次同状态、且相邻间隔不超过 max_gap_s 才确认。

    与原 F04Monitor 的区别：帧间隔过久自动重新计数，避免把相隔数小时
    的零星误报凑成一次告警。normal/review/camera_moved 清零。
    """

    def __init__(self, confirm: int = 3, max_gap_s: float = 600.0,
                 cooldown_s: float = 6 * 3600):
        if confirm < 1 or max_gap_s <= 0:
            raise ValueError("confirm>=1 且 max_gap_s>0")
        self.confirm = confirm
        self.max_gap_s = max_gap_s
        self.cooldown_s = cooldown_s
        self._state: Dict[str, dict] = {}

    def update(self, key: str, status: str,
               now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        now = time.time() if now is None else now
        st = self._state.setdefault(
            key, {"status": None, "count": 0, "last_ts": None, "last_alarm": {}})
        if status in ("正常", "normal", "review", "camera_moved"):
            st["status"], st["count"], st["last_ts"] = status, 0, now
            return None
        gap_ok = st["last_ts"] is not None and (now - st["last_ts"]) <= self.max_gap_s
        if st["status"] == status and gap_ok:
            st["count"] += 1
        else:
            st["status"], st["count"] = status, 1
        st["last_ts"] = now
        if st["count"] < self.confirm:
            return None
        if now - st["last_alarm"].get(status, -math.inf) < self.cooldown_s:
            return None
        st["last_alarm"][status] = now
        return {"key": key, "status": status, "count": st["count"], "ts": now}
