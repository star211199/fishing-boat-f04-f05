#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""F05 / L01 捕捞许可证比对规则层。

输入：
  - 轨迹模型输出：作业类型（拖网/围网/刺网）+ 三类概率 + 轨迹窗口信息
  - 许可证：作业类型集合（最多 2 类）、有效期、船号、区域、最小网目等

输出：
  - normal / review / mismatch / invalid 四类决策
  - 事件级别 low / medium / high，含证据字段，可直接进告警/存证

规则依据（渔船 257 号 / 电子捕捞许可证）：
  - 许可证最多登记 2 种作业类型；
  - 拖网、张网不得与其它作业类型互换或兼作；
  - 其它作业类型也不得随意切换为拖网/张网；
  - 许可证过期、船号不符、类型超限 → 许可证本身无效，先出许可证告警。

设计原则：
  - 许可证只做“比对”，绝不进入轨迹模型特征；
  - 置信度低 / 轨迹太短 → review，不直接告警；
  - 连续 N 个窗口一致才升级为业务告警（LicenseRuleEngine）；
  - 同类事件 cooldown 去重，避免刷屏。
"""
from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

# 电子捕捞许可证的 12 类作业类型
LICENSE_TYPES: Tuple[str, ...] = (
    "刺网", "围网", "拖网", "张网", "钓具", "耙刺",
    "陷阱", "笼壶", "地拉网", "敷网", "抄网", "掩罩",
)
HIGH_RISK_TYPES: Tuple[str, ...] = ("拖网", "张网")

# 常见别名/口语写法 -> 标准类型
TYPE_ALIASES: Dict[str, str] = {
    "流刺网": "刺网", "刺网类": "刺网", "刺网作业": "刺网",
    "围网类": "围网", "围网作业": "围网",
    "拖网类": "拖网", "拖网作业": "拖网",
    "定置网": "张网", "张网作业": "张网", "樯张网": "张网",
    "延绳钓": "钓具", "钓具作业": "钓具", "杆钓": "钓具",
    "笼壶类": "笼壶", "陷阱类": "陷阱", "耙刺类": "耙刺",
    "地拉网作业": "地拉网", "敷网作业": "敷网",
    "抄网作业": "抄网", "掩罩作业": "掩罩",
}

EVENT_LICENSE_INVALID = "F05_LICENSE_INVALID"
EVENT_LICENSE_EXPIRED = "F05_LICENSE_EXPIRED"
EVENT_LICENSE_VESSEL = "F05_LICENSE_VESSEL_MISMATCH"
EVENT_REVIEW = "F05_REVIEW"
EVENT_MISMATCH = "F05_GEAR_MISMATCH"
EVENT_MISMATCH_HIGH = "F05_GEAR_MISMATCH_HIGH"


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class RuleConfig:
    min_conf: float = 0.50          # 最高类概率低于此值 -> review
    min_margin: float = 0.10        # top1-top2 低于此值 -> review
    min_points: int = 20            # 轨迹点太少 -> review
    min_duration_h: float = 6.0     # 轨迹窗口太短 -> review
    confirm_windows: int = 3        # 连续 N 个窗口一致才告警
    cooldown_sec: float = 6 * 3600  # 同类事件冷却
    max_license_types: int = 2      # 许可证最多 2 类
    require_dates: bool = True      # 许可证必须有有效期
    high_risk_types: Tuple[str, ...] = HIGH_RISK_TYPES
    version: str = "F05-L01-v0.2"

    @classmethod
    def from_json(cls, path: str | Path | None) -> "RuleConfig":
        if not path:
            return cls()
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs = {k: v for k, v in data.items() if k in known and k != "high_risk_types"}
        if "high_risk_types" in data:
            kwargs["high_risk_types"] = tuple(data["high_risk_types"])
        return cls(**kwargs)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class License:
    license_id: str = ""
    vessel_id: str = ""
    types: List[str] = field(default_factory=list)
    valid_from: str = ""
    valid_to: str = ""
    area: str = ""
    min_mesh_mm: Optional[float] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "License":
        types = data.get("types", data.get("作业类型", data.get("licensed_types", [])))
        if isinstance(types, str):
            types = parse_types(types)
        return cls(
            license_id=str(data.get("license_id", data.get("id", "")) or ""),
            vessel_id=str(data.get("vessel_id", data.get("船号", data.get("ship", ""))) or ""),
            types=list(types or []),
            valid_from=str(data.get("valid_from", data.get("开始日期", "")) or ""),
            valid_to=str(data.get("valid_to", data.get("结束日期", data.get("到期日期", ""))) or ""),
            area=str(data.get("area", data.get("作业区域", "")) or ""),
            min_mesh_mm=_to_float(data.get("min_mesh_mm", data.get("最小网目", None))),
            raw=dict(data),
        )

    def to_dict(self) -> dict:
        return {
            "license_id": self.license_id,
            "vessel_id": self.vessel_id,
            "types": list(self.types),
            "types_normalized": normalize_types(self.types)[0],
            "valid_from": self.valid_from,
            "valid_to": self.valid_to,
            "area": self.area,
            "min_mesh_mm": self.min_mesh_mm,
        }


@dataclass
class Prediction:
    ship: str
    pred: str
    probs: Dict[str, float]
    confidence: float
    margin: float
    n_points: int
    duration_h: float
    window_start: str = ""
    window_end: str = ""
    model_version: str = ""

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Prediction":
        probs = {str(k): float(v) for k, v in (data.get("probs") or data.get("probabilities") or {}).items()}
        pred = str(data.get("pred", data.get("type", data.get("pred_type", ""))))
        if not probs and pred:
            probs = {pred: 1.0}
        if not pred and probs:
            pred = max(probs, key=lambda k: probs[k])
        ordered = sorted(probs.values(), reverse=True)
        confidence = float(data.get("confidence", ordered[0] if ordered else 0.0))
        margin = float(data.get("margin", (ordered[0] - ordered[1]) if len(ordered) > 1 else 1.0))
        return cls(
            ship=str(data.get("ship", data.get("vessel_id", "")) or ""),
            pred=pred,
            probs=probs,
            confidence=confidence,
            margin=margin,
            n_points=int(data.get("n_points", data.get("points", 0)) or 0),
            duration_h=float(data.get("duration_h", data.get("duration_hours", 0.0)) or 0.0),
            window_start=str(data.get("window_start", "") or ""),
            window_end=str(data.get("window_end", "") or ""),
            model_version=str(data.get("model_version", "") or ""),
        )

    def to_dict(self) -> dict:
        return {
            "ship": self.ship,
            "pred": self.pred,
            "probs": {k: round(float(v), 4) for k, v in self.probs.items()},
            "confidence": round(float(self.confidence), 4),
            "margin": round(float(self.margin), 4),
            "n_points": int(self.n_points),
            "duration_h": round(float(self.duration_h), 2),
            "window_start": self.window_start,
            "window_end": self.window_end,
            "model_version": self.model_version,
        }


@dataclass
class Decision:
    decision: str                 # normal / review / mismatch / invalid
    level: str                    # none / low / medium / high
    event: Optional[str]
    reason: str
    prediction: Dict[str, Any]
    license: Dict[str, Any]
    rule_version: str

    def to_dict(self) -> dict:
        return {
            "decision": self.decision,
            "level": self.level,
            "event": self.event,
            "reason": self.reason,
            "prediction": self.prediction,
            "license": self.license,
            "rule_version": self.rule_version,
        }


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def parse_types(raw: str | Iterable[str]) -> List[str]:
    if isinstance(raw, str):
        raw = re.split(r"[、,，/;；|\s]+", raw)
    return [str(x).strip() for x in raw if str(x).strip()]


def normalize_type(value: str) -> str:
    value = str(value).strip()
    return TYPE_ALIASES.get(value, value)


def normalize_types(types: str | Iterable[str]) -> Tuple[List[str], List[str]]:
    """返回 (标准类型去重列表, 未识别类型列表)。"""
    out: List[str] = []
    unknown: List[str] = []
    for t in parse_types(types):
        nt = normalize_type(t)
        if nt and nt not in out:
            out.append(nt)
        if nt and nt not in LICENSE_TYPES and nt not in unknown:
            unknown.append(nt)
    return out, unknown


def _to_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_date(value: str) -> Optional[date]:
    if not value:
        return None
    text = str(value).strip()[:10]
    try:
        return datetime.fromisoformat(text).date()
    except ValueError:
        return None


def _now_date(now: Optional[datetime | date]) -> date:
    if now is None:
        return datetime.now(timezone.utc).date()
    return now.date() if isinstance(now, datetime) else now


def validate_license(lic: License, cfg: RuleConfig, now: Optional[datetime | date] = None) -> Tuple[bool, str, str]:
    """返回 (是否有效, 原因, 级别)。级别 medium/high。"""
    if not lic.license_id:
        return False, "许可证缺少编号", "medium"
    types, unknown = normalize_types(lic.types)
    if not types:
        return False, "许可证未填写作类型", "high"
    if unknown:
        return False, f"许可证含未识别作业类型: {unknown}", "medium"
    if len(types) > cfg.max_license_types:
        return False, f"许可证作业类型超过 {cfg.max_license_types} 类", "high"
    if len(types) > 1 and any(t in cfg.high_risk_types for t in types):
        return False, "拖网/张网不得与其它作业类型兼作", "high"

    if cfg.require_dates:
        if not lic.valid_from or not lic.valid_to:
            return False, "许可证缺少有效期", "medium"
        start, end = _parse_date(lic.valid_from), _parse_date(lic.valid_to)
        if start is None or end is None:
            return False, "许可证有效期格式错误", "medium"
        today = _now_date(now)
        if today < start:
            return False, f"许可证尚未生效（{start} 起）", "high"
        if today > end:
            return False, f"许可证已过期（{end} 止）", "high"
        if start > end:
            return False, "许可证有效期起止颠倒", "high"
    return True, "", "none"


def vessel_mismatch(lic: License, pred: Prediction) -> bool:
    return bool(lic.vessel_id) and bool(pred.ship) and str(lic.vessel_id) != str(pred.ship)


def evaluate_once(
    pred: Prediction | Dict[str, Any],
    lic: License | Dict[str, Any],
    cfg: Optional[RuleConfig] = None,
    now: Optional[datetime | date] = None,
) -> Decision:
    """单窗口评估；不做连续确认，适合离线/单次查询。"""
    cfg = cfg or RuleConfig()
    pred = pred if isinstance(pred, Prediction) else Prediction.from_dict(pred)
    lic = lic if isinstance(lic, License) else License.from_dict(lic)
    lic_dict = lic.to_dict()

    ok, reason, level = validate_license(lic, cfg, now)
    if not ok:
        event = EVENT_LICENSE_EXPIRED if ("过期" in reason or "尚未生效" in reason) else EVENT_LICENSE_INVALID
        return Decision("invalid", level, event, reason, pred.to_dict(), lic_dict, cfg.version)

    if vessel_mismatch(lic, pred):
        return Decision(
            "invalid", "high", EVENT_LICENSE_VESSEL,
            f"船号不符：许可证 {lic.vessel_id} / 轨迹 {pred.ship}",
            pred.to_dict(), lic_dict, cfg.version,
        )

    if pred.n_points < cfg.min_points or pred.duration_h < cfg.min_duration_h:
        return Decision(
            "review", "low", EVENT_REVIEW,
            f"轨迹证据不足：{pred.n_points} 点 / {pred.duration_h:.1f} h"
            f"（要求 ≥{cfg.min_points} 点、≥{cfg.min_duration_h:.1f} h）",
            pred.to_dict(), lic_dict, cfg.version,
        )

    if pred.confidence < cfg.min_conf or pred.margin < cfg.min_margin:
        return Decision(
            "review", "low", EVENT_REVIEW,
            f"模型置信度不足：conf={pred.confidence:.3f}, margin={pred.margin:.3f}"
            f"（要求 ≥{cfg.min_conf:.2f} / ≥{cfg.min_margin:.2f}）",
            pred.to_dict(), lic_dict, cfg.version,
        )

    types, _ = normalize_types(lic.types)
    if pred.pred in types:
        return Decision(
            "normal", "none", None,
            f"预测 {pred.pred} 与许可证作业类型 {types} 一致",
            pred.to_dict(), lic_dict, cfg.version,
        )

    high = pred.pred in cfg.high_risk_types or any(t in cfg.high_risk_types for t in types)
    level = "high" if high else "medium"
    event = EVENT_MISMATCH_HIGH if high else EVENT_MISMATCH
    suffix = "；拖网/张网属不可互换类型" if high else ""
    return Decision(
        "mismatch", level, event,
        f"预测 {pred.pred} 不在许可证作业类型 {types} 内{suffix}",
        pred.to_dict(), lic_dict, cfg.version,
    )


class LicenseRuleEngine:
    """流式规则：连续 confirm_windows 个递进窗口一致才出告警，同类事件冷却去重。

    window_end 必须为 ISO 时间；忽略重复/乱序窗口，无效时间中断确认。
    无时区的历史轨迹按 UTC 排序；新接入应明确提供时区。
    """

    def __init__(self, cfg: Optional[RuleConfig] = None) -> None:
        self.cfg = cfg or RuleConfig()
        self._hist: Dict[str, Deque[str]] = defaultdict(
            lambda: deque(maxlen=self.cfg.confirm_windows)
        )
        self._last_emit: Dict[str, float] = {}
        self._last_window_end: Dict[str, float] = {}
        self._counts: Dict[str, int] = defaultdict(int)
        self._suppressed: Dict[str, int] = defaultdict(int)

    def reset(self, vessel_id: str | None = None) -> None:
        if vessel_id is None:
            self._hist.clear()
            self._last_emit.clear()
            self._last_window_end.clear()
            self._counts.clear()
            self._suppressed.clear()
        else:
            self._hist.pop(str(vessel_id), None)
            self._last_window_end.pop(str(vessel_id), None)
            for key in [k for k in self._last_emit if k.startswith(f"{vessel_id}|")]:
                self._last_emit.pop(key, None)

    def update(
        self,
        pred: Prediction | Dict[str, Any],
        lic: License | Dict[str, Any],
        now: Optional[datetime] = None,
    ) -> List[dict]:
        pred = pred if isinstance(pred, Prediction) else Prediction.from_dict(pred)
        lic = lic if isinstance(lic, License) else License.from_dict(lic)
        now = now or datetime.now(timezone.utc)
        t = now.timestamp()
        d = evaluate_once(pred, lic, self.cfg, now)

        # 许可证本身无效：立即告警，不要求连续窗口
        if d.decision == "invalid":
            self._hist[str(pred.ship)].clear()
            ev = self._emit(d, pred, t)
            return [ev] if ev else []

        # Count advancing evidence windows, not API calls or replayed uploads.
        vessel = str(pred.ship)
        try:
            window_end = datetime.fromisoformat(pred.window_end)
            if window_end.tzinfo is None:
                window_end = window_end.replace(tzinfo=timezone.utc)
            end = window_end.timestamp()
        except (ValueError, OverflowError):
            self._hist[vessel].clear()
            return []
        if end <= self._last_window_end.get(vessel, float("-inf")):
            return []
        self._last_window_end[vessel] = end

        if d.decision == "normal":
            self._hist[str(pred.ship)].clear()
            return []

        if d.decision == "review":
            # Uncertain/short evidence breaks a consecutive mismatch sequence.
            self._hist[str(pred.ship)].clear()
            return []

        # mismatch：连续窗口一致才升级
        hist = self._hist[str(pred.ship)]
        hist.append(pred.pred)
        if len(hist) < self.cfg.confirm_windows:
            return []
        if len(set(hist)) != 1:
            return []

        ev = self._emit(d, pred, t)
        return [ev] if ev else []

    def _emit(self, d: Decision, pred: Prediction, t: float) -> Optional[dict]:
        key = f"{pred.ship}|{d.event}"
        if t - self._last_emit.get(key, -1e18) < self.cfg.cooldown_sec:
            self._suppressed[key] += 1
            return None
        self._last_emit[key] = t
        self._counts[str(d.event)] += 1
        event = d.to_dict()
        event.update({
            "event": d.event,
            "vessel_id": pred.ship,
            "time": datetime.fromtimestamp(t, timezone.utc).isoformat(),
            "dedup_key": key,
            "evidence": {
                "n_points": pred.n_points,
                "duration_h": pred.duration_h,
                "window_start": pred.window_start,
                "window_end": pred.window_end,
                "model_version": pred.model_version,
                "confirm_windows": self.cfg.confirm_windows,
            },
        })
        return event

    def stats(self) -> dict:
        return {
            "rule_version": self.cfg.version,
            "emitted": dict(self._counts),
            "suppressed": dict(self._suppressed),
            "tracked_vessels": len(self._hist),
        }


if __name__ == "__main__":
    # 便于手工试跑：python f05_license_rules.py
    demo_pred = Prediction(
        ship="6070", pred="围网",
        probs={"拖网": 0.10, "围网": 0.80, "刺网": 0.10},
        confidence=0.80, margin=0.70,
        n_points=400, duration_h=66.0,
        window_start="2026-12-01T00:00:00", window_end="2026-12-03T18:00:00",
        model_version="f05_beidou_7k_v0",
    )
    demo_lic = License(
        license_id="LIC-2026-001", vessel_id="6070", types=["刺网"],
        valid_from="2026-01-01", valid_to="2026-12-31",
    )
    print(json.dumps(evaluate_once(demo_pred, demo_lic, now=datetime(2026, 12, 8)).to_dict(),
                     ensure_ascii=False, indent=2))
