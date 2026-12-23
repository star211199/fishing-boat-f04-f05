#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""融合门控自测：python3 test_f04_f05_fusion_gate.py（零依赖）"""
from f04_f05_fusion_gate import (
    TemporalConfirmer,
    aggregate_reference_probs,
    apply_f04_evidence_gate,
    apply_f05_licensed_mass_gate,
)


def f04(status, decision, ssim, change, edge, conf=0.9):
    return {
        "status": status, "status_en": status, "decision": decision,
        "confidence": conf, "event": "X", "level": "high",
        "evidence": {"ssim": ssim, "change_area_ratio": change,
                     "edge_disappearance": edge, "aligned": True},
    }


def main():
    n = 0

    # 1. alarm 与证据矛盾：shadow 只记录不改判，enforce 降 review
    r = f04("拆卸", "alarm", ssim=0.99, change=0.002, edge=0.01)
    s = apply_f04_evidence_gate(r, mode="shadow")
    assert s["decision"] == "alarm" and s["fusion"]["action"] == "downgrade_to_review"; n += 1
    e = apply_f04_evidence_gate(r, mode="enforce")
    assert e["decision"] == "review" and e["event"] == "F04_REVIEW"; n += 1
    assert r["decision"] == "alarm"  # 入参不被修改
    n += 1

    # 2. alarm 且证据一致：保持
    r = f04("拆卸", "alarm", ssim=0.42, change=0.38, edge=0.71)
    assert apply_f04_evidence_gate(r, mode="enforce")["decision"] == "alarm"; n += 1

    # 3. normal 但变化显著：降 review，绝不直接变 alarm
    r = f04("正常", "normal", ssim=0.50, change=0.31, edge=0.20)
    e = apply_f04_evidence_gate(r, mode="enforce")
    assert e["decision"] == "review"; n += 1

    # 4. normal 且画面稳定：保持
    r = f04("正常", "normal", ssim=0.93, change=0.03, edge=0.08)
    assert apply_f04_evidence_gate(r, mode="enforce")["decision"] == "normal"; n += 1

    # 5. 屏蔽 + 遥测正常 + 中等置信度 -> review；遥测异常/无遥测不降级
    r = f04("屏蔽", "alarm", ssim=0.60, change=0.20, edge=0.30, conf=0.62)
    assert apply_f04_evidence_gate(r, "enforce", telemetry_signal_ok=True)["decision"] == "review"; n += 1
    assert apply_f04_evidence_gate(r, "enforce", telemetry_signal_ok=False)["decision"] == "alarm"; n += 1
    assert apply_f04_evidence_gate(r, "enforce", telemetry_signal_ok=None)["decision"] == "alarm"; n += 1

    # 6. 未配准时不凭证据降级（证据本身不可信）
    r = f04("拆卸", "alarm", ssim=0.99, change=0.0, edge=0.0)
    r["evidence"]["aligned"] = False
    assert apply_f04_evidence_gate(r, "enforce")["decision"] == "alarm"; n += 1

    # 7. 多参考图聚合：加权、一致率、建议 review
    agg = aggregate_reference_probs(
        [{"正常": 0.8, "遮挡": 0.2}, {"正常": 0.7, "遮挡": 0.3},
         {"遮挡": 0.6, "正常": 0.4}],
        weights=[100, 80, 20])
    assert agg["label"] == "正常" and agg["suggest_review"] is False; n += 1
    agg2 = aggregate_reference_probs(
        [{"正常": 0.51, "拆卸": 0.49}, {"拆卸": 0.52, "正常": 0.48}])
    assert agg2["suggest_review"] is False or agg2["top1_agreement"] == 0.5; n += 1

    # 8. F05：mismatch 但许可证概率质量高 -> review；质量低保持 mismatch
    pred = {"pred": "拖网", "probs": {"拖网": 0.60, "刺网": 0.35, "围网": 0.05}}
    dec = {"decision": "mismatch", "level": "high", "event": "F05_GEAR_MISMATCH_HIGH"}
    e = apply_f05_licensed_mass_gate(pred, dec, ["刺网"], mode="enforce")
    assert e["decision"] == "review" and e["fusion"]["licensed_probability_mass"] == 0.35; n += 1
    pred2 = {"pred": "拖网", "probs": {"拖网": 0.88, "刺网": 0.07, "围网": 0.05}}
    assert apply_f05_licensed_mass_gate(pred2, dec, ["刺网"], "enforce")["decision"] == "mismatch"; n += 1
    # shadow 不改判；normal 永不被本门控动
    assert apply_f05_licensed_mass_gate(pred, dec, ["刺网"], "shadow")["decision"] == "mismatch"; n += 1
    normal = {"decision": "normal", "level": "none", "event": None}
    assert apply_f05_licensed_mass_gate(pred, normal, ["刺网"], "enforce")["decision"] == "normal"; n += 1

    # 9. 时序确认：时间窗内 3 次确认；间隔过久重新计数；冷却去重
    tc = TemporalConfirmer(confirm=3, max_gap_s=600, cooldown_s=3600)
    assert tc.update("cam1", "遮挡", now=0) is None
    assert tc.update("cam1", "遮挡", now=300) is None
    assert tc.update("cam1", "遮挡", now=600) is not None; n += 1
    assert tc.update("cam1", "遮挡", now=900) is None  # 冷却内
    n += 1
    tc2 = TemporalConfirmer(confirm=3, max_gap_s=600)
    tc2.update("cam1", "拆卸", now=0)
    tc2.update("cam1", "拆卸", now=300)
    assert tc2.update("cam1", "拆卸", now=5000) is None  # 间隔过久，重新计数
    n += 1
    tc2.update("cam1", "正常", now=5100)  # normal 清零
    assert tc2.update("cam1", "拆卸", now=5200) is None; n += 1

    print(f"OK: {n} checks passed")


if __name__ == "__main__":
    main()
