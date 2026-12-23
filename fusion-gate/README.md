# F04/F05 保守融合门控（P0 第一步）

把空间方案里「证据参与决策」落成可直接套用的代码。零第三方依赖，板端可跑。

## 它解决什么

| 缺口 | 现状 | 门控后 |
|---|---|---|
| F04 证据只展示 | SSIM/变化面积/边缘消失算了但不参与决策 | 模型判 alarm 但画面几乎未变 → review；判正常但变化显著 → review |
| F04 屏蔽单证据 | 只有视觉一路 | 遥测信号正常且置信度中等 → review，等第二路证据 |
| F05 只看 top-1 | 拖网 0.60 / 刺网(许可) 0.35 直接 mismatch | 许可证类型总概率 ≥0.35 → review |
| F04 时序确认无时间窗 | 相隔数小时的帧也能凑满 3 次 | `TemporalConfirmer` 间隔超窗重新计数 |

**安全边界**：只降级到 review，绝不升级出新告警；默认 `shadow` 模式只记录
`fusion` 字段不改判。先在真实数据上统计降级量与对错、校准阈值，再切 `enforce`。
阈值是保守起始值，**未经实船数据验证，不要直接 enforce 上线**。

## 接入方式

F04（`f04_infer.py` 的 `predict_arrays` 返回前，或平台拿到 result 后）：

```python
from f04_f05_fusion_gate import apply_f04_evidence_gate
result = apply_f04_evidence_gate(result, mode="shadow",
                                 telemetry_signal_ok=beidou_signal_ok)  # 无遥测传 None
```

F05（`f05_inference.py` 的 `_evaluate` 里，`evaluate_once` 之后）：

```python
from f04_f05_fusion_gate import apply_f05_licensed_mass_gate
decision_dict = apply_f05_licensed_mass_gate(
    pred, decision.to_dict(), lic.types, mode="shadow")
```

多参考图（对 top-k 参考图各跑一遍后聚合，权重用参考图选择分）：

```python
from f04_f05_fusion_gate import aggregate_reference_probs
agg = aggregate_reference_probs([r["probs"] for r in results], weights=scores)
# agg["suggest_review"] 为 True 时整帧进 review
```

## 自测

```bash
python3 test_f04_f05_fusion_gate.py   # 20 项检查，零依赖
```

## 下一步（需要数据，不是代码问题）

1. shadow 模式跑真实帧/轨迹，统计 fusion 降级的命中与误降，校准 `FusionConfig`；
2. 积累带标签的实船样本后，把手调阈值换成逻辑回归/GBDT 二次融合；
3. F04 终端检测（YOLO 框）与 F05 甲板视频证据是另外两路独立算法，见空间方案。
