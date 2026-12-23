# F04 / F05 模型算法交付与 RK3588 部署说明

版本：`v1.0`（2026-12-21）  
适用平台：RK3588（aarch64 Linux），Python 3.8+  
交付范围：F04、F05 的模型文件、推理代码、规则配置、演示数据及本说明；不包含平台、前端、训练代码。演示数据仅用于联调与功能验收，不代表实船准确率。

---

## 1. 交付内容

```text
F04_F05_RK3588_v1.0_20261221/
├── README_RK3588_部署与集成.md      # 本文档
├── manifest.json                   # 文件清单与 SHA-256
├── requirements.txt
├── f04/
│   ├── f04_infer.py                # 独立推理接口：RKNN 优先，ONNX 回退
│   ├── f04_alignment.py            # ORB 配准 + ROI 裁剪（与训练/转换一致）
│   ├── f04_model_meta.json         # 类别、输入格式、阈值、版本
│   └── model/
│       ├── f04_hybrid_rk3588_fp16.rknn       # 【RK3588 使用】FP16 RKNN
│       └── model_f04_combined_448x224.onnx   # 单输入组合 ONNX，供 x86/无 NPU 时回退
├── f05/
    ├── f05_inference.py            # F05Service / F05Predictor / CLI
    ├── f05_features.py             # 128 维轨迹特征（与训练逐列对齐）
    ├── f05_license_rules.py        # L01 许可证比对规则 + 流式确认/冷却
    ├── config/f05_license_rules.json
    └── model/
        ├── model_best.txt          # 【推理使用】LightGBM 原生模型
        └── model_meta.json         # 128 个特征名、类别顺序、版本、指标
└── demo/                           # 演示/联调数据（详见 1.1）
    ├── f04/images/                 # 45 张 AI 生成图（9 环境 × 5 类）
    ├── f04/pairs.csv               # 45 组 reference/current/expected_label
    └── f05/
        ├── tracks/                 # 6 条渔船演示轨迹 CSV
        └── licenses/               # 与 6 条演示轨迹匹配的许可证 JSON
```

模型版本：

| 任务 | 模型 | 运行位置 | 版本 |
|---|---|---|---|
| F04 北斗终端参考图比对 | Hybrid MobileNetV3-Small 图像对分类 + ORB 配准 + 规则 | RK3588 NPU（RKNN FP16） | `f04_hybrid_v0` |
| F05 渔船作业类型 + 许可证比对 | LightGBM 三分类 + 规则引擎 | RK3588 CPU | `f05_beidou_7k_v0` / 规则 `F05-L01-v0.2` |

### 1.1 演示数据（`demo/`）

**F04：45 组参考图/当前图（`demo/f04/`）**

- `images/`：45 张 AI 生成图（9 个环境 × 正常/拆卸/损毁/遮挡/屏蔽 5 类，1330×1773 PNG）。来源为方案验证数据，**不是实船摄像头画面**。
- `pairs.csv`：45 行，列为 `env,reference,current,expected_label`；`reference` 为该环境的 `正常{env}.png`，`current` 为同环境 5 个状态的图，`expected_label` 为文件名标注的真实类别。
- 单组运行示例：

```bash
python3 f04/f04_infer.py --backend rknn \
  --reference demo/f04/images/正常1.png \
  --current   demo/f04/images/拆卸1.png
```

- 在 x86 ONNX 后端跑完整 45 组的结果：正常 9 / 告警 34 / 复核 2（`拆卸7`、`损毁7` 因置信度低于阈值进入 review，类别 argmax 仍正确；这是规则设计行为）。RK3588 上请以实际板端输出为准。
- 可用下面脚本一次跑完 45 组（板端把 `backend` 改为 `rknn`）：

```python
import csv, sys
sys.path.insert(0, "f04")
from f04_infer import F04Service
svc = F04Service(backend="onnx")          # RK3588 改 "rknn"
rows = list(csv.DictReader(open("demo/f04/pairs.csv", encoding="utf-8-sig")))
for r in rows:
    res = svc.compare_paths(f"demo/f04/images/{r['reference']}",
                            f"demo/f04/images/{r['current']}")
    print(r["current"], r["expected_label"], res["status"], res["decision"], res["confidence"])
```

**F05：6 条渔船演示轨迹（`demo/f05/`）**

- `tracks/`：6 条原始轨迹整理成 `渔船ID,lat,lon,速度,方向,time`，时间在 2019-12 前后；`licenses/`：与每条轨迹匹配的许可证（有效期 2017-01-01 ~ 2022-12-31）。
- 6 条轨迹 + 正确许可证在本地 x86 的预期结果（单次模式，`--now 2020-11-08`）：全部 `normal`：

| 轨迹文件 | 预测 | 置信度 | 许可证文件（同名前缀） |
|---|---|---:|---|
| `demo_01_拖网_18508.csv` | 拖网 | 0.9565 | `demo_01_拖网.json` |
| `demo_02_拖网_18396.csv` | 拖网 | 0.9334 | `demo_02_拖网.json` |
| `demo_03_围网_18608.csv` | 围网 | 0.9923 | `demo_03_围网.json` |
| `demo_04_围网_18428.csv` | 围网 | 0.9874 | `demo_04_围网.json` |
| `demo_05_刺网_18430.csv` | 刺网 | 0.8032 | `demo_05_刺网.json` |
| `demo_06_刺网_18421.csv` | 刺网 | 0.7757 | `demo_06_刺网.json` |

```bash
python3 f05/f05_inference.py \
  --track-csv demo/f05/tracks/demo_05_刺网_18430.csv \
  --license-json demo/f05/licenses/demo_05_刺网.json --now 2020-11-08
# 期望：prediction.pred=刺网，decision.decision=normal
# 换成不匹配的许可证（例如 licenses/demo_01_拖网.json）应得到 F05_GEAR_MISMATCH_HIGH
```

- 演示 CSV 的船号已统一为 `1`，与演示许可证 `vessel_id=1` 对齐；接自己的数据时请按 4.4 节要求自行提供船号与有效期。

---

## 2. RK3588 环境准备

系统依赖：`python3`、`numpy`、`opencv-python-headless`、`lightgbm`、`pandas`、`scipy`。  
板端预装好 Rockchip 的 `rknnlite`（来自与板端 `librknnrt.so` 版本匹配的 RKNN Toolkit2 Lite 包，不在 PyPI）；F04 的非 NPU 回退需要 `onnxruntime`。

```bash
pip3 install -r requirements.txt
# rknnlite 按 Rockchip 官方 RKNN Toolkit2 Lite 安装，确保与板端 librknnrt.so 版本一致
python3 -c "from rknnlite.api import RKNNLite; print('rknnlite ok')"
```

说明：

- F04 在 RK3588 上使用 `f04/model/f04_hybrid_rk3588_fp16.rknn`，只依赖 `rknnlite` 和 OpenCV；`onnxruntime` 仅作回退。
- F05 **只在 CPU 上运行**，不经过 NPU。不需要 `scikit-learn`/`joblib`（`model_best.txt` + `model_meta.json` 为默认加载方式）。
- 如果板端 Python 版本较旧，请保证 `numpy>=1.24`、`lightgbm>=4.0`；`pandas`/`scipy` 版本可按系统实际调整。

---

## 3. F04：参考图比对

### 3.1 功能与输入输出

- 输入：一张**正常参考图** + 一张**当前帧**（同一摄像头、同一机位、同一 ROI），BGR 图像；支持文件路径或 `numpy.ndarray`（OpenCV 格式）。
- 内部流程（调用方无需重复实现）：
  1. ORB + RANSAC 把当前图对齐到参考图；匹配不足则标记 `aligned=false`；
  2. 固定 ROI `(0.15, 0.03, 0.85, 0.98)` 裁剪并缩放到 256×256；
  3. 模型输入 224×224 的参考 ROI + 当前 ROI；输出 `正常/拆卸/损毁/遮挡/屏蔽` 5 类概率；
  4. 规则层输出 `normal / review / alarm`，并给出 SSIM、变化面积、边缘消失等证据。
- 参考图是**运行时数据**，可以随时新增/替换，不需要重训模型。

### 3.2 命令行自检

```bash
cd F04_F05_RK3588_v1.0_20261221

# RK3588 板端（指定 RKNN）
python3 f04/f04_infer.py --backend rknn \
  --reference /path/to/正常参考图.png \
  --current   /path/to/当前图.png

# x86 或无 NPU 环境验证（ONNX 回退）
python3 f04/f04_infer.py --backend onnx \
  --reference /path/to/正常参考图.png --current /path/to/当前图.png
```

输出的 JSON 包含：`status`、`decision`（`normal/review/alarm`）、`event`、`level`、`confidence`、`margin`、`probs`、`evidence`、`backend`。  
`--backend auto`（默认）：能加载 RKNN 就用 RKNN，否则回退 ONNX；实际使用哪个后端以输出 `backend` 字段为准。

### 3.3 Python 集成（推荐）

```python
import sys, time
sys.path.insert(0, "f04")          # 指向交付包的 f04 目录
from f04_infer import F04Service, ReferenceBank, F04Monitor

svc = F04Service(backend="rknn")   # x86 上可改成 "onnx" 或 "auto"
bank = ReferenceBank("data/f04_bank.json")   # 不存在的目录会自动创建
mon = F04Monitor(confirm=3, cooldown_s=6 * 3600)

# 1) 初始化：把正常画面加入动态参考库（可带时间/天气，便于选图）
bank.add("/path/normal_morning_sunny.png", {"time": "morning", "weather": "sunny"})
bank.add("/path/normal_night_rain.png", {"time": "night", "weather": "rain"})

# 2) 每帧调用：自动选最接近的正常参考图
entry = bank.select("/path/current_frame.jpg", {"time": "morning", "weather": "sunny"})
result = svc.compare_paths(entry["path"], "/path/current_frame.jpg", meta={"time": "morning"})

# 3) 按 camera_id 做连续确认 + 冷却；返回 None 或告警事件
event = mon.update("camera_01", result, now=time.time())
if event:
    print(event)   # {"event": ..., "level": ..., "status": ..., "camera_id": ..., "count": ..., "ts": ...}
```

接入已有视频流时，直接把 OpenCV 帧（BGR）传给 `svc.predict_arrays(ref_bgr, cur_bgr, meta)`，不要先转 RGB；参考图也可以用 `cv2.imdecode` 读入。

### 3.4 决策阈值（已固化在 `f04_infer.py`，调用方不要自行改）

| 预测/条件 | 输出状态 | 决策 | 事件 | 级别 |
|---|---|---|---|---|
| 近静止：已对齐且 SSIM≥0.985、变化面积≤0.005 | 正常（`override=near_identical`） | normal | `F04_NORMAL` | none |
| 配准失败 | camera_moved | review | `F04_CAMERA_MOVED` | medium |
| 正常且 conf≥0.45、margin≥0.08 | 正常 | normal | `F04_NORMAL` | none |
| 拆卸/损毁且 conf≥0.48、margin≥0.15 | 拆卸/损毁 | alarm | `F04_TERMINAL_REMOVE` / `F04_TERMINAL_DAMAGE` | high |
| 遮挡且 conf≥0.75、margin≥0.20 | 遮挡 | alarm | `F04_TERMINAL_BLOCK` | medium |
| 屏蔽且 conf≥0.55、margin≥0.15 | 屏蔽 | alarm | `F04_TERMINAL_SHIELD` | medium |
| 其他（置信度不足、未对齐等） | review | review | `F04_REVIEW` | low |

- **连续确认**：同一 `camera_id` 连续 3 帧同一异常状态才产生告警；`正常/review/camera_moved` 会把计数清零；同一状态告警后冷却 6 小时（`F04Monitor`）。
- 若业务告警系统有自己的确认/去重逻辑，可以只用 `F04Service.compare_paths()`，不启用 `F04Monitor`。

### 3.5 参考图与机位要求

- 参考图必须是**同一摄像头、同一机位**下的正常无遮挡画面；建议按 `time`（morning/afternoon/night）× `weather`（sunny/rain/fog）各存 1 张，用 `meta` 标记，`ReferenceBank.select` 会优先选匹配环境的图并计算 ORB 匹配分。
- 参考图固定 ROI：`(0.15, 0.03, 0.85, 0.98)`（归一化坐标）。**更换机位、船型或摄像头安装位置后必须重新标定 ROI**，修改 `f04/f04_alignment.py` 中 `ROI` 并重新验收，否则结果不可用。
- 自动入库（`--update-if-normal` / 业务侧自行调用）只应在判为正常且 `confidence≥0.60`、`margin≥0.15`、`SSIM≥0.55`、`change_area_ratio≤0.30` 时执行。
- “屏蔽”仅指画面中**可见的物理包裹**；射频干扰在图像中不可见，必须由北斗遥测规则另行判断，不要把 F04 当作射频干扰检测器。

---

## 4. F05：轨迹分类 + 许可证比对

### 4.1 输入

F05 的输入是**一条船的一段轨迹窗口**（不是单点），建议 ≥20 个点、≥6 小时、约 10 分钟采样。CSV/DataFrame 列名支持：

| 含义 | 可用列名 | 说明 |
|---|---|---|
| 时间 | `time` / `t` / `时间` | ISO 字符串；或 `MMDD HH:MM:SS`（缺年份时用 `year`/`--year`） |
| 速度 | `v` / `速度` / `speed` / `sog` | 节（knots），预处理只保留 `0 ≤ v ≤ 30` |
| 航向 | `d` / `方向` / `course` / `cog` | 度，`0 ≤ d ≤ 360` |
| 坐标 | `x`,`y` 或 `lon`,`lat` | 投影米或经纬度二选一；经纬度会按局部等距投影转米 |
| 船号 | `ship` / `渔船ID` / `mmsi` / `vessel_id` | 也可由 `--ship`/参数传入 |

模型输出三类概率：`刺网 / 围网 / 拖网`。**许可证只用于规则比对，绝不作为模型输入特征。**

### 4.2 命令行自检

```bash
# 正常许可证
python3 f05/f05_inference.py \
  --track-csv /path/track.csv \
  --license-json /path/license.json \
  --now 2026-12-21 --ship SHIP_ID

# 许可证与预测类型不一致：应返回 F05_GEAR_MISMATCH_HIGH
python3 f05/f05_inference.py --track-csv /path/track.csv \
  --license-json /path/license_mismatch.json --now 2026-12-21
```

`--now` 是许可证有效期评估日期；不传时取系统 UTC 当日。测试/离线回放**必须显式传 `--now`**。

### 4.3 Python 集成

```python
import sys
from datetime import datetime
sys.path.insert(0, "f05")
from f05_inference import F05Service

svc = F05Service()   # 自动加载 f05/model/model_best.txt + model_meta.json + config/f05_license_rules.json

license_dict = {
    "license_id": "LIC-2026-0001",
    "vessel_id": "SHIP_ID",
    "types": ["拖网"],
    "valid_from": "2026-01-01",
    "valid_to": "2026-12-31",
    "area": "东海",
    "min_mesh_mm": 50,
}

out = svc.evaluate_track(track_df, license_dict, ship="SHIP_ID",
                         year=2020, now=datetime(2026, 12, 21), stream=False)
print(out["prediction"])   # pred / probs / confidence / margin / n_points / duration_h / window
print(out["decision"])     # decision / level / event / reason
print(out["events"])       # stream=False 时为空
```

批量或已有特征表：使用 `svc.evaluate_features(feature_df, license_dict)`；特征列必须包含 `model_meta.json` 中 128 个特征。

### 4.4 规则与事件

| 条件 | decision | level | event |
|---|---|---|---|
| 许可证过期/未生效/船号不符/类型超过 2 类/拖网或张网与其他类型兼作 | invalid | high/medium | `F05_LICENSE_EXPIRED` / `F05_LICENSE_VESSEL_MISMATCH` / `F05_LICENSE_INVALID` |
| 许可证缺编号/有效期/含未识别类型 | invalid | medium | `F05_LICENSE_INVALID` |
| 轨迹 <20 点或 <6 h；模型 `confidence<0.50` 或 `margin<0.10` | review | low | `F05_REVIEW` |
| 预测类型在许可证 `types` 内 | normal | none | — |
| 预测类型不在许可证内，且任一方含拖网/张网 | mismatch | high | `F05_GEAR_MISMATCH_HIGH` |
| 预测类型不在许可证内，双方都是围网/刺网等 | mismatch | medium | `F05_GEAR_MISMATCH` |

- 许可证字段：`license_id`、`vessel_id`、`types`（最多 2 类；支持 `"流刺网"` 等常见别名）、`valid_from`、`valid_to`、`area`、`min_mesh_mm`。**有效期必填**，日期为 `YYYY-MM-DD`。
- 规则阈值在 `f05/config/f05_license_rules.json`，版本 `F05-L01-v0.2`；调用方不要随意调高告警灵敏度，否则误报会上升。
- **流式接入**：同一进程复用一个 `F05Service`，对同一船按时间推进的轨迹窗口连续调用 `svc.evaluate_track(window_df, lic, ship=..., now=..., stream=True)`。连续 3 个**递进**窗口均为同一 mismatch 才生成 `events`；`normal/review/invalid` 会打断计数；许可证本身无效时立即告警；同类事件冷却 6 小时。重复/乱序的 `window_end` 不计数。
- 单次/离线判断用 `stream=False`（默认）；HTTP 服务和 CLI 默认都不做流式状态。

### 4.5 模型文件说明

- `model_best.txt` 是 LightGBM 原生文本模型，`Booster.predict()` 输出的列顺序必须按 `model_meta.json` 的 `classes`：`["刺网", "围网", "拖网"]`。
- 若你们的板端程序用 C++ 集成，可直接使用 LightGBM C API 加载 `model_best.txt`，特征必须按 `model_meta.json` 的 `features` 顺序生成；更推荐直接用交付的 `f05_features.py` 生成 128 维特征，避免列顺序/清洗差异。
- 支持中文/英文列名，但预处理（去 NaN、速度/航向范围、按时间去重排序、坐标投影）必须与 `f05_features.prepare_track` 一致，否则训练/推理特征会偏移。

---

## 5. 已验证范围与限制（交付前必读）

- **F04 数据是 45 张 AI 生成图（9 环境 × 5 类）**。报告中 5 类 Acc 0.8889 / Macro-F1 0.8906 是 leave-one-environment-out OOF，不是实船准确率；`f04_hybrid_rk3588_fp16.rknn` 已转换为 FP16，x86 仿真 45/45 argmax 与 ONNX 一致，**但尚未在真实 RK3588 板卡上执行 `load_rknn`/测延迟/测内存**。上板后必须用真实摄像头画面复验，重点夜雨、逆光、镜头脏污、遮挡。
- **F05** 模型在公开北斗 7,000 条轨迹上按船分组 5 折 OOF：Acc 0.8021 / Macro-F1 0.7513；仅支持三类（拖网/围网/刺网），**没有张网模型**（张网只作为许可证规则中的高风险类型处理）；公开数据不代表目标船队真实准确率。
- F04 首次上板若 RKNN 加载失败，`--backend auto` 会自动尝试 ONNX；请检查板端 `rknnlite` 与 `librknnrt.so` 版本匹配，并记录输出 `backend` 字段。
- 本包**未在真实 RK3588 上完成端到端验收**（打包时开发板未开机）；不要将本包描述为已完成板端认证的版本。
- 本包不包含平台/HTTP 服务/摄像头/语音/前端；由接收方在自己的服务或进程中调用上述 Python 接口或 CLI。

## 6. 快速验收清单

1. `python3 -c "import numpy, cv2, lightgbm, pandas, scipy; print('deps ok')"`；
2. F04：`python3 f04/f04_infer.py --backend rknn --reference 正常.png --current 拆卸.png`，确认 `backend=rknn`、`status=拆卸`、`decision=alarm`；如失败改用 `--backend onnx` 并反馈 `error`。
3. F05：用你们自己的 1 条轨迹 CSV + 许可证 JSON 运行 `f05/f05_inference.py`，确认输出包含 `prediction`、`decision`；预测类型与许可证一致时应为 `normal`，不一致时应有 `F05_GEAR_MISMATCH_*`（单次模式不要求 `events` 非空）。
4. `sha256sum`/`manifest.json` 对模型和代码做完整性校验。
