#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""F05 轨迹分类多模型集成训练与概率校准脚本（P0 升级版）。

特性：
1. 自动使用清洗后的特征集（剔除 f05_features.REMOVED_DUPLICATE_FEATURES，避免重复共线性）。
2. 按船号 StratifiedGroupKFold(5) 分组交叉验证，杜绝同船数据泄漏。
3. 同时训练 LightGBM + CatBoost + XGBoost（按环境已安装包自动启用/跳过）。
4. 基于 OOF 多分类 LogLoss 自动优化集成权重 w（非负且归一化为 1）。
5. 基于 OOF 对数概率拟合 Temperature Scaling 温度参数 T，校准置信度与 margin。
6. 保存纯原生可移植格式（无 pickle 依赖）：
   - ensemble_meta.json（特征列表、类别、权重、温度 T、OOF 指标）
   - lgb_model.txt / cat_model.cbm / xgb_model.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from f05_features import REMOVED_DUPLICATE_FEATURES
except ImportError:
    REMOVED_DUPLICATE_FEATURES = ("sinuosity_paper", "v_skew", "v_kurtosis")

EPS = 1e-12


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.clip(e.sum(axis=1, keepdims=True), EPS, None)


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """对概率分布做 Temperature Scaling 校准。"""
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0)
    log_p = np.log(p) / max(float(temperature), 1e-3)
    return _softmax(log_p)


def fit_temperature(oof_probs: np.ndarray, y_true: np.ndarray) -> float:
    """最小化 OOF 多分类 LogLoss 求解最优温度 T > 0。"""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(oof_probs, dtype=np.float64), EPS, 1.0)
    log_p = np.log(p)

    def obj(params):
        t = float(np.exp(params[0]))
        cal = _softmax(log_p / t)
        return float(log_loss(y, cal, labels=np.arange(p.shape[1])))

    res = minimize(obj, x0=[0.0], method="BFGS")
    return float(np.clip(np.exp(res.x[0]), 0.25, 5.0))


def optimize_weights(oof_dict: Dict[str, np.ndarray], y_true: np.ndarray) -> Dict[str, float]:
    """在单纯形上最小化 LogLoss 求解各基模型融合权重。"""
    names = list(oof_dict.keys())
    if len(names) == 1:
        return {names[0]: 1.0}
    mats = [np.clip(oof_dict[k], EPS, 1.0) for k in names]
    n_classes = mats[0].shape[1]
    labels = np.arange(n_classes)

    def obj(raw_w):
        w = np.exp(raw_w - raw_w.max())
        w = w / w.sum()
        blend = sum(wi * mi for wi, mi in zip(w, mats))
        return float(log_loss(y_true, blend, labels=labels))

    res = minimize(obj, x0=np.zeros(len(names)), method="BFGS")
    w = np.exp(res.x - res.x.max())
    w = w / w.sum()
    return {name: float(round(wi, 6)) for name, wi in zip(names, w)}


def _eval_metrics(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> dict:
    preds = np.argmax(probs, axis=1)
    return {
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, preds)), 5),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 5),
        "log_loss": round(float(log_loss(y_true, np.clip(probs, EPS, 1.0), labels=np.arange(n_classes))), 5),
    }


def _detect_available_backends(requested: List[str]) -> List[str]:
    available = []
    for name in requested:
        try:
            if name == "lgb":
                import lightgbm  # noqa: F401
            elif name == "cat":
                import catboost  # noqa: F401
            elif name == "xgb":
                import xgboost  # noqa: F401
            else:
                raise ValueError(f"未知模型名称: {name}")
            available.append(name)
        except ImportError:
            print(f"[SKIP] 未安装依赖库 '{name}'，已自动跳过")
    if not available:
        raise RuntimeError("没有可用的 GBDT 后端，请至少安装 lightgbm / catboost / xgboost 之一")
    return available


def _fit_predict_lgb(X_tr, y_tr, X_va, y_va, n_classes: int, seed: int):
    import lightgbm as lgb
    params = {
        "objective": "multiclass",
        "num_class": n_classes,
        "metric": "multi_logloss",
        "learning_rate": 0.03,
        "num_leaves": 63,
        "min_child_samples": 30,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.2,
        "reg_lambda": 1.0,
        "class_weight": "balanced",
        "random_state": seed,
        "n_estimators": 2000,
        "verbosity": -1,
        "n_jobs": -1,
    }
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
    )
    return model, model.predict_proba(X_va)


def _fit_predict_cat(X_tr, y_tr, X_va, y_va, n_classes: int, seed: int):
    from catboost import CatBoostClassifier
    model = CatBoostClassifier(
        loss_function="MultiClass",
        eval_metric="MultiClass",
        iterations=2500,
        learning_rate=0.04,
        depth=6,
        l2_leaf_reg=5.0,
        auto_class_weights="Balanced",
        random_seed=seed,
        verbose=False,
    )
    model.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=100, verbose=False)
    return model, model.predict_proba(X_va)


def _fit_predict_xgb(X_tr, y_tr, X_va, y_va, n_classes: int, seed: int):
    import xgboost as xgb
    # 计算 balanced 样本权重
    counts = np.bincount(y_tr, minlength=n_classes).astype(np.float64)
    cls_w = len(y_tr) / np.clip(n_classes * counts, 1.0, None)
    sw_tr = cls_w[y_tr]
    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=n_classes,
        eval_metric="mlogloss",
        n_estimators=2000,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.2,
        reg_lambda=1.5,
        tree_method="hist",
        random_state=seed,
        early_stopping_rounds=80,
        n_jobs=-1,
    )
    model.fit(X_tr, y_tr, sample_weight=sw_tr, eval_set=[(X_va, y_va)], verbose=False)
    return model, model.predict_proba(X_va)


def _fit_final_and_save(name: str, X: pd.DataFrame, y: np.ndarray, n_classes: int,
                        best_iter: int, out_dir: Path, seed: int) -> str:
    n_est = max(50, int(round(best_iter * 1.1)))
    if name == "lgb":
        import lightgbm as lgb
        model = lgb.LGBMClassifier(
            objective="multiclass", num_class=n_classes, learning_rate=0.03,
            num_leaves=63, min_child_samples=30, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_alpha=0.2, reg_lambda=1.0,
            class_weight="balanced", random_state=seed, n_estimators=n_est,
            verbosity=-1, n_jobs=-1,
        )
        model.fit(X, y)
        fname = "lgb_model.txt"
        model.booster_.save_model(str(out_dir / fname))
        return fname
    if name == "cat":
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(
            loss_function="MultiClass", iterations=n_est, learning_rate=0.04,
            depth=6, l2_leaf_reg=5.0, auto_class_weights="Balanced",
            random_seed=seed, verbose=False,
        )
        model.fit(X, y, verbose=False)
        fname = "cat_model.cbm"
        model.save_model(str(out_dir / fname))
        return fname
    if name == "xgb":
        import xgboost as xgb
        counts = np.bincount(y, minlength=n_classes).astype(np.float64)
        cls_w = len(y) / np.clip(n_classes * counts, 1.0, None)
        model = xgb.XGBClassifier(
            objective="multi:softprob", num_class=n_classes, n_estimators=n_est,
            learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.2, reg_lambda=1.5, tree_method="hist",
            random_state=seed, n_jobs=-1,
        )
        model.fit(X, y, sample_weight=cls_w[y], verbose=False)
        fname = "xgb_model.json"
        model.save_model(str(out_dir / fname))
        return fname
    raise ValueError(name)


def train_ensemble(
    df: pd.DataFrame,
    out_dir: Path,
    label_col: str = "label",
    group_col: str = "ship",
    models: List[str] | None = None,
    n_splits: int = 5,
    seed: int = 42,
    model_version: str = "f05_ensemble_v1",
) -> dict:
    requested = models or ["lgb", "cat", "xgb"]
    backends = _detect_available_backends(requested)

    classes = sorted(df[label_col].astype(str).unique().tolist())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y = df[label_col].astype(str).map(cls_to_idx).to_numpy()
    groups = df[group_col].astype(str).to_numpy() if group_col in df.columns else np.arange(len(df)).astype(str)

    # 防泄漏：标识/时间/来源类列一律不进特征（许可证信息更不能进，见 README）。
    drop_cols = {label_col, group_col, "window_start", "window_end", "source_file",
                 "ship", "ship_id", "vessel_id", "mmsi", "license_id", "label",
                 "time", "t", "lat", "lon", "x", "y"} | set(REMOVED_DUPLICATE_FEATURES)
    feature_cols = [c for c in df.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(df[c])]
    if not feature_cols:
        raise ValueError("没有可用的数值特征列，请检查输入是否为 extract_features 的输出")
    if len(classes) < 2:
        raise ValueError(f"类别数不足: {classes}")
    X = df[feature_cols].astype(float).replace([np.inf, -np.inf], np.nan)

    print(f"[INFO] 样本数={len(df)}, 类别={classes}, 清洗后特征数={len(feature_cols)}, 后端={backends}")
    n_groups = len(np.unique(groups))
    if n_groups < n_splits:
        raise ValueError(f"分组数 {n_groups} 少于折数 {n_splits}，请减小 --splits 或补充船只数据")
    try:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    except TypeError:  # 旧版 sklearn 无 shuffle 参数
        sgkf = StratifiedGroupKFold(n_splits=n_splits)

    oof_preds: Dict[str, np.ndarray] = {b: np.zeros((len(df), len(classes)), dtype=np.float64) for b in backends}
    best_iters: Dict[str, List[int]] = {b: [] for b in backends}

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups), 1):
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X.iloc[va_idx], y[va_idx]
        for b in backends:
            if b == "lgb":
                m, p_va = _fit_predict_lgb(X_tr, y_tr, X_va, y_va, len(classes), seed + fold)
                best_iters[b].append(int(getattr(m, "best_iteration_", 300) or 300))
            elif b == "cat":
                m, p_va = _fit_predict_cat(X_tr, y_tr, X_va, y_va, len(classes), seed + fold)
                best_iters[b].append(int(m.get_best_iteration() or 400))
            elif b == "xgb":
                m, p_va = _fit_predict_xgb(X_tr, y_tr, X_va, y_va, len(classes), seed + fold)
                best_iters[b].append(int(getattr(m, "best_iteration", 300) or 300))
            p_va = np.asarray(p_va, dtype=np.float64)
            if p_va.shape != (len(va_idx), len(classes)):
                raise RuntimeError(f"{b} 第{fold}折输出形状 {p_va.shape} 与预期 "
                                   f"({len(va_idx)}, {len(classes)}) 不一致（训练折可能缺类）")
            oof_preds[b][va_idx] = p_va
        print(f"[FOLD {fold}/{n_splits}] 完成")

    per_model_metrics = {}
    for b in backends:
        per_model_metrics[b] = _eval_metrics(y, oof_preds[b], len(classes))
        print(f"  - {b} OOF: {per_model_metrics[b]}")

    weights = optimize_weights(oof_preds, y)
    blend_oof = sum(weights[b] * oof_preds[b] for b in backends)
    blend_raw_metrics = _eval_metrics(y, blend_oof, len(classes))

    temperature = fit_temperature(blend_oof, y)
    cal_oof = apply_temperature(blend_oof, temperature)
    blend_cal_metrics = _eval_metrics(y, cal_oof, len(classes))

    print(f"[ENSEMBLE] weights={weights}, raw={blend_raw_metrics}")
    print(f"[CALIBRATION] T={temperature:.4f}, calibrated={blend_cal_metrics}")

    out_dir.mkdir(parents=True, exist_ok=True)
    model_files = {}
    for b in backends:
        avg_iter = int(round(np.mean(best_iters[b])))
        model_files[b] = _fit_final_and_save(b, X, y, len(classes), avg_iter, out_dir, seed)

    meta = {
        "name": "F05 渔船作业类型多模型集成（校准版）",
        "model_version": model_version,
        "format": "ensemble_native_v1",
        "classes": classes,
        "n_features": len(feature_cols),
        "features": feature_cols,
        "removed_duplicates": list(REMOVED_DUPLICATE_FEATURES),
        "models": model_files,
        "weights": weights,
        "temperature": round(temperature, 6),
        "oof_metrics": {
            "per_model": per_model_metrics,
            "ensemble_raw": blend_raw_metrics,
            "ensemble_calibrated": blend_cal_metrics,
        },
        "license_rule_note": "许可证只做规则比对，不作为模型输入特征",
        "calibration_note": "权重与温度在同一份 OOF 上拟合，oof_metrics 略乐观；上线前请用独立留出集复核",
    }
    meta_path = out_dir / "ensemble_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] 已保存集成模型与元数据至 {out_dir}")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="F05 LightGBM + CatBoost + XGBoost 集成训练与概率校准")
    ap.add_argument("--data", required=True, help="带特征与 label/ship 列的 CSV 或 Parquet")
    ap.add_argument("--out-dir", required=True, help="模型输出目录")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--group-col", default="ship")
    ap.add_argument("--models", default="lgb,cat,xgb", help="逗号分隔的模型列表")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--version", default="f05_ensemble_v1")
    args = ap.parse_args()

    p = Path(args.data)
    df = pd.read_parquet(p) if p.suffix.lower() in (".parquet", ".pq") else pd.read_csv(p, encoding="utf-8-sig")
    models = [x.strip() for x in args.models.split(",") if x.strip()]
    train_ensemble(
        df, Path(args.out_dir),
        label_col=args.label_col,
        group_col=args.group_col,
        models=models,
        n_splits=args.splits,
        seed=args.seed,
        model_version=args.version,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
