#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""F05 轨迹分类 + L01 许可证比对推理接口（P0 升级版，独立部署）。

支持三种模型格式（自动识别，完全兼容旧版）：
1. 新版多模型集成目录或 ensemble_meta.json（LightGBM + CatBoost + XGBoost + Temperature Scaling 校准）。
2. 原版 LightGBM 原生模型 model_best.txt + model_meta.json（默认回退）。
3. 旧版 joblib bundle model_best.pkl。
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from f05_features import extract_features, extract_operation_track, prepare_track  # noqa: E402
from f05_license_rules import (  # noqa: E402
    Decision, License, LicenseRuleEngine, Prediction, RuleConfig,
    evaluate_once,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "model" / "model_best.txt"
DEFAULT_META = ROOT / "model" / "model_meta.json"
DEFAULT_CONFIG = ROOT / "config" / "f05_license_rules.json"
EPS = 1e-12


def _apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0)
    z = np.log(p) / max(float(temperature), 1e-3)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.clip(e.sum(axis=1, keepdims=True), EPS, None)


class _BoosterProba:
    """让 LightGBM 原生 Booster 暴露与 sklearn 一致的 predict_proba。"""

    def __init__(self, booster):
        self.booster = booster

    def predict_proba(self, X):
        p = np.asarray(self.booster.predict(X), dtype=float)
        return np.atleast_2d(p)


class _EnsembleProba:
    """加载原生多模型集成（lgb/cat/xgb）并执行加权融合 + 温度缩放校准。"""

    def __init__(self, meta_path: Path):
        self.meta_path = meta_path
        self.model_dir = meta_path.parent
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for key in ("features", "classes", "models", "weights"):
            if key not in self.meta:
                raise ValueError(f"ensemble_meta.json 缺少字段: {key}")
        self.features = list(self.meta["features"])
        self.classes = list(self.meta["classes"])
        if not self.features or len(self.classes) < 2:
            raise ValueError("ensemble_meta.json 的 features/classes 不合法")
        self.model_version = str(self.meta.get("model_version", "f05_ensemble_v1"))
        self.weights: Dict[str, float] = {k: float(v) for k, v in self.meta["weights"].items()}
        self.temperature = float(self.meta.get("temperature", 1.0))
        self.models: Dict[str, Any] = {}
        self.last_breakdown: Dict[str, Dict[str, float]] = {}
        self._lock = threading.Lock()  # last_breakdown 是共享状态，并发预测需串行化

        for name, rel_file in self.meta["models"].items():
            fpath = self.model_dir / rel_file
            if not fpath.is_file():
                raise FileNotFoundError(f"集成子模型不存在: {fpath}")
            if name == "lgb":
                import lightgbm as lgb
                self.models[name] = _BoosterProba(lgb.Booster(model_file=str(fpath)))
            elif name == "cat":
                from catboost import CatBoostClassifier
                cb = CatBoostClassifier()
                cb.load_model(str(fpath))
                self.models[name] = cb
            elif name == "xgb":
                import xgboost as xgb
                xm = xgb.XGBClassifier()
                xm.load_model(str(fpath))
                self.models[name] = xm
            else:
                raise ValueError(f"不支持的集成子模型类型: {name}")

        w_sum = sum(self.weights.get(k, 0.0) for k in self.models)
        if w_sum <= 0:
            raise ValueError("集成权重和必须大于 0")
        self.weights = {k: self.weights.get(k, 0.0) / w_sum for k in self.models}

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        with self._lock:
            blend = None
            breakdown: Dict[str, Dict[str, float]] = {}
            for name, model in self.models.items():
                p = np.atleast_2d(np.asarray(model.predict_proba(X), dtype=np.float64))
                # 子模型类别数必须与 meta.classes 一致且顺序相同（训练侧 sorted 类别）；
                # 不一致说明模型/meta 不配套，宁可报错也不能错位融合。
                if p.shape[1] != len(self.classes):
                    raise ValueError(
                        f"集成子模型 {name} 输出 {p.shape[1]} 类，与 meta.classes "
                        f"{len(self.classes)} 类不一致，请检查模型与 ensemble_meta.json 是否配套")
                p = np.clip(p, 0.0, None)
                p = p / np.clip(p.sum(axis=1, keepdims=True), EPS, None)
                w = self.weights[name]
                blend = (w * p) if blend is None else (blend + w * p)
                breakdown[name] = {str(c): round(float(p[0, i]), 6) for i, c in enumerate(self.classes)}
            self.last_breakdown = breakdown
            return _apply_temperature(blend, self.temperature)


class F05Predictor:
    """加载 LightGBM 单模型 / 多模型集成 / 旧版 pkl，输出统一 Prediction dict。"""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL, model_version: str = "",
                 meta_path: str | Path | None = None) -> None:
        model_path = Path(model_path)
        self.is_ensemble = False
        self.temperature = 1.0

        # 1. 自动识别新版集成目录或 ensemble_meta.json
        if model_path.is_dir() and (model_path / "ensemble_meta.json").is_file():
            model_path = model_path / "ensemble_meta.json"
        _is_ensemble_json = False
        if model_path.suffix.lower() == ".json":
            if not model_path.is_file():
                raise FileNotFoundError(f"模型文件不存在: {model_path}")
            _meta_probe = json.loads(model_path.read_text(encoding="utf-8"))
            _is_ensemble_json = isinstance(_meta_probe, dict) and "models" in _meta_probe and "weights" in _meta_probe
            if not _is_ensemble_json:
                raise ValueError(f"{model_path} 不是 ensemble_meta.json（需含 models/weights）；"
                                 "单模型请传 model_best.txt，元数据用 --meta 指定")
        if model_path.name == "ensemble_meta.json" or _is_ensemble_json:
            ens = _EnsembleProba(model_path)
            self.model = ens
            self.features = ens.features
            self.classes = ens.classes
            self.model_version = model_version or ens.model_version
            self.is_ensemble = True
            self.temperature = ens.temperature
        # 2. 原版 LightGBM txt 模型
        elif model_path.suffix.lower() in (".txt", ".model"):
            import lightgbm as lgb
            meta_file = Path(meta_path) if meta_path else model_path.parent / "model_meta.json"
            if not meta_file.is_file():
                raise FileNotFoundError(f"缺少模型元数据: {meta_file}（需含 features/classes）")
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            self.features = list(meta["features"])
            self.classes = list(meta["classes"])
            self.model_version = model_version or str(meta.get("model_version", "")) or "f05_beidou_7k_v0"
            self.temperature = float(meta.get("temperature", 1.0))
            self.model = _BoosterProba(lgb.Booster(model_file=str(model_path)))
        # 3. 旧版 joblib bundle
        else:
            import joblib
            bundle = joblib.load(model_path)
            if not isinstance(bundle, dict) or "model" not in bundle:
                raise ValueError(f"{model_path} 不是 F05 bundle（需含 model/features/classes）")
            self.model = bundle["model"]
            self.features = list(bundle["features"])
            self.classes = list(bundle["classes"])
            self.model_version = model_version or str(bundle.get("model_version", "")) or model_path.parent.name

    def predict_features(
        self,
        X: pd.DataFrame,
        ship: Optional[str] = None,
        n_points: Optional[int] = None,
        duration_h: Optional[float] = None,
        window_start: str = "",
        window_end: str = "",
    ) -> Dict[str, Any]:
        if X is None or len(X) == 0:
            raise ValueError("特征表为空")
        X = X.copy()
        if "source" in self.features and "source" not in X.columns:
            X["source"] = 1.0
        missing = [c for c in self.features if c not in X.columns]
        if missing:
            raise ValueError(f"缺少模型特征 {len(missing)} 个，例如 {missing[:8]}；请用 f05_features.extract_features 重新生成")
        Xf = X[self.features].astype(float).replace([np.inf, -np.inf], np.nan)
        proba = self.model.predict_proba(Xf)
        if np.asarray(proba).shape[-1] != len(self.classes):
            raise ValueError(f"模型输出类别数 {np.asarray(proba).shape[-1]} 与 classes {len(self.classes)} 不一致")
        p = np.asarray(proba[0], dtype=float)
        if not self.is_ensemble and abs(self.temperature - 1.0) > 1e-6:
            p = _apply_temperature(p[None], self.temperature)[0]
        order = np.argsort(p)[::-1]
        pred = str(self.classes[int(order[0])])
        probs = {str(c): float(p[i]) for i, c in enumerate(self.classes)}
        conf = float(p[order[0]])
        margin = float(p[order[0]] - p[order[1]]) if len(order) > 1 else 1.0
        n_raw = n_points if n_points is not None else X.iloc[0].get("n_points", 0)
        dur_raw = duration_h if duration_h is not None else X.iloc[0].get("duration_h", 0.0)
        n = 0 if pd.isna(n_raw) else int(n_raw)
        dur = 0.0 if pd.isna(dur_raw) else float(dur_raw)
        out = {
            "ship": str(ship if ship is not None else X.iloc[0].get("ship", "")),
            "pred": pred,
            "probs": {k: round(v, 6) for k, v in probs.items()},
            "confidence": round(conf, 6),
            "margin": round(margin, 6),
            "n_points": n,
            "duration_h": round(dur, 2),
            "window_start": window_start,
            "window_end": window_end,
            "model_version": self.model_version,
            "calibrated": abs(self.temperature - 1.0) > 1e-6 or self.is_ensemble,
        }
        if self.is_ensemble:
            out["model_breakdown"] = self.model.last_breakdown
        return out

    def predict_track(self, track: pd.DataFrame, ship: Optional[str] = None, year: int = 2020,
                      operation_only: bool = False) -> Dict[str, Any]:
        """operation_only=True 时先切作业段再提特征（默认 False，与现网模型训练分布一致）。

        注意：现有 model_best.txt 是在整段轨迹特征上训练的，作业段特征分布不同，
        未用作业段特征重训/验证前不要在生产打开此开关；它为后续重训预留。
        """
        d = prepare_track(track, ship=ship, year=year)
        seg_info = None
        if operation_only:
            d, seg_info = extract_operation_track(d)
        f = extract_features(d)
        X = pd.DataFrame([f])
        sid = str(d["ship"].iloc[0]) if "ship" in d.columns else (str(ship) if ship is not None else "")
        out = self.predict_features(
            X, ship=sid, n_points=int(f["n_points"]), duration_h=float(f["duration_h"]),
            window_start=d["t"].min().isoformat(), window_end=d["t"].max().isoformat(),
        )
        if seg_info is not None:
            out["segment_info"] = seg_info
        return out


class F05Service:
    """预测 + 许可证规则的一体化接口。"""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL,
                 config_path: str | Path | None = DEFAULT_CONFIG,
                 meta_path: str | Path | None = None) -> None:
        self.predictor = F05Predictor(model_path, meta_path=meta_path)
        self.cfg = RuleConfig.from_json(config_path) if config_path and Path(config_path).exists() else RuleConfig()
        self.engine = LicenseRuleEngine(self.cfg)

    def evaluate_track(
        self,
        track: pd.DataFrame,
        license: License | Dict[str, Any],
        ship: Optional[str] = None,
        year: int = 2020,
        now: Optional[datetime] = None,
        stream: bool = False,
        operation_only: bool = False,
    ) -> Dict[str, Any]:
        pred = self.predictor.predict_track(track, ship=ship, year=year, operation_only=operation_only)
        return self._evaluate(pred, license, now=now, stream=stream)

    def evaluate_features(
        self,
        X: pd.DataFrame,
        license: License | Dict[str, Any],
        ship: Optional[str] = None,
        now: Optional[datetime] = None,
        stream: bool = False,
    ) -> Dict[str, Any]:
        pred = self.predictor.predict_features(X, ship=ship)
        return self._evaluate(pred, license, now=now, stream=stream)

    def _evaluate(
        self,
        pred: Dict[str, Any],
        license: License | Dict[str, Any],
        now: Optional[datetime] = None,
        stream: bool = False,
    ) -> Dict[str, Any]:
        lic = license if isinstance(license, License) else License.from_dict(license)
        pred_obj = Prediction.from_dict(pred)
        decision: Decision = evaluate_once(pred_obj, lic, self.cfg, now=now)
        events = self.engine.update(pred_obj, lic, now) if stream else []
        out = {
            "prediction": pred_obj.to_dict(),
            "license": lic.to_dict(),
            "decision": decision.to_dict(),
            "events": events,
        }
        if "model_breakdown" in pred:
            out["model_breakdown"] = pred["model_breakdown"]
        return out


def _read_track(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() in (".parquet", ".pq"):
        return pd.read_parquet(p)
    return pd.read_csv(p, encoding="utf-8-sig")


def _read_license(path: str) -> Dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        if not data:
            raise ValueError("许可证 JSON 是空列表")
        return data[0]
    if "licenses" in data and isinstance(data["licenses"], list):
        if not data["licenses"]:
            raise ValueError("许可证 JSON 的 licenses 为空")
        return data["licenses"][0]
    return data


def main() -> int:
    ap = argparse.ArgumentParser(description="F05 轨迹分类（单模型/多模型集成）+ 许可证比对")
    ap.add_argument("--model", default=str(DEFAULT_MODEL),
                    help="model_best.txt、model_best.pkl、ensemble_meta.json 或集成模型目录")
    ap.add_argument("--meta", default=str(DEFAULT_META), help="txt 模型对应的 model_meta.json")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="许可证规则 JSON")
    ap.add_argument("--track-csv", help="原始轨迹 CSV/parquet（time/v/d + x,y 或 lon,lat）")
    ap.add_argument("--features-csv", help="已提取特征 CSV/parquet（至少一行）")
    ap.add_argument("--license-json", required=True, help="许可证 JSON")
    ap.add_argument("--ship", help="覆盖船号")
    ap.add_argument("--year", type=int, default=2020, help="MMDD 时间缺省年份")
    ap.add_argument("--now", help="评估日期 ISO，如 2026-12-08")
    ap.add_argument("--stream", action="store_true", help="使用连续确认/冷却引擎（单次调用通常不出事件）")
    ap.add_argument("--operation-only", action="store_true",
                    help="先切作业段再提特征（实验性：现网模型未按作业段特征训练，默认关闭）")
    ap.add_argument("--out", help="结果 JSON 输出路径")
    args = ap.parse_args()

    if not args.track_csv and not args.features_csv:
        ap.error("必须给 --track-csv 或 --features-csv 之一")
    now = datetime.fromisoformat(args.now) if args.now else None
    svc = F05Service(args.model, args.config, meta_path=args.meta if args.model.endswith(".txt") else None)
    lic = _read_license(args.license_json)

    if args.track_csv:
        result = svc.evaluate_track(_read_track(args.track_csv), lic, ship=args.ship, year=args.year,
                                     now=now, stream=args.stream, operation_only=args.operation_only)
    else:
        df = _read_track(args.features_csv)
        if len(df) > 1:
            result = [svc.evaluate_features(df.iloc[[i]], lic, ship=args.ship, now=now,
                                            stream=args.stream) for i in range(len(df))]
        else:
            result = svc.evaluate_features(df, lic, ship=args.ship, now=now, stream=args.stream)

    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
