#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""F05 轨迹分类 + L01 许可证比对推理接口（独立部署版）。

默认加载同目录 model/model_best.txt（LightGBM 原生模型）+ model_meta.json，
不依赖 scikit-learn/joblib；也可用 --model 指定旧版 model_best.pkl。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from f05_features import extract_features, prepare_track  # noqa: E402
from f05_license_rules import (  # noqa: E402
    Decision, License, LicenseRuleEngine, Prediction, RuleConfig,
    evaluate_once,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "model" / "model_best.txt"
DEFAULT_META = ROOT / "model" / "model_meta.json"
DEFAULT_CONFIG = ROOT / "config" / "f05_license_rules.json"


class _BoosterProba:
    """让 LightGBM 原生 Booster 暴露与 sklearn 一致的 predict_proba。"""

    def __init__(self, booster):
        self.booster = booster

    def predict_proba(self, X):
        p = np.asarray(self.booster.predict(X), dtype=float)
        return np.atleast_2d(p)


class F05Predictor:
    """加载 LightGBM 模型，输出统一 Prediction dict。"""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL, model_version: str = "",
                 meta_path: str | Path | None = None) -> None:
        model_path = Path(model_path)
        if model_path.suffix.lower() in (".txt", ".model"):
            import lightgbm as lgb
            meta_file = Path(meta_path) if meta_path else model_path.parent / "model_meta.json"
            if not meta_file.is_file():
                raise FileNotFoundError(f"缺少模型元数据: {meta_file}（需含 features/classes）")
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            self.features = list(meta["features"])
            self.classes = list(meta["classes"])
            self.model_version = model_version or str(meta.get("model_version", "")) or "f05_beidou_7k_v0"
            self.model = _BoosterProba(lgb.Booster(model_file=str(model_path)))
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
        proba = self.model.predict_proba(X[self.features].astype(float))
        p = np.asarray(proba[0], dtype=float)
        order = np.argsort(p)[::-1]
        pred = str(self.classes[int(order[0])])
        probs = {str(c): float(p[i]) for i, c in enumerate(self.classes)}
        conf = float(p[order[0]])
        margin = float(p[order[0]] - p[order[1]]) if len(order) > 1 else 1.0
        n_raw = n_points if n_points is not None else X.iloc[0].get("n_points", 0)
        dur_raw = duration_h if duration_h is not None else X.iloc[0].get("duration_h", 0.0)
        n = 0 if pd.isna(n_raw) else int(n_raw)
        dur = 0.0 if pd.isna(dur_raw) else float(dur_raw)
        return {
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
        }

    def predict_track(self, track: pd.DataFrame, ship: Optional[str] = None, year: int = 2020) -> Dict[str, Any]:
        d = prepare_track(track, ship=ship, year=year)
        f = extract_features(d)
        X = pd.DataFrame([f])
        sid = str(d["ship"].iloc[0]) if "ship" in d.columns else (str(ship) if ship is not None else "")
        return self.predict_features(
            X, ship=sid, n_points=int(f["n_points"]), duration_h=float(f["duration_h"]),
            window_start=d["t"].min().isoformat(), window_end=d["t"].max().isoformat(),
        )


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
    ) -> Dict[str, Any]:
        pred = self.predictor.predict_track(track, ship=ship, year=year)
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
        return {
            "prediction": pred_obj.to_dict(),
            "license": lic.to_dict(),
            "decision": decision.to_dict(),
            "events": events,
        }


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
    ap = argparse.ArgumentParser(description="F05 轨迹分类 + 许可证比对")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="model_best.txt 或旧版 model_best.pkl")
    ap.add_argument("--meta", default=str(DEFAULT_META), help="txt 模型对应的 model_meta.json")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="许可证规则 JSON")
    ap.add_argument("--track-csv", help="原始轨迹 CSV/parquet（time/v/d + x,y 或 lon,lat）")
    ap.add_argument("--features-csv", help="已提取特征 CSV/parquet（至少一行）")
    ap.add_argument("--license-json", required=True, help="许可证 JSON")
    ap.add_argument("--ship", help="覆盖船号")
    ap.add_argument("--year", type=int, default=2020, help="MMDD 时间缺省年份")
    ap.add_argument("--now", help="评估日期 ISO，如 2026-12-08")
    ap.add_argument("--stream", action="store_true", help="使用连续确认/冷却引擎（单次调用通常不出事件）")
    ap.add_argument("--out", help="结果 JSON 输出路径")
    args = ap.parse_args()

    if not args.track_csv and not args.features_csv:
        ap.error("必须给 --track-csv 或 --features-csv 之一")
    now = datetime.fromisoformat(args.now) if args.now else None
    svc = F05Service(args.model, args.config, meta_path=args.meta if args.model.endswith(".txt") else None)
    lic = _read_license(args.license_json)

    if args.track_csv:
        result = svc.evaluate_track(_read_track(args.track_csv), lic, ship=args.ship, year=args.year,
                                     now=now, stream=args.stream)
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
