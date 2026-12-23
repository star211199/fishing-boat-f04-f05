#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""F04 北斗终端参考图比对 - RK3588 部署推理接口（独立运行，无平台依赖）。

后端优先级：RKNN FP16（板端）→ ONNX（x86/回退）。
输入为 BGR 图像（numpy array 或图片路径）；先 ORB 配准、固定 ROI 裁剪，再送入模型。
输出 5 类概率、置信度、变化证据与 normal/review/alarm 决策。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from f04_alignment import align_arrays  # noqa: E402

ROOT = Path(__file__).resolve().parent
DEFAULT_RKNN = ROOT / "model" / "f04_hybrid_rk3588_fp16.rknn"
DEFAULT_ONNX = ROOT / "model" / "model_f04_combined_448x224.onnx"

CLASSES = ["正常", "拆卸", "损毁", "遮挡", "屏蔽"]
CLASS_EN = ["Normal", "Remove", "Damage", "Block", "Shield"]
STATUS_EN = {"正常": "normal", "拆卸": "remove", "损毁": "damage",
             "遮挡": "block", "屏蔽": "shield", "review": "review",
             "camera_moved": "camera_moved"}
ROI = (0.15, 0.03, 0.85, 0.98)
INPUT_SIZE = 224
CROP_SIZE = 256
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
EVENT = {
    "拆卸": ("F04_TERMINAL_REMOVE", "high"),
    "损毁": ("F04_TERMINAL_DAMAGE", "high"),
    "遮挡": ("F04_TERMINAL_BLOCK", "medium"),
    "屏蔽": ("F04_TERMINAL_SHIELD", "medium"),
    "正常": ("F04_NORMAL", "none"),
    "camera_moved": ("F04_CAMERA_MOVED", "medium"),
    "review": ("F04_REVIEW", "low"),
}


def imread_unicode(path: str | Path):
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _softmax(logits) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    logits = logits - logits.max()
    p = np.exp(logits)
    return p / p.sum()


def ssim_gray(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu1 = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(b, (11, 11), 1.5)
    s1 = np.maximum(cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu1 * mu1, 0)
    s2 = np.maximum(cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu2 * mu2, 0)
    s12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu1 * mu2
    s = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2))
    return float(s.mean())


def evidence(ref_crop, cur_crop, meta):
    g1 = cv2.cvtColor(ref_crop, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(cur_crop, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(g1, g2)
    diff_blur = cv2.GaussianBlur(diff, (5, 5), 0)
    e1 = cv2.Canny(g1, 50, 150)
    e2 = cv2.Canny(g2, 50, 150)
    lost = (e1 > 0) & (cv2.dilate(e2, np.ones((5, 5), np.uint8)) == 0)
    h1 = cv2.calcHist([cv2.cvtColor(ref_crop, cv2.COLOR_BGR2HSV)], [0, 1], None, [32, 32], [0, 180, 0, 256])
    h2 = cv2.calcHist([cv2.cvtColor(cur_crop, cv2.COLOR_BGR2HSV)], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(h1, h1)
    cv2.normalize(h2, h2)
    lap1 = float(cv2.Laplacian(g1, cv2.CV_64F).var())
    lap2 = float(cv2.Laplacian(g2, cv2.CV_64F).var())
    return {
        "ssim": round(ssim_gray(g1, g2), 4),
        "mean_abs_diff": round(float(diff.mean()), 3),
        "change_area_ratio": round(float((diff_blur > 30).mean()), 4),
        "edge_disappearance": round(float(lost.sum() / max(int((e1 > 0).sum()), 1)), 4),
        "hist_corr": round(float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL)), 4),
        "high_freq_ratio": round(lap2 / max(lap1, 1e-6), 4),
        "aligned": bool(meta.get("aligned", False)),
        "orb_matches": int(meta.get("matches", 0)),
    }


class F04Onnx:
    """组合 ONNX：float32 NCHW 1x3x224x448；左参考、右当前。"""

    def __init__(self, path: str | Path = DEFAULT_ONNX):
        import onnxruntime as ort
        if not Path(path).is_file():
            raise FileNotFoundError(f"F04 ONNX 不存在: {path}")
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.kind = "onnx"

    @staticmethod
    def _prep(im):
        rgb = cv2.cvtColor(cv2.resize(im, (INPUT_SIZE, INPUT_SIZE)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - MEAN) / STD
        return rgb.transpose(2, 0, 1)

    def predict(self, ref_crop, cur_crop):
        x = np.concatenate([self._prep(ref_crop), self._prep(cur_crop)], axis=2)[None].astype(np.float32)
        logits = self.session.run(None, {self.input_name: x})[0][0]
        return _softmax(logits)


class F04Rknn:
    """RKNN FP16 组合模型：uint8 RGB NHWC 1x224x448；左参考、右当前。"""

    def __init__(self, path: str | Path = DEFAULT_RKNN, core_mask=None):
        from rknnlite.api import RKNNLite
        if not Path(path).is_file():
            raise FileNotFoundError(f"F04 RKNN 不存在: {path}")
        self.model = RKNNLite(verbose=False)
        if self.model.load_rknn(str(path)) != 0:
            raise RuntimeError("F04 RKNN load failed")
        if core_mask is None:
            core_mask = RKNNLite.NPU_CORE_AUTO
        if self.model.init_runtime(core_mask=core_mask) != 0:
            self.model.release()
            raise RuntimeError("F04 RKNN init_runtime failed")
        self.kind = "rknn"

    def predict(self, ref_crop, cur_crop):
        ref = cv2.cvtColor(cv2.resize(ref_crop, (INPUT_SIZE, INPUT_SIZE)), cv2.COLOR_BGR2RGB)
        cur = cv2.cvtColor(cv2.resize(cur_crop, (INPUT_SIZE, INPUT_SIZE)), cv2.COLOR_BGR2RGB)
        inp = np.concatenate([ref, cur], axis=1)[None].astype(np.uint8)  # NHWC
        out = self.model.inference(inputs=[inp], data_format=["nhwc"])[0]
        return _softmax(np.asarray(out))

    def close(self):
        self.model.release()


class F04Service:
    """RKNN 优先、ONNX 回退的 F04 单帧比对服务。"""

    def __init__(self, rknn_model: str | Path = DEFAULT_RKNN,
                 onnx_model: str | Path = DEFAULT_ONNX, backend: str = "auto"):
        if backend not in ("auto", "rknn", "onnx"):
            raise ValueError("backend must be auto/rknn/onnx")
        self.backend: Optional[str] = None
        self.engine = None
        self.error: Optional[str] = None
        if backend in ("auto", "rknn") and Path(rknn_model).is_file():
            try:
                self.engine = F04Rknn(rknn_model)
                self.backend = "rknn"
            except Exception as exc:
                if backend == "rknn":
                    raise
                self.error = f"rknn unavailable: {exc}"
        if self.engine is None and backend in ("auto", "onnx"):
            self.engine = F04Onnx(onnx_model)
            self.backend = "onnx"

    @property
    def available(self) -> bool:
        return self.engine is not None

    def close(self):
        if self.backend == "rknn" and self.engine is not None:
            self.engine.close()

    def predict_arrays(self, ref_bgr, cur_bgr, meta: Optional[dict] = None) -> Dict:
        if self.engine is None:
            raise RuntimeError(self.error or "F04 模型不可用")
        if ref_bgr is None or cur_bgr is None:
            raise ValueError("参考图或当前图读取失败")
        ref_crop, cur_crop, align_meta = align_arrays(ref_bgr, cur_bgr, roi=ROI, size=CROP_SIZE)
        p = self.engine.predict(ref_crop, cur_crop)
        order = np.argsort(p)[::-1]
        label = int(order[0])
        name = CLASSES[label]
        conf = float(p[label])
        margin = float(p[order[0]] - p[order[1]]) if len(order) > 1 else conf
        ev = evidence(ref_crop, cur_crop, align_meta)
        near = (align_meta["aligned"] and ev["ssim"] >= 0.985 and ev["change_area_ratio"] <= 0.005)
        if near:
            status, decision = "正常", "normal"
        elif not align_meta["aligned"]:
            status, decision = "camera_moved", "review"
        elif name == "正常":
            status, decision = ("正常", "normal") if conf >= 0.45 and margin >= 0.08 else ("review", "review")
        elif name in ("拆卸", "损毁"):
            status, decision = ((name, "alarm") if conf >= 0.48 and margin >= 0.15 else ("review", "review"))
        elif name == "遮挡":
            status, decision = ((name, "alarm") if conf >= 0.75 and margin >= 0.20 else ("review", "review"))
        elif name == "屏蔽":
            status, decision = ((name, "alarm") if conf >= 0.55 and margin >= 0.15 else ("review", "review"))
        else:
            status, decision = "review", "review"
        event, level = EVENT.get(status, ("F04_REVIEW", "low"))
        return {
            "status": status,
            "status_en": STATUS_EN.get(status, "review"),
            "decision": decision,
            "label": name,
            "label_en": CLASS_EN[label],
            "confidence": round(conf, 4),
            "margin": round(margin, 4),
            "probs": {CLASSES[i]: round(float(x), 4) for i, x in enumerate(p)},
            "event": event,
            "level": level,
            "evidence": ev,
            "override": "near_identical" if near else None,
            "meta": meta or {},
        }

    def compare_paths(self, ref_path: str | Path, cur_path: str | Path, meta: Optional[dict] = None) -> Dict:
        ref = imread_unicode(ref_path)
        cur = imread_unicode(cur_path)
        result = self.predict_arrays(ref, cur, meta)
        result["reference"] = str(ref_path)
        result["current"] = str(cur_path)
        return result


class ReferenceBank:
    """动态参考库：正常参考图新增/删除后立即生效，模型不重训。"""

    def __init__(self, index_path: str | Path, refs_dir: str | Path | None = None, max_refs: int = 30):
        self.index = Path(index_path)
        self.root = Path(refs_dir) if refs_dir else self.index.parent / f"{self.index.stem}_refs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_refs = max_refs
        self.entries: List[dict] = []
        self.lock = threading.Lock()
        if self.index.exists():
            self.load()

    def load(self):
        try:
            data = json.loads(self.index.read_text(encoding="utf-8"))
            self.entries = [e for e in data.get("entries", []) if Path(e["path"]).is_file()]
        except Exception:
            self.entries = []
        return self

    def save(self):
        self.index.parent.mkdir(parents=True, exist_ok=True)
        self.index.write_text(json.dumps({"version": 1, "entries": self.entries},
                                         ensure_ascii=False, indent=2), encoding="utf-8")

    def add(self, image_path: str | Path, meta: Optional[dict] = None) -> dict:
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        sha = hashlib.sha256(image_path.read_bytes()).hexdigest()[:16]
        with self.lock:
            for e in self.entries:
                if e["id"] == sha:
                    return e
            dest = self.root / f"{sha}{image_path.suffix.lower() or '.jpg'}"
            if image_path.resolve() != dest.resolve():
                shutil.copy2(image_path, dest)
            entry = {"id": sha, "path": str(dest), "file": dest.name,
                     "meta": meta or {}, "added_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            self.entries.append(entry)
            if len(self.entries) > self.max_refs:
                self.entries = self.entries[-self.max_refs:]
            self.save()
            return entry

    def remove(self, ref_id: str):
        with self.lock:
            keep = []
            for e in self.entries:
                if e["id"] == ref_id:
                    try:
                        Path(e["path"]).unlink(missing_ok=True)
                    except Exception:
                        pass
                else:
                    keep.append(e)
            self.entries = keep
            self.save()

    def list(self):
        return [{"id": e["id"], "file": e["file"], "meta": e.get("meta", {}),
                 "added_at": e.get("added_at", "")} for e in self.entries]

    @staticmethod
    def _orb_score(ref_path, cur_path) -> int:
        ref, cur = imread_unicode(ref_path), imread_unicode(cur_path)
        if ref is None or cur is None:
            return 0
        h = 480
        ref = cv2.resize(ref, (int(ref.shape[1] * h / ref.shape[0]), h))
        cur = cv2.resize(cur, (int(cur.shape[1] * h / cur.shape[0]), h))
        orb = cv2.ORB_create(nfeatures=2000)
        _, d1 = orb.detectAndCompute(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), None)
        _, d2 = orb.detectAndCompute(cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY), None)
        if d1 is None or d2 is None:
            return 0
        knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
        return sum(1 for m, n in knn if m.distance < 0.75 * n.distance)

    def select(self, current_path: str | Path, meta: Optional[dict] = None):
        if not self.entries:
            return None
        meta = meta or {}
        best, best_score = None, -1
        for e in self.entries:
            score = float(self._orb_score(e["path"], current_path))
            em = e.get("meta") or {}
            if meta.get("time") and em.get("time") == meta["time"]:
                score += 25
            if meta.get("weather") and em.get("weather") == meta["weather"]:
                score += 15
            if score > best_score:
                best, best_score = e, score
        return best


class F04Monitor:
    """连续确认 + 冷却；按 camera_id 维护状态。"""

    def __init__(self, confirm: int = 3, cooldown_s: float = 6 * 3600):
        self.confirm = confirm
        self.cooldown_s = cooldown_s
        self.state: Dict[str, dict] = {}

    def update(self, camera_id: str, result: dict, now: Optional[float] = None):
        now = time.time() if now is None else now
        st = self.state.setdefault(camera_id, {"status": None, "count": 0, "last_alarm": {}})
        status = result["status"]
        if status in ("正常", "review", "camera_moved"):
            st["status"], st["count"] = status, 0
            return None
        if st["status"] == status:
            st["count"] += 1
        else:
            st["status"], st["count"] = status, 1
        if st["count"] < self.confirm:
            return None
        last = st["last_alarm"].get(status, 0)
        if now - last < self.cooldown_s:
            return None
        st["last_alarm"][status] = now
        return {"event": result["event"], "level": result["level"], "status": status,
                "camera_id": camera_id, "count": st["count"], "ts": now}


def main() -> int:
    ap = argparse.ArgumentParser(description="F04 参考图比对（RKNN/ONNX 独立推理）")
    ap.add_argument("--backend", choices=["auto", "rknn", "onnx"], default="auto")
    ap.add_argument("--rknn-model", default=str(DEFAULT_RKNN))
    ap.add_argument("--onnx-model", default=str(DEFAULT_ONNX))
    ap.add_argument("--reference", default=None, help="显式参考图路径")
    ap.add_argument("--current", default=None, help="当前图路径")
    ap.add_argument("--bank", default=None, help="参考库 JSON 路径")
    ap.add_argument("--add-reference", default=None, help="新增正常参考图（需要 --bank）")
    ap.add_argument("--meta", default=None, help='JSON，如 {"time":"morning","weather":"sunny"}')
    ap.add_argument("--update-if-normal", action="store_true", help="判正常且高置信时自动入库")
    ap.add_argument("--update-threshold", type=float, default=0.60)
    ap.add_argument("--out", default=None, help="输出 JSON 路径")
    args = ap.parse_args()
    meta = json.loads(args.meta) if args.meta else {}

    bank = ReferenceBank(args.bank) if args.bank else None
    if args.add_reference:
        if bank is None:
            ap.error("--add-reference 需要同时给 --bank")
        entry = bank.add(args.add_reference, meta)
        out = {"added": entry, "bank_size": len(bank.entries)}
        if not args.current:
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0

    if not args.current:
        ap.error("需要 --current，或只做 --add-reference")

    ref_path = args.reference
    if ref_path is None:
        if bank is None:
            ap.error("需要 --reference 或 --bank")
        entry = bank.select(args.current, meta)
        if entry is None:
            raise SystemExit("参考库为空或没有可用参考图")
        ref_path = entry["path"]
        meta = {**entry.get("meta", {}), **meta}

    svc = F04Service(args.rknn_model, args.onnx_model, backend=args.backend)
    try:
        result = svc.compare_paths(ref_path, args.current, meta)
        result["backend"] = svc.backend
        if args.update_if_normal and bank is not None:
            if (result["status"] == "正常" and result["confidence"] >= args.update_threshold
                    and result["margin"] >= 0.15 and result["evidence"]["ssim"] >= 0.55
                    and result["evidence"]["change_area_ratio"] <= 0.30):
                bank.add(args.current, meta)
                result["bank_updated"] = True
    finally:
        svc.close()
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
