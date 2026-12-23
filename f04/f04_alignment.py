"""Shared, torch-free F04 registration for training, export and serving.

P0 upgraded version:
1. CLAHE illumination normalization before ORB extraction.
2. Optional background-only mask (excludes the BeiDou terminal ROI) so heavy
   occlusion/removal/foil shielding does not corrupt homography estimation,
   with automatic full-frame fallback when background texture is sparse.
3. USAC_MAGSAC (with RANSAC fallback) + geometric sanity checks on H
   (convexity, orientation, scale ratio, area ratio) to prevent warped artifacts.
4. Reusable feature extraction helper for ReferenceBank caching.
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

ROI = (0.15, 0.03, 0.85, 0.98)
CROP_SIZE = 256
WORK_WIDTH = 640

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
_USAC_METHOD = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)


def crop_roi(img, roi=ROI):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = int(w * roi[0]), int(h * roi[1]), int(w * roi[2]), int(h * roi[3])
    return img[y1:y2, x1:x2].copy()


def _preprocess_gray(bgr: np.ndarray, work_width: int = WORK_WIDTH, use_clahe: bool = True) -> np.ndarray:
    h, w = bgr.shape[:2]
    rs = (work_width, max(1, int(h * float(work_width) / max(w, 1))))
    gray = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), rs, interpolation=cv2.INTER_AREA)
    if use_clahe:
        gray = _CLAHE.apply(gray)
    return gray


def build_background_mask(shape_hw: Tuple[int, int], roi=ROI, shrink_ratio: float = 0.05) -> np.ndarray:
    """Create a 0/255 mask that keeps background structures and masks out the terminal ROI."""
    h, w = shape_hw
    mask = np.full((h, w), 255, dtype=np.uint8)
    rw = roi[2] - roi[0]
    rh = roi[3] - roi[1]
    x1 = max(0, int(w * (roi[0] + rw * shrink_ratio)))
    y1 = max(0, int(h * (roi[1] + rh * shrink_ratio)))
    x2 = min(w, int(w * (roi[2] - rw * shrink_ratio)))
    y2 = min(h, int(h * (roi[3] - rh * shrink_ratio)))
    mask[y1:y2, x1:x2] = 0
    return mask


def extract_orb_features(
    bgr: np.ndarray,
    nfeatures: int = 4000,
    work_width: int = WORK_WIDTH,
    use_clahe: bool = True,
    mask: Optional[np.ndarray] = None,
):
    """Extract ORB keypoints & descriptors on a normalized working-resolution grayscale image."""
    gray = _preprocess_gray(bgr, work_width=work_width, use_clahe=use_clahe)
    if mask is not None and mask.shape[:2] != gray.shape[:2]:
        mask = cv2.resize(mask, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
    orb = cv2.ORB_create(nfeatures=nfeatures)
    kp, desc = orb.detectAndCompute(gray, mask)
    return kp, desc, gray.shape[::-1]  # (work_w, work_h)


def validate_homography(
    H: np.ndarray,
    shape_wh: Tuple[int, int],
    scale_range: Tuple[float, float] = (0.65, 1.50),
    area_range: Tuple[float, float] = (0.55, 1.80),
) -> Tuple[bool, str]:
    """Check whether H is geometrically plausible and free of severe projective distortion."""
    if H is None or H.shape != (3, 3) or not np.isfinite(H).all():
        return False, "non_finite"
    if abs(float(H[2, 2])) < 1e-9:
        return False, "degenerate_scale"
    Hn = H / H[2, 2]
    det_lin = float(np.linalg.det(Hn[:2, :2]))
    if det_lin <= 0:
        return False, "orientation_flip"

    w, h = shape_wh
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners, Hn).reshape(-1, 2)
    if not np.isfinite(warped).all():
        return False, "warped_non_finite"
    if not cv2.isContourConvex(warped.astype(np.float32)):
        return False, "non_convex"

    orig_area = float(w * h)
    warped_area = abs(float(cv2.contourArea(warped.astype(np.float32))))
    area_ratio = warped_area / max(orig_area, 1.0)
    if not (area_range[0] <= area_ratio <= area_range[1]):
        return False, f"area_ratio_{area_ratio:.2f}"

    top_w = float(np.linalg.norm(warped[1] - warped[0])) / max(w, 1)
    bot_w = float(np.linalg.norm(warped[2] - warped[3])) / max(w, 1)
    left_h = float(np.linalg.norm(warped[3] - warped[0])) / max(h, 1)
    right_h = float(np.linalg.norm(warped[2] - warped[1])) / max(h, 1)
    for r in (top_w, bot_w, left_h, right_h):
        if not (scale_range[0] <= r <= scale_range[1]):
            return False, f"edge_scale_{r:.2f}"
    return True, "ok"


def _match_and_estimate(k1, d1, k2, d2, work_wh: Tuple[int, int], ratio_thresh: float = 0.75):
    meta = {
        "aligned": False,
        "matches": 0,
        "inliers": 0,
        "inlier_ratio": 0.0,
        "homography_ok": False,
        "h_check": "not_run",
    }
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return None, meta

    knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [pair[0] for pair in knn if len(pair) == 2 and pair[0].distance < ratio_thresh * pair[1].distance]
    meta["matches"] = len(good)
    if len(good) < 12:
        meta["h_check"] = "insufficient_matches"
        return None, meta

    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(dst, src, _USAC_METHOD, 5.0)
    inliers = int(mask.sum()) if mask is not None else 0
    meta["inliers"] = inliers
    meta["inlier_ratio"] = round(inliers / max(len(good), 1), 4)
    if inliers < 8:
        meta["h_check"] = "insufficient_inliers"
        return None, meta

    ok, reason = validate_homography(H, work_wh)
    meta["h_check"] = reason
    if not ok:
        return None, meta

    meta["homography_ok"] = True
    meta["aligned"] = True
    return H, meta


def align_arrays(
    ref,
    cur,
    roi=ROI,
    size=CROP_SIZE,
    use_bg_mask: bool = True,
    use_clahe: bool = True,
):
    """Register current to reference; keep H in original-image coordinates.

    Strategy:
    1. First try background-only ORB matching (masking out the terminal ROI) with
       CLAHE illumination normalization and USAC_MAGSAC + homography geometry check.
    2. If the background region lacks enough texture/matches, fall back to full-frame
       matching (still gated by homography geometry check).
    3. If both fail, return unwarped crops with aligned=False so the decision layer
       triggers review instead of treating misalignment as equipment damage.
    """
    h, w = ref.shape[:2]
    if cur.shape[:2] != (h, w):
        cur = cv2.resize(cur, (w, h))

    g1 = _preprocess_gray(ref, work_width=WORK_WIDTH, use_clahe=use_clahe)
    g2 = _preprocess_gray(cur, work_width=WORK_WIDTH, use_clahe=use_clahe)
    work_h, work_w = g1.shape[:2]
    orb = cv2.ORB_create(nfeatures=4000)

    H = None
    meta = {
        "aligned": False,
        "matches": 0,
        "inliers": 0,
        "inlier_ratio": 0.0,
        "homography_ok": False,
        "h_check": "not_run",
        "align_mode": "none",
    }

    # Pass 1: Background-only mask (robust when the terminal itself is occluded/removed/shielded)
    if use_bg_mask:
        bg_mask = build_background_mask((work_h, work_w), roi=roi)
        # Only attempt masked matching if background occupies at least 10% of the frame
        if float((bg_mask > 0).mean()) >= 0.10:
            k1_bg, d1_bg = orb.detectAndCompute(g1, bg_mask)
            k2_bg, d2_bg = orb.detectAndCompute(g2, bg_mask)
            H_bg, meta_bg = _match_and_estimate(k1_bg, d1_bg, k2_bg, d2_bg, (work_w, work_h))
            if meta_bg["aligned"]:
                H = H_bg
                meta = {**meta_bg, "align_mode": "bg_mask"}
            else:
                meta = {**meta_bg, "align_mode": "bg_mask_failed"}

    # Pass 2: Full-frame fallback when background has too little texture (e.g., open sea/sky)
    if H is None:
        k1, d1 = orb.detectAndCompute(g1, None)
        k2, d2 = orb.detectAndCompute(g2, None)
        H_full_try, meta_full = _match_and_estimate(k1, d1, k2, d2, (work_w, work_h))
        if meta_full["aligned"]:
            H = H_full_try
            meta = {**meta_full, "align_mode": "full_frame_fallback" if use_bg_mask else "full_frame"}
        elif meta_full["matches"] >= meta["matches"]:
            meta = {**meta_full, "align_mode": "failed"}

    warped = cur
    if H is not None:
        scale = np.diag([work_w / float(w), work_h / float(h), 1.0])
        H_full = np.linalg.inv(scale) @ H @ scale
        warped = cv2.warpPerspective(cur, H_full, (w, h), borderMode=cv2.BORDER_REPLICATE)

    rc = cv2.resize(crop_roi(ref, roi), (size, size), interpolation=cv2.INTER_AREA)
    cc = cv2.resize(crop_roi(warped, roi), (size, size), interpolation=cv2.INTER_AREA)
    return rc, cc, meta
