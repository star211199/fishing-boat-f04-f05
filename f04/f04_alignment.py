"""Shared, torch-free F04 registration for training, export and serving."""
from __future__ import annotations

import cv2
import numpy as np

ROI = (0.15, 0.03, 0.85, 0.98)
CROP_SIZE = 256


def crop_roi(img, roi=ROI):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = int(w * roi[0]), int(h * roi[1]), int(w * roi[2]), int(h * roi[3])
    return img[y1:y2, x1:x2].copy()


def align_arrays(ref, cur, roi=ROI, size=CROP_SIZE):
    """Register current to reference; keep H in original-image coordinates.

    ORB uses a 640-wide working image. Its homography maps working pixels,
    so conjugate by the *actual* resize scales before warping the full image.
    An unregistrable pair still returns crops, but aligned=False lets the
    decision layer request review instead of treating it as equipment damage.
    """
    h, w = ref.shape[:2]
    if cur.shape[:2] != (h, w):
        cur = cv2.resize(cur, (w, h))
    rs = (640, max(1, int(h * 640.0 / w)))
    g1 = cv2.resize(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), rs)
    g2 = cv2.resize(cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY), rs)
    orb = cv2.ORB_create(nfeatures=4000)
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    meta = {"aligned": False, "matches": 0, "homography_ok": False, "inliers": 0}
    warped = cur
    if d1 is not None and d2 is not None and len(k1) >= 8 and len(k2) >= 8:
        knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
        good = [pair[0] for pair in knn if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
        meta["matches"] = len(good)
        if len(good) >= 12:
            src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            H, mask = cv2.findHomography(dst, src, cv2.RANSAC, 5.0)
            meta["inliers"] = int(mask.sum()) if mask is not None else 0
            if H is not None and np.isfinite(H).all() and meta["inliers"] >= 8:
                scale = np.diag([rs[0] / w, rs[1] / h, 1.0])
                H_full = np.linalg.inv(scale) @ H @ scale
                warped = cv2.warpPerspective(cur, H_full, (w, h), borderMode=cv2.BORDER_REPLICATE)
                meta["aligned"] = meta["homography_ok"] = True
    rc = cv2.resize(crop_roi(ref, roi), (size, size), interpolation=cv2.INTER_AREA)
    cc = cv2.resize(crop_roi(warped, roi), (size, size), interpolation=cv2.INTER_AREA)
    return rc, cc, meta
