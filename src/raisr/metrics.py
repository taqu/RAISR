"""Image quality metrics (data range 1.0)."""
from __future__ import annotations

import math

import numpy as np
from skimage.metrics import structural_similarity

from .color import luma


def _crop(a: np.ndarray, border: int) -> np.ndarray:
    if border <= 0:
        return a
    if a.shape[0] <= 2 * border or a.shape[1] <= 2 * border:
        raise ValueError(f"border {border} too large for image {a.shape[:2]}")
    return a[border:-border, border:-border]


def compute_metrics(pred: np.ndarray, gt: np.ndarray, border: int = 0) -> dict[str, float]:
    p = _crop(np.asarray(pred, dtype=np.float64), border)
    g = _crop(np.asarray(gt, dtype=np.float64), border)
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {g.shape}")
    err = p - g
    mse = float(np.mean(err * err))
    win = min(7, min(p.shape[:2]) | 1)
    if win % 2 == 0:
        win -= 1
    ssim = structural_similarity(p, g, data_range=1.0, win_size=win,
                                 channel_axis=2 if p.ndim == 3 else None)
    return dict(psnr=float("inf") if mse == 0 else 10 * math.log10(1.0 / mse),
                ssim=float(ssim), mae=float(np.mean(np.abs(err))), rmse=math.sqrt(mse),
                max_abs_error=float(np.max(np.abs(err))))


def evaluate_pair(pred_rgb: np.ndarray, gt_rgb: np.ndarray, border: int) -> dict[str, dict[str, float]]:
    """Luma/RGB x full/border-cropped metrics."""
    out = {}
    for dom, (p, g) in dict(luma=(luma(pred_rgb), luma(gt_rgb)), rgb=(pred_rgb, gt_rgb)).items():
        out[f"{dom}_full"] = compute_metrics(p, g, 0)
        out[f"{dom}_border"] = compute_metrics(p, g, border)
    return out
