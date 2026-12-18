"""
Perceptual and numerical image quality metrics for Phase 10.5.

Each metric function accepts numpy arrays in [0,1] float32 (HxW or HxWxC),
clipped to valid range, and returns a scalar distance.

Dependencies:
  - numpy, scipy (always required)
  - flip-evaluator (FLIP; pip install flip-evaluator)
  - lpips (LPIPS; pip install lpips)
  - DISTS_pytorch (DISTS; pip install DISTS-pytorch)
  - torch (required by LPIPS/DISTS)
  - scikit-image (SSIM/MS-SSIM)

Missing optional dependencies are reported at import time.
Metrics that cannot be computed return None with a logged reason.
"""

from __future__ import annotations

import logging
import os
import sys
import warnings
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependency loading
# ---------------------------------------------------------------------------

_SKIMAGE_AVAILABLE = False
_FLIP_AVAILABLE = False
_LPIPS_AVAILABLE = False
_DISTS_AVAILABLE = False
_TORCH_AVAILABLE = False

try:
    from skimage.metrics import (
        peak_signal_noise_ratio as _skimage_psnr,
        structural_similarity as _skimage_ssim,
    )
    _SKIMAGE_AVAILABLE = True
except ImportError:
    logger.warning("scikit-image not available; SSIM/MS-SSIM will use fallback")

try:
    import torch

    # PyTorch 2.6+ changed weights_only default to True, breaking old .pth files
    # used by LPIPS and DISTS. Patch torch.load to use weights_only=False by default.
    _orig_torch_load = torch.load
    def _patched_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_torch_load(*args, **kwargs)
    torch.load = _patched_torch_load

    _TORCH_AVAILABLE = True
except ImportError:
    logger.warning("torch not available; LPIPS and DISTS disabled")

try:
    import flip_evaluator as flip
    _FLIP_AVAILABLE = True
except ImportError:
    try:
        import flipped as flip
        _FLIP_AVAILABLE = True
    except ImportError:
        logger.warning("FLIP not available; install flip-evaluator")

try:
    if _TORCH_AVAILABLE:
        import lpips as _lpips_module
        _LPIPS_AVAILABLE = True
except ImportError:
    logger.warning("lpips not available; install lpips")

try:
    if _TORCH_AVAILABLE:
        from DISTS_pytorch import DISTS as _DISTS_class
        _DISTS_AVAILABLE = True
except ImportError:
    logger.warning("DISTS_pytorch not available; install DISTS-pytorch")


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

BORDER = 8  # pixels excluded from all metrics for border compatibility


def _crop(img: np.ndarray, border: int = BORDER) -> np.ndarray:
    if border > 0:
        return img[border:-border, border:-border]
    return img


def _to_float32(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img, dtype=np.float32)
    return np.clip(img, 0.0, 1.0)


def _luma(img: np.ndarray) -> np.ndarray:
    """Convert HxWx3 RGB [0,1] to HxW luma using BT.601 coefficients."""
    if img.ndim == 3 and img.shape[2] >= 3:
        return 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]
    return img.squeeze()


# ---------------------------------------------------------------------------
# Numerical metrics
# ---------------------------------------------------------------------------

def psnr_luma(ref: np.ndarray, pred: np.ndarray, border: int = BORDER) -> float:
    """Luma PSNR in dB. Higher is better."""
    r = _crop(_luma(_to_float32(ref)), border)
    p = _crop(_luma(_to_float32(pred)), border)
    mse = float(np.mean((r - p) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10(1.0 / mse))


def psnr_rgb(ref: np.ndarray, pred: np.ndarray, border: int = BORDER) -> float:
    """RGB PSNR in dB. Higher is better."""
    r = _crop(_to_float32(ref), border)
    p = _crop(_to_float32(pred), border)
    mse = float(np.mean((r - p) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10(1.0 / mse))


def ssim(ref: np.ndarray, pred: np.ndarray, border: int = BORDER) -> float | None:
    """SSIM. Higher is better."""
    r = _crop(_to_float32(ref), border)
    p = _crop(_to_float32(pred), border)
    if _SKIMAGE_AVAILABLE:
        channel_axis = 2 if r.ndim == 3 else None
        return float(_skimage_ssim(r, p, data_range=1.0, channel_axis=channel_axis))
    # Fallback: single-channel approximation
    mu_r = np.mean(r)
    mu_p = np.mean(p)
    sig_r = np.std(r)
    sig_p = np.std(p)
    sig_rp = np.mean((r - mu_r) * (p - mu_p))
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float(
        (2 * mu_r * mu_p + c1) * (2 * sig_rp + c2)
        / ((mu_r ** 2 + mu_p ** 2 + c1) * (sig_r ** 2 + sig_p ** 2 + c2))
    )


def ms_ssim(ref: np.ndarray, pred: np.ndarray, border: int = BORDER) -> float | None:
    """MS-SSIM. Higher is better. Requires torch."""
    if not _TORCH_AVAILABLE:
        return None
    try:
        from torchmetrics.image import MultiScaleStructuralSimilarityIndexMeasure
        import torch
        r = _crop(_to_float32(ref), border)
        p = _crop(_to_float32(pred), border)
        if r.ndim == 2:
            r = r[:, :, None]
            p = p[:, :, None]
        # torchmetrics expects NCHW
        t_r = torch.from_numpy(r.transpose(2, 0, 1)[None])
        t_p = torch.from_numpy(p.transpose(2, 0, 1)[None])
        metric = MultiScaleStructuralSimilarityIndexMeasure(data_range=1.0)
        return float(metric(t_p, t_r))
    except Exception as e:
        logger.warning("MS-SSIM failed: %s", e)
        return None


# ---------------------------------------------------------------------------
# FLIP
# ---------------------------------------------------------------------------

def flip_ldr(
    ref: np.ndarray,
    pred: np.ndarray,
    border: int = BORDER,
    pixels_per_degree: float = 67.0,
) -> float | None:
    """
    LDR-FLIP. Lower is better.

    pixels_per_degree=67 corresponds to a 24-inch 1080p display at 70 cm.
    """
    if not _FLIP_AVAILABLE:
        logger.warning("FLIP not available")
        return None

    r = _crop(_to_float32(ref), border)
    p = _crop(_to_float32(pred), border)

    # Ensure HxWx3
    if r.ndim == 2:
        r = np.stack([r, r, r], axis=2)
        p = np.stack([p, p, p], axis=2)

    try:
        # flip-evaluator v1.7 API: evaluate(ref, test, 'LDR', ...)
        # Returns (error_map, mean_float, params_dict)
        _, mean_error, _ = flip.evaluate(
            r, p, "LDR",
            inputsRGB=True,
            applyMagma=False,
            computeMeanError=True,
            parameters={"ppd": pixels_per_degree},
        )
        return float(mean_error)
    except Exception as e:
        logger.warning("FLIP computation failed: %s", e)
        return None


def flip_ldr_map(
    ref: np.ndarray,
    pred: np.ndarray,
    border: int = BORDER,
    pixels_per_degree: float = 67.0,
) -> np.ndarray | None:
    """Return the per-pixel FLIP error map (HxW float32)."""
    if not _FLIP_AVAILABLE:
        return None
    r = _crop(_to_float32(ref), border)
    p = _crop(_to_float32(pred), border)
    if r.ndim == 2:
        r = np.stack([r, r, r], axis=2)
        p = np.stack([p, p, p], axis=2)
    try:
        error_map, _, _ = flip.evaluate(
            r, p, "LDR",
            inputsRGB=True,
            applyMagma=False,
            computeMeanError=True,
            parameters={"ppd": pixels_per_degree},
        )
        return np.asarray(error_map, dtype=np.float32).squeeze()
    except Exception as e:
        logger.warning("FLIP map failed: %s", e)
        return None


# ---------------------------------------------------------------------------
# LPIPS
# ---------------------------------------------------------------------------

_LPIPS_NET: Any = None


def _get_lpips_net(net: str = "alex") -> Any:
    global _LPIPS_NET
    if _LPIPS_NET is None and _LPIPS_AVAILABLE:
        import lpips
        _LPIPS_NET = lpips.LPIPS(net=net)
        _LPIPS_NET.eval()
    return _LPIPS_NET


def lpips_distance(
    ref: np.ndarray,
    pred: np.ndarray,
    border: int = BORDER,
    net: str = "alex",
) -> float | None:
    """
    LPIPS perceptual distance. Lower is better.

    Uses AlexNet backbone by default (lpips v0.1+, backbone=alex, pretrained).
    Input: HxWx3 float32 [0,1] sRGB.
    """
    if not _LPIPS_AVAILABLE:
        logger.warning("LPIPS not available")
        return None
    import torch

    r = _crop(_to_float32(ref), border)
    p = _crop(_to_float32(pred), border)
    if r.ndim == 2:
        r = np.stack([r, r, r], axis=2)
        p = p[:, :, None] if p.ndim == 2 else p
        p = np.stack([p[:, :, 0], p[:, :, 0], p[:, :, 0]], axis=2)

    # LPIPS expects NCHW in [-1, 1]
    def to_tensor(arr: np.ndarray) -> "torch.Tensor":
        t = torch.from_numpy(arr.transpose(2, 0, 1)[None]).float()
        return t * 2.0 - 1.0

    try:
        net_model = _get_lpips_net(net)
        with torch.no_grad():
            d = net_model(to_tensor(r), to_tensor(p))
        return float(d.item())
    except Exception as e:
        logger.warning("LPIPS failed: %s", e)
        return None


# ---------------------------------------------------------------------------
# DISTS
# ---------------------------------------------------------------------------

_DISTS_MODEL: Any = None


def _get_dists_model() -> Any:
    global _DISTS_MODEL
    if _DISTS_MODEL is None and _DISTS_AVAILABLE:
        _DISTS_MODEL = _DISTS_class()
        _DISTS_MODEL.eval()
    return _DISTS_MODEL


def dists_distance(
    ref: np.ndarray,
    pred: np.ndarray,
    border: int = BORDER,
) -> float | None:
    """
    DISTS structure-and-texture distance. Lower is better.

    Input: HxWx3 float32 [0,1] sRGB.
    """
    if not _DISTS_AVAILABLE:
        logger.warning("DISTS not available")
        return None
    import torch

    r = _crop(_to_float32(ref), border)
    p = _crop(_to_float32(pred), border)
    if r.ndim == 2:
        r = np.stack([r, r, r], axis=2)
        p = np.stack([p, p, p], axis=2)

    # DISTS expects NCHW in [0,1]
    def to_tensor(arr: np.ndarray) -> "torch.Tensor":
        return torch.from_numpy(arr.transpose(2, 0, 1)[None]).float()

    try:
        model = _get_dists_model()
        with torch.no_grad():
            d = model(to_tensor(r), to_tensor(p))
        return float(d.item())
    except Exception as e:
        logger.warning("DISTS failed: %s", e)
        return None


# ---------------------------------------------------------------------------
# Edge and artifact metrics
# ---------------------------------------------------------------------------

def edge_rmse(ref: np.ndarray, pred: np.ndarray, border: int = BORDER, threshold: float = 0.05) -> float:
    """
    RMSE restricted to edge pixels (defined by gradient of reference luma).
    Lower is better.
    """
    r = _crop(_to_float32(ref), border)
    p = _crop(_to_float32(pred), border)
    r_l = _luma(r) if r.ndim == 3 else r
    p_l = _luma(p) if p.ndim == 3 else p

    gx = np.abs(np.diff(r_l, axis=1, prepend=r_l[:, :1]))
    gy = np.abs(np.diff(r_l, axis=0, prepend=r_l[:1, :]))
    edge_mask = (np.maximum(gx, gy) > threshold)

    if edge_mask.sum() == 0:
        return 0.0
    err = (r_l - p_l)[edge_mask]
    return float(np.sqrt(np.mean(err ** 2)))


def flat_region_rmse(ref: np.ndarray, pred: np.ndarray, border: int = BORDER, threshold: float = 0.02) -> float:
    """
    RMSE restricted to flat (non-edge) pixels. Lower is better.
    """
    r = _crop(_to_float32(ref), border)
    p = _crop(_to_float32(pred), border)
    r_l = _luma(r) if r.ndim == 3 else r
    p_l = _luma(p) if p.ndim == 3 else p

    gx = np.abs(np.diff(r_l, axis=1, prepend=r_l[:, :1]))
    gy = np.abs(np.diff(r_l, axis=0, prepend=r_l[:1, :]))
    flat_mask = (np.maximum(gx, gy) <= threshold)

    if flat_mask.sum() == 0:
        return 0.0
    err = (r_l - p_l)[flat_mask]
    return float(np.sqrt(np.mean(err ** 2)))


def ringing_measure(ref: np.ndarray, pred: np.ndarray, border: int = BORDER) -> float:
    """
    Measure of ringing: mean absolute deviation of pred from ref in regions
    where ref has low local variance but pred has high local variance.
    Lower is better.
    """
    r = _crop(_to_float32(ref), border)
    p = _crop(_to_float32(pred), border)
    r_l = _luma(r) if r.ndim == 3 else r
    p_l = _luma(p) if p.ndim == 3 else p

    # Local variance via 5x5 window
    from scipy.ndimage import uniform_filter
    r_mean = uniform_filter(r_l, 5)
    r_sq_mean = uniform_filter(r_l ** 2, 5)
    r_var = np.maximum(r_sq_mean - r_mean ** 2, 0.0)

    p_mean = uniform_filter(p_l, 5)
    p_sq_mean = uniform_filter(p_l ** 2, 5)
    p_var = np.maximum(p_sq_mean - p_mean ** 2, 0.0)

    # Ringing candidate: flat in ref, high variation in pred
    ringing_mask = (r_var < 1e-4) & (p_var > 4e-4)
    if ringing_mask.sum() == 0:
        return 0.0
    return float(np.mean(np.abs(p_l - r_l)[ringing_mask]))


def overshoot_undershoot(ref: np.ndarray, pred: np.ndarray, border: int = BORDER) -> dict:
    """
    Measure overshoot and undershoot near edges.
    Returns {'overshoot': float, 'undershoot': float}. Lower is better.
    """
    r = _crop(_to_float32(ref), border)
    p = _crop(_to_float32(pred), border)
    r_l = _luma(r) if r.ndim == 3 else r
    p_l = _luma(p) if p.ndim == 3 else p

    diff = p_l - r_l
    overshoot = float(np.mean(np.maximum(diff, 0.0)))
    undershoot = float(np.mean(np.maximum(-diff, 0.0)))
    return {"overshoot": overshoot, "undershoot": undershoot}


def gradient_error(ref: np.ndarray, pred: np.ndarray, border: int = BORDER) -> float:
    """
    Mean absolute gradient error (luma). Lower is better.
    """
    r = _crop(_to_float32(ref), border)
    p = _crop(_to_float32(pred), border)
    r_l = _luma(r) if r.ndim == 3 else r
    p_l = _luma(p) if p.ndim == 3 else p

    gx_r = np.diff(r_l, axis=1, prepend=r_l[:, :1])
    gy_r = np.diff(r_l, axis=0, prepend=r_l[:1, :])
    gx_p = np.diff(p_l, axis=1, prepend=p_l[:, :1])
    gy_p = np.diff(p_l, axis=0, prepend=p_l[:1, :])

    return float(np.mean(np.abs(gx_r - gx_p) + np.abs(gy_r - gy_p)))


# ---------------------------------------------------------------------------
# Metric availability report
# ---------------------------------------------------------------------------

def metric_availability() -> dict:
    return {
        "psnr_luma": True,
        "psnr_rgb": True,
        "ssim": True,
        "ms_ssim": _TORCH_AVAILABLE,
        "flip": _FLIP_AVAILABLE,
        "lpips": _LPIPS_AVAILABLE,
        "dists": _DISTS_AVAILABLE,
        "edge_rmse": True,
        "flat_region_rmse": True,
        "ringing": True,
        "overshoot_undershoot": True,
        "gradient_error": True,
    }


def compute_all(
    ref: np.ndarray,
    pred: np.ndarray,
    border: int = BORDER,
    skip_slow: bool = False,
) -> dict:
    """
    Compute all available metrics for a single image pair.

    Args:
        ref:  HxWx3 or HxW float32 [0,1] reference image.
        pred: HxWx3 or HxW float32 [0,1] predicted image.
        border: pixels to exclude from all metrics.
        skip_slow: if True, skip LPIPS and DISTS.
    """
    results: dict[str, Any] = {}

    results["psnr_luma"] = psnr_luma(ref, pred, border)
    results["psnr_rgb"] = psnr_rgb(ref, pred, border)
    results["ssim"] = ssim(ref, pred, border)
    results["ms_ssim"] = ms_ssim(ref, pred, border)
    results["flip"] = flip_ldr(ref, pred, border)
    if not skip_slow:
        results["lpips"] = lpips_distance(ref, pred, border)
        results["dists"] = dists_distance(ref, pred, border)
    else:
        results["lpips"] = None
        results["dists"] = None
    results["edge_rmse"] = edge_rmse(ref, pred, border)
    results["flat_region_rmse"] = flat_region_rmse(ref, pred, border)
    results["ringing"] = ringing_measure(ref, pred, border)
    ov = overshoot_undershoot(ref, pred, border)
    results["overshoot"] = ov["overshoot"]
    results["undershoot"] = ov["undershoot"]
    results["gradient_error"] = gradient_error(ref, pred, border)

    return results
