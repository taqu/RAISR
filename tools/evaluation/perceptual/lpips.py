"""
LPIPS wrapper for Phase 10.5.

Reference: https://github.com/richzhang/PerceptualSimilarity
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

LPIPS_NET = "alex"
LPIPS_VERSION = "unknown"

_LPIPS_AVAILABLE = False
_TORCH_AVAILABLE = False

try:
    import torch
    # Patch for PyTorch 2.6+ weights_only default change
    _orig_load = torch.load
    def _patched_load(*a, **kw):
        kw.setdefault("weights_only", False)
        return _orig_load(*a, **kw)
    torch.load = _patched_load
    _TORCH_AVAILABLE = True
except ImportError:
    logger.warning("torch not available; LPIPS disabled")

try:
    if _TORCH_AVAILABLE:
        import lpips as _lpips_module
        if hasattr(_lpips_module, "__version__"):
            LPIPS_VERSION = _lpips_module.__version__
        _LPIPS_AVAILABLE = True
except ImportError:
    logger.warning("lpips not installed; run: pip install lpips")

_NET_INSTANCE: Any = None


def _get_net() -> Any:
    global _NET_INSTANCE
    if _NET_INSTANCE is None and _LPIPS_AVAILABLE:
        import lpips
        _NET_INSTANCE = lpips.LPIPS(net=LPIPS_NET)
        _NET_INSTANCE.eval()
    return _NET_INSTANCE


def compute_lpips(
    reference: np.ndarray,
    test: np.ndarray,
    border: int = 8,
) -> dict[str, Any]:
    """
    Compute LPIPS distance between reference and test.

    Args:
        reference: HxWx3 float32 [0,1] sRGB.
        test:      HxWx3 float32 [0,1] sRGB.
        border:    pixels to exclude.

    Returns dict with distance (lower is better) and config.
    """
    if not _LPIPS_AVAILABLE:
        return {
            "distance": None,
            "status": "UNAVAILABLE",
            "reason": "lpips not installed",
        }

    import torch

    if border > 0:
        ref = reference[border:-border, border:-border]
        tst = test[border:-border, border:-border]
    else:
        ref = reference
        tst = test

    ref = np.clip(np.asarray(ref, dtype=np.float32), 0.0, 1.0)
    tst = np.clip(np.asarray(tst, dtype=np.float32), 0.0, 1.0)

    if ref.ndim == 2:
        ref = np.stack([ref, ref, ref], axis=2)
        tst = np.stack([tst, tst, tst], axis=2)

    # LPIPS expects NCHW float32 in [-1, 1]
    def to_tensor(arr: np.ndarray) -> "torch.Tensor":
        t = torch.from_numpy(arr.transpose(2, 0, 1)[None]).float()
        return t * 2.0 - 1.0

    try:
        net = _get_net()
        with torch.no_grad():
            d = net(to_tensor(ref), to_tensor(tst))
        return {
            "distance": float(d.item()),
            "status": "OK",
            "net": LPIPS_NET,
            "version": LPIPS_VERSION,
            "border": border,
            "image_shape": list(ref.shape[:2]),
            "normalization": "[-1,1] from [0,1]",
        }
    except Exception as e:
        return {
            "distance": None,
            "status": "FAILED",
            "reason": str(e),
        }


def lpips_config() -> dict:
    return {
        "available": _LPIPS_AVAILABLE,
        "version": LPIPS_VERSION,
        "net": LPIPS_NET,
        "pretrained": True,
        "input_normalization": "linear_[-1,1]",
        "border_exclusion": 8,
        "note": "No silent resize; full-resolution evaluation",
    }
