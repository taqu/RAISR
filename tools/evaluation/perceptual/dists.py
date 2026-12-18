"""
DISTS wrapper for Phase 10.5.

Reference: https://github.com/dingkeyan93/DISTS
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

DISTS_VERSION = "unknown"

_DISTS_AVAILABLE = False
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
    logger.warning("torch not available; DISTS disabled")

try:
    if _TORCH_AVAILABLE:
        from DISTS_pytorch import DISTS as _DISTS_class
        _DISTS_AVAILABLE = True
except ImportError:
    logger.warning("DISTS_pytorch not installed; run: pip install DISTS-pytorch")

_MODEL_INSTANCE: Any = None


def _get_model() -> Any:
    global _MODEL_INSTANCE
    if _MODEL_INSTANCE is None and _DISTS_AVAILABLE:
        _MODEL_INSTANCE = _DISTS_class()
        _MODEL_INSTANCE.eval()
    return _MODEL_INSTANCE


def compute_dists(
    reference: np.ndarray,
    test: np.ndarray,
    border: int = 8,
) -> dict[str, Any]:
    """
    Compute DISTS distance between reference and test.

    Args:
        reference: HxWx3 float32 [0,1] sRGB.
        test:      HxWx3 float32 [0,1] sRGB.
        border:    pixels to exclude.

    Returns dict with distance (lower is better).
    """
    if not _DISTS_AVAILABLE:
        return {
            "distance": None,
            "status": "UNAVAILABLE",
            "reason": "DISTS_pytorch not installed",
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

    # DISTS expects NCHW float32 in [0,1]
    def to_tensor(arr: np.ndarray) -> "torch.Tensor":
        return torch.from_numpy(arr.transpose(2, 0, 1)[None]).float()

    try:
        model = _get_model()
        with torch.no_grad():
            d = model(to_tensor(ref), to_tensor(tst))
        return {
            "distance": float(d.item()),
            "status": "OK",
            "version": DISTS_VERSION,
            "border": border,
            "image_shape": list(ref.shape[:2]),
            "normalization": "[0,1]",
        }
    except Exception as e:
        return {
            "distance": None,
            "status": "FAILED",
            "reason": str(e),
        }


def dists_config() -> dict:
    return {
        "available": _DISTS_AVAILABLE,
        "version": DISTS_VERSION,
        "input_normalization": "[0,1]",
        "border_exclusion": 8,
        "note": "Structure and texture similarity; not a direct preference predictor",
    }
