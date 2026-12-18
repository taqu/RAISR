"""
FLIP evaluation wrapper for Phase 10.5.

Records implementation version, display configuration, and evaluation region.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

FLIP_VERSION = "unknown"
FLIP_BACKEND = "none"

try:
    import flip_evaluator as flip
    FLIP_BACKEND = "flip-evaluator"
    FLIP_VERSION = "1.7"
    _FLIP_AVAILABLE = True
except ImportError:
    try:
        import flipped as flip
        FLIP_BACKEND = "flipped"
        _FLIP_AVAILABLE = True
    except ImportError:
        _FLIP_AVAILABLE = False


# Display configuration
# Reference: 24-inch 1080p monitor at 70 cm viewing distance.
# ppd ≈ display_width_px / (2 * viewing_distance_cm * tan(0.5°))
# For 24" at 70cm: ~67 ppd
DEFAULT_PPD = 67.0
DISPLAY_CONFIG = {
    "display_diagonal_inches": 24,
    "display_resolution": "1920x1080",
    "viewing_distance_cm": 70,
    "pixels_per_degree": DEFAULT_PPD,
    "color_space": "sRGB",
    "note": "Reference display configuration for gaming monitor at 70cm",
}


def compute_flip(
    reference: np.ndarray,
    test: np.ndarray,
    pixels_per_degree: float = DEFAULT_PPD,
    border: int = 8,
) -> dict[str, Any]:
    """
    Compute LDR-FLIP between reference and test images.

    Args:
        reference: HxWx3 float32 [0,1] sRGB reference.
        test:      HxWx3 float32 [0,1] sRGB test image.
        pixels_per_degree: display ppd for the FLIP spatial filter.
        border: pixels to crop before evaluation.

    Returns dict with:
        mean, median, p5, p25, p75, p95, error_map (if available), config.
    """
    if not _FLIP_AVAILABLE:
        return {
            "mean": None,
            "median": None,
            "status": "UNAVAILABLE",
            "reason": "flip-evaluator package not installed",
        }

    # Crop border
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

    try:
        # flip-evaluator API: evaluate(reference, test, 'LDR', ...)
        # Returns (error_map HxWx1, mean_error float, params dict)
        error_map_raw, mean_error, params = flip.evaluate(
            ref, tst, "LDR",
            inputsRGB=True,
            applyMagma=False,
            computeMeanError=True,
            parameters={"ppd": pixels_per_degree},
        )
        error_map = np.asarray(error_map_raw, dtype=np.float32).squeeze()
        vals = error_map.ravel()
        result = {
            "mean": float(mean_error),
            "median": float(np.median(vals)),
            "p5": float(np.percentile(vals, 5)),
            "p25": float(np.percentile(vals, 25)),
            "p75": float(np.percentile(vals, 75)),
            "p95": float(np.percentile(vals, 95)),
            "status": "OK",
            "backend": FLIP_BACKEND,
            "version": FLIP_VERSION,
            "pixels_per_degree": float(params.get("ppd", pixels_per_degree)),
            "border": border,
            "image_shape": list(ref.shape[:2]),
        }
        return result
    except Exception as e:
        return {
            "mean": None,
            "median": None,
            "status": "FAILED",
            "reason": str(e),
        }


def flip_config() -> dict:
    return {
        "backend": FLIP_BACKEND,
        "version": FLIP_VERSION,
        "available": _FLIP_AVAILABLE,
        "default_pixels_per_degree": DEFAULT_PPD,
        "display_config": DISPLAY_CONFIG,
        "color_input": "sRGB_gamma_[0,1]",
        "evaluation_mode": "LDR-FLIP",
        "border_exclusion": 8,
    }
