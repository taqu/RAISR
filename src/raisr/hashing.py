"""Feature quantization and the canonical hash / filter-id layout.

hash_id   = (angle_bin * S + strength_bin) * C + coherence_bin
filter_id = hash_id * pixel_types + pixel_type
Threshold convention (training == inference): bin = searchsorted(t, v, 'right'),
i.e. a value equal to a threshold falls into the UPPER bin.
"""
from __future__ import annotations

import numpy as np

from .config import FeatureConfig


def quantize_angle(theta: np.ndarray, angle_bins: int) -> np.ndarray:
    theta = np.asarray(theta, dtype=np.float64)
    if np.any(theta < 0) or np.any(theta > np.pi):
        raise ValueError("angle must be normalized to [0, pi)")
    b = (theta / np.pi * angle_bins).astype(np.int64)
    return np.minimum(b, angle_bins - 1)


def quantize_thresholds(values: np.ndarray, thresholds) -> np.ndarray:
    return np.searchsorted(np.asarray(thresholds, dtype=np.float64), values, side="right").astype(np.int64)


def quantize_features(angle, strength, coherence, cfg: FeatureConfig):
    return (quantize_angle(angle, cfg.angle_bins),
            quantize_thresholds(strength, cfg.strength_thresholds),
            quantize_thresholds(coherence, cfg.coherence_thresholds))


def hash_id(angle_bin, strength_bin, coherence_bin, cfg: FeatureConfig):
    return (angle_bin * cfg.strength_bins + strength_bin) * cfg.coherence_bins + coherence_bin


def filter_id(hash_ids, pixel_type, pixel_types: int):
    return hash_ids * pixel_types + pixel_type


def unravel_filter_id(fid, cfg: FeatureConfig, pixel_types: int):
    """Inverse of the layout: returns (angle, strength, coherence, pixel_type)."""
    fid = np.asarray(fid)
    pt = fid % pixel_types
    h = fid // pixel_types
    c = h % cfg.coherence_bins
    h = h // cfg.coherence_bins
    s = h % cfg.strength_bins
    a = h // cfg.strength_bins
    return a, s, c, pt
