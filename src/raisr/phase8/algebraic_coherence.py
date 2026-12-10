"""H3: direct coherence-bin classification without sqrt or division.

c = (sqrt l1 - sqrt l2)/(sqrt l1 + sqrt l2),  r = (l1 - l2)/(l1 + l2) = sqrt(disc)/tr = 2c/(1 + c^2)  (monotone in c on [0,1]).
c >= tau  <=>  sqrt(disc)/tr >= 2 tau/(1 + tau^2)  <=>  disc >= K tr^2,   K = (2 tau/(1 + tau^2))^2     (tr > 0)
Rounding-clamped l2 (disc > tr^2): reference coherence is exactly 1 and K <= 1, so the inequality holds as well (consistent).
Flat tensors are handled outside (reference quantises coherence 0 => #{tau <= 0}).
"""
from __future__ import annotations

import numpy as np


def transform_coherence_threshold(threshold: float) -> float:
    tau = float(threshold)
    if not 0.0 <= tau <= 1.0:
        raise ValueError(f"invalid coherence threshold {threshold!r}: must lie in [0, 1]")
    ratio = 2.0 * tau / (1.0 + tau * tau)
    return ratio * ratio


def transformed_thresholds(thresholds, dtype=np.float64) -> list:
    """Offline generation: computed in FP64 from the ORIGINAL threshold, then rounded once to the shader representation."""
    return [np.dtype(dtype).type(transform_coherence_threshold(t)) for t in thresholds]


def classify_coherence(tr, disc, thresholds, flat=None):
    tr = np.asarray(tr)
    if len(thresholds) == 0:
        return np.zeros(tr.shape, dtype=np.int64)
    ks = transformed_thresholds(thresholds, tr.dtype)
    tr2 = tr * tr                                   # shared sub-expression (rounded once)
    out = np.zeros(tr.shape, dtype=np.int64)
    for k in ks:
        out += disc >= k * tr2
    if flat is not None:
        out = np.where(flat, sum(1 for t in thresholds if t <= 0), out)
    return out


def margin(tr, disc, tau):
    k = tr.dtype.type(transform_coherence_threshold(tau))
    return disc - k * (tr * tr)


def margin_error_bound(tr, disc, tau, eps=2.0 ** -24):
    """eps (4 disc + 5 K tr^2): disc as for strength; K rounded to FP32 (rel eps), tr^2 (rel 3 eps), product (rel eps)."""
    k = transform_coherence_threshold(tau)
    return eps * (4.0 * disc + 5.0 * k * tr * tr)
