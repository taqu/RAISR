"""R64 (FP64 mathematical) and R32 (shader-like FP32) reference features and hashes on supplied tensors.

R64 evaluates the existing definitions in FP64 (same code path as src/raisr/structure_tensor.py::eigen_analysis, without the raise).
R32 repeats shaders/RAISRHash.hlsli::ComputeFeatures operation by operation in FP32 (no FMA contraction is reproduced; numpy's float32
atan2/sqrt are libm results, NOT GPU instructions). The GPU H0 shader remains the primary regression reference (R-GPU).
Thresholds: R64 uses the FP64 values; R32 rounds them to FP32 (as the generated shader constants do).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .degeneracy import DegeneracyPolicy


@dataclass(frozen=True)
class HashSpec:
    angle_bins: int
    strength_thresholds: tuple[float, ...]
    coherence_thresholds: tuple[float, ...]
    policy: DegeneracyPolicy = DegeneracyPolicy()
    source: str = "UNSPECIFIED"          # e.g. "SYNTHETIC test thresholds" or "model:<sha256>"

    @property
    def strength_bins(self) -> int:
        return len(self.strength_thresholds) + 1

    @property
    def coherence_bins(self) -> int:
        return len(self.coherence_thresholds) + 1

    @property
    def hash_count(self) -> int:
        return self.angle_bins * self.strength_bins * self.coherence_bins

    def combine(self, a, s, c):
        return (np.asarray(a, np.int64) * self.strength_bins + np.asarray(s, np.int64)) * self.coherence_bins + np.asarray(c, np.int64)


def count_ge(values, thresholds, dtype):
    """bin = #{thresholds <= value} (equality -> upper bin)."""
    v = np.asarray(values, dtype=dtype)
    out = np.zeros(v.shape, dtype=np.int64)
    for t in thresholds:
        out += (v >= np.dtype(dtype).type(t))
    return out


def reference_features(A, B, C, spec: HashSpec, dtype=np.float64) -> dict:
    """Features exactly as the reference defines them, in ``dtype`` arithmetic (float64 -> R64, float32 -> R32)."""
    dt = np.dtype(dtype).type
    A, B, C = (np.asarray(v, dtype=dtype) for v in (A, B, C))
    p = spec.policy
    with np.errstate(all="ignore"):
        tr = A + C
        snap = dt(p.tensor_snap_rel) * tr
        b = np.where(np.abs(B) <= snap, dt(0.0), B).astype(dtype)
        diff = A - C
        iso = (np.abs(diff) <= snap) & (b == 0)
        delta = np.sqrt(diff * diff + dt(4.0) * b * b)
        l1 = dt(0.5) * (tr + delta)
        l2 = np.maximum(dt(0.5) * (tr - delta), dt(0.0))
        flat = l1 <= dt(p.flat_epsilon)
        theta = dt(0.5) * np.arctan2(dt(2.0) * b, diff)
        pi = dt(np.pi)
        theta = np.where(theta < 0, theta + pi, theta)
        theta = np.where((theta >= pi) | iso, dt(0.0), theta).astype(dtype)
        s1, s2 = np.sqrt(l1), np.sqrt(l2)
        den = s1 + s2
        coh = np.where(den > 0, (s1 - s2) / np.where(den > 0, den, dt(1.0)), dt(0.0)).astype(dtype)
    theta = np.where(flat, dt(0.0), theta).astype(dtype)
    strength = np.where(flat, dt(0.0), l1).astype(dtype)
    coh = np.where(flat, dt(0.0), coh).astype(dtype)
    return dict(theta=theta, strength=strength, coherence=coh, lambda1=l1, lambda2=l2, flat=flat, iso=iso, tr=tr, delta=delta)


def reference_bins(A, B, C, spec: HashSpec, dtype=np.float64) -> dict:
    f = reference_features(A, B, C, spec, dtype)
    dt = np.dtype(dtype).type
    n = spec.angle_bins
    with np.errstate(all="ignore"):
        ang = np.minimum(((f["theta"] / dt(np.pi)) * dt(n)).astype(np.int64), n - 1)
    st = count_ge(f["strength"], spec.strength_thresholds, dtype)
    co = count_ge(f["coherence"], spec.coherence_thresholds, dtype)
    return dict(angle=ang, strength=st, coherence=co, hash=spec.combine(ang, st, co), **{k: f[k] for k in ("flat", "iso")})
