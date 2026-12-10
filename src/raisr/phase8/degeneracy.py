"""Audited degeneracy policy (source of truth: src/raisr/structure_tensor.py::eigen_analysis, reference/scalar.py::eigen_scalar,
shaders/RAISRHash.hlsli::ComputeFeatures; the three agree).

Order of operations (CPU and HLSL identical):
  1. tr   = A + C
  2. snap = tensor_snap_rel * tr
  3. B    = 0 if |B| <= snap                  (affects every feature that is derived from B, not only orientation)
  4. iso  = (|A - C| <= snap) and (B == 0)    (tolerance based; AFTER snapping; orientation only)
  5. delta = sqrt((A-C)^2 + 4 B^2)  (uses the SNAPPED B)
     l1 = 0.5 (tr + delta);  l2 = max(0.5 (tr - delta), 0)          (clamp rounding-induced negative l2)
  6. flat = l1 <= flat_epsilon                (inclusive; strict complement is "not flat")
     flat  -> orientation = strength = coherence = 0; the HASH is NOT forced to 0: the zero features are QUANTISED like any other
              value (angle bin 0, strength bin = #{thresholds <= 0}, coherence bin = #{thresholds <= 0}).
  7. iso (and not flat) -> orientation 0
  8. coherence = (sqrt l1 - sqrt l2) / (sqrt l1 + sqrt l2) when den > 0 (always true when not flat): NO denominator epsilon.
The CPU additionally raises on invalid (non-PSD) tensors; the shader does not. Out-of-contract tensors are handled by the callers
(`tensor_contract_violations`), never silently clamped.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DegeneracyPolicy:
    tensor_snap_rel: float = 1.0e-12
    flat_epsilon: float = 1.0e-12

    def identity(self) -> dict:
        return {"tensor_snap_rel": self.tensor_snap_rel, "flat_epsilon": self.flat_epsilon,
                "order": "snap B -> isotropic -> delta/l1/l2(clamp) -> flat(l1<=eps) -> quantise (flat quantises zero features)"}


def tensor_contract_violations(A, B, C) -> np.ndarray:
    """True where the tensor is outside the supported contract (non-finite, negative diagonal, or clearly not positive semidefinite).
    Mirrors the CPU validity check (1e-9 relative tolerance) without raising."""
    A, B, C = (np.asarray(v, dtype=np.float64) for v in (A, B, C))
    tr = A + C
    tol = 1e-9 * np.maximum(tr, 1e-300)
    bad = ~(np.isfinite(A) & np.isfinite(B) & np.isfinite(C))
    bad |= (A < -tol) | (C < -tol)
    bad |= (A * C - B * B) < -1e-9 * np.maximum(tr, 1e-300) ** 2
    return bad


def snap_and_flags_algebraic(A, B, C, policy: DegeneracyPolicy, dtype=np.float64):
    """Transcendental-free preamble shared by H1-H5. Returns dict(tr, x, y, disc, snap, iso, flat) in ``dtype`` arithmetic.

    flat  <=>  l1 <= eps  <=>  delta <= 2 eps - tr  <=>  (k_f >= 0) and (disc <= k_f^2),  k_f = 2 eps - tr   (strict complement of
    the strength predicate; see docs/fast_strength_classification.md).
    """
    dt = np.dtype(dtype).type
    A, B, C = (np.asarray(v, dtype=dtype) for v in (A, B, C))
    tr = A + C
    snap = dt(policy.tensor_snap_rel) * tr
    b = np.where(np.abs(B) <= snap, dt(0.0), B).astype(dtype)
    x = A - C
    y = dt(2.0) * b
    iso = (np.abs(x) <= snap) & (b == 0)
    disc = x * x + y * y
    kf = dt(2.0) * dt(policy.flat_epsilon) - tr
    flat = (kf >= 0) & (disc <= kf * kf)
    return dict(tr=tr, x=x, y=y, disc=disc, snap=snap, iso=iso, flat=flat, b=b)
