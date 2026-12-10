"""H0-H5 on supplied tensors.  Each variant changes ONLY the listed features relative to H0 (the others use the reference features of
the same precision), as required by the controlled-comparison policy.

  H0 reference            H1 angle algebraic        H2 strength algebraic     H3 coherence algebraic
  H4 all three algebraic  H5 angle-only (requires strength_bins == coherence_bins == 1)
"""
from __future__ import annotations

import numpy as np

from .algebraic_angle import classify_angle8, classify_angle_general
from .algebraic_coherence import classify_coherence
from .algebraic_strength import classify_strength
from .degeneracy import snap_and_flags_algebraic
from .reference import HashSpec, reference_bins

VARIANTS = ("H0", "H1", "H2", "H3", "H4", "H5")
_FLAGS = {"H0": (0, 0, 0), "H1": (1, 0, 0), "H2": (0, 1, 0), "H3": (0, 0, 1), "H4": (1, 1, 1), "H5": (1, 0, 0)}


def compute_hash(A, B, C, spec: HashSpec, variant: str = "H4", dtype=np.float64) -> dict:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}")
    if variant == "H5" and (spec.strength_bins != 1 or spec.coherence_bins != 1):
        raise ValueError("H5 (angle-only) requires strength_bins == coherence_bins == 1")
    ref = reference_bins(A, B, C, spec, dtype)
    fa, fs, fc = _FLAGS[variant]
    if not (fa or fs or fc):
        return ref
    pre = snap_and_flags_algebraic(A, B, C, spec.policy, dtype)
    ang, st, co = ref["angle"], ref["strength"], ref["coherence"]
    if fa:
        ang = (classify_angle8(pre["x"], pre["y"], iso=pre["iso"], flat=pre["flat"]) if spec.angle_bins == 8 else
               classify_angle_general(pre["x"], pre["y"], spec.angle_bins, iso=pre["iso"], flat=pre["flat"]))
    if fs:
        st = classify_strength(pre["tr"], pre["disc"], spec.strength_thresholds, flat=pre["flat"])
    if fc:
        co = classify_coherence(pre["tr"], pre["disc"], spec.coherence_thresholds, flat=pre["flat"])
    if variant == "H5":
        st = np.zeros_like(ang)
        co = np.zeros_like(ang)
    return dict(angle=ang, strength=st, coherence=co, hash=spec.combine(ang, st, co), flat=pre["flat"], iso=pre["iso"])
