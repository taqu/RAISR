"""Exact (FP64) decision margins and mismatch classification against R64 for supplied FP32 tensors.

Method: every implementation (R32 shader-like reference, ALG32 algebraic FP32, ALG64) is compared with R64 evaluated on the *same
rounded tensor values*.  A deviation from R64 is EXPLAINED only if the exact margin of that decision is within an a-priori rounding-error
bound derived below; otherwise it is reported as a classification error.  Bounds are derived, then checked against observed maxima
(never widened to make tests pass).  eps32 = 2^-24 (unit roundoff), eps64 = 2^-53.

Bounds
  angle, ALG: only the diagonal comparison |y| < |x| sees a rounded value (x = fl(A - C), rel error <= eps); sign tests and the axis
      decisions (x == 0, y == 0) are exact.  Explained iff ||x| - |y|| <= eps*|x| (exact margin from FP64).
  angle, R32: bin coordinate t = theta/pi*N (bins).  atan2f (<= 2 ulp), the 0.5 scaling (exact), the wrap addition, the division by pi
      and the multiplication each add <= eps relative error on t <= N, so |dt| <= 8 eps N.  Explained iff distance of t to an integer <= 8 eps N.
  strength, ALG:  |computed margin - exact margin| <= eps (4 disc + 3 k^2 + 2 |k| tr)  (see algebraic_strength.margin_error_bound).
  strength, R32:  l1 rel error <= 6 eps (tr, x, y, squares, sum, sqrt, 0.5(tr+delta)) and the threshold is rounded to FP32 (rel eps):
      explained iff |l1 - s| <= 6 eps l1 + eps s.
  coherence, ALG: |margin error| <= eps (4 disc + 5 K tr^2).
  coherence, R32: l2 = 0.5 (tr - delta) suffers cancellation: |dl2| <= 6 eps l1; |ds2| <= min(dl2 / (2 s2), sqrt(dl2));
      |dc| <= 2 s1 / (s1 + s2)^2 |ds2| + 4 eps; threshold rounded (eps).  Explained iff |c - tau| <= |dc| + eps tau.
  degeneracy predicates (snap, isotropic, flat): FP32 rounds tr, snap and the comparison; explained iff the quantity is within 8 eps
      (relative) of its predicate boundary; such a pixel is reported as DEGENERACY_POLICY_DIFFERENCE (boundary), not as a feature error.
"""
from __future__ import annotations

import numpy as np

from .algebraic_coherence import margin_error_bound as coh_bound, transform_coherence_threshold
from .algebraic_strength import margin_error_bound as str_bound
from .degeneracy import DegeneracyPolicy
from .reference import HashSpec, reference_features

EPS32 = 2.0 ** -24
EPS64 = 2.0 ** -53

CLASSES = ("EXACT_MATCH", "HISTORICAL_REFERENCE_BOUNDARY_DIFFERENCE", "NEW_FLOATING_POINT_BOUNDARY_DIFFERENCE",
           "DEGENERACY_POLICY_DIFFERENCE", "THRESHOLD_CONFIGURATION_ERROR", "INVALID_TENSOR_HANDLING_ERROR",
           "ANGLE_CLASSIFICATION_ERROR", "STRENGTH_CLASSIFICATION_ERROR", "COHERENCE_CLASSIFICATION_ERROR", "UNEXPLAINED_MISMATCH")


def exact_margins(A, B, C, spec: HashSpec) -> dict:
    """FP64 margins of every discrete decision for the supplied (already rounded) tensor values."""
    A, B, C = (np.asarray(v, dtype=np.float64) for v in (A, B, C))
    p = spec.policy
    tr = A + C
    snap = p.tensor_snap_rel * tr
    b = np.where(np.abs(B) <= snap, 0.0, B)
    x, y = A - C, 2.0 * b
    disc = x * x + y * y
    ref = reference_features(A, B, C, spec, np.float64)
    out = dict(tr=tr, x=x, y=y, disc=disc, flat=ref["flat"], iso=ref["iso"], l1=ref["lambda1"], l2=ref["lambda2"], coherence=ref["coherence"])
    with np.errstate(all="ignore"):
        phi = np.arctan2(y, x) % (2.0 * np.pi)
        t = phi / (2.0 * np.pi / spec.angle_bins)
        out["t"] = t
        out["angle_margin_bins"] = np.abs(t - np.round(t))
        ax, ay = np.abs(x), np.abs(y)
        out["diag_abs_margin"] = np.abs(ax - ay)
        out["diag_rel_margin"] = np.abs(ax - ay) / np.maximum(ax, 1e-300)
        out["snap_rel_distance"] = np.abs(np.abs(B) - snap) / np.maximum(snap, 1e-300)
        out["iso_rel_distance"] = np.abs(np.abs(x) - snap) / np.maximum(snap, 1e-300)
        out["flat_rel_distance"] = np.abs(ref["lambda1"] - p.flat_epsilon) / p.flat_epsilon
    return out


def degeneracy_near_boundary(m: dict, rel=8 * EPS32) -> np.ndarray:
    return (m["snap_rel_distance"] <= rel) | ((m["iso_rel_distance"] <= rel) & (m["y"] == 0)) | (m["flat_rel_distance"] <= rel)


def explained_angle(m: dict, spec: HashSpec, impl: str) -> np.ndarray:
    if impl == "R32":
        return m["angle_margin_bins"] <= 8 * EPS32 * spec.angle_bins
    eps = EPS32 if impl == "ALG32" else EPS64
    return m["diag_rel_margin"] <= eps


def _nearest_threshold_margin(values, thresholds):
    best = np.full(np.shape(values), np.inf)
    for t in thresholds:
        best = np.minimum(best, np.abs(values - t))
    return best


def explained_strength(m: dict, spec: HashSpec, impl: str) -> np.ndarray:
    ok = np.zeros(np.shape(m["tr"]), dtype=bool)
    for s in spec.strength_thresholds:
        if impl == "R32":
            ok |= np.abs(m["l1"] - s) <= 6 * EPS32 * m["l1"] + EPS32 * s
        else:
            eps = EPS32 if impl == "ALG32" else EPS64
            k = 2.0 * s - m["tr"]
            marg = np.where(k > 0, m["disc"] - k * k, np.inf)
            ok |= (k > 0) & (np.abs(marg) <= str_bound(m["tr"], m["disc"], s, eps)) | (k <= 0) & (np.abs(k) <= 2 * eps * (m["tr"] + 2 * s))
    return ok


def explained_coherence(m: dict, spec: HashSpec, impl: str) -> np.ndarray:
    ok = np.zeros(np.shape(m["tr"]), dtype=bool)
    with np.errstate(all="ignore"):
        l1, l2 = m["l1"], m["l2"]
        s1, s2 = np.sqrt(l1), np.sqrt(l2)
        dl2 = 6 * EPS32 * l1
        ds2 = np.minimum(dl2 / np.maximum(2 * s2, 1e-300), np.sqrt(dl2))
        dc = 2 * s1 / np.maximum(s1 + s2, 1e-300) ** 2 * ds2 + 4 * EPS32
        for tau in spec.coherence_thresholds:
            if impl == "R32":
                ok |= np.abs(m["coherence"] - tau) <= dc + EPS32 * tau
            else:
                eps = EPS32 if impl == "ALG32" else EPS64
                K = transform_coherence_threshold(tau)
                marg = m["disc"] - K * m["tr"] ** 2
                ok |= np.abs(marg) <= coh_bound(m["tr"], m["disc"], tau, eps)
    return ok


def classify_deviations(A, B, C, spec: HashSpec, truth: dict, impls: dict, feature_impl_kind: dict) -> dict:
    """truth: reference_bins(...) in FP64 on the same tensor.  impls: name -> bins dict.  feature_impl_kind[name] -> 'R32'|'ALG32'|'ALG64'.
    Returns {name: {class: count, 'examples': {class: index}}} plus per-sample class arrays under 'per_sample'."""
    m = exact_margins(A, B, C, spec)
    near_deg = degeneracy_near_boundary(m)
    out = {}
    for name, bins in impls.items():
        kind_spec = feature_impl_kind[name]            # a single kind for all features, or {feature: kind}
        n = np.shape(bins["hash"])
        cls = np.full(n, "EXACT_MATCH", dtype=object)
        for feat, expl in (("angle", explained_angle), ("strength", explained_strength), ("coherence", explained_coherence)):
            dev = bins[feat] != truth[feat]
            if not dev.any():
                continue
            kind = kind_spec[feat] if isinstance(kind_spec, dict) else kind_spec
            ok = expl(m, spec, kind)
            err_name = f"{feat.upper()}_CLASSIFICATION_ERROR"
            boundary = "HISTORICAL_REFERENCE_BOUNDARY_DIFFERENCE" if kind == "R32" else "NEW_FLOATING_POINT_BOUNDARY_DIFFERENCE"
            lab = np.where(dev & near_deg, "DEGENERACY_POLICY_DIFFERENCE", np.where(dev & ok, boundary, np.where(dev, err_name, "EXACT_MATCH")))
            sel = dev & (cls == "EXACT_MATCH")
            cls = np.where(sel, lab, cls)
        counts = {c: int((cls == c).sum()) for c in CLASSES}
        examples = {}
        for c in CLASSES[1:]:
            idx = np.flatnonzero(cls.reshape(-1) == c)
            if idx.size:
                i = int(idx[0])
                examples[c] = dict(index=i, A=float(np.asarray(A).reshape(-1)[i]), B=float(np.asarray(B).reshape(-1)[i]), C=float(np.asarray(C).reshape(-1)[i]))
        out[name] = dict(counts=counts, examples=examples, per_sample=cls)
    return out
