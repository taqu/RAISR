"""Deterministic synthetic structure-tensor generation (FP64 construction, explicit FP32 rounding) and named SYNTHETIC test configs.

SYNTHETIC thresholds below are test fixtures only; they are NOT the trained model thresholds and must never be reported as such.
"""
from __future__ import annotations

import numpy as np

from .degeneracy import DegeneracyPolicy
from .reference import HashSpec

SYNTH_8x3x2 = HashSpec(8, (2.0e-4, 2.0e-3), (0.25,), DegeneracyPolicy(), "SYNTHETIC (repo default config values; not trained thresholds)")
SYNTH_8x3x2b = HashSpec(8, (1.0e-3, 1.0e-2), (0.5,), DegeneracyPolicy(), "SYNTHETIC")
SYNTH_8x1x1 = HashSpec(8, (), (), DegeneracyPolicy(), "SYNTHETIC angle-only")
SYNTH_8x4x3 = HashSpec(8, (1.0e-4, 1.0e-3, 1.0e-2), (0.2, 0.6), DegeneracyPolicy(), "SYNTHETIC (extra bins)")
SYNTH_CONFIGS = {"8x3x2": SYNTH_8x3x2, "8x3x2b": SYNTH_8x3x2b, "8x1x1": SYNTH_8x1x1, "8x4x3": SYNTH_8x4x3}


def tensor_from_eigen(l1, l2, theta):
    """A = l1 c^2 + l2 s^2, B = (l1 - l2) s c, C = l1 s^2 + l2 c^2 (theta = dominant GRADIENT direction)."""
    l1, l2, theta = (np.asarray(v, dtype=np.float64) for v in (l1, l2, theta))
    c, s = np.cos(theta), np.sin(theta)
    return l1 * c * c + l2 * s * s, (l1 - l2) * s * c, l1 * s * s + l2 * c * c


def random_tensors(n: int, seed: int, log10_lo=-8.0, log10_hi=1.0, boundary_fraction=0.25, spec: HashSpec | None = None):
    """Uniform orientation, log-uniform magnitude, uniform eigenvalue ratio; a fraction of samples is placed within a few FP32 ulps of
    the eight angle boundaries (so the discrete decision surfaces are densely probed).  Returns FP32 (A, B, C) (explicitly rounded)."""
    rng = np.random.default_rng(seed)
    l1 = 10.0 ** rng.uniform(log10_lo, log10_hi, n)
    ratio = rng.uniform(0.0, 1.0, n) ** rng.choice([1.0, 3.0, 0.3], n)
    l2 = l1 * ratio
    theta = rng.uniform(0.0, np.pi, n)
    nb = int(n * boundary_fraction)
    if nb:
        k = rng.integers(0, 8, nb)
        theta[:nb] = (k * np.pi / 8.0) + rng.integers(-4, 5, nb) * np.pi * 2.0 ** -23 * rng.uniform(0.1, 4.0, nb)
    A, B, C = tensor_from_eigen(l1, l2, theta)
    return A.astype(np.float32), B.astype(np.float32), C.astype(np.float32)


def _ulps(v: np.ndarray, k: int) -> np.ndarray:
    out = v.astype(np.float32)
    for _ in range(abs(k)):
        out = np.nextafter(out, np.float32(np.inf if k > 0 else -np.inf))
    return out


def boundary_tensors(spec: HashSpec, seed: int = 0):
    """Deterministic boundary-dense FP32 fixtures: every angle boundary, every strength / coherence threshold, flat / snap edges, zeros.
    Returns (A, B, C, labels) with labels[i] naming the fixture family (for per-family reporting)."""
    rng = np.random.default_rng(seed)
    As, Bs, Cs, lab = [], [], [], []

    def add(A, B, C, name):
        A, B, C = (np.atleast_1d(np.asarray(v, dtype=np.float32)) for v in (A, B, C))
        As.append(A); Bs.append(B); Cs.append(C); lab.extend([name] * A.size)

    # 1. angle boundaries: theta = k*pi/N (+ offsets in angle ulps), several magnitudes / ratios
    n = spec.angle_bins
    for ratio in (0.0, 0.1, 0.5, 0.9):
        for mag in (1e-6, 1e-3, 1.0, 40.0):
            k = np.repeat(np.arange(n), 15)
            off = np.tile(np.arange(-7, 8), n) * 2.0 ** -23 * 0.5
            th = k * np.pi / n + off
            A, B, C = tensor_from_eigen(np.full(th.shape, mag), np.full(th.shape, mag * ratio), th)
            add(A, B, C, "angle_boundary")
    # 2. strength thresholds: rank-one tensors at several angles with lambda1 = s +- ulps, plus generic ratios
    for s in spec.strength_thresholds:
        for ratio in (0.0, 0.3, 0.8):
            for th0 in (0.0, np.pi / 4, 0.3, 1.234):
                l1 = _ulps(np.full(11, s, dtype=np.float32), 0)
                l1 = np.array([_ulps(np.array([s], np.float32), j)[0] for j in range(-5, 6)], dtype=np.float32).astype(np.float64)
                A, B, C = tensor_from_eigen(l1, l1 * ratio, np.full(l1.shape, th0))
                add(A, B, C, "strength_threshold")
    # 3. coherence thresholds: lambda2/lambda1 = ((1-tau)/(1+tau))^2 +- relative ulps at a few angles / magnitudes
    for tau in spec.coherence_thresholds:
        r = ((1 - tau) / (1 + tau)) ** 2
        for mag in (1e-3, 1.0, 100.0):
            for th0 in (0.0, 0.5, 1.9):
                rel = (1.0 + np.arange(-6, 7) * 2.0 ** -23)
                A, B, C = tensor_from_eigen(np.full(rel.shape, mag), mag * r * rel, np.full(rel.shape, th0))
                add(A, B, C, "coherence_threshold")
    # 4. flat epsilon and snap edges
    e, sr = spec.policy.flat_epsilon, spec.policy.tensor_snap_rel
    rel = 1.0 + np.arange(-6, 7) * 2.0 ** -23
    add(e * rel, np.zeros(rel.shape), np.zeros(rel.shape), "flat_edge")
    add(0.5 * e * rel, np.zeros(rel.shape), 0.5 * e * rel, "flat_edge")
    tr = 1.0
    add(np.full(rel.shape, 0.5 * tr), sr * tr * rel * 0.5, np.full(rel.shape, 0.5 * tr), "snap_edge")
    add(np.full(rel.shape, 0.5 * tr + 0.25), sr * tr * rel * 0.5, np.full(rel.shape, 0.5 * tr - 0.25), "snap_edge")
    add(np.full(rel.shape, 0.5 * tr), np.zeros(rel.shape), 0.5 * tr * rel, "isotropic_edge")
    # 5. zero / signed zero / isotropic / rank one axes
    z = np.zeros(1)
    add(z, z, z, "zero")
    add([0.0, -0.0], [0.0, -0.0], [0.0, -0.0], "signed_zero")
    for v in (1e-30, 1e-8, 1.0, 1e8):
        add([v, v, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [v, 0.0, v, 0.0], "isotropic_axes")
        add([v, 0.0], [-0.0, 0.0], [0.0, v], "rank_one_axes")
    A = np.concatenate(As); B = np.concatenate(Bs); C = np.concatenate(Cs)
    return A, B, C, np.array(lab)


THRESHOLD_FAMILIES = ("strength_threshold", "coherence_threshold", "flat_epsilon", "tensor_snap", "rank_one", "near_isotropic", "near_invalid")


def threshold_aware_tensors(n: int, seed: int, spec: HashSpec):
    """Randomised tensors placed near the discrete decision surfaces of `spec` (Phase 8.5): strength thresholds, coherence thresholds, the flat
    epsilon, the tensor-snap boundary, rank-one, nearly isotropic and nearly invalid (slightly negative eigenvalue) tensors.  Offsets are
    relative and log-uniform (1e-7 .. 1e-2, some exactly 0).  Returns FP32 (A, B, C) and an int family index into THRESHOLD_FAMILIES.
    Thresholds come only from `spec`; nothing is recalibrated."""
    rng = np.random.default_rng(seed)
    fam = rng.integers(0, len(THRESHOLD_FAMILIES), n)
    d = 10.0 ** rng.uniform(-7.0, -2.0, n) * rng.choice([-1.0, 1.0, 0.0], n, p=[0.45, 0.45, 0.10])
    theta = rng.uniform(0.0, np.pi, n)
    l1 = 10.0 ** rng.uniform(-8.0, 1.0, n)
    l2 = l1 * rng.uniform(0.0, 1.0, n) ** rng.choice([1.0, 3.0, 0.3], n)
    st, ct = np.asarray(spec.strength_thresholds, np.float64), np.asarray(spec.coherence_thresholds, np.float64)
    m = fam == 0
    if st.size and m.any():
        l1[m] = rng.choice(st, m.sum()) * (1.0 + d[m])
    m = fam == 1
    if ct.size and m.any():
        c = np.clip(rng.choice(ct, m.sum()) + d[m], 0.0, 1.0)
        r = (1.0 - c) / (1.0 + c)               # sqrt(l2/l1)
        l2[m] = l1[m] * r * r
    m = fam == 2
    l1[m] = spec.policy.flat_epsilon * (1.0 + d[m])
    l2[m] = l1[m] * rng.uniform(0.0, 1.0, m.sum())
    m = fam == 4
    l2[m] = 0.0
    m = fam == 5
    l2[m] = l1[m] * (1.0 - np.abs(d[m]))
    m = fam == 6
    l2[m] = -l1[m] * 10.0 ** rng.uniform(-9.0, -5.0, m.sum())
    A, B, C = tensor_from_eigen(l1, l2, theta)
    m = fam == 3                                     # |B| = snap_rel * tr (1 + d) with an arbitrary diagonal split
    if m.any():
        tr = l1[m] + np.maximum(l2[m], 0.0)
        x = tr * rng.uniform(-0.5, 0.5, m.sum())
        A[m], C[m] = tr / 2 + x, tr / 2 - x
        B[m] = rng.choice([-1.0, 1.0], m.sum()) * spec.policy.tensor_snap_rel * tr * (1.0 + d[m])
    return A.astype(np.float32), B.astype(np.float32), C.astype(np.float32), fam
