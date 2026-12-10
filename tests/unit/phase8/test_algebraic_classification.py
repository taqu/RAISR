"""Phase 8 hardware-independent validation of the algebraic hash classifiers (Level A). Thresholds here are SYNTHETIC fixtures."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from raisr.phase8 import boundary_analysis as ba  # noqa: E402
from raisr.phase8 import fast_hash, reference, tensors  # noqa: E402
from raisr.phase8.algebraic_angle import boundary_vectors, classify_angle8, classify_angle_general  # noqa: E402
from raisr.phase8.algebraic_coherence import classify_coherence, transform_coherence_threshold, transformed_thresholds  # noqa: E402
from raisr.phase8.algebraic_strength import classify_strength, strength_at_least, strength_greater  # noqa: E402
from raisr.phase8.degeneracy import DegeneracyPolicy, snap_and_flags_algebraic, tensor_contract_violations  # noqa: E402
from raisr.phase8.reference import HashSpec  # noqa: E402

SPEC = tensors.SYNTH_8x3x2
f32 = np.float32


def _ref_angle_from_xy(x, y):
    """Reference angle bin straight from the definition (FP64 atan2 path) for unsnapped directions."""
    theta = 0.5 * np.arctan2(y, x)
    theta = np.where(theta < 0, theta + np.pi, theta)
    theta = np.where(theta >= np.pi, 0.0, theta)
    return np.minimum((theta / np.pi * 8).astype(int), 7)


# ----------------------------------------------------------------------------------------------------------------- angle
SECTOR_TABLE = [(1, 0, 0), (1, 1, 1), (0, 1, 2), (-1, 1, 3), (-1, 0, 4), (-1, -1, 5), (0, -1, 6), (1, -1, 7)]


@pytest.mark.parametrize("x,y,b", SECTOR_TABLE)
@pytest.mark.parametrize("mag", [1e-30, 1e-8, 1.0, 3.0, 1e8])
def test_exact_sector_boundaries_all_magnitudes(x, y, b, mag):
    assert classify_angle8(np.float64(x * mag), np.float64(y * mag)) == b
    assert classify_angle8(f32(x * mag), f32(y * mag)) == b


def _exact_ideal_bin8(x, y) -> int:
    """Independent exact oracle: rational cross products against the integer boundary vectors; sector k = [b_k, b_k+1) counter-clockwise."""
    from fractions import Fraction
    fx, fy = Fraction(float(x)), Fraction(float(y))
    if fx == 0 and fy == 0:
        return 0
    bv = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    for k in range(8):
        bx, by = bv[k]
        nx, ny = bv[(k + 1) % 8]
        if bx * fy - by * fx >= 0 and nx * fy - ny * fx < 0:
            return k
    raise AssertionError("no sector")


def test_boundary_neighbours_match_exact_oracle_fp32_and_fp64():
    """Every boundary +-2 representable neighbours on either coordinate, several magnitudes, both precisions.  (atan2 cannot serve as the
    oracle here: it cannot resolve directions within an ulp of an axis, see test_reference_wrap_rounding_documented.)"""
    n = 0
    for dt in (np.float32, np.float64):
        for x, y, b in SECTOR_TABLE:
            for mag in (1.0, 0.1, 1234.5, 3e-20):
                px, py = dt(x * mag), dt(y * mag)
                for steps in (-2, -1, 0, 1, 2):
                    for axis in "xy":
                        qx, qy = px, py
                        for _ in range(abs(steps)):
                            tgt = dt(np.inf if steps > 0 else -np.inf)
                            if axis == "x":
                                qx = np.nextafter(qx, tgt)
                            else:
                                qy = np.nextafter(qy, tgt)
                        assert int(classify_angle8(qx, qy)) == _exact_ideal_bin8(qx, qy), (dt.__name__, x, y, mag, axis, steps)
                        n += 1
    assert n == 2 * 8 * 4 * 5 * 2


def test_signed_zero_and_zero_direction():
    nz = np.float32(-0.0)
    assert classify_angle8(f32(1), nz) == 0 and classify_angle8(f32(1), f32(0)) == 0
    assert classify_angle8(f32(-1), nz) == 4 and classify_angle8(f32(-1), f32(0)) == 4      # atan2(+-0, <0) = +-pi -> theta pi/2 -> bin 4
    assert classify_angle8(f32(0), f32(0)) == 0 and classify_angle8(nz, nz) == 0
    for xs in (f32(0), nz):                                                                 # x = +-0, y != 0
        assert classify_angle8(xs, f32(1)) == 2 and classify_angle8(xs, f32(-1)) == 6


def test_angle_matches_reference_on_dense_random_directions_fp64():
    rng = np.random.default_rng(3)
    phi = rng.uniform(-np.pi, np.pi, 400_000)
    r = 10 ** rng.uniform(-6, 6, phi.size)
    x, y = r * np.cos(phi), r * np.sin(phi)
    assert np.array_equal(classify_angle8(x, y), _ref_angle_from_xy(x, y))


def test_general_classifier_matches_for_divisors_of_eight_and_documents_other_n():
    rng = np.random.default_rng(5)
    phi = rng.uniform(-np.pi, np.pi, 100_000)
    x, y = np.cos(phi), np.sin(phi)
    for n in (1, 2, 4, 8):
        theta = 0.5 * np.arctan2(y, x)
        theta = np.where(theta < 0, theta + np.pi, theta)
        want = np.minimum((theta / np.pi * n).astype(int), n - 1)
        assert np.array_equal(classify_angle_general(x, y, n), want), n
    # other N: boundary constants are rounded cos/sin, so only agreement away from boundaries is claimed
    for n in (6, 12, 16, 24):
        theta = 0.5 * np.arctan2(y, x)
        theta = np.where(theta < 0, theta + np.pi, theta)
        t = theta / np.pi * n
        far = np.abs(t - np.round(t)) > 1e-9
        want = np.minimum(t.astype(int), n - 1)
        got = classify_angle_general(x, y, n)
        assert np.array_equal(got[far], want[far]), n


def test_boundary_vectors_n8_exact():
    assert boundary_vectors(8).tolist() == [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]]


def test_isotropic_overrides_angle_to_zero_even_when_x_negative():
    # tiny negative x inside the snap tolerance: raw direction says bin 4, the audited policy says isotropic -> 0
    A, C = f32(1.0), f32(1.0 + 1e-14)               # |A - C| (~1e-16 relative) <= 1e-12 * tr ; rounds to equal in f32
    A, C = np.array([1.0], np.float64), np.array([1.0 + 1e-13], np.float64)
    pre = snap_and_flags_algebraic(A, [0.0], C, SPEC.policy, np.float64)
    assert pre["iso"][0] and pre["x"][0] < 0
    assert classify_angle8(pre["x"], pre["y"], iso=pre["iso"], flat=pre["flat"])[0] == 0
    assert fast_hash.compute_hash(A, [0.0], C, SPEC, "H1", np.float64)["angle"][0] == reference.reference_bins(A, [0.0], C, SPEC)["angle"][0] == 0


# --------------------------------------------------------------------------------------------------------------- strength
def test_strength_inclusive_equality_with_representable_thresholds():
    for s in (2.0 ** -12, 2.0 ** -9, 0.5, 4.0):
        for dt in (np.float32, np.float64):
            # axis-aligned rank-one tensor: lambda1 = A exactly
            for a, want in ((np.nextafter(dt(s), dt(0)), 0), (dt(s), 1), (np.nextafter(dt(s), dt(np.inf)), 1)):
                A, B, C = np.array([a], dt), np.zeros(1, dt), np.zeros(1, dt)
                spec = HashSpec(8, (s,), (), DegeneracyPolicy(), "SYNTHETIC")
                assert reference.reference_bins(A, B, C, spec, dt)["strength"][0] == want
                assert fast_hash.compute_hash(A, B, C, spec, "H2", dt)["strength"][0] == want, (s, dt.__name__, a)


def test_strict_flat_vs_inclusive_strength_distinguished():
    dt = np.float64
    pol = DegeneracyPolicy(flat_epsilon=0.5)
    for a, flat in ((0.5, True), (np.nextafter(0.5, 1.0), False), (np.nextafter(0.5, 0.0), True)):
        A, B, C = np.array([a], dt), np.zeros(1, dt), np.zeros(1, dt)
        spec = HashSpec(8, (0.5,), (), pol)
        ref = reference.reference_features(A, B, C, spec, dt)
        pre = snap_and_flags_algebraic(A, B, C, pol, dt)
        assert bool(ref["flat"][0]) is flat and bool(pre["flat"][0]) is flat
        # flat -> strength quantised as 0 -> bin 0; non-flat tensor with strength == threshold -> inclusive upper bin 1
        want = 0 if flat else 1
        assert reference.reference_bins(A, B, C, spec, dt)["strength"][0] == want
        assert fast_hash.compute_hash(A, B, C, spec, "H2", dt)["strength"][0] == want
    # the two predicates differ exactly at equality: lambda1 == 0.5 is flat (<=) although inclusive strength says >= 0.5
    t, d = np.array([0.5]), np.array([0.25])        # tr = 0.5, disc = 0.25 -> lambda1 = 0.5
    assert bool(strength_at_least(t, d, 0.5)[0]) is True and bool(strength_greater(t, d, 0.5)[0]) is False


def test_strength_disabled_dimension_does_no_work():
    tr = np.array([1.0])
    assert classify_strength(tr, np.array([1.0]), ()).tolist() == [0]


def test_strength_zero_threshold_and_flat_quantises_zero():
    spec = HashSpec(8, (0.0, 1.0), (), DegeneracyPolicy(), "SYNTHETIC")
    A = B = C = np.zeros(3)
    for v in ("H0", "H2"):
        assert fast_hash.compute_hash(A, B, C, spec, v)["strength"].tolist() == [1, 1, 1]       # flat -> strength 0 >= threshold 0


# -------------------------------------------------------------------------------------------------------------- coherence
def test_transformed_threshold_generation():
    assert transform_coherence_threshold(0.0) == 0.0 and transform_coherence_threshold(1.0) == 1.0
    assert transform_coherence_threshold(0.5) == pytest.approx(0.64)
    for bad in (-0.1, 1.0000001, float("nan")):
        with pytest.raises(ValueError):
            transform_coherence_threshold(bad)
    k32 = transformed_thresholds([0.25, 0.5], np.float32)
    assert all(isinstance(v, np.float32) for v in k32)
    assert float(k32[1]) == float(np.float32(transform_coherence_threshold(0.5)))


def test_coherence_rank_one_isotropic_and_clamped_negative_eigenvalue():
    spec = HashSpec(8, (), (0.25, 0.999), DegeneracyPolicy(), "SYNTHETIC")
    for dt in (np.float32, np.float64):
        for A, B, C, want in ((1.0, 0.0, 1.0, 0), (1.0, 0.0, 0.0, 2), (4.0, 2.0, 1.0, 2), (1e-3, 0.0, 0.0, 2)):
            args = [np.array([v], dt) for v in (A, B, C)]
            assert reference.reference_bins(*args, spec, dt)["coherence"][0] == want
            assert fast_hash.compute_hash(*args, spec, "H3", dt)["coherence"][0] == want
    # FP32 rank-one tensor with rounding: disc may exceed tr^2 (negative computed l2, clamped) -> reference coherence exactly 1
    rng = np.random.default_rng(1)
    th = rng.uniform(0, np.pi, 200_000)
    A, B, C = tensors.tensor_from_eigen(np.full(th.shape, 3.7), np.zeros(th.shape), th)
    A, B, C = A.astype(f32), B.astype(f32), C.astype(f32)
    ref = reference.reference_bins(A, B, C, spec, np.float32)["coherence"]
    alg = fast_hash.compute_hash(A, B, C, spec, "H3", np.float32)["coherence"]
    assert (ref == 2).mean() > 0.99 and (alg == 2).mean() > 0.99
    assert (ref != alg).sum() < 0.001 * ref.size


def test_coherence_flat_and_threshold_zero():
    spec = HashSpec(8, (), (0.0, 0.5), DegeneracyPolicy(), "SYNTHETIC")      # threshold 0 is rejected by FeatureConfig but allowed by the math
    z = np.zeros(2)
    assert fast_hash.compute_hash(z, z, z, spec, "H3")["coherence"].tolist() == reference.reference_bins(z, z, z, spec)["coherence"].tolist() == [1, 1]


# ----------------------------------------------------------------------------------------------------------------- hash
def test_hash_flattening_ranges_and_adaptive_models():
    A, B, C = tensors.random_tensors(50_000, 11)
    for name, spec in tensors.SYNTH_CONFIGS.items():
        h = fast_hash.compute_hash(A, B, C, spec, "H4", np.float32)
        assert h["hash"].min() >= 0 and h["hash"].max() < spec.hash_count, name
        assert np.array_equal(h["hash"], (h["angle"] * spec.strength_bins + h["strength"]) * spec.coherence_bins + h["coherence"])


def test_angle_only_h5_hash_is_angle_bin_and_requires_one_bin_features():
    spec = tensors.SYNTH_8x1x1
    A, B, C = tensors.random_tensors(100_000, 13)
    for dt in (np.float32, np.float64):
        h5 = fast_hash.compute_hash(A, B, C, spec, "H5", dt)
        assert np.array_equal(h5["hash"], h5["angle"]) and h5["hash"].max() < 8
        assert np.array_equal(h5["hash"], fast_hash.compute_hash(A, B, C, spec, "H4", dt)["hash"])
    with pytest.raises(ValueError):
        fast_hash.compute_hash(A, B, C, SPEC, "H5")


def test_non_adaptive_single_hash():
    spec = HashSpec(1, (), (), DegeneracyPolicy(), "SYNTHETIC non-adaptive")
    A, B, C = tensors.random_tensors(1000, 17)
    assert fast_hash.compute_hash(A, B, C, spec, "H0")["hash"].tolist() == [0] * 1000


# ---------------------------------------------------------------------------------------------------- equivalence at scale
@pytest.mark.parametrize("name", ["8x3x2", "8x3x2b", "8x1x1", "8x4x3"])
def test_fp64_algebraic_equals_reference_exactly(name):
    spec = tensors.SYNTH_CONFIGS[name]
    A, B, C = tensors.random_tensors(200_000, 21)
    ref = fast_hash.compute_hash(A, B, C, spec, "H0", np.float64)
    for v in ("H1", "H2", "H3", "H4"):
        got = fast_hash.compute_hash(A, B, C, spec, v, np.float64)
        assert np.array_equal(got["hash"], ref["hash"]), (name, v)


@pytest.mark.parametrize("name", ["8x3x2", "8x1x1", "8x4x3"])
def test_fp32_deviations_from_r64_are_all_explained_by_derived_bounds(name):
    spec = tensors.SYNTH_CONFIGS[name]
    A, B, C = tensors.random_tensors(300_000, 31)
    truth = reference.reference_bins(A, B, C, spec, np.float64)
    r32 = reference.reference_bins(A, B, C, spec, np.float32)
    a32 = fast_hash.compute_hash(A, B, C, spec, "H4", np.float32)
    res = ba.classify_deviations(A, B, C, spec, truth, {"R32": r32, "ALG32": a32}, {"R32": "R32", "ALG32": "ALG32"})
    for impl in ("R32", "ALG32"):
        c = res[impl]["counts"]
        bad = {k: v for k, v in c.items() if v and k not in ("EXACT_MATCH", "HISTORICAL_REFERENCE_BOUNDARY_DIFFERENCE", "NEW_FLOATING_POINT_BOUNDARY_DIFFERENCE", "DEGENERACY_POLICY_DIFFERENCE")}
        assert not bad, (impl, bad, res[impl]["examples"])


def test_algebraic_fp32_is_not_worse_than_shader_like_reference_on_boundary_samples():
    A, B, C = tensors.random_tensors(300_000, 41)
    truth = reference.reference_bins(A, B, C, SPEC, np.float64)["hash"]
    r32 = (reference.reference_bins(A, B, C, SPEC, np.float32)["hash"] != truth).sum()
    a32 = (fast_hash.compute_hash(A, B, C, SPEC, "H4", np.float32)["hash"] != truth).sum()
    assert a32 <= r32            # measured: algebraic FP32 deviates from the mathematical truth less often than the atan2 pipeline


def test_invalid_tensors_are_flagged_not_clamped():
    A = np.array([1.0, -1.0, np.nan, 1.0])
    B = np.array([0.0, 0.0, 0.0, 5.0])
    C = np.array([1.0, 1.0, 1.0, 1.0])
    assert tensor_contract_violations(A, B, C).tolist() == [False, True, True, True]


# ----------------------------------------------------------------------------------------------------- mathematical properties
def _centres(n=8, count=2000, seed=0):
    rng = np.random.default_rng(seed)
    b = rng.integers(0, n, count)
    theta = (b + rng.uniform(0.2, 0.8, count)) * np.pi / n
    l1 = 10 ** rng.uniform(-3, 0, count)
    l2 = l1 * rng.uniform(0.0, 0.8, count)
    return b, l1, l2, theta


def test_positive_power_of_two_scale_keeps_angle_and_coherence_bins():
    b, l1, l2, th = _centres()
    A, B, C = tensors.tensor_from_eigen(l1, l2, th)
    spec = HashSpec(8, (), (0.2, 0.5), DegeneracyPolicy(), "SYNTHETIC")
    h = fast_hash.compute_hash(A, B, C, spec, "H4")
    h2 = fast_hash.compute_hash(A * 16, B * 16, C * 16, spec, "H4")
    assert np.array_equal(h["angle"], h2["angle"]) and np.array_equal(h["coherence"], h2["coherence"])
    assert np.array_equal(h["angle"], b)


def test_rotation_by_one_bin_and_reflection_permute_angle_bins():
    b, l1, l2, th = _centres(seed=2)
    spec = HashSpec(8, (), (), DegeneracyPolicy(), "SYNTHETIC")
    ang = lambda t: fast_hash.compute_hash(*tensors.tensor_from_eigen(l1, l2, t), spec, "H1")["angle"]
    assert np.array_equal(ang(th + np.pi / 8), (b + 1) % 8)
    assert np.array_equal(ang(np.pi - th), 7 - b)          # reflection y -> -y: theta -> pi - theta


def test_isotropic_addition_keeps_orientation_and_lowers_coherence():
    b, l1, l2, th = _centres(seed=4)
    spec = HashSpec(8, (), (0.5,), DegeneracyPolicy(), "SYNTHETIC")
    A, B, C = tensors.tensor_from_eigen(l1, l2, th)
    k = l1.max()
    h = fast_hash.compute_hash(A, B, C, spec, "H4")
    h2 = fast_hash.compute_hash(A + k, B, C + k, spec, "H4")
    assert np.array_equal(h["angle"], h2["angle"]) and (h2["coherence"] <= h["coherence"]).all()


def test_reference_wrap_rounding_documented():
    """HISTORICAL_REFERENCE_BOUNDARY_DIFFERENCE with reproducible example: a direction a hair below the +x axis (ideal bin 7). The reference
    adds pi to a tiny negative theta, the sum rounds to pi, `theta >= pi` forces 0.  Real pipelines snap |B| <= 1e-12 tr to 0 first, so only
    0 < |y/x| < ~ulp(pi)/2 is affected (FP64: ~1e-16, FP32: ~1e-7)."""
    for dt, y in ((np.float64, -1e-300), (np.float32, -1e-30)):
        x1, y1 = np.array([1.0], dt), np.array([y], dt)
        spec = HashSpec(8, (), (), DegeneracyPolicy(snap_rel := 0.0, 1e-12) if False else DegeneracyPolicy(0.0, 1e-12), "SYNTHETIC")
        # B = y/2, A - C = 1: tensor (A, B, C) = (1, y/2, 0); snapping disabled (snap_rel = 0) to expose the raw reference behaviour
        A, B, C = x1, y1 / 2, np.zeros(1, dt)
        assert reference.reference_bins(A, B, C, spec, dt)["angle"][0] == 0
        assert fast_hash.compute_hash(A, B, C, spec, "H1", dt)["angle"][0] == 7
