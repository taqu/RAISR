import math

import numpy as np
import pytest

from raisr.config import ConfigError, FeatureConfig
from raisr.gradients import gradients
from raisr.hashing import (filter_id, hash_id, quantize_angle, quantize_features,
                           quantize_thresholds, unravel_filter_id)
from raisr.pixel_type import pixel_type, pixel_type_map
from raisr.structure_tensor import (compute_features, eigen_analysis, gaussian_window_2d,
                                    structure_tensor)
from reference import scalar as S

FC = FeatureConfig(gradient_window=5, gaussian_sigma=1.0)


def test_constant_image_zero_gradient():
    gx, gy = gradients(np.full((6, 7), 0.4))
    assert not gx.any() and not gy.any()


def test_gradient_directions_and_boundary():
    img = np.tile(np.arange(6, dtype=float), (5, 1))  # increases with x
    gx, gy = gradients(img)
    np.testing.assert_allclose(gx[:, 1:-1], 1.0)
    np.testing.assert_allclose(gx[:, 0], 0.5)     # clamp: (I1 - I0)/2
    assert not gy.any()
    gx2, gy2 = gradients(img.T)
    np.testing.assert_allclose(gy2[1:-1], 1.0)
    assert not gx2.any()


def test_gradient_scalar_vectorized(rng):
    a = rng.random((7, 9))
    for v, s in zip(gradients(a), S.gradients_scalar(a)):
        np.testing.assert_allclose(v, s, atol=1e-12)


def test_gaussian_window_normalized():
    w = gaussian_window_2d(9, 1.5)
    assert w.shape == (9, 9) and abs(w.sum() - 1) < 1e-14 and np.allclose(w, w.T)


def test_structure_tensor_scalar_vectorized_and_eigh(rng):
    img = rng.random((12, 11))
    f = compute_features(img, FC)
    A, B, C = S.tensor_scalar(*S.gradients_scalar(img), FC.gradient_window, FC.gaussian_sigma)
    np.testing.assert_allclose(f["A"], A, atol=1e-12)
    np.testing.assert_allclose(f["B"], B, atol=1e-12)
    np.testing.assert_allclose(f["C"], C, atol=1e-12)
    J = np.stack([np.stack([f["A"], f["B"]], -1), np.stack([f["B"], f["C"]], -1)], -2)
    ev = np.linalg.eigvalsh(J)  # ascending
    np.testing.assert_allclose(f["lambda1"], ev[..., 1], atol=1e-10, rtol=1e-8)
    np.testing.assert_allclose(f["lambda2"], ev[..., 0], atol=1e-10, rtol=1e-8)
    assert np.all(f["lambda1"] >= f["lambda2"]) and np.all(f["lambda2"] >= 0)
    assert 0 <= f["coherence"].min() and f["coherence"].max() <= 1


@pytest.mark.parametrize("angle_deg", [0, 30, 45, 90, 135])
def test_dominant_orientation(angle_deg):
    y, x = np.mgrid[0:21, 0:21].astype(float)
    t = math.radians(angle_deg)
    img = 0.01 * (x * math.cos(t) + y * math.sin(t))  # gradient direction = angle
    f = compute_features(img, FC)
    expected = t % math.pi
    got = f["angle"][10, 10]
    diff = abs(got - expected)
    assert min(diff, math.pi - diff) < 1e-6
    assert f["coherence"][10, 10] == pytest.approx(1.0, abs=1e-6)


def test_flat_and_isotropic():
    f = compute_features(np.full((9, 9), 0.5), FC)
    for k in ("strength", "coherence", "angle"):
        assert not f[k].any()
    # radially symmetric structure: A == C, B == 0 -> coherence 0
    l1, l2, th, st, co = eigen_analysis(np.array(2.0), np.array(0.0), np.array(2.0), FC)
    assert co == 0 and l1 == l2 == 2.0 and th == 0.0


def test_invalid_tensor_rejected():
    with pytest.raises(ValueError):
        eigen_analysis(np.array(1.0), np.array(2.0), np.array(1.0), FC)  # det < 0
    with pytest.raises(ValueError):
        eigen_analysis(np.array(-1.0), np.array(0.0), np.array(1.0), FC)


def test_scalar_eigen_matches_vectorized(rng):
    img = rng.random((10, 10))
    f = compute_features(img, FC)
    fs = S.features_scalar(img, FC)
    for k in ("lambda1", "lambda2", "strength", "coherence"):
        np.testing.assert_allclose(f[k], fs[k], atol=1e-12, rtol=1e-8)
    d = np.abs(f["angle"] - fs["angle"])
    assert np.all(np.minimum(d, np.pi - d) < 1e-9)


# ---- hashing / pixel type --------------------------------------------------
def test_exhaustive_hash_mapping(canon_cfg):
    f = canon_cfg.features
    seen = set()
    for a in range(f.angle_bins):
        for s in range(f.strength_bins):
            for c in range(f.coherence_bins):
                h = int(hash_id(a, s, c, f))
                assert h == (a * 3 + s) * 3 + c
                for t in range(4):
                    fid = int(filter_id(h, t, 4))
                    assert unravel_filter_id(fid, f, 4) == (a, s, c, t)
                    seen.add(fid)
    assert seen == set(range(864))


def test_thresholds_exact_and_angle_wrap():
    t = [0.1, 0.2]
    np.testing.assert_array_equal(quantize_thresholds(np.array([0.0, 0.1, 0.15, 0.2, 5.0]), t), [0, 1, 1, 2, 2])
    assert quantize_angle(np.array([0.0]), 24)[0] == 0
    assert quantize_angle(np.array([np.pi - 1e-12]), 24)[0] == 23
    assert quantize_angle(np.array([np.pi]), 24)[0] == 23  # clamped, never out of range
    with pytest.raises(ValueError):
        quantize_angle(np.array([-0.1]), 24)


def test_flat_region_hash_deterministic():
    f = compute_features(np.full((9, 9), 0.3), FC)
    a, s, c = quantize_features(f["angle"], f["strength"], f["coherence"], FC)
    assert (a == 0).all() and (s == 0).all() and (c == 0).all()


def test_scalar_hash_agrees(rng, canon_cfg):
    fc = canon_cfg.features
    for _ in range(200):
        th, st, co = rng.uniform(0, math.pi), 10 ** rng.uniform(-5, 0), rng.random()
        a, s, c = quantize_features(np.array(th), np.array(st), np.array(co), fc)
        assert int(hash_id(a, s, c, fc)) == S.hash_scalar(th, st, co, fc)


def test_config_validation():
    with pytest.raises(ConfigError):
        FeatureConfig(strength_thresholds=(0.2, 0.1)).validate()
    with pytest.raises(ConfigError):
        FeatureConfig(coherence_thresholds=(1.5,)).validate()
    with pytest.raises(ConfigError):
        FeatureConfig(gradient_window=8).validate()


def test_pixel_type_layout_tiles_and_crops():
    m = pixel_type_map(4, 4)
    np.testing.assert_array_equal(m[:2, :2], [[0, 1], [2, 3]])
    assert pixel_type(5, 3) == 3 and pixel_type(4, 2) == 0
    full = pixel_type_map(8, 8)
    # crop starting at an odd absolute coordinate keeps absolute phase
    np.testing.assert_array_equal(pixel_type_map(5, 4, 2, y0=3, x0=1), full[3:8, 1:5])
    # tiles stitched together equal the whole
    top = pixel_type_map(3, 8, 2, 0, 0)
    bot = pixel_type_map(5, 8, 2, 3, 0)
    np.testing.assert_array_equal(np.vstack([top, bot]), full)


def test_isotropic_tensor_has_deterministic_angle():
    """Orientation of an isotropic tensor is rounding noise; Phase 0 pins it to 0 (and scalar agrees)."""
    for a_minus_c in (0.0, 3e-17, -3e-17):
        for b in (0.0, 1e-17, -1e-17):
            _, _, th, _, co = eigen_analysis(np.array(2.0 + a_minus_c), np.array(b), np.array(2.0), FC)
            assert float(th) == 0.0 and float(co) == 0.0
            assert S.eigen_scalar(2.0 + a_minus_c, b, 2.0, FC.flat_epsilon, FC.tensor_snap_rel)[2] == 0.0
    # a genuinely anisotropic tensor keeps its orientation
    _, _, th, _, _ = eigen_analysis(np.array(1.0), np.array(0.0), np.array(3.0), FC)
    assert float(th) == pytest.approx(np.pi / 2)
