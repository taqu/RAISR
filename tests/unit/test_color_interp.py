import numpy as np
import pytest

from raisr.color import luma, rgb_to_ycbcr, ycbcr_to_rgb
from raisr.interpolation import axis_taps, resize, upscale
from reference import scalar as S


def test_ycbcr_known_values():
    ycc = rgb_to_ycbcr(np.array([[[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]]))
    np.testing.assert_allclose(ycc[0, 0], [0.299, 0.5 - 0.299 / 1.772, 1.0], atol=1e-12)
    np.testing.assert_allclose(ycc[0, 1, 0], 0.587)
    np.testing.assert_allclose(ycc[0, 2, 0], 0.114)
    np.testing.assert_allclose(ycc[0, 3], [1.0, 0.5, 0.5])


def test_roundtrip_and_gray_and_ranges(rng):
    rgb = rng.random((16, 16, 3))
    np.testing.assert_allclose(ycbcr_to_rgb(rgb_to_ycbcr(rgb)), rgb, atol=1e-12)
    g = np.repeat(rng.random((8, 8, 1)), 3, axis=2)
    ycc = rgb_to_ycbcr(g)
    np.testing.assert_allclose(ycc[..., 1:], 0.5, atol=1e-12)
    np.testing.assert_allclose(ycc[..., 0], g[..., 0], atol=1e-12)
    assert ycc.min() >= -1e-12 and ycc.max() <= 1 + 1e-12
    np.testing.assert_allclose(luma(rgb), rgb_to_ycbcr(rgb)[..., 0])


def test_dimensions_constant_and_single_pixel(rng):
    for m in ("bilinear", "bicubic"):
        assert upscale(rng.random((5, 7)), 2, m).shape == (10, 14)
        np.testing.assert_allclose(upscale(np.full((4, 4), 0.3), 2, m), 0.3, atol=1e-12)
        np.testing.assert_allclose(upscale(np.array([[0.7]]), 2, m), 0.7, atol=1e-12)


def test_bilinear_known_values():
    lr = np.array([[0.0, 1.0], [2.0, 3.0]])
    hr = upscale(lr, 2, "bilinear")
    # hr x=0 -> lr -0.25 (clamped to 0); hr x=1 -> lr 0.25; hr x=2 -> 0.75; hr x=3 -> 1.25 (clamped)
    np.testing.assert_allclose(hr[0], [0.0, 0.25, 0.75, 1.0])
    np.testing.assert_allclose(hr[:, 0], [0.0, 0.5, 1.5, 2.0])
    # hr(1,1): lr coords (0.25, 0.25) -> 0.75*0.75*0 + 0.75*0.25*1 + 0.25*0.75*2 + 0.25*0.25*3
    np.testing.assert_allclose(hr[1, 1], 0.75 * 0.25 * 1 + 0.25 * 0.75 * 2 + 0.25 * 0.25 * 3)


def test_pixel_center_alignment_matches_taps():
    idx, w = axis_taps(4, 8, "bilinear")
    # hr 3 -> lr (3 + 0.5)/2 - 0.5 = 1.25 : taps (1, 2) weights (0.75, 0.25)
    assert idx[0][3] == 1 and idx[1][3] == 2
    np.testing.assert_allclose([w[0][3], w[1][3]], [0.75, 0.25])


def test_vectorized_matches_scalar_bilinear(rng):
    a = rng.random((6, 9))
    np.testing.assert_allclose(upscale(a, 2, "bilinear"), S.upscale_bilinear(a), atol=1e-12)


def test_bicubic_reproduces_linear_ramp_interior():
    a = np.tile(np.arange(10, dtype=float), (4, 1))
    hr = upscale(a, 2, "bicubic")
    expect = (np.arange(20) + 0.5) / 2 - 0.5
    np.testing.assert_allclose(hr[0, 4:-4], expect[4:-4], atol=1e-12)


def test_invalid_resize():
    with pytest.raises(ValueError):
        resize(np.zeros((0, 3)), 2, 2)
    with pytest.raises(ValueError):
        resize(np.zeros(5), 2, 2)
