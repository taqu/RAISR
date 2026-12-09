import numpy as np
import pytest

from raisr.pixel_type import pixel_type_map
from raisr.polyphase import coordinates as C
from raisr.polyphase.interpolation_basis import (InsufficientSupportError, UnsupportedInterpolationError,
                                                 axis_conversion_matrix, bilinear_taps_1d)
from raisr.polyphase.support import derive_lr_support


def test_phase_mapping_and_inverse():
    assert [C.phase_index(px, py) for py in (0, 1) for px in (0, 1)] == [0, 1, 2, 3]
    for p in range(4):
        px, py = C.phase_xy(p)
        assert px == p & 1 and py == p >> 1 and C.phase_index(px, py) == p
    assert C.hr_pixel(3, 5, 3) == (7, 11) and C.hr_pixel(3, 5, 0) == (6, 10) and C.hr_pixel(3, 5, 1) == (7, 10)
    assert C.hr_to_lr(11) == 5 and C.hr_phase_bit(11) == 1


def test_half_pixel_offsets():
    assert C.phase_offset(0) == -0.25 and C.phase_offset(1) == 0.25
    assert C.sample_coordinate(0) == -0.25 and C.sample_coordinate(3) == 1.25


def test_absolute_phase_for_crops_tiles_and_odd_sizes():
    full = C.phase_map(9, 11)
    np.testing.assert_array_equal(full, pixel_type_map(9, 11))       # identical to Phase 0 pixel types
    np.testing.assert_array_equal(C.phase_map(4, 5, y0=3, x0=7), C.phase_map(12, 18)[3:7, 7:12])
    top, bot = C.phase_map(5, 11, 0, 0), C.phase_map(4, 11, 5, 0)    # tile boundary at odd absolute row
    np.testing.assert_array_equal(np.vstack([top, bot]), full)


@pytest.mark.parametrize("shape", [(1, 1), (3, 5), (4, 4)])
def test_interleave_roundtrip_and_placement(shape, rng):
    ph = rng.random(shape + (4,))
    hr = C.interleave_phases(ph)
    assert hr.shape == (2 * shape[0], 2 * shape[1])
    for y in range(shape[0]):
        for x in range(shape[1]):
            assert hr[2 * y, 2 * x] == ph[y, x, 0] and hr[2 * y, 2 * x + 1] == ph[y, x, 1]
            assert hr[2 * y + 1, 2 * x] == ph[y, x, 2] and hr[2 * y + 1, 2 * x + 1] == ph[y, x, 3]
    np.testing.assert_array_equal(C.deinterleave_phases(hr), ph)
    rgb = rng.random(shape + (4, 3))
    np.testing.assert_array_equal(C.deinterleave_phases(C.interleave_phases(rgb)), rgb)
    with pytest.raises(ValueError):
        C.deinterleave_phases(np.zeros((3, 4)))


def test_halo_analysis():
    assert C.required_halo(5, 3) == 2 and C.feature_radius(3) == 2
    assert C.required_halo(3, 5) == 3 and C.required_halo(7, 3) == 3
    assert C.input_tile_size(8, 5, 3) == 12
    assert C.tile_ranges(10, 4) == [(0, 4), (4, 8), (8, 10)]


def test_default_support_is_7x7_and_per_phase():
    s = derive_lr_support(11, 2, "bilinear")
    assert s.size == 7 and s.radius == 3 and s.width == s.height == 7 and s.is_square
    assert s.per_phase_x == ((-3, 3), (-3, 3))
    assert s.per_phase_y == s.per_phase_x
    # smaller HR filters derive smaller support
    assert derive_lr_support(3).size == 3 and derive_lr_support(5).size == 5
    one = derive_lr_support(1)       # identity HR filter -> bilinear phase filter: asymmetric per phase
    assert one.per_phase_x == ((-1, 0), (0, 1)) and one.size == 3


def test_support_taps_match_spec_ranges():
    # spec section 10: phase 0 samples span -2.75..+2.25, phase 1 -2.25..+2.75
    for p, (lo, hi) in {0: (-2.75, 2.25), 1: (-2.25, 2.75)}.items():
        ts = [(p + d + 0.5) / 2 - 0.5 for d in range(-5, 6)]
        assert min(ts) == lo and max(ts) == hi


def test_support_rejections():
    with pytest.raises(UnsupportedInterpolationError):
        derive_lr_support(11, 2, "bicubic")
    with pytest.raises(UnsupportedInterpolationError):
        derive_lr_support(11, 2, "bilinear", "corner_aligned")
    with pytest.raises(ValueError):
        derive_lr_support(10)
    ns = derive_lr_support((5, 11))
    assert not ns.is_square and ns.height == 5 and ns.width == 7
    with pytest.raises(InsufficientSupportError):
        axis_conversion_matrix(11, 0, 2, 2)      # radius 2 cannot hold an 11-tap filter


def test_bilinear_taps_exact_and_sum_one():
    for p in (0, 1):
        for d in range(-5, 6):
            taps = bilinear_taps_1d(p, d)
            assert sum(w for _, w in taps) == 1 and len(taps) == 2
    assert [(o, float(w)) for o, w in bilinear_taps_1d(0, 0)] == [(-1, 0.25), (0, 0.75)]
    assert [(o, float(w)) for o, w in bilinear_taps_1d(1, 0)] == [(0, 0.75), (1, 0.25)]
