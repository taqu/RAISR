"""Unit tests for Phase 6 cooperative tile loading.

CPU simulation of the groupshared tile load schedule. Verifies that every tile
element is written exactly once, source coordinates are correctly clamped, and
signed-integer arithmetic at negative origins is handled properly.
"""
from __future__ import annotations

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Reference implementation
# ---------------------------------------------------------------------------

def simulate_cooperative_loading(
    group_x: int,
    group_y: int,
    halo: int,
    image_w: int,
    image_h: int,
    group_origin_x: int,
    group_origin_y: int,
) -> np.ndarray:
    """CPU simulation of GPU cooperative tile loading.

    Returns a 2D array of shape (tile_h, tile_w) where each element holds
    the clamped flat source index  ``clamp(src_x, 0, image_w-1) +
    clamp(src_y, 0, image_h-1) * image_w``, using numpy int32 arithmetic to
    mirror GPU signed-integer semantics.

    The loading loop assigns each of the ``GROUP_X * GROUP_Y`` threads one or
    more tile elements in row-major order (round-robin coverage).  Every
    element is written exactly once.
    """
    tile_w = np.int32(group_x + 2 * halo)
    tile_h = np.int32(group_y + 2 * halo)
    tile_elements = int(tile_w) * int(tile_h)
    group_threads = group_x * group_y

    # Sentinel fill to detect unwritten elements.
    SENTINEL = np.int64(-1)
    tile = np.full((int(tile_h), int(tile_w)), SENTINEL, dtype=np.int64)
    write_count = np.zeros((int(tile_h), int(tile_w)), dtype=np.int32)

    # Round-robin cooperative loading: thread (tx, ty) handles indices
    # linear_idx = ty*group_x + tx, ty+group_y, ty+2*group_y, ...
    for thread_linear in range(group_threads):
        idx = thread_linear
        while idx < tile_elements:
            tile_local_y = idx // int(tile_w)
            tile_local_x = idx % int(tile_w)

            # Signed arithmetic — origin can be negative.
            src_x = np.int32(group_origin_x) - np.int32(halo) + np.int32(tile_local_x)
            src_y = np.int32(group_origin_y) - np.int32(halo) + np.int32(tile_local_y)

            clamped_x = int(np.clip(src_x, 0, image_w - 1))
            clamped_y = int(np.clip(src_y, 0, image_h - 1))

            flat = clamped_x + clamped_y * image_w
            tile[tile_local_y, tile_local_x] = flat
            write_count[tile_local_y, tile_local_x] += 1

            idx += group_threads

    return tile


def _all_groups(image_w: int, image_h: int,
                group_x: int, group_y: int) -> list[tuple[int, int]]:
    """Return the set of group origins (in pixels) for the given image."""
    origins = []
    ox = 0
    while ox < image_w:
        oy = 0
        while oy < image_h:
            origins.append((ox, oy))
            oy += group_y
        ox += group_x
    return origins


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _reference_tile(group_x: int, group_y: int, halo: int,
                    image_w: int, image_h: int,
                    gox: int, goy: int) -> np.ndarray:
    """Build the expected tile directly (without simulation loop)."""
    tile_w = group_x + 2 * halo
    tile_h = group_y + 2 * halo
    tile = np.empty((tile_h, tile_w), dtype=np.int64)
    for ty in range(tile_h):
        for tx in range(tile_w):
            sx = int(np.clip(np.int32(gox) - np.int32(halo) + np.int32(tx),
                             0, image_w - 1))
            sy = int(np.clip(np.int32(goy) - np.int32(halo) + np.int32(ty),
                             0, image_h - 1))
            tile[ty, tx] = sx + sy * image_w
    return tile


# ---------------------------------------------------------------------------
# Parametrised test: single group positions
# ---------------------------------------------------------------------------

GROUP_PARAMS = pytest.mark.parametrize("group_x,group_y,halo", [
    (8, 8, 1),
    (8, 8, 2),
    (16, 8, 2),
    (8, 16, 2),
])


@GROUP_PARAMS
class TestCooperativeLoadingCoverage:
    """Every tile element must be written exactly once and match clamped coords."""

    def _check(self, group_x, group_y, halo, image_w, image_h, gox, goy):
        tile_w = group_x + 2 * halo
        tile_h = group_y + 2 * halo

        sim = simulate_cooperative_loading(group_x, group_y, halo,
                                           image_w, image_h, gox, goy)
        ref = _reference_tile(group_x, group_y, halo, image_w, image_h, gox, goy)

        # No sentinel remains.
        assert np.all(sim >= 0), "Some tile elements were never written"

        # Must exactly match the clamped reference.
        assert sim.shape == (tile_h, tile_w)
        np.testing.assert_array_equal(sim, ref)

    def test_group_at_origin(self, group_x, group_y, halo):
        """Group at (0,0): top-left halo is clamped to row/col 0."""
        self._check(group_x, group_y, halo, 64, 64, 0, 0)

    def test_group_interior(self, group_x, group_y, halo):
        """Group in the interior: no clamping expected."""
        self._check(group_x, group_y, halo, 64, 64,
                    group_x * 2, group_y * 2)

    def test_group_right_edge(self, group_x, group_y, halo):
        """Group at right edge: right halo is clamped to last column."""
        origin_x = max(0, 64 - group_x)
        self._check(group_x, group_y, halo, 64, 64, origin_x, 0)

    def test_group_bottom_edge(self, group_x, group_y, halo):
        """Group at bottom edge: bottom halo is clamped to last row."""
        origin_y = max(0, 64 - group_y)
        self._check(group_x, group_y, halo, 64, 64, 0, origin_y)

    def test_group_bottom_right_corner(self, group_x, group_y, halo):
        """Group at bottom-right corner: both halos clamped."""
        origin_x = max(0, 64 - group_x)
        origin_y = max(0, 64 - group_y)
        self._check(group_x, group_y, halo, 64, 64, origin_x, origin_y)


# ---------------------------------------------------------------------------
# Tests: small and edge-case image sizes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("image_w,image_h", [
    (1, 1),
    (7, 1),
    (1, 7),
    (7, 7),
    (8, 8),
    (9, 9),
    (13, 17),
    (17, 13),
    (1920, 1080),
])
def test_all_groups_cover_tile(image_w, image_h):
    """All group origins for an 8×8/halo=2 config produce correct tiles."""
    group_x, group_y, halo = 8, 8, 2
    for gox, goy in _all_groups(image_w, image_h, group_x, group_y):
        sim = simulate_cooperative_loading(group_x, group_y, halo,
                                           image_w, image_h, gox, goy)
        ref = _reference_tile(group_x, group_y, halo, image_w, image_h, gox, goy)
        np.testing.assert_array_equal(sim, ref,
            err_msg=f"Mismatch at group origin ({gox},{goy}) for {image_w}×{image_h}")


# ---------------------------------------------------------------------------
# Tests: signed-integer arithmetic at negative origins
# ---------------------------------------------------------------------------

def test_signed_origin_x_negative():
    """Group origin x=0: src_x for halo column = 0-halo < 0, must clamp to 0."""
    tile = simulate_cooperative_loading(8, 8, 2, 32, 32, 0, 0)
    # All elements in tile column 0 must have source x == 0
    for ty in range(tile.shape[0]):
        flat_val = int(tile[ty, 0])
        src_x = flat_val % 32
        assert src_x == 0, f"Row {ty}, col 0: expected src_x=0, got {src_x}"


def test_signed_origin_y_negative():
    """Group origin y=0: src_y for halo row = 0-halo < 0, must clamp to 0."""
    tile = simulate_cooperative_loading(8, 8, 2, 32, 32, 0, 0)
    for tx in range(tile.shape[1]):
        flat_val = int(tile[0, tx])
        src_y = flat_val // 32
        assert src_y == 0, f"Row 0, col {tx}: expected src_y=0, got {src_y}"


def test_int32_no_overflow_large_image():
    """1920×1080: group_origin - halo computed as int32 must not overflow."""
    # group at (1912, 1072): 1912 - 2 = 1910 is positive, fine.
    # group at (0, 0): 0 - 2 = -2 as int32, correctly clamped.
    tile = simulate_cooperative_loading(8, 8, 2, 1920, 1080, 0, 0)
    assert tile.shape == (12, 12)
    assert np.all(tile >= 0)
    assert np.all(tile < 1920 * 1080)


def test_1x1_image_all_clamped():
    """1×1 image: every tile element must map to source coordinate (0,0)=flat 0."""
    tile = simulate_cooperative_loading(8, 8, 2, 1, 1, 0, 0)
    np.testing.assert_array_equal(tile, np.zeros((12, 12), dtype=np.int64))


# ---------------------------------------------------------------------------
# Tests: partial groups (image not divisible by group size)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("image_w,image_h", [(9, 9), (13, 17)])
def test_partial_group_clamps_correctly(image_w, image_h):
    """Group origins beyond image boundary produce tiles with edge-clamped values."""
    group_x, group_y, halo = 8, 8, 2

    # Last group origin may be at a position where the group extends past the image.
    last_gox = (image_w // group_x) * group_x
    last_goy = (image_h // group_y) * group_y

    sim = simulate_cooperative_loading(group_x, group_y, halo,
                                       image_w, image_h, last_gox, last_goy)
    ref = _reference_tile(group_x, group_y, halo,
                          image_w, image_h, last_gox, last_goy)
    np.testing.assert_array_equal(sim, ref)


def test_no_gaps_no_double_writes():
    """Explicit check: write_count is exactly 1 for every tile element."""
    group_x, group_y, halo = 8, 8, 2
    tile_w = group_x + 2 * halo
    tile_h = group_y + 2 * halo
    group_threads = group_x * group_y
    tile_elements = tile_w * tile_h

    # Re-implement with explicit write_count tracking.
    write_count = np.zeros((tile_h, tile_w), dtype=np.int32)
    for thread_linear in range(group_threads):
        idx = thread_linear
        while idx < tile_elements:
            ty = idx // tile_w
            tx = idx % tile_w
            write_count[ty, tx] += 1
            idx += group_threads

    np.testing.assert_array_equal(write_count,
                                   np.ones((tile_h, tile_w), dtype=np.int32),
                                   err_msg="Some elements written != 1 times")
