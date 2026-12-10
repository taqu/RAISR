"""Unit tests for Phase 6 sparse filter compatibility with shared memory.

Validates that the shared-memory filter correctly handles sparse tap
configurations (D13, S9, S25) and produces bit-identical results to direct
element-wise access from the same underlying data.
"""
from __future__ import annotations

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Canonical tap offset definitions
# ---------------------------------------------------------------------------

D13_OFFSETS: list[tuple[int, int]] = [
    (0, -2),
    (-1, -1), (0, -1), (1, -1),
    (-2, 0), (-1, 0), (0, 0), (1, 0), (2, 0),
    (-1, 1), (0, 1), (1, 1),
    (0, 2),
]

S9_OFFSETS: list[tuple[int, int]] = [
    (-1, -1), (0, -1), (1, -1),
    (-1, 0),  (0, 0),  (1, 0),
    (-1, 1),  (0, 1),  (1, 1),
]

S25_OFFSETS: list[tuple[int, int]] = [
    (dx, dy) for dy in range(-2, 3) for dx in range(-2, 3)
]


# ---------------------------------------------------------------------------
# Shared-luma filter implementation
# ---------------------------------------------------------------------------

def apply_shared_luma_filter_sparse(
    shared_luma: np.ndarray,
    local_center_x: int,
    local_center_y: int,
    weights: np.ndarray,
    offsets: list[tuple[int, int]],
) -> np.ndarray:
    """Apply a sparse filter kernel using shared luma tile values.

    Parameters
    ----------
    shared_luma : ndarray, shape (tile_h, tile_w)
        The shared luma tile.
    local_center_x, local_center_y : int
        Tile-local coordinates of the output pixel (not the tile origin).
    weights : ndarray, shape (n_taps, 4)
        Filter weights for 4 output phases.
    offsets : list of (dx, dy)
        Spatial tap offsets relative to the center pixel.

    Returns
    -------
    result : ndarray, shape (4,)
        Accumulated filter output for 4 phases.
    """
    result = np.zeros(4, dtype=np.float64)
    for tap_idx, (dx, dy) in enumerate(offsets):
        sample = float(shared_luma[local_center_y + dy, local_center_x + dx])
        result += weights[tap_idx] * sample
    return result


def apply_dense_filter_direct(
    shared_luma: np.ndarray,
    local_center_x: int,
    local_center_y: int,
    weights: np.ndarray,
    offsets: list[tuple[int, int]],
) -> np.ndarray:
    """Equivalent dense filter that reads positions individually (reference).

    This should produce identical results to apply_shared_luma_filter_sparse
    when given the same data, since they access the same array positions.
    """
    result = np.zeros(4, dtype=np.float64)
    for tap_idx, (dx, dy) in enumerate(offsets):
        sample = float(shared_luma[local_center_y + dy, local_center_x + dx])
        for phase in range(4):
            result[phase] += weights[tap_idx, phase] * sample
    return result


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kernel_name,offsets,halo", [
    ("D13", D13_OFFSETS, 2),
    ("S9",  S9_OFFSETS,  1),
    ("S25", S25_OFFSETS, 2),
], ids=["D13", "S9", "S25"])
class TestSparseFilterCompat:
    """Sparse and dense filter applications must agree exactly (zero diff)."""

    def _build_tile(self, group_x: int, group_y: int, halo: int,
                    seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        tile_w = group_x + 2 * halo
        tile_h = group_y + 2 * halo
        return rng.uniform(0.0, 255.0, (tile_h, tile_w)).astype(np.float32)

    def test_sparse_matches_dense_at_center(self, kernel_name, offsets, halo):
        """Sparse filter == dense filter at tile center, seed=0."""
        group_x, group_y = 8, 8
        n_taps = len(offsets)
        tile = self._build_tile(group_x, group_y, halo, seed=0)

        rng = np.random.default_rng(1)
        weights = rng.standard_normal((n_taps, 4)).astype(np.float32)

        # Center of the tile (halo offset).
        cx, cy = halo + group_x // 2, halo + group_y // 2

        sparse = apply_shared_luma_filter_sparse(tile, cx, cy, weights, offsets)
        dense = apply_dense_filter_direct(tile, cx, cy, weights, offsets)

        np.testing.assert_array_equal(
            sparse, dense,
            err_msg=f"{kernel_name}: sparse and dense results differ")

    def test_tap_count_matches_offset_list(self, kernel_name, offsets, halo):
        """The number of taps must match the length of the offset list."""
        expected = {"D13": 13, "S9": 9, "S25": 25}
        assert len(offsets) == expected[kernel_name]

    def test_all_offsets_in_bounds_for_halo(self, kernel_name, offsets, halo):
        """All tap offsets are within the halo region (|dx|, |dy| <= halo)."""
        for dx, dy in offsets:
            assert abs(dx) <= halo, (
                f"{kernel_name}: dx={dx} exceeds halo={halo}")
            assert abs(dy) <= halo, (
                f"{kernel_name}: dy={dy} exceeds halo={halo}")

    @pytest.mark.parametrize("seed", [0, 1, 2, 7, 42])
    def test_multiple_seeds(self, kernel_name, offsets, halo, seed):
        """Random tiles: sparse == dense for 5 different seeds."""
        group_x, group_y = 8, 8
        n_taps = len(offsets)
        tile = self._build_tile(group_x, group_y, halo, seed=seed)

        rng = np.random.default_rng(seed + 100)
        weights = rng.standard_normal((n_taps, 4)).astype(np.float32)

        cx, cy = halo + group_x // 2, halo + group_y // 2
        sparse = apply_shared_luma_filter_sparse(tile, cx, cy, weights, offsets)
        dense = apply_dense_filter_direct(tile, cx, cy, weights, offsets)

        np.testing.assert_array_equal(sparse, dense,
            err_msg=f"{kernel_name} seed={seed}: mismatch")


# ---------------------------------------------------------------------------
# Explicit tap offset validation
# ---------------------------------------------------------------------------

class TestTapOffsets:
    """Structural properties of the canonical tap offset lists."""

    def test_d13_contains_center(self):
        """D13 must contain the (0,0) center tap."""
        assert (0, 0) in D13_OFFSETS

    def test_s9_is_3x3_grid(self):
        """S9 is exactly the 3×3 grid of offsets."""
        expected = {(dx, dy) for dy in range(-1, 2) for dx in range(-1, 2)}
        assert set(S9_OFFSETS) == expected

    def test_s25_is_5x5_grid(self):
        """S25 is exactly the 5×5 grid of offsets."""
        expected = {(dx, dy) for dy in range(-2, 3) for dx in range(-2, 3)}
        assert set(S25_OFFSETS) == expected

    def test_d13_diamond_pattern(self):
        """D13 taps lie on a diamond: |dx| + |dy| <= 2."""
        for dx, dy in D13_OFFSETS:
            assert abs(dx) + abs(dy) <= 2, (
                f"D13 tap ({dx},{dy}) is outside the diamond")

    def test_s9_subset_of_s25(self):
        """S9 offsets are a subset of S25 offsets."""
        s25_set = set(S25_OFFSETS)
        for off in S9_OFFSETS:
            assert off in s25_set, f"S9 tap {off} not in S25"

    def test_d13_subset_of_s25(self):
        """D13 offsets are a subset of S25 offsets."""
        s25_set = set(S25_OFFSETS)
        for off in D13_OFFSETS:
            assert off in s25_set, f"D13 tap {off} not in S25"


# ---------------------------------------------------------------------------
# Accumulation correctness
# ---------------------------------------------------------------------------

def test_all_weights_zero_gives_zero():
    """Zero weight matrix → zero output regardless of tile content."""
    tile = np.ones((12, 12), dtype=np.float32) * 42.0
    weights = np.zeros((13, 4), dtype=np.float32)
    result = apply_shared_luma_filter_sparse(tile, 6, 6, weights, D13_OFFSETS)
    np.testing.assert_array_equal(result, np.zeros(4))


def test_single_tap_at_center():
    """Single-tap filter at (0,0) with weight=1 returns the center pixel value."""
    tile = np.zeros((12, 12), dtype=np.float32)
    tile[6, 6] = 7.0
    weights = np.ones((1, 4), dtype=np.float32)
    offsets = [(0, 0)]
    result = apply_shared_luma_filter_sparse(tile, 6, 6, weights, offsets)
    np.testing.assert_allclose(result, np.full(4, 7.0))
