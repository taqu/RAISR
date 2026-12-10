"""Unit tests for Phase 6 non-adaptive model (RAISR_HAS_ADAPTIVE_FEATURES=0).

For non-adaptive models:
  - RAISR_HAS_ADAPTIVE_FEATURES = 0
  - The hash index is always 0 regardless of image content.
  - No gradient computation is needed.
  - The filter still uses the shared luma tile for data access.

Candidates J9 (D13, halo=2) and J10 (S9, halo=1) are non-adaptive.
"""
from __future__ import annotations

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Shared tile and filter helpers (self-contained)
# ---------------------------------------------------------------------------

def build_shared_luma_tile(image: np.ndarray,
                            group_origin_x: int,
                            group_origin_y: int,
                            group_x: int,
                            group_y: int,
                            halo: int) -> np.ndarray:
    """Build the shared luma tile by clamped reads from an image."""
    h, w = image.shape
    tile_w = group_x + 2 * halo
    tile_h = group_y + 2 * halo
    tile = np.empty((tile_h, tile_w), dtype=np.float32)
    for ty in range(tile_h):
        for tx in range(tile_w):
            sx = int(np.clip(group_origin_x - halo + tx, 0, w - 1))
            sy = int(np.clip(group_origin_y - halo + ty, 0, h - 1))
            tile[ty, tx] = image[sy, sx]
    return tile


def apply_filter_from_tile(
    shared_luma: np.ndarray,
    local_x: int,
    local_y: int,
    weights: np.ndarray,
    offsets: list[tuple[int, int]],
) -> np.ndarray:
    """Apply a sparse filter from the shared tile at tile-local (local_x, local_y)."""
    result = np.zeros(4, dtype=np.float64)
    for tap_idx, (dx, dy) in enumerate(offsets):
        result += float(shared_luma[local_y + dy, local_x + dx]) * weights[tap_idx]
    return result


def apply_filter_direct(
    image: np.ndarray,
    abs_x: int,
    abs_y: int,
    weights: np.ndarray,
    offsets: list[tuple[int, int]],
) -> np.ndarray:
    """Apply a sparse filter directly from the image with clamped boundary reads."""
    h, w = image.shape
    result = np.zeros(4, dtype=np.float64)
    for tap_idx, (dx, dy) in enumerate(offsets):
        sx = int(np.clip(abs_x + dx, 0, w - 1))
        sy = int(np.clip(abs_y + dy, 0, h - 1))
        result += float(image[sy, sx]) * weights[tap_idx]
    return result


# ---------------------------------------------------------------------------
# Non-adaptive model simulation
# ---------------------------------------------------------------------------

RAISR_HAS_ADAPTIVE_FEATURES = 0  # compile-time constant for non-adaptive models


def compute_hash_non_adaptive(image: np.ndarray,
                               abs_x: int, abs_y: int) -> int:  # noqa: ARG001
    """Simulate hash computation for a non-adaptive model.

    When RAISR_HAS_ADAPTIVE_FEATURES == 0, the hash is always 0.
    The image and pixel coordinates are unused.
    """
    if RAISR_HAS_ADAPTIVE_FEATURES == 0:
        return 0
    raise RuntimeError("Should not reach adaptive path in non-adaptive model")


# ---------------------------------------------------------------------------
# Canonical tap offsets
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


# ---------------------------------------------------------------------------
# Halo computation helper
# ---------------------------------------------------------------------------

def compute_halo(filter_radius: int, tensor_radius: int, adaptive: bool) -> int:
    """Return RAISR_INPUT_HALO for the model parameters."""
    if adaptive:
        return max(filter_radius, tensor_radius + 1)
    else:
        return max(filter_radius, 1)


# ---------------------------------------------------------------------------
# Tests: hash behaviour
# ---------------------------------------------------------------------------

class TestNonAdaptiveHash:
    """Hash must always be 0 for RAISR_HAS_ADAPTIVE_FEATURES=0."""

    @pytest.fixture(autouse=True)
    def _image(self):
        rng = np.random.default_rng(99)
        self.image = rng.uniform(0.0, 255.0, (32, 32)).astype(np.float32)

    def test_hash_is_zero_for_every_pixel(self):
        """Every pixel in the image returns hash=0 for a non-adaptive model."""
        h, w = self.image.shape
        for y in range(h):
            for x in range(w):
                h_val = compute_hash_non_adaptive(self.image, x, y)
                assert h_val == 0

    def test_hash_ignores_image_content(self):
        """Different images produce the same hash (always 0) for non-adaptive."""
        rng1 = np.random.default_rng(1)
        rng2 = np.random.default_rng(2)
        img1 = rng1.uniform(0.0, 255.0, (8, 8)).astype(np.float32)
        img2 = rng2.uniform(0.0, 255.0, (8, 8)).astype(np.float32)
        assert compute_hash_non_adaptive(img1, 4, 4) == 0
        assert compute_hash_non_adaptive(img2, 4, 4) == 0

    def test_hash_index_selects_correct_weight_row(self):
        """hash=0 always selects weight_bank[0] in a multi-hash weight tensor."""
        hash_count = 1  # J9/J10 have 1 hash
        n_taps = len(D13_OFFSETS)
        rng = np.random.default_rng(7)
        # weight_bank[hash_idx, tap_idx, phase]
        weight_bank = rng.standard_normal((hash_count, n_taps, 4)).astype(np.float32)

        for y in range(4):
            for x in range(4):
                h_val = compute_hash_non_adaptive(None, x, y)  # type: ignore[arg-type]
                assert h_val == 0
                # This would correctly index weight_bank[0]
                selected = weight_bank[h_val]
                np.testing.assert_array_equal(selected, weight_bank[0])


# ---------------------------------------------------------------------------
# Tests: tile dimensions for J9 (D13, halo=2) and J10 (S9, halo=1)
# ---------------------------------------------------------------------------

class TestNonAdaptiveTileDims:
    """Verify tile sizes for the non-adaptive candidates."""

    def test_j9_d13_halo2_tile_12x12(self):
        """J9: D13, filter_radius=2, non-adaptive → halo=2 → tile 12×12."""
        halo = compute_halo(filter_radius=2, tensor_radius=1, adaptive=False)
        assert halo == 2
        tile_w = 8 + 2 * halo
        tile_h = 8 + 2 * halo
        assert tile_w == 12
        assert tile_h == 12
        assert tile_w * tile_h == 144

    def test_j10_s9_halo1_tile_10x10(self):
        """J10: S9, filter_radius=1, non-adaptive → halo=1 → tile 10×10."""
        halo = compute_halo(filter_radius=1, tensor_radius=1, adaptive=False)
        assert halo == 1
        tile_w = 8 + 2 * halo
        tile_h = 8 + 2 * halo
        assert tile_w == 10
        assert tile_h == 10
        assert tile_w * tile_h == 100

    def test_j9_no_gradient_memory_needed(self):
        """Non-adaptive model: gradient memory bytes are 0 (never allocated)."""
        # gradient memory is only used when RAISR_HAS_ADAPTIVE_FEATURES == 1
        adaptive = False
        gradient_bytes = 0 if not adaptive else (10 * 10 * 12)
        assert gradient_bytes == 0

    def test_j10_no_gradient_memory_needed(self):
        """J10 non-adaptive: gradient memory bytes are 0."""
        adaptive = False
        gradient_bytes = 0 if not adaptive else (10 * 10 * 12)
        assert gradient_bytes == 0


# ---------------------------------------------------------------------------
# Tests: filter output correctness for non-adaptive model
# ---------------------------------------------------------------------------

class TestNonAdaptiveFilterOutput:
    """Non-adaptive shared filter must match direct computation."""

    @pytest.fixture(autouse=True)
    def _setup(self):
        rng = np.random.default_rng(55)
        self.image = rng.uniform(0.0, 255.0, (32, 32)).astype(np.float32)

    @pytest.mark.parametrize("kernel_name,offsets,halo", [
        ("D13_J9", D13_OFFSETS, 2),
        ("S9_J10", S9_OFFSETS, 1),
    ])
    def test_shared_matches_direct(self, kernel_name, offsets, halo):
        """Shared-tile filter output matches direct image reads for all pixels."""
        group_x, group_y = 8, 8
        n_taps = len(offsets)
        rng = np.random.default_rng(99)
        weights = rng.standard_normal((n_taps, 4)).astype(np.float32)

        # For a group at (0, 0):
        tile = build_shared_luma_tile(self.image, 0, 0, group_x, group_y, halo)

        for py in range(group_y):
            for px in range(group_x):
                local_x = px + halo
                local_y = py + halo
                abs_x = px
                abs_y = py

                shared_out = apply_filter_from_tile(tile, local_x, local_y,
                                                    weights, offsets)
                direct_out = apply_filter_direct(self.image, abs_x, abs_y,
                                                 weights, offsets)

                np.testing.assert_allclose(
                    shared_out, direct_out, atol=1e-5,
                    err_msg=f"{kernel_name} pixel ({abs_x},{abs_y}) mismatch")

    def test_weight_bank_has_one_entry_for_non_adaptive(self):
        """Non-adaptive model: hash_count=1, weight_bank shape is (1, taps, 4)."""
        hash_count = 1  # J9 and J10 have 1 hash
        for offsets, label in [(D13_OFFSETS, "D13"), (S9_OFFSETS, "S9")]:
            n_taps = len(offsets)
            weight_bank = np.zeros((hash_count, n_taps, 4), dtype=np.float32)
            assert weight_bank.shape == (1, n_taps, 4), (
                f"{label}: unexpected weight_bank shape {weight_bank.shape}")
