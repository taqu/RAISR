"""Unit tests for Phase 6 tile dimension calculations.

Validates the groupshared memory tile sizing formulas for all Phase 6 GPU
shader variants. Tests cover halo computation, tile sizes, gradient tile sizes,
per-variant shared memory byte counts, and efficiency metrics.
"""
from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# Reference formulas (pure Python, no GPU needed)
# ---------------------------------------------------------------------------

def compute_halo(filter_radius: int, tensor_radius: int, adaptive: bool) -> int:
    """Return RAISR_INPUT_HALO for the given model parameters.

    For adaptive models the halo must cover both the filter radius and the
    tensor gradient window (tensor_radius + 1 for centred difference).
    For non-adaptive models a halo of 1 is sufficient for colour reconstruction;
    the filter radius may still force a larger value.
    """
    if adaptive:
        return max(filter_radius, tensor_radius + 1)
    else:
        return max(filter_radius, 1)


def tile_dims(group_x: int, group_y: int, halo: int) -> tuple[int, int, int]:
    """Return (tile_w, tile_h, tile_elements)."""
    w = group_x + 2 * halo
    h = group_y + 2 * halo
    return w, h, w * h


def gradient_tile_dims(group_x: int, group_y: int,
                       tensor_radius: int) -> tuple[int, int, int]:
    """Return (grad_w, grad_h, grad_elements)."""
    w = group_x + 2 * tensor_radius
    h = group_y + 2 * tensor_radius
    return w, h, w * h


def shared_luma_bytes(tile_elements: int) -> int:
    return tile_elements * 4


def shared_gradient_product_bytes(grad_elements: int) -> int:
    """3 floats (Gxx, Gxy, Gyy) × 4 bytes each."""
    return grad_elements * 12


def shared_color_bytes(tile_elements: int) -> int:
    """3 floats (Y, Cb, Cr) × 4 bytes each."""
    return tile_elements * 12


def variant_shared_bytes(variant: str, group_x: int, group_y: int,
                         halo: int, tensor_radius: int) -> int:
    """Return theoretical shared-memory bytes for a named variant G0-G5."""
    tw, th, te = tile_dims(group_x, group_y, halo)
    gw, gh, ge = gradient_tile_dims(group_x, group_y, tensor_radius)
    luma = shared_luma_bytes(te)

    if variant == "G0":
        return 0  # no shared memory (baseline)
    elif variant == "G1":
        return luma
    elif variant == "G2":
        return shared_color_bytes(te)   # 3 floats Y/Cb/Cr per element
    elif variant == "G3":
        # luma + Gx + Gy (2 gradient arrays)
        return luma + 2 * ge * 4
    elif variant == "G4":
        # luma + Gxx + Gxy + Gyy (3 gradient-product arrays)
        return luma + shared_gradient_product_bytes(ge)
    elif variant == "G5":
        # G4 plus horizontal intermediate strip (Gx_row, Gy_row per output row)
        horiz_strip = 3 * group_x * gh * 4
        return luma + shared_gradient_product_bytes(ge) + horiz_strip
    else:
        raise ValueError(f"Unknown variant: {variant!r}")


# ---------------------------------------------------------------------------
# Tests: basic tile dimension formulas
# ---------------------------------------------------------------------------

class TestTileDimensions:
    """Verify tile and gradient tile dimension calculations."""

    def test_8x8_halo2_tensor1(self):
        """8×8 group, halo=2, tensor_radius=1: tile=12×12=144, grad=10×10=100."""
        tw, th, te = tile_dims(8, 8, 2)
        assert tw == 12
        assert th == 12
        assert te == 144

        gw, gh, ge = gradient_tile_dims(8, 8, 1)
        assert gw == 10
        assert gh == 10
        assert ge == 100

        assert shared_luma_bytes(te) == 576

    def test_8x8_halo1_tensor1(self):
        """8×8 group, halo=1, tensor_radius=1: tile=10×10=100, grad=10×10=100."""
        tw, th, te = tile_dims(8, 8, 1)
        assert tw == 10
        assert th == 10
        assert te == 100

        gw, gh, ge = gradient_tile_dims(8, 8, 1)
        assert gw == 10
        assert gh == 10
        assert ge == 100

        assert shared_luma_bytes(te) == 400

    def test_16x8_halo2(self):
        """16×8 group, halo=2: tile=20×12=240, gradient tile=18×10=180."""
        tw, th, te = tile_dims(16, 8, 2)
        assert tw == 20
        assert th == 12
        assert te == 240

        gw, gh, ge = gradient_tile_dims(16, 8, 1)
        assert gw == 18
        assert gh == 10
        assert ge == 180

    def test_16x16_halo2(self):
        """16×16 group, halo=2: tile=20×20=400, gradient tile=18×18=324."""
        tw, th, te = tile_dims(16, 16, 2)
        assert tw == 20
        assert th == 20
        assert te == 400

        gw, gh, ge = gradient_tile_dims(16, 16, 1)
        assert gw == 18
        assert gh == 18
        assert ge == 324


# ---------------------------------------------------------------------------
# Tests: halo invariants
# ---------------------------------------------------------------------------

class TestHaloInvariants:
    """HALO must be >= TENSOR_RADIUS + 1 for adaptive models."""

    @pytest.mark.parametrize("filter_radius,tensor_radius", [
        (1, 1), (2, 1), (1, 2), (2, 2), (3, 2),
    ])
    def test_adaptive_halo_covers_tensor(self, filter_radius, tensor_radius):
        """Adaptive halo must be at least tensor_radius + 1."""
        halo = compute_halo(filter_radius, tensor_radius, adaptive=True)
        assert halo >= tensor_radius + 1

    @pytest.mark.parametrize("filter_radius,expected_halo", [
        (1, 1), (2, 2), (3, 3),
    ])
    def test_non_adaptive_halo_uses_filter_radius(self, filter_radius, expected_halo):
        """Non-adaptive halo = max(filter_radius, 1)."""
        halo = compute_halo(filter_radius, tensor_radius=1, adaptive=False)
        assert halo == expected_halo

    def test_non_adaptive_minimum_halo_is_1(self):
        """Non-adaptive halo is always at least 1 (for colour reconstruction)."""
        halo = compute_halo(filter_radius=0, tensor_radius=1, adaptive=False)
        assert halo == 1


# ---------------------------------------------------------------------------
# Tests: candidate-specific configurations
# ---------------------------------------------------------------------------

class TestCandidateConfigs:
    """Verify tile dimensions for the five Phase 6 candidates."""

    def test_j0_s25_adaptive_halo2(self):
        """J0: S25, 48 hashes, adaptive, filter_radius=2, tensor_radius=1 → halo=2."""
        # S25 filter spans ±2 → filter_radius=2; tensor_radius=1
        halo = compute_halo(filter_radius=2, tensor_radius=1, adaptive=True)
        assert halo == 2

        gw, gh, ge = gradient_tile_dims(8, 8, tensor_radius=1)
        assert gw == 10
        assert gh == 10
        assert ge == 100

    def test_j9_d13_non_adaptive_halo2(self):
        """J9: D13, 1 hash, non-adaptive, filter_radius=2 → halo=max(2,1)=2."""
        halo = compute_halo(filter_radius=2, tensor_radius=1, adaptive=False)
        assert halo == 2

        tw, th, te = tile_dims(8, 8, halo)
        assert tw == 12
        assert th == 12
        assert te == 144

    def test_j10_s9_non_adaptive_halo1(self):
        """J10: S9, 1 hash, non-adaptive, filter_radius=1 → halo=max(1,1)=1."""
        halo = compute_halo(filter_radius=1, tensor_radius=1, adaptive=False)
        assert halo == 1

        tw, th, te = tile_dims(8, 8, halo)
        assert tw == 10
        assert th == 10
        assert te == 100


# ---------------------------------------------------------------------------
# Tests: tile efficiency
# ---------------------------------------------------------------------------

class TestTileEfficiency:
    """Halo overhead: fraction of tile elements that are actual outputs."""

    @pytest.mark.parametrize("group_x,group_y,halo", [
        (8, 8, 1),
        (8, 8, 2),
        (16, 8, 2),
        (16, 16, 2),
    ])
    def test_efficiency_between_0_and_1(self, group_x, group_y, halo):
        """Tile efficiency (output threads / tile elements) must be in (0, 1]."""
        _, _, te = tile_dims(group_x, group_y, halo)
        group_threads = group_x * group_y
        efficiency = group_threads / te
        assert 0 < efficiency <= 1.0

    def test_larger_groups_more_efficient(self):
        """16×16 group has higher tile efficiency than 8×8 for the same halo."""
        _, _, te_small = tile_dims(8, 8, 2)
        _, _, te_large = tile_dims(16, 16, 2)
        eff_small = (8 * 8) / te_small
        eff_large = (16 * 16) / te_large
        assert eff_large > eff_small

    def test_efficiency_8x8_halo2(self):
        """8×8 group, halo=2: 64/144 ≈ 0.444."""
        _, _, te = tile_dims(8, 8, 2)
        eff = 64 / te
        assert abs(eff - 64 / 144) < 1e-9


# ---------------------------------------------------------------------------
# Tests: per-variant shared memory sizes
# ---------------------------------------------------------------------------

class TestVariantSharedMemory:
    """Verify theoretical shared memory bytes for variants G0-G5."""

    GROUP_X = 8
    GROUP_Y = 8
    HALO = 2
    TENSOR_RADIUS = 1

    def _bytes(self, variant: str) -> int:
        return variant_shared_bytes(variant, self.GROUP_X, self.GROUP_Y,
                                    self.HALO, self.TENSOR_RADIUS)

    def test_g0_no_shared_memory(self):
        """G0 baseline uses no shared memory."""
        assert self._bytes("G0") == 0

    def test_g1_luma_only(self):
        """G1 uses luma tile only: 144 × 4 = 576 bytes."""
        assert self._bytes("G1") == 576

    def test_g2_color_ycbcr(self):
        """G2 stores Y/Cb/Cr: 144 × 12 = 1728 bytes."""
        assert self._bytes("G2") == 1728

    def test_g3_luma_plus_gradients(self):
        """G3 = luma (576) + Gx (100×4=400) + Gy (100×4=400) = 1376 bytes."""
        assert self._bytes("G3") == 576 + 400 + 400

    def test_g4_luma_plus_gradient_products(self):
        """G4 = luma (576) + 3 gradient-product arrays (100×12=1200) = 1776 bytes."""
        assert self._bytes("G4") == 576 + 1200

    def test_g5_includes_horizontal_intermediate(self):
        """G5 = G4 + horizontal intermediate strip > G4."""
        g4 = self._bytes("G4")
        g5 = self._bytes("G5")
        assert g5 > g4

    def test_variant_ordering_g1_lt_g4(self):
        """G1 uses less shared memory than G4."""
        assert self._bytes("G1") < self._bytes("G4")

    def test_g4_gradient_product_bytes(self):
        """Gradient-product region: GRADIENT_ELEMENTS × 12 bytes."""
        _, _, ge = gradient_tile_dims(self.GROUP_X, self.GROUP_Y, self.TENSOR_RADIUS)
        expected = shared_gradient_product_bytes(ge)
        # G4 = luma + gradient products
        _, _, te = tile_dims(self.GROUP_X, self.GROUP_Y, self.HALO)
        luma = shared_luma_bytes(te)
        assert self._bytes("G4") == luma + expected
