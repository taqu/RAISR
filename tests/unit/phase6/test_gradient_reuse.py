"""Unit tests for Phase 6 shared gradient-product computation.

Validates the shared gradient-product reuse scheme (variant G4):
  - Build shared luma tile
  - Compute gradient products (Gxx, Gxy, Gyy) once per gradient tile element
  - Aggregate via Gaussian weighted sum to form structure tensors
  - Compare against per-pixel reference

Also verifies the theoretical reuse count (fewer gradient evaluations).
"""
from __future__ import annotations

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Reference helpers (duplicated from test_boundary_semantics for independence)
# ---------------------------------------------------------------------------

def build_shared_luma_tile(image: np.ndarray,
                            group_origin_x: int,
                            group_origin_y: int,
                            group_x: int,
                            group_y: int,
                            halo: int) -> np.ndarray:
    """Build the shared luma tile by clamped reads."""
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


def _build_luma_patch(image: np.ndarray, cx: int, cy: int,
                      radius: int) -> np.ndarray:
    h, w = image.shape
    size = 2 * radius + 1
    patch = np.empty((size, size), dtype=np.float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            sx = int(np.clip(cx + dx, 0, w - 1))
            sy = int(np.clip(cy + dy, 0, h - 1))
            patch[dy + radius, dx + radius] = image[sy, sx]
    return patch


def _reference_gradient_from_patch(patch, i, j, clamp_x, clamp_y):
    ix0 = int(np.clip(i - 1, 0, clamp_x))
    ix1 = int(np.clip(i + 1, 0, clamp_x))
    iy0 = int(np.clip(j - 1, 0, clamp_y))
    iy1 = int(np.clip(j + 1, 0, clamp_y))
    gx = float(patch[j, ix1]) - float(patch[j, ix0])
    gy = float(patch[iy1, i]) - float(patch[iy0, i])
    return gx, gy


def compute_structure_tensor_from_patch(image, cx, cy, tensor_radius, gauss):
    """Pure-Python reference structure tensor."""
    patch_radius = tensor_radius + 1
    patch = _build_luma_patch(image, cx, cy, patch_radius)
    ps = 2 * patch_radius + 1
    clamp = ps - 1
    A = B = C = 0.0
    for dy in range(-tensor_radius, tensor_radius + 1):
        for dx in range(-tensor_radius, tensor_radius + 1):
            pi = patch_radius + dx
            pj = patch_radius + dy
            gx, gy = _reference_gradient_from_patch(patch, pi, pj, clamp, clamp)
            w = float(gauss[dy + tensor_radius, dx + tensor_radius])
            A += w * gx * gx
            B += w * gx * gy
            C += w * gy * gy
    return A, B, C


# ---------------------------------------------------------------------------
# Shared gradient-product implementation
# ---------------------------------------------------------------------------

def compute_shared_gradient_products(
    shared_luma: np.ndarray,
    group_origin_x: int,
    group_origin_y: int,
    group_x: int,
    group_y: int,
    tensor_radius: int,
    image_w: int,
    image_h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (Gxx, Gxy, Gyy) for the gradient tile (shape: grad_h × grad_w).

    For each gradient position in the extended tile (covering tensor_radius
    extra pixels on each side), the absolute coordinate is clamped to the
    image, the tile-local index is computed, and the centred-difference
    gradient is evaluated from the shared tile.

    Returns arrays of shape (GRADIENT_HEIGHT, GRADIENT_WIDTH) where
      GRADIENT_WIDTH  = group_x + 2 * tensor_radius
      GRADIENT_HEIGHT = group_y + 2 * tensor_radius
    """
    tile_h, tile_w = shared_luma.shape
    halo = (tile_w - group_x) // 2  # inferred from tile

    grad_w = group_x + 2 * tensor_radius
    grad_h = group_y + 2 * tensor_radius

    Gxx = np.zeros((grad_h, grad_w), dtype=np.float64)
    Gxy = np.zeros((grad_h, grad_w), dtype=np.float64)
    Gyy = np.zeros((grad_h, grad_w), dtype=np.float64)

    for gy in range(grad_h):
        for gx in range(grad_w):
            # Absolute coordinate of this gradient sample.
            abs_x = group_origin_x - tensor_radius + gx
            abs_y = group_origin_y - tensor_radius + gy

            # Double-clamp: clamp every sample coordinate to the image boundary
            # individually, including the ±1 gradient neighbours, so that at an
            # image edge the two clamped neighbours collapse to the same pixel
            # and the gradient is zero (matches the patch reference).

            # x-direction: row at clamped abs_y, cols at clamped abs_x±1.
            row_y = int(np.clip(abs_y, 0, image_h - 1))
            row_ly = row_y - group_origin_y + halo

            x0 = int(np.clip(abs_x - 1, 0, image_w - 1))
            x1 = int(np.clip(abs_x + 1, 0, image_w - 1))
            lx0 = x0 - group_origin_x + halo
            lx1 = x1 - group_origin_x + halo
            dx = float(shared_luma[row_ly, lx1]) - float(shared_luma[row_ly, lx0])

            # y-direction: col at clamped abs_x, rows at clamped abs_y±1.
            col_x = int(np.clip(abs_x, 0, image_w - 1))
            col_lx = col_x - group_origin_x + halo

            y0 = int(np.clip(abs_y - 1, 0, image_h - 1))
            y1 = int(np.clip(abs_y + 1, 0, image_h - 1))
            ly0 = y0 - group_origin_y + halo
            ly1 = y1 - group_origin_y + halo
            dy_ = float(shared_luma[ly1, col_lx]) - float(shared_luma[ly0, col_lx])

            Gxx[gy, gx] = dx * dx
            Gxy[gy, gx] = dx * dy_
            Gyy[gy, gx] = dy_ * dy_

    return Gxx, Gxy, Gyy


def aggregate_structure_tensor_from_shared(
    Gxx: np.ndarray,
    Gxy: np.ndarray,
    Gyy: np.ndarray,
    grad_local_x: int,
    grad_local_y: int,
    tensor_radius: int,
    gauss: np.ndarray,
) -> tuple[float, float, float]:
    """Aggregate pre-computed gradient products over the Gaussian window.

    grad_local_x/y are the position in the gradient product arrays that
    corresponds to the output pixel (i.e., tensor_radius offset within
    the grad array).
    """
    A = B = C = 0.0
    for dy in range(-tensor_radius, tensor_radius + 1):
        for dx in range(-tensor_radius, tensor_radius + 1):
            gx = grad_local_x + dx
            gy = grad_local_y + dy
            w = float(gauss[dy + tensor_radius, dx + tensor_radius])
            A += w * Gxx[gy, gx]
            B += w * Gxy[gy, gx]
            C += w * Gyy[gy, gx]
    return A, B, C


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _gauss2d(radius: int, sigma: float = 1.0) -> np.ndarray:
    size = 2 * radius + 1
    ax = np.arange(-radius, radius + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return (kernel / kernel.sum()).astype(np.float32)


GAUSS_1 = _gauss2d(1, sigma=1.0)
GROUP_X = 8
GROUP_Y = 8
HALO = 2
TENSOR_RADIUS = 1


# ---------------------------------------------------------------------------
# Tests: shared gradient-product vs reference
# ---------------------------------------------------------------------------

class TestGradientReuse:
    """Shared gradient-product aggregation must match reference to 1e-8."""

    IMAGE_H = 32
    IMAGE_W = 32

    @pytest.fixture(autouse=True)
    def _image(self):
        rng = np.random.default_rng(42)
        self.image = rng.uniform(0.0, 255.0, (self.IMAGE_H, self.IMAGE_W)).astype(np.float32)

    @pytest.mark.parametrize("gox,goy", [
        (0, 0), (8, 0), (0, 8), (8, 8),
    ], ids=["group00", "group10", "group01", "group11"])
    def test_structure_tensor_matches_reference(self, gox, goy):
        """Shared gradient-product aggregation matches reference for each group."""
        tile = build_shared_luma_tile(self.image, gox, goy,
                                      GROUP_X, GROUP_Y, HALO)
        Gxx, Gxy, Gyy = compute_shared_gradient_products(
            tile, gox, goy, GROUP_X, GROUP_Y, TENSOR_RADIUS,
            self.IMAGE_W, self.IMAGE_H)

        for py in range(GROUP_Y):
            for px in range(GROUP_X):
                abs_x = gox + px
                abs_y = goy + py
                if abs_x >= self.IMAGE_W or abs_y >= self.IMAGE_H:
                    continue

                ref_A, ref_B, ref_C = compute_structure_tensor_from_patch(
                    self.image, abs_x, abs_y, TENSOR_RADIUS, GAUSS_1)

                # grad_local position inside the gradient product arrays
                glx = px + TENSOR_RADIUS
                gly = py + TENSOR_RADIUS

                sh_A, sh_B, sh_C = aggregate_structure_tensor_from_shared(
                    Gxx, Gxy, Gyy, glx, gly, TENSOR_RADIUS, GAUSS_1)

                assert abs(sh_A - ref_A) < 1e-8, (
                    f"A mismatch at ({abs_x},{abs_y}): {sh_A} vs {ref_A}")
                assert abs(sh_B - ref_B) < 1e-8, (
                    f"B mismatch at ({abs_x},{abs_y}): {sh_B} vs {ref_B}")
                assert abs(sh_C - ref_C) < 1e-8, (
                    f"C mismatch at ({abs_x},{abs_y}): {sh_C} vs {ref_C}")

    def test_all_four_groups_match_reference(self):
        """Full sweep: all 4 groups in a 32×32 image, all output pixels checked."""
        for gox, goy in [(0, 0), (8, 0), (0, 8), (8, 8)]:
            tile = build_shared_luma_tile(self.image, gox, goy,
                                          GROUP_X, GROUP_Y, HALO)
            Gxx, Gxy, Gyy = compute_shared_gradient_products(
                tile, gox, goy, GROUP_X, GROUP_Y, TENSOR_RADIUS,
                self.IMAGE_W, self.IMAGE_H)

            diffs = []
            for py in range(GROUP_Y):
                for px in range(GROUP_X):
                    abs_x = gox + px
                    abs_y = goy + py
                    if abs_x >= self.IMAGE_W or abs_y >= self.IMAGE_H:
                        continue
                    ref = compute_structure_tensor_from_patch(
                        self.image, abs_x, abs_y, TENSOR_RADIUS, GAUSS_1)
                    glx = px + TENSOR_RADIUS
                    gly = py + TENSOR_RADIUS
                    sh = aggregate_structure_tensor_from_shared(
                        Gxx, Gxy, Gyy, glx, gly, TENSOR_RADIUS, GAUSS_1)
                    for r, s in zip(ref, sh):
                        diffs.append(abs(r - s))

            max_diff = max(diffs) if diffs else 0.0
            assert max_diff < 1e-8, f"Group ({gox},{goy}): max_diff={max_diff}"


# ---------------------------------------------------------------------------
# Tests: theoretical reuse count
# ---------------------------------------------------------------------------

class TestReuseCount:
    """Verify gradient evaluation counts for the shared scheme."""

    def test_gradient_tile_smaller_than_direct(self):
        """8×8 group: gradient tile (100) << direct evaluations (576)."""
        grad_w = GROUP_X + 2 * TENSOR_RADIUS   # 10
        grad_h = GROUP_Y + 2 * TENSOR_RADIUS   # 10
        gradient_elements = grad_w * grad_h    # 100

        tile_w = GROUP_X + 2 * HALO            # 12
        tile_h = GROUP_Y + 2 * HALO            # 12
        tile_elements = tile_w * tile_h        # 144 (direct luma samples)

        group_threads = GROUP_X * GROUP_Y      # 64

        # Direct: each of 64 output threads evaluates the gradient at each of
        # (2*tensor_radius+1)^2 = 9 positions → 576 evaluations per group.
        tensor_window = (2 * TENSOR_RADIUS + 1) ** 2
        direct_evals = group_threads * tensor_window
        assert direct_evals == 576

        # Shared: only gradient_elements evaluations needed.
        assert gradient_elements == 100

        reduction = (direct_evals - gradient_elements) / direct_evals
        assert reduction > 0.80, f"Expected >80% reduction, got {reduction:.1%}"

    def test_gradient_product_elements_count(self):
        """Gradient product array has group + 2*tensor_radius elements per dim."""
        gw = GROUP_X + 2 * TENSOR_RADIUS
        gh = GROUP_Y + 2 * TENSOR_RADIUS
        assert gw == 10
        assert gh == 10
        assert gw * gh == 100

    def test_reuse_factor_scales_with_group_size(self):
        """Larger groups have higher reuse efficiency."""
        for gx, gy in [(8, 8), (16, 8), (16, 16)]:
            direct = gx * gy * (2 * TENSOR_RADIUS + 1) ** 2
            shared = (gx + 2 * TENSOR_RADIUS) * (gy + 2 * TENSOR_RADIUS)
            reduction = (direct - shared) / direct
            assert reduction > 0.75, (
                f"Group {gx}×{gy}: reduction={reduction:.1%} unexpectedly low")
