"""Unit tests for Phase 6 shared-memory boundary semantics.

Validates that the Python simulation of groupshared luma tile accesses
reproduces the CPU reference boundary behaviour (double-clamp semantics) for
structure tensor computation.

The double-clamp model:
  1. Clamp the gradient sample coordinate to the image boundary FIRST.
  2. Then look up the sample from the shared tile.

This matches ReferenceGradientFromPatch(patch, i, j, clampX, clampY).
"""
from __future__ import annotations

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Reference pure-Python implementations
# ---------------------------------------------------------------------------

def build_luma_patch(image: np.ndarray, center_x: int, center_y: int,
                     radius: int) -> np.ndarray:
    """Extract a (2*radius+1) × (2*radius+1) patch with clamp-to-edge padding."""
    h, w = image.shape
    size = 2 * radius + 1
    patch = np.empty((size, size), dtype=np.float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            sx = int(np.clip(center_x + dx, 0, w - 1))
            sy = int(np.clip(center_y + dy, 0, h - 1))
            patch[dy + radius, dx + radius] = image[sy, sx]
    return patch


def reference_gradient_from_patch(patch: np.ndarray,
                                   i: int, j: int,
                                   clamp_x: int, clamp_y: int) -> tuple[float, float]:
    """Centred-difference gradient at patch position (i, j) with clamp semantics.

    i, j are PATCH-local coordinates (0 .. patch_size-1).
    clamp_x / clamp_y are the patch extents (patch_size - 1) used for clamping
    the gradient neighbours within the patch.
    """
    ix0 = int(np.clip(i - 1, 0, clamp_x))
    ix1 = int(np.clip(i + 1, 0, clamp_x))
    iy0 = int(np.clip(j - 1, 0, clamp_y))
    iy1 = int(np.clip(j + 1, 0, clamp_y))
    gx = float(patch[j, ix1]) - float(patch[j, ix0])
    gy = float(patch[iy1, i]) - float(patch[iy0, i])
    return gx, gy


def compute_structure_tensor_from_patch(
    image: np.ndarray,
    center_x: int,
    center_y: int,
    tensor_radius: int,
    gauss_weights: np.ndarray,
) -> tuple[float, float, float]:
    """Pure-Python reference structure tensor at absolute pixel (center_x, center_y).

    Uses a clamped patch for each gradient sample and a Gaussian weighted sum.
    gauss_weights has shape (2*tensor_radius+1, 2*tensor_radius+1).
    """
    patch_radius = tensor_radius + 1  # +1 for centred-difference neighbours
    patch = build_luma_patch(image, center_x, center_y, patch_radius)
    patch_size = 2 * patch_radius + 1
    clamp_x = patch_size - 1
    clamp_y = patch_size - 1

    A = B = C = 0.0  # A=Gxx, B=Gxy, C=Gyy
    for dy in range(-tensor_radius, tensor_radius + 1):
        for dx in range(-tensor_radius, tensor_radius + 1):
            pi = patch_radius + dx   # patch-local x
            pj = patch_radius + dy   # patch-local y
            gx, gy = reference_gradient_from_patch(patch, pi, pj, clamp_x, clamp_y)
            w = float(gauss_weights[dy + tensor_radius, dx + tensor_radius])
            A += w * gx * gx
            B += w * gx * gy
            C += w * gy * gy
    return A, B, C


# ---------------------------------------------------------------------------
# Shared-tile simulation
# ---------------------------------------------------------------------------

def build_shared_luma_tile(image: np.ndarray,
                            group_origin_x: int,
                            group_origin_y: int,
                            group_x: int,
                            group_y: int,
                            halo: int) -> np.ndarray:
    """Build the shared luma tile for the given group by clamped reads."""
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


def shared_gradient_at_local(
    shared_luma: np.ndarray,
    local_x: int,
    local_y: int,
) -> tuple[float, float]:
    """Centred-difference gradient directly from the shared luma tile.

    local_x, local_y are tile-local coordinates.  The caller is responsible
    for ensuring the tile is large enough (i.e., local_x ± 1 are in bounds).
    """
    tile_h, tile_w = shared_luma.shape
    ix0 = int(np.clip(local_x - 1, 0, tile_w - 1))
    ix1 = int(np.clip(local_x + 1, 0, tile_w - 1))
    iy0 = int(np.clip(local_y - 1, 0, tile_h - 1))
    iy1 = int(np.clip(local_y + 1, 0, tile_h - 1))
    gx = float(shared_luma[local_y, ix1]) - float(shared_luma[local_y, ix0])
    gy = float(shared_luma[iy1, local_x]) - float(shared_luma[iy0, local_x])
    return gx, gy


def double_clamp_gradient(
    shared_luma: np.ndarray,
    group_origin_x: int,
    group_origin_y: int,
    halo: int,
    abs_x: int,
    abs_y: int,
    image_w: int,
    image_h: int,
) -> tuple[float, float]:
    """Double-clamp gradient: clamp every sample coordinate to the image first.

    The centred-difference x-neighbors (abs_x±1) and y-neighbors (abs_y±1) are
    each clamped to the image boundary independently before being mapped to
    tile-local coordinates.  This matches the patch reference where every sample
    — including gradient neighbours — is clamped at its own read site, so at an
    image edge the two clamped neighbours collapse to the same pixel and the
    gradient is zero.
    """
    # x-direction: row at clamped abs_y, cols at individually clamped abs_x±1.
    row_y = int(np.clip(abs_y, 0, image_h - 1))
    row_local_y = row_y - group_origin_y + halo

    x0 = int(np.clip(abs_x - 1, 0, image_w - 1))
    x1 = int(np.clip(abs_x + 1, 0, image_w - 1))
    lx0 = x0 - group_origin_x + halo
    lx1 = x1 - group_origin_x + halo
    gx = float(shared_luma[row_local_y, lx1]) - float(shared_luma[row_local_y, lx0])

    # y-direction: col at clamped abs_x, rows at individually clamped abs_y±1.
    col_x = int(np.clip(abs_x, 0, image_w - 1))
    col_local_x = col_x - group_origin_x + halo

    y0 = int(np.clip(abs_y - 1, 0, image_h - 1))
    y1 = int(np.clip(abs_y + 1, 0, image_h - 1))
    ly0 = y0 - group_origin_y + halo
    ly1 = y1 - group_origin_y + halo
    gy = float(shared_luma[ly1, col_local_x]) - float(shared_luma[ly0, col_local_x])

    return gx, gy


def compute_structure_tensor_from_shared_luma(
    shared_luma: np.ndarray,
    group_origin_x: int,
    group_origin_y: int,
    halo: int,
    tensor_radius: int,
    abs_x: int,
    abs_y: int,
    image_w: int,
    image_h: int,
    gauss_weights: np.ndarray,
) -> tuple[float, float, float]:
    """Structure tensor from shared luma tile using double-clamp semantics."""
    A = B = C = 0.0
    for dy in range(-tensor_radius, tensor_radius + 1):
        for dx in range(-tensor_radius, tensor_radius + 1):
            gx, gy = double_clamp_gradient(
                shared_luma,
                group_origin_x, group_origin_y, halo,
                abs_x + dx, abs_y + dy,
                image_w, image_h,
            )
            w = float(gauss_weights[dy + tensor_radius, dx + tensor_radius])
            A += w * gx * gx
            B += w * gx * gy
            C += w * gy * gy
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
TENSOR_RADIUS = 1
GROUP_X = 8
GROUP_Y = 8
HALO = 2


def _make_image(h: int, w: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 255.0, (h, w)).astype(np.float32)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBoundarySemantics:
    """shared tensor must match reference tensor to floating-point identity."""

    TOLS = dict(atol=1e-10, rtol=0.0)

    def _compare(self, image: np.ndarray, center_x: int, center_y: int,
                 group_origin_x: int, group_origin_y: int):
        h, w = image.shape
        shared = build_shared_luma_tile(image, group_origin_x, group_origin_y,
                                        GROUP_X, GROUP_Y, HALO)
        ref_A, ref_B, ref_C = compute_structure_tensor_from_patch(
            image, center_x, center_y, TENSOR_RADIUS, GAUSS_1)
        sh_A, sh_B, sh_C = compute_structure_tensor_from_shared_luma(
            shared, group_origin_x, group_origin_y, HALO,
            TENSOR_RADIUS, center_x, center_y, w, h, GAUSS_1)
        assert abs(sh_A - ref_A) < 1e-10, f"A mismatch: {sh_A} vs {ref_A}"
        assert abs(sh_B - ref_B) < 1e-10, f"B mismatch: {sh_B} vs {ref_B}"
        assert abs(sh_C - ref_C) < 1e-10, f"C mismatch: {sh_C} vs {ref_C}"

    def test_interior_pixel_no_clamping(self):
        """5×5 image, center pixel: no clamping, all accesses in-bounds."""
        image = _make_image(5, 5, seed=1)
        self._compare(image, center_x=2, center_y=2,
                      group_origin_x=0, group_origin_y=0)

    def test_left_edge_x_clamped(self):
        """x=0 pixel: gradient x-neighbours are clamped to column 0."""
        image = _make_image(8, 8, seed=2)
        self._compare(image, center_x=0, center_y=4,
                      group_origin_x=0, group_origin_y=0)

    def test_top_left_corner_both_clamped(self):
        """x=0, y=0 corner: both x and y gradient neighbours clamped."""
        image = _make_image(8, 8, seed=3)
        self._compare(image, center_x=0, center_y=0,
                      group_origin_x=0, group_origin_y=0)

    def test_1x1_image_all_clamped(self):
        """1×1 image: all gradient accesses clamp to the single pixel."""
        image = _make_image(1, 1, seed=4)
        self._compare(image, center_x=0, center_y=0,
                      group_origin_x=0, group_origin_y=0)

    def test_3x3_image_mixed_clamping(self):
        """3×3 image smaller than the tensor window: mixed clamping."""
        image = _make_image(3, 3, seed=5)
        for cy in range(3):
            for cx in range(3):
                self._compare(image, center_x=cx, center_y=cy,
                               group_origin_x=0, group_origin_y=0)

    def test_right_edge_clamped(self):
        """x=image_w-1: right gradient neighbours clamped to last column."""
        image = _make_image(8, 8, seed=6)
        w = image.shape[1]
        self._compare(image, center_x=w - 1, center_y=4,
                      group_origin_x=0, group_origin_y=0)

    def test_bottom_edge_clamped(self):
        """y=image_h-1: bottom gradient neighbours clamped to last row."""
        image = _make_image(8, 8, seed=7)
        h = image.shape[0]
        self._compare(image, center_x=4, center_y=h - 1,
                      group_origin_x=0, group_origin_y=0)

    @pytest.mark.parametrize("cx,cy", [
        (0, 0), (0, 4), (4, 0), (3, 3), (7, 7), (7, 0), (0, 7),
    ])
    def test_all_corners_and_edges_8x8(self, cx, cy):
        """All corner/edge positions on an 8×8 image match the reference."""
        image = _make_image(8, 8, seed=10 + cx + cy)
        self._compare(image, center_x=cx, center_y=cy,
                      group_origin_x=0, group_origin_y=0)
