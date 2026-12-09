"""Unit tests for sparse filter inference (Phase 5.2)."""
from __future__ import annotations

import numpy as np
import pytest

from raisr.polyphase.kernel_support import S9, D13, K17, N21, S25
from raisr.polyphase.sparse import (
    expand_sparse_weights,
    filter_sparse,
    filter_sparse_scalar,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_weights(ks, hash_count=48, seed=0):
    rng = np.random.default_rng(seed)
    T = ks.tap_count
    return rng.standard_normal((hash_count, T, 4))


def _make_hash_map(H, W, hash_count=48, seed=1):
    rng = np.random.default_rng(seed)
    return rng.integers(0, hash_count, size=(H, W), dtype=np.int32)


def _make_lr(H, W, seed=2):
    rng = np.random.default_rng(seed)
    return rng.random((H, W))


# ---------------------------------------------------------------------------
# expand_sparse_weights
# ---------------------------------------------------------------------------

class TestExpandSparseWeights:
    def _check_kernel(self, ks, radius=2):
        H, T = 48, ks.tap_count
        weights = _make_weights(ks, H)
        dense = expand_sparse_weights(weights, ks.offsets, radius=radius)
        size = 2 * radius + 1
        assert dense.shape == (H, size * size, 4)
        # Check active positions
        for tap_idx, (dx, dy) in enumerate(ks.offsets):
            dense_idx = (dy + radius) * size + (dx + radius)
            np.testing.assert_array_equal(dense[:, dense_idx, :], weights[:, tap_idx, :])
        # Check inactive positions are zero
        active_dense_indices = {
            (dy + radius) * size + (dx + radius)
            for dx, dy in ks.offsets
        }
        for i in range(size * size):
            if i not in active_dense_indices:
                np.testing.assert_array_equal(dense[:, i, :], 0.0)

    def test_s9(self):
        self._check_kernel(S9, radius=1)

    def test_s9_radius2(self):
        # S9 (radius 1) expanded to radius 2
        self._check_kernel(S9, radius=2)

    def test_d13(self):
        self._check_kernel(D13, radius=2)

    def test_k17(self):
        self._check_kernel(K17, radius=2)

    def test_n21(self):
        self._check_kernel(N21, radius=2)

    def test_s25(self):
        # S25 radius=2 should map 1:1 (all 25 taps active)
        self._check_kernel(S25, radius=2)
        weights = _make_weights(S25, 48)
        dense = expand_sparse_weights(weights, S25.offsets, radius=2)
        # All entries non-zero in expectation (weights are random)
        # At minimum all taps should be assigned
        for i in range(25):
            dx = (i % 5) - 2
            dy = (i // 5) - 2
            assert (dx, dy) in S25.offsets

    def test_s25_identity(self):
        """S25 expand at radius=2 is identity (25 taps fill the full 25-slot dense)."""
        weights = _make_weights(S25, 48)
        dense = expand_sparse_weights(weights, S25.offsets, radius=2)
        # Should match weights column-by-column since S25 fills all positions
        # S25 offsets are row-major already
        np.testing.assert_array_equal(dense, weights)

    def test_error_tap_count_mismatch(self):
        weights = np.ones((48, 9, 4))
        offsets = list(S9.offsets) + [(0, 0)]  # 10 offsets but weights has 9
        with pytest.raises(ValueError, match="does not match"):
            expand_sparse_weights(weights, offsets, radius=2)

    def test_error_duplicate_offsets(self):
        weights = np.ones((48, 10, 4))
        offsets = list(S9.offsets) + [(0, 0)]  # 10 offsets with duplicate (0,0)
        with pytest.raises(ValueError, match="duplicate"):
            expand_sparse_weights(weights, offsets, radius=2)

    def test_error_out_of_bounds(self):
        weights = np.ones((48, 1, 4))
        offsets = [(3, 0)]  # dx=3 exceeds radius=2
        with pytest.raises(ValueError, match="out of bounds"):
            expand_sparse_weights(weights, offsets, radius=2)


# ---------------------------------------------------------------------------
# filter_sparse_scalar vs filter_polyphase (dense S25 weights)
# ---------------------------------------------------------------------------

class TestFilterSparseScalarVsDense:
    """filter_sparse_scalar on S25 must agree with filter_polyphase to 1e-10."""

    def test_s25_matches_dense_inference(self):
        from raisr.polyphase.inference import filter_polyphase
        H, W = 8, 10
        lr = _make_lr(H, W)
        hm = _make_hash_map(H, W)
        weights = _make_weights(S25, 48)

        # Dense inference (rectangular window)
        dense_out = filter_polyphase(lr, hm, weights, filter_size=5)

        # Scalar sparse inference with S25 offsets
        scalar_out = filter_sparse_scalar(lr, hm, weights, S25.offsets)

        np.testing.assert_allclose(scalar_out, dense_out, atol=1e-10, rtol=0,
                                   err_msg="filter_sparse_scalar disagrees with filter_polyphase on S25")

    def test_small_image(self):
        """3x3 image should not crash."""
        from raisr.polyphase.inference import filter_polyphase
        H, W = 3, 3
        lr = _make_lr(H, W)
        hm = _make_hash_map(H, W, hash_count=4)
        weights = _make_weights(S25, 4)

        dense_out = filter_polyphase(lr, hm, weights, filter_size=5)
        scalar_out = filter_sparse_scalar(lr, hm, weights, S25.offsets)
        np.testing.assert_allclose(scalar_out, dense_out, atol=1e-10, rtol=0)

    def test_1x1_image(self):
        """1x1 image edge case."""
        from raisr.polyphase.inference import filter_polyphase
        H, W = 1, 1
        lr = _make_lr(H, W)
        hm = _make_hash_map(H, W, hash_count=4)
        weights = _make_weights(S25, 4)

        dense_out = filter_polyphase(lr, hm, weights, filter_size=5)
        scalar_out = filter_sparse_scalar(lr, hm, weights, S25.offsets)
        np.testing.assert_allclose(scalar_out, dense_out, atol=1e-10, rtol=0)


# ---------------------------------------------------------------------------
# filter_sparse (vectorized) vs filter_sparse_scalar
# ---------------------------------------------------------------------------

class TestFilterSparseVsScalar:
    """Vectorized must match scalar to 1e-10 for all kernel shapes."""

    def _check(self, ks, H=8, W=10, hash_count=48):
        lr = _make_lr(H, W)
        hm = _make_hash_map(H, W, hash_count=hash_count)
        weights = _make_weights(ks, hash_count)
        scalar = filter_sparse_scalar(lr, hm, weights, ks.offsets)
        vec = filter_sparse(lr, hm, weights, ks.offsets, tile_rows=4)
        np.testing.assert_allclose(vec, scalar, atol=1e-10, rtol=0,
                                   err_msg=f"filter_sparse disagrees with scalar on {ks.name}")

    def test_s9(self):
        self._check(S9)

    def test_d13(self):
        self._check(D13)

    def test_k17(self):
        self._check(K17)

    def test_n21(self):
        self._check(N21)

    def test_s25(self):
        self._check(S25)

    def test_per_phase_hash_map(self):
        """Per-phase hash_map (H, W, 4) path."""
        H, W = 6, 8
        lr = _make_lr(H, W)
        rng = np.random.default_rng(99)
        hm_per = rng.integers(0, 48, size=(H, W, 4), dtype=np.int32)
        weights = _make_weights(S9, 48)
        scalar = filter_sparse_scalar(lr, hm_per, weights, S9.offsets)
        vec = filter_sparse(lr, hm_per, weights, S9.offsets)
        np.testing.assert_allclose(vec, scalar, atol=1e-10, rtol=0)

    def test_1x1_image(self):
        H, W = 1, 1
        lr = _make_lr(H, W)
        hm = _make_hash_map(H, W, hash_count=4)
        weights = _make_weights(S9, 4)
        scalar = filter_sparse_scalar(lr, hm, weights, S9.offsets)
        vec = filter_sparse(lr, hm, weights, S9.offsets)
        np.testing.assert_allclose(vec, scalar, atol=1e-10, rtol=0)

    def test_3x3_image(self):
        H, W = 3, 3
        lr = _make_lr(H, W)
        hm = _make_hash_map(H, W, hash_count=4)
        weights = _make_weights(D13, 4)
        scalar = filter_sparse_scalar(lr, hm, weights, D13.offsets)
        vec = filter_sparse(lr, hm, weights, D13.offsets)
        np.testing.assert_allclose(vec, scalar, atol=1e-10, rtol=0)


# ---------------------------------------------------------------------------
# Constant-input DC response test
# ---------------------------------------------------------------------------

class TestDCResponse:
    """Flat image + DC-constrained weights -> output = input."""

    def _make_dc_weights(self, ks, hash_count=48, seed=10):
        """Weights that sum to 1 per hash per phase."""
        rng = np.random.default_rng(seed)
        T = ks.tap_count
        w = rng.standard_normal((hash_count, T, 4))
        # Normalize each (hash, phase) so sum over taps = 1
        w /= w.sum(axis=1, keepdims=True)
        return w

    def _check(self, ks, H=8, W=10):
        lr = np.full((H, W), 0.6)
        hm = _make_hash_map(H, W)
        weights = self._make_dc_weights(ks)
        vec = filter_sparse(lr, hm, weights, ks.offsets)
        # Each phase output should equal the input value
        np.testing.assert_allclose(vec, 0.6, atol=1e-12,
                                   err_msg=f"DC response failed for {ks.name}")

    def test_s9(self):
        self._check(S9)

    def test_d13(self):
        self._check(D13)

    def test_k17(self):
        self._check(K17)

    def test_n21(self):
        self._check(N21)

    def test_s25(self):
        self._check(S25)


# ---------------------------------------------------------------------------
# compute_training_residuals
# ---------------------------------------------------------------------------

class TestComputeTrainingResiduals:
    """Known weights give zero residual on trivially fitted data."""

    def test_zero_residual_on_fitted_data(self):
        from raisr.polyphase.accumulator import PolyAccumulator
        from raisr.polyphase.sparse import compute_training_residuals

        rng = np.random.default_rng(42)
        hash_count, T = 4, 9
        acc = PolyAccumulator(hash_count, T, "lr_pixel")

        # For each hash, produce data that is exactly explained by known weights W
        W_true = rng.standard_normal((hash_count, T, 4))

        for h in range(hash_count):
            for _ in range(20):
                x = rng.standard_normal(T)
                y = x @ W_true[h]  # (4,) — exact fit
                acc.add_scalar(x, y, h)

        residuals = compute_training_residuals(acc, W_true)
        # SSE should be ~0 (perfect fit)
        np.testing.assert_allclose(residuals["sse"], 0.0, atol=1e-8,
                                   err_msg="SSE should be ~0 for perfectly fitted weights")
        # MSE should be ~0
        np.testing.assert_allclose(residuals["mse"], 0.0, atol=1e-10)
        # PSNR should be ~inf
        assert np.all(residuals["psnr"] > 100) or np.any(np.isinf(residuals["psnr"]))

    def test_nonzero_residual(self):
        from raisr.polyphase.accumulator import PolyAccumulator
        from raisr.polyphase.sparse import compute_training_residuals

        rng = np.random.default_rng(7)
        hash_count, T = 4, 9
        acc = PolyAccumulator(hash_count, T, "lr_pixel")

        W_true = rng.standard_normal((hash_count, T, 4))
        # Accumulate with true weights
        for h in range(hash_count):
            for _ in range(10):
                x = rng.standard_normal(T)
                y = x @ W_true[h]
                acc.add_scalar(x, y, h)

        # Solve with wrong weights (all zeros)
        W_wrong = np.zeros_like(W_true)
        residuals = compute_training_residuals(acc, W_wrong)
        # SSE with zero weights = target_sq > 0 (data has non-zero labels)
        assert np.all(residuals["sse"] >= 0), "SSE must be non-negative"
        assert np.any(residuals["sse"] > 0), "SSE must be positive for non-trivial data"

    def test_negative_sse_warning(self):
        """Trigger warning path for near-zero negative SSE (numerical noise)."""
        from raisr.polyphase.accumulator import PolyAccumulator
        from raisr.polyphase.sparse import compute_training_residuals

        hash_count, T = 2, 4
        acc = PolyAccumulator(hash_count, T, "lr_pixel")
        # Manually set Q, V, target_sq to produce a small negative SSE
        # SSE = w'Qw - 2w'V + ts; set ts very slightly smaller than it should be
        acc.Q[0] = np.eye(T)
        w = np.ones((T, 4)) * 0.5
        acc.V[0] = w.copy()
        # SSE = 0.25*T - 2*0.25*T + ts => 0.25*4 - 2*0.25*4 + ts = -1 + ts
        # For ts = 0.9999 (< 1) → SSE = -0.0001 < -1e-10
        acc.target_sq[0] = 0.9999 - 1e-9  # very slightly negative SSE
        acc.counts[0] = 10

        weights = np.ones((hash_count, T, 4)) * 0.5
        with pytest.warns(RuntimeWarning, match="numerical conditioning"):
            result = compute_training_residuals(acc, weights)
        # Result should be clamped to 0
        assert np.all(result["sse"] >= 0)
