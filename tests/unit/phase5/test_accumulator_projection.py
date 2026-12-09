"""Unit tests for accumulator projection (Phase 5.2).

Validates that projecting a large (S25) accumulator onto a sub-kernel's tap indices
gives identical Q, V, counts as independently accumulating on those taps only.
"""
from __future__ import annotations

import numpy as np
import pytest

from raisr.polyphase.accumulator import PolyAccumulator
from raisr.polyphase.kernel_support import S9, D13, K17, N21, S25
from raisr.polyphase.solver import solve_multi
from raisr.polyphase.config import PolySolverSpec


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _s25_tap_indices(ks) -> list[int]:
    """Return S25 tap indices that correspond to ks.offsets."""
    s25_offs = list(S25.offsets)
    return [s25_offs.index(off) for off in ks.offsets]


def _make_solver_spec():
    return PolySolverSpec(mode="dc", regularization=0.0, min_samples=1,
                          rank_rtol=1e-12, dc=True, first_moment=False,
                          prior_strength=0.0, max_cond=0.0, min_rank_fraction=0.0)


def _synth_batch(hash_count, T, n_samples, seed):
    """Generate deterministic synthetic patches and labels."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, T))
    Y = rng.standard_normal((n_samples, 4))
    hashes = rng.integers(0, hash_count, size=n_samples, dtype=np.int32)
    return X, Y, hashes


# ---------------------------------------------------------------------------
# Parametrised projection tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ks", [S9, D13, K17, N21], ids=["S9", "D13", "K17", "N21"])
class TestAccumulatorProjection:
    HASH_COUNT = 4   # small for speed
    N_SAMPLES = 200
    SEED = 42

    def test_q_v_counts_match(self, ks):
        """Projected Q/V/counts must equal independently accumulated Q/V/counts to 1e-12."""
        tap_idx = _s25_tap_indices(ks)
        T_sparse = ks.tap_count
        T_parent = S25.tap_count

        # --- Parent (S25) accumulator ---
        parent_acc = PolyAccumulator(self.HASH_COUNT, T_parent, "lr_pixel")
        X_full, Y, hashes = _synth_batch(self.HASH_COUNT, T_parent, self.N_SAMPLES, self.SEED)
        parent_acc.add_batch(X_full, Y, hashes)

        # --- Independent accumulator on the same sub-taps only ---
        indep_acc = PolyAccumulator(self.HASH_COUNT, T_sparse, "lr_pixel")
        X_sparse = X_full[:, tap_idx]
        indep_acc.add_batch(X_sparse, Y, hashes)

        # --- Project parent ---
        proj_acc = parent_acc.project(tap_idx)

        # Compare Q, V, counts
        np.testing.assert_allclose(proj_acc.Q, indep_acc.Q, atol=1e-12,
                                   err_msg=f"Q mismatch for {ks.name}")
        np.testing.assert_allclose(proj_acc.V, indep_acc.V, atol=1e-12,
                                   err_msg=f"V mismatch for {ks.name}")
        np.testing.assert_array_equal(proj_acc.counts, indep_acc.counts)

    def test_weights_match_after_solve(self, ks):
        """Weights solved from projected vs independent accumulators agree to 1e-10."""
        tap_idx = _s25_tap_indices(ks)
        T_sparse = ks.tap_count
        T_parent = S25.tap_count
        spec = _make_solver_spec()

        parent_acc = PolyAccumulator(self.HASH_COUNT, T_parent, "lr_pixel")
        X_full, Y, hashes = _synth_batch(self.HASH_COUNT, T_parent, self.N_SAMPLES, self.SEED)
        parent_acc.add_batch(X_full, Y, hashes)

        indep_acc = PolyAccumulator(self.HASH_COUNT, T_sparse, "lr_pixel")
        X_sparse = X_full[:, tap_idx]
        indep_acc.add_batch(X_sparse, Y, hashes)

        proj_acc = parent_acc.project(tap_idx)

        for h in range(self.HASH_COUNT):
            n = int(proj_acc.counts[h])
            if n == 0:
                continue
            w_proj = solve_multi(proj_acc.Q[h], proj_acc.V[h], spec).W
            w_indep = solve_multi(indep_acc.Q[h], indep_acc.V[h], spec).W
            np.testing.assert_allclose(w_proj, w_indep, atol=1e-10,
                                       err_msg=f"weight mismatch at hash {h} for {ks.name}")


class TestProjectionEdgeCases:
    def test_single_tap_projection(self):
        """Project to a single tap: Q becomes scalar, V becomes (1,4)."""
        hc, T = 2, S25.tap_count
        acc = PolyAccumulator(hc, T, "lr_pixel")
        rng = np.random.default_rng(0)
        X = rng.standard_normal((50, T))
        Y = rng.standard_normal((50, 4))
        h = rng.integers(0, hc, 50, dtype=np.int32)
        acc.add_batch(X, Y, h)
        proj = acc.project([12])  # center tap of S25
        assert proj.Q.shape == (hc, 1, 1)
        assert proj.V.shape == (hc, 1, 4)

    def test_all_taps_projection(self):
        """Projecting all taps is identity."""
        hc, T = 2, S25.tap_count
        acc = PolyAccumulator(hc, T, "lr_pixel")
        rng = np.random.default_rng(1)
        X = rng.standard_normal((30, T))
        Y = rng.standard_normal((30, 4))
        h = rng.integers(0, hc, 30, dtype=np.int32)
        acc.add_batch(X, Y, h)
        proj = acc.project(list(range(T)))
        np.testing.assert_array_equal(proj.Q, acc.Q)
        np.testing.assert_array_equal(proj.V, acc.V)
        np.testing.assert_array_equal(proj.counts, acc.counts)

    def test_target_sq_preserved(self):
        """Projection preserves target_sq (it's per-hash, not per-tap)."""
        hc, T = 3, S25.tap_count
        acc = PolyAccumulator(hc, T, "lr_pixel")
        rng = np.random.default_rng(2)
        X = rng.standard_normal((60, T))
        Y = rng.standard_normal((60, 4))
        h = rng.integers(0, hc, 60, dtype=np.int32)
        acc.add_batch(X, Y, h)
        tap_idx = _s25_tap_indices(S9)
        proj = acc.project(tap_idx)
        np.testing.assert_array_equal(proj.target_sq, acc.target_sq)
        np.testing.assert_array_equal(proj.counts, acc.counts)
