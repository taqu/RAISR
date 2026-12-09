"""Phase 5 unit tests: Pareto frontier, domination, bootstrap CI (§55.8)."""
import pytest
import numpy as np
from raisr.evaluation.pareto import (
    CandidateResult, dominates, pareto_frontier, classify_domination,
    bootstrap_paired_ci, ApprovalStatus, DominationStatus,
)


def _c(cid, psnr=None, time_ms=None):
    c = CandidateResult(candidate_id=cid)
    c.psnr_luma_db = psnr
    c.gpu_time_median_ms = time_ms
    return c


# ---------------------------------------------------------------------------
# dominates()
# ---------------------------------------------------------------------------

class TestDominates:
    def test_a_dominates_b_better_on_both(self):
        a = _c("A", psnr=42.0, time_ms=0.5)
        b = _c("B", psnr=41.0, time_ms=0.6)
        assert dominates(a, b)

    def test_a_dominates_b_better_quality_same_time(self):
        a = _c("A", psnr=42.0, time_ms=0.5)
        b = _c("B", psnr=41.0, time_ms=0.5)
        assert dominates(a, b)

    def test_a_dominates_b_same_quality_faster(self):
        a = _c("A", psnr=42.0, time_ms=0.4)
        b = _c("B", psnr=42.0, time_ms=0.5)
        assert dominates(a, b)

    def test_equal_candidates_do_not_dominate(self):
        a = _c("A", psnr=42.0, time_ms=0.5)
        b = _c("B", psnr=42.0, time_ms=0.5)
        assert not dominates(a, b)
        assert not dominates(b, a)

    def test_trade_off_no_domination(self):
        a = _c("A", psnr=43.0, time_ms=0.6)   # better quality, slower
        b = _c("B", psnr=41.0, time_ms=0.4)   # worse quality, faster
        assert not dominates(a, b)
        assert not dominates(b, a)

    def test_missing_data_returns_false(self):
        a = _c("A", psnr=42.0, time_ms=None)
        b = _c("B", psnr=41.0, time_ms=0.5)
        assert not dominates(a, b)


# ---------------------------------------------------------------------------
# pareto_frontier()
# ---------------------------------------------------------------------------

class TestParetoFrontier:
    def test_single_candidate_is_on_front(self):
        c = _c("A", psnr=42.0, time_ms=0.5)
        front = pareto_frontier([c])
        assert c in front

    def test_dominated_candidate_not_on_front(self):
        a = _c("A", psnr=43.0, time_ms=0.4)   # dominates B
        b = _c("B", psnr=42.0, time_ms=0.5)
        front = pareto_frontier([a, b])
        assert a in front
        assert b not in front

    def test_trade_off_both_on_front(self):
        a = _c("A", psnr=43.0, time_ms=0.6)
        b = _c("B", psnr=41.0, time_ms=0.4)
        front = pareto_frontier([a, b])
        assert a in front
        assert b in front

    def test_missing_data_excluded_from_front(self):
        a = _c("A", psnr=43.0, time_ms=0.4)
        b = _c("B", psnr=None, time_ms=0.3)   # no quality data
        front = pareto_frontier([a, b])
        # b cannot be compared; a should still be on front
        assert a in front

    def test_all_dominated_by_one(self):
        a = _c("A", psnr=44.0, time_ms=0.3)   # dominates B, C, D
        b = _c("B", psnr=42.0, time_ms=0.5)
        c = _c("C", psnr=41.0, time_ms=0.6)
        front = pareto_frontier([a, b, c])
        assert front == [a]


# ---------------------------------------------------------------------------
# classify_domination()
# ---------------------------------------------------------------------------

class TestClassifyDomination:
    def test_tags_are_assigned(self):
        a = _c("A", psnr=43.0, time_ms=0.4)
        b = _c("B", psnr=41.0, time_ms=0.6)
        classify_domination([a, b])
        assert a.domination_status == DominationStatus.PARETO_FRONT
        assert b.domination_status == DominationStatus.DOMINATED

    def test_trade_off_both_tagged_front(self):
        a = _c("A", psnr=43.0, time_ms=0.6)
        b = _c("B", psnr=41.0, time_ms=0.4)
        classify_domination([a, b])
        assert a.domination_status == DominationStatus.PARETO_FRONT
        assert b.domination_status == DominationStatus.PARETO_FRONT


# ---------------------------------------------------------------------------
# bootstrap_paired_ci()
# ---------------------------------------------------------------------------

class TestBootstrapCI:
    def test_positive_differences_give_positive_mean(self):
        diffs = [0.1] * 50
        result = bootstrap_paired_ci(diffs, n_iter=1000, seed=42)
        assert result["mean"] == pytest.approx(0.1)
        assert result["ci_low"] > 0.0

    def test_mixed_differences_gives_regression_frequency(self):
        rng = np.random.default_rng(0)
        diffs = rng.standard_normal(100).tolist()
        result = bootstrap_paired_ci(diffs, n_iter=1000, seed=0)
        assert 0.0 <= result["regression_freq"] <= 1.0

    def test_ci_bounds_ordered(self):
        rng = np.random.default_rng(1)
        diffs = rng.standard_normal(50).tolist()
        result = bootstrap_paired_ci(diffs, n_iter=2000, seed=1)
        assert result["ci_low"] <= result["mean"] <= result["ci_high"]

    def test_deterministic_with_same_seed(self):
        diffs = list(range(-5, 6))
        r1 = bootstrap_paired_ci(diffs, n_iter=500, seed=99)
        r2 = bootstrap_paired_ci(diffs, n_iter=500, seed=99)
        assert r1["ci_low"] == r2["ci_low"]
        assert r1["ci_high"] == r2["ci_high"]

    def test_n_images_reported_correctly(self):
        diffs = [0.1] * 20
        result = bootstrap_paired_ci(diffs, n_iter=100)
        assert result["n_images"] == 20
