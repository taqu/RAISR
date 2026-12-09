"""Phase 5 unit tests: DC response analysis and filter stability (§55.4, §10)."""
import numpy as np
import pytest
from raisr.evaluation.dc_response import (
    dc_error, constant_response, filter_stability,
    DcAnalysis, CONSTANT_INPUT_LEVELS,
)


def _unit_weights(H: int = 4, T: int = 25, R: int = 4) -> np.ndarray:
    """Weights where every filter has unit DC gain (sum of taps = 1 per phase)."""
    W = np.zeros((H, T, R))
    W[:, 0, :] = 1.0   # all gain in first tap
    return W


def _random_weights(H: int = 4, T: int = 9, R: int = 4, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((H, T, R)).astype(np.float64)


# ---------------------------------------------------------------------------
# dc_error
# ---------------------------------------------------------------------------

class TestDcError:
    def test_unit_gain_gives_zero_deviation(self):
        W = _unit_weights()
        result = dc_error(W)
        assert result.global_max_abs_dev == pytest.approx(0.0, abs=1e-12)

    def test_known_deviation(self):
        H, T, R = 2, 3, 4
        W = np.zeros((H, T, R))
        W[0, :, :] = 1.0 / T   # sum = 1.0
        W[1, :, :] = 2.0 / T   # sum = 2.0
        result = dc_error(W)
        assert result.global_max_abs_dev == pytest.approx(1.0, rel=1e-10)
        assert result.global_max_sum == pytest.approx(2.0, rel=1e-10)
        assert result.global_min_sum == pytest.approx(1.0, rel=1e-10)

    def test_shape_validation(self):
        with pytest.raises(ValueError, match="shape"):
            dc_error(np.zeros((4, 25)))   # missing phase dimension

    def test_top_deviant_hashes_count(self):
        W = _random_weights(H=10)
        result = dc_error(W)
        assert len(result.top_deviant_hashes) <= 5
        # top hash must have the largest deviation
        top = result.top_deviant_hashes[0]
        assert result.max_dev_per_hash[top] == pytest.approx(
            result.max_dev_per_hash.max(), rel=1e-10
        )

    def test_per_phase_shape(self):
        W = _unit_weights(H=6, T=13, R=4)
        result = dc_error(W)
        assert result.per_phase_mean_sum.shape == (4,)
        assert result.per_phase_max_abs_dev.shape == (4,)

    def test_fp32_input_handled(self):
        W = _unit_weights().astype(np.float32)
        result = dc_error(W)
        assert result.global_max_abs_dev == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# constant_response
# ---------------------------------------------------------------------------

class TestConstantResponse:
    def test_unit_gain_produces_identity_output(self):
        W = _unit_weights()
        results = constant_response(W)
        for r in results:
            assert r.max_abs_bias == pytest.approx(0.0, abs=1e-12)
            assert np.allclose(r.output, r.input_value, atol=1e-12)

    def test_output_scales_linearly(self):
        H, T, R = 2, 9, 4
        W = np.ones((H, T, R)) / (T * 2)   # sum = 0.5
        r05 = constant_response(W, (0.5,))[0]
        r10 = constant_response(W, (1.0,))[0]
        assert r10.output == pytest.approx(r05.output * 2, rel=1e-10)

    def test_all_standard_levels_present(self):
        W = _unit_weights()
        results = constant_response(W)
        assert len(results) == len(CONSTANT_INPUT_LEVELS)
        for r, v in zip(results, CONSTANT_INPUT_LEVELS):
            assert r.input_value == pytest.approx(v)

    def test_bias_sign(self):
        H, T, R = 1, 4, 4
        # sum = 1.5 → bias is positive
        W = np.ones((H, T, R)) * (1.5 / T)
        r = constant_response(W, (1.0,))[0]
        assert r.mean_bias > 0
        assert r.max_abs_bias > 0


# ---------------------------------------------------------------------------
# filter_stability
# ---------------------------------------------------------------------------

class TestFilterStability:
    def test_shape(self):
        W = _random_weights(H=6, T=13)
        result = filter_stability(W)
        assert result.l1_norm.shape == (6,)
        assert result.l2_norm.shape == (6,)
        assert result.max_abs_coeff.shape == (6,)

    def test_all_zero_has_zero_norms(self):
        W = np.zeros((3, 9, 4))
        result = filter_stability(W)
        assert np.all(result.l1_norm == 0.0)
        assert np.all(result.l2_norm == 0.0)

    def test_l2_less_than_l1(self):
        W = _random_weights(H=4, T=25)
        result = filter_stability(W)
        # L2 <= L1 always (Cauchy-Schwarz)
        assert np.all(result.l2_norm <= result.l1_norm + 1e-10)

    def test_max_abs_coeff_bounds(self):
        W = _random_weights()
        result = filter_stability(W)
        # max_abs_coeff[h] must be >= any single coefficient magnitude in bucket h
        for h in range(W.shape[0]):
            assert float(result.max_abs_coeff[h]) >= float(np.abs(W[h]).max()) - 1e-10
