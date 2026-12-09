"""Phase 5 unit tests: kernel analysis — halo, cost, symmetry, prior, constraints (§55.1)."""
import numpy as np
import pytest
from raisr.polyphase.kernel_support import DENSE_3X3, D13, K17, N21, S25, DENSE_7X7
from raisr.evaluation.kernel_analysis import (
    required_halo, macs_per_lr_pixel, coefficient_bytes_fp32, coefficient_bytes_fp16,
    symmetry_errors, bilinear_prior_for_support, check_prior_feasibility,
    constraint_rank, halo_table, cost_table,
)


# ---------------------------------------------------------------------------
# Halo requirements (§17)
# ---------------------------------------------------------------------------

class TestHaloRequirements:
    @pytest.mark.parametrize("ks,expected", [
        (DENSE_3X3, 2),   # filter_r=1, feature=2 → max=2
        (D13, 2),          # filter_r=2, feature=2 → max=2
        (K17, 2),          # filter_r=2, feature=2 → max=2
        (N21, 2),          # filter_r=2, feature=2 → max=2
        (S25, 2),          # filter_r=2, feature=2 → max=2
        (DENSE_7X7, 3),    # filter_r=3, feature=2 → max=3
    ])
    def test_required_halo(self, ks, expected):
        assert required_halo(ks) == expected

    def test_halo_table_rows(self):
        kernels = [DENSE_3X3, D13, S25]
        rows = halo_table(kernels)
        assert len(rows) == 3
        for row in rows:
            assert "name" in row
            assert "required_lr_halo" in row

    def test_halo_larger_gradient_window(self):
        # gradient_window=5 → feature halo = 1 + 5//2 = 3
        h = required_halo(DENSE_3X3, gradient_window=5)
        assert h == 3


# ---------------------------------------------------------------------------
# Cost model (§29)
# ---------------------------------------------------------------------------

class TestCostModel:
    @pytest.mark.parametrize("ks,expected_macs", [
        (DENSE_3X3, 36),    # 9 * 4
        (D13, 52),           # 13 * 4
        (K17, 68),           # 17 * 4
        (N21, 84),           # 21 * 4
        (S25, 100),          # 25 * 4
        (DENSE_7X7, 196),    # 49 * 4
    ])
    def test_macs_per_lr_pixel(self, ks, expected_macs):
        assert macs_per_lr_pixel(ks) == expected_macs

    def test_fp32_bytes_formula(self):
        # hash * taps * 4 phases * 4 bytes
        assert coefficient_bytes_fp32(S25, 48) == 48 * 25 * 4 * 4

    def test_fp16_bytes_is_half_fp32(self):
        fp32 = coefficient_bytes_fp32(D13, 48)
        fp16 = coefficient_bytes_fp16(D13, 48)
        assert fp32 == fp16 * 2

    def test_cost_table_row_count(self):
        rows = cost_table([DENSE_3X3, D13, S25], hash_count=48)
        assert len(rows) == 3

    def test_cost_table_has_required_fields(self):
        rows = cost_table([S25])
        row = rows[0]
        assert "macs_per_lr_pixel" in row
        assert "fp32_bytes" in row
        assert "fp32_kib" in row


# ---------------------------------------------------------------------------
# Symmetry verification (§16.6)
# ---------------------------------------------------------------------------

class TestSymmetryErrors:
    @pytest.mark.parametrize("ks", [DENSE_3X3, D13, K17, N21, S25, DENSE_7X7])
    def test_standard_supports_have_no_symmetry_errors(self, ks):
        errs = symmetry_errors(ks)
        assert errs == [], f"{ks.name}: {errs}"

    def test_asymmetric_support_reports_errors(self):
        from raisr.polyphase.kernel_support import make_kernel_support
        ks = make_kernel_support("asym", [(0, 0), (1, 0), (-1, 0)], require_d4_sym=False)
        # (1, 0) is present but (0, 1) is not (90-degree rotation missing)
        errs = symmetry_errors(ks)
        assert len(errs) > 0


# ---------------------------------------------------------------------------
# Bilinear prior (§18.1)
# ---------------------------------------------------------------------------

class TestBilinearPrior:
    @pytest.mark.parametrize("ks", [DENSE_3X3, D13, K17, N21, S25])
    def test_prior_sums_to_one(self, ks):
        prior = bilinear_prior_for_support(ks)
        col_sums = prior.sum(axis=0)
        assert np.allclose(col_sums, 1.0, atol=1e-10), \
            f"{ks.name}: prior sums {col_sums} not ≈ 1"

    @pytest.mark.parametrize("ks", [DENSE_3X3, D13, K17, N21, S25])
    def test_prior_feasibility_passes(self, ks):
        assert check_prior_feasibility(ks)

    def test_prior_shape(self):
        prior = bilinear_prior_for_support(S25)
        assert prior.shape == (25, 4)

    def test_prior_non_negative(self):
        # Bilinear weights should all be non-negative
        for ks in [DENSE_3X3, D13, K17, N21, S25]:
            prior = bilinear_prior_for_support(ks)
            assert np.all(prior >= -1e-15), f"{ks.name}: negative prior weight"

    def test_phase_moments_match_half_pixel_convention(self):
        # For S25, verify x-moment target for phase p1 (px=1,py=0) ≈ +0.25
        prior = bilinear_prior_for_support(S25)
        offs = np.array(S25.offsets, dtype=np.float64)
        p1_x_moment = float(np.dot(prior[:, 1], offs[:, 0]))   # phase 1: px=1
        assert p1_x_moment == pytest.approx(0.25, abs=1e-10)


# ---------------------------------------------------------------------------
# Constraint feasibility (§18.2)
# ---------------------------------------------------------------------------

class TestConstraintFeasibility:
    @pytest.mark.parametrize("ks", [DENSE_3X3, D13, K17, N21, S25])
    def test_dc_constraint_feasible(self, ks):
        cr = constraint_rank(ks, with_first_moment=False)
        assert cr["feasible"], f"{ks.name}: DC constraint rank deficient"

    @pytest.mark.parametrize("ks", [DENSE_3X3, D13, K17, N21, S25])
    def test_first_moment_constraint_feasible(self, ks):
        cr = constraint_rank(ks, with_first_moment=True)
        assert cr["feasible"], f"{ks.name}: first-moment constraint rank deficient"

    def test_dc_constraint_has_rank_1(self):
        cr = constraint_rank(S25, with_first_moment=False)
        assert cr["n_constraints"] == 1
        assert cr["constraint_rank"] == 1

    def test_first_moment_has_rank_3(self):
        cr = constraint_rank(S25, with_first_moment=True)
        assert cr["n_constraints"] == 3
        assert cr["constraint_rank"] == 3
