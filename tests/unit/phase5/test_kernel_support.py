"""Phase 5 unit tests: kernel support generation and validation (§55.1)."""
import pytest
from raisr.polyphase.kernel_support import (
    KernelSupport, KernelSupportError, make_kernel_support,
    get_kernel, all_standard_kernels,
    DENSE_1X1, DENSE_3X3, S9, D13, K17, N21, S25, DENSE_5X5, DENSE_7X7,
)


# ---------------------------------------------------------------------------
# Standard kernel properties
# ---------------------------------------------------------------------------

class TestStandardKernels:
    def test_dense_1x1_tap_count(self):
        assert DENSE_1X1.tap_count == 1

    def test_dense_3x3_tap_count(self):
        assert DENSE_3X3.tap_count == 9

    def test_s9_is_dense_3x3(self):
        assert S9.name == DENSE_3X3.name
        assert S9.offsets == DENSE_3X3.offsets

    def test_d13_tap_count(self):
        assert D13.tap_count == 13

    def test_k17_tap_count(self):
        assert K17.tap_count == 17

    def test_n21_tap_count(self):
        assert N21.tap_count == 21

    def test_s25_tap_count(self):
        assert S25.tap_count == 25

    def test_dense_5x5_is_s25(self):
        assert DENSE_5X5.name == S25.name
        assert DENSE_5X5.offsets == S25.offsets

    def test_dense_7x7_tap_count(self):
        assert DENSE_7X7.tap_count == 49

    def test_all_standard_have_center(self):
        for ks in all_standard_kernels():
            if ks.tap_count > 1:
                assert ks.has_center(), f"{ks.name} missing center tap"

    def test_1x1_no_requirement_for_center(self):
        # single-tap kernel at (0,0)
        assert DENSE_1X1.has_center()


# ---------------------------------------------------------------------------
# Canonical tap ordering (increasing dy, then dx)
# ---------------------------------------------------------------------------

class TestCanonicalOrdering:
    def test_d13_ordering(self):
        offs = D13.offsets
        for i in range(len(offs) - 1):
            dy_a, dy_b = offs[i][1], offs[i + 1][1]
            if dy_a == dy_b:
                assert offs[i][0] < offs[i + 1][0], "dx not increasing within same dy"
            else:
                assert dy_a < dy_b, "dy not increasing"

    def test_s25_ordering(self):
        offs = S25.offsets
        for i in range(len(offs) - 1):
            dy_a, dy_b = offs[i][1], offs[i + 1][1]
            if dy_a == dy_b:
                assert offs[i][0] < offs[i + 1][0]
            else:
                assert dy_a < dy_b


# ---------------------------------------------------------------------------
# D4 symmetry
# ---------------------------------------------------------------------------

class TestD4Symmetry:
    @pytest.mark.parametrize("ks", [DENSE_3X3, D13, K17, N21, S25, DENSE_7X7])
    def test_standard_supports_are_d4_symmetric(self, ks):
        assert ks.is_d4_symmetric(), f"{ks.name} not D4-symmetric"

    def test_asymmetric_support_is_not_d4(self):
        ks = make_kernel_support("asym", [(0, 0), (1, 0)], require_d4_sym=False)
        assert not ks.is_d4_symmetric()

    def test_d4_symmetry_check_raises_on_asymmetric(self):
        with pytest.raises(KernelSupportError, match="D4-symmetric"):
            make_kernel_support("asym", [(0, 0), (1, 0)], require_d4_sym=True)


# ---------------------------------------------------------------------------
# Validation guards
# ---------------------------------------------------------------------------

class TestValidation:
    def test_empty_support_rejected(self):
        with pytest.raises(KernelSupportError, match="non-empty"):
            make_kernel_support("empty", [])

    def test_duplicate_offset_rejected(self):
        with pytest.raises(KernelSupportError, match="duplicate"):
            make_kernel_support("dup", [(0, 0), (0, 0)])

    def test_missing_center_rejected_by_default(self):
        with pytest.raises(KernelSupportError, match="centre tap"):
            make_kernel_support("no_center", [(1, 0), (-1, 0)])

    def test_missing_center_allowed_when_disabled(self):
        ks = make_kernel_support("no_center", [(1, 0), (-1, 0)], require_center=False)
        assert ks.tap_count == 2

    def test_unknown_kernel_raises(self):
        with pytest.raises(KernelSupportError, match="unknown kernel"):
            get_kernel("not_a_kernel")


# ---------------------------------------------------------------------------
# Bounding radius
# ---------------------------------------------------------------------------

class TestRadius:
    def test_3x3_radius(self):
        assert DENSE_3X3.radius == 1

    def test_5x5_radius(self):
        assert S25.radius == 2

    def test_d13_radius(self):
        assert D13.radius == 2

    def test_k17_radius(self):
        assert K17.radius == 2

    def test_7x7_radius(self):
        assert DENSE_7X7.radius == 3


# ---------------------------------------------------------------------------
# Required halo
# ---------------------------------------------------------------------------

class TestHalo:
    def test_3x3_halo_is_feature_dominated(self):
        # filter radius=1; feature halo=2; combined=2
        assert DENSE_3X3.required_lr_halo == 2

    def test_5x5_halo(self):
        # filter radius=2; feature halo=2; combined=2
        assert S25.required_lr_halo == 2

    def test_7x7_halo_is_filter_dominated(self):
        # filter radius=3 > feature halo=2; combined=3
        assert DENSE_7X7.required_lr_halo == 3


# ---------------------------------------------------------------------------
# K17 correctness
# ---------------------------------------------------------------------------

class TestK17:
    def test_k17_includes_full_3x3(self):
        s = set(K17.offsets)
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                assert (dx, dy) in s, f"K17 missing central tap ({dx},{dy})"

    def test_k17_includes_all_knight_moves(self):
        knight_moves = [(1, 2), (-1, 2), (1, -2), (-1, -2),
                        (2, 1), (-2, 1), (2, -1), (-2, -1)]
        s = set(K17.offsets)
        for tap in knight_moves:
            assert tap in s, f"K17 missing knight tap {tap}"

    def test_k17_no_extra_taps(self):
        # Exactly 9 (3x3) + 8 (knight) = 17
        assert K17.tap_count == 17

    def test_k17_does_not_include_outer_straight_taps(self):
        # (0, 2), (2, 0) etc. are NOT in K17
        s = set(K17.offsets)
        assert (0, 2) not in s
        assert (2, 0) not in s
        assert (0, -2) not in s


# ---------------------------------------------------------------------------
# D13 correctness
# ---------------------------------------------------------------------------

class TestD13:
    def test_d13_diamond_condition(self):
        for dx, dy in D13.offsets:
            assert abs(dx) + abs(dy) <= 2, f"({dx},{dy}) violates |dx|+|dy|<=2"

    def test_d13_all_diamond_taps_present(self):
        s = set(D13.offsets)
        expected = [(dx, dy) for dy in range(-2, 3) for dx in range(-2, 3)
                    if abs(dx) + abs(dy) <= 2]
        for tap in expected:
            assert tap in s


# ---------------------------------------------------------------------------
# N21 correctness
# ---------------------------------------------------------------------------

class TestN21:
    def test_n21_excludes_corners(self):
        s = set(N21.offsets)
        corners = [(2, 2), (2, -2), (-2, 2), (-2, -2)]
        for c in corners:
            assert c not in s, f"N21 incorrectly includes corner {c}"

    def test_n21_includes_all_non_corner_5x5(self):
        s = set(N21.offsets)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                if abs(dx) == 2 and abs(dy) == 2:
                    continue
                assert (dx, dy) in s
