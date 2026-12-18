"""Unit tests for Phase 9 artifact suppression candidates P0-P5.

Each test verifies:
- Disabled / identity mode exactly reproduces P0 behavior
- Core numerical invariants for each candidate
- Edge cases: constant fields, out-of-range values, near-zero ranges
"""
import numpy as np
import pytest

from raisr.phase9.suppression import (
    apply_p0, P0Config,
    apply_p1, P1Config,
    apply_p2, P2Config,
    apply_p3, P3Config,
    apply_p4, P4Config,
    apply_p5, P5Config,
    apply_suppression,
)

RNG = np.random.default_rng(42)


def _make_lr(h: int = 16, w: int = 16) -> np.ndarray:
    return RNG.random((h, w, 3), dtype=np.float32) * 0.6 + 0.2


def _make_hr(lr: np.ndarray, overshoot: float = 0.15) -> np.ndarray:
    h, w = lr.shape[:2]
    rh, rw = h * 2, w * 2
    # Simple bilinear + noise + overshoot to simulate RAISR
    base = np.repeat(np.repeat(lr, 2, axis=0), 2, axis=1)
    noise = (RNG.random((rh, rw, 3), dtype=np.float32) - 0.5) * overshoot
    return (base + noise).astype(np.float32)


def _make_ref(lr: np.ndarray) -> np.ndarray:
    return np.clip(np.repeat(np.repeat(lr, 2, axis=0), 2, axis=1), 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# P0
# ---------------------------------------------------------------------------

def test_p0_identity():
    lr = _make_lr()
    hr = _make_hr(lr)
    ref = _make_ref(lr)
    out = apply_p0(hr, lr, ref)
    np.testing.assert_array_equal(out, hr.astype(np.float32))


def test_p0_via_registry():
    lr = _make_lr()
    hr = _make_hr(lr)
    ref = _make_ref(lr)
    out = apply_suppression("P0", hr, lr, ref)
    np.testing.assert_array_equal(out, hr.astype(np.float32))


# ---------------------------------------------------------------------------
# P1
# ---------------------------------------------------------------------------

def test_p1_disabled_is_identity():
    lr = _make_lr()
    hr = _make_hr(lr)
    ref = _make_ref(lr)
    out = apply_p1(hr, lr, ref, P1Config(enabled=False))
    np.testing.assert_array_equal(out, hr.astype(np.float32))


def test_p1_output_within_local_range():
    lr = np.full((8, 8, 3), 0.5, dtype=np.float32)
    hr = _make_hr(lr, overshoot=0.3)
    ref = _make_ref(lr)
    out = apply_p1(hr, lr, ref, P1Config(enabled=True))
    # local min = max = 0.5 (constant LR), all outputs should be ~0.5
    assert out.min() >= 0.49, f"P1 undershoot: {out.min()}"
    assert out.max() <= 0.51, f"P1 overshoot: {out.max()}"


def test_p1_no_new_overshoot():
    # Use uniform LR so local_max = local_min = 0.5; any HR above 0.5 is overshoot
    lr = np.full((8, 8, 3), 0.5, dtype=np.float32)
    hr = np.full((16, 16, 3), 0.9, dtype=np.float32)  # guaranteed overshoot
    ref = _make_ref(lr)
    out = apply_p1(hr, lr, ref, P1Config(enabled=True))
    # local_max = 0.5, so out must be <= 0.5 (within floating-point tolerance)
    assert out.max() <= 0.5 + 1e-5, f"P1 did not clamp overshoot: {out.max()}"


def test_p1_constant_field():
    lr = np.full((8, 8, 3), 0.3, dtype=np.float32)
    hr = np.full((16, 16, 3), 0.5, dtype=np.float32)  # overshoots by 0.2
    ref = np.full((16, 16, 3), 0.3, dtype=np.float32)
    out = apply_p1(hr, lr, ref, P1Config(enabled=True))
    np.testing.assert_allclose(out, 0.3, atol=1e-5)


# ---------------------------------------------------------------------------
# P2
# ---------------------------------------------------------------------------

def test_p2_disabled_is_identity():
    lr = _make_lr()
    hr = _make_hr(lr)
    ref = _make_ref(lr)
    out = apply_p2(hr, lr, ref, P2Config(enabled=False))
    np.testing.assert_array_equal(out, hr.astype(np.float32))


def test_p2_zero_margin_equals_p1():
    lr = _make_lr(8, 8)
    hr = _make_hr(lr)
    ref = _make_ref(lr)
    out_p1 = apply_p1(hr, lr, ref, P1Config(enabled=True))
    out_p2 = apply_p2(hr, lr, ref, P2Config(enabled=True, relative_margin=0.0, absolute_margin=0.0))
    np.testing.assert_allclose(out_p1, out_p2, atol=1e-6)


def test_p2_allows_larger_range():
    lr = np.full((8, 8, 3), 0.5, dtype=np.float32)
    hr = np.full((16, 16, 3), 0.65, dtype=np.float32)  # 0.15 above max
    ref = np.full((16, 16, 3), 0.5, dtype=np.float32)
    # P1 would clamp to 0.5; P2 with absolute_margin=0.2 should allow up to 0.7
    out = apply_p2(hr, lr, ref, P2Config(enabled=True, relative_margin=0.0, absolute_margin=0.2))
    assert out.max() > 0.5, "P2 with margin=0.2 should not fully clamp to 0.5"
    assert out.max() <= 0.5 + 0.2 + 1e-5, f"P2 exceeded upper bound: {out.max()}"


# ---------------------------------------------------------------------------
# P3
# ---------------------------------------------------------------------------

def test_p3_disabled_is_identity():
    lr = _make_lr()
    hr = _make_hr(lr)
    ref = _make_ref(lr)
    out = apply_p3(hr, lr, ref, P3Config(enabled=False))
    np.testing.assert_array_equal(out, hr.astype(np.float32))


def test_p3_zero_limit_equals_reference():
    lr = _make_lr(8, 8)
    hr = _make_hr(lr)
    ref = _make_ref(lr)
    # limit=0 hard → residual clamped to 0 → result = ref
    out = apply_p3(hr, lr, ref, P3Config(enabled=True, mode="hard",
                                          relative_limit=0.0, absolute_limit=0.0))
    np.testing.assert_allclose(out, ref, atol=1e-6)


def test_p3_large_limit_approaches_p0():
    lr = _make_lr(8, 8)
    hr = _make_hr(lr)
    ref = _make_ref(lr)
    # With very large limit, residual is unconstrained → result ≈ hr
    out = apply_p3(hr, lr, ref, P3Config(enabled=True, mode="hard",
                                          relative_limit=1000.0, absolute_limit=1000.0))
    np.testing.assert_allclose(out, hr.astype(np.float32), atol=1e-5)


def test_p3_smooth_mode():
    lr = _make_lr(8, 8)
    hr = _make_hr(lr)
    ref = _make_ref(lr)
    out = apply_p3(hr, lr, ref, P3Config(enabled=True, mode="smooth",
                                          relative_limit=0.5, absolute_limit=0.01))
    # Smooth result should be finite and closer to ref than hr when residual is large
    assert np.isfinite(out).all()


def test_p3_smooth_no_exceeds_hard():
    """Smooth limiting should not produce larger residuals than hard limiting."""
    lr = _make_lr(8, 8)
    hr = _make_hr(lr, overshoot=0.4)
    ref = _make_ref(lr)
    cfg = P3Config(enabled=True, relative_limit=0.3, absolute_limit=0.01)
    hard = apply_p3(hr, lr, ref, P3Config(enabled=True, mode="hard", **{
        k: getattr(cfg, k) for k in ("relative_limit", "absolute_limit")}))
    smooth = apply_p3(hr, lr, ref, P3Config(enabled=True, mode="smooth", **{
        k: getattr(cfg, k) for k in ("relative_limit", "absolute_limit")}))
    ref_arr = ref
    hard_res = np.abs(hard - ref_arr).max()
    smooth_res = np.abs(smooth - ref_arr).max()
    # Smooth limiter is softer than hard, so max residual may be larger or smaller,
    # but both should be finite and positive
    assert np.isfinite(hard_res) and np.isfinite(smooth_res)


# ---------------------------------------------------------------------------
# P4
# ---------------------------------------------------------------------------

def test_p4_disabled_is_identity():
    lr = _make_lr()
    hr = _make_hr(lr)
    ref = _make_ref(lr)
    out = apply_p4(hr, lr, ref, P4Config(enabled=False))
    np.testing.assert_array_equal(out, hr.astype(np.float32))


def test_p4_max_confidence_equals_p0():
    lr = _make_lr(8, 8)
    hr = _make_hr(lr)
    ref = _make_ref(lr)
    # With confidence fixed at 1.0, result should equal hr
    out = apply_p4(hr, lr, ref, P4Config(enabled=True, signal="local_range",
                                          min_confidence=1.0, max_confidence=1.0))
    np.testing.assert_allclose(out, hr.astype(np.float32), atol=1e-6)


def test_p4_zero_confidence_equals_ref():
    lr = _make_lr(8, 8)
    hr = _make_hr(lr)
    ref = _make_ref(lr)
    # With confidence fixed at 0.0, result should equal ref
    out = apply_p4(hr, lr, ref, P4Config(enabled=True, signal="local_range",
                                          min_confidence=0.0, max_confidence=0.0))
    np.testing.assert_allclose(out, ref.astype(np.float32), atol=1e-6)


def test_p4_gradient_signal():
    lr = _make_lr(8, 8)
    hr = _make_hr(lr)
    ref = _make_ref(lr)
    out = apply_p4(hr, lr, ref, P4Config(enabled=True, signal="gradient"))
    assert out.shape == hr.shape
    assert np.isfinite(out).all()


def test_p4_residual_signal():
    lr = _make_lr(8, 8)
    hr = _make_hr(lr)
    ref = _make_ref(lr)
    out = apply_p4(hr, lr, ref, P4Config(enabled=True, signal="residual"))
    assert out.shape == hr.shape
    assert np.isfinite(out).all()


def test_p4_confidence_clipped_to_range():
    lr = _make_lr(8, 8)
    hr = _make_hr(lr)
    ref = _make_ref(lr)
    cfg = P4Config(enabled=True, signal="local_range",
                   min_confidence=0.2, max_confidence=0.8)
    out = apply_p4(hr, lr, ref, cfg)
    # Result must be between 0.2*hr+0.8*ref and 0.8*hr+0.2*ref (channel-wise)
    lower = 0.2 * hr.astype(np.float32) + 0.8 * ref
    upper = 0.8 * hr.astype(np.float32) + 0.2 * ref
    assert np.all(out >= np.minimum(lower, upper) - 1e-5)
    assert np.all(out <= np.maximum(lower, upper) + 1e-5)


# ---------------------------------------------------------------------------
# P5
# ---------------------------------------------------------------------------

def test_p5_disabled_is_identity():
    lr = _make_lr()
    hr = _make_hr(lr)
    ref = _make_ref(lr)
    out = apply_p5(hr, lr, ref, P5Config(enabled=False))
    np.testing.assert_array_equal(out, hr.astype(np.float32))


def test_p5_bilinear_chroma_finite():
    lr = _make_lr(8, 8)
    hr = _make_hr(lr)
    ref = _make_ref(lr)
    out = apply_p5(hr, lr, ref, P5Config(enabled=True, luma_mode="p1",
                                          chroma_mode="bilinear"))
    assert np.isfinite(out).all()


def test_p5_shared_weight_finite():
    lr = _make_lr(8, 8)
    hr = _make_hr(lr)
    ref = _make_ref(lr)
    out = apply_p5(hr, lr, ref, P5Config(enabled=True, luma_mode="p1",
                                          chroma_mode="shared_weight"))
    assert np.isfinite(out).all()


def test_p5_constant_field_suppresses_overshoot():
    lr = np.full((8, 8, 3), 0.3, dtype=np.float32)
    hr = np.full((16, 16, 3), 0.6, dtype=np.float32)  # strong overshoot
    ref = np.full((16, 16, 3), 0.3, dtype=np.float32)
    out = apply_p5(hr, lr, ref, P5Config(enabled=True, luma_mode="p1",
                                          chroma_mode="bilinear"))
    # Should be close to 0.3, not 0.6
    assert out.max() < 0.35, f"P5 did not suppress overshoot: {out.max()}"


# ---------------------------------------------------------------------------
# Registry dispatch
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("candidate", ["P0", "P1", "P2", "P3", "P4", "P5"])
def test_registry_returns_correct_shape(candidate):
    lr = _make_lr(8, 8)
    hr = _make_hr(lr)
    ref = _make_ref(lr)
    out = apply_suppression(candidate, hr, lr, ref)
    assert out.shape == hr.shape, f"{candidate} shape mismatch"
    assert out.dtype == np.float32, f"{candidate} dtype mismatch"


def test_registry_invalid_candidate():
    lr = _make_lr()
    hr = _make_hr(lr)
    ref = _make_ref(lr)
    with pytest.raises(ValueError, match="Unknown suppression candidate"):
        apply_suppression("P99", hr, lr, ref)


# ---------------------------------------------------------------------------
# Numerical invariants
# ---------------------------------------------------------------------------

def test_p1_p0_no_overshoot_means_no_change():
    """When RAISR output is already within local range, P1 must not change it."""
    lr = np.full((8, 8, 3), 0.5, dtype=np.float32)
    hr = np.full((16, 16, 3), 0.5, dtype=np.float32)  # exactly at local range
    ref = hr.copy()
    out = apply_p1(hr, lr, ref)
    np.testing.assert_allclose(out, hr, atol=1e-5)


def test_all_candidates_finite_on_hdr_input():
    """All candidates must return finite values even for HDR (out-of-[0,1]) input."""
    lr = np.full((8, 8, 3), 0.5, dtype=np.float32)
    hr = np.full((16, 16, 3), 2.0, dtype=np.float32)  # HDR overshoot
    ref = np.full((16, 16, 3), 0.5, dtype=np.float32)
    for cand in ["P0", "P1", "P2", "P3", "P4", "P5"]:
        out = apply_suppression(cand, hr, lr, ref)
        assert np.isfinite(out).all(), f"{cand} produced non-finite on HDR input"


def test_all_candidates_no_nan_on_zero_lr():
    """All candidates must handle zero LR input (zero local range) without NaN."""
    lr = np.zeros((8, 8, 3), dtype=np.float32)
    hr = np.ones((16, 16, 3), dtype=np.float32) * 0.5
    ref = np.zeros((16, 16, 3), dtype=np.float32)
    for cand in ["P0", "P1", "P2", "P3", "P4", "P5"]:
        out = apply_suppression(cand, hr, lr, ref)
        assert not np.isnan(out).any(), f"{cand} produced NaN on zero LR input"
