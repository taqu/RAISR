"""Unit tests for Phase 9 synthetic suite generation."""
import numpy as np
import pytest

from raisr.phase9.synthetic import generate_phase9_suite, describe_suite, _categorize


def test_generate_phase9_suite_default():
    suite = generate_phase9_suite(64, 64, seed=42)
    assert len(suite) > 20
    for name, img in suite.items():
        assert img.shape == (64, 64, 3), f"{name}: wrong shape {img.shape}"
        assert img.dtype == np.float32, f"{name}: wrong dtype {img.dtype}"


def test_generate_phase9_suite_minimum_size():
    suite = generate_phase9_suite(32, 32, seed=0)
    assert len(suite) > 0
    for name, img in suite.items():
        assert img.shape == (32, 32, 3)


def test_generate_phase9_suite_too_small():
    with pytest.raises(ValueError):
        generate_phase9_suite(16, 16)


def test_generate_phase9_suite_odd_size():
    with pytest.raises(ValueError):
        generate_phase9_suite(65, 65)


def test_suite_deterministic():
    s1 = generate_phase9_suite(64, 64, seed=99)
    s2 = generate_phase9_suite(64, 64, seed=99)
    for name in s1:
        np.testing.assert_array_equal(s1[name], s2[name], err_msg=f"Non-deterministic: {name}")


def test_suite_different_seeds():
    s1 = generate_phase9_suite(64, 64, seed=1)
    s2 = generate_phase9_suite(64, 64, seed=2)
    # At least some images should differ (noise/random scenes)
    any_differ = any(not np.array_equal(s1[n], s2[n]) for n in s1 if n in s2)
    assert any_differ, "Different seeds produced identical suites"


def test_expected_categories_present():
    suite = generate_phase9_suite(64, 64)
    manifest = describe_suite(suite)
    cats = {r["category"] for r in manifest.values()}
    required = {"constant_field", "gradient", "edge", "line", "checkerboard",
                "sinusoidal_grating", "zone_plate", "noise", "hdr"}
    missing = required - cats
    assert not missing, f"Missing categories: {missing}"


def test_hdr_image_has_oob_values():
    suite = generate_phase9_suite(64, 64)
    manifest = describe_suite(suite)
    hdr_entries = [name for name, rec in manifest.items() if rec["has_hdr"]]
    assert len(hdr_entries) >= 1, "No HDR image found in suite"
    for name in hdr_entries:
        img = suite[name]
        assert img.min() < 0.0 or img.max() > 1.0, f"{name} marked HDR but within [0,1]"


def test_sinusoidal_range():
    suite = generate_phase9_suite(64, 64)
    for name, img in suite.items():
        if name.startswith("sinusoid"):
            assert img.min() >= 0.0 - 1e-5, f"{name} below 0"
            assert img.max() <= 1.0 + 1e-5, f"{name} above 1"


def test_categorize():
    assert _categorize("const_black") == "constant_field"
    assert _categorize("step_h") == "edge"
    assert _categorize("sinusoid_h_08") == "sinusoidal_grating"
    assert _categorize("hdr_ramp") == "hdr"
    assert _categorize("smooth_noise") == "noise"
    assert _categorize("text_like") == "text_like"


def test_describe_suite_shape():
    suite = generate_phase9_suite(64, 64)
    manifest = describe_suite(suite)
    assert set(manifest.keys()) == set(suite.keys())
    for name, rec in manifest.items():
        assert "shape" in rec
        assert "category" in rec
        assert "has_hdr" in rec
