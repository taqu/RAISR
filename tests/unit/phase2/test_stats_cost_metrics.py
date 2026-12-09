import numpy as np
import pytest

from raisr.quality import cost_model as cm
from raisr.quality import phase_metrics as pm
from raisr.quality.comparison import pareto_front
from raisr.quality.statistics import classify, paired_bootstrap


# ------------------------------------------------------------------ statistics
def test_paired_bootstrap_is_deterministic_and_ci_brackets_mean():
    rng = np.random.default_rng(0)
    ref = rng.normal(30, 3, 40)
    cand = ref - 0.1 + rng.normal(0, 0.2, 40)
    a = paired_bootstrap(cand, ref, iterations=2000, seed=7)
    b = paired_bootstrap(cand, ref, iterations=2000, seed=7)
    c = paired_bootstrap(cand, ref, iterations=2000, seed=8)
    assert a == b and a["ci_low"] != c["ci_low"]
    assert a["ci_low"] < a["mean_diff"] < a["ci_high"] and a["n"] == 40 and a["resampling_unit"] == "image"
    assert a["mean_diff"] == pytest.approx(np.mean(cand - ref))
    assert a["worst_regression"] == pytest.approx((cand - ref).min()) and 0 <= a["regression_frequency"] <= 1


def test_paired_difference_not_difference_of_means_matters():
    ref = np.array([20.0, 40.0, 20.0, 40.0, 20.0, 40.0, 20.0, 40.0, 20.0, 40.0])
    cand = ref + 0.05                                   # tiny but perfectly consistent improvement
    r = paired_bootstrap(cand, ref, iterations=500, seed=1)
    assert r["ci_low"] == pytest.approx(0.05) and r["std_diff"] == pytest.approx(0.0, abs=1e-12)


def test_small_dataset_flag_and_degenerate_inputs():
    r = paired_bootstrap([1.0, 2.0, 3.0], [1.1, 2.0, 2.9], iterations=200, seed=0)
    assert r["high_uncertainty"] and "uncertainty" in r["note"]
    one = paired_bootstrap([1.0], [0.5], iterations=100)
    assert one["mean_diff"] == 0.5 and one["std_diff"] == 0.0
    with pytest.raises(ValueError):
        paired_bootstrap([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        paired_bootstrap([np.nan], [1.0])


def test_perfect_reconstruction_and_nonfinite_handling():
    cand = np.array([np.inf, 30.0, np.nan, 31.0])       # inf = perfect reconstruction (capped), nan dropped
    ref = np.array([40.0, 30.5, 29.0, 31.0])
    r = paired_bootstrap(cand, ref, iterations=100, seed=0, ids=list("abcd"))
    assert r["n"] == 3 and r["dropped_nonfinite"] == 1 and r["mean_diff"] == pytest.approx((60 - 0.5 + 0) / 3)


def test_grouped_bootstrap_resamples_groups():
    rng = np.random.default_rng(3)
    ref = rng.normal(30, 2, 30)
    cand = ref + np.repeat(rng.normal(0, 1, 10), 3)          # shared shift inside each group of 3
    groups = np.repeat(np.arange(10), 3)
    g = paired_bootstrap(cand, ref, iterations=3000, seed=2, groups=groups)
    i = paired_bootstrap(cand, ref, iterations=3000, seed=2)
    assert g["resampling_unit"] == "group" and (g["ci_high"] - g["ci_low"]) > (i["ci_high"] - i["ci_low"])


def test_budget_classification():
    assert classify(-0.05, -0.15, -0.2) == "validated_within_budget"
    assert classify(-0.05, -0.50, -0.2) == "promising_but_inconclusive"
    assert classify(-0.30, -0.60, -0.2) == "outside_budget"
    r = paired_bootstrap(np.arange(20) * 0.0 + 29.9, np.full(20, 30.0), iterations=300, margin=-0.2)
    assert r["status"] == "validated_within_budget"


# ------------------------------------------------------------------ cost model (spec tables)
def test_coefficient_table_sizes_match_spec():
    for k, kib in ((3, 30.375), (5, 84.375), (7, 165.375)):
        r = cm.cost_row("V3", k, 3)
        assert r["coefficient_table_kib_fp32"] == pytest.approx(kib) and r["coefficient_table_kib_fp16"] == pytest.approx(kib / 2)


def test_halo_table_matches_spec_for_v3():
    for k, w, halo in ((5, 3, 2), (5, 5, 3), (5, 7, 4), (7, 3, 3), (7, 5, 3), (7, 7, 4)):
        assert cm.cost_row("V3", k, w)["required_lr_halo"] == halo
    assert cm.cost_row("V5", 5, 3, hash_mode="phase_aware")["required_lr_halo"] == 3     # spec 21.4: feature halo 3


def test_tile_loading_estimates_and_macs():
    for halo, tile, spl in ((2, "12x12", 2.25), (3, "14x14", 3.0625), (4, "16x16", 4.0)):
        t = cm.tile_loading(halo)
        assert t["tile"] == tile and t["samples_per_lr_pixel"] == pytest.approx(spl)
    assert [cm.cost_row("V3", k, 3)["filter_macs_per_lr_pixel"] for k in (3, 5, 7)] == [36, 100, 196]
    assert cm.cost_row("V0", 11, 5)["filter_macs_per_lr_pixel"] == 484
    assert cm.cost_row("V3", 5, 3)["gradient_evals_per_lr_pixel"] == 1 and cm.cost_row("V4", 5, 9, hash_mode="pooled")[
        "structure_tensor_evals_per_lr_pixel"] == 4          # V4-B is NOT V3-cost
    assert "THEORETICAL" in cm.cost_row("V3", 5, 3)["label"]


def test_pareto_front_basic():
    items = [dict(n="a", q=30, c=100), dict(n="b", q=31, c=200), dict(n="c", q=29, c=300), dict(n="d", q=31, c=100)]
    out = {i["n"]: i["pareto"] for i in pareto_front(items, ["q"], ["c"])}
    assert out == {"a": False, "b": False, "c": False, "d": True}


# ------------------------------------------------------------------ phase metrics
def test_checkerboard_error_is_pure_periodic_xy():
    y, x = np.mgrid[0:64, 0:64]
    E = 0.03 * np.where((x + y) % 2 == 0, 1.0, -1.0)
    rep = pm.phase_report(E + 0.5, np.full((64, 64), 0.5))
    p = rep["periodic"]
    assert p["signed"]["xy"] == pytest.approx(0.03) and p["global_energy"]["xy"] == pytest.approx(1.0)
    assert p["global_energy"]["x"] == pytest.approx(0, abs=1e-12) and p["windowed_energy"]["xy"] == pytest.approx(1.0)
    pp = rep["per_phase"]
    assert pp["p0"]["mean"] == pytest.approx(0.03) and pp["p1"]["mean"] == pytest.approx(-0.03)
    assert pp["p3"]["mean"] == pytest.approx(0.03) and pp["bias_spread"] == pytest.approx(0.06)


def test_windowed_energy_survives_sign_cancellation():
    y, x = np.mgrid[0:64, 0:64]
    pat = np.where(x % 2 == 0, 1.0, -1.0)
    E = 0.02 * pat * np.where(y < 32, 1.0, -1.0)         # artifact flips sign between the top and bottom half
    p = pm.periodic_energy(E, window=16)
    assert p["global_energy"]["x"] == pytest.approx(0, abs=1e-12) and p["windowed_energy"]["x"] == pytest.approx(1.0)


def test_boundary_vs_within_block_classification():
    E = np.zeros((16, 16))
    E[:, 8:] = 1.0                       # step between x=7 (odd) and x=8 (even): crosses a 2x2 block boundary
    b = pm.boundary_gradient_error(E)
    assert b["within_block_gradient_error"] == 0.0 and b["boundary_gradient_error"] > 0 and b["ratio_reliable"] is False
    E2 = np.zeros((16, 16))
    E2[:, 9:] = 1.0                      # step between x=8 and 9: inside a block
    b2 = pm.boundary_gradient_error(E2)
    assert b2["within_block_gradient_error"] > 0 and b2["boundary_gradient_error"] == 0.0
    perfect = pm.boundary_gradient_error(np.zeros((8, 8)))
    assert perfect["boundary_ratio"] == 0.0 and not perfect["ratio_reliable"]       # epsilon keeps it finite


def test_phase_bias_and_cropping_keeps_grid_aligned():
    E = np.zeros((32, 32))
    E[0::2, 1::2] = 0.1                  # phase 1 bias
    rep = pm.per_phase_error(E, border=5)       # border rounded down to an even crop
    assert rep["p1"]["mean"] == pytest.approx(0.1) and rep["p0"]["mean"] == 0 and rep["bias_spread"] == pytest.approx(0.1)


def test_diagnostic_images_are_deterministic_and_complete():
    a, b = pm.diagnostic_images(32), pm.diagnostic_images(32)
    assert set(a) >= {"constant", "ramp_horizontal", "ramp_vertical", "ramp_diagonal", "sinusoid_low", "thin_lines",
                      "slanted_edge", "checkerboard_2", "checkerboard_8"}
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
        assert a[k].shape == (64, 64) and a[k].min() >= 0 and a[k].max() <= 1
    smooth, tex = pm.natural_regions(a["noise_texture"])
    assert tex.mean() > smooth.mean()
