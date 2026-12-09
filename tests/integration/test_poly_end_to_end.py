import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from raisr.cli import main
from raisr.config import load_config
from raisr.dataset import prepare_dataset
from raisr.image_io import save_image
from raisr.polyphase import inference as I
from raisr.polyphase.accumulator import PolyCheckpointError
from raisr.polyphase.analysis import analyze_support, compare_models, validate_conversion
from raisr.polyphase.calibration import calibrate
from raisr.polyphase.config import ConfigError, load_polyphase_config
from raisr.polyphase.conversion import convert_model
from raisr.polyphase.diagnostics import FeatureCounter
from raisr.polyphase.model import PolyphaseModel, load_any_model
from raisr.polyphase.trainer import train as poly_train
from raisr.synthetic import generate_suite
from raisr.trainer import train as p0_train

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs"


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("poly")
    suite = generate_suite(40, 40, 11, scenes=14)
    names = [k for k in suite if k.startswith("scene")] + ["edge_30", "texture", "siemens_star", "checker_8", "line_h"]
    for k in names:
        save_image(d / "hr" / f"{k}.png", suite[k])
    p0 = load_config(CFG / "smoke_test.toml")
    ds = d / "ds"
    prepare_dataset(d / "hr", ds, p0, split="auto")
    return dict(dir=d, ds=ds, p0cfg=p0, p0=p0_train(p0, ds, d / "p0.npz"))


def v3_cfg():
    return load_polyphase_config(CFG / "polyphase_smoke_test.toml")


def v2_cfg():
    c = v3_cfg()
    return dataclasses.replace(c, features=dataclasses.replace(c.features, domain="hr", gradient_window=5)).validate()


def test_exact_conversion_integration(env):
    conv, rep = convert_model(env["p0"])
    assert conv.variant == "V1" and conv.filter_size == 5 and conv.metadata["source_filter_size"] == 5
    out = env["dir"] / "conv"
    s = validate_conversion(env["p0"], conv, env["ds"], "test", out)
    assert s["passed"] and s["oracle_max_error"] <= 1e-10 and s["runtime_max_error"] <= 1e-5
    for f in ("summary.json", "numerical_errors.csv", "support_analysis.csv"):
        assert (out / f).is_file()
    sup = analyze_support(conv, env["dir"] / "sup")
    assert sup["aggregate"]["outer_l1_ratio"]["evaluated_filters"] > 0
    # full-pipeline RGB equality (original inference vs converted inference)
    from raisr.inference import InferenceOptions, upscale_rgb
    lr = np.load(env["ds"] / "lr" / "scene_00.npy")
    a, _ = upscale_rgb(lr, env["p0"], InferenceOptions())
    b, _ = I.upscale_rgb(lr, conv)
    np.testing.assert_allclose(b, a, atol=1e-5, rtol=1e-5)


def test_v2_training_integration(env):
    cfg = v2_cfg()
    model = poly_train(cfg, env["ds"], env["dir"] / "v2.npz")
    m = load_any_model(env["dir"] / "v2.npz")
    assert m.variant == "V2" and m.weights.shape == (32, 9, 4) and np.isfinite(m.weights).all()
    assert m.metadata["dataset_pair_generation"] and m.metadata["training_sample_count"] > 0
    lr = np.load(env["ds"] / "lr" / "scene_01.npy")
    res = I.upscale_luma(lr[..., 0].astype(float), m)
    assert res.hash_map.shape[-1] == 4 and res.counter.evaluations == 4 * lr.shape[0] * lr.shape[1]
    a, _ = I.upscale_rgb(lr[:6, :7], m, I.PolyphaseOptions(backend="scalar"))
    b, _ = I.upscale_rgb(lr[:6, :7], m)
    np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)
    # smoke-scale data cannot be expected to beat bilinear; only require a sane, finite result
    r = compare_models(env["ds"], [env["dir"] / "v2.npz"], env["dir"] / "cmp2", max_images=3, baselines=True)
    assert 15 < r["aggregate"]["V2_v2"]["luma_full_psnr"] < 80


def test_v3_training_integration(env):
    d = env["dir"]
    cfg = load_polyphase_config(CFG / "polyphase_smoke_test.toml", need_thresholds=False)
    cal = calibrate(dataclasses.replace(cfg, features=dataclasses.replace(cfg.features, strength_bins=3, coherence_bins=3,
                                                                          strength_thresholds=(), coherence_thresholds=())),
                    env["ds"], d / "cal" / "thresholds.json")
    for k in ("strength_histogram.png", "coherence_histogram.png", "hash_occupancy.csv", "thresholds.json"):
        assert (d / "cal" / k).is_file()
    thr = json.loads((d / "cal" / "thresholds.json").read_text())
    assert thr["split"] == "train" and len(thr["strength_thresholds"]) == 2
    assert all(b > a > 0 for a, b in [thr["strength_thresholds"]])
    for dom in ("lr", "hr"):
        assert {"min", "max", "mean", "percentiles"} <= set(cal["domains"][dom]["strength"])
        assert "flat_ratio" in cal["domains"][dom] and cal["domains"][dom]["angle_histogram"]
    cfg3 = dataclasses.replace(cfg, features=dataclasses.replace(cfg.features, strength_bins=3, coherence_bins=3,
                                                                 threshold_mode="file", strength_thresholds=(),
                                                                 coherence_thresholds=()))
    with pytest.raises(ConfigError, match="thresholds"):
        poly_train(cfg3, env["ds"], None)                                  # 'file' mode demands calibrated thresholds
    model = poly_train(cfg3, env["ds"], d / "v3.npz", thresholds_file=d / "cal" / "thresholds.json")
    m = load_any_model(d / "v3.npz")
    assert m.variant == "V3" and m.weights.shape == (8 * 3 * 3, 9, 4)
    assert m.metadata["strength_thresholds"] == thr["strength_thresholds"]     # frozen in metadata
    lr = np.load(env["ds"] / "lr" / "scene_02.npy")[:9, :10]
    counter = FeatureCounter()
    s_rgb, s_res = I.upscale_rgb(lr, m, I.PolyphaseOptions(backend="scalar"), FeatureCounter())
    v_rgb, v_res = I.upscale_rgb(lr, m, I.PolyphaseOptions(backend="vectorized"), counter)
    np.testing.assert_array_equal(s_res.hash_map, v_res.hash_map)
    np.testing.assert_allclose(s_rgb, v_rgb, atol=1e-5, rtol=1e-5)
    assert counter.evaluations == 90 and v_res.info["hr_initial_luma_materialized"] is False
    assert v_rgb.shape == (18, 20, 3) and np.isfinite(v_rgb).all()
    r = compare_models(env["ds"], [d / "v3.npz"], d / "cmp3", max_images=4)
    for sub in ("images", "comparisons", "phase_error_maps", "error_maps"):
        assert any((d / "cmp3" / sub).iterdir())
    for f in ("summary.json", "metrics.csv", "report.md"):
        assert (d / "cmp3" / f).is_file()
    row = r["rows"][-1]
    assert {"phase_rmse_p0", "phase_periodic_ratio", "edge_rmse", "flat_rmse", "overshoot_max", "undershoot_max",
            "out_of_range_ratio", "luma_full_psnr", "rgb_full_ssim", "luma_border_psnr"} <= set(row)
    assert 15 < r["aggregate"]["V3_v3"]["luma_full_psnr"] < 80


def test_v3_resume_equals_uninterrupted_and_rejects_changes(env):
    d = env["dir"]
    cfg = v3_cfg()
    base = poly_train(cfg, env["ds"], None)
    ck = d / "v3_ck.npz"
    part = dataclasses.replace(cfg, train=dataclasses.replace(cfg.train, max_images=3))
    # a partial run with max_images=3 has a different image list -> its checkpoint must NOT resume the full run
    poly_train(part, env["ds"], None, checkpoint=ck)
    with pytest.raises(PolyCheckpointError):
        poly_train(cfg, env["ds"], None, checkpoint=ck, resume=True)
    # interrupted run: accumulate the first 4 images by hand under the full-run fingerprint, then resume
    from raisr.dataset import load_manifest, load_pair, select_entries
    from raisr.polyphase.accumulator import PolyAccumulator
    from raisr.polyphase.trainer import _fingerprint, accumulate_image, checkpoint_compat
    m = load_manifest(env["ds"])
    entries = select_entries(m, "train")
    acc = PolyAccumulator(cfg.hash_count, cfg.taps, "lr_pixel")
    for i, e in enumerate(entries[:4]):
        lr, hr = load_pair(env["ds"], e, 2)
        accumulate_image(acc, lr, hr, cfg, np.random.default_rng([cfg.train.seed, i]))
        acc.images += 1
        acc.completed.append(e["id"])
    acc.save(ck, checkpoint_compat(cfg), _fingerprint(m, entries, "train"), cfg.train.seed)
    resumed = poly_train(cfg, env["ds"], None, checkpoint=ck, resume=True)
    np.testing.assert_allclose(resumed.weights, base.weights, atol=1e-8)
    assert resumed.metadata["training_sample_count"] == base.metadata["training_sample_count"]   # no duplicates
    # changed threshold definition / filter size / feature domain are rejected on resume
    for bad in (cfg.with_thresholds([2e-3], [0.4]),
                dataclasses.replace(cfg, filter=dataclasses.replace(cfg.filter, size=5)),
                v2_cfg()):
        with pytest.raises(PolyCheckpointError):
            poly_train(bad, env["ds"], None, checkpoint=ck, resume=True)


def test_cli_commands_and_errors(env, capsys):
    d, ds = env["dir"], str(env["ds"])
    p0, v1 = str(d / "p0.npz"), str(d / "v1.npz")
    assert main(["convert-model", "--input", p0, "--output", v1, "--report", str(d / "conv.json")]) == 0
    assert load_any_model(v1).variant == "V1" and (d / "conv.json").is_file()
    assert main(["validate-conversion", "--source", p0, "--converted", v1, "--dataset", ds,
                 "--output", str(d / "vc"), "--max-images", "3"]) == 0
    assert main(["analyze-support", "--model", p0, "--output", str(d / "as")]) == 0
    assert (d / "as" / "support_analysis.csv").is_file() and (d / "as" / "phase_support_maps.png").is_file()
    thr = d / "t.json"
    assert main(["calibrate", "--dataset", ds, "--config", str(CFG / "polyphase_lr_hash_x2.toml"),
                 "--output", str(thr)]) == 0
    assert main(["train", "--dataset", ds, "--config", str(CFG / "polyphase_lr_hash_x2.toml"),
                 "--thresholds", str(thr), "--output", str(d / "cli_v3.npz")]) == 0
    assert main(["train", "--dataset", ds, "--config", str(CFG / "polyphase_lr_hash_x2.toml"),
                 "--output", str(d / "bad.npz")]) != 0                      # file-mode config without thresholds
    assert main(["train", "--dataset", ds, "--config", str(CFG / "smoke_test.toml"), "--thresholds", str(thr),
                 "--output", str(d / "bad2.npz")]) != 0
    save_image(d / "in.png", np.load(env["ds"] / "lr" / "scene_00.npy"))
    for mdl in (v1, str(d / "cli_v3.npz")):
        assert main(["upscale", "--input", str(d / "in.png"), "--model", mdl, "--output", str(d / "o.png"),
                     "--blend", "hamming", "--save-intermediates"]) == 0
    capsys.readouterr()
    assert main(["inspect", "--model", str(d / "cli_v3.npz")]) == 0
    out = capsys.readouterr().out
    for key in ("filter_domain", "feature_domain", "hash_granularity", "coefficient_layout", "KiB",
                "hash occupancy", "phase statistics", "fallback usage"):
        assert key in out
    assert main(["evaluate", "--dataset", ds, "--model", str(d / "cli_v3.npz"), "--methods", "bilinear,raisr,raisr-hamming",
                 "--output", str(d / "ev"), "--max-images", "2"]) == 0
    assert main(["compare-models", "--dataset", ds, "--models", p0, v1, str(d / "cli_v3.npz"), "--output",
                 str(d / "cm"), "--max-images", "2"]) == 0
    assert main(["inspect", "--model", p0]) == 0                                  # Phase 0 model still inspectable
    assert main(["convert-model", "--input", str(d / "cli_v3.npz"), "--output", str(d / "x.npz")]) != 0
    r = subprocess.run([sys.executable, "-m", "raisr.cli", "convert-model", "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "--method" in r.stdout


@pytest.mark.slow
def test_canonical_polyphase_layouts(tmp_path):
    suite = generate_suite(48, 48, 5, scenes=4)
    for k in ("scene_00", "scene_01", "scene_02", "edge_45", "texture"):
        save_image(tmp_path / "hr" / f"{k}.png", suite[k])
    p0 = load_config(CFG / "original_x2.toml")
    ds = tmp_path / "ds"
    prepare_dataset(tmp_path / "hr", ds, p0, split="train")
    hr = load_polyphase_config(CFG / "polyphase_hr_hash_x2.toml")
    lr = load_polyphase_config(CFG / "polyphase_lr_hash_x2.toml", need_thresholds=False).with_thresholds(
        [7e-4, 9e-3], [0.65, 0.92])
    m2 = poly_train(dataclasses.replace(hr, solver=dataclasses.replace(hr.solver, min_samples=20)), ds, None)
    m3 = poly_train(dataclasses.replace(lr, solver=dataclasses.replace(lr.solver, min_samples=20)), ds, None)
    for m in (m2, m3):
        assert m.weights.shape == (216, 25, 4) and m.as_6d().shape == (24, 3, 3, 4, 5, 5)
        assert m.hash_count == 216 and m.weights.size == 21600
    assert m2.variant == "V2" and m3.variant == "V3"
