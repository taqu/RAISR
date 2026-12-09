"""RAISR Studio (headless) application tests. Need the built app:  cmake --build build --config Release

Skipped (never silently passed) when the executable/shaders/GPU are missing. A skip is NOT a GPU validation. These do NOT validate the interactive GUI.
RAISR_STUDIO_EXE / RAISR_SHADER_DIR / RAISR_GPU_ARGS override defaults.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from raisr.interpolation import resize  # noqa: E402

EXE = Path(os.environ.get("RAISR_STUDIO_EXE", ROOT / "build/samples/D3D12/Release/RAISRStudio.exe"))
SHADERS = Path(os.environ.get("RAISR_SHADER_DIR", ROOT / "build/shaders"))
EXTRA = shlex.split(os.environ.get("RAISR_GPU_ARGS", ""))
FIX = ROOT / "tests/fixtures/phase3_golden"
MODEL = FIX / "model"
pytestmark = pytest.mark.gpu


def studio(args, check=True):
    if not EXE.exists() or not (SHADERS / "baseline_bilinear.dxil").exists():
        pytest.skip("NOT_EXECUTED: RAISRStudio.exe / shaders not built")
    r = subprocess.run([str(EXE), "--headless", "--debug-layer", "--shader-dir", str(SHADERS), *EXTRA, *map(str, args)], capture_output=True, text=True)
    if r.returncode in (10, 11):
        pytest.skip(f"SKIPPED (exit {r.returncode}): {r.stdout.strip()}")
    if check:
        assert r.returncode == 0, r.stdout + r.stderr
    return r


def lr_case(name, group="cases"):
    return FIX / group / name / "input_lr_rgb.npy"


HARNESS = Path(os.environ.get("RAISR_GPU_EXE", ROOT / "build/tests/gpu/Release/raisr_gpu_test.exe"))
ADVERSARIAL = ["checker", "siemens", "zoneplate", "dramp"]       # orientation exactly on an angle-bin boundary (Phase 3 finding: GPU atan vs FP64)


@pytest.mark.parametrize("name", ["scene0", "scene1", "noise", "colors", "hedge", "vedge", "impulse", "gray"] + ADVERSARIAL)
def test_application_output_is_identical_to_phase3_harness(name, tmp_path):
    """Section 37.2: same model, shader, formats -> the application must reproduce the validated harness output (bitwise: same DXIL, same dispatch)."""
    if not HARNESS.exists():
        pytest.skip("NOT_EXECUTED: Phase 3 harness not built")
    app, har = tmp_path / "app.npy", tmp_path / "har.npy"
    studio(["--input", lr_case(name), "--model", MODEL, "--method", "raisr", "--output", app])
    r = subprocess.run([str(HARNESS), "--model", str(MODEL), "--shader-dir", str(SHADERS), *EXTRA, "--input", str(lr_case(name)), "--output", str(har)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert np.array_equal(np.load(app), np.load(har))


@pytest.mark.parametrize("name", ["scene0", "scene1", "noise", "colors", "hedge"])
def test_raisr_matches_phase3_fp32_reference(name, tmp_path):
    out = tmp_path / "o.npy"
    studio(["--input", lr_case(name), "--model", MODEL, "--method", "raisr", "--output", out])
    ref = np.load(FIX / "cases" / name / "fp32_shader.npz")["output_hr_rgb"]
    got = np.load(out)
    assert got.shape == ref.shape and np.isfinite(got).all()
    assert np.abs(got - ref).max() < 2e-5          # no adversarial hash-boundary content: no tolerance beyond FP32 filtering


@pytest.mark.parametrize("method", ["bilinear", "bicubic"])
@pytest.mark.parametrize("name", ["scene1", "noise", "colors"])
def test_baselines_match_cpu_reference(method, name, tmp_path):
    out = tmp_path / "o.npy"
    studio(["--input", lr_case(name), "--method", method, "--output", out])
    lr = np.load(lr_case(name)).astype(np.float64)
    ref = np.clip(resize(lr, 2 * lr.shape[0], 2 * lr.shape[1], method), 0, 1)
    assert np.abs(np.load(out) - ref).max() < 5e-7


def test_nearest_is_exact_replication(tmp_path):
    out = tmp_path / "o.npy"
    studio(["--input", lr_case("scene1"), "--method", "nearest", "--output", out])
    lr = np.load(lr_case("scene1"))
    assert np.array_equal(np.load(out), np.repeat(np.repeat(lr, 2, 0), 2, 1))


def test_all_methods_share_output_dimensions_and_odd_sizes(tmp_path):
    for name, g in (("rand_1x1", "boundary_cases"), ("rand_7x1", "boundary_cases"), ("rand_13x17", "boundary_cases")):
        lr = np.load(lr_case(name, g))
        for m in ("nearest", "bilinear", "bicubic", "raisr"):
            out = tmp_path / f"{name}_{m}.npy"
            studio(["--input", lr_case(name, g), "--method", m, "--model", MODEL, "--output", out])
            assert np.load(out).shape == (2 * lr.shape[0], 2 * lr.shape[1], 3)


def test_png_input_output_roundtrip(tmp_path):
    from PIL import Image
    rng = np.random.default_rng(3)
    arr = rng.integers(0, 256, (20, 30, 3), dtype=np.uint8)
    Image.fromarray(arr).save(tmp_path / "in.png")
    studio(["--input", tmp_path / "in.png", "--method", "nearest", "--output", tmp_path / "out.png"])
    got = np.asarray(Image.open(tmp_path / "out.png").convert("RGB"))
    assert got.shape == (40, 60, 3) and np.array_equal(got, np.repeat(np.repeat(arr, 2, 0), 2, 1))   # 8-bit codes preserved (no colour management)


def test_evaluate_native_metrics_match_python(tmp_path):
    lr = np.load(lr_case("scene1"))
    hr = np.clip(resize(lr.astype(np.float64), 2 * lr.shape[0], 2 * lr.shape[1], "bicubic") + 0.01 * np.random.default_rng(1).standard_normal((62, 90, 3)), 0, 1).astype(np.float32)
    np.save(tmp_path / "hr.npy", hr)
    d = tmp_path / "ev"
    studio(["--evaluate", "--input", lr_case("scene1"), "--reference", tmp_path / "hr.npy", "--model", MODEL, "--all-baselines", "--border", "4", "--output-dir", d])
    m = json.loads((d / "metrics.json").read_text())["methods"]
    assert set(m) == {"nearest", "bilinear", "bicubic", "raisr"}
    import compare_application_results as C
    for method in m:
        out = tmp_path / f"{method}.npy"
        studio(["--input", lr_case("scene1"), "--method", method, "--model", MODEL, "--output", out])
        assert C.main(["--prediction", str(out), "--reference", str(tmp_path / "hr.npy"), "--native", str(d / "metrics.json"), "--method", method, "--border", "4"]) == 0


def test_perfect_reconstruction_reports_inf_not_failure(tmp_path):
    out = tmp_path / "bi.npy"
    studio(["--input", lr_case("scene1"), "--method", "bilinear", "--output", out])
    d = tmp_path / "ev"
    studio(["--evaluate", "--input", lr_case("scene1"), "--reference", out, "--method", "bilinear", "--output-dir", d])
    m = json.loads((d / "metrics.json").read_text())["methods"]["bilinear"]
    assert m["rgb"]["psnr"] == "inf" and m["luma"]["psnr"] == "inf" and m["rgb"]["max_abs_error"] == 0


def test_inconsistent_pair_rejected(tmp_path):
    np.save(tmp_path / "bad_hr.npy", np.zeros((50, 90, 3), np.float32))
    r = studio(["--evaluate", "--input", lr_case("scene1"), "--reference", tmp_path / "bad_hr.npy", "--method", "bilinear", "--output-dir", tmp_path / "o"], check=False)
    assert r.returncode == 2 and "inconsistent LR/HR pair" in r.stderr


@pytest.mark.parametrize("args,code", [
    (["--input", "missing.png", "--method", "nearest", "--output", "x.npy"], 1),
    (["--input", "$LR", "--method", "lanczos", "--output", "x.npy"], 2),
    (["--input", "$LR", "--method", "raisr", "--output", "x.npy"], 2),                  # raisr without a model
    (["--input", "$LR", "--method", "raisr", "--model", "no_such_model", "--output", "x.npy"], 12),
])
def test_error_exit_codes(args, code, tmp_path):
    args = [str(lr_case("scene1")) if a == "$LR" else a for a in args]
    args = [str(tmp_path / "x.npy") if a == "x.npy" else a for a in args]
    r = studio(args, check=False)
    assert r.returncode == code, r.stdout + r.stderr
    assert not (tmp_path / "x.npy").exists()


def test_incompatible_model_is_refused(tmp_path):
    bad = tmp_path / "m"
    bad.mkdir()
    meta = json.loads((MODEL / "metadata.json").read_text())
    meta["features"]["strength_thresholds"][0] *= 1.001
    (bad / "metadata.json").write_text(json.dumps(meta))
    (bad / "weights_fp32.bin").write_bytes((MODEL / "weights_fp32.bin").read_bytes())
    r = studio(["--input", lr_case("scene1"), "--method", "raisr", "--model", bad, "--output", tmp_path / "x.npy"], check=False)
    assert r.returncode == 12 and not (tmp_path / "x.npy").exists()


def test_not_headless_is_explicit():
    if not EXE.exists():
        pytest.skip("NOT_EXECUTED: not built")
    r = subprocess.run([str(EXE)], capture_output=True, text=True)
    assert r.returncode == 2
    r = subprocess.run([str(EXE), "--input", "x.png"], capture_output=True, text=True)
    assert r.returncode == 2 and "interactive viewer is not part of this build" in r.stderr


def test_benchmark_smoke_suite(tmp_path):
    cfg = ROOT / "configs/phase4/benchmarks/smoke.toml"
    r = studio(["--benchmark", "--config", cfg, "--output-dir", tmp_path / "b"])
    run = next((tmp_path / "b").iterdir())
    for f in ("config.toml", "environment.json", "summary.json", "timings.csv", "workload_results.csv", "model_metadata.json", "report.md"):
        assert (run / f).exists(), f
    s = json.loads((run / "summary.json").read_text())
    assert s["workloads_failed"] == 0 and len(s["workloads"]) == 4 and s["measured_iterations"] == 20
    for w in s["workloads"]:
        assert w["status"] == "OK" and 0 < w["median_ms"] < 1000 and w["min_ms"] <= w["median_ms"] <= w["p99_ms"] <= w["max_ms"] and len(w["input_checksum"]) == 64
    env = json.loads((run / "environment.json").read_text())
    assert env["queue"] == "compute" and env["timestamp_frequency_hz"] > 0 and env["diagnostic_outputs"] is False
    t = (run / "timings.csv").read_text().strip().splitlines()
    assert len(t) == 1 + 4 * 20


def test_benchmark_reports_failed_workload_and_nonzero_exit(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text('[benchmark]\nwarmup_iterations = 1\nmeasured_iterations = 3\n[[workloads]]\nname="good"\nmethod="nearest"\ninput_width=16\ninput_height=16\n'
                   '[[workloads]]\nname="bad"\nmethod="raisr"\nmodel="does_not_exist"\ninput_width=16\ninput_height=16\n')
    r = studio(["--benchmark", "--config", cfg, "--output-dir", tmp_path / "b"], check=False)
    assert r.returncode == 1
    s = json.loads(next((tmp_path / "b").iterdir()).joinpath("summary.json").read_text())
    assert [w["status"] for w in s["workloads"]] == ["OK", "FAILED"] and s["workloads_failed"] == 1


@pytest.mark.parametrize("text", ['[benchmark]\nx = 1.5\n[[workloads]]\nname="a"\n', '[benchmark]\n', '[device]\nqueue = "direct"\n[[workloads]]\nname="a"\nmethod="nearest"\ninput_width=8\ninput_height=8\n'])
def test_invalid_benchmark_config_exit_2(text, tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text(text)
    assert studio(["--benchmark", "--config", cfg, "--output-dir", tmp_path / "b"], check=False).returncode == 2
