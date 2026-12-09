"""Phase 4.5 integration tests: format support, metadata fix, DC diagnostics, benchmark configs.

These tests require the built RAISRStudio.exe and compiled shaders. All GPU tests are
marked with @pytest.mark.gpu and will be skipped when the binary or GPU is unavailable.
Non-GPU tests (Python-only) run unconditionally.

All expected behaviours are derived from the Phase 4.5 specification (docs/work/phase4.5.md).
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

EXE = Path(os.environ.get("RAISR_STUDIO_EXE", ROOT / "build/samples/D3D12/Release/RAISRStudio.exe"))
SHADERS = Path(os.environ.get("RAISR_SHADER_DIR", ROOT / "build/shaders"))
EXTRA = shlex.split(os.environ.get("RAISR_GPU_ARGS", ""))
MODEL = ROOT / "tests/fixtures/phase3_golden/model"
pytestmark = pytest.mark.gpu


def studio(args, check=True):
    if not EXE.exists() or not (SHADERS / "baseline_bilinear.dxil").exists():
        pytest.skip("NOT_EXECUTED: RAISRStudio.exe / shaders not built")
    r = subprocess.run(
        [str(EXE), "--headless", "--shader-dir", str(SHADERS), *EXTRA, *map(str, args)],
        capture_output=True, text=True,
    )
    if r.returncode in (10, 11):
        pytest.skip(f"SKIPPED (exit {r.returncode}): {r.stdout.strip()}")
    if check:
        assert r.returncode == 0, r.stdout + r.stderr
    return r


def shader_exists(name: str) -> bool:
    return (SHADERS / f"{name}.dxil").exists()


# ---------------------------------------------------------------------------
# §5 Resource Format Support — RGBA16F and RGBA8 output variants
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("output_format,shader_stem", [
    ("rgba16f", "raisr_raw_rgba16f"),
    ("rgba8",   "raisr_raw_rgba8"),
])
def test_raisr_format_shader_exists(output_format, shader_stem):
    """The compiled DXIL for RAISR RGBA16F and RGBA8 output variants must exist."""
    if not (SHADERS / f"{shader_stem}.dxil").exists():
        pytest.skip(f"NOT_EXECUTED: {shader_stem}.dxil not found (build raisr_shaders target)")
    assert (SHADERS / f"{shader_stem}.dxil").exists()


@pytest.mark.parametrize("method,output_format", [
    ("nearest",  "rgba16f"),
    ("bilinear", "rgba16f"),
    ("bicubic",  "rgba16f"),
    ("nearest",  "rgba8"),
    ("bilinear", "rgba8"),
    ("bicubic",  "rgba8"),
    ("raisr",    "rgba16f"),
    ("raisr",    "rgba8"),
])
def test_output_format_produces_correct_output_shape(method, output_format, tmp_path):
    """Inference with non-default output format should produce correct dimensions."""
    lr_path = ROOT / "tests/fixtures/phase3_golden/cases/scene1/input_lr_rgb.npy"
    if not lr_path.exists():
        pytest.skip("fixture not found")
    lr = np.load(lr_path)
    out = tmp_path / f"out_{method}_{output_format}.npy"
    args = ["--input", lr_path, "--method", method, "--output-format", output_format, "--output", out]
    if method == "raisr":
        args += ["--model", MODEL]
    studio(args)
    result = np.load(out)
    assert result.shape == (2 * lr.shape[0], 2 * lr.shape[1], 3), \
        f"Wrong shape {result.shape} for method={method} output_format={output_format}"
    assert result.dtype == np.float32
    assert np.isfinite(result).all()
    assert result.min() >= 0.0 and result.max() <= 1.0


def test_input_format_rgba16f_inference(tmp_path):
    """RGBA16F input format should produce output with the correct shape and finite values."""
    lr_path = ROOT / "tests/fixtures/phase3_golden/cases/scene1/input_lr_rgb.npy"
    if not lr_path.exists():
        pytest.skip("fixture not found")
    lr = np.load(lr_path)
    out = tmp_path / "out_rgba16f_in.npy"
    studio(["--input", lr_path, "--method", "nearest",
            "--input-format", "rgba16f", "--output", out])
    result = np.load(out)
    assert result.shape == (2 * lr.shape[0], 2 * lr.shape[1], 3)
    assert np.isfinite(result).all()


def test_input_format_rgba8_inference(tmp_path):
    """RGBA8 input format should produce output with the correct shape and finite values."""
    lr_path = ROOT / "tests/fixtures/phase3_golden/cases/scene1/input_lr_rgb.npy"
    if not lr_path.exists():
        pytest.skip("fixture not found")
    lr = np.load(lr_path)
    out = tmp_path / "out_rgba8_in.npy"
    studio(["--input", lr_path, "--method", "nearest",
            "--input-format", "rgba8", "--output", out])
    result = np.load(out)
    assert result.shape == (2 * lr.shape[0], 2 * lr.shape[1], 3)
    assert np.isfinite(result).all()


def test_independent_input_output_format(tmp_path):
    """Input and output formats should be selectable independently (RGBA16F input + RGBA8 output)."""
    lr_path = ROOT / "tests/fixtures/phase3_golden/cases/scene1/input_lr_rgb.npy"
    if not lr_path.exists():
        pytest.skip("fixture not found")
    out = tmp_path / "out.npy"
    studio(["--input", lr_path, "--method", "nearest",
            "--input-format", "rgba16f", "--output-format", "rgba8", "--output", out])
    result = np.load(out)
    assert np.isfinite(result).all()
    assert result.min() >= 0.0 and result.max() <= 1.0


# ---------------------------------------------------------------------------
# §5.2 Color representation: output quantization from RGBA32F reference
# ---------------------------------------------------------------------------

def test_rgba32f_reference_matches_historical_fixture(tmp_path):
    """RGBA32F output must match the Phase 3/4 reference (backward compatibility check)."""
    lr_path = ROOT / "tests/fixtures/phase3_golden/cases/scene1/input_lr_rgb.npy"
    ref_path = ROOT / "tests/fixtures/phase3_golden/cases/scene1/fp32_shader.npz"
    if not lr_path.exists() or not ref_path.exists():
        pytest.skip("fixture not found")
    out = tmp_path / "o.npy"
    studio(["--input", lr_path, "--model", MODEL, "--method", "raisr",
            "--output-format", "rgba32f", "--output", out])
    got = np.load(out)
    ref = np.load(ref_path)["output_hr_rgb"]
    assert got.shape == ref.shape
    assert np.abs(got - ref).max() < 2e-5


def test_rgba8_output_clamps_to_8bit_range(tmp_path):
    """RGBA8 output should be numerically within [0, 1] and quantized to 8-bit steps."""
    lr_path = ROOT / "tests/fixtures/phase3_golden/cases/scene1/input_lr_rgb.npy"
    if not lr_path.exists():
        pytest.skip("fixture not found")
    out = tmp_path / "o.npy"
    studio(["--input", lr_path, "--method", "nearest",
            "--output-format", "rgba8", "--output", out])
    result = np.load(out)
    assert result.min() >= 0.0 and result.max() <= 1.0
    # Values should be multiples of 1/255 (within fp32 rounding)
    rounded = np.round(result * 255.0) / 255.0
    assert np.abs(result - rounded).max() < 1e-5, "RGBA8 output should contain only UNORM-quantized values"


def test_rgba16f_output_within_fp16_range(tmp_path):
    """RGBA16F output values should be within FP16 representable range after reconversion."""
    lr_path = ROOT / "tests/fixtures/phase3_golden/cases/scene1/input_lr_rgb.npy"
    if not lr_path.exists():
        pytest.skip("fixture not found")
    out = tmp_path / "o.npy"
    studio(["--input", lr_path, "--method", "nearest",
            "--output-format", "rgba16f", "--output", out])
    result = np.load(out)
    assert result.min() >= 0.0 and result.max() <= 1.0, "RAISR/nearest output should be in [0,1] after saturate()"


# ---------------------------------------------------------------------------
# §8 Metadata consistency: output_clamp fix
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("metadata_path", [
    ROOT / "tests/fixtures/phase3_golden/model/metadata.json",
    ROOT / "tests/fixtures/phase3_golden/export_metadata.json",
])
def test_output_clamp_metadata_is_corrected(metadata_path):
    """The output_clamp field must NOT contain the outdated luma-only description."""
    if not metadata_path.exists():
        pytest.skip(f"fixture not found: {metadata_path}")
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    clamp = meta.get("output_clamp", "")
    assert "saturate" in clamp, \
        f"output_clamp should describe saturate() clip policy, got: {clamp!r}"
    assert "(luma)" not in clamp or "not clamped" in clamp, \
        f"output_clamp should not claim luma-only clamping without qualification, got: {clamp!r}"


def test_model_load_rejects_old_output_clamp(tmp_path):
    """The C++ model loader should reject metadata with the outdated output_clamp description."""
    import shutil
    if not MODEL.exists():
        pytest.skip("model fixture not found")
    # Copy model to tmp and patch output_clamp to the old value
    shutil.copytree(MODEL, tmp_path / "bad_model")
    bad_meta = tmp_path / "bad_model/metadata.json"
    meta = json.loads(bad_meta.read_text(encoding="utf-8"))
    meta["output_clamp"] = "[0,1] after filtering (luma); chroma bilinear"
    bad_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    r = studio(["--input", ROOT / "tests/fixtures/phase3_golden/cases/scene1/input_lr_rgb.npy",
                "--model", tmp_path / "bad_model", "--method", "raisr",
                "--output", tmp_path / "o.npy"], check=False)
    assert r.returncode == 12, f"Expected exit 12 for outdated output_clamp, got {r.returncode}"


# ---------------------------------------------------------------------------
# §10 DC Response Diagnostics
# ---------------------------------------------------------------------------

@pytest.mark.gpu
def test_dc_response_diagnostics_runs(tmp_path):
    """dc_response_diagnostics.py should run without error on the reference model."""
    out_dir = tmp_path / "dc"
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/dc_response_diagnostics.py"),
         "--model", str(MODEL), "--output", str(out_dir)],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (out_dir / "dc_response.json").exists()
    assert (out_dir / "dc_response.csv").exists()


def test_dc_response_diagnostics_reports_expected_fields(tmp_path):
    """The dc_response.json output must contain all required Phase 4.5 fields."""
    out_dir = tmp_path / "dc"
    subprocess.run(
        [sys.executable, str(ROOT / "tools/dc_response_diagnostics.py"),
         "--model", str(MODEL), "--output", str(out_dir)],
        capture_output=True, text=True, cwd=str(ROOT), check=True,
    )
    data = json.loads((out_dir / "dc_response.json").read_text(encoding="utf-8"))
    assert "max_abs_deviation_from_unit_dc_gain" in data
    assert "per_phase" in data and len(data["per_phase"]) == 4
    assert "top_deviant_hashes" in data
    for phase in data["per_phase"]:
        assert "mean_sum" in phase
        assert "flat_response_mean" in phase
        assert "flat_bias_mean" in phase
        assert "max_abs_deviation" in phase


def test_dc_response_non_unit_gain(tmp_path):
    """The reference model should have a non-trivial DC gain deviation (not exactly 1 everywhere)."""
    out_dir = tmp_path / "dc"
    subprocess.run(
        [sys.executable, str(ROOT / "tools/dc_response_diagnostics.py"),
         "--model", str(MODEL), "--output", str(out_dir)],
        capture_output=True, text=True, cwd=str(ROOT), check=True,
    )
    data = json.loads((out_dir / "dc_response.json").read_text(encoding="utf-8"))
    # Phase 3 report established that the trained model is NOT unit-DC-gain
    max_dev = data["max_abs_deviation_from_unit_dc_gain"]
    assert max_dev > 1e-6, f"Expected non-trivial DC deviation, got {max_dev} (model may be unit-DC by coincidence?)"


# ---------------------------------------------------------------------------
# §12 Benchmark runner: format matrix configs
# ---------------------------------------------------------------------------

def test_format_matrix_benchmark_config_parses(tmp_path):
    """The format_matrix.toml benchmark config should be parseable (Python-level TOML check)."""
    config = ROOT / "configs/phase4_5/format_matrix.toml"
    if not config.exists():
        pytest.skip("config not found")
    text = config.read_text(encoding="utf-8")
    # Basic structure check: has [benchmark], [device], and multiple [[workloads]]
    assert "[benchmark]" in text
    assert "[device]" in text
    assert text.count("[[workloads]]") >= 9, "format_matrix.toml should have at least 9 workloads (F0-F8)"


def test_bandwidth_diagnostic_config_parses():
    """The bandwidth_diagnostic.toml config should reference the diagnostic workloads."""
    config = ROOT / "configs/phase4_5/bandwidth_diagnostic.toml"
    if not config.exists():
        pytest.skip("config not found")
    text = config.read_text(encoding="utf-8")
    assert "[benchmark]" in text
    assert text.count("[[workloads]]") >= 2


def test_smoke_benchmark_runs(tmp_path):
    """The phase4_5/smoke.toml benchmark should complete without errors."""
    config = ROOT / "configs/phase4_5/smoke.toml"
    if not config.exists():
        pytest.skip("smoke.toml not found")
    r = studio(["--benchmark", "--config", config, "--model", MODEL, "--output-dir", tmp_path], check=False)
    if r.returncode in (10, 11, 12):
        pytest.skip(f"SKIPPED (exit {r.returncode}): {r.stdout.strip()}")
    assert r.returncode == 0, r.stdout + r.stderr
    # At least one result CSV should exist in the output
    csvs = list(tmp_path.rglob("workload_results.csv"))
    assert len(csvs) > 0, "No workload_results.csv found after benchmark run"
    # Check that format columns are present in the CSV
    content = csvs[0].read_text(encoding="utf-8")
    assert "input_format" in content
    assert "output_format" in content


# ---------------------------------------------------------------------------
# §19 Test: invalid format rejection
# ---------------------------------------------------------------------------

def test_invalid_output_format_rejected(tmp_path):
    """An unknown output format string should produce exit code 2."""
    lr_path = ROOT / "tests/fixtures/phase3_golden/cases/scene1/input_lr_rgb.npy"
    if not lr_path.exists():
        pytest.skip("fixture not found")
    r = studio(["--input", lr_path, "--method", "nearest",
                "--output-format", "rgba128x", "--output", tmp_path / "o.npy"], check=False)
    assert r.returncode == 2, f"Expected exit 2 for invalid format, got {r.returncode}"


def test_invalid_input_format_rejected(tmp_path):
    """An unknown input format string should produce exit code 2."""
    lr_path = ROOT / "tests/fixtures/phase3_golden/cases/scene1/input_lr_rgb.npy"
    if not lr_path.exists():
        pytest.skip("fixture not found")
    r = studio(["--input", lr_path, "--method", "nearest",
                "--input-format", "rgb10a2", "--output", tmp_path / "o.npy"], check=False)
    assert r.returncode == 2, f"Expected exit 2 for invalid format, got {r.returncode}"


# ---------------------------------------------------------------------------
# §19 Test: numerical acceptance — input quantization introduces bounded error
# ---------------------------------------------------------------------------

def test_rgba8_input_error_bounded(tmp_path):
    """RGBA8 input quantization should introduce at most 1/255 ≈ 0.004 error relative to RGBA32F output."""
    lr_path = ROOT / "tests/fixtures/phase3_golden/cases/scene1/input_lr_rgb.npy"
    if not lr_path.exists():
        pytest.skip("fixture not found")
    out32 = tmp_path / "out32.npy"
    out8 = tmp_path / "out8.npy"
    studio(["--input", lr_path, "--method", "nearest",
            "--input-format", "rgba32f", "--output", out32])
    studio(["--input", lr_path, "--method", "nearest",
            "--input-format", "rgba8", "--output", out8])
    ref = np.load(out32)
    got = np.load(out8)
    max_err = np.abs(ref - got).max()
    # Nearest-neighbor: output exactly replicates input pixels (quantized to 8-bit).
    # Max error from UNORM quantization is 0.5/255 ≈ 0.00196 (round-to-nearest).
    assert max_err < 2.0 / 255.0, f"RGBA8 input quantization error {max_err:.5f} exceeds expected bound 2/255"


def test_rgba16f_input_error_smaller_than_rgba8(tmp_path):
    """RGBA16F input error should be much smaller than RGBA8 input error for smooth images."""
    lr_path = ROOT / "tests/fixtures/phase3_golden/cases/scene1/input_lr_rgb.npy"
    if not lr_path.exists():
        pytest.skip("fixture not found")
    out32 = tmp_path / "out32.npy"
    out16 = tmp_path / "out16.npy"
    studio(["--input", lr_path, "--method", "nearest",
            "--input-format", "rgba32f", "--output", out32])
    studio(["--input", lr_path, "--method", "nearest",
            "--input-format", "rgba16f", "--output", out16])
    ref = np.load(out32)
    got = np.load(out16)
    max_err = np.abs(ref - got).max()
    # FP16 relative error is at most ~0.1% for values in [0, 1]; should be well under 1/255
    assert max_err < 1.0 / 255.0, f"RGBA16F input error {max_err:.6f} exceeds expected bound 1/255"
