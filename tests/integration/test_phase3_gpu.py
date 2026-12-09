"""GPU functional tests (Direct3D 12). Need the built harness:  cmake --build build --config Release

Every test is SKIPPED (never silently passed) when the executable, the shaders or a hardware adapter are missing; a skip is NOT a GPU validation.
Set RAISR_GPU_EXE / RAISR_SHADER_DIR to override the default build locations, RAISR_GPU_ARGS (e.g. "--adapter-index 1") to pick an adapter.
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

EXE = Path(os.environ.get("RAISR_GPU_EXE", ROOT / "build/tests/gpu/Release/raisr_gpu_test.exe"))
SHADERS = Path(os.environ.get("RAISR_SHADER_DIR", ROOT / "build/shaders"))
EXTRA = shlex.split(os.environ.get("RAISR_GPU_ARGS", ""))
FIX = ROOT / "tests/fixtures/phase3_golden"
MODEL = FIX / "model"

pytestmark = pytest.mark.gpu
SKIP_CODES = {10: "SKIPPED_NO_GPU", 11: "SKIPPED_UNSUPPORTED_SHADER_MODEL", 12: "SKIPPED_MISSING_MODEL"}


def run(args, model=MODEL):
    if not EXE.exists() or not (SHADERS / "raisr_raw.dxil").exists():
        pytest.skip("NOT_EXECUTED: raisr_gpu_test.exe / shaders not built")
    r = subprocess.run([str(EXE), "--model", str(model), "--shader-dir", str(SHADERS), "--debug-layer", *EXTRA, *map(str, args)], capture_output=True, text=True)
    if r.returncode in SKIP_CODES:
        pytest.skip(SKIP_CODES[r.returncode] + ": " + r.stdout.strip())
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def gpu_debug(model, rgb, tmp_path, name="x"):
    inp = tmp_path / f"{name}.npy"
    np.save(inp, rgb.astype(np.float32))
    out = tmp_path / f"{name}_dbg"
    run(["--input", inp, "--mode", "debug", "--output-dir", out, "--output", tmp_path / f"{name}_out.npy"], model)
    return {k: np.load(out / f"{k}.npy") for k in ("raw_output_phases", "hash", "input_lr_luma", "output_hr_luma", "output_hr_rgb")}


LUMA_ATOL = 2.4e-7        # 2 ulp at 1.0 (spec tolerance for FP32 luma is atol 2e-6)


def luma(rgb):
    r = rgb.astype(np.float32)
    return np.float32(0.299) * r[..., 0] + np.float32(0.587) * r[..., 1] + np.float32(0.114) * r[..., 2]


def clamp_shift(a, dy, dx):
    h, w = a.shape
    return a[np.clip(np.arange(h) + dy, 0, h - 1)][:, np.clip(np.arange(w) + dx, 0, w - 1)]


@pytest.fixture(scope="module")
def diag_models(tmp_path_factory):
    d = tmp_path_factory.mktemp("diag")
    import make_diagnostic_models as M
    assert M.main(["--base", str(MODEL), "--output", str(d)]) == 0
    return d


@pytest.fixture(scope="module")
def image():
    return np.load(FIX / "cases/scene1/input_lr_rgb.npy")           # 31 x 45: partial thread groups in both axes


def test_adapter_and_environment():
    out = run(["--input", FIX / "cases/black/input_lr_rgb.npy", "--output", ROOT / "build" / "_probe_black.npy"])
    assert "adapter:" in out and "STATUS: PASS" in out


def test_center_tap_model_reproduces_centre_luma(diag_models, image, tmp_path):
    r = gpu_debug(diag_models / "center_tap", image, tmp_path)
    L = luma(image)
    for p in range(4):
        # DXC emits `fmul fast`/`fadd fast` for the luma, so the driver may contract/reassociate: agreement is within ~1 ulp, not bitwise
        assert np.abs(r["raw_output_phases"][..., p] - L).max() <= LUMA_ATOL


def test_phase_identification_model(diag_models, image, tmp_path):
    r = gpu_debug(diag_models / "phase_id", image, tmp_path)
    L = luma(image)
    for p in range(4):
        assert np.allclose(r["raw_output_phases"][..., p], np.float32((p + 1) * 0.1) * L, atol=1e-7)
    # interleaving: HR (2y+py, 2x+px) holds phase py*2+px
    hr = r["output_hr_luma"]
    for p in range(4):
        assert np.array_equal(hr[(p >> 1)::2, (p & 1)::2], r["raw_output_phases"][..., p])


def test_impulse_tap_model_checks_row_major_tap_order(diag_models, image, tmp_path):
    r = gpu_debug(diag_models / "impulse_tap", image, tmp_path)     # tap 7 = (ky=1, kx=2) -> offset (dy=-1, dx=0)
    expect = clamp_shift(luma(image), -1, 0)
    for p in range(4):
        assert np.abs(r["raw_output_phases"][..., p] - expect).max() <= LUMA_ATOL


def test_bilinear_model_equals_half_pixel_bilinear(diag_models, image, tmp_path):
    r = gpu_debug(diag_models / "bilinear", image, tmp_path)
    L = luma(image).astype(np.float64)
    h, w = L.shape
    for p in range(4):
        px, py = p & 1, p >> 1
        sx, sy = (px + 0.5) / 2 - 0.5, (py + 0.5) / 2 - 0.5
        x0, y0 = int(np.floor(sx)), int(np.floor(sy))
        fx, fy = sx - x0, sy - y0
        v = ((1 - fy) * ((1 - fx) * clamp_shift(L, y0, x0) + fx * clamp_shift(L, y0, x0 + 1))
             + fy * ((1 - fx) * clamp_shift(L, y0 + 1, x0) + fx * clamp_shift(L, y0 + 1, x0 + 1)))
        assert np.abs(r["raw_output_phases"][..., p] - v).max() < 2e-6


def test_hash_identification_model_checks_hash_to_row_mapping(diag_models, image, tmp_path):
    r = gpu_debug(diag_models / "hash_id", image, tmp_path)
    L = luma(image)
    expect = (r["hash"].astype(np.float32) + 1) / np.float32(100) * L
    for p in range(4):
        assert np.abs(r["raw_output_phases"][..., p] - expect).max() < 1e-6
    assert r["hash"].max() < 48


def test_constant_image_reconstruction_matches_model_dc_gain(tmp_path):
    """A flat image has a zero tensor -> flat policy -> hash 0. The trained model does NOT have exactly unit DC gain (the bilinear prior
    does not enforce it), so the expectation is v * sum(w[0, :, phase]) for each phase, not v."""
    v = 0.37
    img = np.full((13, 9, 3), v, np.float32)
    r = gpu_debug(MODEL, img, tmp_path)
    assert (r["hash"] == 0).all()
    w = np.fromfile(MODEL / "weights_fp32.bin", "<f4").reshape(48, 25, 4).astype(np.float64)
    out = r["output_hr_rgb"]
    assert np.all(np.isfinite(out))
    for p in range(4):
        expect = np.clip(v * w[0, :, p].sum(), 0, 1)
        assert np.abs(out[(p >> 1)::2, (p & 1)::2, :] - expect).max() < 2e-6


def test_repeated_dispatch_and_raw_vs_debug_identical():
    out = run(["--suite", FIX, "--output-dir", ROOT / "build" / "gpu_validation_pytest"])
    assert "37/37 executed cleanly" in out
    summary = json.loads((ROOT / "build" / "gpu_validation_pytest" / "suite_execution.json").read_text())
    assert summary["execution_status"] == "PASS" and summary["cases_failed"] == 0


def test_full_parity_against_golden_fixtures(tmp_path):
    import compare_gpu_reference as C
    gpu = ROOT / "build" / "gpu_validation_pytest"
    if not (gpu / "suite_execution.json").exists():
        pytest.skip("NOT_EXECUTED: suite output missing (test order)")
    for kind in ("tensor", "feature"):
        run(["--probe", kind, "--probe-input", FIX / "threshold_probes" / f"{kind}_probes_input.npy", "--output-dir", gpu / "probes"])
    rc = C.main(["--reference", str(FIX), "--gpu-output", str(gpu), "--output", str(tmp_path / "parity")])
    s = json.loads((tmp_path / "parity" / "summary.json").read_text())
    assert rc == 0, json.dumps(s["checks"], indent=1)


def test_incompatible_model_is_refused_by_the_gpu_harness(tmp_path):
    bad = tmp_path / "bad"
    bad.mkdir()
    meta = json.loads((MODEL / "metadata.json").read_text())
    meta["features"]["strength_thresholds"][0] *= 1.001           # different calibration than the compiled shader
    (bad / "metadata.json").write_text(json.dumps(meta))
    (bad / "weights_fp32.bin").write_bytes((MODEL / "weights_fp32.bin").read_bytes())
    if not EXE.exists():
        pytest.skip("NOT_EXECUTED: harness not built")
    r = subprocess.run([str(EXE), "--model", str(bad), "--shader-dir", str(SHADERS), "--input", str(FIX / "cases/black/input_lr_rgb.npy"),
                                    "--output", str(tmp_path / "o.npy"), *EXTRA], capture_output=True, text=True)
    if r.returncode in (10, 11):
        pytest.skip(SKIP_CODES[r.returncode])
    assert r.returncode == 12 and "incompatible" in r.stdout and not (tmp_path / "o.npy").exists()
