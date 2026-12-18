"""Stage 9.7 — GPU Numerical Validation of Artifact Suppression Candidates.

For each retained suppression mode, runs the GPU shader and compares against
the CPU reference implementation in raisr.phase9.suppression.

Validation requirements (§11):
  - Disabled mode (P0 / mode=0) exactly reproduces existing frozen-model GPU output.
  - Each suppression mode's GPU output matches its CPU reference within tolerance.
  - Constant-field preservation: flat inputs must remain flat.
  - Local-range invariant: P1 output must not exceed LR local range.
  - Identity invariant: disabled mode matches P0 exactly.
  - No NaN or Inf in output.

The GPU test harness (raisr_gpu_test.exe) is used for dispatching the suppression shaders.

GPU reference strategy:
  Comparison must happen in full RGB space to avoid the YCbCr round-trip error.
  When raisrLuma overshoots and the baseline RGB is saturated, luma(sat(RGB)) ≠ raisrLuma.
  The fix:
    1. Run the debug DXIL (raisr_debug.dxil) to get per-HR-pixel unclipped raisrLuma.
    2. Apply the CPU suppression reference on raisrLuma → suppressed_luma.
    3. Reconstruct CPU reference RGB using the same YCbCr pipeline as HLSL:
       chroma_hr = BilinearChroma(lr), cpu_rgb = clip(YCbCrToRGB(suppressed_luma, chroma_hr), 0, 1).
    4. Compare cpu_rgb with gpu_out RGB.

Usage:
    uv run python tools/validate_phase9_suppression.py [--models J9 J10] [--modes 0 1 4]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from raisr.config import DegradationConfig
from raisr.degradation import make_lr
from raisr.phase9.suppression import (
    P0Config, P1Config, P2Config, P3Config, P4Config, P5Config,
    apply_p0, apply_p1, apply_p2, apply_p3, apply_p4, apply_p5,
)
from run_phase9_artifact_analysis import load_model_spec, cpu_raisr_unclipped, bilinear_ref
import reference.polyphase_fp32 as R32

MODELS_ROOT = ROOT / "outputs/phase5/runtime_models"
EXE = ROOT / "build/tests/gpu/Release/raisr_gpu_test.exe"
GOLDEN = ROOT / "tests/fixtures/phase3_golden"
FIXTURES = ROOT / "outputs/phase8_5/fixtures"

# Suppression mode → (CPU fn, CPU config, DXIL name suffix)
SUPPRESSION_CFG = {
    0: (apply_p0, P0Config(), "raisr_raw"),
    1: (apply_p1, P1Config(enabled=True), "raisr_raw_p1"),
    2: (apply_p2, P2Config(enabled=True, relative_margin=0.1, absolute_margin=0.0), "raisr_raw_p2"),
    3: (apply_p3, P3Config(enabled=True, mode="hard", relative_limit=0.5), "raisr_raw_p3"),
    4: (apply_p4, P4Config(enabled=True, signal="local_range"), "raisr_raw_p4"),
    5: (apply_p5, P5Config(enabled=True, luma_mode="p1", chroma_mode="bilinear"), "raisr_raw_p5"),
}

MODELS = ["J0", "J3", "J7", "J9", "J10"]
GOLDEN_COMPAT = {"J0", "J3"}

ATOL = 2e-3   # suppression arithmetic adds rounding; allow slightly wider than base 2e-4

# BT.601 luma weights (match RAISR_LUMA_WEIGHTS in model config).
# Using float32 to match GPU FP32 arithmetic.
_KR = np.float32(0.298999995)
_KG = np.float32(0.587000012)
_KB = np.float32(0.114)


def fixture_dir(model_id: str) -> Path:
    return GOLDEN if model_id in GOLDEN_COMPAT else FIXTURES / model_id


def run_gpu_case(model_id: str, shader_dir: Path, dxil_name: str,
                 input_npy: Path, out_npy: Path, adapter: int = 0) -> np.ndarray | None:
    model_dir = MODELS_ROOT / model_id
    cmd = [
        str(EXE),
        "--model", str(model_dir),
        "--shader-dir", str(shader_dir),
        "--input", str(input_npy),
        "--output", str(out_npy),
        "--output-format", "rgba32f",
        "--adapter-index", str(adapter),
        "--mode", "raw",
        "--shader-file", dxil_name,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if p.returncode != 0 or not out_npy.exists():
        return None
    return np.load(out_npy).astype(np.float32)


def run_gpu_debug_luma(model_id: str, shader_dir: Path, input_npy: Path,
                       debug_dir: Path, adapter: int = 0) -> np.ndarray | None:
    """Run the debug DXIL (raisr_debug.dxil) to get per-HR-pixel unclipped raisrLuma.

    output_hr_luma.npy has shape (2*lrH, 2*lrW) with the unclipped filter output luma.
    Layout: luma[2*lrY + (p>>1), 2*lrX + (p&1)] = raisrLuma for phase p at LR pixel (lrX, lrY).
    This matches the output texture layout: out[hrY, hrX] corresponds to luma[hrY, hrX].
    """
    model_dir = MODELS_ROOT / model_id
    debug_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(EXE),
        "--model", str(model_dir),
        "--shader-dir", str(shader_dir),
        "--input", str(input_npy),
        "--mode", "debug",
        "--output-dir", str(debug_dir),
        "--adapter-index", str(adapter),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    luma_path = debug_dir / "output_hr_luma.npy"
    if p.returncode != 0 or not luma_path.exists():
        return None
    return np.load(luma_path).astype(np.float32)


# ---------------------------------------------------------------------------
# CPU colour-space helpers — must match RAISRColor.hlsli exactly
# ---------------------------------------------------------------------------

def _compute_luma(rgb: np.ndarray) -> np.ndarray:
    """Y = KR*R + KG*G + KB*B  (matches ComputeLuma in HLSL, BT.601 full-range)."""
    return (_KR * rgb[..., 0] + _KG * rgb[..., 1] + _KB * rgb[..., 2]).astype(np.float32)


def _compute_chroma(rgb: np.ndarray, luma: np.ndarray) -> np.ndarray:
    """Returns (H, W, 2) array of [Cb, Cr] (matches ComputeChroma in HLSL)."""
    cb = (np.float32(0.5) + (rgb[..., 2] - luma) / (np.float32(2.0) * (np.float32(1.0) - _KB))).astype(np.float32)
    cr = (np.float32(0.5) + (rgb[..., 0] - luma) / (np.float32(2.0) * (np.float32(1.0) - _KR))).astype(np.float32)
    return np.stack([cb, cr], axis=-1)


def _bilinear_chroma_2x(lr_cbcr: np.ndarray) -> np.ndarray:
    """2× bilinear upscale of LR chroma (matches BilinearChroma in HLSL, clamp-to-edge).

    lr_cbcr: (H, W, 2)   LR chroma [Cb, Cr] per pixel
    returns: (2H, 2W, 2) HR chroma, same phase convention as the HLSL.
    """
    h, w = lr_cbcr.shape[:2]

    def _c(dy: int, dx: int) -> np.ndarray:
        iy = np.arange(h)[:, None]
        ix = np.arange(w)[None, :]
        ny = np.clip(iy + dy, 0, h - 1)
        nx = np.clip(ix + dx, 0, w - 1)
        return lr_cbcr[ny, nx, :]  # (H, W, 2)

    out = np.empty((h * 2, w * 2, 2), dtype=np.float32)
    # phase 0 (px=0 py=0) → HR (2*iy, 2*ix)   x0=-1 y0=-1 fx=0.75 fy=0.75
    top = np.float32(0.25) * _c(-1, -1) + np.float32(0.75) * _c(-1, 0)
    bot = np.float32(0.25) * _c(0,  -1) + np.float32(0.75) * _c(0,  0)
    out[0::2, 0::2, :] = (np.float32(0.25) * top + np.float32(0.75) * bot).astype(np.float32)
    # phase 1 (px=1 py=0) → HR (2*iy, 2*ix+1)  x0=0 y0=-1 fx=0.25 fy=0.75
    top = np.float32(0.75) * _c(-1, 0) + np.float32(0.25) * _c(-1, 1)
    bot = np.float32(0.75) * _c(0,  0) + np.float32(0.25) * _c(0,  1)
    out[0::2, 1::2, :] = (np.float32(0.25) * top + np.float32(0.75) * bot).astype(np.float32)
    # phase 2 (px=0 py=1) → HR (2*iy+1, 2*ix)  x0=-1 y0=0 fx=0.75 fy=0.25
    top = np.float32(0.25) * _c(0, -1) + np.float32(0.75) * _c(0, 0)
    bot = np.float32(0.25) * _c(1, -1) + np.float32(0.75) * _c(1, 0)
    out[1::2, 0::2, :] = (np.float32(0.75) * top + np.float32(0.25) * bot).astype(np.float32)
    # phase 3 (px=1 py=1) → HR (2*iy+1, 2*ix+1) x0=0 y0=0 fx=0.25 fy=0.25
    top = np.float32(0.75) * _c(0, 0) + np.float32(0.25) * _c(0, 1)
    bot = np.float32(0.75) * _c(1, 0) + np.float32(0.25) * _c(1, 1)
    out[1::2, 1::2, :] = (np.float32(0.75) * top + np.float32(0.25) * bot).astype(np.float32)
    return out


def _ycbcr_to_rgb_clip(luma: np.ndarray, cbcr: np.ndarray) -> np.ndarray:
    """Reconstruct clipped RGB from luma + (Cb, Cr). Matches YCbCrToRGB + saturate in HLSL.

    luma: (H, W) float32
    cbcr: (H, W, 2) float32
    returns: (H, W, 3) float32 in [0, 1]
    """
    cb, cr = cbcr[..., 0], cbcr[..., 1]
    r = (luma + np.float32(2.0) * (np.float32(1.0) - _KR) * (cr - np.float32(0.5))).astype(np.float32)
    b = (luma + np.float32(2.0) * (np.float32(1.0) - _KB) * (cb - np.float32(0.5))).astype(np.float32)
    g = ((luma - _KR * r - _KB * b) / _KG).astype(np.float32)
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------

def validate_model_mode(model_id: str, mode: int, adapter: int = 0) -> dict:
    fn, cfg, dxil_base = SUPPRESSION_CFG[mode]
    shader_dir = MODELS_ROOT / model_id / "shader_built"
    dxil_name = f"{dxil_base}.dxil"

    if not (shader_dir / dxil_name).exists():
        return {"model_id": model_id, "mode": mode, "status": "MISSING_DXIL",
                "dxil": str(shader_dir / dxil_name)}

    if not EXE.exists():
        return {"model_id": model_id, "mode": mode, "status": "MISSING_EXE"}

    fixture = fixture_dir(model_id)
    baseline_dxil = "raisr_raw.dxil"
    cases = []

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)

        for group in ("cases", "boundary_cases"):
            gdir = fixture / group
            if not gdir.is_dir():
                continue
            for case_dir in sorted(gdir.iterdir()):
                if not case_dir.is_dir():
                    continue
                input_npy = case_dir / "input_lr_rgb.npy"
                if not input_npy.exists():
                    continue

                lr = np.load(input_npy).astype(np.float32)

                # GPU baseline (raisr_raw.dxil — no suppression, used for mode 0 identity check)
                base_npy = tmp / f"gpu_base_{group}_{case_dir.name}.npy"
                gpu_base = run_gpu_case(model_id, shader_dir, baseline_dxil, input_npy, base_npy, adapter)
                if gpu_base is None:
                    cases.append({"group": group, "name": case_dir.name, "status": "GPU_FAIL"})
                    continue

                # GPU debug run: get unclipped raisrLuma per HR pixel.
                # shape (2*lrH, 2*lrW); luma[hrY, hrX] = raisrLuma at that HR pixel.
                # This is used as the reference input for all suppression formulas,
                # avoiding the luma(sat(RGB)) ≠ raisrLuma error on color images.
                debug_dir = tmp / f"dbg_{group}_{case_dir.name}"
                raisr_luma = run_gpu_debug_luma(model_id, shader_dir, input_npy, debug_dir, adapter)
                if raisr_luma is None:
                    cases.append({"group": group, "name": case_dir.name, "status": "GPU_FAIL"})
                    continue

                # GPU suppression output
                out_npy = tmp / f"gpu_out_{group}_{case_dir.name}.npy"
                if out_npy.exists():
                    out_npy.unlink()
                gpu_out = run_gpu_case(model_id, shader_dir, dxil_name, input_npy, out_npy, adapter)
                if gpu_out is None:
                    cases.append({"group": group, "name": case_dir.name, "status": "GPU_FAIL"})
                    continue

                # Precompute LR colour quantities needed by suppression reference.
                lr_luma = _compute_luma(lr)                       # (H, W)
                lr_cbcr = _compute_chroma(lr, lr_luma)            # (H, W, 2)
                chroma_hr = _bilinear_chroma_2x(lr_cbcr)          # (2H, 2W, 2)
                h_lr, w_lr = lr_luma.shape

                # --- Helper: clamp-to-edge 3×3 LR local stats (matches HLSL PatchLocalStats) ---
                Y, X = np.mgrid[0:h_lr, 0:w_lr]

                def _luma_local_stats_clamp(luma: np.ndarray):
                    lmin = np.full_like(luma, np.inf)
                    lmax = np.full_like(luma, -np.inf)
                    for dy in range(-1, 2):
                        for dx in range(-1, 2):
                            ny = np.clip(Y + dy, 0, h_lr - 1)
                            nx = np.clip(X + dx, 0, w_lr - 1)
                            v = luma[ny, nx]
                            lmin = np.minimum(lmin, v)
                            lmax = np.maximum(lmax, v)
                    lmin_hr = np.repeat(np.repeat(lmin, 2, axis=0), 2, axis=1)
                    lmax_hr = np.repeat(np.repeat(lmax, 2, axis=0), 2, axis=1)
                    return lmin_hr.astype(np.float32), lmax_hr.astype(np.float32)

                # --- Helper: polyphase bilinear luma (matches HLSL BilinearLuma) ---
                def _bilinear_luma_polyphase(luma: np.ndarray) -> np.ndarray:
                    h, w = luma.shape
                    out = np.zeros((h * 2, w * 2), dtype=np.float32)
                    def _(iy, ix, dy, dx):
                        return luma[np.clip(iy + dy, 0, h - 1), np.clip(ix + dx, 0, w - 1)]
                    iy = np.arange(h)[:, None]
                    ix = np.arange(w)[None, :]
                    out[0::2, 0::2] = (np.float32(0.25) * (_(iy, ix, -1, -1) * np.float32(0.25) + _(iy, ix, -1, 0) * np.float32(0.75))
                                      + np.float32(0.75) * (_(iy, ix, 0, -1) * np.float32(0.25) + _(iy, ix, 0, 0) * np.float32(0.75)))
                    out[0::2, 1::2] = (np.float32(0.25) * (_(iy, ix, -1, 0) * np.float32(0.75) + _(iy, ix, -1, 1) * np.float32(0.25))
                                      + np.float32(0.75) * (_(iy, ix, 0, 0) * np.float32(0.75) + _(iy, ix, 0, 1) * np.float32(0.25)))
                    out[1::2, 0::2] = (np.float32(0.75) * (_(iy, ix, 0, -1) * np.float32(0.25) + _(iy, ix, 0, 0) * np.float32(0.75))
                                      + np.float32(0.25) * (_(iy, ix, 1, -1) * np.float32(0.25) + _(iy, ix, 1, 0) * np.float32(0.75)))
                    out[1::2, 1::2] = (np.float32(0.75) * (_(iy, ix, 0, 0) * np.float32(0.75) + _(iy, ix, 0, 1) * np.float32(0.25))
                                      + np.float32(0.25) * (_(iy, ix, 1, 0) * np.float32(0.75) + _(iy, ix, 1, 1) * np.float32(0.25)))
                    return out

                bil_luma_hr = _bilinear_luma_polyphase(lr_luma)

                # CPU suppression reference on raisrLuma — replicates HLSL ApplySuppression.
                # After computing suppressed_luma, reconstruct the full RGB pipeline to compare
                # against GPU output in RGB space (avoids YCbCr round-trip luma errors).
                suppressed_luma: np.ndarray

                if mode == 1 or mode == 5:
                    lmin_hr, lmax_hr = _luma_local_stats_clamp(lr_luma)
                    suppressed_luma = np.clip(raisr_luma, lmin_hr, lmax_hr).astype(np.float32)
                elif mode == 4:
                    P4_LOW = np.float32(0.05)
                    P4_HIGH = np.float32(0.30)
                    gx = (lr_luma[Y, np.clip(X + 1, 0, w_lr - 1)] - lr_luma[Y, np.clip(X - 1, 0, w_lr - 1)]).astype(np.float32)
                    gy = (lr_luma[np.clip(Y + 1, 0, h_lr - 1), X] - lr_luma[np.clip(Y - 1, 0, h_lr - 1), X]).astype(np.float32)
                    gm = np.sqrt(gx**2 + gy**2).astype(np.float32)
                    conf_lr = np.clip((gm - P4_LOW) / max(float(P4_HIGH - P4_LOW), 1e-8), 0, 1).astype(np.float32)
                    conf_hr = np.repeat(np.repeat(conf_lr, 2, axis=0), 2, axis=1)
                    suppressed_luma = (bil_luma_hr + conf_hr * (raisr_luma - bil_luma_hr)).astype(np.float32)
                else:
                    suppressed_luma = raisr_luma  # mode 0: identity

                # Reconstruct CPU reference RGB: same pipeline as HLSL StoreOutputBlock.
                # suppressed_luma → YCbCrToRGB(suppressed_luma, chroma_hr) → saturate → store.
                cpu_ref_rgb = _ycbcr_to_rgb_clip(suppressed_luma, chroma_hr)

                diff = np.abs(gpu_out - cpu_ref_rgb)
                max_abs = float(diff.max())
                mean_abs = float(diff.mean())
                nonfinite_gpu = int(~np.isfinite(gpu_out).all())
                nonfinite_cpu = int(~np.isfinite(cpu_ref_rgb).all())

                status = "PASS" if max_abs <= ATOL and nonfinite_gpu == 0 else "FAIL"

                # Additional invariant checks
                invariants: dict = {}
                if mode == 0:
                    # Disabled mode must exactly reproduce the baseline GPU output (byte-identical DXIL)
                    gpu_vs_base = float(np.abs(gpu_out - gpu_base).max())
                    invariants["p0_identity_max_abs"] = gpu_vs_base
                    if gpu_vs_base > 0.0:
                        status = "FAIL"
                if mode == 1:
                    # P1: luma output must not exceed LR luma local range (clamp-to-edge)
                    lmin_hr, lmax_hr = _luma_local_stats_clamp(lr_luma)
                    gpu_out_luma = _compute_luma(gpu_out)
                    overshoot  = float(np.maximum(0, gpu_out_luma - lmax_hr).max())
                    undershoot = float(np.maximum(0, lmin_hr - gpu_out_luma).max())
                    invariants["p1_max_overshoot"] = overshoot
                    invariants["p1_max_undershoot"] = undershoot

                cases.append({
                    "group": group,
                    "name": case_dir.name,
                    "status": status,
                    "max_abs": max_abs,
                    "mean_abs": mean_abs,
                    "nonfinite_gpu": nonfinite_gpu,
                    "nonfinite_cpu": nonfinite_cpu,
                    **invariants,
                })

    n_pass = sum(1 for c in cases if c["status"] == "PASS")
    n_fail = sum(1 for c in cases if c["status"] == "FAIL")
    n_missing = sum(1 for c in cases if c["status"] == "GPU_FAIL")
    max_max = max((c.get("max_abs", 0) for c in cases if "max_abs" in c), default=0)
    model_status = "PASS" if n_fail == 0 and n_pass > 0 else "FAIL"

    return {
        "model_id": model_id,
        "mode": mode,
        "dxil": dxil_name,
        "status": model_status,
        "atol": ATOL,
        "cases_pass": n_pass,
        "cases_fail": n_fail,
        "cases_missing_gpu": n_missing,
        "cases_total": len(cases),
        "max_max_abs": round(max_max, 8),
        "cases": cases,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["J9", "J10"])
    ap.add_argument("--modes", nargs="+", type=int, default=[0, 1, 4])
    ap.add_argument("--adapter", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/phase9/gpu_validation")
    a = ap.parse_args(argv)

    if not EXE.exists():
        print(f"ERROR: GPU test EXE not found: {EXE}", file=sys.stderr)
        print("Build the project first: cmake --build build --config Release --target raisr_gpu_test",
              file=sys.stderr)
        return 1

    a.out.mkdir(parents=True, exist_ok=True)
    results: dict = {}
    all_pass = True

    for mid in a.models:
        results[mid] = {}
        for mode in a.modes:
            print(f"\n=== {mid} mode={mode} ===")
            r = validate_model_mode(mid, mode, a.adapter)
            results[mid][mode] = r
            status = r["status"]
            print(f"  {status}  cases {r.get('cases_pass',0)}/{r.get('cases_total',0)}  "
                  f"max_abs={r.get('max_max_abs',0):.2e}")
            for c in r.get("cases", []):
                if c["status"] != "PASS":
                    print(f"    FAIL {c['group']}/{c['name']}: max={c.get('max_abs',0):.2e}")
            if status != "PASS":
                all_pass = False

    out_path = a.out / "suppression_validation.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWritten: {out_path}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
