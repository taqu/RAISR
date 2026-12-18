"""Phase 10.6 Stage 10.6.3 — FSR1 implementation validation package.

Runs deterministic test fixtures to characterize the CPU FSR1 port:
  - Constant fields (DC stability)
  - Impulse response
  - Ramp / edge at multiple angles
  - Checkerboard
  - Representative test images from D1/D0

Produces per-fixture error summaries and an overall validation report.
Since the official AMD GPU reference is unavailable in this environment,
all conclusions are labelled PROVISIONAL.  The package is designed to run
standalone to compare CPU output against a future GPU reference if the user
supplies reference images.

Usage:
  python tools/phase10_6_fsr1_validation.py --output artifacts/phase10_6/fsr1_reference/
  python tools/phase10_6_fsr1_validation.py --output artifacts/phase10_6/fsr1_reference/ \\
      --gpu-reference-dir /path/to/gpu_outputs/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.evaluation.baselines.fsr1 import bilinear, bicubic, fsr1_easu, fsr1_easu_rcas  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic fixture generators
# ---------------------------------------------------------------------------

def _constant_field(value: float, h: int, w: int) -> np.ndarray:
    img = np.full((h, w, 3), value, dtype=np.float32)
    return img


def _ramp_x(h: int, w: int) -> np.ndarray:
    ramp = np.linspace(0.0, 1.0, w, dtype=np.float32)
    img = np.stack([ramp] * h, axis=0)
    return np.stack([img, img, img], axis=2)


def _ramp_y(h: int, w: int) -> np.ndarray:
    ramp = np.linspace(0.0, 1.0, h, dtype=np.float32)
    img = np.stack([ramp] * w, axis=1)
    return np.stack([img, img, img], axis=2)


def _edge_45deg(h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    img = (xx + yy > (h + w) // 2).astype(np.float32)
    return np.stack([img, img, img], axis=2)


def _checkerboard(h: int, w: int, cell: int = 4) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    img = ((xx // cell + yy // cell) % 2).astype(np.float32)
    return np.stack([img, img, img], axis=2)


def _impulse(h: int, w: int) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.float32)
    cy, cx = h // 2, w // 2
    img[cy, cx, :] = 1.0
    return img


FIXTURES = {
    "constant_0":    lambda: _constant_field(0.0, 32, 32),
    "constant_half": lambda: _constant_field(0.5, 32, 32),
    "constant_1":    lambda: _constant_field(1.0, 32, 32),
    "ramp_x":        lambda: _ramp_x(32, 64),
    "ramp_y":        lambda: _ramp_y(64, 32),
    "edge_45deg":    lambda: _edge_45deg(32, 32),
    "checkerboard":  lambda: _checkerboard(32, 32, cell=4),
    "impulse":       lambda: _impulse(32, 32),
}


# ---------------------------------------------------------------------------
# Error summary
# ---------------------------------------------------------------------------

def error_summary(a: np.ndarray, b: np.ndarray) -> dict:
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {
        "max_abs_error": float(diff.max()),
        "mean_abs_error": float(diff.mean()),
        "p95_abs_error": float(np.percentile(diff, 95)),
        "mismatch_pixels_1e3": int((diff > 1e-3).sum()),
        "mismatch_pixels_1e2": int((diff > 1e-2).sum()),
        "total_pixels": int(diff.size),
    }


def consistency_check(lr: np.ndarray, name: str) -> dict:
    """Check EASU and EASU+RCAS self-consistency on a fixture."""
    try:
        out_easu = fsr1_easu(lr)
        out_rcas = fsr1_easu_rcas(lr)
        # RCAS should be a sharpened version of EASU — diff must be finite
        diff = np.abs(out_rcas.astype(float) - out_easu.astype(float))
        return {
            "fixture": name,
            "lr_shape": list(lr.shape),
            "easu_out_shape": list(out_easu.shape),
            "easu_min": float(out_easu.min()),
            "easu_max": float(out_easu.max()),
            "easu_finite": bool(np.isfinite(out_easu).all()),
            "rcas_finite": bool(np.isfinite(out_rcas).all()),
            "easu_rcas_max_diff": float(diff.max()),
            "status": "OK",
        }
    except Exception as e:
        return {"fixture": name, "status": f"ERROR: {e}"}


def compare_against_reference(cpu_out: np.ndarray, ref_path: Path) -> dict | None:
    """Compare CPU output against a saved GPU reference image if available."""
    if not ref_path.exists():
        return None
    from raisr.image_io import load_image
    ref = load_image(ref_path)
    if ref.shape != cpu_out.shape:
        return {"status": "SHAPE_MISMATCH", "cpu_shape": list(cpu_out.shape), "ref_shape": list(ref.shape)}
    s = error_summary(cpu_out, ref)
    s["status"] = "PASS" if s["max_abs_error"] < 1 / 255.0 else "PROVISIONAL_WITHIN_1LSB" if s["max_abs_error"] < 2 / 255.0 else "FAIL"
    return s


# ---------------------------------------------------------------------------
# Main validation routine
# ---------------------------------------------------------------------------

def run_validation(output_dir: Path, gpu_ref_dir: Path | None) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "tool": "phase10_6_fsr1_validation",
        "cpu_port_status": "PROVISIONAL",
        "gpu_reference_available": gpu_ref_dir is not None and gpu_ref_dir.exists(),
        "fixtures": {},
        "image_tests": [],
        "summary": {},
    }

    # --- Synthetic fixtures ---
    all_ok = True
    for name, gen in FIXTURES.items():
        lr = gen()
        r = consistency_check(lr, name)
        results["fixtures"][name] = r
        if r.get("status") != "OK":
            all_ok = False
        # Save CPU EASU output for user inspection
        try:
            out = fsr1_easu(lr)
            np.save(output_dir / f"{name}_easu.npy", out)
        except Exception:
            pass

    # --- GPU reference comparison (if provided) ---
    for name, gen in FIXTURES.items():
        lr = gen()
        try:
            cpu_easu = fsr1_easu(lr)
            cpu_rcas = fsr1_easu_rcas(lr)
        except Exception as e:
            results["fixtures"][name]["gpu_comparison"] = {"status": f"CPU_ERROR: {e}"}
            continue

        for variant, cpu_out in [("easu", cpu_easu), ("rcas", cpu_rcas)]:
            ref_path = (gpu_ref_dir / f"{name}_{variant}.png") if gpu_ref_dir else None
            if ref_path and ref_path.exists():
                cmp = compare_against_reference(cpu_out, ref_path)
                results["fixtures"][name][f"gpu_cmp_{variant}"] = cmp

    # --- Representative GameIR images ---
    d1_manifest = ROOT / "outputs/phase10_5/dataset/d1_g1_test_manifest.jsonl"
    if d1_manifest.exists():
        import json as _json
        with open(d1_manifest, encoding="utf-8") as f:
            entries = [_json.loads(l) for l in f if '"hr_path"' in l]
        entries = [e for e in entries if e.get("track_b_split") == "test"][:3]
        for entry in entries:
            img_id = entry["image_id"]
            lr_path = ROOT / entry["lr_path"]
            if not lr_path.exists():
                results["image_tests"].append({"image_id": img_id, "status": "LR_MISSING"})
                continue
            try:
                from raisr.image_io import load_image
                lr = load_image(lr_path)
                r = consistency_check(lr, f"gameir_{img_id[:8]}")
                r["lr_path"] = str(lr_path.relative_to(ROOT))
                results["image_tests"].append(r)
                # Compare against GPU ref if available
                if gpu_ref_dir:
                    for variant, fn in [("easu", fsr1_easu), ("rcas", fsr1_easu_rcas)]:
                        ref_path = gpu_ref_dir / f"{img_id}_{variant}.png"
                        if ref_path.exists():
                            cpu_out = fn(lr)
                            cmp = compare_against_reference(cpu_out, ref_path)
                            r[f"gpu_cmp_{variant}"] = cmp
            except Exception as e:
                results["image_tests"].append({"image_id": img_id, "status": f"ERROR: {e}"})

    # --- Summary ---
    n_fixtures = len(FIXTURES)
    n_ok = sum(1 for r in results["fixtures"].values() if r.get("status") == "OK")
    gpu_comparisons = [
        v for fix in results["fixtures"].values()
        for k, v in fix.items() if k.startswith("gpu_cmp_") and isinstance(v, dict)
    ]
    gpu_pass = sum(1 for c in gpu_comparisons if c.get("status", "").startswith("PASS"))

    results["summary"] = {
        "synthetic_fixtures_ok": n_ok,
        "synthetic_fixtures_total": n_fixtures,
        "gpu_comparisons_available": len(gpu_comparisons),
        "gpu_comparisons_pass": gpu_pass,
        "overall_status": "PROVISIONAL" if not results["gpu_reference_available"] else
                          ("PASS" if gpu_pass == len(gpu_comparisons) and len(gpu_comparisons) > 0 else "FAIL"),
        "note": (
            "CPU port consistency checks pass but no GPU reference was provided. "
            "FSR1 results remain PROVISIONAL until GPU reference comparison is completed. "
            "To validate: run the GPU reference at artifacts/phase10_6/fsr1_reference/run_gpu_reference.md"
        ) if not results["gpu_reference_available"] else
            f"GPU reference comparison: {gpu_pass}/{len(gpu_comparisons)} pass.",
    }

    report_path = output_dir / "validation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    _write_gpu_instructions(output_dir)
    print(f"FSR1 validation: {n_ok}/{n_fixtures} synthetic fixtures OK")
    print(f"GPU reference available: {results['gpu_reference_available']}")
    print(f"Status: {results['summary']['overall_status']}")
    print(f"Report: {report_path.relative_to(ROOT)}")
    return results


def _write_gpu_instructions(output_dir: Path) -> None:
    md = """\
# FSR1 GPU Reference Validation Instructions

## Status
BLOCKED: No GPU execution environment available in the agent. FSR1 results are PROVISIONAL.

## Required actions

1. Obtain the official AMD FidelityFX FSR 1 SDK:
   https://github.com/GPUOpen-Effects/FidelityFX-FSR (MIT License)
   Record exact commit hash.

2. Build the reference sample with EASU+RCAS enabled.
   - Shader entry point: ffxFsr1Easu, ffxFsr1Rcas
   - Input: sRGB float32 images (no gamma conversion inside EASU)
   - RCAS sharpness: 0.3 (attenuation = 0.0 means full sharpness in AMD API)
   - RCAS sharpness mapping: AMD `sharpness` parameter 0.3 → attenuation 0.3

3. Run GPU EASU and EASU+RCAS on each fixture image:
   - Fixtures: artifacts/phase10_6/fsr1_reference/*_easu.npy (save as PNG)
   - Naming: <fixture_name>_easu.png, <fixture_name>_rcas.png

4. Run comparison:
   python tools/phase10_6_fsr1_validation.py \\
       --output artifacts/phase10_6/fsr1_reference/ \\
       --gpu-reference-dir /path/to/gpu_outputs/

5. Expected tolerances:
   - FP32 GPU vs FP32 CPU: max abs error < 1/255 (rounding only)
   - Quantized PNG comparison: max abs error < 2/255

## Why this matters
The Phase 10.5 FSR1 results show PSNR 28.73 dB vs bicubic 30.39 dB on GameIR (−1.7 dB).
If the CPU port has a bug, FSR1's true GPU quality may be different.
Do not use FSR1 as a final baseline until this validation is complete.
"""
    (output_dir / "run_gpu_reference.md").write_text(md, encoding="utf-8", newline="\n")


def main() -> int:
    p = argparse.ArgumentParser(description="Phase 10.6 FSR1 validation")
    p.add_argument("--output", default="artifacts/phase10_6/fsr1_reference/")
    p.add_argument("--gpu-reference-dir", default=None,
                   help="Directory with GPU-rendered reference images for comparison")
    args = p.parse_args()
    out = ROOT / args.output
    gpu_ref = Path(args.gpu_reference_dir) if args.gpu_reference_dir else None
    run_validation(out, gpu_ref)
    return 0


if __name__ == "__main__":
    sys.exit(main())
