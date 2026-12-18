"""Stage 9.6 — Texture Format Capability and Quality Evaluation.

Checks D3D12 format capabilities and measures quality degradation from
compact output formats (RGBA16F, RGBA8) vs the RGBA32F reference.

Validation requirements:
  - Format capability query via GPU test EXE --query-formats
  - Per-format PSNR/SSIM vs RGBA32F reference on the synthetic suite
  - Quantization analysis: identifies quantization-sensitive content
  - Saturation analysis: identifies images where values exceed format range

Outputs:
    outputs/phase9/formats/
        format_capabilities.json
        format_validation.json
        format_quality.csv
        quantization_analysis.json
        saturation_analysis.csv

Usage:
    uv run python tools/validate_phase9_formats.py [--models J9] [--adapter-index 0]
"""
from __future__ import annotations

import argparse
import csv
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
from raisr.metrics import evaluate_pair
from raisr.phase9.synthetic import generate_phase9_suite, _categorize
from run_phase9_artifact_analysis import load_model_spec, cpu_raisr_unclipped, bilinear_ref

MODELS_ROOT = ROOT / "outputs/phase5/runtime_models"
EXE = ROOT / "build/tests/gpu/Release/raisr_gpu_test.exe"

# Output format variants: (name, cli_format, dxil_name)
FORMAT_VARIANTS = [
    ("rgba32f",        "rgba32f",       "raisr_raw.dxil"),
    ("rgba16f",        "rgba16f",       "raisr_raw_rgba16f.dxil"),
    ("rgba8",          "rgba8",         "raisr_raw_rgba8.dxil"),
    ("r10g10b10a2",    "r10g10b10a2",   "raisr_raw_r10g10b10a2.dxil"),
]

SCALE = 2


def query_format_capabilities(adapter: int) -> dict:
    """Query D3D12 texture format capabilities via --query-format-support."""
    cmd = [str(EXE), "--query-format-support", "--adapter-index", str(adapter)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if p.returncode == 0:
        try:
            return json.loads(p.stdout)
        except json.JSONDecodeError:
            pass
    return {"query_status": "FAILED", "note": f"--query-format-support failed (exit {p.returncode})"}


def run_gpu_format(model_dir: Path, shader_dir: Path, dxil_name: str, out_fmt: str,
                   input_npy: Path, json_out: Path, adapter: int) -> np.ndarray | None:
    cmd = [
        str(EXE),
        "--model", str(model_dir),
        "--shader-dir", str(shader_dir),
        "--input", str(input_npy),
        "--output-format", out_fmt,
        "--adapter-index", str(adapter),
        "--mode", "raw", "--weights", "fp32",
        "--shader-file", dxil_name,
        "--json", str(json_out),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if p.returncode != 0 or not json_out.exists():
        return None
    info = json.loads(json_out.read_text(encoding="utf-8"))
    npy_path = Path(info.get("output_npy", ""))
    if not npy_path.exists():
        return None
    return np.load(npy_path).astype(np.float32)


def _quantize_fp16(arr: np.ndarray) -> np.ndarray:
    return arr.astype(np.float16).astype(np.float32)


def _quantize_uint8(arr: np.ndarray) -> np.ndarray:
    return (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8).astype(np.float32) / 255.0


def _quantize_r10g10b10a2(arr: np.ndarray) -> np.ndarray:
    """Simulate R10G10B10A2_UNORM quantization: 10 bits per RGB channel, saturate to [0,1]."""
    c = np.clip(arr[..., :3], 0.0, 1.0)
    q = (c * 1023.0 + 0.5).astype(np.uint32) & 0x3FF
    return (q.astype(np.float32) / 1023.0)


def cpu_format_simulation(hr_fp32: np.ndarray, fmt: str) -> np.ndarray:
    """Simulate format quantization in CPU (for cases where GPU run fails)."""
    if fmt == "rgba32f":
        return hr_fp32
    if fmt == "rgba16f":
        return _quantize_fp16(hr_fp32)
    if fmt == "rgba8":
        return _quantize_uint8(hr_fp32)
    if fmt == "r10g10b10a2":
        return _quantize_r10g10b10a2(hr_fp32)
    return hr_fp32


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/phase9/formats")
    ap.add_argument("--models", nargs="+", default=["J9", "J0"])
    ap.add_argument("--hr-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--adapter-index", type=int, default=0)
    ap.add_argument("--cpu-simulation-only", action="store_true",
                    help="Skip GPU runs; use CPU quantization simulation only")
    a = ap.parse_args(argv)

    a.out.mkdir(parents=True, exist_ok=True)

    if not EXE.exists():
        print(f"WARNING: EXE not found at {EXE}, falling back to CPU simulation", file=sys.stderr)
        a.cpu_simulation_only = True

    # Stage 9.6.1: Format capabilities
    print("Querying format capabilities...")
    if a.cpu_simulation_only:
        caps = {
            "query_status": "CPU_SIMULATION_ONLY",
            "rgba32f": {"uav_typed_store": True},
            "rgba16f": {"uav_typed_store": True},
            "rgba8": {"uav_typed_store": True},
            "r10g10b10a2_unorm": {"uav_typed_store": True},
        }
    else:
        caps = query_format_capabilities(a.adapter_index)
    (a.out / "format_capabilities.json").write_text(json.dumps(caps, indent=2), encoding="utf-8")
    print(f"Written: format_capabilities.json")

    # Stage 9.6.2: Format quality evaluation
    print(f"\nGenerating synthetic suite {a.hr_size}×{a.hr_size}...")
    hr_suite = generate_phase9_suite(a.hr_size, a.hr_size, seed=a.seed)
    deg_cfg = DegradationConfig(method="bicubic", antialias=True)
    lr_suite = {name: make_lr(hr, SCALE, deg_cfg) for name, hr in hr_suite.items()}
    print(f"  {len(lr_suite)} images")

    all_rows: list[dict] = []
    validation: dict = {}
    quant_analysis: dict = {}

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        for mid in a.models:
            weights, spec = load_model_spec(mid)
            model_dir = MODELS_ROOT / mid
            shader_dir = model_dir / "shader_built"
            validation[mid] = {}
            quant_analysis[mid] = {}
            print(f"\n=== {mid} ===")

            for img_name, lr_img in lr_suite.items():
                hr_ref = hr_suite[img_name]
                raisr_unclipped = cpu_raisr_unclipped(lr_img, weights, spec)
                hr_fp32 = np.clip(raisr_unclipped, 0.0, 1.0).astype(np.float32)
                hr_ref_clipped = np.clip(hr_ref, 0.0, 1.0).astype(np.float32)

                input_npy = tmp / f"input_{mid}_{img_name}.npy"
                np.save(input_npy, lr_img)
                json_out = tmp / "fmt.json"

                for fmt_name, cli_fmt, dxil_name in FORMAT_VARIANTS:
                    # Try GPU run first; fall back to CPU simulation
                    if not a.cpu_simulation_only and (shader_dir / dxil_name).exists():
                        if json_out.exists():
                            json_out.unlink()
                        hr_cand = run_gpu_format(model_dir, shader_dir, dxil_name, cli_fmt,
                                                  input_npy, json_out, a.adapter_index)
                        source = "gpu"
                    else:
                        hr_cand = None
                        source = "cpu_sim"

                    if hr_cand is None:
                        hr_cand = cpu_format_simulation(hr_fp32, cli_fmt)
                        source = "cpu_sim"

                    # Quality vs ground truth
                    m_gt = evaluate_pair(hr_ref_clipped, hr_cand, border=4)
                    # Quality vs fp32 reference (quantization error only)
                    m_fp32 = evaluate_pair(hr_fp32, hr_cand, border=4)

                    # Saturation check
                    has_saturated = bool((raisr_unclipped > 1.0).any() or (raisr_unclipped < 0.0).any())

                    all_rows.append({
                        "model_id": mid,
                        "image": img_name,
                        "category": _categorize(img_name),
                        "format": fmt_name,
                        "source": source,
                        "psnr_vs_gt": round(m_gt["luma_full"]["psnr"], 4)
                            if np.isfinite(m_gt["luma_full"]["psnr"]) else None,
                        "ssim_vs_gt": round(m_gt["luma_full"]["ssim"], 6),
                        "psnr_vs_fp32": round(m_fp32["luma_full"]["psnr"], 4)
                            if np.isfinite(m_fp32["luma_full"]["psnr"]) else None,
                        "ssim_vs_fp32": round(m_fp32["luma_full"]["ssim"], 6),
                        "max_abs_vs_fp32": round(float(np.abs(hr_cand - hr_fp32).max()), 8),
                        "has_saturation": has_saturated,
                    })

            # Summarize per format
            for fmt_name, _, _ in FORMAT_VARIANTS:
                frows = [r for r in all_rows if r["model_id"] == mid and r["format"] == fmt_name]
                psnr_vals = [r["psnr_vs_fp32"] for r in frows if r["psnr_vs_fp32"] is not None]
                validation[mid][fmt_name] = {
                    "n": len(frows),
                    "psnr_vs_fp32_mean": round(float(np.mean(psnr_vals)), 4) if psnr_vals else None,
                    "psnr_vs_fp32_min": round(float(np.min(psnr_vals)), 4) if psnr_vals else None,
                    "source": frows[0]["source"] if frows else "none",
                }
                print(f"  {mid}/{fmt_name}: PSNR_vs_fp32 mean={validation[mid][fmt_name]['psnr_vs_fp32_mean']}dB")

            # Quantization analysis
            quant_analysis[mid] = {
                "formats_evaluated": [f[0] for f in FORMAT_VARIANTS],
                "note": (
                    "RGBA8 is a lossy UNORM format. For LDR content, PSNR vs FP32 "
                    "reflects quantization noise only. For HDR content, RGBA8 clips values. "
                    "RGBA16F has minimal quantization loss for the [0,1] range."
                ),
                "rgba8_min_psnr_vs_fp32": validation[mid].get("rgba8", {}).get("psnr_vs_fp32_min"),
                "rgba16f_min_psnr_vs_fp32": validation[mid].get("rgba16f", {}).get("psnr_vs_fp32_min"),
                "saturation_images": [r["image"] for r in all_rows
                                       if r["model_id"] == mid and r["has_saturation"]
                                       and r["format"] == "rgba32f"],
            }

    # Write outputs
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with (a.out / "format_quality.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            for row in all_rows:
                w.writerow(row)
        print(f"\nWritten: format_quality.csv ({len(all_rows)} rows)")

    (a.out / "format_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    print("Written: format_validation.json")

    (a.out / "quantization_analysis.json").write_text(
        json.dumps(quant_analysis, indent=2), encoding="utf-8")
    print("Written: quantization_analysis.json")

    # Saturation analysis CSV
    sat_rows = [r for r in all_rows if r["has_saturation"]]
    if sat_rows:
        with (a.out / "saturation_analysis.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(sat_rows[0].keys()))
            w.writeheader()
            for row in sat_rows:
                w.writerow(row)
    print(f"Written: saturation_analysis.csv ({len(sat_rows)} rows with saturation)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
