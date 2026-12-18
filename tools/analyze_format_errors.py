"""Rigorous format error source analysis for all frozen models (§6 of phase8.5.md).

Separates error contributions:
  1. Input quantization delta (CPU-quantized vs FP32 original)
  2. GPU upload path consistency (Path A vs Path B, confirming format conversion match)
  3. Hash classification mismatches caused by quantized inputs
  4. Output texture conversion error (RGBA32F vs RGBA16F/RGBA8 output)

For each frozen model × each format combination, reports:
  max_abs, mean_abs, RMSE, p99, p999, hash mismatches, and unexplained deviations.

Usage:
  uv run python tools/analyze_format_errors.py [--models J0 J3 ...] [--run-gpu]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from raisr.color import rgb_to_ycbcr
import reference.polyphase_fp32 as R32

MODELS_ROOT = ROOT / "outputs/phase5/runtime_models"
EXE = ROOT / "build/tests/gpu/Release/raisr_gpu_test.exe"
MODELS = ["J0", "J3", "J7", "J9", "J10"]
OUT_ROOT = ROOT / "outputs/phase8_5/format_errors"


def _load(n, p):
    s = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


g7 = _load("run_phase7_gpu", ROOT / "tools/run_phase7_gpu.py")


def fp32_to_fp16_roundtrip(a: np.ndarray) -> np.ndarray:
    """FP32 -> FP16 -> FP32 round-trip using numpy (round-to-nearest-even)."""
    return a.astype(np.float16).astype(np.float32)


def fp32_to_uint8_roundtrip(a: np.ndarray) -> np.ndarray:
    """FP32 -> UINT8 -> FP32 round-trip matching C++ PackRgba (round-half-up)."""
    clamped = np.clip(a, 0.0, 1.0).astype(np.float32)
    q = np.floor(clamped * np.float32(255) + np.float32(0.5)).astype(np.uint8)
    return q.astype(np.float32) / np.float32(255)


def fp16_output_roundtrip(a: np.ndarray) -> np.ndarray:
    return a.astype(np.float16).astype(np.float32)


def uint8_output_roundtrip(a: np.ndarray) -> np.ndarray:
    clamped = np.clip(a, 0.0, 1.0).astype(np.float32)
    q = np.floor(clamped * np.float32(255) + np.float32(0.5)).astype(np.uint8)
    return q.astype(np.float32) / np.float32(255)


FORMAT_CASES = [
    # (name, in_fmt, out_fmt, input_quant_fn, output_quant_fn)
    ("F3", "rgba16f", "rgba32f", fp32_to_fp16_roundtrip, None),
    ("F4", "rgba16f", "rgba16f", fp32_to_fp16_roundtrip, fp16_output_roundtrip),
    ("F8", "rgba8",   "rgba8",   fp32_to_uint8_roundtrip, uint8_output_roundtrip),
]


def run_gpu(model_dir: Path, shader_dir: Path, input_npy: Path, output_npy: Path,
            input_format: str, output_format: str, adapter: int) -> tuple[int, str]:
    cmd = [
        str(EXE),
        "--model", str(model_dir),
        "--shader-dir", str(shader_dir),
        "--adapter-index", str(adapter),
        "--input", str(input_npy),
        "--output", str(output_npy),
        "--mode", "raw", "--weights", "fp32",
        "--input-format", input_format,
        "--output-format", output_format,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    return p.returncode, p.stdout + p.stderr


def load_meta_spec(model_id: str) -> tuple[dict, dict, np.ndarray]:
    meta = json.loads((MODELS_ROOT / model_id / "metadata.json").read_text(encoding="utf-8"))
    spec = {
        "luma_weights": [0.29899999499320984, 0.5870000123977661, 0.11400000005960464],
        "tensor_window": meta["features"]["gradient_window"],
        "gaussian_sigma": meta["features"]["gaussian_sigma"],
        "angle_bins": meta["features"]["angle_bins"],
        "strength_bins": len(meta["features"]["strength_thresholds"]) + 1,
        "coherence_bins": len(meta["features"]["coherence_thresholds"]) + 1,
        "strength_thresholds": meta["features"]["strength_thresholds"],
        "coherence_thresholds": meta["features"]["coherence_thresholds"],
        "flat_epsilon": meta["features"]["flat_epsilon"],
        "tensor_snap_rel": meta["features"]["tensor_snap_rel"],
        "hash_count": meta["hash_count"],
        "filter_size": meta["filter_size"],
    }
    if "tap_offsets_x" in meta and "tap_offsets_y" in meta:
        spec["tap_offsets"] = list(zip(meta["tap_offsets_x"], meta["tap_offsets_y"]))
    else:
        spec["tap_offsets"] = None
    weights = np.frombuffer(
        (MODELS_ROOT / model_id / "weights_fp32.bin").read_bytes(), dtype=np.float32
    ).reshape(meta["weights_shape"])
    return meta, spec, weights


def cpu_hash(img: np.ndarray, spec: dict) -> np.ndarray:
    y = R32.luma_fp32(img, spec["luma_weights"])
    gx, gy = R32.gradients_fp32(y)
    A, B, C = R32.tensor_fp32(gx, gy, spec["tensor_window"], spec["gaussian_sigma"])
    l1, l2, th, st, co = R32.eigen_fp32(A, B, C, spec["flat_epsilon"], spec["tensor_snap_rel"])
    a_bin, s_bin, c_bin = R32.quantize_fp32(th, st, co, spec["angle_bins"],
                                              spec["strength_thresholds"], spec["coherence_thresholds"])
    return R32.hash_index(a_bin, s_bin, c_bin, spec["strength_bins"], spec["coherence_bins"])


def cpu_output(img: np.ndarray, spec: dict, weights: np.ndarray) -> np.ndarray:
    hsh = cpu_hash(img, spec)
    y = R32.luma_fp32(img, spec["luma_weights"])
    if spec["tap_offsets"] is not None:
        ww = weights.reshape(spec["hash_count"], -1, 4)
        out = np.zeros((*y.shape, 4), dtype=np.float32)
        for tap_i, (dx, dy) in enumerate(spec["tap_offsets"]):
            s = R32._clamp_shift(y, dy, dx)
            out += s[..., None] * ww[hsh, tap_i, :]
    else:
        out = R32.filter_fp32(y, hsh, weights.reshape(spec["hash_count"], -1, 4), spec["filter_size"])
    _raw, clipped, _lum = R32.reconstruct_fp32(out, img, spec["luma_weights"])
    return clipped  # (2H, 2W, 3) float32


def stats(diff: np.ndarray) -> dict:
    flat = diff.ravel()
    return {
        "max_abs": float(flat.max()),
        "mean_abs": float(flat.mean()),
        "rmse": float(math.sqrt(float((flat.astype(np.float64)**2).mean()))),
        "p99": float(np.percentile(flat, 99)),
        "p999": float(np.percentile(flat, 99.9)),
    }


def analyze_format_case(model_id: str, meta: dict, spec: dict, weights: np.ndarray,
                         img: np.ndarray, case_name: str, in_fmt: str, out_fmt: str,
                         input_quant: callable, output_quant: callable | None,
                         tmp: Path, adapter: int) -> dict:
    model_dir = MODELS_ROOT / model_id
    shader_dir = model_dir / "shader_built"
    result = {"model_id": model_id, "case": case_name, "in_fmt": in_fmt, "out_fmt": out_fmt}

    # 1. Input quantization delta
    img_q = input_quant(img)
    in_q_diff = np.abs(img_q.astype(np.float64) - img.astype(np.float64))
    result["input_quant"] = stats(in_q_diff)

    # 2. Hash classification change due to input quantization
    h_orig = cpu_hash(img, spec)
    h_q = cpu_hash(img_q, spec)
    n_hash_change = int((h_orig != h_q).sum())
    result["hash_changes_from_quant"] = n_hash_change
    result["hash_change_pct"] = round(100.0 * n_hash_change / h_orig.size, 4)

    # 3. GPU Path A: original FP32 input → GPU format convert → inference
    orig_npy = tmp / f"{model_id}_{case_name}_orig.npy"
    out_A_npy = tmp / f"{model_id}_{case_name}_outA.npy"
    np.save(orig_npy, img)
    rc_A, txt_A = run_gpu(model_dir, shader_dir, orig_npy, out_A_npy, in_fmt, out_fmt, adapter)
    if rc_A != 0 or not out_A_npy.exists():
        result["status"] = "GPU_FAIL_A"
        result["detail"] = txt_A[-200:]
        return result

    # 4. GPU Path B: CPU-pre-quantized → inference as RGBA32F → optional output quant
    prequant_npy = tmp / f"{model_id}_{case_name}_prequant.npy"
    out_B_npy = tmp / f"{model_id}_{case_name}_outB.npy"
    np.save(prequant_npy, img_q)
    rc_B, txt_B = run_gpu(model_dir, shader_dir, prequant_npy, out_B_npy, "rgba32f", "rgba32f", adapter)
    if rc_B != 0 or not out_B_npy.exists():
        result["status"] = "GPU_FAIL_B"
        result["detail"] = txt_B[-200:]
        return result

    gpu_A = np.load(out_A_npy).astype(np.float64)
    gpu_B = np.load(out_B_npy).astype(np.float64)

    # 5. Output conversion delta (B through output quant vs B as RGBA32F)
    if output_quant is not None:
        gpu_B_q = output_quant(gpu_B.astype(np.float32)).astype(np.float64)
    else:
        gpu_B_q = gpu_B
    out_conv_diff = np.abs(gpu_B_q - gpu_B)
    result["output_conversion"] = stats(out_conv_diff)

    # 6. Pipeline mismatch: Path A vs Path B (both should represent same quantized input)
    # Path A: GPU did format conversion + inference
    # Path B: CPU did format conversion + GPU inference as FP32 + output conversion on CPU
    gpu_B_for_cmp = gpu_B_q if output_quant is not None else gpu_B
    pipeline_diff = np.abs(gpu_A.astype(np.float64) - gpu_B_for_cmp)
    result["pipeline_mismatch"] = stats(pipeline_diff)
    result["pipeline_mismatch_pass"] = bool(pipeline_diff.max() < 3e-2)

    # 7. CPU reference vs GPU (quantized path): how well does GPU match CPU?
    cpu_q_out = cpu_output(img_q, spec, weights).astype(np.float64)
    # Apply output quant to CPU reference if needed
    if output_quant is not None:
        cpu_q_out = output_quant(cpu_q_out.astype(np.float32)).astype(np.float64)
    gpu_vs_cpu_diff = np.abs(gpu_A.astype(np.float64) - cpu_q_out)
    result["gpu_vs_cpu_quantized"] = stats(gpu_vs_cpu_diff)

    result["status"] = "PASS" if result["pipeline_mismatch_pass"] else "FAIL"
    return result


def analyze_model(model_id: str, imgs: dict, tmp: Path, adapter: int) -> list[dict]:
    meta, spec, weights = load_meta_spec(model_id)
    rows = []
    for img_name, img in imgs.items():
        for case_name, in_fmt, out_fmt, input_quant, output_quant in FORMAT_CASES:
            r = analyze_format_case(model_id, meta, spec, weights, img,
                                     case_name, in_fmt, out_fmt, input_quant, output_quant,
                                     tmp, adapter)
            r["content"] = img_name
            rows.append(r)
            status = r["status"]
            pm = r.get("pipeline_mismatch", {}).get("max_abs", "?")
            iq = r.get("input_quant", {}).get("max_abs", "?")
            hc = r.get("hash_changes_from_quant", "?")
            print(f"  {model_id}/{case_name}/{img_name}: {status}  pipeline_max={pm:.2e}  in_quant_max={iq:.2e}  hash_changes={hc}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--adapter-index", type=int, default=0)
    ap.add_argument("--size", default="128x96")
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    tmp = a.out / "tmp"
    tmp.mkdir(exist_ok=True)
    w, h = map(int, a.size.split("x"))
    imgs = {k: v for k, v in g7.make_workloads(w, h).items() if k in ("smooth_noise", "white_noise")}

    all_rows = []
    for mid in a.models:
        if not (MODELS_ROOT / mid).exists():
            print(f"[SKIP] {mid}")
            continue
        print(f"\n=== {mid} ===")
        rows = analyze_model(mid, imgs, tmp, a.adapter_index)
        all_rows.extend(rows)

    # Summary
    all_pass = all(r.get("status") == "PASS" for r in all_rows)
    print(f"\nTotal cases: {len(all_rows)}  PASS: {sum(1 for r in all_rows if r.get('status')=='PASS')}  FAIL: {sum(1 for r in all_rows if r.get('status')!='PASS')}")

    out_path = a.out / "format_error_analysis.json"
    out_path.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    print(f"Results: {out_path}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
