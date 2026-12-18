"""Stage 9.2 — Artifact Taxonomy and Evaluation Infrastructure.

Generates the Phase 9 synthetic suite, runs all 5 frozen models (CPU reference)
and a bilinear baseline, computes artifact metrics A0–A9, and writes the Stage 9.2
deliverables:

    outputs/phase9/artifact_analysis/
        artifact_definitions.json
        synthetic_manifest.json
        artifact_metrics.csv
        model_artifact_summary.json

Usage:
    uv run python tools/run_phase9_artifact_analysis.py [--out <dir>] [--hr-size 256]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from raisr.config import DegradationConfig
from raisr.degradation import make_lr
from raisr.interpolation import upscale as bilinear_upscale
from raisr.phase9.artifacts import compute_artifact_metrics, summarize_artifacts
from raisr.phase9.synthetic import generate_phase9_suite, describe_suite
import reference.polyphase_fp32 as R32

MODELS_ROOT = ROOT / "outputs/phase5/runtime_models"
MODELS = ["J0", "J3", "J7", "J9", "J10"]
SCALE = 2

LUMA_WEIGHTS = [0.29899999499320984, 0.5870000123977661, 0.11400000005960464]

ARTIFACT_DEFINITIONS = {
    "A0": {
        "name": "Ringing near high-contrast edges",
        "description": "Oscillatory artifacts adjacent to edges caused by overshoot in filter response.",
        "metric": "Mean |RAISR - bilinear| in near-edge region (2–4 px outside edge)",
        "unit": "absolute luma error",
    },
    "A1": {
        "name": "Overshoot above expected local range",
        "description": "Reconstructed value exceeds the maximum of the local LR neighborhood.",
        "metric": "Mean and fraction of pixels with output > local_max",
        "unit": "absolute luminance / fraction",
    },
    "A2": {
        "name": "Undershoot below expected local range",
        "description": "Reconstructed value falls below the minimum of the local LR neighborhood.",
        "metric": "Mean and fraction of pixels with output < local_min",
        "unit": "absolute luminance / fraction",
    },
    "A3": {
        "name": "Halo formation",
        "description": "Systematic intensity bias forming bright/dark wings adjacent to edges.",
        "metric": "Mean |RAISR - bilinear| in halo band (edge dilated 4px); signed bias",
        "unit": "absolute luma error; signed bias",
    },
    "A4": {
        "name": "Noise amplification",
        "description": "Increased variance in flat or smooth input regions after reconstruction.",
        "metric": "std(RAISR luma in flat regions) / std(bilinear luma in flat regions)",
        "unit": "ratio (>1 = amplification)",
    },
    "A5": {
        "name": "Staircase artifacts and directional aliasing",
        "description": "Jagged edges along diagonal features; alternating pixel pattern.",
        "metric": "Mean |p[r,c] - p[r,c+1]| and |p[r,c] - p[r+1,c]| in RAISR luma",
        "unit": "absolute difference",
    },
    "A6": {
        "name": "Checkerboard or polyphase discontinuities",
        "description": "Systematic differences between pixels at different polyphase positions.",
        "metric": "Inter-polyphase variance / overall variance, normalized by bilinear ratio",
        "unit": "ratio",
    },
    "A7": {
        "name": "Color shifts and chromatic inconsistencies",
        "description": "Chroma error disproportionately large relative to luma error.",
        "metric": "mean(|chroma error|) / mean(|luma error|)",
        "unit": "ratio (>1 = chroma-dominant error)",
    },
    "A8": {
        "name": "Boundary artifacts",
        "description": "Elevated reconstruction error near image boundaries.",
        "metric": "mean|error| in boundary region / mean|error| in interior",
        "unit": "ratio (>1 = worse at boundary)",
    },
    "A9": {
        "name": "Detail loss caused by excessive suppression",
        "description": "Reduction in gradient magnitude relative to bilinear reference.",
        "metric": "mean(|grad(RAISR)|) / mean(|grad(bilinear)|)",
        "unit": "ratio (<1 = detail loss; >1 = sharpening)",
    },
    "A10": {
        "name": "Banding and format-induced quantization artifacts",
        "description": "Visible banding caused by integer output quantization (RGBA8, R10G10B10A2).",
        "metric": "Not applicable for float output (evaluated in Stage 9.6 format analysis).",
        "unit": "N/A",
    },
}


def load_model_spec(model_id: str) -> tuple[np.ndarray, dict]:
    mdir = MODELS_ROOT / model_id
    meta = json.loads((mdir / "metadata.json").read_text(encoding="utf-8"))
    weights = np.frombuffer(
        (mdir / "weights_fp32.bin").read_bytes(), dtype=np.float32
    ).reshape(meta["weights_shape"])

    spec = {
        "luma_weights": LUMA_WEIGHTS,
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

    return weights, spec


def filter_sparse(y: np.ndarray, hash_map: np.ndarray, weights: np.ndarray,
                  tap_offsets: list[tuple[int, int]]) -> np.ndarray:
    out = np.zeros((*y.shape, 4), dtype=np.float32)
    for tap_i, (dx, dy) in enumerate(tap_offsets):
        s = R32._clamp_shift(y, dy, dx)
        out += s[..., None] * weights[hash_map, tap_i, :]
    return out


def cpu_raisr(lr_rgb: np.ndarray, weights: np.ndarray, spec: dict) -> np.ndarray:
    """Run CPU FP32 RAISR reference. Returns HR RGB (H*2, W*2, 3) clipped [0,1]."""
    y = R32.luma_fp32(lr_rgb, spec["luma_weights"])
    gx, gy = R32.gradients_fp32(y)
    A, B, C = R32.tensor_fp32(gx, gy, spec["tensor_window"], spec["gaussian_sigma"])
    l1, l2, th, st, co = R32.eigen_fp32(A, B, C, spec["flat_epsilon"], spec["tensor_snap_rel"])
    a_bin, s_bin, c_bin = R32.quantize_fp32(th, st, co, spec["angle_bins"],
                                              spec["strength_thresholds"],
                                              spec["coherence_thresholds"])
    hsh = R32.hash_index(a_bin, s_bin, c_bin, spec["strength_bins"], spec["coherence_bins"])

    tap_offsets = spec.get("tap_offsets")
    if tap_offsets is not None:
        phases = filter_sparse(y, hsh, weights.reshape(spec["hash_count"], -1, 4), tap_offsets)
    else:
        phases = R32.filter_fp32(y, hsh, weights, spec["filter_size"])

    _raw, clipped, _lum = R32.reconstruct_fp32(phases, lr_rgb, spec["luma_weights"])
    return clipped


def cpu_raisr_unclipped(lr_rgb: np.ndarray, weights: np.ndarray, spec: dict) -> np.ndarray:
    """Run CPU FP32 RAISR reference. Returns HR RGB (H*2, W*2, 3) UNCLIPPED."""
    y = R32.luma_fp32(lr_rgb, spec["luma_weights"])
    gx, gy = R32.gradients_fp32(y)
    A, B, C = R32.tensor_fp32(gx, gy, spec["tensor_window"], spec["gaussian_sigma"])
    l1, l2, th, st, co = R32.eigen_fp32(A, B, C, spec["flat_epsilon"], spec["tensor_snap_rel"])
    a_bin, s_bin, c_bin = R32.quantize_fp32(th, st, co, spec["angle_bins"],
                                              spec["strength_thresholds"],
                                              spec["coherence_thresholds"])
    hsh = R32.hash_index(a_bin, s_bin, c_bin, spec["strength_bins"], spec["coherence_bins"])

    tap_offsets = spec.get("tap_offsets")
    if tap_offsets is not None:
        phases = filter_sparse(y, hsh, weights.reshape(spec["hash_count"], -1, 4), tap_offsets)
    else:
        phases = R32.filter_fp32(y, hsh, weights, spec["filter_size"])

    raw, _clipped, _lum = R32.reconstruct_fp32(phases, lr_rgb, spec["luma_weights"])
    return raw


def bilinear_ref(lr_rgb: np.ndarray) -> np.ndarray:
    """Bilinear 2× upscale (clipped reference)."""
    return np.clip(bilinear_upscale(lr_rgb, SCALE, method="bilinear"), 0.0, 1.0).astype(np.float32)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/phase9/artifact_analysis")
    ap.add_argument("--hr-size", type=int, default=256,
                    help="HR image size (height=width). Must be even and >=64.")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    if a.hr_size % 2 or a.hr_size < 64:
        print("ERROR: --hr-size must be even and >= 64", file=sys.stderr)
        return 1

    a.out.mkdir(parents=True, exist_ok=True)

    # --- Artifact definitions ---
    (a.out / "artifact_definitions.json").write_text(
        json.dumps(ARTIFACT_DEFINITIONS, indent=2), encoding="utf-8")
    print("Written: artifact_definitions.json")

    # --- Generate synthetic suite (HR at hr_size x hr_size) ---
    print(f"Generating Phase 9 synthetic suite at {a.hr_size}×{a.hr_size}...")
    t0 = time.monotonic()
    hr_suite = generate_phase9_suite(a.hr_size, a.hr_size, seed=a.seed)
    print(f"  {len(hr_suite)} images in {time.monotonic()-t0:.1f}s")

    # Downsample each to LR (hr_size/2 × hr_size/2)
    deg_cfg = DegradationConfig(method="bicubic", antialias=True)
    lr_suite: dict[str, np.ndarray] = {}
    for name, hr_img in hr_suite.items():
        # Clip to [0,1] for degradation (HDR image is intentionally outside, so we keep it)
        lr_suite[name] = make_lr(hr_img, SCALE, deg_cfg)

    # Synthetic manifest
    manifest = describe_suite(hr_suite)
    for name, rec in manifest.items():
        lr_img = lr_suite[name]
        rec["lr_shape"] = list(lr_img.shape)
        rec["lr_min"] = float(lr_img.min())
        rec["lr_max"] = float(lr_img.max())
    (a.out / "synthetic_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Written: synthetic_manifest.json  ({len(manifest)} images)")

    # --- Load all model specs ---
    print("Loading model weights...")
    models_data: dict[str, tuple[np.ndarray, dict]] = {}
    for mid in a.models:
        models_data[mid] = load_model_spec(mid)
        print(f"  {mid}: loaded")

    # --- Run CPU inference and compute metrics ---
    metric_rows = []
    model_results: dict[str, list[dict]] = {mid: [] for mid in a.models}
    model_results["bilinear"] = []

    total = len(hr_suite) * (len(a.models) + 1)
    done = 0
    t_start = time.monotonic()

    for img_name, hr_img in hr_suite.items():
        lr_img = lr_suite[img_name]
        # Bilinear reference (used as hr_ref for artifact metric computation)
        bil = bilinear_ref(lr_img)

        hr_gt_clipped = np.clip(hr_img, 0, 1).astype(np.float32)

        # Bilinear row (compare bilinear against itself = zero error, still useful for A4-A9)
        m_bil = compute_artifact_metrics(lr_img, bil, bil, hr_gt=hr_gt_clipped)
        m_bil["model_id"] = "bilinear"
        m_bil["image_name"] = img_name
        metric_rows.append(m_bil)
        model_results["bilinear"].append(m_bil)
        done += 1

        for mid in a.models:
            weights, spec = models_data[mid]
            raisr_unclipped = cpu_raisr_unclipped(lr_img, weights, spec)
            m = compute_artifact_metrics(lr_img, raisr_unclipped, bil, hr_gt=hr_gt_clipped)
            m["model_id"] = mid
            m["image_name"] = img_name
            metric_rows.append(m)
            model_results[mid].append(m)
            done += 1

        elapsed = time.monotonic() - t_start
        eta = elapsed / done * (total - done) if done else 0
        print(f"  {img_name:<30} done ({done}/{total}; ETA {eta:.0f}s)")

    # --- Write artifact_metrics.csv ---
    if metric_rows:
        fieldnames = ["model_id", "image_name"] + [
            k for k in metric_rows[0] if k not in ("model_id", "image_name")]
        with (a.out / "artifact_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            for row in metric_rows:
                w.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in row.items()})
        print(f"Written: artifact_metrics.csv  ({len(metric_rows)} rows)")

    # --- Write model_artifact_summary.json ---
    summaries = {}
    for mid in list(a.models) + ["bilinear"]:
        summaries[mid] = summarize_artifacts(model_results[mid], mid)
    (a.out / "model_artifact_summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8")
    print("Written: model_artifact_summary.json")

    # Print summary table
    print("\n--- Artifact Summary (A0-A9 presence) ---")
    for mid, s in summaries.items():
        present = s.get("present_artifacts", [])
        psnr = s.get("psnr_mean", float("nan"))
        print(f"  {mid:<10}  PSNR={psnr:5.1f}dB  artifacts: {', '.join(present) if present else 'none'}")

    print(f"\nStage 9.2 artifact analysis complete. Output: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
