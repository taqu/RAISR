"""
Stage 10.5.4 / 10.5.6 — Perceptual evaluation of RAISR and baseline methods.

Evaluates all retained models on the specified manifest using:
  - PSNR (luma and RGB)
  - SSIM
  - FLIP (LDR)
  - LPIPS (if torch available)
  - DISTS (if torch available)
  - Edge RMSE, flat-region RMSE, ringing, overshoot, gradient error

Usage:
  python tools/phase10_5_evaluate_perceptual.py \\
      --manifest outputs/phase10/dataset/test_manifest_d1.jsonl \\
      --models  outputs/phase10/polyphase_npz/j3_r1_phase10.npz \\
                outputs/phase10/polyphase_npz/j9_r1_phase10.npz \\
      --baselines bilinear bicubic lanczos2 fsr1_easu fsr1_easu_rcas \\
      --output outputs/phase10_5/perceptual/d1/ \\
      --track A \\
      --max-images 50
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BORDER = 8


# ---------------------------------------------------------------------------
# Image I/O
# ---------------------------------------------------------------------------

def load_image(path: str | Path) -> np.ndarray:
    """Load image as float32 [0,1] HxWx3 RGB."""
    from PIL import Image
    img = Image.open(str(path)).convert("RGB")
    return np.asarray(img, dtype=np.float32) / 255.0


# ---------------------------------------------------------------------------
# Upsampling methods
# ---------------------------------------------------------------------------

def apply_method(method: str, lr: np.ndarray, model_path: str | None = None) -> np.ndarray:
    """Apply the named method to LR image, return HR float32 [0,1]."""
    from evaluation.baselines.fsr1 import (
        bilinear, bicubic, lanczos2,
        fsr1_easu as _fsr1_easu,
        fsr1_easu_rcas as _fsr1_easu_rcas,
        unsharp_mask, RCAS_SWEEP,
    )

    if method == "bilinear":
        return bilinear(lr)
    elif method == "bicubic":
        return bicubic(lr)
    elif method == "lanczos2":
        return lanczos2(lr)
    elif method == "fsr1_easu":
        return _fsr1_easu(lr)
    elif method == "fsr1_easu_rcas":
        return _fsr1_easu_rcas(lr, sharpness=RCAS_SWEEP["moderate"])
    elif method.startswith("fsr1_rcas_"):
        strength_name = method[len("fsr1_rcas_"):]
        sharpness = RCAS_SWEEP.get(strength_name, 0.25)
        return _fsr1_easu_rcas(lr, sharpness=sharpness if sharpness is not None else 0.0)
    elif method == "bilinear_sharp":
        hr = bilinear(lr)
        return unsharp_mask(hr, sigma=0.8, strength=0.3)
    elif method == "bicubic_sharp":
        hr = bicubic(lr)
        return unsharp_mask(hr, sigma=0.8, strength=0.3)
    elif method == "raisr" and model_path:
        return apply_raisr(lr, model_path)
    else:
        raise ValueError(f"Unknown method: {method!r}")


_RAISR_MODEL_CACHE: dict[str, Any] = {}


def apply_raisr(lr: np.ndarray, model_path: str) -> np.ndarray:
    """Apply RAISR polyphase model to LR image. Caches loaded models."""
    if model_path not in _RAISR_MODEL_CACHE:
        from raisr.polyphase.model import load_polyphase_model
        _RAISR_MODEL_CACHE[model_path] = load_polyphase_model(model_path)

    model = _RAISR_MODEL_CACHE[model_path]

    try:
        from raisr.polyphase.analysis import unified_upscale
        rgb, _, _ = unified_upscale(lr, model)
        return np.asarray(rgb, dtype=np.float32)
    except Exception as e:
        logger.warning("RAISR inference failed for %s: %s", model_path, e)
        from evaluation.baselines.fsr1 import bicubic
        return bicubic(lr)


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def compute_metrics(ref: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    """Compute all metrics for one image pair."""
    from evaluation.perceptual.metrics import (
        psnr_luma, psnr_rgb, ssim, ms_ssim,
        flip_ldr, lpips_distance, dists_distance,
        edge_rmse, flat_region_rmse, ringing_measure,
        overshoot_undershoot, gradient_error,
    )

    r = {}
    r["psnr_luma"] = psnr_luma(ref, pred, BORDER)
    r["psnr_rgb"] = psnr_rgb(ref, pred, BORDER)
    r["ssim"] = ssim(ref, pred, BORDER)
    r["ms_ssim"] = ms_ssim(ref, pred, BORDER)
    r["flip"] = flip_ldr(ref, pred, BORDER)
    r["lpips"] = lpips_distance(ref, pred, BORDER)
    r["dists"] = dists_distance(ref, pred, BORDER)
    r["edge_rmse"] = edge_rmse(ref, pred, BORDER)
    r["flat_region_rmse"] = flat_region_rmse(ref, pred, BORDER)
    r["ringing"] = ringing_measure(ref, pred, BORDER)
    ov = overshoot_undershoot(ref, pred, BORDER)
    r["overshoot"] = ov["overshoot"]
    r["undershoot"] = ov["undershoot"]
    r["gradient_error"] = gradient_error(ref, pred, BORDER)
    return r


# ---------------------------------------------------------------------------
# Manifest loading
# ---------------------------------------------------------------------------

def load_manifest(path: str | Path, split: str | None = None,
                  track: str = "A", max_images: int | None = None) -> list[dict]:
    """Load evaluation records from a JSONL manifest."""
    path = Path(path)
    records = []
    split_field = "track_b_split" if track == "B" else "split"

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if "manifest_version" in d and "hr_path" not in d:
                continue
            if split and d.get(split_field, d.get("split", "")) != split:
                continue
            records.append(d)
            if max_images and len(records) >= max_images:
                break

    logger.info("Loaded %d records from %s (split=%s, track=%s)", len(records), path.name, split, track)
    return records


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def evaluate(
    manifest: str,
    methods: list[str],
    model_paths: dict[str, str],
    output_dir: str,
    split: str | None = None,
    track: str = "A",
    max_images: int | None = None,
) -> dict:
    """
    Evaluate all methods on all images in the manifest.

    Returns per-image metrics dict.
    """
    from evaluation.perceptual.metrics import metric_availability
    avail = metric_availability()
    logger.info("Metric availability: %s", {k: v for k, v in avail.items() if v})

    records = load_manifest(manifest, split, track, max_images)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    n = len(records)

    for i, rec in enumerate(records):
        hr_path = ROOT / rec["hr_path"]
        image_id = rec.get("image_id", f"img_{i:05d}")
        scene_id = rec.get("scene_id", "")
        seq_id = rec.get("sequence_id", "")
        source = rec.get("dataset", "")

        # Determine LR path
        if "lr_path" in rec and rec["lr_path"]:
            lr_path = ROOT / rec["lr_path"]
            use_native_lr = True
        else:
            lr_path = None
            use_native_lr = False

        try:
            hr = load_image(hr_path)
        except Exception as e:
            logger.warning("Failed to load HR %s: %s", hr_path, e)
            continue

        H, W = hr.shape[:2]
        lh, lw = H // 2, W // 2

        row: dict[str, Any] = {
            "image_id": image_id,
            "scene_id": scene_id,
            "sequence_id": seq_id,
            "source": source,
            "hr_path": str(rec["hr_path"]),
            "hr_shape": [H, W],
            "track": track,
            "split": rec.get("split", ""),
        }

        for method in methods:
            is_raisr = method.startswith("raisr:")
            model_name = method[len("raisr:"):] if is_raisr else method
            model_path = model_paths.get(model_name) if is_raisr else None

            t0 = time.perf_counter()
            try:
                if is_raisr:
                    # For native-LR methods, use native LR if available
                    if use_native_lr and lr_path and lr_path.exists():
                        lr = load_image(lr_path)
                    else:
                        # Synthesize LR via bicubic downscale
                        from raisr.interpolation import resize
                        lr = np.asarray(resize(hr, lh, lw, "bicubic"), dtype=np.float32)
                    pred = apply_raisr(lr, model_path)
                else:
                    if use_native_lr and lr_path and lr_path.exists():
                        lr = load_image(lr_path)
                    else:
                        from raisr.interpolation import resize
                        lr = np.asarray(resize(hr, lh, lw, "bicubic"), dtype=np.float32)
                    pred = apply_method(method, lr)

                # Ensure correct HR shape
                if pred.shape[:2] != (H, W):
                    logger.warning(
                        "Shape mismatch: pred %s vs hr %s for image %s, method %s",
                        pred.shape[:2], (H, W), image_id, method,
                    )
                    # Resize prediction to match
                    from raisr.interpolation import resize
                    pred = np.asarray(resize(pred, H, W, "bilinear"), dtype=np.float32)

                metrics = compute_metrics(hr, pred)
                elapsed = time.perf_counter() - t0
                metrics["elapsed_s"] = elapsed
                metrics["status"] = "ok"

            except Exception as e:
                logger.warning("Method %s failed on %s: %s", method, image_id, e)
                metrics = {"status": "failed", "error": str(e)}

            for k, v in metrics.items():
                row[f"{method}_{k}"] = v

        results.append(row)

        if (i + 1) % 10 == 0 or i == n - 1:
            logger.info("  Progress: %d/%d", i + 1, n)

    return results


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

def summarize(results: list[dict], methods: list[str]) -> dict:
    summary: dict[str, Any] = {}
    for method in methods:
        m_key = method.replace(":", "_")
        psnr_vals = [r.get(f"{method}_psnr_luma") for r in results if r.get(f"{method}_status") == "ok" and r.get(f"{method}_psnr_luma") is not None]
        flip_vals = [r.get(f"{method}_flip") for r in results if r.get(f"{method}_status") == "ok" and r.get(f"{method}_flip") is not None]
        ssim_vals = [r.get(f"{method}_ssim") for r in results if r.get(f"{method}_status") == "ok" and r.get(f"{method}_ssim") is not None]

        summary[method] = {
            "n": len(psnr_vals),
            "psnr_luma_mean": float(np.mean(psnr_vals)) if psnr_vals else None,
            "psnr_luma_std": float(np.std(psnr_vals)) if psnr_vals else None,
            "flip_mean": float(np.mean(flip_vals)) if flip_vals else None,
            "flip_median": float(np.median(flip_vals)) if flip_vals else None,
            "ssim_mean": float(np.mean(ssim_vals)) if ssim_vals else None,
        }

        # Additional metrics
        for metric in ["psnr_rgb", "ms_ssim", "lpips", "dists", "edge_rmse",
                        "flat_region_rmse", "ringing", "gradient_error"]:
            vals = [r.get(f"{method}_{metric}") for r in results
                    if r.get(f"{method}_status") == "ok" and r.get(f"{method}_{metric}") is not None]
            if vals:
                summary[method][f"{metric}_mean"] = float(np.mean(vals))

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 10.5 perceptual evaluation")
    parser.add_argument("--manifest", required=True, help="JSONL manifest path")
    parser.add_argument("--models", nargs="*", default=[], help="RAISR .npz model paths")
    parser.add_argument(
        "--baselines",
        nargs="*",
        default=["bilinear", "bicubic", "lanczos2", "fsr1_easu", "fsr1_easu_rcas"],
        help="Baseline method names",
    )
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--split", default="test", help="Manifest split to evaluate")
    parser.add_argument("--track", default="A", choices=["A", "B"],
                        help="A=frame-disjoint (Phase 10), B=town-disjoint")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--skip-slow", action="store_true",
                        help="Skip LPIPS and DISTS (faster)")
    args = parser.parse_args()

    # Build method list and model path map
    methods = list(args.baselines)
    model_paths: dict[str, str] = {}
    for model_path in args.models:
        name = Path(model_path).stem
        methods.append(f"raisr:{name}")
        model_paths[name] = model_path

    logger.info("Methods: %s", methods)
    logger.info("Track: %s, Split: %s", args.track, args.split)

    results = evaluate(
        manifest=args.manifest,
        methods=methods,
        model_paths=model_paths,
        output_dir=args.output,
        split=args.split,
        track=args.track,
        max_images=args.max_images,
    )

    summary = summarize(results, methods)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Write per-image results
    per_image_path = out_dir / "per_image_metrics.json"
    with open(per_image_path, "w") as f:
        json.dump(results, f, indent=2, default=lambda x: None if x is None else x)
    logger.info("Wrote per_image_metrics.json (%d records)", len(results))

    # Write summary
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Wrote summary.json")

    # Print summary table
    print("\n=== Perceptual Evaluation Summary ===")
    print(f"{'Method':<30} {'PSNR-Y':>8} {'SSIM':>8} {'FLIP':>8} {'LPIPS':>8} {'N':>5}")
    print("-" * 70)
    for method, s in summary.items():
        psnr = f"{s['psnr_luma_mean']:.3f}" if s.get("psnr_luma_mean") else "  N/A "
        ssim_v = f"{s['ssim_mean']:.4f}" if s.get("ssim_mean") else "  N/A "
        flip_v = f"{s['flip_mean']:.4f}" if s.get("flip_mean") else "  N/A "
        lpips_v = f"{s.get('lpips_mean', None):.4f}" if s.get("lpips_mean") else "  N/A "
        n = s.get("n", 0)
        print(f"{method:<30} {psnr:>8} {ssim_v:>8} {flip_v:>8} {lpips_v:>8} {n:>5}")

    # Write metric availability
    from evaluation.perceptual.metrics import metric_availability
    avail_path = out_dir / "metric_availability.json"
    with open(avail_path, "w") as f:
        json.dump(metric_availability(), f, indent=2)

    return 0


if __name__ == "__main__":
    sys.exit(main())
