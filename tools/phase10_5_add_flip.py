"""
Stage 10.5.4 — Add FLIP and perceptual metrics to existing Phase 10 evaluation results.

Reads Phase 10 metrics.csv (which already has PSNR/SSIM for all 299 D1 test images),
computes FLIP (and optionally LPIPS/DISTS) for each method/image pair, and writes
extended results to outputs/phase10_5/perceptual/.

This is more efficient than re-running the full evaluation pipeline.

Usage:
  python tools/phase10_5_add_flip.py \\
      --phase10-eval outputs/phase10/eval/d1_test/ \\
      --manifest outputs/phase10/dataset/test_manifest_d1.jsonl \\
      --models  outputs/phase10/polyphase_npz/*.npz \\
      --output outputs/phase10_5/perceptual/d1_test_track_a/ \\
      --max-images 50
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


BORDER = 8


def load_lr(record: dict) -> np.ndarray | None:
    """Load LR image. Returns float32 HxWx3 [0,1] or None."""
    from PIL import Image
    if "lr_path" in record and record["lr_path"]:
        p = ROOT / record["lr_path"]
        if p.exists():
            return np.asarray(Image.open(str(p)).convert("RGB"), dtype=np.float32) / 255.0
    return None


def load_hr(record: dict) -> np.ndarray | None:
    """Load HR image. Returns float32 HxWx3 [0,1] or None."""
    from PIL import Image
    if "hr_path" in record:
        p = ROOT / record["hr_path"]
        if p.exists():
            return np.asarray(Image.open(str(p)).convert("RGB"), dtype=np.float32) / 255.0
    return None


def apply_method(method_name: str, lr: np.ndarray, models: dict) -> np.ndarray | None:
    """Upscale LR with the named method. Returns float32 HxWx3 [0,1] or None."""
    from evaluation.baselines.fsr1 import bilinear, bicubic, lanczos2, fsr1_easu, fsr1_easu_rcas

    if method_name == "bilinear":
        return bilinear(lr)
    elif method_name == "bicubic":
        return bicubic(lr)
    elif method_name == "lanczos2":
        return lanczos2(lr)
    elif method_name == "fsr1_easu":
        return fsr1_easu(lr)
    elif method_name in ("fsr1_easu_rcas", "fsr1_rcas_moderate"):
        return fsr1_easu_rcas(lr, sharpness=0.3)
    elif method_name in models:
        return _apply_raisr(lr, models[method_name])
    else:
        logger.warning("Unknown method: %s", method_name)
        return None


_MODEL_CACHE: dict[str, object] = {}


def _apply_raisr(lr: np.ndarray, model_path: str) -> np.ndarray | None:
    if model_path not in _MODEL_CACHE:
        from raisr.polyphase.model import load_polyphase_model
        _MODEL_CACHE[model_path] = load_polyphase_model(model_path)
    model = _MODEL_CACHE[model_path]
    from raisr.polyphase.analysis import unified_upscale
    rgb, _, _ = unified_upscale(lr, model)
    return np.asarray(rgb, dtype=np.float32)


def compute_perceptual(ref: np.ndarray, pred: np.ndarray, skip_slow: bool = True) -> dict:
    from evaluation.perceptual.metrics import (
        psnr_luma, psnr_rgb, ssim, flip_ldr,
        lpips_distance, dists_distance,
        edge_rmse, flat_region_rmse, ringing_measure,
        overshoot_undershoot, gradient_error,
    )
    r = {}
    r["psnr_luma"] = psnr_luma(ref, pred, BORDER)
    r["psnr_rgb"] = psnr_rgb(ref, pred, BORDER)
    r["ssim"] = ssim(ref, pred, BORDER)
    r["flip"] = flip_ldr(ref, pred, BORDER)
    if not skip_slow:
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


def load_manifest(manifest_path: str, split: str | None = "test") -> list[dict]:
    records = []
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line.strip())
            if "hr_path" not in d:
                continue
            if split and d.get("split", "") != split:
                continue
            records.append(d)
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Add FLIP to Phase 10 evaluation")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--skip-slow", action="store_true", default=True)
    parser.add_argument("--with-slow", action="store_true",
                        help="Enable LPIPS/DISTS (slow)")
    args = parser.parse_args()

    skip_slow = args.skip_slow and not args.with_slow

    # Build model dict
    models: dict[str, str] = {}
    for mp in args.models:
        name = Path(mp).stem
        models[name] = mp

    methods = ["bilinear", "bicubic", "lanczos2", "fsr1_easu", "fsr1_easu_rcas"] + list(models.keys())
    logger.info("Methods: %s", methods)

    records = load_manifest(args.manifest, args.split)
    if args.max_images:
        records = records[:args.max_images]
    logger.info("Images to evaluate: %d", len(records))

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[dict] = []
    n = len(records)

    for i, rec in enumerate(records):
        image_id = rec.get("image_id", f"img_{i:05d}")
        scene_id = rec.get("scene_id", "")
        seq_id = rec.get("sequence_id", "")

        hr = load_hr(rec)
        if hr is None:
            logger.warning("Cannot load HR for %s", image_id)
            continue

        lr = load_lr(rec)
        if lr is None:
            # Synthesize LR
            H, W = hr.shape[:2]
            from raisr.interpolation import resize
            lr = np.asarray(resize(hr, H // 2, W // 2, "bicubic"), dtype=np.float32)

        row: dict = {
            "image_id": image_id,
            "scene_id": scene_id,
            "sequence_id": seq_id,
            "source": rec.get("dataset", ""),
            "hr_path": rec["hr_path"],
            "split": rec.get("split", ""),
            "track": "A",
        }

        for method in methods:
            t0 = time.perf_counter()
            try:
                pred = apply_method(method, lr, models)
                if pred is None:
                    continue
                if pred.shape[:2] != hr.shape[:2]:
                    from raisr.interpolation import resize
                    pred = np.asarray(resize(pred, hr.shape[0], hr.shape[1], "bilinear"), dtype=np.float32)
                metrics = compute_perceptual(hr, pred, skip_slow=skip_slow)
                metrics["elapsed_s"] = time.perf_counter() - t0
                metrics["status"] = "ok"
            except Exception as e:
                logger.warning("Method %s failed on %s: %s", method, image_id, e)
                metrics = {"status": "failed", "error": str(e)}

            for k, v in metrics.items():
                row[f"{method}_{k}"] = v

        all_results.append(row)

        if (i + 1) % 20 == 0 or i == n - 1:
            logger.info("  Progress: %d/%d", i + 1, n)

    # Write per-image results
    per_image_path = out_dir / "per_image_metrics.json"
    with open(per_image_path, "w") as f:
        json.dump(all_results, f, indent=2, default=lambda x: None if x is None else x)
    logger.info("Wrote %d records to per_image_metrics.json", len(all_results))

    # Compute and write summary
    summary: dict = {}
    for method in methods:
        vals: dict[str, list] = {}
        for row in all_results:
            if row.get(f"{method}_status") == "ok":
                for metric in ["psnr_luma", "psnr_rgb", "ssim", "flip", "lpips", "dists",
                                "edge_rmse", "flat_region_rmse", "ringing", "gradient_error"]:
                    v = row.get(f"{method}_{metric}")
                    if v is not None:
                        vals.setdefault(metric, []).append(v)
        summary[method] = {
            "n": len(vals.get("psnr_luma", [])),
            **{f"{m}_mean": float(np.mean(v)) for m, v in vals.items()},
            **{f"{m}_std": float(np.std(v)) for m, v in vals.items() if m == "psnr_luma"},
            **{f"{m}_median": float(np.median(v)) for m, v in vals.items() if m in ["flip", "psnr_luma"]},
        }

    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Print summary table
    print("\n=== Phase 10.5 Perceptual Evaluation — D1 Test (Track A) ===")
    print(f"{'Method':<25} {'PSNR-Y':>8} {'SSIM':>7} {'FLIP':>7} {'EdgeRMSE':>9} {'N':>5}")
    print("-" * 65)
    for method, s in sorted(summary.items()):
        psnr = f"{s['psnr_luma_mean']:.3f}" if s.get("psnr_luma_mean") else "  N/A "
        ssim_v = f"{s['ssim_mean']:.4f}" if s.get("ssim_mean") else "  N/A "
        flip_v = f"{s['flip_mean']:.4f}" if s.get("flip_mean") else "  N/A "
        edge_v = f"{s.get('edge_rmse_mean', 0):.5f}" if s.get("edge_rmse_mean") else "  N/A "
        n = s.get("n", 0)
        print(f"{method:<25} {psnr:>8} {ssim_v:>7} {flip_v:>7} {edge_v:>9} {n:>5}")

    logger.info("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
