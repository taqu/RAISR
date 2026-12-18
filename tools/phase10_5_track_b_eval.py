"""
Phase 10.5 — Track B evaluation: town-disjoint generalization.

Evaluates G1 models (trained on towns 01-06) on the held-out town08 test set.
Measures out-of-distribution generalization vs. Track A (frame-disjoint).

Usage:
  python tools/phase10_5_track_b_eval.py \\
      --manifest outputs/phase10_5/dataset/d1_g1_test_manifest.jsonl \\
      --models outputs/phase10_5/models/polyphase_npz/*.npz \\
              outputs/phase10/polyphase_npz/*.npz \\
      --output outputs/phase10_5/perceptual/d1_test_track_b/ \\
      --max-images 100
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BORDER = 8


def load_manifest(path: str, split: str | None = "test") -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line.strip())
            if "hr_path" not in d:
                continue
            # Accept any record from G1 manifests (they use track_b_split)
            if split:
                tsplit = d.get("split", "") or d.get("track_b_split", "")
                if tsplit not in (split, ""):
                    continue
            records.append(d)
    return records


def load_hr(rec: dict) -> np.ndarray | None:
    from PIL import Image
    p = ROOT / rec["hr_path"]
    if p.exists():
        return np.asarray(Image.open(str(p)).convert("RGB"), dtype=np.float32) / 255.0
    return None


def load_lr(rec: dict) -> np.ndarray | None:
    from PIL import Image
    if "lr_path" in rec:
        p = ROOT / rec["lr_path"]
        if p.exists():
            return np.asarray(Image.open(str(p)).convert("RGB"), dtype=np.float32) / 255.0
    return None


_MODEL_CACHE: dict = {}


def apply_method(method: str, lr: np.ndarray, models: dict) -> np.ndarray | None:
    from evaluation.baselines.fsr1 import bilinear, bicubic, lanczos2, fsr1_easu, fsr1_easu_rcas
    if method == "bilinear":
        return bilinear(lr)
    elif method == "bicubic":
        return bicubic(lr)
    elif method == "lanczos2":
        return lanczos2(lr)
    elif method == "fsr1_easu":
        return fsr1_easu(lr)
    elif method in ("fsr1_easu_rcas",):
        return fsr1_easu_rcas(lr, sharpness=0.3)
    elif method in models:
        mp = models[method]
        if mp not in _MODEL_CACHE:
            from raisr.polyphase.model import load_polyphase_model
            _MODEL_CACHE[mp] = load_polyphase_model(mp)
        from raisr.polyphase.analysis import unified_upscale
        rgb, _, _ = unified_upscale(lr, _MODEL_CACHE[mp])
        return np.asarray(rgb, dtype=np.float32)
    return None


def compute_metrics(ref: np.ndarray, pred: np.ndarray, skip_slow: bool = True) -> dict:
    from evaluation.perceptual.metrics import psnr_luma, psnr_rgb, ssim, flip_ldr, edge_rmse
    r = {}
    r["psnr_luma"] = psnr_luma(ref, pred, BORDER)
    r["psnr_rgb"] = psnr_rgb(ref, pred, BORDER)
    r["ssim"] = ssim(ref, pred, BORDER)
    r["flip"] = flip_ldr(ref, pred, BORDER)
    r["edge_rmse"] = edge_rmse(ref, pred, BORDER)
    return r


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 10.5 Track B evaluation")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", default=None,
                        help="filter by split field (default: accept all)")
    parser.add_argument("--max-images", type=int, default=None)
    args = parser.parse_args()

    models: dict[str, str] = {}
    for mp in args.models:
        models[Path(mp).stem] = mp

    methods = ["bilinear", "bicubic", "lanczos2", "fsr1_easu", "fsr1_easu_rcas"] + list(models.keys())
    logger.info("Methods: %s", methods)

    records = load_manifest(args.manifest, args.split)
    if args.max_images:
        records = records[:args.max_images]
    logger.info("Images: %d", len(records))

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[dict] = []
    for i, rec in enumerate(records):
        image_id = rec.get("image_id", f"img_{i:05d}")
        hr = load_hr(rec)
        lr = load_lr(rec)
        if hr is None or lr is None:
            continue

        row: dict = {
            "image_id": image_id,
            "scene_id": rec.get("scene_id", ""),
            "town": rec.get("town", ""),
            "track_b_split": rec.get("track_b_split", ""),
            "hr_path": rec["hr_path"],
        }

        for method in methods:
            t0 = time.perf_counter()
            try:
                pred = apply_method(method, lr, models)
                if pred is None:
                    continue
                if pred.shape[:2] != hr.shape[:2]:
                    from PIL import Image
                    H, W = hr.shape[:2]
                    pred_pil = Image.fromarray((pred * 255).clip(0, 255).astype(np.uint8))
                    pred = np.asarray(pred_pil.resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0
                metrics = compute_metrics(hr, pred)
                metrics["elapsed_s"] = time.perf_counter() - t0
                metrics["status"] = "ok"
            except Exception as e:
                logger.warning("Method %s failed on %s: %s", method, image_id, e)
                metrics = {"status": "failed", "error": str(e)}

            for k, v in metrics.items():
                row[f"{method}_{k}"] = v

        all_results.append(row)
        if (i + 1) % 20 == 0 or i == len(records) - 1:
            logger.info("  Progress: %d/%d", i + 1, len(records))

    # Write per-image results
    with open(out_dir / "per_image_metrics.json", "w") as f:
        json.dump(all_results, f, indent=2, default=lambda x: None)

    # Compute summary
    summary: dict = {}
    for method in methods:
        vals: dict[str, list] = {}
        for row in all_results:
            if row.get(f"{method}_status") == "ok":
                for m in ["psnr_luma", "psnr_rgb", "ssim", "flip", "edge_rmse"]:
                    v = row.get(f"{method}_{m}")
                    if v is not None:
                        vals.setdefault(m, []).append(v)
        summary[method] = {
            "n": len(vals.get("psnr_luma", [])),
            **{f"{m}_mean": float(np.mean(v)) for m, v in vals.items()},
            **{f"{m}_std": float(np.std(v)) for m, v in vals.items() if m == "psnr_luma"},
        }

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Print
    print("\n=== Track B Evaluation (Town-Disjoint, town08 test) ===")
    print(f"{'Method':<25} {'PSNR-Y':>8} {'SSIM':>7} {'FLIP':>8} {'N':>5}")
    print("-" * 60)
    for m, s in sorted(summary.items(), key=lambda x: -(x[1].get("psnr_luma_mean") or 0)):
        if s.get("n", 0) == 0:
            continue
        psnr = f"{s['psnr_luma_mean']:.3f}" if s.get("psnr_luma_mean") else " N/A"
        ssim_v = f"{s['ssim_mean']:.4f}" if s.get("ssim_mean") else " N/A"
        flip_v = f"{s['flip_mean']:.5f}" if s.get("flip_mean") else " N/A"
        print(f"{m:<25} {psnr:>8} {ssim_v:>7} {flip_v:>8} {s['n']:>5}")

    logger.info("Done. Results in %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
