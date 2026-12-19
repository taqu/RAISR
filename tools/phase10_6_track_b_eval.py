"""
Phase 10.6 — Track B Evaluation Runner (town08 held-out test set).

Loads the v3 manifest (d1_g1_test_manifest.jsonl), filters by track_b_split,
runs all primary + G1 candidate models and baselines, and writes per-frame CSV
plus summary JSON.

Usage:
  python tools/phase10_6_track_b_eval.py \\
      --manifest outputs/phase10_5/dataset/d1_g1_test_manifest.jsonl \\
      --models j10_r1:outputs/phase10/polyphase_npz/j10_r1.npz \\
               j3_r1:outputs/phase10/polyphase_npz/j3_r1.npz \\
               j3_d1:outputs/phase10/polyphase_npz/j3_d1.npz \\
      --output-dir outputs/phase10_6/track_b/ \\
      --max-images 20
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BORDER = 8

ALL_BASELINES = ["bilinear", "bicubic", "lanczos2", "fsr1_easu", "fsr1_easu_rcas"]


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------

def load_image(path: Path) -> np.ndarray | None:
    """Load image as float32 HxWx3 [0,1]."""
    try:
        from PIL import Image
        return np.asarray(Image.open(str(path)).convert("RGB"), dtype=np.float32) / 255.0
    except Exception as e:
        logger.warning("Cannot load %s: %s", path, e)
        return None


def load_lr(record: dict) -> np.ndarray | None:
    if record.get("lr_path"):
        p = ROOT / record["lr_path"]
        if p.exists():
            return load_image(p)
    return None


def load_hr(record: dict) -> np.ndarray | None:
    if record.get("hr_path"):
        p = ROOT / record["hr_path"]
        if p.exists():
            return load_image(p)
    return None


# ---------------------------------------------------------------------------
# Upscaling
# ---------------------------------------------------------------------------

_MODEL_CACHE: dict[str, object] = {}


def _apply_raisr(lr: np.ndarray, model_path: str) -> np.ndarray | None:
    if model_path not in _MODEL_CACHE:
        from raisr.polyphase.model import load_polyphase_model
        _MODEL_CACHE[model_path] = load_polyphase_model(model_path)
    model = _MODEL_CACHE[model_path]
    from raisr.polyphase.analysis import unified_upscale
    rgb, _, _ = unified_upscale(lr, model)
    return np.asarray(rgb, dtype=np.float32)


def apply_method(method_name: str, lr: np.ndarray, models: dict[str, str]) -> np.ndarray | None:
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


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

_PERCEPTUAL_MAX_DIM = 512  # downsample to this before LPIPS/DISTS (standard practice; ~25x faster on CPU)


def _downsample_for_perceptual(img: np.ndarray) -> np.ndarray:
    """Crop border and downsample to _PERCEPTUAL_MAX_DIM for LPIPS/DISTS."""
    cropped = img[BORDER:-BORDER, BORDER:-BORDER]
    h, w = cropped.shape[:2]
    if max(h, w) <= _PERCEPTUAL_MAX_DIM:
        return cropped
    scale = _PERCEPTUAL_MAX_DIM / max(h, w)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    from PIL import Image as _PIL_Image
    return np.asarray(
        _PIL_Image.fromarray((cropped * 255).astype(np.uint8)).resize((new_w, new_h), _PIL_Image.BILINEAR),
        dtype=np.float32,
    ) / 255.0


def compute_metrics(ref: np.ndarray, pred: np.ndarray) -> dict:
    from evaluation.perceptual.metrics import (
        psnr_luma, ssim, flip_ldr, edge_rmse, lpips_distance, dists_distance,
    )
    r: dict = {}
    r["psnr_y"] = psnr_luma(ref, pred, BORDER)
    r["ssim"] = ssim(ref, pred, BORDER)
    r["flip"] = flip_ldr(ref, pred, BORDER)
    r["edge_rmse"] = edge_rmse(ref, pred, BORDER)
    # Downsample to _PERCEPTUAL_MAX_DIM for perceptual metrics (border already applied)
    ref_p = _downsample_for_perceptual(ref)
    pred_p = _downsample_for_perceptual(pred)
    r["lpips"] = lpips_distance(ref_p, pred_p, border=0)
    r["dists"] = dists_distance(ref_p, pred_p, border=0)
    return r


# ---------------------------------------------------------------------------
# Manifest loading
# ---------------------------------------------------------------------------

def load_manifest(manifest_path: str, split: str | None = "test") -> list[dict]:
    """Load v3 manifest, filtering by track_b_split."""
    records: list[dict] = []
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            # Skip header / metadata lines (they lack hr_path)
            if "hr_path" not in d:
                continue
            if split and split != "all":
                if d.get("track_b_split", "") != split:
                    continue
            records.append(d)
    return records


# ---------------------------------------------------------------------------
# Sequence-weighted aggregation
# ---------------------------------------------------------------------------

def sequence_weighted_mean(rows: list[dict], metric: str, method: str) -> float | None:
    """Compute sequence-weighted mean: average over sequences of per-sequence means."""
    from collections import defaultdict
    groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        sg = row.get("source_group", row.get("sequence_id", "unknown"))
        val = row.get(f"{method}_{metric}")
        if val is not None:
            groups[sg].append(val)
    if not groups:
        return None
    seq_means = [np.mean(vals) for vals in groups.values() if vals]
    return float(np.mean(seq_means)) if seq_means else None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 10.6 Track B evaluation runner")
    parser.add_argument(
        "--manifest",
        default="outputs/phase10_5/dataset/d1_g1_test_manifest.jsonl",
        help="Path to v3 manifest JSONL",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=[],
        metavar="ID:PATH",
        help="Model id:path pairs, e.g. j3_d1:outputs/phase10/polyphase_npz/j3_d1.npz",
    )
    parser.add_argument(
        "--baselines",
        nargs="*",
        default=ALL_BASELINES,
        choices=ALL_BASELINES + ["all"],
        metavar="BASELINE",
        help="Baselines to include (default: all)",
    )
    parser.add_argument(
        "--split",
        default="test",
        help='track_b_split value to filter on. Use "all" to include every entry.',
    )
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--max-images", type=int, default=None, help="Cap for smoke testing")
    args = parser.parse_args()

    # Build model dict from id:path pairs
    models: dict[str, str] = {}
    for token in args.models:
        if ":" in token:
            mid, mpath = token.split(":", 1)
            models[mid.strip()] = mpath.strip()
        else:
            # Bare path: use stem as id
            models[Path(token).stem] = token

    # Resolve baselines
    baselines = args.baselines
    if "all" in baselines:
        baselines = ALL_BASELINES

    methods = baselines + list(models.keys())
    logger.info("Methods (%d): %s", len(methods), methods)

    records = load_manifest(args.manifest, args.split)
    if not records:
        logger.error("No records found in manifest (split=%s). Check track_b_split field.", args.split)
        return 1
    if args.max_images:
        records = records[: args.max_images]
    logger.info("Frames to evaluate: %d", len(records))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- CSV columns ---
    metric_names = ["psnr_y", "ssim", "flip", "edge_rmse", "lpips", "dists"]
    csv_columns = [
        "image_id", "source_group", "scene_id", "sequence_id",
        "town", "track_b_split", "hr_path",
    ]
    for m in methods:
        for mn in metric_names:
            csv_columns.append(f"{m}_{mn}")
        csv_columns.append(f"{m}_elapsed_s")
        csv_columns.append(f"{m}_status")

    per_frame_path = out_dir / "per_frame.csv"
    all_rows: list[dict] = []

    with open(per_frame_path, "w", newline="", encoding="utf-8") as csvf:
        writer = csv.DictWriter(csvf, fieldnames=csv_columns, extrasaction="ignore")
        writer.writeheader()

        n = len(records)
        for i, rec in enumerate(records):
            image_id = rec.get("image_id", f"img_{i:05d}")
            row: dict = {
                "image_id": image_id,
                "source_group": rec.get("source_group", ""),
                "scene_id": rec.get("scene_id", ""),
                "sequence_id": rec.get("sequence_id", ""),
                "town": rec.get("town", ""),
                "track_b_split": rec.get("track_b_split", ""),
                "hr_path": rec.get("hr_path", ""),
            }

            hr = load_hr(rec)
            if hr is None:
                logger.warning("Cannot load HR for %s — skipping", image_id)
                continue

            lr = load_lr(rec)
            if lr is None:
                logger.warning("No LR found for %s — synthesising from HR", image_id)
                from raisr.interpolation import resize
                H, W = hr.shape[:2]
                lr = np.asarray(resize(hr, H // 2, W // 2, "bicubic"), dtype=np.float32)

            for method in methods:
                t0 = time.perf_counter()
                try:
                    pred = apply_method(method, lr, models)
                    if pred is None:
                        row[f"{method}_status"] = "no_output"
                        continue
                    if pred.shape[:2] != hr.shape[:2]:
                        from raisr.interpolation import resize
                        pred = np.asarray(
                            resize(pred, hr.shape[0], hr.shape[1], "bilinear"),
                            dtype=np.float32,
                        )
                    metrics = compute_metrics(hr, pred)
                    elapsed = time.perf_counter() - t0
                    row[f"{method}_status"] = "ok"
                    row[f"{method}_elapsed_s"] = round(elapsed, 4)
                    for mn, v in metrics.items():
                        row[f"{method}_{mn}"] = v
                except Exception as exc:
                    logger.warning("Method %s failed on %s: %s", method, image_id, exc)
                    row[f"{method}_status"] = "failed"

            writer.writerow(row)
            all_rows.append(row)

            if (i + 1) % 20 == 0 or i == n - 1:
                logger.info("  Progress %d/%d", i + 1, n)

    logger.info("Wrote per_frame.csv with %d rows", len(all_rows))

    # --- Summary JSON ---
    summary: dict = {"n_frames": len(all_rows), "methods": {}}
    for method in methods:
        ok_rows = [r for r in all_rows if r.get(f"{method}_status") == "ok"]
        entry: dict = {"n": len(ok_rows)}
        for mn in metric_names:
            vals = [r[f"{method}_{mn}"] for r in ok_rows if r.get(f"{method}_{mn}") is not None]
            if vals:
                entry[f"{mn}_mean"] = float(np.mean(vals))
                entry[f"{mn}_median"] = float(np.median(vals))
                entry[f"{mn}_std"] = float(np.std(vals))
            # Sequence-weighted mean
            sw = sequence_weighted_mean(all_rows, mn, method)
            if sw is not None:
                entry[f"{mn}_seq_weighted_mean"] = sw
        summary["methods"][method] = entry

    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Wrote summary.json")

    # --- Console table ---
    print(f"\n=== Phase 10.6 Track B Evaluation (split={args.split}, n={len(all_rows)}) ===")
    print(f"{'Method':<25} {'PSNR-Y':>8} {'SSIM':>7} {'FLIP':>7} {'EdgeRMSE':>10} {'LPIPS':>7} {'DISTS':>7} {'N':>5}")
    print("-" * 85)
    for method in methods:
        s = summary["methods"].get(method, {})
        psnr = f"{s['psnr_y_mean']:.3f}" if "psnr_y_mean" in s else "   N/A"
        ssim_v = f"{s['ssim_mean']:.4f}" if "ssim_mean" in s else "  N/A"
        flip_v = f"{s['flip_mean']:.4f}" if "flip_mean" in s else "  N/A"
        edge_v = f"{s['edge_rmse_mean']:.5f}" if "edge_rmse_mean" in s else "    N/A"
        lp_v = f"{s['lpips_mean']:.4f}" if "lpips_mean" in s else "  N/A"
        di_v = f"{s['dists_mean']:.4f}" if "dists_mean" in s else "  N/A"
        n = s.get("n", 0)
        print(f"{method:<25} {psnr:>8} {ssim_v:>7} {flip_v:>7} {edge_v:>10} {lp_v:>7} {di_v:>7} {n:>5}")

    logger.info("Done. Outputs in %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
