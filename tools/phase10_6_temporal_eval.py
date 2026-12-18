"""
Phase 10.6 — Motion-aware temporal analysis.

For each consecutive frame pair (t-1, t) in a Track B sequence, computes:
  - Reference-aware unwarped temporal residual E_t = (U_t - U_{t-1}) - (H_t - H_{t-1})
  - Mean absolute E_t  (mean_abs_E)
  - 95th-percentile of |E_t|  (p95_abs_E)
  - Raw inter-frame MAD (inter_frame_mad)
  - T-SSIM (temporal SSIM between consecutive upscaled frames)
  - Jitter index (ratio of SR to HR inter-frame difference)

Includes J10-R1 which was missing from the Phase 10.5 temporal table.

Usage:
  python tools/phase10_6_temporal_eval.py \\
      --manifest outputs/phase10_5/dataset/d1_g1_test_manifest.jsonl \\
      --models j10_r1:outputs/phase10/polyphase_npz/j10_r1.npz \\
               j3_r1:outputs/phase10/polyphase_npz/j3_r1.npz \\
               j3_d1:outputs/phase10/polyphase_npz/j3_d1.npz \\
      --output-dir outputs/phase10_6/temporal/ \\
      --max-sequences 5
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import warnings
from collections import defaultdict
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
# Manifest loading
# ---------------------------------------------------------------------------

def load_manifest(manifest_path: str, split: str | None = "test") -> list[dict]:
    records: list[dict] = []
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if "hr_path" not in d:
                continue
            if split and split != "all":
                if d.get("track_b_split", "") != split:
                    continue
            records.append(d)
    return records


def group_into_sequences(records: list[dict]) -> dict[str, list[dict]]:
    """Group manifest records by source_group, preserving provenance order."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        sg = rec.get("source_group") or rec.get("sequence_id") or "unknown"
        groups[sg].append(rec)
    # Sort each group by provenance (which embeds the frame index)
    for sg in groups:
        groups[sg].sort(key=lambda r: r.get("provenance", r.get("image_id", "")))
    return dict(groups)


# ---------------------------------------------------------------------------
# Luma helpers
# ---------------------------------------------------------------------------

def _luma(img: np.ndarray) -> np.ndarray:
    """HxWx3 -> HxW luma (BT.601)."""
    if img.ndim == 3 and img.shape[2] >= 3:
        return 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]
    return img.squeeze()


def _crop(img: np.ndarray, border: int = BORDER) -> np.ndarray:
    if border > 0 and img.shape[0] > 2 * border and img.shape[1] > 2 * border:
        return img[border:-border, border:-border]
    return img


# ---------------------------------------------------------------------------
# Temporal metrics for a consecutive pair
# ---------------------------------------------------------------------------

def temporal_pair_metrics(
    u_prev: np.ndarray,  # U_{t-1}: upscaled frame, HxWx3 float32 [0,1]
    u_curr: np.ndarray,  # U_t
    h_prev: np.ndarray,  # H_{t-1}: HR ground truth
    h_curr: np.ndarray,  # H_t
) -> dict:
    """Compute temporal metrics for one consecutive frame pair."""

    # Crop borders for all images
    u_p = _crop(u_prev, BORDER)
    u_c = _crop(u_curr, BORDER)
    h_p = _crop(h_prev, BORDER)
    h_c = _crop(h_curr, BORDER)

    # Reference-aware temporal residual E_t (luma)
    u_p_l = _luma(u_p); u_c_l = _luma(u_c)
    h_p_l = _luma(h_p); h_c_l = _luma(h_c)

    # E_t = (U_t - U_{t-1}) - (H_t - H_{t-1})
    E_t = (u_c_l - u_p_l) - (h_c_l - h_p_l)
    abs_E = np.abs(E_t)

    mean_abs_E = float(np.mean(abs_E))
    p95_abs_E = float(np.percentile(abs_E, 95))

    # Raw inter-frame MAD: mean(|U_t - U_{t-1}|)
    inter_frame_mad = float(np.mean(np.abs(u_c_l - u_p_l)))

    # HR inter-frame MAD (reference)
    hr_inter_frame_mad = float(np.mean(np.abs(h_c_l - h_p_l)))

    # Jitter index: ratio of SR to HR inter-frame difference
    # > 1 means more temporal change than GT (flicker), < 1 means smoother
    jitter_index = (
        float(inter_frame_mad / hr_inter_frame_mad)
        if hr_inter_frame_mad > 1e-8
        else float("nan")
    )

    # T-SSIM: SSIM between consecutive upscaled frames (luma)
    t_ssim = _ssim_luma(u_p_l, u_c_l)

    return {
        "mean_abs_E": mean_abs_E,
        "p95_abs_E": p95_abs_E,
        "inter_frame_mad": inter_frame_mad,
        "hr_inter_frame_mad": hr_inter_frame_mad,
        "jitter_index": jitter_index,
        "t_ssim": t_ssim,
    }


def _ssim_luma(a: np.ndarray, b: np.ndarray) -> float | None:
    """SSIM between two 2-D luma images."""
    try:
        from skimage.metrics import structural_similarity
        return float(structural_similarity(a, b, data_range=1.0))
    except ImportError:
        pass
    # Fallback: global SSIM
    mu_a = float(np.mean(a)); mu_b = float(np.mean(b))
    sig_a = float(np.std(a)); sig_b = float(np.std(b))
    sig_ab = float(np.mean((a - mu_a) * (b - mu_b)))
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float(
        (2 * mu_a * mu_b + c1) * (2 * sig_ab + c2)
        / ((mu_a ** 2 + mu_b ** 2 + c1) * (sig_a ** 2 + sig_b ** 2 + c2))
    )


# ---------------------------------------------------------------------------
# Per-sequence evaluation
# ---------------------------------------------------------------------------

TemporalMetricKeys = [
    "mean_abs_E", "p95_abs_E", "inter_frame_mad",
    "hr_inter_frame_mad", "jitter_index", "t_ssim",
]


def evaluate_sequence(
    seq_records: list[dict],
    methods: list[str],
    models: dict[str, str],
) -> list[dict]:
    """
    Evaluate a single sequence.

    Returns a list of per-pair rows (each row covers one (t-1, t) pair for all methods).
    """
    if len(seq_records) < 2:
        return []

    # Pre-load all HR and LR for this sequence
    hr_frames: list[np.ndarray | None] = [load_hr(r) for r in seq_records]
    lr_frames: list[np.ndarray | None] = [load_lr(r) for r in seq_records]

    # Pre-compute upscaled frames for each method
    upscaled: dict[str, list[np.ndarray | None]] = {m: [] for m in methods}
    for idx, (rec, lr, hr) in enumerate(zip(seq_records, lr_frames, hr_frames)):
        if lr is None and hr is not None:
            from raisr.interpolation import resize
            H, W = hr.shape[:2]
            lr = np.asarray(resize(hr, H // 2, W // 2, "bicubic"), dtype=np.float32)
        for method in methods:
            if lr is None:
                upscaled[method].append(None)
                continue
            try:
                pred = apply_method(method, lr, models)
                if pred is not None and hr is not None and pred.shape[:2] != hr.shape[:2]:
                    from raisr.interpolation import resize
                    pred = np.asarray(
                        resize(pred, hr.shape[0], hr.shape[1], "bilinear"), dtype=np.float32
                    )
                upscaled[method].append(pred)
            except Exception as exc:
                logger.warning("Method %s frame %d failed: %s", method, idx, exc)
                upscaled[method].append(None)

    pair_rows: list[dict] = []
    sg = seq_records[0].get("source_group", "")

    for t in range(1, len(seq_records)):
        h_prev = hr_frames[t - 1]
        h_curr = hr_frames[t]
        if h_prev is None or h_curr is None:
            continue

        row: dict = {
            "source_group": sg,
            "frame_prev": seq_records[t - 1].get("image_id", ""),
            "frame_curr": seq_records[t].get("image_id", ""),
            "pair_index": t,
        }

        for method in methods:
            u_prev = upscaled[method][t - 1]
            u_curr = upscaled[method][t]
            if u_prev is None or u_curr is None:
                row[f"{method}_status"] = "failed"
                continue
            try:
                metrics = temporal_pair_metrics(u_prev, u_curr, h_prev, h_curr)
                row[f"{method}_status"] = "ok"
                for k, v in metrics.items():
                    row[f"{method}_{k}"] = v
            except Exception as exc:
                logger.warning("Temporal metrics for %s pair %d failed: %s", method, t, exc)
                row[f"{method}_status"] = "error"

        pair_rows.append(row)

    return pair_rows


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate_temporal(
    all_pair_rows: list[dict],
    methods: list[str],
) -> dict[str, dict]:
    """Aggregate temporal metrics across all sequences/pairs."""
    result: dict[str, dict] = {}
    for method in methods:
        ok_rows = [r for r in all_pair_rows if r.get(f"{method}_status") == "ok"]
        entry: dict = {"n_pairs": len(ok_rows)}
        for mk in TemporalMetricKeys:
            vals = [r[f"{method}_{mk}"] for r in ok_rows
                    if r.get(f"{method}_{mk}") is not None
                    and not (isinstance(r[f"{method}_{mk}"], float) and np.isnan(r[f"{method}_{mk}"]))]
            if vals:
                entry[f"{mk}_mean"] = float(np.mean(vals))
                entry[f"{mk}_median"] = float(np.median(vals))
                entry[f"{mk}_std"] = float(np.std(vals))
        result[method] = entry
    return result


def per_sequence_summary(
    all_pair_rows: list[dict],
    methods: list[str],
) -> list[dict]:
    """Per-sequence aggregated temporal metrics."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in all_pair_rows:
        sg = row.get("source_group", "unknown")
        groups[sg].append(row)

    seq_rows: list[dict] = []
    for sg, rows in sorted(groups.items()):
        entry: dict = {"source_group": sg, "n_pairs": len(rows)}
        for method in methods:
            ok_rows = [r for r in rows if r.get(f"{method}_status") == "ok"]
            for mk in TemporalMetricKeys:
                vals = [r[f"{method}_{mk}"] for r in ok_rows
                        if r.get(f"{method}_{mk}") is not None
                        and not (isinstance(r[f"{method}_{mk}"], float) and np.isnan(r[f"{method}_{mk}"]))]
                if vals:
                    entry[f"{method}_{mk}_mean"] = float(np.mean(vals))
        seq_rows.append(entry)
    return seq_rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 10.6 temporal evaluation")
    parser.add_argument(
        "--manifest",
        default="outputs/phase10_5/dataset/d1_g1_test_manifest.jsonl",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=[],
        metavar="ID:PATH",
        help="Model id:path pairs",
    )
    parser.add_argument(
        "--baselines",
        nargs="*",
        default=ALL_BASELINES,
        metavar="BASELINE",
    )
    parser.add_argument(
        "--split",
        default="test",
        help='track_b_split to filter on; use "all" for no filter',
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--max-sequences",
        type=int,
        default=None,
        help="Limit number of sequences for smoke testing",
    )
    args = parser.parse_args()

    # Build model dict
    models: dict[str, str] = {}
    for token in args.models:
        if ":" in token:
            mid, mpath = token.split(":", 1)
            models[mid.strip()] = mpath.strip()
        else:
            models[Path(token).stem] = token

    baselines = args.baselines if "all" not in args.baselines else ALL_BASELINES
    methods = baselines + list(models.keys())
    logger.info("Methods (%d): %s", len(methods), methods)

    records = load_manifest(args.manifest, args.split)
    if not records:
        logger.error("No records found in manifest (split=%s)", args.split)
        return 1
    logger.info("Loaded %d manifest records", len(records))

    sequences = group_into_sequences(records)
    seq_keys = sorted(sequences.keys())
    logger.info("Sequences: %d", len(seq_keys))

    if args.max_sequences:
        seq_keys = seq_keys[: args.max_sequences]
        logger.info("Capped to %d sequences", len(seq_keys))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_pair_rows: list[dict] = []
    for i, sg in enumerate(seq_keys):
        seq_recs = sequences[sg]
        logger.info("  Sequence %d/%d: %s (%d frames)", i + 1, len(seq_keys), sg, len(seq_recs))
        pair_rows = evaluate_sequence(seq_recs, methods, models)
        all_pair_rows.extend(pair_rows)
        logger.info("    -> %d frame pairs processed", len(pair_rows))

    if not all_pair_rows:
        logger.error("No pairs evaluated. Check manifest paths and models.")
        return 1

    # --- Per-pair CSV ---
    csv_fields = ["source_group", "frame_prev", "frame_curr", "pair_index"]
    for m in methods:
        csv_fields.append(f"{m}_status")
        for mk in TemporalMetricKeys:
            csv_fields.append(f"{m}_{mk}")

    per_pair_path = out_dir / "temporal_per_pair.csv"
    with open(per_pair_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for row in all_pair_rows:
            writer.writerow(row)
    logger.info("Wrote %s (%d pairs)", per_pair_path, len(all_pair_rows))

    # --- Per-sequence summary CSV ---
    seq_summary = per_sequence_summary(all_pair_rows, methods)
    seq_csv_path = out_dir / "temporal_per_sequence.csv"
    if seq_summary:
        seq_fields = list(seq_summary[0].keys())
        with open(seq_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=seq_fields, extrasaction="ignore")
            writer.writeheader()
            for row in seq_summary:
                writer.writerow(row)
    logger.info("Wrote %s", seq_csv_path)

    # --- Temporal summary JSON ---
    agg = aggregate_temporal(all_pair_rows, methods)
    summary = {
        "n_sequences": len(seq_keys),
        "n_pairs_total": len(all_pair_rows),
        "methods": agg,
    }
    summary_path = out_dir / "temporal_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Wrote %s", summary_path)

    # --- Console table ---
    print(f"\n=== Phase 10.6 Temporal Evaluation "
          f"({len(seq_keys)} seqs, {len(all_pair_rows)} pairs) ===")
    print(
        f"{'Method':<25} {'mean|E|':>9} {'p95|E|':>9} "
        f"{'Jitter':>8} {'T-SSIM':>8} {'N_pairs':>8}"
    )
    print("-" * 75)
    for method in methods:
        s = agg.get(method, {})
        mae = f"{s['mean_abs_E_mean']:.5f}" if "mean_abs_E_mean" in s else "    N/A"
        p95 = f"{s['p95_abs_E_mean']:.5f}" if "p95_abs_E_mean" in s else "    N/A"
        ji = f"{s['jitter_index_mean']:.4f}" if "jitter_index_mean" in s else "   N/A"
        tssim = f"{s['t_ssim_mean']:.4f}" if "t_ssim_mean" in s else "   N/A"
        np_val = s.get("n_pairs", 0)
        print(f"{method:<25} {mae:>9} {p95:>9} {ji:>8} {tssim:>8} {np_val:>8}")

    logger.info("Done. Outputs in %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
