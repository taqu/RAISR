"""
Stage 10.5.11 — Temporal stability evaluation.

Evaluates inter-frame consistency across GameIR video sequences.
Runs each SR method on consecutive frames within a scene and measures
frame-to-frame flicker and jitter index vs. HR reference.

Usage:
  python tools/phase10_5_temporal_eval.py \\
      --manifest outputs/phase10/dataset/test_manifest_d1.jsonl \\
      --models outputs/phase10/polyphase_npz/*.npz \\
      --output outputs/phase10_5/temporal/ \\
      --max-sequences 10 \\
      --frames-per-seq 8
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BORDER = 8


def load_records(manifest_path: str, split: str | None = "test") -> list[dict]:
    records = []
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line.strip())
            if "hr_path" not in d:
                continue
            if split and d.get("split", "") != split and d.get("track_b_split", "") != split:
                continue
            records.append(d)
    return records


def group_by_sequence(records: list[dict]) -> dict[str, list[dict]]:
    """Group records by source_group (scene__sequence)."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        key = rec.get("source_group") or rec.get("scene_id", "unknown")
        groups[key].append(rec)
    # Sort each group by hr_path to get temporal order
    for key in groups:
        groups[key].sort(key=lambda r: r["hr_path"])
    return dict(groups)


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


_MODEL_CACHE: dict[str, object] = {}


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
    elif method in ("fsr1_easu_rcas", "fsr1_rcas_moderate"):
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


def evaluate_sequence(
    seq_records: list[dict],
    methods: list[str],
    models: dict,
    max_frames: int,
) -> dict:
    """Evaluate temporal stability for one sequence."""
    from evaluation.temporal.stability import evaluate_sequence as eval_seq

    seq_records = seq_records[:max_frames]
    hr_frames_all: list[np.ndarray] = []
    lr_frames_all: list[np.ndarray] = []

    for rec in seq_records:
        hr = load_hr(rec)
        lr = load_lr(rec)
        if hr is None or lr is None:
            continue
        hr_frames_all.append(hr)
        lr_frames_all.append(lr)

    if len(hr_frames_all) < 2:
        return {"error": "insufficient frames"}

    result: dict = {
        "n_frames": len(hr_frames_all),
        "methods": {},
    }

    for method in methods:
        try:
            sr_frames = []
            for lr in lr_frames_all:
                sr = apply_method(method, lr, models)
                if sr is None:
                    break
                # Ensure same size as HR
                if sr.shape[:2] != hr_frames_all[0].shape[:2]:
                    from PIL import Image
                    H, W = hr_frames_all[0].shape[:2]
                    sr_pil = Image.fromarray((sr * 255).clip(0, 255).astype(np.uint8))
                    sr_pil = sr_pil.resize((W, H), Image.BILINEAR)
                    sr = np.asarray(sr_pil, dtype=np.float32) / 255.0
                sr_frames.append(sr)

            if len(sr_frames) < 2:
                result["methods"][method] = {"error": "failed"}
                continue

            metrics = eval_seq(sr_frames, hr_frames_all, border=BORDER)
            result["methods"][method] = {
                "mean_mad": metrics["frame_difference"].get("mean_mad"),
                "mean_tssim": metrics["temporal_ssim"].get("mean_tssim"),
                "mean_jitter_index": metrics.get("jitter_index", {}).get("mean_jitter_index"),
                "mean_msd": metrics["frame_difference"].get("mean_msd"),
            }
        except Exception as e:
            logger.warning("Method %s failed: %s", method, e)
            result["methods"][method] = {"error": str(e)}

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 10.5 temporal stability evaluation")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-sequences", type=int, default=10)
    parser.add_argument("--frames-per-seq", type=int, default=8)
    args = parser.parse_args()

    models: dict[str, str] = {}
    for mp in args.models:
        models[Path(mp).stem] = mp

    methods = ["bilinear", "bicubic", "lanczos2", "fsr1_easu", "fsr1_easu_rcas"] + list(models.keys())
    logger.info("Methods: %s", methods)

    records = load_records(args.manifest, args.split)
    logger.info("Test records: %d", len(records))

    groups = group_by_sequence(records)
    logger.info("Sequences: %d", len(groups))

    # Pick sequences with enough frames
    seq_keys = [k for k, v in groups.items() if len(v) >= args.frames_per_seq]
    seq_keys = seq_keys[:args.max_sequences]
    logger.info("Evaluating %d sequences (%d frames each)", len(seq_keys), args.frames_per_seq)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[dict] = []
    for i, key in enumerate(seq_keys):
        logger.info("  Sequence %d/%d: %s", i + 1, len(seq_keys), key)
        seq_records = groups[key]
        result = evaluate_sequence(seq_records, methods, models, args.frames_per_seq)
        result["sequence_id"] = key
        all_results.append(result)

    # Write per-sequence results
    with open(out_dir / "temporal_per_sequence.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # Aggregate summary
    summary: dict[str, dict] = {}
    for method in methods:
        mads, tssims, jitters = [], [], []
        for r in all_results:
            m = r.get("methods", {}).get(method, {})
            if isinstance(m, dict) and "error" not in m:
                if m.get("mean_mad") is not None:
                    mads.append(m["mean_mad"])
                if m.get("mean_tssim") is not None:
                    tssims.append(m["mean_tssim"])
                if m.get("mean_jitter_index") is not None:
                    jitters.append(m["mean_jitter_index"])
        summary[method] = {
            "n_sequences": len(mads),
            "mean_mad": float(np.mean(mads)) if mads else None,
            "mean_tssim": float(np.mean(tssims)) if tssims else None,
            "mean_jitter_index": float(np.mean(jitters)) if jitters else None,
        }

    with open(out_dir / "temporal_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Print summary
    print("\n=== Temporal Stability — D1 Test ===")
    print(f"{'Method':<25} {'MAD (flicker)':>14} {'T-SSIM':>8} {'Jitter':>8} {'N':>5}")
    print("-" * 70)
    for method, s in sorted(summary.items()):
        mad = f"{s['mean_mad']:.6f}" if s.get("mean_mad") else "  N/A"
        ts = f"{s['mean_tssim']:.4f}" if s.get("mean_tssim") else "  N/A"
        ji = f"{s['mean_jitter_index']:.3f}" if s.get("mean_jitter_index") else "  N/A"
        n = s.get("n_sequences", 0)
        print(f"{method:<25} {mad:>14} {ts:>8} {ji:>8} {n:>5}")

    logger.info("Done. Results in %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
