"""Stage F: Feature ablation study.

Trains 8 models with different feature combinations (angle, strength, coherence).
Uses S25 kernel, S3 solver, and existing dataset.

Usage:
    python experiments/phase5/run_feature_ablation.py \\
        --config configs/phase5/experiments/feature_ablation.toml \\
        --dataset outputs/phase5/datasets/r1_synthetic \\
        --output outputs/phase5/feature_ablation
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

try:
    import tomllib
except ImportError:
    import tomli as tomllib  # type: ignore[no-redef]

from raisr.dataset import load_manifest, load_pair, select_entries
from raisr.evaluation.dc_response import dc_error
from raisr.polyphase.accumulator import PolyAccumulator
from raisr.polyphase.config import (
    PolySolverSpec,
    load_polyphase_config,
    resolve_thresholds,
)
from raisr.polyphase.trainer import accumulate_image, solve_accumulator



ABLATIONS = [
    {"id": "F_all",              "angle_bins": 8, "strength_bins": 3, "coherence_bins": 2},
    {"id": "F_angle_strength",   "angle_bins": 8, "strength_bins": 3, "coherence_bins": 1},
    {"id": "F_angle_coherence",  "angle_bins": 8, "strength_bins": 1, "coherence_bins": 2},
    {"id": "F_strength_coherence","angle_bins": 1, "strength_bins": 3, "coherence_bins": 2},
    {"id": "F_angle_only",       "angle_bins": 8, "strength_bins": 1, "coherence_bins": 1},
    {"id": "F_strength_only",    "angle_bins": 1, "strength_bins": 3, "coherence_bins": 1},
    {"id": "F_coherence_only",   "angle_bins": 1, "strength_bins": 1, "coherence_bins": 2},
    {"id": "F_none",             "angle_bins": 1, "strength_bins": 1, "coherence_bins": 1},
]


def build_config(base_cfg, angle_bins, strength_bins, coherence_bins):
    old_f = base_cfg.features
    # For 1-bin configs, thresholds must be empty
    # For multi-bin configs, calibrate or use existing thresholds
    if strength_bins == 1:
        s_thr = ()
    elif strength_bins == 3:
        s_thr = old_f.strength_thresholds
    else:
        # 2 bins: use 1 threshold (the median of existing two)
        s_thr = ((old_f.strength_thresholds[0] + old_f.strength_thresholds[1]) / 2,)
    if coherence_bins == 1:
        c_thr = ()
    else:
        c_thr = old_f.coherence_thresholds

    new_f = dataclasses.replace(
        old_f,
        angle_bins=angle_bins,
        strength_bins=strength_bins,
        coherence_bins=coherence_bins,
        strength_thresholds=tuple(s_thr),
        coherence_thresholds=tuple(c_thr),
    )
    new_solver = dataclasses.replace(base_cfg.solver, mode="prior", prior_strength=1e-3,
                                     dc=True)
    return dataclasses.replace(base_cfg, features=new_f, solver=new_solver)


def evaluate_on_split(weights, model_cfg, dataset_dir, split, border=4):
    from raisr.color import rgb_to_ycbcr
    from raisr.metrics import evaluate_pair
    from raisr.polyphase.color import reconstruct_rgb
    from raisr.polyphase.coordinates import interleave_phases
    from raisr.polyphase.features import compute_hashes
    from raisr.polyphase.inference import PolyphaseOptions, filter_polyphase

    opts = PolyphaseOptions(backend="vectorized")
    manifest = load_manifest(dataset_dir)
    entries = select_entries(manifest, split)
    psnr_luma, ssim_luma, psnr_rgb = [], [], []
    for e in entries:
        lr, hr = load_pair(dataset_dir, e, 2)
        ycc = rgb_to_ycbcr(lr)
        lr_luma = ycc[..., 0]
        hmap, _, _ = compute_hashes(lr_luma, model_cfg)
        fs = model_cfg.filter.size
        phases = filter_polyphase(lr_luma, hmap, weights, fs, opts.tile_rows)
        out_luma = interleave_phases(phases)
        pred_rgb = reconstruct_rgb(out_luma, ycc[..., 1], ycc[..., 2], opts.tile_rows)
        eff = max(0, min(border, (min(hr.shape[:2]) - 8) // 2))
        res = evaluate_pair(pred_rgb, hr.astype(np.float64), eff)
        psnr_luma.append(res["luma_border"]["psnr"])
        ssim_luma.append(res["luma_border"]["ssim"])
        psnr_rgb.append(res["rgb_border"]["psnr"])
    return {
        "psnr_luma": round(float(np.mean(psnr_luma)), 4),
        "ssim_luma": round(float(np.mean(ssim_luma)), 6),
        "psnr_rgb": round(float(np.mean(psnr_rgb)), 4),
        "n_images": len(entries),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="outputs/phase5/datasets/r1_synthetic")
    ap.add_argument("--base-config", default="configs/phase5/profiles/r1_reference.toml")
    ap.add_argument("--thresholds", default="outputs/phase5/reference/r1/thresholds.json")
    ap.add_argument("--output", default="outputs/phase5/feature_ablation")
    ap.add_argument("--split", default="test")
    args = ap.parse_args(argv)

    dataset_dir = Path(args.dataset)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = load_polyphase_config(args.base_config, need_thresholds=False)
    base_cfg = resolve_thresholds(base_cfg, args.thresholds)

    manifest = load_manifest(dataset_dir)
    train_entries = select_entries(manifest, "train")

    rows = []
    for abl in ABLATIONS:
        abl_id = abl["id"]
        A, S, C = abl["angle_bins"], abl["strength_bins"], abl["coherence_bins"]
        H = A * S * C
        print(f"\n  {abl_id}: angle={A} strength={S} coherence={C} hash={H}")

        cfg = build_config(base_cfg, A, S, C)
        acc = PolyAccumulator(H, cfg.taps, "lr_pixel")
        rng = np.random.default_rng(42)
        for e in train_entries:
            lr, hr = load_pair(dataset_dir, e, 2)
            accumulate_image(acc, lr, hr, cfg, rng)
        print(f"    accumulated {acc.images} images, {acc.accepted} samples")

        weights, stats = solve_accumulator(acc, cfg)
        dc = dc_error(weights)
        dc_fp64 = float(dc.global_max_abs_dev)
        dc_fp32 = float(dc_error(weights.astype(np.float32)).global_max_abs_dev)

        metrics = evaluate_on_split(weights, cfg, dataset_dir, args.split)
        print(f"    psnr_luma={metrics['psnr_luma']:.4f} dc_fp64={dc_fp64:.3e}")

        # Save weights
        abl_dir = out_dir / abl_id
        abl_dir.mkdir(exist_ok=True)
        np.save(str(abl_dir / "weights.npy"), weights.astype(np.float32))

        rows.append({
            "ablation_id": abl_id,
            "angle_bins": A,
            "strength_bins": S,
            "coherence_bins": C,
            "hash_count": H,
            "solver": "S3 (prior+dc)",
            "psnr_luma": metrics["psnr_luma"],
            "ssim_luma": metrics["ssim_luma"],
            "psnr_rgb": metrics["psnr_rgb"],
            "dc_residual_fp32": f"{dc_fp32:.6e}",
            "dc_residual_fp64": f"{dc_fp64:.6e}",
            "n_images": metrics["n_images"],
        })

    # Write CSV
    csv_path = out_dir / "quality_metrics.csv"
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"\nWrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
