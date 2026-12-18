"""
Stage 10.5.12 — Metric disagreement analysis.

Identifies cases where metrics disagree:
  - PSNR improves but FLIP worsens
  - PSNR worsens but FLIP improves
  - R1 vs D1 perception-distortion trade-off examples
  - Methods with high PSNR but poor FLIP
  - Methods with low PSNR but good FLIP

Usage:
  python tools/phase10_5_metric_disagreement.py \\
      --results outputs/phase10_5/perceptual/d1_test_track_a/per_image_metrics.json \\
      --reference bicubic \\
      --output outputs/phase10_5/perceptual/d1_test_track_a/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "tools"))

logger_info = print


def load_results(path: str) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def find_disagreements(
    results: list[dict],
    methods: list[str],
    reference: str,
) -> dict:
    """Find cases where PSNR and FLIP disagree relative to reference."""

    disagreements: list[dict] = []
    psnr_flip_agree = 0
    psnr_flip_disagree = 0

    for row in results:
        image_id = row.get("image_id", "")
        ref_psnr = row.get(f"{reference}_psnr_luma")
        ref_flip = row.get(f"{reference}_flip")
        if ref_psnr is None or ref_flip is None:
            continue

        for method in methods:
            if method == reference:
                continue
            m_psnr = row.get(f"{method}_psnr_luma")
            m_flip = row.get(f"{method}_flip")
            if m_psnr is None or m_flip is None:
                continue

            psnr_better = m_psnr > ref_psnr
            flip_better = m_flip < ref_flip  # FLIP: lower is better

            dpsnr = m_psnr - ref_psnr
            dflip = m_flip - ref_flip

            if psnr_better == flip_better:
                psnr_flip_agree += 1
            else:
                psnr_flip_disagree += 1
                # Only log large disagreements
                if abs(dpsnr) > 0.5 or abs(dflip) > 0.01:
                    disagreements.append({
                        "image_id": image_id,
                        "scene_id": row.get("scene_id", ""),

                        "method": method,
                        "reference": reference,
                        "psnr_delta": round(dpsnr, 4),
                        "flip_delta": round(dflip, 5),
                        "psnr_direction": "better" if psnr_better else "worse",
                        "flip_direction": "better" if flip_better else "worse",
                        "type": (
                            "psnr_up_flip_down" if (psnr_better and not flip_better) else
                            "psnr_down_flip_up"
                        ),
                    })

    # Sort by magnitude of disagreement
    disagreements.sort(key=lambda x: abs(x["psnr_delta"]) + abs(x["flip_delta"]) * 10, reverse=True)

    return {
        "psnr_flip_agreement_rate": psnr_flip_agree / max(1, psnr_flip_agree + psnr_flip_disagree),
        "psnr_flip_agree": psnr_flip_agree,
        "psnr_flip_disagree": psnr_flip_disagree,
        "top_disagreements": disagreements[:20],
    }


def compute_method_stats(
    results: list[dict],
    methods: list[str],
) -> dict:
    """Compute paired statistics for each method relative to bilinear."""
    stats: dict[str, Any] = {}

    for method in methods:
        psnr_vals = []
        flip_vals = []
        ssim_vals = []

        for row in results:
            if row.get(f"{method}_status") == "ok":
                p = row.get(f"{method}_psnr_luma")
                f = row.get(f"{method}_flip")
                s = row.get(f"{method}_ssim")
                if p is not None:
                    psnr_vals.append(p)
                if f is not None:
                    flip_vals.append(f)
                if s is not None:
                    ssim_vals.append(s)

        if not psnr_vals:
            continue

        stats[method] = {
            "n": len(psnr_vals),
            "psnr_mean": float(np.mean(psnr_vals)),
            "psnr_median": float(np.median(psnr_vals)),
            "psnr_std": float(np.std(psnr_vals)),
            "psnr_p5": float(np.percentile(psnr_vals, 5)),
            "psnr_p95": float(np.percentile(psnr_vals, 95)),
            "flip_mean": float(np.mean(flip_vals)) if flip_vals else None,
            "flip_median": float(np.median(flip_vals)) if flip_vals else None,
            "flip_p5": float(np.percentile(flip_vals, 5)) if flip_vals else None,
            "flip_p95": float(np.percentile(flip_vals, 95)) if flip_vals else None,
            "ssim_mean": float(np.mean(ssim_vals)) if ssim_vals else None,
        }

    return stats


def paired_comparison(
    results: list[dict],
    method_a: str,
    method_b: str,
    metric: str = "psnr_luma",
    higher_better: bool = True,
) -> dict:
    """Paired comparison between two methods on a metric."""
    diffs = []
    wins_a = 0
    wins_b = 0
    ties = 0

    for row in results:
        va = row.get(f"{method_a}_{metric}")
        vb = row.get(f"{method_b}_{metric}")
        if va is None or vb is None:
            continue
        d = va - vb
        diffs.append(d)
        if higher_better:
            if va > vb + 1e-6:
                wins_a += 1
            elif vb > va + 1e-6:
                wins_b += 1
            else:
                ties += 1
        else:
            if va < vb - 1e-6:
                wins_a += 1
            elif vb < va - 1e-6:
                wins_b += 1
            else:
                ties += 1

    if not diffs:
        return {"n": 0}

    diffs_arr = np.array(diffs)
    # Bootstrap CI for mean difference
    boot_means = [np.mean(np.random.choice(diffs_arr, len(diffs_arr))) for _ in range(1000)]
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    return {
        "n": len(diffs),
        "metric": metric,
        "method_a": method_a,
        "method_b": method_b,
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "std_diff": float(np.std(diffs)),
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "win_rate_a": wins_a / len(diffs),
        "higher_better": higher_better,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 10.5 metric disagreement analysis")
    parser.add_argument("--results", required=True)
    parser.add_argument("--reference", default="bicubic")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    results = load_results(args.results)

    # Find all methods from column names
    all_methods: list[str] = []
    if results:
        first = results[0]
        seen = set()
        for k in first.keys():
            if k.endswith("_psnr_luma"):
                method = k[:-len("_psnr_luma")]
                if method not in seen:
                    seen.add(method)
                    all_methods.append(method)

    logger_info(f"Found {len(all_methods)} methods: {all_methods}")
    logger_info(f"Images: {len(results)}")

    # Compute method statistics
    stats = compute_method_stats(results, all_methods)

    # Find PSNR/FLIP disagreements
    logger_info(f"Finding disagreements vs {args.reference}...")
    disag = find_disagreements(results, all_methods, args.reference)

    # Paired comparisons: each method vs bilinear
    comparisons = []
    if args.reference in all_methods:
        for method in all_methods:
            if method == args.reference:
                continue
            for metric, higher_better in [("psnr_luma", True), ("flip", False), ("ssim", True)]:
                comp = paired_comparison(results, method, args.reference, metric, higher_better)
                if comp.get("n", 0) > 0:
                    comparisons.append(comp)

    # Write outputs
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "method_statistics.json", "w") as f:
        json.dump(stats, f, indent=2)

    with open(out_dir / "metric_disagreements.json", "w") as f:
        json.dump(disag, f, indent=2)

    with open(out_dir / "paired_comparisons.json", "w") as f:
        json.dump(comparisons, f, indent=2)

    # Print summary
    print("\n=== Method Statistics ===")
    print(f"{'Method':<25} {'PSNR mean':>10} {'PSNR std':>9} {'FLIP mean':>10} {'N':>5}")
    print("-" * 65)
    for method, s in sorted(stats.items()):
        psnr_m = f"{s['psnr_mean']:.3f}" if s.get("psnr_mean") else "N/A"
        psnr_s = f"{s['psnr_std']:.3f}" if s.get("psnr_std") else "N/A"
        flip_m = f"{s['flip_mean']:.4f}" if s.get("flip_mean") else "N/A"
        print(f"{method:<25} {psnr_m:>10} {psnr_s:>9} {flip_m:>10} {s['n']:>5}")

    print(f"\nPSNR/FLIP agreement rate vs {args.reference}: {disag['psnr_flip_agreement_rate']:.1%}")
    print(f"Top disagreements ({len(disag['top_disagreements'])}):")
    for d in disag["top_disagreements"][:5]:
        print(f"  {d['method']} vs {d['reference']}: ΔPSNR={d['psnr_delta']:+.3f} ΔFLIP={d['flip_delta']:+.5f} ({d['type']})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
