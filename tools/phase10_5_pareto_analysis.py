"""
Stage 10.5.14 — Pareto frontier analysis: quality vs. speed trade-off.

Plots and identifies Pareto-optimal methods on:
  - PSNR-Y vs. inference time
  - FLIP vs. inference time
  - PSNR-Y vs. FLIP (perception-distortion trade-off)
  - SSIM vs. inference time

Usage:
  python tools/phase10_5_pareto_analysis.py \\
      --summary outputs/phase10_5/perceptual/d1_test_track_a_full/summary.json \\
      --output outputs/phase10_5/pareto/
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


def load_summary(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def is_pareto_optimal(points: list[tuple[float, float]], higher_is_better_x: bool, higher_is_better_y: bool) -> list[bool]:
    """
    Find Pareto-optimal points in 2D.

    A point is Pareto-optimal if no other point dominates it
    (i.e., is better in BOTH dimensions simultaneously).
    """
    n = len(points)
    dominated = [False] * n

    for i in range(n):
        xi, yi = points[i]
        for j in range(n):
            if i == j:
                continue
            xj, yj = points[j]
            # Does j dominate i?
            if higher_is_better_x:
                better_x = xj >= xi
                strict_x = xj > xi
            else:
                better_x = xj <= xi
                strict_x = xj < xi
            if higher_is_better_y:
                better_y = yj >= yi
                strict_y = yj > yi
            else:
                better_y = yj <= yi
                strict_y = yj < yi
            if better_x and better_y and (strict_x or strict_y):
                dominated[i] = True
                break

    return [not d for d in dominated]


def compute_pareto_frontiers(summary: dict) -> dict:
    """Compute Pareto frontiers for key metric pairs."""
    methods = []
    psnr_vals = []
    flip_vals = []
    ssim_vals = []
    time_vals = []

    for method, s in summary.items():
        p = s.get("psnr_luma_mean")
        fl = s.get("flip_mean") or s.get("flip_median")
        ss = s.get("ssim_mean")
        t = s.get("elapsed_s_mean")
        if p is None:
            continue
        methods.append(method)
        psnr_vals.append(p)
        flip_vals.append(fl if fl is not None else float("nan"))
        ssim_vals.append(ss if ss is not None else float("nan"))
        time_vals.append(t if t is not None else float("nan"))

    if not methods:
        return {"error": "no valid methods"}

    frontiers: dict[str, Any] = {}

    # PSNR vs time (high PSNR, low time = better in both)
    if any(not np.isnan(t) for t in time_vals):
        pts_pt = [(time_vals[i], psnr_vals[i]) for i in range(len(methods))
                  if not np.isnan(time_vals[i])]
        idx_pt = [i for i in range(len(methods)) if not np.isnan(time_vals[i])]
        pareto_pt = is_pareto_optimal(pts_pt, higher_is_better_x=False, higher_is_better_y=True)
        frontiers["psnr_vs_time"] = {
            "axis_x": "inference_time_s",
            "axis_y": "psnr_luma",
            "pareto_points": [
                {
                    "method": methods[idx_pt[j]],
                    "time_s": pts_pt[j][0],
                    "psnr": pts_pt[j][1],
                    "pareto_optimal": pareto_pt[j],
                }
                for j in range(len(pts_pt))
            ],
        }

    # FLIP vs time (low FLIP, low time = better in both)
    if any(not np.isnan(f) for f in flip_vals):
        pts_ft = [(time_vals[i], flip_vals[i]) for i in range(len(methods))
                  if not np.isnan(time_vals[i]) and not np.isnan(flip_vals[i])]
        idx_ft = [i for i in range(len(methods))
                  if not np.isnan(time_vals[i]) and not np.isnan(flip_vals[i])]
        if pts_ft:
            pareto_ft = is_pareto_optimal(pts_ft, higher_is_better_x=False, higher_is_better_y=False)
            frontiers["flip_vs_time"] = {
                "axis_x": "inference_time_s",
                "axis_y": "flip",
                "pareto_points": [
                    {
                        "method": methods[idx_ft[j]],
                        "time_s": pts_ft[j][0],
                        "flip": pts_ft[j][1],
                        "pareto_optimal": pareto_ft[j],
                    }
                    for j in range(len(pts_ft))
                ],
            }

    # Perception-distortion: PSNR vs FLIP
    # (Trade-off: high PSNR often conflicts with low FLIP)
    pts_pf = [(psnr_vals[i], flip_vals[i]) for i in range(len(methods))
              if not np.isnan(flip_vals[i])]
    idx_pf = [i for i in range(len(methods)) if not np.isnan(flip_vals[i])]
    if pts_pf:
        # Pareto-optimal: high PSNR AND low FLIP
        pareto_pf = is_pareto_optimal(pts_pf, higher_is_better_x=True, higher_is_better_y=False)
        frontiers["psnr_vs_flip"] = {
            "axis_x": "psnr_luma",
            "axis_y": "flip",
            "note": "Pareto-optimal: high PSNR and low FLIP simultaneously",
            "pareto_points": [
                {
                    "method": methods[idx_pf[j]],
                    "psnr": pts_pf[j][0],
                    "flip": pts_pf[j][1],
                    "pareto_optimal": pareto_pf[j],
                }
                for j in range(len(pts_pf))
            ],
        }

    # SSIM vs FLIP
    pts_sf = [(ssim_vals[i], flip_vals[i]) for i in range(len(methods))
              if not np.isnan(ssim_vals[i]) and not np.isnan(flip_vals[i])]
    idx_sf = [i for i in range(len(methods))
              if not np.isnan(ssim_vals[i]) and not np.isnan(flip_vals[i])]
    if pts_sf:
        pareto_sf = is_pareto_optimal(pts_sf, higher_is_better_x=True, higher_is_better_y=False)
        frontiers["ssim_vs_flip"] = {
            "axis_x": "ssim",
            "axis_y": "flip",
            "pareto_points": [
                {
                    "method": methods[idx_sf[j]],
                    "ssim": pts_sf[j][0],
                    "flip": pts_sf[j][1],
                    "pareto_optimal": pareto_sf[j],
                }
                for j in range(len(pts_sf))
            ],
        }

    return {
        "methods": methods,
        "method_data": {
            methods[i]: {
                "psnr_luma": psnr_vals[i],
                "flip": flip_vals[i] if not np.isnan(flip_vals[i]) else None,
                "ssim": ssim_vals[i] if not np.isnan(ssim_vals[i]) else None,
                "time_s": time_vals[i] if not np.isnan(time_vals[i]) else None,
            }
            for i in range(len(methods))
        },
        "frontiers": frontiers,
    }


def rank_methods(summary: dict) -> list[dict]:
    """Rank methods by composite score (PSNR + SSIM - FLIP*10 normalized)."""
    rows = []
    for method, s in summary.items():
        p = s.get("psnr_luma_mean")
        fl = s.get("flip_mean") or s.get("flip_median")
        ss = s.get("ssim_mean")
        n = s.get("n", 0)
        if p is None or n == 0:
            continue
        rows.append({"method": method, "psnr": p, "flip": fl, "ssim": ss, "n": n})

    if not rows:
        return []

    # Normalize each metric to [0,1]
    psnr_vals = [r["psnr"] for r in rows]
    psnr_min, psnr_max = min(psnr_vals), max(psnr_vals)

    flip_vals = [r["flip"] for r in rows if r["flip"] is not None]
    flip_min = min(flip_vals) if flip_vals else 0.0
    flip_max = max(flip_vals) if flip_vals else 1.0

    ssim_vals = [r["ssim"] for r in rows if r["ssim"] is not None]
    ssim_min = min(ssim_vals) if ssim_vals else 0.0
    ssim_max = max(ssim_vals) if ssim_vals else 1.0

    def norm(v: float | None, lo: float, hi: float, invert: bool = False) -> float:
        if v is None:
            return 0.5
        if hi == lo:
            return 0.5
        n = (v - lo) / (hi - lo)
        return 1.0 - n if invert else n

    for r in rows:
        psnr_n = norm(r["psnr"], psnr_min, psnr_max)
        flip_n = norm(r["flip"], flip_min, flip_max, invert=True)  # lower FLIP is better
        ssim_n = norm(r["ssim"], ssim_min, ssim_max)
        # Weight: PSNR 40%, FLIP 40%, SSIM 20%
        r["composite_score"] = 0.4 * psnr_n + 0.4 * flip_n + 0.2 * ssim_n

    rows.sort(key=lambda r: -r["composite_score"])
    for i, r in enumerate(rows):
        r["rank"] = i + 1

    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 10.5 Pareto analysis")
    parser.add_argument("--summary", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    summary = load_summary(args.summary)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pareto frontiers
    pareto = compute_pareto_frontiers(summary)
    with open(out_dir / "pareto_frontiers.json", "w") as f:
        json.dump(pareto, f, indent=2)

    # Method rankings
    rankings = rank_methods(summary)
    with open(out_dir / "method_rankings.json", "w") as f:
        json.dump(rankings, f, indent=2)

    # Print Pareto summary
    print("\n=== Pareto Analysis — D1 Test (Track A) ===")

    print("\n--- PSNR vs FLIP Pareto Frontier ---")
    pf = pareto.get("frontiers", {}).get("psnr_vs_flip", {})
    if pf:
        print(f"{'Method':<25} {'PSNR':>8} {'FLIP':>8} {'Pareto':>8}")
        print("-" * 55)
        for pt in sorted(pf.get("pareto_points", []), key=lambda x: -x["psnr"]):
            star = "  *" if pt["pareto_optimal"] else ""
            print(f"{pt['method']:<25} {pt['psnr']:>8.3f} {pt['flip']:>8.5f}{star}")

    print("\n--- Method Rankings (composite score) ---")
    print(f"{'Rank':<5} {'Method':<25} {'PSNR':>8} {'FLIP':>8} {'SSIM':>7} {'Score':>7}")
    print("-" * 65)
    for r in rankings:
        psnr = f"{r['psnr']:.3f}" if r.get("psnr") else " N/A"
        flip = f"{r['flip']:.5f}" if r.get("flip") else " N/A"
        ssim = f"{r['ssim']:.4f}" if r.get("ssim") else " N/A"
        score = f"{r.get('composite_score', 0):.3f}"
        print(f"#{r['rank']:<4} {r['method']:<25} {psnr:>8} {flip:>8} {ssim:>7} {score:>7}")

    print(f"\nResults written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
