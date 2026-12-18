"""
Stage 10.5.8 — Filter coefficient and frequency response analysis.

Runs full analysis on all Phase 10 models (R1 and D1) and writes reports.

Usage:
  python tools/phase10_5_filter_analysis.py \\
      --models outputs/phase10/polyphase_npz/*.npz \\
      --output outputs/phase10_5/filter_analysis/
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "tools"))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def analyze_all_models(model_paths: list[str], output_dir: str) -> None:
    from evaluation.filter_analysis.frequency_response import (
        analyze_coefficients, compute_frequency_response, analyze_model,
    )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for mp in model_paths:
        name = Path(mp).stem
        logger.info("Analyzing %s ...", name)
        try:
            result = analyze_model(mp, n_freq=32)
            all_results[name] = result
            logger.info(
                "  %s: n_buckets=%d, n_taps=%d, DC gain=%.4f±%.4f",
                name,
                result["n_buckets"],
                result["n_taps"],
                result["coefficient_analysis"]["dc_gain"]["mean"],
                result["coefficient_analysis"]["dc_gain"]["std"],
            )
        except Exception as e:
            logger.warning("Failed to analyze %s: %s", mp, e)
            all_results[name] = {"error": str(e)}

    # Write full results
    out_path = out_dir / "filter_analysis.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=lambda x: float(x) if hasattr(x, "item") else str(x))
    logger.info("Wrote filter_analysis.json (%d models)", len(all_results))

    # Write summary table
    print("\n=== Filter Coefficient Summary ===")
    print(f"{'Model':<20} {'Buckets':>8} {'Taps':>5} {'DC mean':>8} {'DC std':>8} {'L1':>8} {'L2':>8}")
    print("-" * 70)
    for name, r in sorted(all_results.items()):
        if "error" in r:
            print(f"{name:<20} ERROR: {r['error'][:40]}")
            continue
        ca = r["coefficient_analysis"]
        dc = ca["dc_gain"]
        g = ca["global"]
        print(
            f"{name:<20} {r['n_buckets']:>8} {r['n_taps']:>5} "
            f"{dc['mean']:>8.4f} {dc['std']:>8.4f} "
            f"{g['l1_norm']:>8.5f} {g['l2_norm']:>8.5f}"
        )

    # Compare R1 vs D1 models
    r1_models = {k: v for k, v in all_results.items() if "_r1" in k and "error" not in v}
    d1_models = {k: v for k, v in all_results.items() if "_d1" in k and "error" not in v}

    if r1_models and d1_models:
        print("\n=== R1 vs D1 Comparison (DC gain) ===")
        # Find matching pairs
        for r1_name, r1_data in sorted(r1_models.items()):
            base = r1_name.replace("_r1", "")
            d1_name = base + "_d1"
            if d1_name in d1_models:
                r1_dc = r1_data["coefficient_analysis"]["dc_gain"]["mean"]
                d1_dc = d1_models[d1_name]["coefficient_analysis"]["dc_gain"]["mean"]
                r1_l2 = r1_data["coefficient_analysis"]["global"]["l2_norm"]
                d1_l2 = d1_models[d1_name]["coefficient_analysis"]["global"]["l2_norm"]
                print(f"  {base}: R1 DC={r1_dc:.4f} L2={r1_l2:.5f} | D1 DC={d1_dc:.4f} L2={d1_l2:.5f}")

    # Frequency response summary
    print("\n=== Frequency Response Summary (passband vs high-freq gain) ===")
    print(f"{'Model':<20} {'Bucket':>7} {'Phase':>6} {'DC':>7} {'Passband':>9} {'HF':>8}")
    print("-" * 65)
    for name, r in sorted(all_results.items()):
        if "error" in r:
            continue
        for fr in r.get("frequency_response_summary", [])[:2]:  # first 2 entries
            print(
                f"{name:<20} {fr['bucket']:>7} {fr['phase']:>6} "
                f"{fr['dc_gain']:>7.3f} {fr['passband_gain']:>9.3f} {fr['high_freq_gain']:>8.4f}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 10.5 filter analysis")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    analyze_all_models(args.models, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
