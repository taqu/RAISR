"""
Phase 10.6 — Paired bootstrap confidence intervals for Track B evaluation.

Loads the per_frame.csv produced by phase10_6_track_b_eval.py and computes
paired bootstrap CIs at the sequence level (resampling source_group blocks).

Usage:
  python tools/phase10_6_bootstrap_stats.py \\
      --per-frame outputs/phase10_6/track_b/per_frame.csv \\
      --output-dir outputs/phase10_6/track_b/bootstrap/ \\
      --seed 42 \\
      --n-resamples 2000
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Metric configuration
# ---------------------------------------------------------------------------

# (metric_key, higher_is_better, win_tolerance)
METRICS = [
    ("psnr_y",    True,  0.05),
    ("ssim",      True,  0.001),
    ("flip",      False, 0.001),
    ("edge_rmse", False, 0.0005),
    ("lpips",     False, 0.001),
    ("dists",     False, 0.001),
]

# Primary comparison pairs: (candidate, reference)
# Extend / override via --comparisons flag if needed.
DEFAULT_COMPARISONS: list[tuple[str, str]] = [
    ("j10_r1",    "bicubic"),
    ("j10_r1",    "lanczos2"),
    ("j10_r1",    "j3_r1"),
    ("j10_r1",    "j3_d1"),
    ("j10_r1",    "fsr1_easu_rcas"),
    ("g1_j9_d1",  "bicubic"),
    ("g1_j9_d1",  "j10_r1"),
    ("g1_j9_d1",  "j3_d1"),
    ("g1_j9_d1",  "fsr1_easu_rcas"),
    ("g1_j3_d1",  "bicubic"),
    ("g1_j3_d1",  "g1_j9_d1"),
    ("g1_j3_d1",  "j3_d1"),
    ("g1_j3_d1",  "fsr1_easu_rcas"),
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_per_frame_csv(csv_path: str) -> list[dict]:
    rows: list[dict] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows


def parse_float(v: str | None) -> float | None:
    if v is None or v.strip() == "" or v.strip().lower() in ("none", "nan", "null"):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def group_by_sequence(rows: list[dict]) -> dict[str, list[dict]]:
    """Group rows by source_group (fall back to sequence_id)."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        key = row.get("source_group") or row.get("sequence_id") or "unknown"
        groups[key].append(row)
    return dict(groups)


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

class BootstrapResult(NamedTuple):
    candidate: str
    reference: str
    metric: str
    n_sequences: int
    n_frames: int
    mean_delta: float | None          # candidate - reference (or ref - candidate for lower-is-better)
    ci_lower: float | None
    ci_upper: float | None
    p_value: float | None             # fraction of resamples where delta <= 0 (candidate not better)
    wins: int
    losses: int
    ties: int


def _seq_mean(seq_rows: list[dict], method: str, metric: str) -> float | None:
    """Mean metric value for a single sequence."""
    vals = [parse_float(r.get(f"{method}_{metric}")) for r in seq_rows]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def bootstrap_comparison(
    groups: dict[str, list[dict]],
    candidate: str,
    reference: str,
    metric: str,
    higher_is_better: bool,
    tolerance: float,
    n_resamples: int,
    rng: np.random.Generator,
) -> BootstrapResult:
    """Paired bootstrap CI for one (candidate, reference, metric) triple."""
    seq_keys = sorted(groups.keys())
    n_seq = len(seq_keys)

    # Build paired arrays of per-sequence means
    cand_vals: list[float] = []
    ref_vals: list[float] = []
    valid_keys: list[str] = []

    for k in seq_keys:
        cm = _seq_mean(groups[k], candidate, metric)
        rm = _seq_mean(groups[k], reference, metric)
        if cm is not None and rm is not None:
            cand_vals.append(cm)
            ref_vals.append(rm)
            valid_keys.append(k)

    n_valid = len(valid_keys)
    n_frames = sum(len(groups[k]) for k in valid_keys)

    if n_valid == 0:
        logger.warning("No valid sequences for %s vs %s on %s", candidate, reference, metric)
        return BootstrapResult(
            candidate=candidate, reference=reference, metric=metric,
            n_sequences=0, n_frames=0,
            mean_delta=None, ci_lower=None, ci_upper=None, p_value=None,
            wins=0, losses=0, ties=0,
        )

    cand_arr = np.array(cand_vals, dtype=np.float64)
    ref_arr = np.array(ref_vals, dtype=np.float64)

    # For higher-is-better: delta = cand - ref (positive = candidate wins)
    # For lower-is-better: delta = ref - cand  (positive = candidate wins)
    if higher_is_better:
        deltas = cand_arr - ref_arr
    else:
        deltas = ref_arr - cand_arr

    observed_mean = float(np.mean(deltas))

    # Win/loss/tie
    wins = int(np.sum(deltas > tolerance))
    losses = int(np.sum(deltas < -tolerance))
    ties = n_valid - wins - losses

    # Bootstrap resampling at sequence level
    boot_means = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n_valid, size=n_valid)
        boot_means[b] = np.mean(deltas[idx])

    ci_lower = float(np.percentile(boot_means, 2.5))
    ci_upper = float(np.percentile(boot_means, 97.5))

    # p-value: fraction of bootstrap samples where delta <= 0
    # (i.e., candidate is not better than reference)
    p_value = float(np.mean(boot_means <= 0.0))

    return BootstrapResult(
        candidate=candidate,
        reference=reference,
        metric=metric,
        n_sequences=n_valid,
        n_frames=n_frames,
        mean_delta=observed_mean,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        p_value=p_value,
        wins=wins,
        losses=losses,
        ties=ties,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Paired bootstrap confidence intervals for Track B evaluation"
    )
    parser.add_argument("--per-frame", required=True, help="per_frame.csv from track_b_eval")
    parser.add_argument("--output-dir", required=True, help="Directory for output files")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-resamples", type=int, default=2000)
    parser.add_argument(
        "--comparisons",
        nargs="*",
        default=[],
        metavar="CAND:REF",
        help="Extra comparison pairs as candidate:reference (adds to defaults)",
    )
    parser.add_argument(
        "--no-defaults",
        action="store_true",
        help="Suppress default comparison list (use only --comparisons)",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_per_frame_csv(args.per_frame)
    if not rows:
        logger.error("No rows loaded from %s", args.per_frame)
        return 1
    logger.info("Loaded %d frame rows from %s", len(rows), args.per_frame)

    groups = group_by_sequence(rows)
    logger.info("Sequences: %d", len(groups))

    rng = np.random.default_rng(args.seed)

    # Build comparison list
    comparisons = [] if args.no_defaults else list(DEFAULT_COMPARISONS)
    for token in args.comparisons:
        if ":" in token:
            cand, ref = token.split(":", 1)
            comparisons.append((cand.strip(), ref.strip()))
        else:
            logger.warning("Ignoring malformed comparison token (expected CAND:REF): %s", token)

    # Detect which methods are actually present in the CSV
    if rows:
        present = set()
        for col in rows[0].keys():
            for metric_key, _, _ in METRICS:
                if col.endswith(f"_{metric_key}"):
                    method = col[: -(len(metric_key) + 1)]
                    present.add(method)
        logger.info("Methods detected in CSV: %s", sorted(present))
        # Filter comparisons to those with available methods
        filtered: list[tuple[str, str]] = []
        for cand, ref in comparisons:
            if cand not in present:
                logger.warning("Candidate '%s' not in CSV — skipping comparison %s vs %s", cand, cand, ref)
                continue
            if ref not in present:
                logger.warning("Reference '%s' not in CSV — skipping comparison %s vs %s", ref, cand, ref)
                continue
            filtered.append((cand, ref))
        comparisons = filtered

    if not comparisons:
        logger.warning("No valid comparisons to run.")
        return 0

    logger.info(
        "Running %d comparisons x %d metrics x %d resamples",
        len(comparisons), len(METRICS), args.n_resamples,
    )

    all_results: list[BootstrapResult] = []
    for cand, ref in comparisons:
        for metric_key, higher_is_better, tolerance in METRICS:
            res = bootstrap_comparison(
                groups=groups,
                candidate=cand,
                reference=ref,
                metric=metric_key,
                higher_is_better=higher_is_better,
                tolerance=tolerance,
                n_resamples=args.n_resamples,
                rng=rng,
            )
            all_results.append(res)
            direction = "higher" if higher_is_better else "lower"
            sig = "*" if (res.p_value is not None and res.p_value < 0.05) else " "
            logger.info(
                "  %s vs %s | %s (%s-better): delta=%.4f [%.4f, %.4f] p=%.3f %s",
                cand, ref, metric_key, direction,
                res.mean_delta or 0,
                res.ci_lower or 0, res.ci_upper or 0,
                res.p_value or 1.0,
                sig,
            )

    # --- Write paired_statistics.csv ---
    csv_path = out_dir / "paired_statistics.csv"
    csv_fields = [
        "candidate", "reference", "metric",
        "n_sequences", "n_frames",
        "mean_delta", "ci_lower", "ci_upper", "p_value",
        "wins", "losses", "ties",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in all_results:
            writer.writerow({
                "candidate": r.candidate,
                "reference": r.reference,
                "metric": r.metric,
                "n_sequences": r.n_sequences,
                "n_frames": r.n_frames,
                "mean_delta": f"{r.mean_delta:.6f}" if r.mean_delta is not None else "",
                "ci_lower": f"{r.ci_lower:.6f}" if r.ci_lower is not None else "",
                "ci_upper": f"{r.ci_upper:.6f}" if r.ci_upper is not None else "",
                "p_value": f"{r.p_value:.4f}" if r.p_value is not None else "",
                "wins": r.wins,
                "losses": r.losses,
                "ties": r.ties,
            })
    logger.info("Wrote %s", csv_path)

    # --- Write bootstrap_summary.json ---
    summary: dict = {
        "n_resamples": args.n_resamples,
        "seed": args.seed,
        "sequence_count": len(groups),
        "frame_count": len(rows),
        "comparisons": [],
    }
    for cand, ref in sorted(set(comparisons)):
        pair_entry: dict = {"candidate": cand, "reference": ref, "metrics": {}}
        for r in all_results:
            if r.candidate == cand and r.reference == ref:
                pair_entry["metrics"][r.metric] = {
                    "mean_delta": r.mean_delta,
                    "ci_lower": r.ci_lower,
                    "ci_upper": r.ci_upper,
                    "p_value": r.p_value,
                    "significant_p05": bool(r.p_value is not None and r.p_value < 0.05),
                    "wins": r.wins,
                    "losses": r.losses,
                    "ties": r.ties,
                    "n_sequences": r.n_sequences,
                }
        summary["comparisons"].append(pair_entry)

    summary_path = out_dir / "bootstrap_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Wrote %s", summary_path)

    # --- Console table ---
    print(f"\n=== Phase 10.6 Paired Bootstrap Summary (n_resamples={args.n_resamples}) ===")
    print(f"{'Candidate':<15} {'vs':<3} {'Reference':<18} {'Metric':<12}"
          f" {'Delta':>8} {'95% CI':>18} {'p':>6} {'W/L/T':>12}")
    print("-" * 100)
    for r in all_results:
        if r.mean_delta is None:
            continue
        ci_str = f"[{r.ci_lower:.4f}, {r.ci_upper:.4f}]"
        wlt = f"{r.wins}/{r.losses}/{r.ties}"
        sig = "*" if (r.p_value is not None and r.p_value < 0.05) else " "
        print(
            f"{r.candidate:<15} {'vs':<3} {r.reference:<18} {r.metric:<12}"
            f" {r.mean_delta:>8.4f} {ci_str:>18} {r.p_value:>6.3f}{sig} {wlt:>12}"
        )

    logger.info("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
