"""Results comparison and aggregation tool for Phase 6 shared-memory benchmarks.

Reads baseline (direct-load) and variant benchmark timings, computes speedups,
and writes candidate comparison CSV and performance summary JSON.

Usage
-----
    python tools/compare_phase6_results.py \\
        --baseline  outputs/phase6/reference \\
        --benchmarks outputs/phase6/benchmarks \\
        --output    outputs/phase6/final
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Column definitions
# ---------------------------------------------------------------------------

BASELINE_FIELDS = [
    "config_id", "kernel", "group_x", "group_y",
    "median_ms", "mean_ms", "p95_ms", "p99_ms", "throughput_mpix",
]

BENCHMARK_FIELDS = [
    "config_id", "kernel", "variant", "group_x", "group_y",
    "shared_bytes", "median_ms", "mean_ms", "p95_ms", "p99_ms", "status",
]

COMPARISON_FIELDS = [
    "config_id", "kernel", "variant", "group_x", "group_y",
    "shared_bytes",
    "baseline_median_ms", "variant_median_ms",
    "speedup", "time_reduction_pct",
    "validation_status",
]

# ---------------------------------------------------------------------------
# Validation classification thresholds
# ---------------------------------------------------------------------------

FASTER_THRESHOLD = 1.03     # >3% speedup → VALIDATED_FASTER
EQUIVALENT_LOW = 0.97       # 3% slower … 3% faster → VALIDATED_EQUIVALENT
SLOWER_THRESHOLD = 0.97     # < -3% → VALIDATED_SLOWER


def classify_speedup(speedup: float, status: str) -> str:
    """Return validation status string based on speedup and benchmark status."""
    if status not in ("", "OK", "VALIDATED", "ok", "validated"):
        return "NOT_EXECUTED"
    if speedup >= FASTER_THRESHOLD:
        return "VALIDATED_FASTER"
    elif speedup >= EQUIVALENT_LOW:
        return "VALIDATED_EQUIVALENT"
    else:
        return "VALIDATED_SLOWER"


# ---------------------------------------------------------------------------
# File I/O helpers
# ---------------------------------------------------------------------------

def _read_csv_safe(path: Path) -> list[dict]:
    """Read a CSV file; return empty list if not found."""
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(rows: list[dict], fields: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


# ---------------------------------------------------------------------------
# Template creation for missing files
# ---------------------------------------------------------------------------

def _create_baseline_template(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BASELINE_FIELDS)
        writer.writeheader()
        writer.writerow({k: "PLACEHOLDER" for k in BASELINE_FIELDS})
    print(f"Created baseline template: {path}", file=sys.stderr)


def _create_benchmark_template(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BENCHMARK_FIELDS)
        writer.writeheader()
        writer.writerow({**{k: "PLACEHOLDER" for k in BENCHMARK_FIELDS},
                         "status": "PENDING_HARDWARE"})
    print(f"Created benchmark template: {path}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Core comparison logic
# ---------------------------------------------------------------------------

def build_baseline_index(rows: list[dict]) -> dict[str, dict]:
    """Return {config_id: row} index from baseline rows."""
    return {r["config_id"]: r for r in rows if r.get("config_id")}


def compare(baseline_rows: list[dict],
            benchmark_rows: list[dict]) -> list[dict]:
    """Compute speedup and classification for each benchmark row."""
    baseline_idx = build_baseline_index(baseline_rows)
    comparison: list[dict] = []

    for brow in benchmark_rows:
        cid = brow.get("config_id", "")
        variant = brow.get("variant", "")
        status = brow.get("status", "")

        base = baseline_idx.get(cid)
        if base is None:
            speedup = float("nan")
            time_reduction = float("nan")
            val_status = "NOT_EXECUTED"
        else:
            try:
                baseline_ms = float(base["median_ms"])
                variant_ms = float(brow["median_ms"])
                if variant_ms > 0 and not (
                    base["median_ms"] == "PLACEHOLDER"
                    or brow["median_ms"] == "PLACEHOLDER"
                ):
                    speedup = baseline_ms / variant_ms
                    time_reduction = 1.0 - variant_ms / baseline_ms
                else:
                    speedup = float("nan")
                    time_reduction = float("nan")
            except (ValueError, ZeroDivisionError):
                speedup = float("nan")
                time_reduction = float("nan")
            val_status = classify_speedup(speedup, status) if not (
                speedup != speedup  # nan check
            ) else "NOT_EXECUTED"

        comparison.append({
            "config_id": cid,
            "kernel": brow.get("kernel", ""),
            "variant": variant,
            "group_x": brow.get("group_x", ""),
            "group_y": brow.get("group_y", ""),
            "shared_bytes": brow.get("shared_bytes", ""),
            "baseline_median_ms": base["median_ms"] if base else "",
            "variant_median_ms": brow.get("median_ms", ""),
            "speedup": f"{speedup:.4f}" if speedup == speedup else "N/A",
            "time_reduction_pct": (
                f"{time_reduction * 100:.2f}" if time_reduction == time_reduction
                else "N/A"
            ),
            "validation_status": val_status,
        })

    return comparison


def build_performance_summary(comparison_rows: list[dict]) -> dict:
    """Build best-variant-per-model summary dict."""
    # Group by config_id
    by_config: dict[str, list[dict]] = {}
    for row in comparison_rows:
        by_config.setdefault(row["config_id"], []).append(row)

    summary: dict = {"candidates": {}}
    for cid, rows in by_config.items():
        # Filter to rows with numeric speedup
        valid = []
        for r in rows:
            try:
                sp = float(r["speedup"])
                valid.append((sp, r))
            except (ValueError, TypeError):
                pass

        if valid:
            best_sp, best_row = max(valid, key=lambda x: x[0])
            summary["candidates"][cid] = {
                "best_variant": best_row["variant"],
                "best_speedup": float(f"{best_sp:.4f}"),
                "group_x": best_row.get("group_x"),
                "group_y": best_row.get("group_y"),
                "validation_status": best_row["validation_status"],
                "variants_tested": len(rows),
            }
        else:
            summary["candidates"][cid] = {
                "best_variant": "UNKNOWN",
                "best_speedup": None,
                "validation_status": "NOT_EXECUTED",
                "variants_tested": len(rows),
            }

    return summary


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def print_summary_table(comparison_rows: list[dict]) -> None:
    print()
    print(f"{'config_id':<20} {'variant':<6} {'group':<8} "
          f"{'base_ms':<10} {'var_ms':<10} {'speedup':<10} {'status'}")
    print("-" * 90)
    for r in comparison_rows:
        group = f"{r.get('group_x','?')}x{r.get('group_y','?')}"
        print(f"{r['config_id']:<20} {r['variant']:<6} {group:<8} "
              f"{r['baseline_median_ms']:<10} {r['variant_median_ms']:<10} "
              f"{r['speedup']:<10} {r['validation_status']}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--baseline", required=True,
                    help="Directory containing direct_load_timings.csv")
    ap.add_argument("--benchmarks", required=True,
                    help="Directory containing raw_timings.csv")
    ap.add_argument("--output", required=True,
                    help="Output directory for comparison results")
    args = ap.parse_args(argv)

    baseline_dir = Path(args.baseline)
    benchmarks_dir = Path(args.benchmarks)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_csv = baseline_dir / "direct_load_timings.csv"
    benchmarks_csv = benchmarks_dir / "raw_timings.csv"

    # Create templates if files are missing.
    missing = False
    if not baseline_csv.exists():
        print(f"Warning: baseline file not found: {baseline_csv}", file=sys.stderr)
        _create_baseline_template(baseline_csv)
        missing = True

    if not benchmarks_csv.exists():
        print(f"Warning: benchmark file not found: {benchmarks_csv}", file=sys.stderr)
        _create_benchmark_template(benchmarks_csv)
        missing = True

    if missing:
        print(
            "One or more input files were absent; template files have been created.\n"
            "Re-run after populating them with actual benchmark data.",
            file=sys.stderr,
        )

    # Load data.
    baseline_rows = _read_csv_safe(baseline_csv)
    benchmark_rows = _read_csv_safe(benchmarks_csv)

    # Filter out template placeholder rows.
    baseline_rows = [r for r in baseline_rows
                     if r.get("config_id", "PLACEHOLDER") != "PLACEHOLDER"]
    benchmark_rows = [r for r in benchmark_rows
                      if r.get("config_id", "PLACEHOLDER") != "PLACEHOLDER"]

    # Compute comparison.
    comparison = compare(baseline_rows, benchmark_rows)
    if not comparison:
        print("No benchmark data to compare (all rows are placeholders or empty).",
              file=sys.stderr)
        # Still write empty output files with correct headers.
        _write_csv([], COMPARISON_FIELDS, out_dir / "candidate_comparison.csv")
        _write_json({"candidates": {}}, out_dir / "performance_summary.json")
        return 0

    # Write outputs.
    comp_csv = out_dir / "candidate_comparison.csv"
    _write_csv(comparison, COMPARISON_FIELDS, comp_csv)
    print(f"Wrote {len(comparison)} rows → {comp_csv}")

    summary = build_performance_summary(comparison)
    summary_json = out_dir / "performance_summary.json"
    _write_json(summary, summary_json)
    print(f"Wrote summary → {summary_json}")

    print_summary_table(comparison)

    # Print per-candidate best.
    print("\nBest variant per candidate:")
    for cid, entry in summary["candidates"].items():
        sp_str = (f"{entry['best_speedup']:.3f}×"
                  if entry["best_speedup"] is not None else "N/A")
        print(f"  {cid}: {entry['best_variant']}  speedup={sp_str}  "
              f"status={entry['validation_status']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
