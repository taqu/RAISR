"""Phase 6 variant selection: choose the best shared-memory variant per model.

Reads benchmark timing CSVs from the variant search and thread group search,
applies selection criteria, and writes:
  - selected_variants.json  (best variant per candidate)
  - phase7_candidates.json  (candidate list ready for Phase 7)

If no measured results are available, all candidates receive
PENDING_HARDWARE status and the script exits with code 0.

Usage
-----
    python experiments/phase6/select_shared_variants.py \\
        --results outputs/phase6 \\
        --output  outputs/phase6/final
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))


# ---------------------------------------------------------------------------
# Default candidate list (fallback)
# ---------------------------------------------------------------------------

PHASE6_CANDIDATES: dict[str, dict] = {
    "J0":  {"kernel": "S25", "tap_count": 25, "hash_count": 48, "adaptive": True},
    "J3":  {"kernel": "D13", "tap_count": 13, "hash_count": 48, "adaptive": True},
    "J7":  {"kernel": "D13", "tap_count": 13, "hash_count": 8,  "adaptive": True},
    "J9":  {"kernel": "D13", "tap_count": 13, "hash_count": 1,  "adaptive": False},
    "J10": {"kernel": "S9",  "tap_count": 9,  "hash_count": 1,  "adaptive": False},
}

# Variants ordered from most preferred (most shared reuse) to least.
VARIANT_PREFERENCE = ["G5", "G4", "G3", "G2", "G1", "G0"]


# ---------------------------------------------------------------------------
# Timing CSV reader
# ---------------------------------------------------------------------------

def read_timings(csv_path: Path) -> list[dict]:
    """Read a timings CSV, return rows as list-of-dicts."""
    if not csv_path.exists():
        return []
    rows: list[dict] = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("config_id", "PLACEHOLDER") != "PLACEHOLDER":
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Selection logic
# ---------------------------------------------------------------------------

def select_best_variant(rows: list[dict],
                        candidate_id: str) -> dict:
    """Select the best variant for one candidate from timing rows.

    Criteria (in priority order):
    1. Must have status == VALIDATED (or OK/ok/validated).
    2. Highest speedup relative to G0 baseline.
    3. If G0 is fastest → retain G0 (valid Phase 6 outcome).
    """
    cand_rows = [r for r in rows if r.get("config_id") == candidate_id]
    if not cand_rows:
        return {
            "candidate_id": candidate_id,
            "selected_variant": "UNKNOWN",
            "speedup_vs_g0": None,
            "group_x": None,
            "group_y": None,
            "shared_bytes": None,
            "validation_status": "PENDING_HARDWARE",
            "note": "No timing data available.",
        }

    # Separate validated rows.
    validated = [
        r for r in cand_rows
        if r.get("status", "").upper() in ("VALIDATED", "OK", "")
    ]
    if not validated:
        return {
            "candidate_id": candidate_id,
            "selected_variant": "UNKNOWN",
            "speedup_vs_g0": None,
            "group_x": None,
            "group_y": None,
            "shared_bytes": None,
            "validation_status": "NOT_VALIDATED",
            "note": "All rows failed validation.",
        }

    # Find G0 baseline median.
    g0_rows = [r for r in validated if r.get("variant", "") == "G0"]
    if not g0_rows:
        # No G0 baseline; pick the row with lowest median_ms.
        try:
            best_row = min(validated, key=lambda r: float(r.get("median_ms", "inf")))
        except (ValueError, TypeError):
            best_row = validated[0]
        return {
            "candidate_id": candidate_id,
            "selected_variant": best_row.get("variant", "UNKNOWN"),
            "speedup_vs_g0": None,
            "group_x": best_row.get("group_x"),
            "group_y": best_row.get("group_y"),
            "shared_bytes": best_row.get("shared_bytes"),
            "validation_status": "VALIDATED_NO_G0_BASELINE",
            "note": "G0 baseline row missing; selected row with minimum median_ms.",
        }

    try:
        g0_median = float(g0_rows[0]["median_ms"])
    except (ValueError, TypeError):
        g0_median = None

    # Compute speedup for each validated non-G0 row.
    best_variant = "G0"
    best_speedup = 1.0
    best_row_dict = g0_rows[0]

    for row in validated:
        v = row.get("variant", "")
        try:
            ms = float(row["median_ms"])
        except (ValueError, TypeError):
            continue
        if g0_median and g0_median > 0:
            sp = g0_median / ms
        else:
            sp = 1.0
        if sp > best_speedup:
            best_speedup = sp
            best_variant = v
            best_row_dict = row

    validation_status = (
        "VALIDATED_FASTER" if best_speedup > 1.03
        else "VALIDATED_EQUIVALENT" if best_speedup >= 0.97
        else "VALIDATED_SLOWER_RETAINED_G0"
    )

    return {
        "candidate_id": candidate_id,
        "selected_variant": best_variant,
        "speedup_vs_g0": round(best_speedup, 4),
        "group_x": best_row_dict.get("group_x"),
        "group_y": best_row_dict.get("group_y"),
        "shared_bytes": best_row_dict.get("shared_bytes"),
        "validation_status": validation_status,
        "note": "",
    }


# ---------------------------------------------------------------------------
# Phase 7 candidate entry
# ---------------------------------------------------------------------------

def build_phase7_entry(cand_id: str, cand_meta: dict,
                       selection: dict) -> dict:
    """Build the Phase 7 candidate manifest entry."""
    return {
        "candidate_id": cand_id,
        "kernel": cand_meta.get("kernel", "UNKNOWN"),
        "tap_count": cand_meta.get("tap_count", 0),
        "hash_count": cand_meta.get("hash_count", 1),
        "adaptive": cand_meta.get("adaptive", False),
        "phase6_variant": selection["selected_variant"],
        "phase6_speedup": selection["speedup_vs_g0"],
        "phase6_group_x": selection["group_x"],
        "phase6_group_y": selection["group_y"],
        "phase6_shared_bytes": selection["shared_bytes"],
        "phase6_status": selection["validation_status"],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--results", required=True,
                    help="Root of Phase 6 results (outputs/phase6)")
    ap.add_argument("--output", required=True,
                    help="Output directory for selected_variants.json and "
                         "phase7_candidates.json")
    ap.add_argument("--candidates-json", default=None,
                    help="JSON file listing Phase 6 candidates (optional; "
                         "falls back to built-in defaults)")
    args = ap.parse_args(argv)

    results_dir = Path(args.results)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load candidate metadata.
    candidates: dict[str, dict] = {}
    if args.candidates_json:
        cp = Path(args.candidates_json)
        if cp.exists():
            with open(cp, encoding="utf-8") as f:
                candidates = json.load(f)
        else:
            print(f"Warning: candidates JSON not found: {cp}", file=sys.stderr)

    if not candidates:
        candidates = PHASE6_CANDIDATES

    # Load timing CSVs.
    variant_csv = results_dir / "variant_search" / "timings.csv"
    tg_csv = results_dir / "thread_group_search" / "timings.csv"

    variant_rows = read_timings(variant_csv)
    tg_rows = read_timings(tg_csv)
    all_rows = variant_rows + tg_rows

    # Determine if any real data exists.
    has_data = len(all_rows) > 0

    if not has_data:
        print(
            "No timing data found in:\n"
            f"  {variant_csv}\n"
            f"  {tg_csv}\n"
            "Generating skeleton JSONs with PENDING_HARDWARE status.",
            file=sys.stderr,
        )

    # Select best variant per candidate.
    selections: list[dict] = []
    phase7_candidates: list[dict] = []

    for cid, cand_meta in candidates.items():
        if has_data:
            sel = select_best_variant(all_rows, cid)
        else:
            sel = {
                "candidate_id": cid,
                "selected_variant": "UNKNOWN",
                "speedup_vs_g0": None,
                "group_x": None,
                "group_y": None,
                "shared_bytes": None,
                "validation_status": "PENDING_HARDWARE",
                "note": "No benchmark data available yet.",
            }
        selections.append(sel)
        phase7_candidates.append(build_phase7_entry(cid, cand_meta, sel))

    # Write outputs.
    sel_path = out_dir / "selected_variants.json"
    with open(sel_path, "w", encoding="utf-8") as f:
        json.dump({"phase6_selections": selections}, f, indent=2)
    print(f"Wrote → {sel_path}")

    p7_path = out_dir / "phase7_candidates.json"
    with open(p7_path, "w", encoding="utf-8") as f:
        json.dump({"phase7_candidates": phase7_candidates}, f, indent=2)
    print(f"Wrote → {p7_path}")

    # Print summary table.
    print()
    print(f"{'Candidate':<12} {'Variant':<8} {'Speedup':<10} {'Status'}")
    print("-" * 60)
    for sel in selections:
        sp = f"{sel['speedup_vs_g0']:.3f}×" if sel["speedup_vs_g0"] is not None else "N/A"
        print(f"{sel['candidate_id']:<12} {sel['selected_variant']:<8} "
              f"{sp:<10} {sel['validation_status']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
