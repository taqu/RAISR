"""Stage J/final: Generate Pareto frontier and select candidate profiles (§49, §50).

Loads quality metrics CSV and GPU benchmark JSON from earlier stages, computes
the Pareto frontier, classifies candidates, and writes profile manifests.

Usage:
    uv run python experiments/phase5/select_profiles.py \\
        --quality   outputs/phase5/quality/metrics.csv \\
        --benchmarks outputs/phase5/benchmarks \\
        --output    outputs/phase5/pareto
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from raisr.evaluation.pareto import (
    CandidateResult, classify_domination, pareto_frontier, save_frontier,
    ApprovalStatus,
)
from raisr.evaluation.profile_selection import (
    QUALITY_BUDGETS, select_profiles, ProfileSelectionResult,
)


def load_quality_metrics(csv_path: Path) -> dict[str, dict]:
    """Load quality metrics CSV; returns {candidate_id: row_dict}."""
    rows = {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows[row["candidate_id"]] = row
    return rows


def load_benchmark_summary(benchmarks_dir: Path) -> dict[str, dict]:
    """Load benchmark summary JSONs from outputs/phase5/benchmarks/."""
    result = {}
    for path in benchmarks_dir.glob("**/*_summary.json"):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for entry in data if isinstance(data, list) else [data]:
            cid = entry.get("candidate_id")
            if cid:
                result[cid] = entry
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quality", required=True, help="quality metrics CSV")
    ap.add_argument("--benchmarks", required=True, help="GPU benchmark directory")
    ap.add_argument("--reference-id", default="R0",
                    help="candidate_id of the R1 reference (default: R0)")
    ap.add_argument("--output", required=True, help="output directory for Pareto results")
    ap.add_argument("--natural-images", action="store_true",
                    help="set if natural-image evaluation has been completed")
    args = ap.parse_args(argv)

    quality_path = Path(args.quality)
    benchmarks_dir = Path(args.benchmarks)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not quality_path.exists():
        print(f"Error: quality metrics not found: {quality_path}", file=sys.stderr)
        return 1

    quality = load_quality_metrics(quality_path)
    benchmarks = load_benchmark_summary(benchmarks_dir)

    # Merge into CandidateResult objects
    all_ids = set(quality) | set(benchmarks)
    candidates: list[CandidateResult] = []
    reference: CandidateResult | None = None

    for cid in sorted(all_ids):
        q = quality.get(cid, {})
        b = benchmarks.get(cid, {})
        c = CandidateResult(candidate_id=cid)
        c.kernel_name = q.get("kernel_name", "")
        c.tap_count = int(q.get("tap_count", 0) or 0)
        c.hash_count = int(q.get("hash_count", 0) or 0)
        try:
            c.psnr_luma_db = float(q["psnr_luma_db"]) if "psnr_luma_db" in q else None
        except (ValueError, TypeError):
            pass
        try:
            c.ssim_luma = float(q["ssim_luma"]) if "ssim_luma" in q else None
        except (ValueError, TypeError):
            pass
        try:
            c.gpu_time_median_ms = float(b["median_ms"]) if "median_ms" in b else None
        except (ValueError, TypeError):
            pass
        try:
            c.gpu_time_p1_ms = float(b["p1_ms"]) if "p1_ms" in b else None
        except (ValueError, TypeError):
            pass
        try:
            c.gpu_time_p99_ms = float(b["p99_ms"]) if "p99_ms" in b else None
        except (ValueError, TypeError):
            pass
        c.gpu_format = b.get("format", "rgba32f")
        c.approval_status = ApprovalStatus.NOT_EVALUATED
        candidates.append(c)
        if cid == args.reference_id:
            reference = c

    if reference is None:
        print(f"WARNING: reference candidate '{args.reference_id}' not found in data")
        # Create a minimal reference placeholder
        reference = CandidateResult(candidate_id=args.reference_id)
        candidates.append(reference)

    # Classify domination
    classify_domination(candidates)

    # Assign approval status relative to reference using Balanced budget as default gate
    bal = QUALITY_BUDGETS["balanced"]
    for c in candidates:
        if c is reference:
            c.approval_status = ApprovalStatus.VALIDATED_WITHIN_BUDGET
            continue
        if c.psnr_luma_db is None or reference.psnr_luma_db is None:
            continue
        psnr_loss = reference.psnr_luma_db - c.psnr_luma_db
        c.approval_status = (
            ApprovalStatus.VALIDATED_WITHIN_BUDGET
            if psnr_loss <= bal.max_psnr_loss_db
            else ApprovalStatus.OUTSIDE_BUDGET
        )

    # Pareto frontier
    front = pareto_frontier(candidates)
    print(f"Total candidates: {len(candidates)}")
    print(f"Pareto front    : {len(front)}")

    # Profile selection
    sel = select_profiles(candidates, reference,
                          natural_images_available=args.natural_images)

    # Write outputs
    frontier_path = out_dir / "frontier.json"
    save_frontier(candidates, frontier_path)
    print(f"Wrote {frontier_path}")

    profiles_path = out_dir / "selected_profiles.json"
    profiles_path.write_text(json.dumps(sel.to_dict(), indent=2), encoding="utf-8")
    print(f"Wrote {profiles_path}")

    # Candidate summary CSV
    csv_path = out_dir / "candidate_summary.csv"
    if candidates:
        fields = ["candidate_id", "kernel_name", "tap_count", "hash_count",
                  "psnr_luma_db", "ssim_luma", "gpu_time_median_ms",
                  "gpu_format", "approval_status", "domination_status"]
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write(",".join(fields) + "\n")
            for c in candidates:
                vals = [str(getattr(c, field, "")) for field in fields]
                f.write(",".join(v.replace(",", ";") for v in vals) + "\n")
        print(f"Wrote {csv_path}")

    # Print profile summary
    print()
    print("Selected profiles:")
    for name in ("reference", "quality", "balanced", "fast", "ultra_fast"):
        m = getattr(sel, name, None)
        if m:
            print(f"  {name:12s}: {m.kernel_name}  hash={m.hash_count}"
                  f"  status={m.approval_status}")
        elif name in sel.unapproved_profiles:
            print(f"  {name:12s}: UNAPPROVED")
        else:
            print(f"  {name:12s}: NOT EVALUATED")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
