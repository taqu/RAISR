"""Stage B: Evaluate solver variants S0–S4 on the reference 5×5 / 8×3×2 architecture (§11, §13).

This script:
  1. Loads a pre-built 5×5 accumulator checkpoint.
  2. Applies each solver configuration from the TOML config.
  3. Exports a model package for each solver.
  4. Runs dc_response analysis on every model.
  5. Writes a comparison CSV and JSON summary.

Usage:
    uv run python experiments/phase5/run_solver_search.py \\
        --config configs/phase5/solvers/solver_search.toml \\
        --accumulator outputs/phase5/accumulators/s25_8x3x2.npz \\
        --output outputs/phase5/solver_search
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

try:
    import tomllib
except ImportError:
    import tomli as tomllib  # type: ignore[no-redef]

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="TOML solver-search config")
    ap.add_argument("--accumulator", required=True,
                    help="pre-built 5×5 accumulator checkpoint (.npz)")
    ap.add_argument("--base-config", default="configs/phase5/profiles/r1_reference.toml",
                    help="base PolyphaseConfig TOML (arch: filter size, hash bins) [default: r1_reference.toml]")
    ap.add_argument("--output", required=True, help="output directory")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate config without running")
    args = ap.parse_args(argv)

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: config not found: {config_path}", file=sys.stderr)
        return 1

    with open(config_path, "rb") as f:
        cfg = tomllib.load(f)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    accumulator_path = Path(args.accumulator)
    if not accumulator_path.exists():
        print(f"WARNING: accumulator not found: {accumulator_path}")
        print("Run accumulation first (uv run raisr train ...) to build it.")
        if args.dry_run:
            print("Dry run: config is valid.")
            return 0
        return 2

    solvers = cfg.get("solvers", [])
    if not solvers:
        print("Error: no [[solvers]] defined in config", file=sys.stderr)
        return 1

    print(f"Stage B solver search")
    print(f"  config     : {config_path}")
    print(f"  accumulator: {accumulator_path}")
    print(f"  output     : {out_dir}")
    print(f"  solvers    : {[s['id'] for s in solvers]}")

    if args.dry_run:
        print("Dry run complete: config valid.")
        return 0

    # Actual solver execution requires the polyphase training stack.
    import hashlib
    from raisr.polyphase.accumulator import PolyAccumulator
    from raisr.polyphase.config import PolySolverSpec, load_polyphase_config
    from raisr.training.solve import solve_model, config_fingerprint
    from raisr.evaluation.dc_response import dc_error, constant_response, dc_analysis_to_dict

    from raisr.polyphase.config import resolve_thresholds
    base_cfg = load_polyphase_config(args.base_config, need_thresholds=False)
    # Resolve thresholds: try sibling thresholds.json (outputs/phase5/reference/r1/)
    thr_path = Path("outputs/phase5/reference/r1/thresholds.json")
    if thr_path.exists():
        base_cfg = resolve_thresholds(base_cfg, str(thr_path))
    else:
        print("WARNING: no thresholds.json found; model save may fail if thresholds are needed", file=sys.stderr)
    acc, _acc_meta = PolyAccumulator.read(accumulator_path)
    print(f"  Loaded accumulator: hash_count={acc.hash_count} taps={acc.taps} accepted={acc.accepted}")

    summary_rows = []
    for solver_cfg in solvers:
        sid = solver_cfg["id"]
        print(f"\n  Solving {sid}...")
        spec = PolySolverSpec(
            mode=solver_cfg.get("mode", "reference"),
            regularization=solver_cfg.get("regularization", 0.0),
            prior_strength=solver_cfg.get("prior_strength", 0.0),
            dc=solver_cfg.get("dc", False),
            first_moment=solver_cfg.get("first_moment", False),
            min_samples=solver_cfg.get("min_samples", 250),
            rank_rtol=solver_cfg.get("rank_rtol", 1e-12),
        )
        fp = hashlib.sha256(f"{config_fingerprint(base_cfg)}:{sid}".encode()).hexdigest()
        model = solve_model(acc, base_cfg, spec, fp)
        weights = model.weights   # (H, T, 4)

        # DC analysis
        analysis = dc_error(weights)
        resp = constant_response(weights)

        from raisr.polyphase.model import save_polyphase_model
        model_dir = out_dir / sid
        model_dir.mkdir(parents=True, exist_ok=True)
        save_polyphase_model(model, model_dir / "model.npz")

        dc_dict = dc_analysis_to_dict(analysis)
        (model_dir / "dc_response.json").write_text(
            json.dumps(dc_dict, indent=2), encoding="utf-8"
        )

        summary_rows.append({
            "solver_id": sid,
            "mode": solver_cfg.get("mode"),
            "dc": solver_cfg.get("dc", False),
            "first_moment": solver_cfg.get("first_moment", False),
            "prior_strength": solver_cfg.get("prior_strength", 0.0),
            "global_max_abs_dev": analysis.global_max_abs_dev,
            "global_min_sum": analysis.global_min_sum,
            "global_max_sum": analysis.global_max_sum,
        })

        print(f"    max|DC deviation|: {analysis.global_max_abs_dev:.6e}")

    # Write comparison summary
    summary_path = out_dir / "solver_comparison.json"
    summary_path.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print(f"\nWrote {summary_path}")

    # Write CSV
    csv_path = out_dir / "solver_comparison.csv"
    if summary_rows:
        keys = list(summary_rows[0].keys())
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write(",".join(keys) + "\n")
            for row in summary_rows:
                f.write(",".join(str(row[k]) for k in keys) + "\n")
        print(f"Wrote {csv_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
