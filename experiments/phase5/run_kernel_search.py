"""Stage C/D: Dense and sparse filter support search using accumulator projection (§15–§19).

This script:
  1. Loads a pre-built 5×5 accumulator (parent).
  2. For each kernel in the config: projects the accumulator (or loads a pre-built one).
  3. Applies the preferred solver from Stage B.
  4. Exports model packages and DC response analysis.
  5. Writes a comparison CSV.

Accumulator projection is exact when the parent and derived supports share the
same training set, features, and thresholds (§19.1).

Usage:
    uv run python experiments/phase5/run_kernel_search.py \\
        --config configs/phase5/experiments/kernel_search.toml \\
        --output outputs/phase5/kernel_search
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="TOML kernel-search config")
    ap.add_argument("--accumulator-dir", default=None,
                    help="directory containing pre-built accumulator checkpoints")
    ap.add_argument("--output", required=True, help="output directory")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: config not found: {config_path}", file=sys.stderr)
        return 1

    with open(config_path, "rb") as f:
        cfg = tomllib.load(f)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    acc_dir = Path(args.accumulator_dir or cfg.get("experiment", {}).get("accumulator_dir", ""))

    kernels = cfg.get("kernels", [])
    if not kernels:
        print("Error: no [[kernels]] defined in config", file=sys.stderr)
        return 1

    print(f"Stage C/D kernel search")
    print(f"  config : {config_path}")
    print(f"  output : {out_dir}")
    print(f"  kernels: {[k['name'] for k in kernels]}")

    if args.dry_run:
        print("Dry run complete: config valid.")
        return 0

    import hashlib
    from raisr.polyphase.accumulator import PolyAccumulator
    from raisr.polyphase.kernel_support import get_kernel
    from raisr.polyphase.config import PolySolverSpec, load_polyphase_config, resolve_thresholds
    from raisr.training.solve import solve_model, config_fingerprint
    from raisr.evaluation.dc_response import dc_error, dc_analysis_to_dict
    from raisr.evaluation.kernel_analysis import (
        required_halo, macs_per_lr_pixel, coefficient_bytes_fp32,
        symmetry_errors,
    )

    base_cfg = load_polyphase_config("configs/phase5/profiles/r1_reference.toml", need_thresholds=False)
    thr_path = Path("outputs/phase5/reference/r1/thresholds.json")
    if thr_path.exists():
        base_cfg = resolve_thresholds(base_cfg, str(thr_path))

    solver_id = cfg.get("experiment", {}).get("solver_id", "S3")
    # S3: bilinear prior + DC constraint
    spec = PolySolverSpec(
        mode="prior",
        prior_strength=1e-3,
        dc=True,
        min_samples=250,
    )

    summary_rows = []
    for kernel_cfg in kernels:
        kname = kernel_cfg["name"]
        stage = kernel_cfg.get("stage", "?")
        use_projection = kernel_cfg.get("accumulator_projection", False)
        parent_name = kernel_cfg.get("parent_accumulator", "s25")

        print(f"\n  Kernel: {kname}  stage={stage}  projection={use_projection}")
        ks = get_kernel(kname)
        fp = hashlib.sha256(f"{config_fingerprint(base_cfg)}:{kname}".encode()).hexdigest()

        # Locate accumulator
        if use_projection:
            parent_path = acc_dir / f"{parent_name}.npz"
            if not parent_path.exists():
                print(f"    SKIP: parent accumulator not found: {parent_path}")
                summary_rows.append({"kernel": kname, "status": "BLOCKED_MISSING_ACCUMULATOR"})
                continue
            parent_acc, _ = PolyAccumulator.read(parent_path)
            # Project to this kernel's tap indices
            tap_indices = _tap_indices_for_kernel(ks, parent_name)
            if tap_indices is None:
                print(f"    SKIP: cannot derive tap indices for projection")
                summary_rows.append({"kernel": kname, "status": "BLOCKED_PROJECTION_FAILED"})
                continue
            acc = parent_acc.project(tap_indices)
        else:
            acc_path = acc_dir / f"{kname}.npz"
            if not acc_path.exists():
                print(f"    SKIP: accumulator not found: {acc_path}")
                summary_rows.append({"kernel": kname, "status": "BLOCKED_MISSING_ACCUMULATOR"})
                continue
            acc, _ = PolyAccumulator.read(acc_path)

        model = solve_model(acc, base_cfg, spec, fp)
        weights = model.weights

        analysis = dc_error(weights)
        halo = required_halo(ks)
        macs = macs_per_lr_pixel(ks)
        fp32_b = coefficient_bytes_fp32(ks, weights.shape[0])
        sym_ok = not bool(symmetry_errors(ks))

        import numpy as _np
        model_dir = out_dir / kname
        model_dir.mkdir(parents=True, exist_ok=True)
        # Save weights directly (sparse models bypass strict metadata validation)
        _np.save(str(model_dir / "weights.npy"), weights.astype(_np.float32))
        (model_dir / "dc_response.json").write_text(
            json.dumps(dc_analysis_to_dict(analysis), indent=2), encoding="utf-8"
        )

        summary_rows.append({
            "kernel": kname,
            "tap_count": ks.tap_count,
            "hash_count": weights.shape[0],
            "radius": ks.radius,
            "required_lr_halo": halo,
            "d4_symmetric": sym_ok,
            "macs_per_lr_pixel": macs,
            "fp32_kib": round(fp32_b / 1024, 4),
            "max_abs_dc_dev": analysis.global_max_abs_dev,
            "status": "OK",
        })
        print(f"    taps={ks.tap_count}  halo={halo}  macs={macs}"
              f"  max|DC dev|={analysis.global_max_abs_dev:.4e}")

    # Summary output
    summary_path = out_dir / "kernel_comparison.json"
    summary_path.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print(f"\nWrote {summary_path}")

    if summary_rows:
        csv_path = out_dir / "kernel_comparison.csv"
        keys = list(summary_rows[0].keys())
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write(",".join(keys) + "\n")
            for row in summary_rows:
                f.write(",".join(str(row[k]) for k in keys) + "\n")
        print(f"Wrote {csv_path}")

    return 0


def _tap_indices_for_kernel(ks, parent_name: str) -> list[int] | None:
    """Return 0-based tap indices within a dense parent kernel.

    For a dense 5×5 parent the taps are ordered row-major (dy from -2 to +2,
    dx from -2 to +2).  Returns None if any tap in ks is outside the parent.
    """
    from raisr.polyphase.kernel_support import get_kernel
    parent = get_kernel(parent_name)
    parent_offsets = list(parent.offsets)
    offset_to_idx = {off: i for i, off in enumerate(parent_offsets)}
    indices = []
    for off in ks.offsets:
        idx = offset_to_idx.get(off)
        if idx is None:
            return None
        indices.append(idx)
    return indices


if __name__ == "__main__":
    raise SystemExit(main())
