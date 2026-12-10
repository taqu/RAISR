"""Theoretical cost model and shared-memory analysis for Phase 6 GPU shaders.

Computes per-variant shared memory requirements, tile loading efficiency, and
theoretical gradient evaluation reductions for the five Phase 6 candidates.

Usage
-----
    python tools/analyze_shared_memory.py --model outputs/phase5/models/j3 \\
        --group-size 8 8 --variant shared_gradient_products

    python tools/analyze_shared_memory.py \\
        --output outputs/phase6/cost_model/shared_memory_requirements.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Phase 6 candidate definitions (fallback if no metadata.json present)
# ---------------------------------------------------------------------------

PHASE6_CANDIDATES: dict[str, dict] = {
    "J0":  {"kernel": "S25", "tap_count": 25, "hash_count": 48,
             "filter_radius": 2, "tensor_radius": 1, "adaptive": True},
    "J3":  {"kernel": "D13", "tap_count": 13, "hash_count": 48,
             "filter_radius": 2, "tensor_radius": 1, "adaptive": True},
    "J7":  {"kernel": "D13", "tap_count": 13, "hash_count": 8,
             "filter_radius": 2, "tensor_radius": 1, "adaptive": True},
    "J9":  {"kernel": "D13", "tap_count": 13, "hash_count": 1,
             "filter_radius": 2, "tensor_radius": 1, "adaptive": False},
    "J10": {"kernel": "S9",  "tap_count": 9,  "hash_count": 1,
             "filter_radius": 1, "tensor_radius": 1, "adaptive": False},
}

GROUP_SIZES = [(8, 8), (16, 8), (8, 16), (16, 16)]

VARIANTS = ["G0", "G1", "G2", "G3", "G4", "G5", "G6"]


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def compute_halo(filter_radius: int, tensor_radius: int, adaptive: bool) -> int:
    """Return RAISR_INPUT_HALO."""
    if adaptive:
        return max(filter_radius, tensor_radius + 1)
    else:
        return max(filter_radius, 1)


def tile_dims(group_x: int, group_y: int, halo: int) -> tuple[int, int, int]:
    w = group_x + 2 * halo
    h = group_y + 2 * halo
    return w, h, w * h


def gradient_tile_dims(group_x: int, group_y: int,
                       tensor_radius: int) -> tuple[int, int, int]:
    w = group_x + 2 * tensor_radius
    h = group_y + 2 * tensor_radius
    return w, h, w * h


def variant_shared_bytes(variant: str, group_x: int, group_y: int,
                         halo: int, tensor_radius: int) -> int:
    """Return theoretical shared-memory bytes for a named variant."""
    _, _, te = tile_dims(group_x, group_y, halo)
    gw, gh, ge = gradient_tile_dims(group_x, group_y, tensor_radius)
    luma = te * 4

    if variant == "G0":
        return 0
    elif variant == "G1":
        return luma
    elif variant == "G2":
        return te * 12                   # Y/Cb/Cr
    elif variant == "G3":
        return luma + 2 * ge * 4         # Gx + Gy
    elif variant == "G4":
        return luma + ge * 12            # Gxx + Gxy + Gyy
    elif variant == "G5":
        # G4 + horizontal intermediate strip
        return luma + ge * 12 + 3 * group_x * gh * 4
    elif variant == "G6":
        # Reserved / future; same as G5 for cost purposes
        return luma + ge * 12 + 3 * group_x * gh * 4
    else:
        raise ValueError(f"Unknown variant: {variant!r}")


def operation_reduction(group_x: int, group_y: int,
                        tensor_radius: int) -> dict[str, float]:
    """Return theoretical gradient evaluation reduction ratios."""
    _, _, ge = gradient_tile_dims(group_x, group_y, tensor_radius)
    group_threads = group_x * group_y
    tensor_window = (2 * tensor_radius + 1) ** 2

    direct_grad = group_threads * tensor_window
    shared_grad = ge

    direct_prod = direct_grad * 3   # Gxx, Gxy, Gyy
    shared_prod = ge * 3

    return {
        "direct_gradient_evals": direct_grad,
        "shared_gradient_evals": shared_grad,
        "gradient_reduction_pct": (direct_grad - shared_grad) / direct_grad * 100.0,
        "direct_product_evals": direct_prod,
        "shared_product_evals": shared_prod,
        "product_reduction_pct": (direct_prod - shared_prod) / direct_prod * 100.0,
    }


# ---------------------------------------------------------------------------
# Model metadata loading
# ---------------------------------------------------------------------------

def load_model_metadata(model_dir: Path) -> dict:
    """Load metadata.json from model_dir if present, else return empty dict."""
    meta_path = model_dir / "metadata.json"
    if meta_path.exists():
        try:
            with open(meta_path, encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError as exc:
            print(f"Warning: could not parse {meta_path}: {exc}", file=sys.stderr)
    return {}


def candidate_from_metadata(meta: dict, candidate_id: str) -> dict:
    """Merge metadata fields into a candidate dict."""
    cand = dict(PHASE6_CANDIDATES.get(candidate_id, {}))
    if meta:
        if "filter_support" in meta:
            cand["kernel"] = meta["filter_support"]
        if "tap_count" in meta:
            cand["tap_count"] = int(meta["tap_count"])
        if "hash_count" in meta:
            cand["hash_count"] = int(meta["hash_count"])
        if "required_halo" in meta:
            cand["filter_radius"] = int(meta["required_halo"])
    return cand


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _fmt_bytes(n: int) -> str:
    if n >= 1024:
        return f"{n / 1024:.1f} KiB ({n} B)"
    return f"{n} B"


def print_summary(candidate_id: str, cand: dict,
                  group_x: int, group_y: int) -> None:
    """Print a human-readable summary for one candidate × group-size pair."""
    tr = cand["tensor_radius"]
    halo = compute_halo(cand["filter_radius"], tr, cand["adaptive"])
    tw, th, te = tile_dims(group_x, group_y, halo)
    gw, gh, ge = gradient_tile_dims(group_x, group_y, tr)
    group_threads = group_x * group_y
    efficiency = group_threads / te
    luma_overhead = te / group_threads

    print(f"\n{'='*60}")
    print(f"Candidate : {candidate_id}")
    print(f"Kernel    : {cand['kernel']}, {cand['tap_count']} taps, "
          f"{cand['hash_count']} hashes, adaptive={cand['adaptive']}")
    print(f"Group     : {group_x}×{group_y} = {group_threads} threads")
    print(f"Halo      : {halo}")
    print(f"Tile      : {tw}×{th} = {te} elements")
    print(f"Grad tile : {gw}×{gh} = {ge} elements")
    print(f"Tile efficiency : {efficiency:.1%}  (luma overhead: {luma_overhead:.2f}×)")
    print()
    print("  Variant   Shared bytes")
    print("  --------  ------------------")
    for v in VARIANTS:
        sb = variant_shared_bytes(v, group_x, group_y, halo, tr)
        print(f"  {v:<8}  {_fmt_bytes(sb)}")

    reductions = operation_reduction(group_x, group_y, tr)
    print()
    print("  Theoretical operation reductions (gradient evaluation):")
    print(f"    Direct gradient evals per group : {reductions['direct_gradient_evals']}")
    print(f"    Shared gradient evals per group : {reductions['shared_gradient_evals']}")
    print(f"    Reduction                       : "
          f"{reductions['gradient_reduction_pct']:.1f}%")
    print(f"    Direct grad-product evals       : {reductions['direct_product_evals']}")
    print(f"    Shared grad-product evals       : {reductions['shared_product_evals']}")
    print(f"    Product reduction               : "
          f"{reductions['product_reduction_pct']:.1f}%")


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------

CSV_FIELDS = [
    "candidate_id", "kernel", "tap_count", "hash_count", "adaptive",
    "halo", "group_x", "group_y", "group_threads",
    "tile_w", "tile_h", "tile_elements",
    "grad_w", "grad_h", "grad_elements",
    "tile_efficiency_pct", "luma_overhead_ratio",
    "variant",
    "shared_bytes",
    "direct_gradient_evals", "shared_gradient_evals",
    "gradient_reduction_pct",
]


def build_rows(candidates: dict, group_sizes: list[tuple[int, int]]) -> list[dict]:
    rows = []
    for cid, cand in candidates.items():
        tr = cand["tensor_radius"]
        halo = compute_halo(cand["filter_radius"], tr, cand["adaptive"])
        for gx, gy in group_sizes:
            tw, th, te = tile_dims(gx, gy, halo)
            gw, gh, ge = gradient_tile_dims(gx, gy, tr)
            group_threads = gx * gy
            efficiency = group_threads / te * 100.0
            overhead = te / group_threads
            red = operation_reduction(gx, gy, tr)
            for v in VARIANTS:
                sb = variant_shared_bytes(v, gx, gy, halo, tr)
                rows.append({
                    "candidate_id": cid,
                    "kernel": cand["kernel"],
                    "tap_count": cand["tap_count"],
                    "hash_count": cand["hash_count"],
                    "adaptive": int(cand["adaptive"]),
                    "halo": halo,
                    "group_x": gx,
                    "group_y": gy,
                    "group_threads": group_threads,
                    "tile_w": tw,
                    "tile_h": th,
                    "tile_elements": te,
                    "grad_w": gw,
                    "grad_h": gh,
                    "grad_elements": ge,
                    "tile_efficiency_pct": f"{efficiency:.2f}",
                    "luma_overhead_ratio": f"{overhead:.4f}",
                    "variant": v,
                    "shared_bytes": sb,
                    "direct_gradient_evals": red["direct_gradient_evals"],
                    "shared_gradient_evals": red["shared_gradient_evals"],
                    "gradient_reduction_pct": f"{red['gradient_reduction_pct']:.2f}",
                })
    return rows


def write_csv(rows: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows → {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--model", default=None,
                    help="Path to model directory (reads metadata.json if present)")
    ap.add_argument("--candidate", default=None,
                    help="Candidate ID to analyse (e.g. J0).  Defaults to all.")
    ap.add_argument("--group-size", nargs=2, type=int, metavar=("GX", "GY"),
                    default=None,
                    help="Thread group size (default: all standard sizes)")
    ap.add_argument("--variant", default=None,
                    help="Variant name (G0-G6, default: all)")
    ap.add_argument("--output", default=None,
                    help="Write CSV to this path (optional)")
    args = ap.parse_args(argv)

    # Build candidate set.
    candidates = dict(PHASE6_CANDIDATES)

    if args.model:
        model_dir = Path(args.model)
        if not model_dir.exists():
            print(f"Warning: model directory not found: {model_dir}", file=sys.stderr)
        else:
            meta = load_model_metadata(model_dir)
            # Guess candidate_id from directory name if not given.
            cid = args.candidate or model_dir.name.upper()
            if cid in candidates:
                candidates[cid] = candidate_from_metadata(meta, cid)
            elif meta:
                # Inject as a custom entry.
                custom: dict = {
                    "kernel": meta.get("filter_support", "UNKNOWN"),
                    "tap_count": int(meta.get("tap_count", 0)),
                    "hash_count": int(meta.get("hash_count", 1)),
                    "filter_radius": int(meta.get("required_halo", 2)),
                    "tensor_radius": 1,
                    "adaptive": bool(meta.get("hash_count", 1) > 1),
                }
                candidates[cid] = custom

    if args.candidate:
        cid = args.candidate.upper()
        if cid not in candidates:
            print(f"Error: unknown candidate '{cid}'.  "
                  f"Known: {list(candidates.keys())}", file=sys.stderr)
            return 1
        candidates = {cid: candidates[cid]}

    group_sizes: list[tuple[int, int]]
    if args.group_size:
        group_sizes = [(args.group_size[0], args.group_size[1])]
    else:
        group_sizes = GROUP_SIZES

    # Print summary table.
    for cid, cand in candidates.items():
        for gx, gy in group_sizes:
            print_summary(cid, cand, gx, gy)

    # CSV output.
    if args.output:
        rows = build_rows(candidates, group_sizes)
        if args.variant:
            rows = [r for r in rows if r["variant"] == args.variant]
        write_csv(rows, Path(args.output))
    elif not args.candidate and not args.model:
        # Default output location when invoked with no arguments.
        rows = build_rows(candidates, group_sizes)
        default_out = Path("outputs/phase6/cost_model/shared_memory_requirements.csv")
        write_csv(rows, default_out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
