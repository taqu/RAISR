"""Phase 6 variant search experiment runner (CPU planning side).

Generates benchmark configuration JSON files for the G0-G6 shared-memory
variants across all Phase 6 candidates.  Actual GPU execution is performed
by the downstream PowerShell / HLSL benchmark harness; this script only
produces the configuration manifests.

Usage
-----
    python experiments/phase6/run_variant_search.py \\
        --config configs/phase6/experiments/variant_search.toml \\
        --output outputs/phase6/variant_search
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
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ImportError:
        tomllib = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Defaults (used when no TOML config is supplied)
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

VARIANTS = ["G0", "G1", "G2", "G3", "G4", "G5", "G6"]

DEFAULT_GROUP_X = 8
DEFAULT_GROUP_Y = 8


# ---------------------------------------------------------------------------
# Geometry helpers (duplicated from tools/analyze_shared_memory for independence)
# ---------------------------------------------------------------------------

def compute_halo(filter_radius: int, tensor_radius: int, adaptive: bool) -> int:
    if adaptive:
        return max(filter_radius, tensor_radius + 1)
    return max(filter_radius, 1)


def tile_elements(group_x: int, group_y: int, halo: int) -> int:
    return (group_x + 2 * halo) * (group_y + 2 * halo)


def gradient_elements(group_x: int, group_y: int, tensor_radius: int) -> int:
    return (group_x + 2 * tensor_radius) * (group_y + 2 * tensor_radius)


def variant_shared_bytes(variant: str, group_x: int, group_y: int,
                         halo: int, tensor_radius: int) -> int:
    te = tile_elements(group_x, group_y, halo)
    ge = gradient_elements(group_x, group_y, tensor_radius)
    gw = group_x + 2 * tensor_radius
    gh = group_y + 2 * tensor_radius
    luma = te * 4
    if variant == "G0":
        return 0
    elif variant == "G1":
        return luma
    elif variant == "G2":
        return te * 12
    elif variant == "G3":
        return luma + 2 * ge * 4
    elif variant == "G4":
        return luma + ge * 12
    elif variant in ("G5", "G6"):
        return luma + ge * 12 + 3 * gw * gh * 4
    raise ValueError(f"Unknown variant: {variant!r}")


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(config_path: Path) -> dict:
    """Load a TOML experiment config, or return an empty dict."""
    if not config_path.exists():
        print(f"Warning: config not found: {config_path}", file=sys.stderr)
        return {}
    if tomllib is None:
        print("Warning: tomllib/tomli not available; ignoring config file.",
              file=sys.stderr)
        return {}
    with open(config_path, "rb") as f:
        return tomllib.load(f)


def candidates_from_config(cfg: dict) -> dict[str, dict]:
    """Extract candidates from TOML config, falling back to defaults."""
    raw = cfg.get("candidates", {})
    if not raw:
        return PHASE6_CANDIDATES
    result: dict[str, dict] = {}
    for cid, entry in raw.items():
        result[cid] = {
            "kernel":        entry.get("kernel", "UNKNOWN"),
            "tap_count":     int(entry.get("tap_count", 0)),
            "hash_count":    int(entry.get("hash_count", 1)),
            "filter_radius": int(entry.get("filter_radius", 2)),
            "tensor_radius": int(entry.get("tensor_radius", 1)),
            "adaptive":      bool(entry.get("adaptive", False)),
            "model_path":    entry.get("model_path", ""),
        }
    return result


def variants_from_config(cfg: dict) -> list[str]:
    return cfg.get("experiment", {}).get("variants", VARIANTS)


def group_size_from_config(cfg: dict) -> tuple[int, int]:
    gx = cfg.get("experiment", {}).get("group_x", DEFAULT_GROUP_X)
    gy = cfg.get("experiment", {}).get("group_y", DEFAULT_GROUP_Y)
    return int(gx), int(gy)


# ---------------------------------------------------------------------------
# Configuration generation
# ---------------------------------------------------------------------------

def build_workload_config(candidate_id: str, cand: dict,
                          variant: str, group_x: int, group_y: int) -> dict:
    """Build the JSON workload configuration for one candidate × variant."""
    tr = cand["tensor_radius"]
    halo = compute_halo(cand["filter_radius"], tr, cand["adaptive"])
    sb = variant_shared_bytes(variant, group_x, group_y, halo, tr)
    return {
        "candidate_id": candidate_id,
        "kernel": cand["kernel"],
        "tap_count": cand["tap_count"],
        "hash_count": cand["hash_count"],
        "adaptive": cand["adaptive"],
        "filter_radius": cand["filter_radius"],
        "tensor_radius": tr,
        "halo": halo,
        "group_x": group_x,
        "group_y": group_y,
        "variant": variant,
        "shared_bytes_theoretical": sb,
        "model_path": cand.get("model_path", ""),
        "phase": "phase6_variant_search",
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--config", default="configs/phase6/experiments/variant_search.toml",
                    help="TOML experiment config")
    ap.add_argument("--output", required=True,
                    help="Output directory for configuration JSONs and manifest")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print what would be written without writing files")
    args = ap.parse_args(argv)

    cfg = load_config(Path(args.config))
    candidates = candidates_from_config(cfg)
    variants = variants_from_config(cfg)
    group_x, group_y = group_size_from_config(cfg)

    out_dir = Path(args.output)
    conf_dir = out_dir / "configurations"

    if not args.dry_run:
        conf_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries: list[dict] = []
    total = 0

    for cid, cand in candidates.items():
        for variant in variants:
            workload = build_workload_config(cid, cand, variant, group_x, group_y)
            filename = f"{cid.lower()}_{variant.lower()}.json"
            conf_path = conf_dir / filename

            if args.dry_run:
                print(f"[dry-run] Would write: {conf_path}")
            else:
                with open(conf_path, "w", encoding="utf-8") as f:
                    json.dump(workload, f, indent=2)

            manifest_entries.append({
                "config_path": str(conf_path),
                "candidate_id": cid,
                "variant": variant,
                "group_x": group_x,
                "group_y": group_y,
                "shared_bytes": workload["shared_bytes_theoretical"],
            })
            total += 1

    manifest = {
        "phase": "phase6_variant_search",
        "total_configurations": total,
        "group_x": group_x,
        "group_y": group_y,
        "variants": variants,
        "candidates": list(candidates.keys()),
        "configurations": manifest_entries,
    }

    manifest_path = out_dir / "variant_search_manifest.json"
    if args.dry_run:
        print(f"[dry-run] Would write manifest: {manifest_path}")
        print(f"  {total} configuration(s) across "
              f"{len(candidates)} candidate(s) × {len(variants)} variant(s)")
    else:
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        print(f"Wrote {total} configurations → {conf_dir}")
        print(f"Manifest → {manifest_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
