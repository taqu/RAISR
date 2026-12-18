"""
Stage 10.5.1 — Dataset isolation and group-disjoint evaluation audit.

Reads the Phase 10 full manifest, extracts scene/sequence metadata,
constructs group-disjoint train/val/test splits, and writes outputs to
outputs/phase10_5/dataset/.
"""

import argparse
import collections
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False


ROOT = Path(__file__).parent.parent
PHASE10_DATASET = ROOT / "outputs" / "phase10" / "dataset"
OUT_DIR = ROOT / "outputs" / "phase10_5" / "dataset"


# ---------------------------------------------------------------------------
# Filename parsing
# ---------------------------------------------------------------------------

GAMEIR_PATTERN = re.compile(
    r"(?P<type>dynamic|static)_(?P<town>town\d+)__(?P<seq>\d+)__(?P<frame>\d+)__hr"
)


def parse_gameir_filename(path: str) -> dict | None:
    name = os.path.basename(path)
    m = GAMEIR_PATTERN.search(name)
    if not m:
        return None
    return {
        "scene_type": m.group("type"),
        "town": m.group("town"),
        "seq": m.group("seq"),
        "frame": m.group("frame"),
        "scene_id": f"{m.group('type')}_{m.group('town')}",
        "sequence_id": m.group("seq"),
        "source_group": f"{m.group('type')}_{m.group('town')}__{m.group('seq')}",
    }


# ---------------------------------------------------------------------------
# Manifest loading
# ---------------------------------------------------------------------------

def load_manifest(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            # skip header records
            if "manifest_version" in d and "hr_path" not in d:
                continue
            records.append(d)
    return records


# ---------------------------------------------------------------------------
# Group inventory
# ---------------------------------------------------------------------------

def build_group_inventory(records: list[dict]) -> dict:
    gameir = [r for r in records if r.get("dataset") == "gameir"]

    scenes: dict[str, set] = collections.defaultdict(set)
    seq_frames: dict[str, list] = collections.defaultdict(list)
    towns: set[str] = set()
    types: set[str] = set()

    for r in gameir:
        sid = r.get("scene_id") or ""
        seq = r.get("sequence_id") or ""
        sg = r.get("source_group") or ""
        hr = r.get("hr_path", "")

        if not sid:
            parsed = parse_gameir_filename(hr)
            if parsed:
                sid = parsed["scene_id"]
                seq = parsed["sequence_id"]
                sg = parsed["source_group"]

        if sid:
            scenes[sid].add(seq)
            seq_frames[sg].append(r.get("image_id", ""))
            parts = sid.split("_", 1)
            if len(parts) == 2:
                types.add(parts[0])
                towns.add(parts[1])

    inventory = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_gameir_frames": len(gameir),
        "towns": sorted(towns),
        "scene_types": sorted(types),
        "scenes": {
            sid: {
                "sequences": sorted(seqs),
                "sequence_count": len(seqs),
                "frame_count": sum(len(seq_frames[f"{sid}__{sq}"]) for sq in seqs),
            }
            for sid, seqs in sorted(scenes.items())
        },
        "total_scenes": len(scenes),
        "total_sequences": sum(len(v) for v in scenes.values()),
    }
    return inventory


# ---------------------------------------------------------------------------
# Phase 10 split audit
# ---------------------------------------------------------------------------

def audit_original_split(records: list[dict]) -> dict:
    gameir = [r for r in records if r.get("dataset") == "gameir"]

    # For each split, track which scenes/sequences appear
    split_scenes: dict[str, set] = collections.defaultdict(set)
    split_seqs: dict[str, set] = collections.defaultdict(set)

    for r in gameir:
        split = r.get("split", "unknown")
        sid = r.get("scene_id", "")
        sg = r.get("source_group", "")
        split_scenes[split].add(sid)
        split_seqs[split].add(sg)

    # Find cross-split contamination
    all_splits = list(split_scenes.keys())
    scene_contamination = []
    seq_contamination = []

    for i, s1 in enumerate(all_splits):
        for s2 in all_splits[i + 1:]:
            shared_scenes = split_scenes[s1] & split_scenes[s2]
            shared_seqs = split_seqs[s1] & split_seqs[s2]
            if shared_scenes:
                scene_contamination.append({
                    "splits": [s1, s2],
                    "shared_scenes": sorted(shared_scenes),
                    "count": len(shared_scenes),
                })
            if shared_seqs:
                seq_contamination.append({
                    "splits": [s1, s2],
                    "shared_sequences": sorted(shared_seqs),
                    "count": len(shared_seqs),
                })

    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase10_split_type": "frame_disjoint",
        "split_summary": {
            split: {
                "frames": sum(1 for r in gameir if r.get("split") == split),
                "scenes": sorted(split_scenes[split]),
                "scene_count": len(split_scenes[split]),
                "sequences": len(split_seqs[split]),
            }
            for split in sorted(split_scenes.keys())
        },
        "scene_contamination": scene_contamination,
        "sequence_contamination": seq_contamination,
        "is_scene_disjoint": len(scene_contamination) == 0,
        "is_sequence_disjoint": len(seq_contamination) == 0,
        "evaluation_track": "Track A: within-scene, unseen-frame evaluation",
    }
    return audit


# ---------------------------------------------------------------------------
# Group-disjoint split construction
# ---------------------------------------------------------------------------

def build_group_disjoint_split(
    records: list[dict],
    val_towns: list[str] | None = None,
    test_towns: list[str] | None = None,
) -> dict:
    """
    Assign towns to train/val/test such that no town appears in more than one split.

    Default: 6 towns train, 1 val, 1 test.
    """
    gameir = [r for r in records if r.get("dataset") == "gameir"]

    # Collect unique towns from scene_ids
    towns: set[str] = set()
    for r in gameir:
        sid = r.get("scene_id", "")
        if sid:
            # e.g. dynamic_town01
            parts = sid.split("_")
            for p in parts:
                if p.startswith("town"):
                    towns.add(p)

    towns_sorted = sorted(towns)
    n = len(towns_sorted)

    # Default: last town = test, second-to-last = val, rest = train
    if test_towns is None:
        test_towns = [towns_sorted[-1]]
    if val_towns is None:
        val_towns = [towns_sorted[-2]]

    train_towns = [t for t in towns_sorted if t not in val_towns and t not in test_towns]

    def town_of(r: dict) -> str | None:
        sid = r.get("scene_id", "")
        for part in sid.split("_"):
            if part.startswith("town"):
                return part
        return None

    split_map: dict[str, str] = {}
    for r in gameir:
        t = town_of(r)
        if t in test_towns:
            split_map[r.get("image_id", "")] = "test"
        elif t in val_towns:
            split_map[r.get("image_id", "")] = "val"
        else:
            split_map[r.get("image_id", "")] = "train"

    counts = collections.Counter(split_map.values())

    split_info = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split_strategy": "town_disjoint",
        "train_towns": sorted(train_towns),
        "val_towns": sorted(val_towns),
        "test_towns": sorted(test_towns),
        "frame_counts": dict(counts),
        "total_gameir_frames": len(gameir),
        "evaluation_track": "Track B: unseen-town evaluation",
        "note": (
            "Scene types (dynamic/static) are preserved within each town. "
            "No town appears in more than one split."
        ),
        "split_id_map": split_map,
    }
    return split_info


# ---------------------------------------------------------------------------
# Duplicate audit
# ---------------------------------------------------------------------------

def audit_duplicates(records: list[dict]) -> dict:
    gameir = [r for r in records if r.get("dataset") == "gameir"]

    seen_pixel_hashes: dict[str, list] = collections.defaultdict(list)
    seen_hr_paths: dict[str, list] = collections.defaultdict(list)

    for r in gameir:
        ph = r.get("pixel_sha256") or r.get("hr_sha256", "")
        hp = r.get("hr_path", "")
        iid = r.get("image_id", "")
        if ph:
            seen_pixel_hashes[ph].append(iid)
        if hp:
            seen_hr_paths[hp].append(iid)

    exact_dups = {h: ids for h, ids in seen_pixel_hashes.items() if len(ids) > 1}
    path_dups = {p: ids for p, ids in seen_hr_paths.items() if len(ids) > 1}

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_gameir_frames": len(gameir),
        "exact_pixel_duplicates": {
            "count": len(exact_dups),
            "groups": [{"hash": h, "ids": ids} for h, ids in sorted(exact_dups.items())],
        },
        "path_duplicates": {
            "count": len(path_dups),
            "groups": [{"path": p, "ids": ids} for p, ids in sorted(path_dups.items())],
        },
        "near_duplicate_check": "not_implemented",
        "near_duplicate_note": (
            "Near-duplicate detection requires image comparison; "
            "sequences with consecutive frames are expected near-duplicates by design."
        ),
    }


# ---------------------------------------------------------------------------
# Generalization protocol
# ---------------------------------------------------------------------------

def build_generalization_protocol(inventory: dict, audit: dict, grouped: dict) -> dict:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol_version": "1.0",
        "evaluation_tracks": {
            "track_a": {
                "name": "Within-scene, unseen-frame evaluation",
                "description": (
                    "Phase 10 frame-disjoint split. "
                    "Scenes and sequences appear in both training and test sets. "
                    "Measures memorization resistance within a scene."
                ),
                "source_manifests": [
                    "outputs/phase10/dataset/test_manifest_d1.jsonl",
                    "outputs/phase10/dataset/test_manifest.jsonl",
                ],
                "scene_disjoint": audit.get("is_scene_disjoint", False),
                "sequence_disjoint": audit.get("is_sequence_disjoint", False),
            },
            "track_b": {
                "name": "Unseen-town evaluation",
                "description": (
                    "Group-disjoint split. "
                    "No town appears in more than one split partition. "
                    "Measures generalization to unseen rendering environments."
                ),
                "train_towns": grouped.get("train_towns", []),
                "val_towns": grouped.get("val_towns", []),
                "test_towns": grouped.get("test_towns", []),
                "frame_counts": grouped.get("frame_counts", {}),
                "evaluation_track": "Track B: unseen-town evaluation",
            },
        },
        "generalization_limitations": [
            "GameIR towns share the same rendering engine and asset library.",
            "Town-level isolation does not guarantee sensor/lighting independence.",
            "All scenes share the same 2× downscale degradation model.",
            "Population is insufficient to claim cross-engine generalization.",
            "Track A test population was observed during Phase 10; "
            "Track B provides a held-out evaluation.",
        ],
        "population_note": (
            f"Dataset contains {inventory['total_scenes']} scenes across "
            f"{len(inventory['towns'])} towns with {inventory['total_sequences']} sequences."
        ),
    }


# ---------------------------------------------------------------------------
# Dataset fingerprint
# ---------------------------------------------------------------------------

def compute_fingerprint(records: list[dict]) -> dict:
    gameir = [r for r in records if r.get("dataset") == "gameir"]
    ids = sorted(r.get("image_id", "") for r in gameir)
    h = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase10_5_dataset_fingerprint": h,
        "gameir_frame_count": len(gameir),
        "gameir_image_ids_sha256": h,
        "source_manifest": str(PHASE10_DATASET / "full_manifest.jsonl"),
    }


# ---------------------------------------------------------------------------
# Grouped manifest
# ---------------------------------------------------------------------------

def build_grouped_manifest(records: list[dict], grouped: dict) -> list[dict]:
    split_map = grouped.get("split_id_map", {})
    gameir = [r for r in records if r.get("dataset") == "gameir"]

    result = []
    for r in gameir:
        iid = r.get("image_id", "")
        new_split = split_map.get(iid, "unassigned")
        entry = dict(r)
        entry["track_a_split"] = r.get("split", "unknown")
        entry["track_b_split"] = new_split
        result.append(entry)
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 10.5 dataset audit")
    parser.add_argument(
        "--val-towns",
        nargs="+",
        default=None,
        help="Towns to assign to val in group-disjoint split",
    )
    parser.add_argument(
        "--test-towns",
        nargs="+",
        default=None,
        help="Towns to assign to test in group-disjoint split",
    )
    args = parser.parse_args()

    manifest_path = PHASE10_DATASET / "full_manifest.jsonl"
    if not manifest_path.exists():
        print(f"ERROR: manifest not found: {manifest_path}", file=sys.stderr)
        sys.exit(1)

    print("Loading Phase 10 manifest...")
    records = load_manifest(manifest_path)
    print(f"  Loaded {len(records)} records")

    gameir = [r for r in records if r.get("dataset") == "gameir"]
    print(f"  GameIR records: {len(gameir)}")

    print("Building group inventory...")
    inventory = build_group_inventory(records)
    print(f"  Scenes: {inventory['total_scenes']}, Sequences: {inventory['total_sequences']}")

    print("Auditing original Phase 10 split...")
    audit = audit_original_split(records)
    print(f"  Scene-disjoint: {audit['is_scene_disjoint']}")
    print(f"  Sequence-disjoint: {audit['is_sequence_disjoint']}")
    if audit["scene_contamination"]:
        print(f"  Scene contamination found in {len(audit['scene_contamination'])} split pairs")

    print("Building group-disjoint split (town-level)...")
    grouped = build_group_disjoint_split(records, args.val_towns, args.test_towns)
    print(f"  Train towns: {grouped['train_towns']}")
    print(f"  Val towns: {grouped['val_towns']}")
    print(f"  Test towns: {grouped['test_towns']}")
    print(f"  Frame counts: {grouped['frame_counts']}")

    print("Auditing duplicates...")
    dup_audit = audit_duplicates(records)
    print(f"  Exact pixel duplicates: {dup_audit['exact_pixel_duplicates']['count']}")

    print("Building generalization protocol...")
    protocol = build_generalization_protocol(inventory, audit, grouped)

    print("Computing fingerprint...")
    fingerprint = compute_fingerprint(records)
    print(f"  Fingerprint: {fingerprint['phase10_5_dataset_fingerprint'][:16]}...")

    print("Building grouped manifest...")
    grouped_manifest = build_grouped_manifest(records, grouped)

    # Write outputs
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    def write_json(name: str, data) -> None:
        p = OUT_DIR / name
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"  Wrote {name} ({p.stat().st_size:,} bytes)")

    print(f"\nWriting outputs to {OUT_DIR} ...")

    # Remove split_id_map from grouped output (too large for JSON)
    grouped_out = {k: v for k, v in grouped.items() if k != "split_id_map"}
    write_json("group_inventory.json", inventory)
    write_json("original_split_audit.json", audit)
    write_json("grouped_split_statistics.json", grouped_out)
    write_json("duplicate_audit.json", dup_audit)
    write_json("generalization_protocol.json", protocol)
    write_json("dataset_fingerprint.json", fingerprint)

    # Write grouped manifest as JSONL
    manifest_out = OUT_DIR / "grouped_manifest.jsonl"
    with open(manifest_out, "w", encoding="utf-8") as f:
        f.write(json.dumps({"manifest_version": 3, "note": "phase10_5 track_a+track_b assignments"}) + "\n")
        for entry in grouped_manifest:
            f.write(json.dumps(entry) + "\n")
    print(f"  Wrote grouped_manifest.jsonl ({manifest_out.stat().st_size:,} bytes, {len(grouped_manifest)} records)")

    if HAS_PANDAS:
        df_out = OUT_DIR / "grouped_manifest.parquet"
        import pandas as pd
        pd.DataFrame(grouped_manifest).to_parquet(df_out, index=False)
        print(f"  Wrote grouped_manifest.parquet ({df_out.stat().st_size:,} bytes)")
    else:
        print("  pandas not available; skipping .parquet output")

    print("\nStage 10.5.1 complete.")
    print(f"  Track A: {audit['evaluation_track']}")
    print(f"  Track B: {protocol['evaluation_tracks']['track_b']['description']}")


if __name__ == "__main__":
    main()
