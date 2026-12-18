"""
Stage 10.5.3 — Build group-disjoint D1 training manifests for Phase 10.5.

Creates train/val/test manifests using the town-disjoint split from Stage 10.5.1:
  - Track B train: towns 01-06
  - Track B val:   town07
  - Track B test:  town08

Models trained on this data are labeled G1 (grouped, Track B).

Outputs:
  outputs/phase10_5/dataset/
    d1_g1_train_manifest.jsonl
    d1_g1_val_manifest.jsonl
    d1_g1_test_manifest.jsonl
    d1_g1_split_statistics.json
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).parent.parent
PHASE10_D1_TRAIN = ROOT / "outputs" / "phase10" / "dataset" / "training_manifest_d1.jsonl"
PHASE10_D1_VAL = ROOT / "outputs" / "phase10" / "dataset" / "validation_manifest_d1.jsonl"
PHASE10_D1_TEST = ROOT / "outputs" / "phase10" / "dataset" / "test_manifest_d1.jsonl"
OUT_DIR = ROOT / "outputs" / "phase10_5" / "dataset"

# Town-disjoint split (from Stage 10.5.1)
TRAIN_TOWNS = {"town01", "town02", "town03", "town04", "town05", "town06"}
VAL_TOWNS = {"town07"}
TEST_TOWNS = {"town08"}

TOWN_PATTERN = re.compile(r"(town\d+)")


def town_of(hr_path: str) -> str | None:
    m = TOWN_PATTERN.search(hr_path)
    return m.group(1) if m else None


def load_manifest_records(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line.strip())
            if "hr_path" in d:
                records.append(d)
    return records


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Collect all GameIR D1 records
    all_records = []
    for src in [PHASE10_D1_TRAIN, PHASE10_D1_VAL, PHASE10_D1_TEST]:
        if src.exists():
            all_records.extend(load_manifest_records(src))
    print(f"Total D1 records loaded: {len(all_records)}")

    # Also scan the full GameIR dataset to get all pairs not in Phase 10 test/val
    # (the training_manifest_d1 may already exclude val/test)
    hr_dir = ROOT / "datasets" / "gameir" / "hr"
    lr_dir = ROOT / "datasets" / "gameir" / "lr"

    # Load Phase 10 val/test image IDs to exclude from training
    phase10_val_test_ids = set()
    for path in [PHASE10_D1_VAL, PHASE10_D1_TEST]:
        if path.exists():
            for rec in load_manifest_records(path):
                phase10_val_test_ids.add(rec.get("image_id", ""))
                # Also track provenance
                phase10_val_test_ids.add(rec.get("provenance", ""))

    # Build from scratch from the filesystem (all GameIR pairs)
    all_gameir = []
    for hr_path in sorted(hr_dir.glob("*.png")):
        lr_name = hr_path.name.replace("__hr.rgb", "__lr.rgb")
        lr_path = lr_dir / lr_name
        if not lr_path.exists():
            continue

        base = hr_path.stem.replace("__hr.rgb", "")
        prov = f"phase9.5:{base}"

        town = town_of(hr_path.name)
        parts = base.split("__")
        scene_id = parts[0] if parts else ""
        seq_id = parts[1] if len(parts) > 1 else "00"

        img_id = "gameir_d1_g1_" + hashlib.sha256(prov.encode()).hexdigest()[:16]

        all_gameir.append({
            "bit_depth": 8,
            "category": "rendered",
            "color_space": "srgb_gamma",
            "dataset": "gameir",
            "degradation": "explicit_pair",
            "hr_height": 1440,
            "hr_path": hr_path.relative_to(ROOT).as_posix(),
            "hr_width": 1920,
            "image_id": img_id,
            "lr_path": lr_path.relative_to(ROOT).as_posix(),
            "provenance": prov,
            "scale": 2,
            "scene_id": scene_id,
            "sequence_id": seq_id,
            "source_group": f"{scene_id}__{seq_id}",
            "town": town,
        })

    print(f"Total GameIR pairs found: {len(all_gameir)}")

    # Assign to town-disjoint splits
    train_recs, val_recs, test_recs = [], [], []
    for rec in all_gameir:
        town = rec.get("town")
        if town in TRAIN_TOWNS:
            # Also exclude Phase 10 val/test to avoid contamination with Phase 10 test
            # (Actually G1 uses a completely different split, so we include everything from train towns)
            rec["track_b_split"] = "train"
            train_recs.append(rec)
        elif town in VAL_TOWNS:
            rec["track_b_split"] = "val"
            val_recs.append(rec)
        elif town in TEST_TOWNS:
            rec["track_b_split"] = "test"
            test_recs.append(rec)
        else:
            print(f"  Unknown town: {town} for {rec['hr_path']}")

    print(f"G1 split: train={len(train_recs)} val={len(val_recs)} test={len(test_recs)}")

    def write_manifest(records: list[dict], path: Path, source_name: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps({
                "manifest_version": 3,
                "root": "../../..",
                "scale": 2,
                "source": source_name,
                "split_strategy": "town_disjoint_G1",
                "train_towns": sorted(TRAIN_TOWNS),
                "val_towns": sorted(VAL_TOWNS),
                "test_towns": sorted(TEST_TOWNS),
                "generated_at": datetime.now(timezone.utc).isoformat(),
            }) + "\n")
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        print(f"  Wrote {path.name} ({len(records)} records)")

    write_manifest(train_recs, OUT_DIR / "d1_g1_train_manifest.jsonl", "gameir_d1_g1_train")
    write_manifest(val_recs, OUT_DIR / "d1_g1_val_manifest.jsonl", "gameir_d1_g1_val")
    write_manifest(test_recs, OUT_DIR / "d1_g1_test_manifest.jsonl", "gameir_d1_g1_test")

    # Write statistics
    stats = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split_strategy": "town_disjoint_G1",
        "evaluation_track": "Track B: unseen-town generalization",
        "train_towns": sorted(TRAIN_TOWNS),
        "val_towns": sorted(VAL_TOWNS),
        "test_towns": sorted(TEST_TOWNS),
        "split_counts": {
            "train": len(train_recs),
            "val": len(val_recs),
            "test": len(test_recs),
        },
        "total_gameir_frames": len(all_gameir),
        "note": (
            "G1 models are trained on towns 01-06 and evaluated on town 08 "
            "(held-out, never seen during training). "
            "This provides scene-independent generalization measurement."
        ),
    }

    stats_path = OUT_DIR / "d1_g1_split_statistics.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  Wrote d1_g1_split_statistics.json")

    print("\nGroup-disjoint D1 manifests complete.")
    print(f"  Training images: {len(train_recs)} (from {sorted(TRAIN_TOWNS)})")
    print(f"  Validation images: {len(val_recs)} (from {sorted(VAL_TOWNS)})")
    print(f"  Test images: {len(test_recs)} (from {sorted(TEST_TOWNS)})")


if __name__ == "__main__":
    main()
