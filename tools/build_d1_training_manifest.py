"""Build a D1 (GameIR native explicit_pair) training manifest, excluding val/test by provenance."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    with open(ROOT / "outputs/phase10/dataset/validation_manifest_d1.jsonl") as f:
        val_entries = [json.loads(l) for l in f.readlines()[1:]]
    with open(ROOT / "outputs/phase10/dataset/test_manifest_d1.jsonl") as f:
        test_entries = [json.loads(l) for l in f.readlines()[1:]]

    reserved = {e["provenance"] for e in val_entries + test_entries}

    hr_dir = ROOT / "datasets/gameir/hr"
    lr_dir = ROOT / "datasets/gameir/lr"
    lr_set = {f.name: f for f in lr_dir.glob("*.png")}

    header = {
        "manifest_version": 2,
        "root": "../../..",
        "scale": 2,
        "source": "gameir_native_training_d1",
    }

    entries = []
    for hr in sorted(hr_dir.glob("*.png")):
        lr_name = hr.name.replace("__hr.rgb", "__lr.rgb")
        if lr_name not in lr_set:
            continue
        base = hr.stem.replace("__hr.rgb", "")
        prov = f"phase9.5:{base}"
        if prov in reserved:
            continue

        parts = base.split("__")
        scene_id = parts[0]
        seq_id = parts[1] if len(parts) > 1 else "00"

        img_id = "gameir_d1_" + hashlib.sha256(prov.encode()).hexdigest()[:16]

        # Paths relative to ROOT so they match the manifest convention
        hr_rel = hr.relative_to(ROOT).as_posix()
        lr_rel = lr_set[lr_name].relative_to(ROOT).as_posix()

        entries.append({
            "bit_depth": 8,
            "category": "rendered",
            "color_space": "srgb_gamma",
            "dataset": "gameir",
            "degradation": "explicit_pair",
            "hr_height": 1440,
            "hr_path": hr_rel,
            "hr_width": 1920,
            "image_id": img_id,
            "lr_path": lr_rel,
            "provenance": prov,
            "scale": 2,
            "scene_id": scene_id,
            "sequence_id": seq_id,
            "source_group": f"{scene_id}__{seq_id}",
            "split": "train",
        })

    out_path = ROOT / "outputs/phase10/dataset/training_manifest_d1.jsonl"
    with open(out_path, "w") as f:
        f.write(json.dumps(header) + "\n")
        for e in entries:
            f.write(json.dumps(e) + "\n")

    print(f"Written {len(entries)} training entries to {out_path}")


if __name__ == "__main__":
    main()
