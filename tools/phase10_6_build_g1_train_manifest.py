"""Convert Phase 10.5 G1 JSONL manifests (v3, town-disjoint) to v2 format
compatible with `raisr accumulate`.

The v3 manifests use `track_b_split` instead of `split`; the RAISR Manifest
class requires `split`. This script writes v2 versions with `split` assigned
from `track_b_split`.

Usage:
  python tools/phase10_6_build_g1_train_manifest.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "outputs/phase10_5/dataset"
DST_DIR = ROOT / "outputs/phase10_5/dataset"


def convert(src_name: str, dst_name: str, expected_split: str, expected_count: int) -> int:
    src = SRC_DIR / src_name
    dst = DST_DIR / dst_name
    with open(src, encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    header = json.loads(lines[0])
    records = [json.loads(l) for l in lines[1:] if '"hr_path"' in l]

    # Build v2 header
    v2_header = {
        "manifest_version": 2,
        "root": header.get("root", "../../.."),
        "scale": header.get("scale", 2),
        "source": header.get("source", src_name),
    }

    converted = []
    for rec in records:
        track_split = rec.get("track_b_split", expected_split)
        if track_split != expected_split:
            continue
        r = dict(rec)
        r["split"] = expected_split
        # Drop v3-only fields that Manifest.normalize_record doesn't know about
        # (it uses **rec so extra fields survive as-is; keep them for provenance)
        converted.append(r)

    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(v2_header) + "\n")
        for r in converted:
            f.write(json.dumps(r, sort_keys=True) + "\n")

    n = len(converted)
    status = "OK" if n == expected_count else f"WARNING: expected {expected_count}"
    print(f"{dst.name}: {n} {expected_split} entries [{status}]")
    return n


def main() -> None:
    print("Building v2-compatible G1 manifests for `raisr accumulate` ...")
    convert("d1_g1_train_manifest.jsonl", "d1_g1_train_v2.jsonl", "train", 2263)
    convert("d1_g1_val_manifest.jsonl",   "d1_g1_val_v2.jsonl",   "val",   384)
    print("Done.")


if __name__ == "__main__":
    main()
