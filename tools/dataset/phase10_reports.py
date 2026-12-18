"""Phase 10 output file writers.

Generates inventory, statistics, fingerprint, and JSONL manifests from an
imported SampleRecord list.
"""
from __future__ import annotations

import datetime
import json
import os
from pathlib import Path

from .manifest import SampleRecord
from .training_loader import _record_to_jsonl, MANIFEST_VERSION


def write_phase10_reports(
    records: list[SampleRecord],
    stats: dict,
    output_dir: Path,
    version: str,
    seed: int,
    fingerprint: str,
    dataset_root: Path | None = None,
) -> None:
    """Write all Phase 10 output files to output_dir.

    Files written:
    - inventory.json
    - dataset_statistics.json
    - dataset_fingerprint.json
    - split_statistics.json
    - training_manifest.jsonl
    - validation_manifest.jsonl
    - test_manifest.jsonl
    """
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _dataset_root = Path(dataset_root).resolve() if dataset_root else Path.cwd().resolve()

    generated_at = datetime.datetime.utcnow().isoformat() + "Z"

    # ---------------------------------------------------------------- inventory.json
    source_inv: dict[str, dict] = {}
    for src in ("gameir", "openimages", "pd12m"):
        discovered_key = f"{src}_hr_discovered" if src == "gameir" else f"{src}_discovered"
        valid_key = f"{src}_hr_valid" if src == "gameir" else f"{src}_valid"
        rejected_key = f"{src}_hr_rejected" if src == "gameir" else f"{src}_rejected"
        source_inv[src] = {
            "discovered": stats.get(discovered_key, 0),
            "valid": stats.get(valid_key, 0),
            "rejected": stats.get(rejected_key, 0),
        }

    total_bytes = stats.get("total_storage_bytes", 0)
    inventory = {
        "dataset_version": version,
        "generated_at": generated_at,
        "total_records": len(records),
        "total_storage_bytes": total_bytes,
        "total_storage_gb": round(total_bytes / 1e9, 3),
        "sources": source_inv,
        "exact_duplicates_removed": stats.get("exact_duplicates_removed", 0),
        "near_duplicates_flagged": stats.get("near_duplicates_flagged", 0),
    }
    _write_json(output_dir / "inventory.json", inventory)

    # ---------------------------------------------------------------- dataset_statistics.json
    dataset_statistics = {
        "dataset_version": version,
        "seed": seed,
        "generated_at": generated_at,
        "statistics": stats,
    }
    _write_json(output_dir / "dataset_statistics.json", dataset_statistics)

    # ---------------------------------------------------------------- dataset_fingerprint.json
    fingerprint_doc = {
        "fingerprint": fingerprint,
        "dataset_version": version,
        "seed": seed,
        "total_records": len(records),
        "generated_at": generated_at,
    }
    _write_json(output_dir / "dataset_fingerprint.json", fingerprint_doc)

    # ---------------------------------------------------------------- split_statistics.json
    split_counts: dict[str, int] = stats.get("split_counts", {})
    source_counts: dict[str, int] = stats.get("source_counts", {})

    # Per-source-per-split counts
    per_source_split: dict[str, dict[str, int]] = {}
    for rec in records:
        src = rec.source or "unknown"
        sp = rec.split or "unknown"
        per_source_split.setdefault(src, {})
        per_source_split[src][sp] = per_source_split[src].get(sp, 0) + 1

    split_stats = {
        "dataset_version": version,
        "generated_at": generated_at,
        "split_counts": split_counts,
        "source_counts": source_counts,
        "per_source_split": per_source_split,
    }
    _write_json(output_dir / "split_statistics.json", split_stats)

    # ---------------------------------------------------------------- JSONL manifests
    # D0 track: all records, synthetic bicubic_aa degradation (primary training track)
    n_train_d0 = _write_jsonl_manifest(
        records=[r for r in records if r.split == "train"],
        output_path=output_dir / "training_manifest.jsonl",
        source_path=str(output_dir / "manifest.parquet"),
        dataset_root=_dataset_root,
        track="D0",
    )
    n_val_d0 = _write_jsonl_manifest(
        records=[r for r in records if r.split == "val"],
        output_path=output_dir / "validation_manifest.jsonl",
        source_path=str(output_dir / "manifest.parquet"),
        dataset_root=_dataset_root,
        track="D0",
    )
    n_test_d0 = _write_jsonl_manifest(
        records=[r for r in records if r.split == "test"],
        output_path=output_dir / "test_manifest.jsonl",
        source_path=str(output_dir / "manifest.parquet"),
        dataset_root=_dataset_root,
        track="D0",
    )
    # D1 track: GameIR native LR/HR pairs only (independent evaluation track)
    n_val_d1 = _write_jsonl_manifest(
        records=[r for r in records if r.split == "val"],
        output_path=output_dir / "validation_manifest_d1.jsonl",
        source_path=str(output_dir / "manifest.parquet"),
        dataset_root=_dataset_root,
        track="D1",
    )
    n_test_d1 = _write_jsonl_manifest(
        records=[r for r in records if r.split == "test"],
        output_path=output_dir / "test_manifest_d1.jsonl",
        source_path=str(output_dir / "manifest.parquet"),
        dataset_root=_dataset_root,
        track="D1",
    )
    # Auto track: for review / mixed use
    _write_jsonl_manifest(
        records=records,
        output_path=output_dir / "full_manifest.jsonl",
        source_path=str(output_dir / "manifest.parquet"),
        dataset_root=_dataset_root,
        track="auto",
    )

    print(f"\nReports written to {output_dir}")
    print(f"  D0 JSONL: train={n_train_d0}  val={n_val_d0}  test={n_test_d0}")
    print(f"  D1 JSONL (GameIR native pairs): val={n_val_d1}  test={n_test_d1}")


# ------------------------------------------------------------------ helpers

def _write_jsonl_manifest(
    records: list[SampleRecord],
    output_path: Path,
    source_path: str,
    dataset_root: Path | None = None,
    scale: int = 2,
    track: str = "D0",
) -> int:
    """Write a Phase 2 JSONL manifest for a subset of records.

    Returns number of records written.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    _root = Path(dataset_root).resolve() if dataset_root else Path.cwd().resolve()
    root_rel = os.path.relpath(_root, output_path.parent.resolve()).replace("\\", "/")

    header = {
        "manifest_version": MANIFEST_VERSION,
        "root": root_rel,
        "scale": scale,
        "source": source_path,
    }

    lines: list[str] = [json.dumps(header, sort_keys=True)]
    written = 0
    for rec in sorted(records, key=lambda r: r.sample_id):
        d = _record_to_jsonl(rec, _root, scale, track=track)
        if d is None:
            continue
        lines.append(json.dumps(d, sort_keys=True))
        written += 1

    tmp = output_path.with_name(output_path.name + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(output_path)
    return written


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
