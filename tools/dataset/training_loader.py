"""Integration between Phase 9.5 Parquet manifests and the Phase 2 JSONL pipeline.

Converts a frozen Phase 9.5 Parquet manifest into the Phase 2 JSONL format
consumed by `raisr train --dataset`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .manifest import SampleRecord, load_manifest

# Phase 2 JSONL required fields (from src/raisr/datasets/manifest.py):
# ("image_id", "dataset", "category", "split", "hr_path", "scale", "source_group")

MANIFEST_VERSION = 2

_SOURCE_TO_CATEGORY = {
    "gameir": "rendered",
    "openimages": "natural",
    "pd12m": "natural",
}

_SOURCE_TO_DATASET_PREFIX = {
    "gameir": "gameir",
    "openimages": "openimages_v7",
    "pd12m": "pd12m",
}


def _infer_degradation(rec: SampleRecord) -> str:
    """Map Phase 9.5 degradation track to Phase 2 degradation string."""
    tracks_raw = rec.degradation_tracks
    if tracks_raw:
        try:
            tracks = json.loads(tracks_raw)
        except (json.JSONDecodeError, TypeError):
            tracks = []
        if "D1" in tracks or "explicit_pair" in tracks:
            return "explicit_pair"
    return "bicubic_aa"


def _record_to_jsonl(
    rec: SampleRecord,
    root: Path,
    scale: int = 2,
    track: str = "auto",  # "auto" | "D0" | "D1"
) -> dict | None:
    """Convert a SampleRecord to a Phase 2 JSONL record dict.

    Args:
        rec: SampleRecord to convert.
        root: Dataset root (unused; paths are already relative).
        scale: Upscaling factor.
        track: Degradation track to use:
            "auto"  — use native LR if available (D1), otherwise synthetic (D0).
            "D0"    — always use synthetic bicubic_aa degradation (lr_path=None).
            "D1"    — only include records with native LR; skip others.

    Returns None if the record lacks a local_relative_path or track="D1" with no native LR.
    """
    if not rec.local_relative_path:
        return None

    hr_path = rec.local_relative_path
    source = rec.source or "unknown"

    # Determine native LR availability
    native_lr = getattr(rec, "native_lr_relative_path", None)
    has_d1 = False
    if native_lr:
        tracks_raw = rec.degradation_tracks
        if tracks_raw:
            try:
                tracks = json.loads(tracks_raw)
            except (json.JSONDecodeError, TypeError):
                tracks = []
            if "D1" in tracks:
                has_d1 = True

    if track == "D1":
        if not has_d1:
            return None
        lr_path: str | None = native_lr
        degradation = "explicit_pair"
    elif track == "D0":
        lr_path = None
        degradation = "bicubic_aa"
    else:  # auto
        if has_d1:
            lr_path = native_lr
            degradation = "explicit_pair"
        else:
            lr_path = None
            degradation = "bicubic_aa"

    return {
        "image_id": rec.sample_id,
        "dataset": _SOURCE_TO_DATASET_PREFIX.get(source, source),
        "category": _SOURCE_TO_CATEGORY.get(source, "natural"),
        "split": rec.split or "train",
        "hr_path": hr_path,
        "scale": scale,
        "source_group": rec.group_id or rec.sequence_id or rec.scene_id or rec.sample_id,
        # Optional fields
        "lr_path": lr_path,
        "hr_width": rec.width,
        "hr_height": rec.height,
        "degradation": degradation,
        "hr_sha256": rec.file_sha256,
        "pixel_sha256": rec.decoded_pixel_hash,
        "sequence_id": rec.sequence_id,
        "scene_id": rec.scene_id,
        "provenance": f"phase9.5:{rec.source_locator or rec.source_sample_id or ''}",
        "color_space": "srgb_gamma",
        "bit_depth": 8,
    }


def manifest_to_jsonl(
    parquet_path: str | Path,
    root: str | Path,
    output_jsonl: str | Path,
    split: str | None = None,
    sources: list[str] | None = None,
    scale: int = 2,
) -> int:
    """Convert a Phase 9.5 Parquet manifest to a Phase 2 JSONL manifest.

    Args:
        parquet_path: Path to the .parquet manifest file.
        root: Dataset root directory (images are stored relative to this).
        output_jsonl: Destination .jsonl file path.
        split: If provided, include only records with this split value.
        sources: If provided, include only records from these sources.
        scale: Super-resolution scale factor (written to every record).

    Returns:
        Number of records written.
    """
    parquet_path = Path(parquet_path)
    root = Path(root)
    output_jsonl = Path(output_jsonl)

    records = load_manifest(parquet_path)

    # Filter
    if split:
        records = [r for r in records if r.split == split]
    if sources:
        records = [r for r in records if r.source in sources]

    # Only include downloaded+validated records
    records = [r for r in records if r.local_relative_path and r.validation_status == "ok"]

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    header = {
        "manifest_version": MANIFEST_VERSION,
        "root": ".",
        "scale": scale,
        "source": str(parquet_path),
    }

    lines: list[str] = [json.dumps(header, sort_keys=True)]
    written = 0
    for rec in sorted(records, key=lambda r: r.sample_id):
        d = _record_to_jsonl(rec, root, scale)
        if d is None:
            continue
        lines.append(json.dumps(d, sort_keys=True))
        written += 1

    tmp = output_jsonl.with_name(output_jsonl.name + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(output_jsonl)

    return written
