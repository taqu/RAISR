"""Parquet manifest for Phase 9.5 reproducible dataset pipeline.

This is distinct from src/raisr/datasets/manifest.py (Phase 2 JSONL v2).
The Phase 9.5 manifest captures full provenance metadata for third-party
reproducibility.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError as e:
    raise ImportError("pyarrow is required: pip install pyarrow") from e


# ------------------------------------------------------------------ schema

@dataclass
class SampleRecord:
    """Full provenance record for one image sample in the Phase 9.5 dataset."""

    # --- Identity
    sample_id: str                       # unique within this dataset build
    source: str                          # 'gameir' | 'openimages' | 'pd12m'
    source_revision: str | None          # HF commit hash or metadata file hash
    source_sample_id: str | None         # original upstream identifier
    source_split: str | None             # upstream split designation ('train','val','test','')

    # --- Locator and local storage
    source_locator: str | None           # URL or HuggingFace repo path
    local_relative_path: str | None      # relative to dataset root (None if not downloaded)
    file_size_bytes: int | None
    file_sha256: str | None
    decoded_pixel_hash: str | None

    # --- Image properties
    width: int | None
    height: int | None
    image_format: str | None             # 'PNG', 'JPEG', etc.

    # --- License and attribution
    license_id: str | None               # SPDX identifier or 'custom'
    license_url: str | None
    author: str | None
    attribution: str | None
    license_metadata_status: str | None  # 'verified' | 'inferred' | 'unknown'

    # --- Grouping
    group_id: str | None                 # de-duplication group key
    scene_id: str | None
    sequence_id: str | None
    frame_id: str | None

    # --- Split assignment
    split: str | None                    # 'train' | 'val' | 'test'

    # --- Degradation
    normalization_id: str | None         # e.g. 'bicubic_aa_x2'
    degradation_tracks: str | None       # JSON array of track names
    training_overlap_status: str | None  # 'none' | 'duplicate_removed'

    # --- Validation
    validation_status: str | None        # 'ok' | 'rejected:<reason>'

    # --- Native LR/HR references (Phase 10)
    native_lr_relative_path: str | None = None  # relative path to native LR image (GameIR D1 only)


# ------------------------------------------------------------------ pyarrow schema

_PA_SCHEMA = pa.schema([
    pa.field("sample_id", pa.string(), nullable=False),
    pa.field("source", pa.string(), nullable=False),
    pa.field("source_revision", pa.string()),
    pa.field("source_sample_id", pa.string()),
    pa.field("source_split", pa.string()),
    pa.field("source_locator", pa.string()),
    pa.field("local_relative_path", pa.string()),
    pa.field("native_lr_relative_path", pa.string()),
    pa.field("file_size_bytes", pa.int64()),
    pa.field("file_sha256", pa.string()),
    pa.field("decoded_pixel_hash", pa.string()),
    pa.field("width", pa.int32()),
    pa.field("height", pa.int32()),
    pa.field("image_format", pa.string()),
    pa.field("license_id", pa.string()),
    pa.field("license_url", pa.string()),
    pa.field("author", pa.string()),
    pa.field("attribution", pa.string()),
    pa.field("license_metadata_status", pa.string()),
    pa.field("group_id", pa.string()),
    pa.field("scene_id", pa.string()),
    pa.field("sequence_id", pa.string()),
    pa.field("frame_id", pa.string()),
    pa.field("split", pa.string()),
    pa.field("normalization_id", pa.string()),
    pa.field("degradation_tracks", pa.string()),
    pa.field("training_overlap_status", pa.string()),
    pa.field("validation_status", pa.string()),
])


# ------------------------------------------------------------------ I/O

def save_manifest(records: list[SampleRecord], path: str | Path) -> None:
    """Save records to a Parquet file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows: dict[str, list] = {f.name: [] for f in _PA_SCHEMA}
    for rec in records:
        d = asdict(rec)
        for col in rows:
            rows[col].append(d.get(col))

    arrays = []
    for f in _PA_SCHEMA:
        col_data = rows[f.name]
        arrays.append(pa.array(col_data, type=f.type))

    table = pa.table(arrays, schema=_PA_SCHEMA)
    pq.write_table(table, path, compression="zstd")


def load_manifest(path: str | Path) -> list[SampleRecord]:
    """Load records from a Parquet file.

    Handles old Parquet files that are missing newer columns (e.g.
    ``native_lr_relative_path``) by backfilling them with null values.
    """
    path = Path(path)
    # Read without enforcing schema so old files missing new columns still load.
    table = pq.read_table(path)

    # Add any columns present in the current schema but absent from the file.
    col_names = [f.name for f in _PA_SCHEMA]
    for f in _PA_SCHEMA:
        if f.name not in table.schema.names:
            null_col = pa.array([None] * table.num_rows, type=f.type)
            table = table.append_column(f, null_col)

    records: list[SampleRecord] = []
    for i in range(table.num_rows):
        kwargs: dict[str, Any] = {}
        for col in col_names:
            val = table.column(col)[i].as_py()
            kwargs[col] = val
        records.append(SampleRecord(**kwargs))
    return records


def compute_fingerprint(records: list[SampleRecord]) -> str:
    """Compute a stable fingerprint from sample identities and assignments.

    Excludes absolute/local paths so the fingerprint is portable.
    """
    canon = sorted(
        json.dumps(
            {
                "sample_id": r.sample_id,
                "source": r.source,
                "source_sample_id": r.source_sample_id,
                "file_sha256": r.file_sha256,
                "split": r.split,
            },
            sort_keys=True,
        )
        for r in records
    )
    return hashlib.sha256(json.dumps(canon).encode("utf-8")).hexdigest()


def generate_dataset_info(
    records: list[SampleRecord],
    config: Any,
    source_revisions: dict[str, str],
    storage_report: dict[str, Any] | None = None,
) -> dict:
    """Generate a dataset_info.json-compatible dict for a frozen manifest."""
    split_counts: dict[str, int] = {}
    source_counts: dict[str, int] = {}
    for r in records:
        sp = r.split or "unknown"
        split_counts[sp] = split_counts.get(sp, 0) + 1
        src = r.source or "unknown"
        source_counts[src] = source_counts.get(src, 0) + 1

    return {
        "dataset_name": config.dataset.name,
        "dataset_version": config.dataset.version,
        "seed": config.dataset.seed,
        "target_samples": config.dataset.target_samples,
        "actual_samples": len(records),
        "fingerprint": compute_fingerprint(records),
        "source_revisions": source_revisions,
        "split_counts": split_counts,
        "source_counts": source_counts,
        "storage_report": storage_report or {},
    }
