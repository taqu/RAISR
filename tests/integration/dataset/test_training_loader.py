"""Integration tests for tools/dataset/training_loader.py.

Tests the manifest_to_jsonl conversion from Phase 9.5 Parquet to Phase 2 JSONL.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import numpy as np
from PIL import Image


def _make_sample(idx: int, source: str = "gameir", split: str = "train",
                 local_path: str | None = None) -> "SampleRecord":
    from tools.dataset.manifest import SampleRecord

    return SampleRecord(
        sample_id=f"{source}::sample_{idx:04d}",
        source=source,
        source_revision="abc123",
        source_sample_id=f"path/to/image_{idx}.png",
        source_split=split,
        source_locator=f"https://example.com/image_{idx}.png",
        local_relative_path=local_path or f"images/{source}/image_{idx}.png",
        file_size_bytes=1024,
        file_sha256="a" * 64,
        decoded_pixel_hash="b" * 64,
        width=1920,
        height=1080,
        image_format="PNG",
        license_id="CC0-1.0",
        license_url="https://creativecommons.org/publicdomain/zero/1.0/",
        author="Test",
        attribution=None,
        license_metadata_status="verified",
        group_id=f"grp_{idx // 3}",
        scene_id=None,
        sequence_id=f"seq_{idx // 5}",
        frame_id=f"frame_{idx:04d}",
        split=split,
        normalization_id="bicubic_aa_x2",
        degradation_tracks='["D0"]',
        training_overlap_status="none",
        validation_status="ok",
    )


class TestManifestToJsonl:
    def test_basic_conversion(self, tmp_path: Path) -> None:
        from tools.dataset.manifest import save_manifest
        from tools.dataset.training_loader import manifest_to_jsonl

        records = [_make_sample(i) for i in range(5)]
        parquet = tmp_path / "test.parquet"
        save_manifest(records, parquet)

        jsonl_out = tmp_path / "out.jsonl"
        n = manifest_to_jsonl(parquet, tmp_path, jsonl_out)
        assert n == 5
        assert jsonl_out.exists()

    def test_header_line(self, tmp_path: Path) -> None:
        from tools.dataset.manifest import save_manifest
        from tools.dataset.training_loader import manifest_to_jsonl

        records = [_make_sample(0)]
        parquet = tmp_path / "test.parquet"
        save_manifest(records, parquet)
        jsonl_out = tmp_path / "out.jsonl"
        manifest_to_jsonl(parquet, tmp_path, jsonl_out)

        lines = jsonl_out.read_text(encoding="utf-8").strip().splitlines()
        header = json.loads(lines[0])
        assert header["manifest_version"] == 2

    def test_required_fields_present(self, tmp_path: Path) -> None:
        from tools.dataset.manifest import save_manifest
        from tools.dataset.training_loader import manifest_to_jsonl

        records = [_make_sample(i, source="openimages", split="val") for i in range(3)]
        parquet = tmp_path / "test.parquet"
        save_manifest(records, parquet)
        jsonl_out = tmp_path / "out.jsonl"
        manifest_to_jsonl(parquet, tmp_path, jsonl_out)

        lines = jsonl_out.read_text(encoding="utf-8").strip().splitlines()
        for line in lines[1:]:
            rec = json.loads(line)
            for field in ("image_id", "dataset", "category", "split", "hr_path", "scale", "source_group"):
                assert field in rec, f"Missing required field {field!r} in record"

    def test_source_to_category_mapping(self, tmp_path: Path) -> None:
        from tools.dataset.manifest import save_manifest
        from tools.dataset.training_loader import manifest_to_jsonl

        records = [
            _make_sample(0, source="gameir"),
            _make_sample(1, source="openimages"),
            _make_sample(2, source="pd12m"),
        ]
        parquet = tmp_path / "test.parquet"
        save_manifest(records, parquet)
        jsonl_out = tmp_path / "out.jsonl"
        manifest_to_jsonl(parquet, tmp_path, jsonl_out)

        lines = jsonl_out.read_text(encoding="utf-8").strip().splitlines()[1:]
        recs = {json.loads(l)["image_id"]: json.loads(l) for l in lines}
        assert recs["gameir::sample_0000"]["category"] == "rendered"
        assert recs["openimages::sample_0001"]["category"] == "natural"
        assert recs["pd12m::sample_0002"]["category"] == "natural"

    def test_split_filter(self, tmp_path: Path) -> None:
        from tools.dataset.manifest import save_manifest
        from tools.dataset.training_loader import manifest_to_jsonl

        records = [
            _make_sample(0, split="train"),
            _make_sample(1, split="val"),
            _make_sample(2, split="test"),
        ]
        parquet = tmp_path / "test.parquet"
        save_manifest(records, parquet)
        jsonl_out = tmp_path / "train_only.jsonl"
        n = manifest_to_jsonl(parquet, tmp_path, jsonl_out, split="train")
        assert n == 1
        lines = jsonl_out.read_text(encoding="utf-8").strip().splitlines()[1:]
        for line in lines:
            assert json.loads(line)["split"] == "train"

    def test_sources_filter(self, tmp_path: Path) -> None:
        from tools.dataset.manifest import save_manifest
        from tools.dataset.training_loader import manifest_to_jsonl

        records = [
            _make_sample(0, source="gameir"),
            _make_sample(1, source="openimages"),
            _make_sample(2, source="pd12m"),
        ]
        parquet = tmp_path / "test.parquet"
        save_manifest(records, parquet)
        jsonl_out = tmp_path / "gameir_only.jsonl"
        n = manifest_to_jsonl(parquet, tmp_path, jsonl_out, sources=["gameir"])
        assert n == 1

    def test_records_without_local_path_excluded(self, tmp_path: Path) -> None:
        from tools.dataset.manifest import SampleRecord, save_manifest
        from tools.dataset.training_loader import manifest_to_jsonl
        from dataclasses import replace

        records = [_make_sample(0), _make_sample(1)]
        # Remove local path from first record
        records[0] = replace(records[0], local_relative_path=None)
        parquet = tmp_path / "test.parquet"
        save_manifest(records, parquet)
        jsonl_out = tmp_path / "out.jsonl"
        n = manifest_to_jsonl(parquet, tmp_path, jsonl_out)
        # Only the record with local_relative_path AND validation_status='ok' should be included
        assert n == 1

    def test_unvalidated_records_excluded(self, tmp_path: Path) -> None:
        from tools.dataset.manifest import SampleRecord, save_manifest
        from tools.dataset.training_loader import manifest_to_jsonl
        from dataclasses import replace

        records = [_make_sample(0), _make_sample(1)]
        records[0] = replace(records[0], validation_status="rejected:too_small")
        parquet = tmp_path / "test.parquet"
        save_manifest(records, parquet)
        jsonl_out = tmp_path / "out.jsonl"
        n = manifest_to_jsonl(parquet, tmp_path, jsonl_out)
        assert n == 1

    def test_output_is_valid_jsonl(self, tmp_path: Path) -> None:
        from tools.dataset.manifest import save_manifest
        from tools.dataset.training_loader import manifest_to_jsonl

        records = [_make_sample(i) for i in range(10)]
        parquet = tmp_path / "test.parquet"
        save_manifest(records, parquet)
        jsonl_out = tmp_path / "out.jsonl"
        manifest_to_jsonl(parquet, tmp_path, jsonl_out)

        lines = jsonl_out.read_text(encoding="utf-8").strip().splitlines()
        for line in lines:
            json.loads(line)  # must not raise

    def test_atomic_write(self, tmp_path: Path) -> None:
        """Output file should be written atomically (no .tmp left behind)."""
        from tools.dataset.manifest import save_manifest
        from tools.dataset.training_loader import manifest_to_jsonl

        records = [_make_sample(0)]
        parquet = tmp_path / "test.parquet"
        save_manifest(records, parquet)
        jsonl_out = tmp_path / "out.jsonl"
        manifest_to_jsonl(parquet, tmp_path, jsonl_out)

        tmp_files = list(tmp_path.glob("*.tmp"))
        assert len(tmp_files) == 0, f"Leftover .tmp files: {tmp_files}"

    def test_degradation_track_d1_maps_to_explicit_pair(self, tmp_path: Path) -> None:
        from tools.dataset.manifest import SampleRecord, save_manifest
        from tools.dataset.training_loader import manifest_to_jsonl
        from dataclasses import replace

        records = [_make_sample(0)]
        # D1 requires both a D1 track AND a native_lr_relative_path to be set.
        records[0] = replace(
            records[0],
            degradation_tracks='["D1"]',
            native_lr_relative_path="images/gameir/lr_image_0.png",
        )
        parquet = tmp_path / "test.parquet"
        save_manifest(records, parquet)
        jsonl_out = tmp_path / "out.jsonl"
        manifest_to_jsonl(parquet, tmp_path, jsonl_out)

        lines = jsonl_out.read_text(encoding="utf-8").strip().splitlines()[1:]
        rec = json.loads(lines[0])
        assert rec["degradation"] == "explicit_pair"
        assert rec["lr_path"] == "images/gameir/lr_image_0.png"

    def test_degradation_track_d0_maps_to_bicubic_aa(self, tmp_path: Path) -> None:
        from tools.dataset.manifest import save_manifest
        from tools.dataset.training_loader import manifest_to_jsonl

        records = [_make_sample(0)]  # degradation_tracks='["D0"]' by default
        parquet = tmp_path / "test.parquet"
        save_manifest(records, parquet)
        jsonl_out = tmp_path / "out.jsonl"
        manifest_to_jsonl(parquet, tmp_path, jsonl_out)

        lines = jsonl_out.read_text(encoding="utf-8").strip().splitlines()[1:]
        rec = json.loads(lines[0])
        assert rec["degradation"] == "bicubic_aa"
