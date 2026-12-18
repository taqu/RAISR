"""Tests for tools/dataset/manifest.py (Parquet round-trip and fingerprinting)."""
from __future__ import annotations

from pathlib import Path

import pytest


def _make_sample(idx: int, source: str = "gameir", split: str = "train") -> "SampleRecord":
    from tools.dataset.manifest import SampleRecord

    return SampleRecord(
        sample_id=f"{source}::sample_{idx:04d}",
        source=source,
        source_revision="abc123",
        source_sample_id=f"path/to/image_{idx}.png",
        source_split=split,
        source_locator=f"https://example.com/image_{idx}.png",
        local_relative_path=f"images/{source}/image_{idx}.png",
        file_size_bytes=1024 * (idx + 1),
        file_sha256="a" * 64,
        decoded_pixel_hash="b" * 64,
        width=1920,
        height=1080,
        image_format="PNG",
        license_id="CC0-1.0",
        license_url="https://creativecommons.org/publicdomain/zero/1.0/",
        author="Test Author",
        attribution=None,
        license_metadata_status="verified",
        group_id=f"group_{idx // 3}",
        scene_id=None,
        sequence_id=f"seq_{idx // 5}",
        frame_id=f"frame_{idx:04d}",
        split=split,
        normalization_id="bicubic_aa_x2",
        degradation_tracks='["D0"]',
        training_overlap_status="none",
        validation_status="ok",
    )


class TestParquetRoundTrip:
    def test_save_and_load(self, tmp_path: Path) -> None:
        from tools.dataset.manifest import load_manifest, save_manifest

        records = [_make_sample(i) for i in range(10)]
        path = tmp_path / "test.parquet"
        save_manifest(records, path)
        loaded = load_manifest(path)
        assert len(loaded) == 10

    def test_field_values_preserved(self, tmp_path: Path) -> None:
        from tools.dataset.manifest import load_manifest, save_manifest

        records = [_make_sample(0, source="pd12m", split="val")]
        path = tmp_path / "test.parquet"
        save_manifest(records, path)
        loaded = load_manifest(path)
        r = loaded[0]
        assert r.sample_id == "pd12m::sample_0000"
        assert r.source == "pd12m"
        assert r.split == "val"
        assert r.width == 1920
        assert r.height == 1080
        assert r.license_id == "CC0-1.0"

    def test_null_fields_preserved(self, tmp_path: Path) -> None:
        from tools.dataset.manifest import SampleRecord, load_manifest, save_manifest

        rec = SampleRecord(
            sample_id="test::0",
            source="openimages",
            source_revision=None,
            source_sample_id=None,
            source_split=None,
            source_locator=None,
            local_relative_path=None,
            file_size_bytes=None,
            file_sha256=None,
            decoded_pixel_hash=None,
            width=None,
            height=None,
            image_format=None,
            license_id=None,
            license_url=None,
            author=None,
            attribution=None,
            license_metadata_status=None,
            group_id=None,
            scene_id=None,
            sequence_id=None,
            frame_id=None,
            split=None,
            normalization_id=None,
            degradation_tracks=None,
            training_overlap_status=None,
            validation_status=None,
        )
        path = tmp_path / "null_test.parquet"
        save_manifest([rec], path)
        loaded = load_manifest(path)
        r = loaded[0]
        assert r.file_sha256 is None
        assert r.width is None
        assert r.split is None

    def test_round_trip_many_records(self, tmp_path: Path) -> None:
        from tools.dataset.manifest import load_manifest, save_manifest

        records = [_make_sample(i, source=["gameir", "openimages", "pd12m"][i % 3]) for i in range(100)]
        path = tmp_path / "big.parquet"
        save_manifest(records, path)
        loaded = load_manifest(path)
        assert len(loaded) == 100
        for orig, loaded_r in zip(records, loaded):
            assert orig.sample_id == loaded_r.sample_id


class TestFingerprint:
    def test_stable_across_calls(self) -> None:
        from tools.dataset.manifest import compute_fingerprint

        records = [_make_sample(i) for i in range(5)]
        fp1 = compute_fingerprint(records)
        fp2 = compute_fingerprint(records)
        assert fp1 == fp2

    def test_different_records_different_fingerprint(self) -> None:
        from tools.dataset.manifest import compute_fingerprint

        a = [_make_sample(i) for i in range(5)]
        b = [_make_sample(i) for i in range(5)]
        b[0] = _make_sample(0, split="test")  # change one split
        assert compute_fingerprint(a) != compute_fingerprint(b)

    def test_order_independent(self) -> None:
        """Fingerprint should be the same regardless of record order."""
        from tools.dataset.manifest import compute_fingerprint

        records = [_make_sample(i) for i in range(5)]
        reversed_records = list(reversed(records))
        # Both should produce the same fingerprint (sorted internally)
        assert compute_fingerprint(records) == compute_fingerprint(reversed_records)

    def test_excludes_local_path_variations(self) -> None:
        """Changing only local_relative_path must NOT change the fingerprint."""
        from tools.dataset.manifest import SampleRecord, compute_fingerprint
        from dataclasses import replace

        records = [_make_sample(i) for i in range(3)]
        modified = [replace(r, local_relative_path=f"/different/path/{r.sample_id}") for r in records]
        # Fingerprint must not be affected by local path
        assert compute_fingerprint(records) == compute_fingerprint(modified)


class TestGenerateDatasetInfo:
    def test_basic_info(self) -> None:
        from tools.dataset.manifest import generate_dataset_info

        class MockConfig:
            class dataset:
                name = "test"
                version = "v1"
                seed = 42
                target_samples = 10

        records = [_make_sample(i, source=["gameir", "pd12m"][i % 2]) for i in range(10)]
        info = generate_dataset_info(records, MockConfig, {"gameir": "abc", "pd12m": "def"})
        assert info["dataset_name"] == "test"
        assert info["actual_samples"] == 10
        assert "fingerprint" in info
        assert "split_counts" in info
        assert "source_counts" in info
        assert info["source_counts"]["gameir"] == 5
        assert info["source_counts"]["pd12m"] == 5
