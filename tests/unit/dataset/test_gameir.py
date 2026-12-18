"""Tests for the archive-aware GameIR source adapter (Phase 9.5 fix_download).

All tests are offline — no network access required.  HuggingFace Hub calls are
mocked.  Archive inspection and pair extraction use synthetic TAR fixtures built
with the actual upstream member naming convention:

    GameIR-SR/{dynamic|static}_{town}/{seq}/{1440p|720p}/{frame}.rgb.png
"""
from __future__ import annotations

import io
import json
import struct
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_config(prefer_mini: bool = False, repo_id: str = "LLLebin/GameIR",
                 temporal_spacing: int = 1):
    return SimpleNamespace(
        enabled=True,
        ratio=0.4,
        repository=repo_id,
        prefer_mini=prefer_mini,
        max_per_sequence=10,
        temporal_spacing=temporal_spacing,
    )


def _make_source(tmp_path, prefer_mini: bool = False, temporal_spacing: int = 1):
    from tools.dataset.sources.gameir import GameIRSource
    from tools.dataset.budget import BudgetManager
    from tools.dataset.state import ConstructionState

    cfg = _make_config(prefer_mini=prefer_mini, temporal_spacing=temporal_spacing)
    budget = BudgetManager(50_000_000_000, 100_000_000, tmp_path)
    state = ConstructionState(tmp_path / "state.db")
    return GameIRSource(cfg, budget, state, tmp_path)


def _make_tiny_png(width: int = 4, height: int = 4) -> bytes:
    """Return minimal valid PNG bytes at the given dimensions."""
    try:
        from PIL import Image
        import io as _io
        img = Image.new("RGB", (width, height), color=(128, 64, 32))
        buf = _io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except ImportError:
        # Minimal 1×1 PNG (hardcoded bytes) as fallback
        return (
            b"\x89PNG\r\n\x1a\n"
            b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02"
            b"\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00"
            b"\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
        )


def _create_synthetic_archive(
    tmp_path: Path,
    pairs: list[tuple[str, str, str]],
    extra_members: list[str] | None = None,
    archive_name: str = "GameIR-SR-000000.tar",
    include_lr: bool = True,
) -> Path:
    """Create a minimal synthetic GameIR-SR TAR archive.

    Args:
        pairs: list of (scene, seq, frame) tuples
            e.g. [("dynamic_town01", "00", "00000000")]
        extra_members: additional member names (non-rgb) to include
        include_lr: if False, omit 720p/lr members (creates incomplete pairs)
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    archive_path = tmp_path / archive_name
    png_bytes = _make_tiny_png(4, 4)

    with tarfile.open(archive_path, mode="w:") as tf:
        for scene, seq, frame in pairs:
            for res in (["1440p"] + (["720p"] if include_lr else [])):
                member_name = f"GameIR-SR/{scene}/{seq}/{res}/{frame}.rgb.png"
                info = tarfile.TarInfo(name=member_name)
                info.size = len(png_bytes)
                tf.addfile(info, io.BytesIO(png_bytes))

            # Always add a non-rgb member to verify filtering
            depth_name = f"GameIR-SR/{scene}/{seq}/1440p/{frame}.depth.png"
            info = tarfile.TarInfo(name=depth_name)
            info.size = len(png_bytes)
            tf.addfile(info, io.BytesIO(png_bytes))

        for name in (extra_members or []):
            info = tarfile.TarInfo(name=name)
            info.size = 4
            tf.addfile(info, io.BytesIO(b"\x00" * 4))

    return archive_path


# ---------------------------------------------------------------------------
# Tests: archive discovery
# ---------------------------------------------------------------------------

class TestGetArchiveDescriptors:
    def _mock_list(self, files):
        from unittest.mock import patch
        return patch("huggingface_hub.list_repo_files", return_value=files)

    def _mock_info(self, sha="abc123"):
        return patch("huggingface_hub.repo_info",
                     return_value=MagicMock(sha=sha))

    def _repo_files(self):
        return [
            "mini_dataset/train/GameIR-SR/GameIR-SR-000000.tar",
            "mini_dataset/train/GameIR-SR/GameIR-SR-000001.tar",
            "mini_dataset/test/GameIR-SR/GameIR-SR-000000.tar",
            "full_dataset/train/GameIR-SR/GameIR-SR-000000.tar",
            "full_dataset/test/GameIR-SR/GameIR-SR-000000.tar",
            "full_dataset/train/GameIR-NVS/GameIR-NVS-000000.tar",  # not SR
            "README.md",
            "demo/image.png",
        ]

    def test_prefer_mini_selects_only_mini(self, tmp_path):
        src = _make_source(tmp_path, prefer_mini=True)
        with self._mock_list(self._repo_files()), self._mock_info():
            descs = src.get_archive_descriptors()
        assert all(d.variant == "mini" for d in descs)
        assert len(descs) == 3  # 2 train + 1 test

    def test_prefer_full_selects_only_full(self, tmp_path):
        src = _make_source(tmp_path, prefer_mini=False)
        with self._mock_list(self._repo_files()), self._mock_info():
            descs = src.get_archive_descriptors()
        assert all(d.variant == "full" for d in descs)
        assert len(descs) == 2  # 1 train + 1 test

    def test_nvs_archives_excluded(self, tmp_path):
        src = _make_source(tmp_path, prefer_mini=False)
        with self._mock_list(self._repo_files()), self._mock_info():
            descs = src.get_archive_descriptors()
        for d in descs:
            assert "GameIR-NVS" not in d.archive_path

    def test_upstream_split_assigned_correctly(self, tmp_path):
        src = _make_source(tmp_path, prefer_mini=True)
        with self._mock_list(self._repo_files()), self._mock_info():
            descs = src.get_archive_descriptors()
        splits = {d.upstream_split for d in descs}
        assert "train" in splits
        assert "test" in splits

    def test_revision_resolved_before_listing(self, tmp_path):
        src = _make_source(tmp_path)
        call_order = []

        def track_info(*a, **kw):
            call_order.append("info")
            return MagicMock(sha="rev1")

        def track_list(*a, **kw):
            call_order.append("list")
            return []

        with patch("huggingface_hub.repo_info", side_effect=track_info), \
             patch("huggingface_hub.list_repo_files", side_effect=track_list):
            src.get_archive_descriptors()

        assert call_order == ["info", "list"]

    def test_list_uses_dataset_repo_type(self, tmp_path):
        src = _make_source(tmp_path)
        with patch("huggingface_hub.list_repo_files", return_value=[]) as mock_list, \
             patch("huggingface_hub.repo_info", return_value=MagicMock(sha="x")):
            src.get_archive_descriptors()
        _, kwargs = mock_list.call_args
        assert kwargs.get("repo_type") == "dataset"

    def test_empty_repo_returns_empty(self, tmp_path):
        src = _make_source(tmp_path)
        with self._mock_list([]), self._mock_info():
            descs = src.get_archive_descriptors()
        assert descs == []

    def test_no_sr_files_returns_empty(self, tmp_path):
        src = _make_source(tmp_path)
        with self._mock_list(["README.md", "demo/image.png"]), self._mock_info():
            descs = src.get_archive_descriptors()
        assert descs == []

    def test_raises_on_api_error(self, tmp_path):
        src = _make_source(tmp_path)
        with patch("huggingface_hub.repo_info", return_value=MagicMock(sha="x")), \
             patch("huggingface_hub.list_repo_files", side_effect=RuntimeError("404")):
            with pytest.raises(RuntimeError):
                src.get_archive_descriptors()

    def test_test_fixture_bypass(self, tmp_path):
        from tools.dataset.sources.gameir import GameIRSource, ArchiveDescriptor
        from tools.dataset.budget import BudgetManager
        from tools.dataset.state import ConstructionState

        fixture = [ArchiveDescriptor(
            repo_id="LLLebin/GameIR",
            revision="abc",
            archive_path="mini_dataset/train/GameIR-SR/GameIR-SR-000000.tar",
            archive_size=100,
            variant="mini",
            upstream_split="train",
        )]
        cfg = _make_config()
        budget = BudgetManager(1_000_000_000, 10_000_000, tmp_path)
        state = ConstructionState(tmp_path / "state.db")
        src = GameIRSource(cfg, budget, state, tmp_path, _test_archive_descriptors=fixture)

        with patch("huggingface_hub.list_repo_files") as mock_list:
            descs = src.get_archive_descriptors()
        mock_list.assert_not_called()
        assert descs == fixture


# ---------------------------------------------------------------------------
# Tests: archive member indexing
# ---------------------------------------------------------------------------

class TestIndexArchiveMembers:
    def test_basic_pair_discovery(self, tmp_path):
        src = _make_source(tmp_path)
        pairs = [("dynamic_town01", "00", "00000000")]
        archive = _create_synthetic_archive(tmp_path, pairs)
        index = src.index_archive_members(archive)
        assert len(index.pairs) == 1
        assert "dynamic_town01/00/00000000" in index.pairs

    def test_hr_lr_members_in_pair(self, tmp_path):
        src = _make_source(tmp_path)
        archive = _create_synthetic_archive(tmp_path, [("dynamic_town01", "00", "00000000")])
        index = src.index_archive_members(archive)
        pair = index.pairs["dynamic_town01/00/00000000"]
        assert "hr" in pair
        assert "lr" in pair
        assert "1440p" in pair["hr"]
        assert "720p" in pair["lr"]

    def test_rgb_counts(self, tmp_path):
        src = _make_source(tmp_path)
        pairs = [
            ("dynamic_town01", "00", "00000000"),
            ("dynamic_town01", "00", "00000010"),
            ("static_town02", "01", "00000000"),
        ]
        archive = _create_synthetic_archive(tmp_path, pairs)
        index = src.index_archive_members(archive)
        assert index.rgb_hr_count == 3
        assert index.rgb_lr_count == 3
        assert len(index.pairs) == 3

    def test_non_rgb_members_excluded(self, tmp_path):
        src = _make_source(tmp_path)
        pairs = [("dynamic_town01", "00", "00000000")]
        archive = _create_synthetic_archive(tmp_path, pairs, extra_members=[
            "GameIR-SR/dynamic_town01/00/1440p/00000000.depth.png",
            "GameIR-SR/dynamic_town01/00/1440p/00000000.seg.png",
            "README.md",
        ])
        index = src.index_archive_members(archive)
        # Only rgb members → still exactly 1 pair
        assert len(index.pairs) == 1

    def test_missing_lr_creates_incomplete_pair(self, tmp_path):
        src = _make_source(tmp_path)
        pairs = [("dynamic_town01", "00", "00000000")]
        archive = _create_synthetic_archive(tmp_path, pairs, include_lr=False)
        index = src.index_archive_members(archive)
        assert len(index.pairs) == 0  # incomplete → excluded
        assert index.incomplete_pairs == 1

    def test_missing_hr_creates_incomplete_pair(self, tmp_path):
        src = _make_source(tmp_path)
        # Only add 720p (LR) member, no 1440p (HR)
        archive_path = tmp_path / "GameIR-SR-000000.tar"
        png_bytes = _make_tiny_png()
        with tarfile.open(archive_path, mode="w:") as tf:
            info = tarfile.TarInfo("GameIR-SR/dynamic_town01/00/720p/00000000.rgb.png")
            info.size = len(png_bytes)
            tf.addfile(info, io.BytesIO(png_bytes))
        index = src.index_archive_members(archive_path)
        assert len(index.pairs) == 0
        assert index.incomplete_pairs == 1

    def test_multiple_scenes_and_sequences(self, tmp_path):
        src = _make_source(tmp_path)
        pairs = [
            ("dynamic_town01", "00", "00000000"),
            ("dynamic_town01", "01", "00000000"),
            ("static_town03", "00", "00000000"),
        ]
        archive = _create_synthetic_archive(tmp_path, pairs)
        index = src.index_archive_members(archive)
        assert len(index.pairs) == 3
        assert "dynamic_town01/00/00000000" in index.pairs
        assert "dynamic_town01/01/00000000" in index.pairs
        assert "static_town03/00/00000000" in index.pairs

    def test_total_members_includes_non_rgb(self, tmp_path):
        src = _make_source(tmp_path)
        archive = _create_synthetic_archive(tmp_path, [("dynamic_town01", "00", "00000000")])
        index = src.index_archive_members(archive)
        # 2 rgb (hr+lr) + 1 depth = 3 members
        assert index.total_members >= 3


# ---------------------------------------------------------------------------
# Tests: pair extraction
# ---------------------------------------------------------------------------

class TestExtractPairs:
    def test_extracts_hr_and_lr(self, tmp_path):
        src = _make_source(tmp_path)
        pairs = [("dynamic_town01", "00", "00000000")]
        archive = _create_synthetic_archive(tmp_path, pairs)
        index = src.index_archive_members(archive)
        dest_hr = tmp_path / "hr"
        dest_lr = tmp_path / "lr"
        result = src.extract_pairs(archive, ["dynamic_town01/00/00000000"],
                                   index.pairs, dest_hr, dest_lr)
        assert len(result) == 1
        assert Path(result[0]["hr_path"]).exists()
        assert Path(result[0]["lr_path"]).exists()

    def test_extracted_hr_path_contains_hr(self, tmp_path):
        src = _make_source(tmp_path)
        archive = _create_synthetic_archive(tmp_path, [("dynamic_town01", "00", "00000000")])
        index = src.index_archive_members(archive)
        dest_hr = tmp_path / "hr"
        dest_lr = tmp_path / "lr"
        result = src.extract_pairs(archive, ["dynamic_town01/00/00000000"],
                                   index.pairs, dest_hr, dest_lr)
        assert "__hr" in result[0]["hr_path"]
        assert "__lr" in result[0]["lr_path"]

    def test_skips_pair_id_not_in_index(self, tmp_path):
        src = _make_source(tmp_path)
        archive = _create_synthetic_archive(tmp_path, [("dynamic_town01", "00", "00000000")])
        index = src.index_archive_members(archive)
        dest_hr = tmp_path / "hr"
        dest_lr = tmp_path / "lr"
        result = src.extract_pairs(archive, ["nonexistent_town/00/00000000"],
                                   index.pairs, dest_hr, dest_lr)
        assert result == []

    def test_extracts_multiple_pairs(self, tmp_path):
        src = _make_source(tmp_path)
        pairs = [
            ("dynamic_town01", "00", "00000000"),
            ("dynamic_town01", "00", "00000010"),
            ("static_town03", "01", "00000000"),
        ]
        archive = _create_synthetic_archive(tmp_path, pairs)
        index = src.index_archive_members(archive)
        pair_ids = list(index.pairs.keys())
        dest_hr = tmp_path / "hr"
        dest_lr = tmp_path / "lr"
        result = src.extract_pairs(archive, pair_ids, index.pairs, dest_hr, dest_lr)
        assert len(result) == 3

    def test_safe_filename_no_slashes(self, tmp_path):
        src = _make_source(tmp_path)
        archive = _create_synthetic_archive(tmp_path, [("dynamic_town01", "00", "00000000")])
        index = src.index_archive_members(archive)
        dest_hr = tmp_path / "hr"
        dest_lr = tmp_path / "lr"
        result = src.extract_pairs(archive, ["dynamic_town01/00/00000000"],
                                   index.pairs, dest_hr, dest_lr)
        hr_name = Path(result[0]["hr_path"]).name
        assert "/" not in hr_name
        assert "\\" not in hr_name


# ---------------------------------------------------------------------------
# Tests: archive regex
# ---------------------------------------------------------------------------

class TestArchiveRegex:
    def test_mini_train_matches(self):
        from tools.dataset.sources.gameir import _ARCHIVE_RE
        m = _ARCHIVE_RE.match("mini_dataset/train/GameIR-SR/GameIR-SR-000000.tar")
        assert m is not None
        assert m.group("variant") == "mini_dataset"
        assert m.group("split") == "train"

    def test_full_test_matches(self):
        from tools.dataset.sources.gameir import _ARCHIVE_RE
        m = _ARCHIVE_RE.match("full_dataset/test/GameIR-SR/GameIR-SR-000038.tar")
        assert m is not None
        assert m.group("variant") == "full_dataset"
        assert m.group("split") == "test"

    def test_nvs_does_not_match(self):
        from tools.dataset.sources.gameir import _ARCHIVE_RE
        assert _ARCHIVE_RE.match("full_dataset/train/GameIR-NVS/GameIR-NVS-000000.tar") is None

    def test_non_tar_does_not_match(self):
        from tools.dataset.sources.gameir import _ARCHIVE_RE
        assert _ARCHIVE_RE.match("mini_dataset/train/GameIR-SR/image.png") is None


class TestMemberRgbRegex:
    def test_1440p_rgb_matches(self):
        from tools.dataset.sources.gameir import _MEMBER_RGB_RE
        m = _MEMBER_RGB_RE.match(
            "GameIR-SR/dynamic_town01/00/1440p/00000000.rgb.png"
        )
        assert m is not None
        assert m.group("scene") == "dynamic_town01"
        assert m.group("seq") == "00"
        assert m.group("res") == "1440p"
        assert m.group("frame") == "00000000"

    def test_720p_rgb_matches(self):
        from tools.dataset.sources.gameir import _MEMBER_RGB_RE
        m = _MEMBER_RGB_RE.match(
            "GameIR-SR/static_town05/01/720p/00000020.rgb.png"
        )
        assert m is not None
        assert m.group("scene") == "static_town05"
        assert m.group("res") == "720p"

    def test_depth_does_not_match(self):
        from tools.dataset.sources.gameir import _MEMBER_RGB_RE
        assert _MEMBER_RGB_RE.match(
            "GameIR-SR/dynamic_town01/00/1440p/00000000.depth.png"
        ) is None

    def test_seg_does_not_match(self):
        from tools.dataset.sources.gameir import _MEMBER_RGB_RE
        assert _MEMBER_RGB_RE.match(
            "GameIR-SR/dynamic_town01/00/1440p/00000000.seg.png"
        ) is None

    def test_json_does_not_match(self):
        from tools.dataset.sources.gameir import _MEMBER_RGB_RE
        assert _MEMBER_RGB_RE.match(
            "GameIR-SR/dynamic_town01/00/1440p/00000000.json"
        ) is None

    def test_nvs_does_not_match(self):
        from tools.dataset.sources.gameir import _MEMBER_RGB_RE
        assert _MEMBER_RGB_RE.match(
            "GameIR-NVS/dynamic_town01/00/1440p/00000000.rgb.png"
        ) is None


# ---------------------------------------------------------------------------
# Tests: acquire_shards (mocked download)
# ---------------------------------------------------------------------------

class TestAcquireShards:
    def _make_descriptor(self, variant="full", split="train", idx=0):
        from tools.dataset.sources.gameir import ArchiveDescriptor
        return ArchiveDescriptor(
            repo_id="LLLebin/GameIR",
            revision="abc123",
            archive_path=f"{variant}_dataset/{split}/GameIR-SR/GameIR-SR-{idx:06d}.tar",
            archive_size=100,
            variant=variant,
            upstream_split=split,
        )

    def _mock_acquire(self, tmp_path, pairs, prefer_mini=False, quota=10):
        """Run acquire_shards with a synthetic archive, mocking download."""
        src = _make_source(tmp_path, prefer_mini=prefer_mini)
        archive = _create_synthetic_archive(tmp_path / "archive_staging", pairs)
        descriptors = [self._make_descriptor()]

        # Patch hf_hub_url for the size probe
        with patch.object(src, "get_archive_descriptors", return_value=descriptors), \
             patch.object(src, "_probe_archive_size", return_value=100), \
             patch.object(src, "download_archive", return_value=archive):
            with patch("tools.dataset.sources.gameir.validate_image") as mock_vr, \
                 patch("tools.dataset.sources.gameir.compute_sha256", return_value="abc"):
                # Return passing validation for any file
                from tools.dataset.validation import ValidationResult
                mock_vr.return_value = ValidationResult(
                    valid=True, reason="ok", width=4, height=4, image_format="PNG"
                )
                # Patch 2× scale check to pass for tiny images
                # by making HR/LR return the right scale
                call_count = [0]
                def vr_side_effect(path, **kwargs):
                    call_count[0] += 1
                    if "__hr" in str(path):
                        return ValidationResult(True, "ok", 8, 8, "PNG")
                    return ValidationResult(True, "ok", 4, 4, "PNG")
                mock_vr.side_effect = vr_side_effect
                stats = src.acquire_shards(quota=quota, dest_dir=tmp_path / "out",
                                           seed=42)
        return stats

    def test_validates_pairs_up_to_quota(self, tmp_path):
        pairs = [(f"dynamic_town01", "00", f"{i:08d}") for i in range(5)]
        stats = self._mock_acquire(tmp_path, pairs, quota=5)
        assert stats.validated_samples == 5

    def test_does_not_exceed_quota(self, tmp_path):
        pairs = [(f"dynamic_town01", "00", f"{i:08d}") for i in range(20)]
        stats = self._mock_acquire(tmp_path, pairs, quota=5)
        assert stats.validated_samples <= 5

    def test_complete_pairs_counted(self, tmp_path):
        pairs = [("dynamic_town01", "00", "00000000"),
                 ("dynamic_town01", "00", "00000010")]
        stats = self._mock_acquire(tmp_path, pairs, quota=10)
        assert stats.complete_native_pairs >= 2

    def test_no_archives_returns_empty_stats(self, tmp_path):
        src = _make_source(tmp_path)
        with patch.object(src, "get_archive_descriptors", return_value=[]):
            stats = src.acquire_shards(quota=10, dest_dir=tmp_path / "out", seed=42)
        assert stats.validated_samples == 0
        assert stats.failure_reason == "no_matching_archive_paths"

    def test_archive_deleted_after_processing(self, tmp_path):
        src = _make_source(tmp_path)
        pairs = [("dynamic_town01", "00", "00000000")]
        archive = _create_synthetic_archive(tmp_path / "staging", pairs)
        archive_copy = tmp_path / "staging" / "copy.tar"
        import shutil
        shutil.copy(archive, archive_copy)
        descriptors = [self._make_descriptor()]

        with patch.object(src, "get_archive_descriptors", return_value=descriptors), \
             patch.object(src, "_probe_archive_size", return_value=100), \
             patch.object(src, "download_archive", return_value=archive_copy), \
             patch("tools.dataset.sources.gameir.validate_image") as mock_vr, \
             patch("tools.dataset.sources.gameir.compute_sha256", return_value="abc"):
            from tools.dataset.validation import ValidationResult
            mock_vr.side_effect = lambda path, **kw: ValidationResult(
                True, "ok", 8 if "__hr" in str(path) else 4,
                8 if "__hr" in str(path) else 4, "PNG"
            )
            src.acquire_shards(quota=5, dest_dir=tmp_path / "out", seed=42)

        assert not archive_copy.exists(), "Temp archive must be deleted after processing"

    def test_resume_skips_already_validated(self, tmp_path):
        """acquire_shards must not re-process already-committed pairs."""
        from tools.dataset.sources.gameir import ArchiveDescriptor
        from tools.dataset.state import Status

        # Use temporal_spacing=1 so all pairs survive sequence sampling
        src = _make_source(tmp_path, temporal_spacing=1)
        # Spread across 3 sequences so at least 3 eligible after any spacing
        pairs = [
            ("dynamic_town01", "00", "00000000"),
            ("dynamic_town01", "01", "00000000"),
            ("dynamic_town01", "02", "00000000"),
            ("dynamic_town01", "03", "00000000"),
            ("dynamic_town01", "04", "00000000"),
            ("dynamic_town01", "05", "00000000"),
        ]

        descriptor_path = "full_dataset/train/GameIR-SR/GameIR-SR-000000.tar"
        # Pre-validate 3 pairs (sequences 00, 01, 02)
        for seq in ["00", "01", "02"]:
            sid = f"gameir::{descriptor_path}::dynamic_town01/{seq}/00000000"
            src._state.add_candidate(sid, "gameir", {"pair_id": f"dynamic_town01/{seq}/00000000"})
            src._state.update_status(sid, Status.DOWNLOADING)
            src._state.update_status(sid, Status.VALIDATED,
                                     local_path=str(tmp_path / f"hr_{seq}.png"),
                                     file_sha256="abc")

        archive = _create_synthetic_archive(tmp_path / "staging", pairs)
        descriptors = [ArchiveDescriptor(
            repo_id="LLLebin/GameIR", revision="abc",
            archive_path=descriptor_path,
            archive_size=100, variant="full", upstream_split="train",
        )]

        with patch.object(src, "get_archive_descriptors", return_value=descriptors), \
             patch.object(src, "_probe_archive_size", return_value=100), \
             patch.object(src, "download_archive", return_value=archive), \
             patch("tools.dataset.sources.gameir.validate_image") as mock_vr, \
             patch("tools.dataset.sources.gameir.compute_sha256", return_value="abc"):
            from tools.dataset.validation import ValidationResult
            mock_vr.side_effect = lambda path, **kw: ValidationResult(
                True, "ok", 8 if "__hr" in str(path) else 4,
                8 if "__hr" in str(path) else 4, "PNG"
            )
            stats = src.acquire_shards(quota=6, dest_dir=tmp_path / "out", seed=42)

        # 6 total quota - 3 existing = 3 new expected
        assert stats.validated_samples == 3

    def test_storage_budget_enforcement(self, tmp_path):
        from tools.dataset.sources.gameir import GameIRSource
        from tools.dataset.budget import BudgetManager
        from tools.dataset.state import ConstructionState

        cfg = _make_config()
        # Very tight budget: 150 MB remaining
        budget = BudgetManager(150_000_000, 100_000_000, tmp_path)
        state = ConstructionState(tmp_path / "state.db")
        src = GameIRSource(cfg, budget, state, tmp_path)

        descriptors = [self._make_descriptor()]
        with patch.object(src, "get_archive_descriptors", return_value=descriptors), \
             patch.object(src, "_probe_archive_size", return_value=3_000_000_000):
            stats = src.acquire_shards(quota=10, dest_dir=tmp_path / "out", seed=42)

        assert stats.storage_exhausted
        assert "storage" in stats.failure_reason


# ---------------------------------------------------------------------------
# Tests: revision
# ---------------------------------------------------------------------------

class TestGetSourceRevision:
    def test_uses_dataset_repo_type(self, tmp_path):
        src = _make_source(tmp_path)
        with patch("huggingface_hub.repo_info") as mock_info:
            mock_info.return_value = MagicMock(sha="rev1")
            src.get_source_revision()
        _, kwargs = mock_info.call_args
        assert kwargs.get("repo_type") == "dataset"

    def test_returns_unknown_on_error(self, tmp_path):
        src = _make_source(tmp_path)
        with patch("huggingface_hub.repo_info", side_effect=RuntimeError("network")):
            rev = src.get_source_revision()
        assert rev == "unknown"


# ---------------------------------------------------------------------------
# Tests: official split preservation
# ---------------------------------------------------------------------------

class TestOfficialSplitPreservation:
    def test_train_archives_have_train_split(self, tmp_path):
        src = _make_source(tmp_path)
        files = [
            "full_dataset/train/GameIR-SR/GameIR-SR-000000.tar",
            "full_dataset/test/GameIR-SR/GameIR-SR-000000.tar",
        ]
        with patch("huggingface_hub.list_repo_files", return_value=files), \
             patch("huggingface_hub.repo_info", return_value=MagicMock(sha="x")):
            descs = src.get_archive_descriptors()
        train_descs = [d for d in descs if d.upstream_split == "train"]
        test_descs = [d for d in descs if d.upstream_split == "test"]
        assert len(train_descs) == 1
        assert len(test_descs) == 1
        assert "train" in train_descs[0].archive_path
        assert "test" in test_descs[0].archive_path
