"""Tests for cmd_build candidate replacement, quota accounting, and resume (Phase 9.5.1).

These tests verify the CLI-level acquisition loop without real network access.
They use a real SQLite ConstructionState and mock adapter download_sample.
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


# ------------------------------------------------------------------ fixtures

MINIMAL_YAML = textwrap.dedent("""\
dataset:
  name: test-build
  version: v1
  seed: 42
  target_samples: 3
storage:
  max_bytes: 100000000
  working_reserve_bytes: 10000000
sources:
  gameir:
    enabled: false
    repository: LLLebin/GameIR
    ratio: 0.0
    subset: GameIR-SR
    prefer_mini: true
    preserve_official_splits: true
  openimages:
    enabled: true
    version: v7
    ratio: 1.0
    preserve_official_splits: true
    allow_fallback_url: false
  pd12m:
    enabled: false
    repository: Spawning/PD12M
    ratio: 0.0
sampling:
  method: deterministic_random
  group_aware: true
splits:
  training: 0.80
  validation: 0.10
  test: 0.10
images:
  minimum_short_edge: 1
  preserve_original_resolution: true
  allow_animated: false
downloads:
  workers: 1
  per_host_concurrency: 1
  retries: 1
  connection_timeout_s: 5.0
  read_timeout_s: 10.0
  retry_backoff_s: 0.01
  max_file_bytes: 10000000
  jitter_factor: 0.0
  source_failure_threshold: 3
  max_attempts_multiplier: 10.0
degradation:
  scale: 2
  primary_track: matched_training
  retain_native_gameir_pairs: false
  generate_training_pairs_on_demand: true
training:
  preserve_existing_thresholds: true
  preserve_existing_solver: true
  persist_training_patches: false
""")


def _write_config(tmp_path: Path, quota: int = 3, failure_threshold: int = 3) -> Path:
    yaml = MINIMAL_YAML.replace("target_samples: 3", f"target_samples: {quota}")
    yaml = yaml.replace("source_failure_threshold: 3", f"source_failure_threshold: {failure_threshold}")
    p = tmp_path / "config.yaml"
    p.write_text(yaml)
    return p


def _make_candidate(image_id: str, split: str = "train") -> dict:
    return {
        "sample_id": f"openimages::{image_id}",
        "source": "openimages",
        "source_sample_id": image_id,
        "source_split": split,
        "source_locator": f"https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg",
        "download_url": f"https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg",
        "flickr_url": None,
        "group_id": image_id,
        "license_id": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "author": None,
        "attribution": None,
        "license_metadata_status": "verified",
        "original_landing_url": None,
        "thumbnail_url": None,
        "original_size": None,
        "original_md5": None,
    }


def _make_valid_image(tmp_path: Path, name: str = "test.jpg") -> Path:
    """Create a minimal valid JPEG for validation purposes."""
    try:
        from PIL import Image as PILImage
        p = tmp_path / name
        img = PILImage.new("RGB", (100, 100), color=(128, 128, 128))
        img.save(p, "JPEG")
        return p
    except ImportError:
        pytest.skip("Pillow not available")


def _run_build(tmp_path: Path, config_path: Path, candidates: list[dict],
               download_side_effect):
    """Run cmd_build with mocked adapter and return construction state."""
    from tools.dataset.cli import cmd_build
    from tools.dataset.state import ConstructionState

    root = tmp_path / "dataset_root"
    root.mkdir(parents=True, exist_ok=True)
    db_path = root / ".build" / "state.db"

    args = SimpleNamespace(
        config=str(config_path),
        root=str(root),
        sources=None,
        resume=True,
        max_storage_gb=None,
    )

    with patch("tools.dataset.cli._build_source_adapters") as mock_adapters:
        adapter = MagicMock()
        adapter.get_metadata.return_value = candidates
        adapter.download_sample.side_effect = download_side_effect
        mock_adapters.return_value = {"openimages": adapter}
        cmd_build(args)

    state = ConstructionState(db_path)
    return state, adapter


# ------------------------------------------------------------------ stale DOWNLOADING recovery

class TestStaleDownloadingRecovery:
    def test_stale_downloading_reset_to_pending(self, tmp_path):
        from tools.dataset.state import ConstructionState, Status
        db_path = tmp_path / "state.db"
        state = ConstructionState(db_path)
        state.add_candidate("openimages::stale1", "openimages", {"source_sample_id": "stale1"})
        state.update_status("openimages::stale1", Status.DOWNLOADING)
        n = state.recover_stale_downloading()
        assert n == 1
        pending = state.get_pending("openimages")
        assert any(r["sample_id"] == "openimages::stale1" for r in pending)

    def test_recover_stale_idempotent_on_no_stale(self, tmp_path):
        from tools.dataset.state import ConstructionState
        state = ConstructionState(tmp_path / "state.db")
        assert state.recover_stale_downloading() == 0


# ------------------------------------------------------------------ candidate replacement

class TestCandidateReplacement:
    def test_failed_candidate_replaced_by_next(self, tmp_path):
        """First candidate permanently fails; second succeeds → quota met."""
        config_path = _write_config(tmp_path, quota=1)
        img_path = _make_valid_image(tmp_path, "good.jpg")
        candidates = [_make_candidate("bad001"), _make_candidate("good002")]

        call_count = [0]

        def download_se(record, dest_dir):
            call_count[0] += 1
            if record.get("source_sample_id") == "bad001":
                raise IOError("S3 object not found")
            # Copy the valid image to expected location
            import shutil
            sid = record["source_sample_id"]
            dest = Path(dest_dir) / f"{sid}.jpg"
            shutil.copy(img_path, dest)
            return dest

        state, adapter = _run_build(tmp_path, config_path, candidates, download_se)
        from tools.dataset.state import Status
        validated = state.count_by_status("openimages", Status.VALIDATED)
        failed = state.count_by_status("openimages", Status.FAILED)
        assert validated == 1
        assert failed == 1

    def test_rejected_candidate_replaced(self, tmp_path):
        """Image that fails validation is replaced by next candidate."""
        config_path = _write_config(tmp_path, quota=1)
        img_path = _make_valid_image(tmp_path, "valid.jpg")
        candidates = [_make_candidate("tiny001"), _make_candidate("ok002")]

        def download_se(record, dest_dir):
            sid = record["source_sample_id"]
            dest = Path(dest_dir) / f"{sid}.jpg"
            if sid == "tiny001":
                # Write a 1x1 image (too small) so validation rejects it
                try:
                    from PIL import Image as PILImage
                    img = PILImage.new("RGB", (1, 1))
                    img.save(dest, "JPEG")
                except ImportError:
                    pytest.skip("Pillow not available")
            else:
                import shutil
                shutil.copy(img_path, dest)
            return dest

        state, adapter = _run_build(tmp_path, config_path, candidates, download_se)
        from tools.dataset.state import Status
        assert state.count_by_status("openimages", Status.VALIDATED) == 1


# ------------------------------------------------------------------ quota accounting

class TestQuotaAccounting:
    def test_quota_counts_validated_not_attempted(self, tmp_path):
        """Quota is met when validated count reaches target, regardless of attempts."""
        config_path = _write_config(tmp_path, quota=2)
        img_path = _make_valid_image(tmp_path, "img.jpg")
        # 5 candidates, all good — but only 2 should be committed
        candidates = [_make_candidate(f"img{i:03d}") for i in range(5)]

        def download_se(record, dest_dir):
            import shutil
            sid = record["source_sample_id"]
            dest = Path(dest_dir) / f"{sid}.jpg"
            shutil.copy(img_path, dest)
            return dest

        state, adapter = _run_build(tmp_path, config_path, candidates, download_se)
        from tools.dataset.state import Status
        validated = state.count_by_status("openimages", Status.VALIDATED)
        assert validated == 2

    def test_resume_skips_already_validated(self, tmp_path):
        """VALIDATED samples from prior run are not re-downloaded."""
        config_path = _write_config(tmp_path, quota=2)
        root = tmp_path / "dataset_root"
        root.mkdir(parents=True, exist_ok=True)
        img_path = _make_valid_image(tmp_path, "pre.jpg")

        # Pre-populate state with 2 VALIDATED samples
        from tools.dataset.state import ConstructionState, Status
        db_path = root / ".build" / "state.db"
        state = ConstructionState(db_path)
        import shutil
        for i in range(2):
            sid = f"openimages::pre{i:03d}"
            dest = root / "images" / "openimages" / f"pre{i:03d}.jpg"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(img_path, dest)
            state.add_candidate(sid, "openimages", {"source_sample_id": f"pre{i:03d}"})
            state.update_status(sid, Status.VALIDATED, local_path=str(dest), file_sha256="abc")

        candidates = [_make_candidate(f"pre{i:03d}") for i in range(2)]
        args = SimpleNamespace(
            config=str(config_path),
            root=str(root),
            sources=None,
            resume=True,
            max_storage_gb=None,
        )
        with patch("tools.dataset.cli._build_source_adapters") as mock_adapters:
            adapter = MagicMock()
            adapter.get_metadata.return_value = candidates
            mock_adapters.return_value = {"openimages": adapter}
            from tools.dataset.cli import cmd_build
            cmd_build(args)

        # download_sample must NOT have been called
        assert adapter.download_sample.call_count == 0


# ------------------------------------------------------------------ source-wide failure

class TestSourceWideFailure:
    def test_source_wide_failure_stops_processing(self, tmp_path):
        """After source_failure_threshold consecutive failures, processing stops."""
        threshold = 3
        config_path = _write_config(tmp_path, quota=10, failure_threshold=threshold)
        # Many candidates, all will fail
        candidates = [_make_candidate(f"bad{i:03d}") for i in range(20)]

        call_count = [0]

        def download_se(record, dest_dir):
            call_count[0] += 1
            raise IOError("endpoint unavailable")

        state, adapter = _run_build(tmp_path, config_path, candidates, download_se)
        from tools.dataset.state import Status
        # Processing should stop well before all 20 candidates are tried
        attempted = state.count_by_status("openimages", Status.FAILED)
        assert attempted == threshold  # exactly threshold failures before stopping

    def test_source_wide_failure_logged(self, tmp_path):
        """SOURCE_WIDE_FAILURE event must be recorded in the state events log."""
        threshold = 2
        config_path = _write_config(tmp_path, quota=5, failure_threshold=threshold)
        candidates = [_make_candidate(f"bad{i:03d}") for i in range(10)]
        root = tmp_path / "dataset_root"

        def download_se(record, dest_dir):
            raise IOError("unavailable")

        args = SimpleNamespace(
            config=str(config_path),
            root=str(root),
            sources=None,
            resume=True,
            max_storage_gb=None,
        )
        root.mkdir(parents=True, exist_ok=True)
        with patch("tools.dataset.cli._build_source_adapters") as mock_adapters:
            adapter = MagicMock()
            adapter.get_metadata.return_value = candidates
            adapter.download_sample.side_effect = download_se
            mock_adapters.return_value = {"openimages": adapter}
            from tools.dataset.cli import cmd_build
            cmd_build(args)

        from tools.dataset.state import ConstructionState
        state = ConstructionState(root / ".build" / "state.db")
        conn = state._connect()
        rows = conn.execute(
            "SELECT * FROM events WHERE event_type = 'SOURCE_WIDE_FAILURE'"
        ).fetchall()
        conn.close()
        assert len(rows) >= 1


# ------------------------------------------------------------------ storage reservation release

class TestStorageReservationRelease:
    def test_storage_reservation_released_on_download_failure(self, tmp_path):
        """Budget available should not permanently decrease after a failed download."""
        from tools.dataset.budget import BudgetManager
        budget = BudgetManager(100_000_000, 1_000_000, tmp_path)
        available_before = budget.available()

        # Simulate a reservation that is released on exception
        from tools.dataset.downloader import DownloadError
        try:
            with budget.reserve(5_000_000, label="test"):
                raise DownloadError("simulated failure")
        except DownloadError:
            pass

        available_after = budget.available()
        assert available_after == pytest.approx(available_before, abs=100)
