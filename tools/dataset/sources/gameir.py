"""GameIR source adapter (Phase 9.5 fix_download) — archive-aware.

The LLLebin/GameIR dataset distributes all image data through TAR archives.
Individual PNG files are NOT available as standalone repository files.

HuggingFace repository archive paths:
    mini_dataset/{train|test}/GameIR-SR/GameIR-SR-{NNNNNN}.tar
    full_dataset/{train|test}/GameIR-SR/GameIR-SR-{NNNNNN}.tar

Archive member layout (inside each .tar):
    GameIR-SR/{dynamic|static}_{town}/{seq}/1440p/{frame}.rgb.png  (HR 1920×1440)
    GameIR-SR/{dynamic|static}_{town}/{seq}/720p/{frame}.rgb.png   (LR 960×720)
    (depth, seg, json members are ignored)

A native HR/LR pair is identified by shared (scene, seq, frame).
pair_id convention: "{scene}/{seq}/{frame}"
    e.g. "dynamic_town01/00/00000000"
"""
from __future__ import annotations

import logging
import re
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

log = logging.getLogger(__name__)

try:
    import huggingface_hub
except ImportError as e:
    raise ImportError("huggingface-hub is required: pip install huggingface-hub") from e

try:
    import requests as _requests
except ImportError as e:
    raise ImportError("requests is required: pip install requests") from e

from ..budget import BudgetManager
from ..state import ConstructionState, Status
from ..validation import validate_image, compute_sha256
from ..sampling import gameir_sequence_sample, deterministic_sample

# ---------------------------------------------------------------------------
# Regex: HuggingFace repository archive path
# ---------------------------------------------------------------------------
_ARCHIVE_RE = re.compile(
    r"(?P<variant>mini_dataset|full_dataset)/"
    r"(?P<split>train|test)/"
    r"GameIR-SR/"
    r"(?P<name>GameIR-SR-\d+\.tar)$"
)

# ---------------------------------------------------------------------------
# Regex: RGB member path inside a TAR archive
# ---------------------------------------------------------------------------
_MEMBER_RGB_RE = re.compile(
    r"GameIR-SR/"
    r"(?P<scene>(?:dynamic|static)_town\w+)/"
    r"(?P<seq>\d+)/"
    r"(?P<res>1440p|720p)/"
    r"(?P<frame>\d+)\.rgb\.png$"
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class ArchiveDescriptor(NamedTuple):
    repo_id: str
    revision: str
    archive_path: str
    archive_size: int | None
    variant: str        # 'mini' | 'full'
    upstream_split: str  # 'train' | 'test'


@dataclass
class ArchiveMemberIndex:
    descriptor: "ArchiveDescriptor | None"
    # pair_id -> {'hr': member_name, 'lr': member_name}
    pairs: dict[str, dict[str, str]] = field(default_factory=dict)
    total_members: int = 0
    rgb_hr_count: int = 0
    rgb_lr_count: int = 0
    incomplete_pairs: int = 0


@dataclass
class AcquireStats:
    archives_inspected: int = 0
    archive_members_total: int = 0
    rgb_hr_members: int = 0
    rgb_lr_members: int = 0
    complete_native_pairs: int = 0
    incomplete_pairs: int = 0
    eligible_pairs: int = 0
    validated_samples: int = 0
    rejected_pairs: int = 0
    duplicate_pairs: int = 0
    storage_exhausted: bool = False
    failure_reason: str = ""


# ---------------------------------------------------------------------------
# Source adapter
# ---------------------------------------------------------------------------

class GameIRSource:
    """Archive-aware adapter for the LLLebin/GameIR dataset on HuggingFace Hub."""

    SOURCE_NAME = "gameir"
    REPO_ID = "LLLebin/GameIR"

    def __init__(
        self,
        config: Any,
        budget: BudgetManager,
        state: ConstructionState,
        root: Path,
        _test_archive_descriptors: list[ArchiveDescriptor] | None = None,
    ) -> None:
        self._cfg = config
        self._budget = budget
        self._state = state
        self._root = Path(root)
        self._test_archive_descriptors = _test_archive_descriptors

    # ------------------------------------------------------------------ revision

    def get_source_revision(self, revision: str | None = None) -> str:
        """Return the HuggingFace commit SHA for the dataset repository."""
        repo_id = getattr(self._cfg, "repository", self.REPO_ID)
        try:
            info = huggingface_hub.repo_info(repo_id, repo_type="dataset", revision=revision)
            return str(info.sha or "unknown")
        except Exception as e:
            log.warning("Could not get GameIR revision: %s", e)
            return "unknown"

    # ------------------------------------------------------------------ archive discovery

    def get_archive_descriptors(self, revision: str | None = None) -> list[ArchiveDescriptor]:
        """Discover GameIR-SR TAR archives in the HuggingFace repository.

        Applies variant preference (mini vs full) from config.
        Logs stage-specific diagnostics.
        Raises on upstream API failure.
        """
        if self._test_archive_descriptors is not None:
            return self._test_archive_descriptors

        repo_id = getattr(self._cfg, "repository", self.REPO_ID)
        prefer_mini = getattr(self._cfg, "prefer_mini", True)

        if revision is None:
            revision = self.get_source_revision()

        log.info("Listing files in %s @ %s ...", repo_id, revision)
        all_files = list(huggingface_hub.list_repo_files(
            repo_id, repo_type="dataset", revision=revision
        ))
        log.info("Repository revision: %s", revision)
        log.info("Repository files discovered: %d", len(all_files))

        descriptors: list[ArchiveDescriptor] = []
        counts = {"mini_train": 0, "mini_test": 0, "full_train": 0, "full_test": 0}

        for path_str in all_files:
            m = _ARCHIVE_RE.match(path_str)
            if not m:
                continue
            variant_raw = m.group("variant")
            split = m.group("split")
            variant = "mini" if variant_raw == "mini_dataset" else "full"

            key = f"{variant}_{split}"
            if key in counts:
                counts[key] += 1

            if prefer_mini and variant == "full":
                continue
            if not prefer_mini and variant == "mini":
                continue

            descriptors.append(ArchiveDescriptor(
                repo_id=repo_id,
                revision=revision,
                archive_path=path_str,
                archive_size=None,
                variant=variant,
                upstream_split=split,
            ))

        total_sr = sum(1 for f in all_files if _ARCHIVE_RE.match(f))
        log.info("GameIR-SR archives discovered: %d (total in repo)", total_sr)
        log.info("Mini train archives: %d", counts["mini_train"])
        log.info("Mini test archives: %d", counts["mini_test"])
        log.info("Full train archives: %d", counts["full_train"])
        log.info("Full test archives: %d", counts["full_test"])
        log.info("Archives selected (variant=%s): %d",
                 "mini" if prefer_mini else "full", len(descriptors))

        return descriptors

    # ------------------------------------------------------------------ archive indexing

    def index_archive_members(self, archive_local_path: Path) -> ArchiveMemberIndex:
        """Scan a local TAR archive and build an index of complete RGB pairs.

        Only rgb.png files in 1440p (HR) and 720p (LR) directories are indexed.
        Returns pairs that have both HR and LR members present.
        """
        all_pairs: dict[str, dict[str, str]] = {}
        total_members = 0
        rgb_hr_count = 0
        rgb_lr_count = 0

        with tarfile.open(archive_local_path, mode="r:") as tf:
            for member in tf.getmembers():
                total_members += 1
                if not member.isfile():
                    continue
                m = _MEMBER_RGB_RE.match(member.name)
                if not m:
                    continue
                scene = m.group("scene")
                seq = m.group("seq")
                frame = m.group("frame")
                res = m.group("res")
                pair_id = f"{scene}/{seq}/{frame}"

                if res == "1440p":
                    rgb_hr_count += 1
                    all_pairs.setdefault(pair_id, {})["hr"] = member.name
                else:
                    rgb_lr_count += 1
                    all_pairs.setdefault(pair_id, {})["lr"] = member.name

        complete = {pid: roles for pid, roles in all_pairs.items()
                    if "hr" in roles and "lr" in roles}
        incomplete = len(all_pairs) - len(complete)

        log.info("Archive members: %d", total_members)
        log.info("RGB HR members (1440p): %d", rgb_hr_count)
        log.info("RGB LR members (720p): %d", rgb_lr_count)
        log.info("Complete native pairs: %d", len(complete))
        log.info("Incomplete pairs: %d", incomplete)

        return ArchiveMemberIndex(
            descriptor=None,
            pairs=complete,
            total_members=total_members,
            rgb_hr_count=rgb_hr_count,
            rgb_lr_count=rgb_lr_count,
            incomplete_pairs=incomplete,
        )

    # ------------------------------------------------------------------ archive download

    def download_archive(
        self,
        descriptor: ArchiveDescriptor,
        temp_dir: Path,
    ) -> Path:
        """Download a TAR archive using direct HTTP streaming (no HF cache).

        Uses atomic .part file to allow recovery from interrupted downloads.
        Returns the local archive path.
        """
        temp_dir = Path(temp_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)

        archive_name = descriptor.archive_path.rsplit("/", 1)[-1]
        dest_path = temp_dir / archive_name
        part_path = temp_dir / (archive_name + ".part")

        if dest_path.exists():
            log.info("Archive already present: %s", dest_path)
            return dest_path

        url = huggingface_hub.hf_hub_url(
            descriptor.repo_id, descriptor.archive_path,
            repo_type="dataset", revision=descriptor.revision,
        )
        headers: dict[str, str] = {}
        try:
            token = huggingface_hub.get_token()
            if token:
                headers["Authorization"] = f"Bearer {token}"
        except Exception:
            pass

        log.info("Downloading %s ...", descriptor.archive_path)
        try:
            with _requests.get(url, headers=headers, stream=True, timeout=(30, 7200)) as r:
                r.raise_for_status()
                downloaded = 0
                with open(part_path, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                        fh.write(chunk)
                        downloaded += len(chunk)
            part_path.rename(dest_path)
            log.info("Downloaded %.2f GB -> %s", downloaded / 1e9, dest_path)
        except Exception:
            part_path.unlink(missing_ok=True)
            raise

        return dest_path

    # ------------------------------------------------------------------ pair extraction

    def extract_pairs(
        self,
        archive_path: Path,
        pair_ids: list[str],
        member_index: dict[str, dict[str, str]],
        dest_hr_dir: Path,
        dest_lr_dir: Path,
    ) -> list[dict]:
        """Extract selected HR/LR rgb.png pairs from a local archive.

        Validates extraction paths to prevent directory traversal.
        Returns list of dicts with pair_id, hr_path, lr_path.
        """
        dest_hr_dir.mkdir(parents=True, exist_ok=True)
        dest_lr_dir.mkdir(parents=True, exist_ok=True)

        wanted: dict[str, tuple[str, str, str]] = {}
        for pair_id in pair_ids:
            roles = member_index.get(pair_id, {})
            hr_member = roles.get("hr")
            lr_member = roles.get("lr")
            if not hr_member or not lr_member:
                continue
            safe_stem = pair_id.replace("/", "__")
            hr_dest = dest_hr_dir / f"{safe_stem}__hr.rgb.png"
            lr_dest = dest_lr_dir / f"{safe_stem}__lr.rgb.png"
            wanted[hr_member] = (pair_id, "hr", str(hr_dest))
            wanted[lr_member] = (pair_id, "lr", str(lr_dest))

        extracted: dict[str, dict[str, str]] = {}
        hr_root = dest_hr_dir.resolve()
        lr_root = dest_lr_dir.resolve()

        with tarfile.open(archive_path, mode="r:") as tf:
            for member in tf.getmembers():
                if member.name not in wanted:
                    continue
                pair_id, role, dest_str = wanted[member.name]
                dest_path = Path(dest_str)
                dest_resolved = dest_path.resolve()

                safe = False
                try:
                    dest_resolved.relative_to(hr_root)
                    safe = True
                except ValueError:
                    try:
                        dest_resolved.relative_to(lr_root)
                        safe = True
                    except ValueError:
                        pass

                if not safe:
                    log.warning("Skipping unsafe extraction path: %s", member.name)
                    continue

                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                with fobj:
                    dest_path.write_bytes(fobj.read())

                extracted.setdefault(pair_id, {})[role] = str(dest_path)

        result = []
        for pair_id, roles in extracted.items():
            if "hr" in roles and "lr" in roles:
                result.append({
                    "pair_id": pair_id,
                    "hr_path": roles["hr"],
                    "lr_path": roles["lr"],
                })
        return result

    # ------------------------------------------------------------------ main acquisition

    def acquire_shards(
        self,
        quota: int,
        dest_dir: Path,
        seed: int,
        revision: str | None = None,
    ) -> AcquireStats:
        """Acquire native HR/LR pairs from GameIR TAR archives.

        Processes one archive at a time:
        1. Discover eligible archives.
        2. Download archive.
        3. Index RGB members, build pair map.
        4. Apply sequence-aware deterministic sampling.
        5. Extract selected pairs.
        6. Validate and commit to state DB.
        7. Delete archive.

        Returns AcquireStats with stage-level diagnostics.
        """
        stats = AcquireStats()
        dest_dir = Path(dest_dir)
        dest_hr_dir = dest_dir / "hr"
        dest_lr_dir = dest_dir / "lr"

        already_validated = self._state.count_by_status(self.SOURCE_NAME, Status.VALIDATED)
        quota_remaining = quota - already_validated
        if quota_remaining <= 0:
            log.info("GameIR: quota already met (%d/%d)", already_validated, quota)
            return stats

        # Build set of already-committed sample_ids for dedup
        validated_records = self._state.get_validated(self.SOURCE_NAME)
        existing_sample_ids: set[str] = {r["sample_id"] for r in validated_records}

        # Discover archives
        descriptors = self.get_archive_descriptors(revision=revision)
        if not descriptors:
            stats.failure_reason = "no_matching_archive_paths"
            self._log_diagnostics(stats, quota, already_validated, revision)
            return stats

        # Sort: train before test, then by archive path
        descriptors = sorted(
            descriptors,
            key=lambda d: (0 if d.upstream_split == "train" else 1, d.archive_path),
        )

        temp_dir = self._root / ".build" / "gameir_temp"
        temp_dir.mkdir(parents=True, exist_ok=True)

        max_per_sequence = getattr(self._cfg, "max_per_sequence", 10)
        temporal_spacing = getattr(self._cfg, "temporal_spacing", 5)
        validated_this_run = 0

        for descriptor in descriptors:
            if validated_this_run >= quota_remaining:
                break

            archive_local_path: Path | None = None
            try:
                # Check archive size for budget enforcement
                archive_size = self._probe_archive_size(descriptor)
                reserve_bytes = (archive_size or 3_000_000_000) + 200_000_000
                if self._budget.available() < reserve_bytes:
                    log.warning(
                        "GameIR: budget insufficient for archive %s "
                        "(need ~%.1f GB, have %.1f GB)",
                        descriptor.archive_path,
                        reserve_bytes / 1e9,
                        self._budget.available() / 1e9,
                    )
                    stats.storage_exhausted = True
                    stats.failure_reason = "storage_budget_exhausted"
                    break

                archive_local_path = self.download_archive(descriptor, temp_dir)

                index = self.index_archive_members(archive_local_path)
                index.descriptor = descriptor
                stats.archives_inspected += 1
                stats.archive_members_total += index.total_members
                stats.rgb_hr_members += index.rgb_hr_count
                stats.rgb_lr_members += index.rgb_lr_count
                stats.complete_native_pairs += len(index.pairs)
                stats.incomplete_pairs += index.incomplete_pairs

                if not index.pairs:
                    log.warning("Archive %s: no complete RGB pairs", descriptor.archive_path)
                    continue

                # Build frame records for sequence-aware sampling
                pair_records = _build_pair_records(index.pairs, descriptor)

                # Apply sequence-aware sampling
                sampled = gameir_sequence_sample(
                    pair_records,
                    max_per_sequence=max_per_sequence,
                    temporal_spacing=temporal_spacing,
                    seed=seed,
                    sequence_field="sequence_id",
                    frame_field="frame_id",
                )

                # Remove already-committed pairs
                sampled = [r for r in sampled if r["sample_id"] not in existing_sample_ids]

                # Cap to remaining quota
                n_to_take = min(len(sampled), quota_remaining - validated_this_run)
                sampled = deterministic_sample(sampled, n_to_take, seed=seed)
                stats.eligible_pairs += len(sampled)

                if not sampled:
                    log.info("Archive %s: no eligible pairs after sampling",
                             descriptor.archive_path)
                    continue

                # Extract selected pairs
                pair_ids_to_extract = [r["pair_id"] for r in sampled]
                extracted = self.extract_pairs(
                    archive_local_path, pair_ids_to_extract, index.pairs,
                    dest_hr_dir, dest_lr_dir,
                )
                log.info("Extracted %d pairs from %s", len(extracted), descriptor.archive_path)
                extracted_map = {e["pair_id"]: e for e in extracted}

                # Validate and commit each pair
                for rec in sampled:
                    pair_id = rec["pair_id"]
                    ep = extracted_map.get(pair_id)
                    if not ep:
                        log.warning("Pair %s was not extracted", pair_id)
                        stats.rejected_pairs += 1
                        continue

                    hr_path = Path(ep["hr_path"])
                    lr_path = Path(ep["lr_path"])
                    sample_id = rec["sample_id"]

                    try:
                        vr_hr = validate_image(hr_path, min_short_edge=720, allow_animated=False)
                        if not vr_hr.valid:
                            log.warning("HR invalid %s: %s", pair_id, vr_hr.reason)
                            hr_path.unlink(missing_ok=True)
                            lr_path.unlink(missing_ok=True)
                            stats.rejected_pairs += 1
                            continue

                        vr_lr = validate_image(lr_path, min_short_edge=360, allow_animated=False)
                        if not vr_lr.valid:
                            log.warning("LR invalid %s: %s", pair_id, vr_lr.reason)
                            hr_path.unlink(missing_ok=True)
                            lr_path.unlink(missing_ok=True)
                            stats.rejected_pairs += 1
                            continue

                        if vr_hr.width != vr_lr.width * 2 or vr_hr.height != vr_lr.height * 2:
                            log.warning(
                                "Scale mismatch %s: HR=%dx%d LR=%dx%d",
                                pair_id, vr_hr.width, vr_hr.height,
                                vr_lr.width, vr_lr.height,
                            )
                            hr_path.unlink(missing_ok=True)
                            lr_path.unlink(missing_ok=True)
                            stats.rejected_pairs += 1
                            continue

                        hr_sha = compute_sha256(hr_path)
                        lr_sha = compute_sha256(lr_path)

                        full_meta = {
                            **rec,
                            "hr_sha256": hr_sha,
                            "lr_sha256": lr_sha,
                            "hr_path": str(hr_path),
                            "lr_path": str(lr_path),
                            "hr_width": vr_hr.width,
                            "hr_height": vr_hr.height,
                            "lr_width": vr_lr.width,
                            "lr_height": vr_lr.height,
                        }

                        self._state.add_candidate(sample_id, self.SOURCE_NAME, full_meta)
                        self._state.update_status(sample_id, Status.DOWNLOADING)
                        self._state.update_status(
                            sample_id, Status.VALIDATED,
                            local_path=str(hr_path),
                            file_sha256=hr_sha,
                        )

                        existing_sample_ids.add(sample_id)
                        validated_this_run += 1
                        stats.validated_samples += 1
                        log.info(
                            "  OK [%d/%d]  %s  HR=%dx%d LR=%dx%d",
                            already_validated + validated_this_run, quota,
                            pair_id, vr_hr.width, vr_hr.height,
                            vr_lr.width, vr_lr.height,
                        )

                    except Exception as e:
                        log.warning("Validation failed for pair %s: %s", pair_id, e)
                        hr_path.unlink(missing_ok=True)
                        lr_path.unlink(missing_ok=True)
                        stats.rejected_pairs += 1

            except Exception as e:
                log.error("Failed to process archive %s: %s", descriptor.archive_path, e)
                if not stats.failure_reason:
                    stats.failure_reason = "archive_processing_failure"

            finally:
                if archive_local_path and archive_local_path.exists():
                    try:
                        archive_local_path.unlink()
                        log.info("Deleted temp archive: %s", archive_local_path.name)
                    except OSError as e:
                        log.warning("Could not delete temp archive: %s", e)
                # Clean up any .part files
                if archive_local_path:
                    part = archive_local_path.with_suffix(
                        archive_local_path.suffix + ".part"
                    )
                    part.unlink(missing_ok=True)

        self._log_diagnostics(stats, quota, already_validated, revision)
        return stats

    # ------------------------------------------------------------------ helpers

    def _probe_archive_size(self, descriptor: ArchiveDescriptor) -> int | None:
        """HEAD request to determine archive size without downloading."""
        if descriptor.archive_size is not None:
            return descriptor.archive_size
        try:
            url = huggingface_hub.hf_hub_url(
                descriptor.repo_id, descriptor.archive_path,
                repo_type="dataset", revision=descriptor.revision,
            )
            headers: dict[str, str] = {}
            try:
                token = huggingface_hub.get_token()
                if token:
                    headers["Authorization"] = f"Bearer {token}"
            except Exception:
                pass
            r = _requests.head(url, headers=headers, timeout=15, allow_redirects=True)
            cl = r.headers.get("content-length")
            return int(cl) if cl else None
        except Exception as e:
            log.debug("Could not probe archive size: %s", e)
            return None

    def _log_diagnostics(
        self,
        stats: AcquireStats,
        quota: int,
        already_validated: int,
        revision: str | None,
    ) -> None:
        total_validated = already_validated + stats.validated_samples
        log.info("--- GameIR acquisition diagnostics ---")
        log.info("Repository revision: %s", revision or "unknown")
        log.info("Archives inspected: %d", stats.archives_inspected)
        log.info("Archive members discovered: %d", stats.archive_members_total)
        log.info("RGB HR members: %d", stats.rgb_hr_members)
        log.info("RGB LR members: %d", stats.rgb_lr_members)
        log.info("Complete native pairs: %d", stats.complete_native_pairs)
        log.info("Incomplete pairs: %d", stats.incomplete_pairs)
        log.info("Eligible pairs: %d", stats.eligible_pairs)
        log.info("Validated samples: %d (this run)", stats.validated_samples)
        log.info("Validated samples: %d (total)", total_validated)
        log.info("Rejected pairs: %d", stats.rejected_pairs)
        log.info("Duplicate pairs: %d", stats.duplicate_pairs)
        log.info("Remaining quota: %d", max(0, quota - total_validated))
        log.info("Current managed storage: %.2f GB",
                 self._budget.current_usage() / 1e9)
        log.info("Remaining storage budget: %.2f GB",
                 self._budget.available() / 1e9)

        if not stats.archives_inspected:
            if stats.failure_reason == "no_matching_archive_paths":
                log.warning("No GameIR-SR archives matched the configured variant filter.")
            elif stats.failure_reason == "storage_budget_exhausted":
                log.warning("Storage budget exhausted before first archive could be downloaded.")
            elif stats.failure_reason:
                log.warning("GameIR acquisition stopped: %s", stats.failure_reason)
            else:
                log.warning("No archives were processed — check variant config and repo access.")


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _build_pair_records(
    pairs: dict[str, dict[str, str]],
    descriptor: ArchiveDescriptor,
) -> list[dict]:
    """Convert a pair index into sampling-compatible record dicts."""
    records = []
    for pair_id, roles in pairs.items():
        parts = pair_id.split("/")
        if len(parts) != 3:
            continue
        scene, seq, frame = parts
        if scene.startswith("dynamic_"):
            is_dynamic = True
            town = scene[len("dynamic_"):]
        elif scene.startswith("static_"):
            is_dynamic = False
            town = scene[len("static_"):]
        else:
            is_dynamic = False
            town = scene

        records.append({
            "sample_id": f"gameir::{descriptor.archive_path}::{pair_id}",
            "pair_id": pair_id,
            "source": "gameir",
            "scene": scene,
            "scene_id": scene,
            "sequence_id": f"{scene}/{seq}",
            "frame_id": frame,
            "town": town,
            "is_dynamic": is_dynamic,
            "source_split": descriptor.upstream_split,
            "source_revision": descriptor.revision,
            "archive_path": descriptor.archive_path,
            "hr_member": roles["hr"],
            "lr_member": roles["lr"],
            "repo_id": descriptor.repo_id,
        })
    return records
