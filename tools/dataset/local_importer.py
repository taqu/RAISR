"""Local dataset importer for Phase 10.

Imports already-downloaded images from local directories without upstream access.
Produces the Phase 9.5 SampleRecord Parquet manifest format.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .manifest import SampleRecord
from .validation import validate_image, compute_sha256, compute_pixel_hash
from .deduplication import find_exact_duplicates, find_near_duplicates, compute_phash
from .splitting import assign_splits


# ------------------------------------------------------------------ patterns

_GAMEIR_PATTERN = re.compile(
    r"^(?P<scene>[^_].+?)__(?P<seq>\d+)__(?P<frame>\d+)__(?P<role>hr|lr)\.rgb\.png$"
)


# ------------------------------------------------------------------ discovery

def _discover_gameir_pairs(
    hr_dir: Path,
    lr_dir: Path,
) -> tuple[list[dict], dict]:
    """Enumerate HR/LR file pairs from GameIR directories.

    Returns:
        (pair_records, stats_dict)
        pair_records: list of dicts with keys:
            stem, scene_id, sequence_id, frame_id, hr_path, lr_path (may be None)
    """
    # Index HR files by stem (strip __hr.rgb.png)
    hr_by_stem: dict[str, Path] = {}
    for f in sorted(hr_dir.glob("*.png")):
        m = _GAMEIR_PATTERN.match(f.name)
        if m and m.group("role") == "hr":
            stem = f"{m.group('scene')}__{m.group('seq')}__{m.group('frame')}"
            hr_by_stem[stem] = f

    # Index LR files by stem (strip __lr.rgb.png)
    lr_by_stem: dict[str, Path] = {}
    for f in sorted(lr_dir.glob("*.png")):
        m = _GAMEIR_PATTERN.match(f.name)
        if m and m.group("role") == "lr":
            stem = f"{m.group('scene')}__{m.group('seq')}__{m.group('frame')}"
            lr_by_stem[stem] = f

    all_stems = sorted(set(hr_by_stem) | set(lr_by_stem))

    pair_records: list[dict] = []
    for stem in all_stems:
        parts = stem.split("__")
        if len(parts) >= 3:
            scene_id = parts[0]
            sequence_id = parts[1]
            frame_id = parts[2]
        else:
            scene_id = stem
            sequence_id = None
            frame_id = None

        hr_path = hr_by_stem.get(stem)
        lr_path = lr_by_stem.get(stem)
        pair_records.append(
            {
                "stem": stem,
                "scene_id": scene_id,
                "sequence_id": sequence_id,
                "frame_id": frame_id,
                "hr_path": hr_path,
                "lr_path": lr_path,
            }
        )

    n_hr = len(hr_by_stem)
    n_lr = len(lr_by_stem)
    n_complete = sum(1 for r in pair_records if r["hr_path"] and r["lr_path"])
    n_hr_only = sum(1 for r in pair_records if r["hr_path"] and not r["lr_path"])
    n_lr_only = sum(1 for r in pair_records if not r["hr_path"] and r["lr_path"])

    stats = {
        "gameir_hr_discovered": n_hr,
        "gameir_lr_discovered": n_lr,
        "gameir_complete_pairs": n_complete,
        "gameir_hr_only": n_hr_only,
        "gameir_lr_only": n_lr_only,
    }
    return pair_records, stats


# ------------------------------------------------------------------ validation tasks

@dataclass
class _ValidationTask:
    path: Path
    source: str
    sample_id: str
    min_short_edge: int
    do_phash: bool


@dataclass
class _ValidationResult:
    path: Path
    source: str
    sample_id: str
    valid: bool
    reason: str
    width: int
    height: int
    image_format: str
    file_size: int
    sha256: str | None
    pixel_hash: str | None
    phash_int: int | None


def _run_validation_task(task: _ValidationTask) -> _ValidationResult:
    """Run a single image validation task."""
    path = task.path
    vr = validate_image(path, min_short_edge=task.min_short_edge)

    file_size = 0
    try:
        file_size = path.stat().st_size
    except OSError:
        pass

    sha256_val: str | None = None
    pixel_hash_val: str | None = None
    phash_int_val: int | None = None

    if vr.valid:
        try:
            sha256_val = compute_sha256(path)
        except Exception:
            pass
        try:
            pixel_hash_val = compute_pixel_hash(path)
        except Exception:
            pass
        if task.do_phash:
            try:
                phash_int_val = compute_phash(path)
            except Exception:
                pass

    return _ValidationResult(
        path=path,
        source=task.source,
        sample_id=task.sample_id,
        valid=vr.valid,
        reason=vr.reason,
        width=vr.width,
        height=vr.height,
        image_format=vr.image_format,
        file_size=file_size,
        sha256=sha256_val,
        pixel_hash=pixel_hash_val,
        phash_int=phash_int_val,
    )


def _run_tasks_parallel(
    tasks: list[_ValidationTask],
    workers: int = 4,
    label: str = "",
) -> list[_ValidationResult]:
    """Run validation tasks in parallel, preserving submission order."""
    if not tasks:
        return []

    results: list[_ValidationResult | None] = [None] * len(tasks)
    futures = {}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for idx, task in enumerate(tasks):
            fut = pool.submit(_run_validation_task, task)
            futures[fut] = idx

        completed = 0
        for fut in as_completed(futures):
            idx = futures[fut]
            try:
                results[idx] = fut.result()
            except Exception as exc:
                # Fallback: mark as invalid
                task = tasks[idx]
                results[idx] = _ValidationResult(
                    path=task.path,
                    source=task.source,
                    sample_id=task.sample_id,
                    valid=False,
                    reason=f"exception: {exc}",
                    width=0,
                    height=0,
                    image_format="",
                    file_size=0,
                    sha256=None,
                    pixel_hash=None,
                    phash_int=None,
                )
            completed += 1
            if completed % 200 == 0 or completed == len(tasks):
                print(f"  {label}: {completed}/{len(tasks)} validated ...")

    return [r for r in results if r is not None]


# ------------------------------------------------------------------ helpers

def _make_sample_id(source: str, key: str) -> str:
    """Generate a deterministic 16-hex sample ID."""
    hex_part = hashlib.sha256(f"{source}:{key}".encode()).hexdigest()[:16]
    return f"{source}_{hex_part}"


# ------------------------------------------------------------------ main import function

def import_local_dataset(
    gameir_hr_dir: Path,
    gameir_lr_dir: Path,
    openimages_dir: Path,
    pd12m_dir: Path,
    output_dir: Path,
    dataset_root: Path,
    seed: int = 42,
    min_short_edge_natural: int = 256,
    split_fractions: tuple[float, float, float] = (0.80, 0.10, 0.10),
    workers: int = 4,
    enable_phash: bool = True,
    phash_threshold: int = 10,
) -> tuple[list[SampleRecord], dict]:
    """Import local image directories into a Phase 9.5 manifest.

    Args:
        gameir_hr_dir: Path to datasets/gameir/hr
        gameir_lr_dir: Path to datasets/gameir/lr
        openimages_dir: Path to datasets/openimages
        pd12m_dir: Path to datasets/pd12m
        output_dir: Where to write CSV/JSON reports
        dataset_root: Root path for computing relative paths
        seed: RNG seed for split assignment
        min_short_edge_natural: Minimum short edge for natural images
        split_fractions: (train, val, test) fractions
        workers: ThreadPoolExecutor worker count
        enable_phash: Whether to compute perceptual hashes
        phash_threshold: Maximum Hamming distance for near-duplicate flagging

    Returns:
        (sample_records, stats)
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- 1. Discover GameIR pairs
    print("Discovering GameIR pairs ...")
    pair_records, pair_stats = _discover_gameir_pairs(gameir_hr_dir, gameir_lr_dir)
    print(
        f"  HR: {pair_stats['gameir_hr_discovered']}  "
        f"LR: {pair_stats['gameir_lr_discovered']}  "
        f"complete pairs: {pair_stats['gameir_complete_pairs']}"
    )

    # ---------------------------------------------------------------- 2. Build validation tasks

    # GameIR HR tasks (min_short_edge=0)
    gameir_hr_tasks: list[_ValidationTask] = []
    for rec in pair_records:
        if rec["hr_path"] is None:
            continue
        sid = _make_sample_id("gameir", rec["stem"] + "__hr")
        gameir_hr_tasks.append(
            _ValidationTask(
                path=rec["hr_path"],
                source="gameir",
                sample_id=sid,
                min_short_edge=0,
                do_phash=False,
            )
        )

    # GameIR LR tasks (min_short_edge=0)
    gameir_lr_tasks: list[_ValidationTask] = []
    for rec in pair_records:
        if rec["lr_path"] is None:
            continue
        sid = _make_sample_id("gameir", rec["stem"] + "__lr")
        gameir_lr_tasks.append(
            _ValidationTask(
                path=rec["lr_path"],
                source="gameir",
                sample_id=sid,
                min_short_edge=0,
                do_phash=False,
            )
        )

    # OpenImages tasks
    oi_files = sorted(
        f for f in openimages_dir.iterdir()
        if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
    )
    oi_tasks: list[_ValidationTask] = []
    for f in oi_files:
        sid = _make_sample_id("openimages", f.stem)
        oi_tasks.append(
            _ValidationTask(
                path=f,
                source="openimages",
                sample_id=sid,
                min_short_edge=min_short_edge_natural,
                do_phash=enable_phash,
            )
        )

    # PD12M tasks
    pd12m_files = sorted(
        f for f in pd12m_dir.iterdir()
        if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
    )
    pd12m_tasks: list[_ValidationTask] = []
    for f in pd12m_files:
        sid = _make_sample_id("pd12m", f.stem)
        pd12m_tasks.append(
            _ValidationTask(
                path=f,
                source="pd12m",
                sample_id=sid,
                min_short_edge=min_short_edge_natural,
                do_phash=enable_phash,
            )
        )

    # ---------------------------------------------------------------- 3. Run validation
    print(f"\nValidating GameIR HR images ({len(gameir_hr_tasks)}) ...")
    gameir_hr_results = _run_tasks_parallel(gameir_hr_tasks, workers=workers, label="gameir_hr")

    print(f"\nValidating GameIR LR images ({len(gameir_lr_tasks)}) ...")
    gameir_lr_results = _run_tasks_parallel(gameir_lr_tasks, workers=workers, label="gameir_lr")

    print(f"\nValidating OpenImages ({len(oi_tasks)}) ...")
    oi_results = _run_tasks_parallel(oi_tasks, workers=workers, label="openimages")

    print(f"\nValidating PD12M ({len(pd12m_tasks)}) ...")
    pd12m_results = _run_tasks_parallel(pd12m_tasks, workers=workers, label="pd12m")

    # ---------------------------------------------------------------- 4. Build lookup maps
    # Map stem -> HR validation result
    gameir_hr_by_stem: dict[str, _ValidationResult] = {}
    for rec, vr in zip(
        [r for r in pair_records if r["hr_path"] is not None],
        gameir_hr_results,
    ):
        gameir_hr_by_stem[rec["stem"]] = vr

    # Map stem -> LR validation result
    gameir_lr_by_stem: dict[str, _ValidationResult] = {}
    for rec, vr in zip(
        [r for r in pair_records if r["lr_path"] is not None],
        gameir_lr_results,
    ):
        gameir_lr_by_stem[rec["stem"]] = vr

    # ---------------------------------------------------------------- 5. Write image_validation.csv
    all_validation_rows: list[dict] = []
    for vr in gameir_hr_results + gameir_lr_results + oi_results + pd12m_results:
        try:
            rel_path = vr.path.relative_to(dataset_root).as_posix()
        except ValueError:
            rel_path = vr.path.as_posix()
        all_validation_rows.append(
            {
                "sample_id": vr.sample_id,
                "source": vr.source,
                "relative_path": rel_path,
                "valid": vr.valid,
                "reason": vr.reason,
                "width": vr.width,
                "height": vr.height,
                "image_format": vr.image_format,
                "file_size_bytes": vr.file_size,
            }
        )

    _write_csv(
        output_dir / "image_validation.csv",
        all_validation_rows,
        fieldnames=["sample_id", "source", "relative_path", "valid", "reason",
                    "width", "height", "image_format", "file_size_bytes"],
    )

    # ---------------------------------------------------------------- 6. Write gameir_pair_validation.csv
    pair_validation_rows: list[dict] = []
    for rec in pair_records:
        stem = rec["stem"]
        hr_vr = gameir_hr_by_stem.get(stem)
        lr_vr = gameir_lr_by_stem.get(stem)

        hr_valid = hr_vr.valid if hr_vr else False
        hr_reason = hr_vr.reason if hr_vr else "not_found"
        hr_w = hr_vr.width if hr_vr else 0
        hr_h = hr_vr.height if hr_vr else 0

        lr_valid = lr_vr.valid if lr_vr else False
        lr_reason = lr_vr.reason if lr_vr else "not_found"
        lr_w = lr_vr.width if lr_vr else 0
        lr_h = lr_vr.height if lr_vr else 0

        pair_complete = hr_valid and lr_valid
        resolution_2x_ok = (
            pair_complete
            and abs(lr_w * 2 - hr_w) <= 1
            and abs(lr_h * 2 - hr_h) <= 1
        )

        pair_validation_rows.append(
            {
                "stem": stem,
                "scene_id": rec["scene_id"],
                "sequence_id": rec["sequence_id"],
                "frame_id": rec["frame_id"],
                "hr_valid": hr_valid,
                "hr_reason": hr_reason,
                "hr_width": hr_w,
                "hr_height": hr_h,
                "lr_valid": lr_valid,
                "lr_reason": lr_reason,
                "lr_width": lr_w,
                "lr_height": lr_h,
                "pair_complete": pair_complete,
                "resolution_2x_ok": resolution_2x_ok,
            }
        )

    _write_csv(
        output_dir / "gameir_pair_validation.csv",
        pair_validation_rows,
        fieldnames=["stem", "scene_id", "sequence_id", "frame_id",
                    "hr_valid", "hr_reason", "hr_width", "hr_height",
                    "lr_valid", "lr_reason", "lr_width", "lr_height",
                    "pair_complete", "resolution_2x_ok"],
    )

    # ---------------------------------------------------------------- 7. Duplicate detection (natural images)
    # Build natural image record dicts for deduplication
    nat_records_for_dedup: list[dict] = []
    for vr in oi_results + pd12m_results:
        if not vr.valid:
            continue
        nat_records_for_dedup.append(
            {
                "sample_id": vr.sample_id,
                "file_sha256": vr.sha256,
                "decoded_pixel_hash": vr.pixel_hash,
                "phash": vr.phash_int,
            }
        )

    print(f"\nFinding exact duplicates among {len(nat_records_for_dedup)} natural images ...")
    exact_dup_pairs = find_exact_duplicates(nat_records_for_dedup)
    exact_dup_ids: set[str] = {p.dup_id for p in exact_dup_pairs}
    print(f"  Exact duplicates to remove: {len(exact_dup_ids)}")

    near_dup_pairs: list[tuple[str, str, int]] = []
    near_dup_flagged_ids: set[str] = set()
    if enable_phash:
        print("Finding near-duplicates ...")
        near_dup_pairs = find_near_duplicates(
            nat_records_for_dedup,
            threshold=phash_threshold,
        )
        # Flag both members of each near-dup pair (don't remove, just flag)
        for id_a, id_b, _dist in near_dup_pairs:
            near_dup_flagged_ids.add(id_a)
            near_dup_flagged_ids.add(id_b)
        print(f"  Near-duplicate pairs: {len(near_dup_pairs)} ({len(near_dup_flagged_ids)} unique IDs flagged)")

    # ---------------------------------------------------------------- 8. Write duplicate_groups.json
    dup_groups = {
        "exact_duplicates": [
            {"kept_id": p.kept_id, "dup_id": p.dup_id, "reason": p.reason, "distance": p.distance}
            for p in exact_dup_pairs
        ],
        "near_duplicates": [
            {"id_a": a, "id_b": b, "hamming_distance": d}
            for a, b, d in near_dup_pairs
        ],
    }
    (output_dir / "duplicate_groups.json").write_text(
        json.dumps(dup_groups, indent=2), encoding="utf-8"
    )

    # ---------------------------------------------------------------- 9. Build SampleRecord list
    sample_records_unsplit: list[dict] = []  # dicts for assign_splits input
    record_data: list[dict] = []            # full data for SampleRecord construction

    # --- GameIR HR records
    for rec in pair_records:
        stem = rec["stem"]
        hr_vr = gameir_hr_by_stem.get(stem)
        if hr_vr is None or not hr_vr.valid:
            continue

        lr_vr = gameir_lr_by_stem.get(stem)
        lr_ok = lr_vr is not None and lr_vr.valid
        resolution_2x_ok = False
        if lr_ok and hr_vr.width and lr_vr.width:
            resolution_2x_ok = (
                abs(lr_vr.width * 2 - hr_vr.width) <= 1
                and abs(lr_vr.height * 2 - hr_vr.height) <= 1
            )

        has_native_lr = lr_ok and resolution_2x_ok
        degradation_tracks = json.dumps(["D0", "D1"]) if has_native_lr else json.dumps(["D0"])

        # LR relative path
        lr_rel_path: str | None = None
        if has_native_lr and lr_vr is not None:
            try:
                lr_rel_path = lr_vr.path.relative_to(dataset_root).as_posix()
            except ValueError:
                lr_rel_path = lr_vr.path.as_posix()

        # HR relative path
        try:
            hr_rel_path: str = hr_vr.path.relative_to(dataset_root).as_posix()
        except ValueError:
            hr_rel_path = hr_vr.path.as_posix()

        sid = hr_vr.sample_id
        group_id = f"{rec['scene_id']}__{rec['sequence_id']}"

        rd: dict[str, Any] = {
            "sample_id": sid,
            "source": "gameir",
            "source_revision": None,
            "source_sample_id": stem,
            "source_split": None,
            "source_locator": None,
            "local_relative_path": hr_rel_path,
            "native_lr_relative_path": lr_rel_path,
            "file_size_bytes": hr_vr.file_size,
            "file_sha256": hr_vr.sha256,
            "decoded_pixel_hash": hr_vr.pixel_hash,
            "width": hr_vr.width,
            "height": hr_vr.height,
            "image_format": hr_vr.image_format,
            "license_id": "CC-BY-4.0",
            "license_url": None,
            "author": None,
            "attribution": "GameIR dataset (LLLebin/GameIR)",
            "license_metadata_status": "inferred",
            "group_id": group_id,
            "scene_id": rec["scene_id"],
            "sequence_id": rec["sequence_id"],
            "frame_id": rec["frame_id"],
            "split": None,
            "normalization_id": None,
            "degradation_tracks": degradation_tracks,
            "training_overlap_status": "none",
            "validation_status": "ok",
            # For assign_splits input
            "_for_split": {
                "sample_id": sid,
                "group_id": group_id,
                "scene_id": rec["scene_id"],
                "sequence_id": rec["sequence_id"],
                "source_split": None,
            },
        }
        record_data.append(rd)

    # --- Natural image records (OpenImages + PD12M)
    rejected_rows: list[dict] = []

    for vr in oi_results + pd12m_results:
        if not vr.valid:
            try:
                rel_path = vr.path.relative_to(dataset_root).as_posix()
            except ValueError:
                rel_path = vr.path.as_posix()
            rejected_rows.append(
                {
                    "sample_id": vr.sample_id,
                    "source": vr.source,
                    "relative_path": rel_path,
                    "reason": vr.reason,
                    "width": vr.width,
                    "height": vr.height,
                }
            )
            continue

        if vr.sample_id in exact_dup_ids:
            # Skip exact duplicates
            try:
                rel_path = vr.path.relative_to(dataset_root).as_posix()
            except ValueError:
                rel_path = vr.path.as_posix()
            rejected_rows.append(
                {
                    "sample_id": vr.sample_id,
                    "source": vr.source,
                    "relative_path": rel_path,
                    "reason": "exact_duplicate_removed",
                    "width": vr.width,
                    "height": vr.height,
                }
            )
            continue

        try:
            rel_path = vr.path.relative_to(dataset_root).as_posix()
        except ValueError:
            rel_path = vr.path.as_posix()

        overlap_status = "near_duplicate_flagged" if vr.sample_id in near_dup_flagged_ids else "none"

        rd = {
            "sample_id": vr.sample_id,
            "source": vr.source,
            "source_revision": None,
            "source_sample_id": vr.path.stem,
            "source_split": None,
            "source_locator": None,
            "local_relative_path": rel_path,
            "native_lr_relative_path": None,
            "file_size_bytes": vr.file_size,
            "file_sha256": vr.sha256,
            "decoded_pixel_hash": vr.pixel_hash,
            "width": vr.width,
            "height": vr.height,
            "image_format": vr.image_format,
            "license_id": None,
            "license_url": None,
            "author": None,
            "attribution": None,
            "license_metadata_status": "unknown",
            "group_id": None,
            "scene_id": None,
            "sequence_id": None,
            "frame_id": None,
            "split": None,
            "normalization_id": None,
            "degradation_tracks": json.dumps(["D0"]),
            "training_overlap_status": overlap_status,
            "validation_status": "ok",
            "_for_split": {
                "sample_id": vr.sample_id,
                "group_id": None,
                "scene_id": None,
                "sequence_id": None,
                "source_split": None,
            },
        }
        record_data.append(rd)

    # Also record invalid GameIR HR as rejected
    for rec in pair_records:
        stem = rec["stem"]
        hr_vr = gameir_hr_by_stem.get(stem)
        if hr_vr is not None and not hr_vr.valid:
            try:
                rel_path = hr_vr.path.relative_to(dataset_root).as_posix()
            except ValueError:
                rel_path = hr_vr.path.as_posix()
            rejected_rows.append(
                {
                    "sample_id": hr_vr.sample_id,
                    "source": "gameir",
                    "relative_path": rel_path,
                    "reason": hr_vr.reason,
                    "width": hr_vr.width,
                    "height": hr_vr.height,
                }
            )

    # ---------------------------------------------------------------- 10. Write rejected_samples.csv
    _write_csv(
        output_dir / "rejected_samples.csv",
        rejected_rows,
        fieldnames=["sample_id", "source", "relative_path", "reason", "width", "height"],
    )

    # ---------------------------------------------------------------- 11. Assign splits
    print(f"\nAssigning splits to {len(record_data)} valid records ...")
    split_input = [rd["_for_split"] for rd in record_data]
    train_frac, val_frac, test_frac = split_fractions
    split_output = assign_splits(
        split_input,
        training_frac=train_frac,
        val_frac=val_frac,
        test_frac=test_frac,
        seed=seed,
        respect_official=True,
    )
    split_map = {d["sample_id"]: d["split"] for d in split_output}

    # ---------------------------------------------------------------- 12. Build final SampleRecord list
    sample_records: list[SampleRecord] = []
    for rd in record_data:
        sid = rd["sample_id"]
        assigned_split = split_map.get(sid, "train")
        sr = SampleRecord(
            sample_id=sid,
            source=rd["source"],
            source_revision=rd["source_revision"],
            source_sample_id=rd["source_sample_id"],
            source_split=rd["source_split"],
            source_locator=rd["source_locator"],
            local_relative_path=rd["local_relative_path"],
            native_lr_relative_path=rd["native_lr_relative_path"],
            file_size_bytes=rd["file_size_bytes"],
            file_sha256=rd["file_sha256"],
            decoded_pixel_hash=rd["decoded_pixel_hash"],
            width=rd["width"],
            height=rd["height"],
            image_format=rd["image_format"],
            license_id=rd["license_id"],
            license_url=rd["license_url"],
            author=rd["author"],
            attribution=rd["attribution"],
            license_metadata_status=rd["license_metadata_status"],
            group_id=rd["group_id"],
            scene_id=rd["scene_id"],
            sequence_id=rd["sequence_id"],
            frame_id=rd["frame_id"],
            split=assigned_split,
            normalization_id=rd["normalization_id"],
            degradation_tracks=rd["degradation_tracks"],
            training_overlap_status=rd["training_overlap_status"],
            validation_status=rd["validation_status"],
        )
        sample_records.append(sr)

    # ---------------------------------------------------------------- 13. Compute stats
    gameir_hr_valid = sum(1 for vr in gameir_hr_results if vr.valid)
    gameir_lr_valid = sum(1 for vr in gameir_lr_results if vr.valid)
    oi_valid = sum(1 for vr in oi_results if vr.valid)
    pd12m_valid_count = sum(1 for vr in pd12m_results if vr.valid)

    gameir_valid_native_pairs = sum(
        1 for rec in record_data
        if rec["source"] == "gameir" and rec["native_lr_relative_path"] is not None
    )

    split_counts: dict[str, int] = {}
    source_counts: dict[str, int] = {}
    total_storage_bytes = 0
    for sr in sample_records:
        sp = sr.split or "unknown"
        split_counts[sp] = split_counts.get(sp, 0) + 1
        src = sr.source or "unknown"
        source_counts[src] = source_counts.get(src, 0) + 1
        if sr.file_size_bytes:
            total_storage_bytes += sr.file_size_bytes

    stats: dict[str, Any] = {
        "gameir_hr_discovered": pair_stats["gameir_hr_discovered"],
        "gameir_lr_discovered": pair_stats["gameir_lr_discovered"],
        "gameir_complete_pairs": pair_stats["gameir_complete_pairs"],
        "gameir_hr_only": pair_stats["gameir_hr_only"],
        "gameir_lr_only": pair_stats["gameir_lr_only"],
        "gameir_hr_valid": gameir_hr_valid,
        "gameir_lr_valid": gameir_lr_valid,
        "gameir_hr_rejected": pair_stats["gameir_hr_discovered"] - gameir_hr_valid,
        "gameir_lr_rejected": pair_stats["gameir_lr_discovered"] - gameir_lr_valid,
        "gameir_valid_native_pairs": gameir_valid_native_pairs,
        "openimages_discovered": len(oi_tasks),
        "openimages_valid": oi_valid,
        "openimages_rejected": len(oi_tasks) - oi_valid,
        "pd12m_discovered": len(pd12m_tasks),
        "pd12m_valid": pd12m_valid_count,
        "pd12m_rejected": len(pd12m_tasks) - pd12m_valid_count,
        "exact_duplicates_removed": len(exact_dup_ids),
        "near_duplicates_flagged": len(near_dup_flagged_ids),
        "total_valid_records": len(sample_records),
        "split_counts": split_counts,
        "source_counts": source_counts,
        "total_storage_bytes": total_storage_bytes,
    }

    print(f"\nImport complete: {len(sample_records)} valid records")
    print(f"  GameIR HR: {gameir_hr_valid} valid, native pairs: {gameir_valid_native_pairs}")
    print(f"  OpenImages: {oi_valid} valid")
    print(f"  PD12M: {pd12m_valid_count} valid")
    print(f"  Exact duplicates removed: {len(exact_dup_ids)}")
    print(f"  Near duplicates flagged: {len(near_dup_flagged_ids)}")
    print(f"  Splits: {split_counts}")

    return sample_records, stats


# ------------------------------------------------------------------ CSV helper

def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    """Write a list of dicts to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
