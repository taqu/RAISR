"""CLI entry point for the Phase 9.5 dataset pipeline.

Usage:
    python -m tools.dataset <subcommand> [options]

Subcommands:
    plan      Show estimated storage, source revisions, target counts (dry-run).
    build     Acquire samples from configured sources.
    status    Show construction state summary.
    validate  Re-validate all committed samples.
    freeze    Export Parquet manifest.
    restore   Re-acquire samples from a frozen manifest.
    cleanup   Remove temporary files.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

log = logging.getLogger(__name__)


# ------------------------------------------------------------------ subcommand handlers

def cmd_plan(args: argparse.Namespace) -> int:
    """Show what would be downloaded without doing any I/O."""
    from .config import load_config
    cfg = load_config(args.config)

    print(f"Dataset: {cfg.dataset.name} {cfg.dataset.version}")
    print(f"Target samples: {cfg.dataset.target_samples}")
    print(f"Seed: {cfg.dataset.seed}")
    print(f"Storage ceiling: {cfg.storage.max_bytes / 1e9:.1f} GB")
    print()

    enabled = []
    if cfg.sources.gameir.enabled:
        enabled.append(("gameir", cfg.sources.gameir.ratio))
    if cfg.sources.openimages.enabled:
        enabled.append(("openimages", cfg.sources.openimages.ratio))
    if cfg.sources.pd12m.enabled:
        enabled.append(("pd12m", cfg.sources.pd12m.ratio))

    from .sampling import allocate_quotas
    ratios = dict(enabled)
    quotas = allocate_quotas(cfg.dataset.target_samples, ratios)

    print("Source quotas:")
    for src, quota in sorted(quotas.items()):
        ratio = ratios[src]
        print(f"  {src:12s}  {quota:6d} samples  ({ratio*100:.0f}% ratio)")

    print()
    print("Split plan:")
    n = cfg.dataset.target_samples
    print(f"  train  {int(n * cfg.splits.training):6d}  ({cfg.splits.training*100:.0f}%)")
    print(f"  val    {int(n * cfg.splits.validation):6d}  ({cfg.splits.validation*100:.0f}%)")
    print(f"  test   {int(n * cfg.splits.test):6d}  ({cfg.splits.test*100:.0f}%)")

    if args.check_revisions:
        print()
        print("Source revisions (requires network):")
        root = Path(args.root)
        _print_revisions(cfg, root)

    return 0


def _print_revisions(cfg, root: Path) -> None:
    from .budget import BudgetManager
    from .state import ConstructionState

    budget = BudgetManager(cfg.storage.max_bytes, cfg.storage.working_reserve_bytes, root)
    state = ConstructionState(root / ".build" / "state.db")

    if cfg.sources.gameir.enabled:
        try:
            from .sources.gameir import GameIRSource
            src = GameIRSource(cfg.sources.gameir, budget, state, root)
            rev = src.get_source_revision()
            print(f"  gameir:      {rev}")
        except Exception as e:
            print(f"  gameir:      ERROR ({e})")

    if cfg.sources.openimages.enabled:
        try:
            from .sources.openimages import OpenImagesSource
            src = OpenImagesSource(cfg.sources.openimages, budget, state, root)
            rev = src.get_source_revision()
            print(f"  openimages:  {rev}")
        except Exception as e:
            print(f"  openimages:  ERROR ({e})")

    if cfg.sources.pd12m.enabled:
        try:
            from .sources.pd12m import PD12MSource
            src = PD12MSource(cfg.sources.pd12m, budget, state, root)
            rev = src.get_source_revision()
            print(f"  pd12m:       {rev}")
        except Exception as e:
            print(f"  pd12m:       ERROR ({e})")


def cmd_build(args: argparse.Namespace) -> int:
    """Acquire samples from configured sources.

    Resume policy:
      VALIDATED samples are never re-downloaded.
      DOWNLOADING samples (from a crashed prior run) are reset to PENDING.
      FAILED samples are skipped; to retry failed samples, delete the state DB
      or use a future --retry-failed flag.
    """
    import hashlib
    from .config import load_config
    from .budget import BudgetExceeded, BudgetManager
    from .state import ConstructionState, Status
    from .sampling import deterministic_sample, allocate_quotas
    from .validation import validate_image, compute_sha256

    cfg = load_config(args.config)
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)

    max_bytes = args.max_storage_gb * 1_000_000_000 if args.max_storage_gb else cfg.storage.max_bytes
    budget = BudgetManager(max_bytes, cfg.storage.working_reserve_bytes, root)
    state = ConstructionState(root / ".build" / "state.db")

    # Recover stale DOWNLOADING states from any previous crashed run.
    n_recovered = state.recover_stale_downloading()
    if n_recovered:
        print(f"Recovered {n_recovered} stale download(s) to PENDING.")

    source_filter = {s.strip() for s in args.sources.split(",")} if args.sources else None

    enabled_sources: list[str] = []
    if cfg.sources.gameir.enabled and (source_filter is None or "gameir" in source_filter):
        enabled_sources.append("gameir")
    if cfg.sources.openimages.enabled and (source_filter is None or "openimages" in source_filter):
        enabled_sources.append("openimages")
    if cfg.sources.pd12m.enabled and (source_filter is None or "pd12m" in source_filter):
        enabled_sources.append("pd12m")

    all_ratios = {}
    if "gameir" in enabled_sources:
        all_ratios["gameir"] = cfg.sources.gameir.ratio
    if "openimages" in enabled_sources:
        all_ratios["openimages"] = cfg.sources.openimages.ratio
    if "pd12m" in enabled_sources:
        all_ratios["pd12m"] = cfg.sources.pd12m.ratio

    quotas = allocate_quotas(cfg.dataset.target_samples, all_ratios)

    state.log_event("BUILD_START", f"sources={enabled_sources} quotas={quotas}")
    print(f"Building dataset: {cfg.dataset.name}  root={root}")
    print(f"Target quotas: {quotas}")

    source_adapters = _build_source_adapters(cfg, budget, state, root)

    # Track per-source outcome for final status reporting.
    # Keys: src_name  Values: "met" | "partial" | "metadata_error" | "empty" | "storage"
    source_outcomes: dict[str, str] = {}

    for src_name in enabled_sources:
        quota = quotas.get(src_name, 0)
        if quota == 0:
            source_outcomes[src_name] = "met"
            continue
        adapter = source_adapters.get(src_name)
        if adapter is None:
            log.warning("No adapter for source %s", src_name)
            source_outcomes[src_name] = "metadata_error"
            continue

        # Count already validated (from a prior run — quota counts validated, not attempted).
        already_validated = state.count_by_status(src_name, Status.VALIDATED)
        quota_remaining = quota - already_validated
        if quota_remaining <= 0:
            print(f"\n  {src_name}: quota already met ({already_validated}/{quota}), skipping.")
            source_outcomes[src_name] = "met"
            continue

        dest_subdir = root / "images" / src_name
        dest_subdir.mkdir(parents=True, exist_ok=True)

        # GameIR uses archive-based acquisition rather than per-sample downloads.
        if src_name == "gameir":
            print(f"\n--- {src_name}: archive-based acquisition ---")
            try:
                stats = adapter.acquire_shards(
                    quota=quota,
                    dest_dir=dest_subdir,
                    seed=cfg.dataset.seed,
                )
            except Exception as e:
                log.error("GameIR acquire_shards failed: %s", e)
                state.log_event("METADATA_ERROR", f"gameir: {e}")
                print(f"  gameir: acquisition error — {e}")
                source_outcomes["gameir"] = "metadata_error"
                continue

            validated_count = already_validated + stats.validated_samples
            _print_gameir_acquisition_stats(quota, validated_count, stats, budget)

            _empty_reasons = {"no_matching_archive_paths"}
            if validated_count >= quota:
                source_outcomes["gameir"] = "met"
            elif stats.storage_exhausted:
                source_outcomes["gameir"] = "storage"
            elif stats.failure_reason in _empty_reasons:
                source_outcomes["gameir"] = "empty"
            elif stats.failure_reason:
                source_outcomes["gameir"] = "source_failed"
            else:
                source_outcomes["gameir"] = "partial"
            continue

        # Per-sample acquisition for openimages, pd12m, etc.
        print(f"\n--- {src_name}: fetching metadata ---")
        try:
            candidates = adapter.get_metadata()
        except Exception as e:
            log.error("Failed to get metadata for %s: %s", src_name, e)
            state.log_event("METADATA_ERROR", f"{src_name}: {e}")
            print(f"  {src_name}: upstream metadata error — {e}")
            source_outcomes[src_name] = "metadata_error"
            continue

        if not candidates:
            print(f"  {src_name}: no candidates available from upstream.")
            source_outcomes[src_name] = "empty"
            continue

        # Build an extended candidate pool to allow replacement of failures.
        # Quota counts validated samples; we may need more attempts than quota.
        max_attempts = int(quota * cfg.downloads.max_attempts_multiplier)
        n_to_register = min(len(candidates), max_attempts)
        extended = deterministic_sample(candidates, n_to_register, seed=cfg.dataset.seed)
        print(f"  {src_name}: {len(extended)} candidates available ({quota} target, "
              f"{quota_remaining} remaining, {max_attempts} attempt ceiling)")

        # Register candidates as PENDING (idempotent — existing entries are ignored).
        for rec in extended:
            state.add_candidate(rec["sample_id"], src_name, rec)

        # Retrieve PENDING candidates and sort by the same deterministic key.
        pending = state.get_pending(src_name)
        seed_str = str(cfg.dataset.seed)
        pending.sort(
            key=lambda r: hashlib.sha256(f"{seed_str}:{r['sample_id']}".encode()).hexdigest()
        )
        print(f"  {src_name}: {len(pending)} pending samples to process ...")

        validated_count = already_validated
        consecutive_failures = 0
        source_failed = False
        attempts = 0
        rejected_count = 0
        failed_count = 0

        for record in pending:
            if validated_count >= quota:
                break
            if attempts >= max_attempts:
                print(f"  {src_name}: attempt ceiling reached ({attempts}), stopping.")
                break

            # Pre-flight budget check (rough — avoids unnecessary downloads).
            if budget.available() < cfg.downloads.max_file_bytes:
                print(f"  {src_name}: storage budget exhausted.")
                break

            sid = record["sample_id"]
            meta = record.get("metadata") or record
            state.update_status(sid, Status.DOWNLOADING)
            attempts += 1

            try:
                local_path = adapter.download_sample(meta, dest_subdir)
                vr = validate_image(
                    local_path,
                    min_short_edge=cfg.images.minimum_short_edge,
                    allow_animated=cfg.images.allow_animated,
                )
                if not vr.valid:
                    state.update_status(
                        sid, Status.REJECTED,
                        metadata_json=json.dumps({"reject_reason": vr.reason}),
                    )
                    local_path.unlink(missing_ok=True)
                    rejected_count += 1
                    consecutive_failures = 0  # rejection is not a download failure
                    continue
                sha = compute_sha256(local_path)
                state.update_status(
                    sid, Status.VALIDATED,
                    local_path=str(local_path),
                    file_sha256=sha,
                )
                validated_count += 1
                consecutive_failures = 0
                print(f"    OK  [{validated_count}/{quota}]  {sid[:40]}  {vr.width}x{vr.height}")
            except Exception as e:
                log.warning("Failed %s: %s", sid, e)
                state.update_status(
                    sid, Status.FAILED,
                    metadata_json=json.dumps({"error": str(e)}),
                )
                failed_count += 1
                consecutive_failures += 1
                if consecutive_failures >= cfg.downloads.source_failure_threshold:
                    state.log_event(
                        "SOURCE_WIDE_FAILURE",
                        f"{src_name}: {consecutive_failures} consecutive failures",
                    )
                    print(
                        f"\n  {src_name}: {consecutive_failures} consecutive failures — "
                        "source endpoint appears unavailable, stopping."
                    )
                    source_failed = True
                    break

        _print_source_progress(
            src_name, quota, validated_count, attempts,
            rejected_count, failed_count, budget,
            source_failed=source_failed,
        )

        if validated_count >= quota:
            source_outcomes[src_name] = "met"
        elif source_failed:
            source_outcomes[src_name] = "source_failed"
        elif budget.available() < cfg.downloads.max_file_bytes:
            source_outcomes[src_name] = "storage"
        else:
            source_outcomes[src_name] = "partial"

    summary = state.summary()
    state.log_event("BUILD_END", json.dumps(summary))

    # Determine overall build status.
    failure_outcomes = {"metadata_error", "source_failed", "storage", "partial", "empty"}
    failed_sources = {s: o for s, o in source_outcomes.items() if o in failure_outcomes}
    error_sources = {s: o for s, o in source_outcomes.items()
                     if o in {"metadata_error", "source_failed"}}

    if not failed_sources:
        print("\nBuild complete.")
        exit_code = 0
    elif error_sources:
        print(f"\nBuild incomplete — upstream errors in: {', '.join(sorted(error_sources))}")
        exit_code = 1
    else:
        print(f"\nBuild partial — quotas unmet for: {', '.join(sorted(failed_sources))}")
        exit_code = 1

    _print_build_status(source_outcomes, quotas)
    _print_summary(summary)
    return exit_code


def cmd_status(args: argparse.Namespace) -> int:
    """Show construction state summary."""
    root = Path(args.root)
    db_path = root / ".build" / "state.db"
    if not db_path.exists():
        print(f"No construction state found at {db_path}")
        return 1
    from .state import ConstructionState
    state = ConstructionState(db_path)
    summary = state.summary()
    _print_summary(summary)
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Re-validate all committed (VALIDATED) samples."""
    from .config import load_config
    from .state import ConstructionState, Status
    from .validation import validate_image, compute_sha256

    cfg = load_config(args.config)
    root = Path(args.root)
    state = ConstructionState(root / ".build" / "state.db")

    records = state.get_all_validated()
    print(f"Re-validating {len(records)} validated samples ...")
    n_ok = n_fail = 0
    for rec in records:
        local_path = rec.get("local_path")
        if not local_path or not Path(local_path).exists():
            state.update_status(rec["sample_id"], Status.FAILED,
                                metadata_json=json.dumps({"error": "file missing"}))
            n_fail += 1
            continue
        vr = validate_image(
            local_path,
            min_short_edge=cfg.images.minimum_short_edge,
            allow_animated=cfg.images.allow_animated,
        )
        if not vr.valid:
            state.update_status(rec["sample_id"], Status.REJECTED,
                                metadata_json=json.dumps({"reject_reason": vr.reason}))
            n_fail += 1
        else:
            sha = compute_sha256(local_path)
            if rec.get("file_sha256") and rec["file_sha256"] != sha:
                state.update_status(rec["sample_id"], Status.FAILED,
                                    metadata_json=json.dumps({"error": "sha256 changed"}))
                n_fail += 1
            else:
                n_ok += 1

    print(f"Re-validation complete: {n_ok} OK, {n_fail} failed/rejected.")
    return 0 if n_fail == 0 else 1


def cmd_freeze(args: argparse.Namespace) -> int:
    """Export a Parquet manifest from the current build state."""
    from .config import load_config
    from .state import ConstructionState
    from .manifest import SampleRecord, save_manifest, compute_fingerprint, generate_dataset_info
    from .splitting import assign_splits

    cfg = load_config(args.config)
    root = Path(args.root)
    state = ConstructionState(root / ".build" / "state.db")

    records = state.get_all_validated()
    if not records:
        print("No validated samples to freeze.")
        return 1

    version = args.version or cfg.dataset.version
    out_path = Path(args.output) if args.output else root / f"manifest_{version}.parquet"

    # Convert state records to SampleRecord list
    sample_records: list[SampleRecord] = []
    for rec in records:
        meta = rec.get("metadata") or {}
        sr = SampleRecord(
            sample_id=rec["sample_id"],
            source=rec["source"],
            source_revision=meta.get("source_revision"),
            source_sample_id=meta.get("source_sample_id") or meta.get("repo_path"),
            source_split=meta.get("source_split"),
            source_locator=meta.get("source_locator"),
            local_relative_path=_make_relative(rec.get("local_path"), root),
            file_size_bytes=_file_size(rec.get("local_path")),
            file_sha256=rec.get("file_sha256"),
            decoded_pixel_hash=meta.get("decoded_pixel_hash"),
            width=meta.get("width"),
            height=meta.get("height"),
            image_format=meta.get("image_format"),
            license_id=meta.get("license_id"),
            license_url=meta.get("license_url"),
            author=meta.get("author"),
            attribution=meta.get("attribution"),
            license_metadata_status=meta.get("license_metadata_status"),
            group_id=meta.get("group_id"),
            scene_id=meta.get("scene_id"),
            sequence_id=meta.get("sequence_id"),
            frame_id=meta.get("frame_id"),
            split=rec.get("split"),
            normalization_id=None,
            degradation_tracks=None,
            training_overlap_status="none",
            validation_status="ok",
        )
        sample_records.append(sr)

    # Assign splits if not already set
    needs_split = [r for r in sample_records if not r.split]
    if needs_split:
        split_dicts = [{"sample_id": r.sample_id, "group_id": r.group_id,
                        "scene_id": r.scene_id, "sequence_id": r.sequence_id,
                        "source_split": r.source_split}
                       for r in needs_split]
        assigned = assign_splits(
            split_dicts,
            training_frac=cfg.splits.training,
            val_frac=cfg.splits.validation,
            test_frac=cfg.splits.test,
            seed=cfg.dataset.seed,
            respect_official=True,
        )
        split_map = {d["sample_id"]: d["split"] for d in assigned}
        sample_records = [
            SampleRecord(**{**r.__dict__, "split": split_map.get(r.sample_id, r.split)})
            if not r.split else r
            for r in sample_records
        ]

    save_manifest(sample_records, out_path)
    fp = compute_fingerprint(sample_records)
    print(f"Frozen manifest: {out_path}")
    print(f"Records: {len(sample_records)}")
    print(f"Fingerprint: {fp}")

    # Write dataset_info.json alongside
    info = generate_dataset_info(sample_records, cfg, {}, {})
    info_path = out_path.with_name(out_path.stem + "_info.json")
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Info: {info_path}")
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    """Re-acquire images listed in a frozen Parquet manifest."""
    from .config import load_config
    from .manifest import load_manifest
    from .budget import BudgetManager
    from .state import ConstructionState, Status

    cfg = load_config(args.config)
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)

    manifest_path = Path(args.manifest)
    records = load_manifest(manifest_path)
    print(f"Restoring {len(records)} records from {manifest_path} ...")

    budget = BudgetManager(cfg.storage.max_bytes, cfg.storage.working_reserve_bytes, root)
    state = ConstructionState(root / ".build" / "state.db")

    source_adapters = _build_source_adapters(cfg, budget, state, root)

    for rec in records:
        dest_subdir = root / "images" / rec.source
        dest_subdir.mkdir(parents=True, exist_ok=True)
        adapter = source_adapters.get(rec.source)
        if adapter is None:
            log.warning("No adapter for source %s", rec.source)
            continue

        # Build a minimal metadata dict the adapter understands
        meta = {
            "sample_id": rec.sample_id,
            "source_sample_id": rec.source_sample_id,
            "source_locator": rec.source_locator,
            "repo_path": rec.source_sample_id,
            "repo_id": getattr(getattr(cfg.sources, rec.source, None), "repository", ""),
        }
        try:
            local_path = adapter.download_sample(meta, dest_subdir)
            if rec.file_sha256:
                from .validation import compute_sha256
                actual = compute_sha256(local_path)
                if actual != rec.file_sha256:
                    print(f"  CHECKSUM MISMATCH: {rec.sample_id}")
            print(f"  OK  {rec.sample_id[:50]}")
        except Exception as e:
            print(f"  FAIL  {rec.sample_id[:50]}: {e}")

    return 0


def cmd_import(args: argparse.Namespace) -> int:
    """Import local image directories into a Phase 9.5 manifest."""
    import json as _json
    from .local_importer import import_local_dataset
    from .manifest import save_manifest, compute_fingerprint
    from .phase10_reports import write_phase10_reports

    gameir_hr = Path(args.gameir_hr)
    gameir_lr = Path(args.gameir_lr)
    openimages = Path(args.openimages)
    pd12m = Path(args.pd12m)
    output_dir = Path(args.output)
    dataset_root = Path(args.dataset_root) if args.dataset_root else Path.cwd()
    output_dir.mkdir(parents=True, exist_ok=True)

    records, stats = import_local_dataset(
        gameir_hr_dir=gameir_hr,
        gameir_lr_dir=gameir_lr,
        openimages_dir=openimages,
        pd12m_dir=pd12m,
        output_dir=output_dir,
        dataset_root=dataset_root,
        seed=args.seed,
        min_short_edge_natural=args.min_short_edge,
        workers=args.workers,
        enable_phash=not args.skip_phash,
    )

    # Save manifest
    manifest_path = output_dir / "manifest.parquet"
    save_manifest(records, manifest_path)
    fp = compute_fingerprint(records)
    print(f"\nManifest saved: {manifest_path}")
    print(f"Records: {len(records)}")
    print(f"Fingerprint: {fp}")

    # Write all reports
    write_phase10_reports(
        records=records,
        stats=stats,
        output_dir=output_dir,
        version=args.version,
        seed=args.seed,
        fingerprint=fp,
        dataset_root=dataset_root,
    )

    print(f"\nPhase 10 dataset import complete.")
    print(f"Output: {output_dir}")
    return 0


def cmd_cleanup(args: argparse.Namespace) -> int:
    """Remove temporary files from the dataset workspace."""
    root = Path(args.root)
    if not root.exists():
        print(f"Root does not exist: {root}")
        return 0

    import glob as glob_mod
    patterns = ["**/*.part"]
    if not args.temporary_only:
        patterns += ["**/__pycache__/"]

    removed = 0
    for pattern in patterns:
        for match in root.glob(pattern):
            if match.is_file():
                if args.dry_run:
                    print(f"  would remove: {match}")
                else:
                    match.unlink(missing_ok=True)
                    removed += 1

    if args.dry_run:
        print("(dry run — no files removed)")
    else:
        print(f"Removed {removed} temporary file(s).")
    return 0


# ------------------------------------------------------------------ helpers

def _build_source_adapters(cfg, budget, state, root: Path) -> dict:
    adapters: dict = {}
    if cfg.sources.gameir.enabled:
        try:
            from .sources.gameir import GameIRSource
            adapters["gameir"] = GameIRSource(cfg.sources.gameir, budget, state, root)
        except ImportError as e:
            log.warning("GameIR adapter unavailable: %s", e)
    if cfg.sources.openimages.enabled:
        try:
            from .sources.openimages import OpenImagesSource
            adapters["openimages"] = OpenImagesSource(cfg.sources.openimages, budget, state, root)
        except ImportError as e:
            log.warning("Open Images adapter unavailable: %s", e)
    if cfg.sources.pd12m.enabled:
        try:
            from .sources.pd12m import PD12MSource
            adapters["pd12m"] = PD12MSource(cfg.sources.pd12m, budget, state, root)
        except ImportError as e:
            log.warning("PD12M adapter unavailable: %s", e)
    return adapters


def _print_gameir_acquisition_stats(quota, validated_count, stats, budget) -> None:
    used_gb = budget.current_usage() / 1e9
    avail_gb = budget.available() / 1e9
    status = "COMPLETE" if validated_count >= quota else "INCOMPLETE"
    if stats.storage_exhausted:
        status = "STORAGE_EXHAUSTED"
    elif stats.failure_reason == "no_matching_archive_paths":
        status = "NO_ARCHIVES"
    print(
        f"\n  [gameir] {status}\n"
        f"    target={quota}  validated={validated_count}\n"
        f"    archives_inspected={stats.archives_inspected}\n"
        f"    complete_native_pairs={stats.complete_native_pairs}\n"
        f"    eligible_pairs={stats.eligible_pairs}\n"
        f"    validated_this_run={stats.validated_samples}  rejected={stats.rejected_pairs}\n"
        f"    storage used={used_gb:.2f} GB  remaining={avail_gb:.2f} GB"
    )
    if stats.failure_reason:
        print(f"    failure_reason={stats.failure_reason}")


def _print_source_progress(
    src_name: str,
    quota: int,
    validated: int,
    attempted: int,
    rejected: int,
    failed: int,
    budget,
    *,
    source_failed: bool = False,
) -> None:
    used_gb = budget.current_usage() / 1e9
    avail_gb = budget.available() / 1e9
    status = "SOURCE_FAILED" if source_failed else ("COMPLETE" if validated >= quota else "INCOMPLETE")
    print(
        f"\n  [{src_name}] {status}\n"
        f"    target={quota}  validated={validated}  attempted={attempted}\n"
        f"    rejected={rejected}  failed={failed}\n"
        f"    storage used={used_gb:.2f} GB  remaining={avail_gb:.2f} GB"
    )


def _print_build_status(outcomes: dict[str, str], quotas: dict[str, int]) -> None:
    print("\nPer-source construction status:")
    for src in sorted(outcomes):
        quota = quotas.get(src, 0)
        outcome = outcomes[src]
        print(f"  {src:12s}  quota={quota:6d}  status={outcome}")


def _print_summary(summary: dict) -> None:
    if not summary:
        print("(no data)")
        return
    for src, counts in sorted(summary.items()):
        total = sum(counts.values())
        parts = "  ".join(f"{st}={n}" for st, n in sorted(counts.items()))
        print(f"  {src:12s}  total={total:6d}  {parts}")


def _make_relative(path_str: str | None, root: Path) -> str | None:
    if not path_str:
        return None
    try:
        return Path(path_str).relative_to(root).as_posix()
    except ValueError:
        return path_str


def _file_size(path_str: str | None) -> int | None:
    if not path_str:
        return None
    try:
        return Path(path_str).stat().st_size
    except OSError:
        return None


# ------------------------------------------------------------------ argument parser

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m tools.dataset",
        description="Phase 9.5 reproducible dataset preparation pipeline.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # --- plan
    sp = sub.add_parser("plan", help="Show estimated storage and target counts (no downloads).")
    sp.add_argument("--config", required=True, help="Path to dataset YAML config.")
    sp.add_argument("--root", default="RAISR-Dataset", help="Dataset workspace root.")
    sp.add_argument("--check-revisions", action="store_true",
                    help="Fetch upstream revision identifiers (requires network).")
    sp.set_defaults(func=cmd_plan)

    # --- build
    sp = sub.add_parser("build", help="Acquire samples from configured sources.")
    sp.add_argument("--config", required=True)
    sp.add_argument("--root", default="RAISR-Dataset")
    sp.add_argument("--sources", default=None,
                    help="Comma-separated list of sources to build (default: all enabled).")
    sp.add_argument("--resume", action="store_true", help="Resume from existing state.")
    sp.add_argument("--max-storage-gb", type=float, default=None,
                    help="Override max storage in GB.")
    sp.set_defaults(func=cmd_build)

    # --- status
    sp = sub.add_parser("status", help="Show construction state summary.")
    sp.add_argument("--root", default="RAISR-Dataset")
    sp.set_defaults(func=cmd_status)

    # --- validate
    sp = sub.add_parser("validate", help="Re-validate all committed samples.")
    sp.add_argument("--config", required=True)
    sp.add_argument("--root", default="RAISR-Dataset")
    sp.set_defaults(func=cmd_validate)

    # --- freeze
    sp = sub.add_parser("freeze", help="Export Parquet manifest.")
    sp.add_argument("--config", required=True)
    sp.add_argument("--root", default="RAISR-Dataset")
    sp.add_argument("--version", default=None, help="Override version string.")
    sp.add_argument("--output", default=None, help="Output .parquet path.")
    sp.set_defaults(func=cmd_freeze)

    # --- restore
    sp = sub.add_parser("restore", help="Re-acquire images from a frozen manifest.")
    sp.add_argument("--config", required=True)
    sp.add_argument("--manifest", required=True, help="Path to frozen .parquet manifest.")
    sp.add_argument("--root", default="RAISR-Dataset")
    sp.set_defaults(func=cmd_restore)

    # --- cleanup
    sp = sub.add_parser("cleanup", help="Remove temporary files.")
    sp.add_argument("--root", default="RAISR-Dataset")
    sp.add_argument("--temporary-only", action="store_true",
                    help="Remove only .part files (not caches).")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_cleanup)

    # --- import
    sp = sub.add_parser(
        "import",
        help="Import local image directories (Phase 10, no network required).",
    )
    sp.add_argument("--gameir-hr", required=True, help="Path to datasets/gameir/hr")
    sp.add_argument("--gameir-lr", required=True, help="Path to datasets/gameir/lr")
    sp.add_argument("--openimages", required=True, help="Path to datasets/openimages")
    sp.add_argument("--pd12m", required=True, help="Path to datasets/pd12m")
    sp.add_argument("--output", required=True, help="Output directory for manifest and reports")
    sp.add_argument("--dataset-root", default=None,
                    help="Root path for relative paths (default: cwd)")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--min-short-edge", type=int, default=256,
                    help="Minimum short edge for natural images (default: 256)")
    sp.add_argument("--workers", type=int, default=4)
    sp.add_argument("--version", default="v1.0")
    sp.add_argument("--skip-phash", action="store_true",
                    help="Skip perceptual hash computation (faster but no near-dup detection)")
    sp.set_defaults(func=cmd_import)

    return p


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    p = build_parser()
    args = p.parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        log.debug("", exc_info=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
