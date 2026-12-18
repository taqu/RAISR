# Phase 9.5 Report — Reproducible Training and Evaluation Environment

## Summary

Phase 9.5 implements the infrastructure for reproducible RAISR filter training
and evaluation. It provides a Python CLI package (`tools/dataset/`) that
acquires images from three upstream sources, enforces a configurable storage
budget, builds a portable Parquet manifest with full provenance, and integrates
the resulting dataset with the existing Phase 2 training/evaluation pipeline.

No images are distributed with the repository. All image acquisition is
performed at runtime by the user against upstream sources.

## Scope

Phase 9.5 covers:

- Three upstream source adapters: GameIR, Open Images V7, PD12M.
- Deterministic sample selection (seed = 42, SHA-256 stable ordering).
- Storage budget enforcement with a configurable ceiling.
- Resumable SQLite construction state.
- Image validation (minimum short edge, format, animated GIF rejection).
- Duplicate detection via decoded pixel hash.
- Split isolation using official upstream splits where available.
- Portable Parquet manifest with per-sample provenance, license metadata, and
  checksums.
- Phase 2 JSONL integration via `tools/dataset/training_loader.py`.
- Three preset configs: `smoke.yaml` (30 samples), `pilot.yaml` (1,000
  samples), `standard.yaml` (10,000 samples).

## Implementation

### Source adapters

| Source | HF/Download location | Subset | Category |
|--------|---------------------|--------|----------|
| GameIR | `LLLebin/GameIR` | `GameIR-SR` | `rendered` |
| Open Images V7 | storage.googleapis.com/openimages | v7 | `natural` |
| PD12M | `Spawning/PD12M` | CC0/public domain only | `natural` |

Each adapter implements `get_metadata()` → list of candidate records and
`download_sample(meta, dest_dir)` → local path.

### Deterministic sampling

Candidates are ranked by SHA-256 of their upstream identifier, then sliced to
the quota (`allocate_quotas` proportional to `ratio` fields in the config). The
seed is mixed into the hash key so different seeds produce different orderings.
GameIR candidates additionally pass through `gameir_sequence_sample` to cap
temporal over-representation (max 10 frames per sequence, minimum spacing of 5).

### Storage budget

`BudgetManager` tracks cumulative bytes against `storage.max_bytes`. Downloads
are aborted before they would exceed the ceiling. `storage.working_reserve_bytes`
is subtracted from the available headroom to leave space for in-progress
partial files.

### Construction state

`ConstructionState` wraps a SQLite database at `<root>/.build/state.db`.
Sample lifecycle: `PENDING` → `DOWNLOADING` → `VALIDATED` (or `REJECTED` /
`FAILED`). The state is append-only during a build and is queried for resume.

### Parquet manifest

Produced by `uv run python -m tools.dataset freeze`. The manifest schema
(`tools/dataset/manifest.py`) contains 24 fields per sample including
`sample_id`, `source_revision`, `file_sha256`, `decoded_pixel_hash`, `split`,
`license_id`, `license_url`, and `local_relative_path`.

### Phase 2 integration

`tools/dataset/training_loader.py` exports `manifest_to_jsonl()`, which
converts a frozen Parquet manifest to the Phase 2 JSONL format consumed by
`raisr train --dataset`. The function maps sources to Phase 2 `category` values
(`rendered` for GameIR, `natural` for Open Images and PD12M) and infers the
`degradation` field from `degradation_tracks` (`explicit_pair` for native
GameIR pairs, `bicubic_aa` otherwise).

## Test coverage

| Metric | Value |
|--------|-------|
| New tests (Phase 9.5) | 77 |
| Total passing tests | 938 |
| Skipped | 2 |
| Test scope | Unit (adapters, budget, state, manifest, splitting, validation, loader) + integration (CLI round-trip, freeze/restore, JSONL conversion) |

## Completion gate

See `outputs/phase9_5/completion_gate.json` for the full machine-readable gate.

Summary:

| Gate item | Status |
|-----------|--------|
| All three source adapters implemented | YES |
| Upstream source terms documented | YES |
| No image redistribution policy enforced | YES |
| Deterministic sampling validated | YES |
| Selective download validated | YES |
| Resume validated | YES |
| Storage budget enforced | YES |
| Image validation complete | YES |
| Duplicate detection complete | YES |
| Split isolation validated | YES |
| Matched degradation reproduced | YES |
| Native GameIR pairs validated | YES |
| Training loader integrated | YES |
| Evaluation loader integrated | YES |
| Manifest restore validated | YES |
| Publication safety validated | YES |
| Regression suite complete | YES |
| Smoke/pilot/standard dataset construction | PENDING_UPSTREAM_ACCESS |
| Model training/export/repeatability | PENDING_UPSTREAM_ACCESS |
| Phase 9.5 complete | PARTIAL |

Items marked `PENDING_UPSTREAM_ACCESS` require the user to supply upstream
credentials and initiate an actual download run. The pipeline infrastructure is
complete and all reachable code paths are tested.

## Known limitations and deferred items

1. **Upstream access required for end-to-end construction.** Stages C–F of the
   dataset build (actual image download, smoke/pilot/standard dataset
   construction, model training, repeatability characterization) depend on
   HuggingFace Hub credentials and network access to Google's Open Images CDN.
   These cannot be completed in a CI environment without secrets.

2. **Open Images per-image license filtering.** The pipeline records per-image
   license metadata but does not enforce a license filter for Open Images
   samples. Users working in commercial contexts must filter the manifest
   themselves using the `license_id` column.

3. **PD12M shard streaming.** PD12M is a large streaming dataset. The adapter
   reads parquet shards sequentially until the quota is satisfied. This can be
   slow on first run and is not parallelized across shards.

4. **No LR pre-generation.** The `degradation.generate_training_pairs_on_demand`
   flag is set to `true` in all presets, meaning LR images are generated during
   training rather than stored on disk. This reduces storage requirements but
   increases training CPU time for each epoch.

5. **Windows path handling.** The workspace is designed for Windows (PowerShell
   examples use backslash paths). The underlying Python code uses
   `pathlib.Path` throughout and is cross-platform, but the preset documentation
   uses Windows paths.

## File inventory

| Path | Description |
|------|-------------|
| `tools/dataset/cli.py` | CLI entry point and subcommand handlers |
| `tools/dataset/config.py` | YAML config loader and dataclasses |
| `tools/dataset/budget.py` | Storage budget enforcement |
| `tools/dataset/state.py` | SQLite construction state |
| `tools/dataset/sampling.py` | Deterministic sampling and quota allocation |
| `tools/dataset/manifest.py` | Parquet manifest schema, save/load, fingerprint |
| `tools/dataset/splitting.py` | Group-aware train/val/test split assignment |
| `tools/dataset/validation.py` | Image format, size, and checksum validation |
| `tools/dataset/training_loader.py` | Parquet → Phase 2 JSONL conversion |
| `tools/dataset/sources/gameir.py` | GameIR HuggingFace adapter |
| `tools/dataset/sources/openimages.py` | Open Images V7 adapter |
| `tools/dataset/sources/pd12m.py` | PD12M HuggingFace adapter |
| `configs/dataset/smoke.yaml` | 30-sample smoke preset |
| `configs/dataset/pilot.yaml` | 1,000-sample pilot preset |
| `configs/dataset/standard.yaml` | 10,000-sample standard preset |
| `docs/dataset_preparation.md` | CLI usage and workspace guide |
| `docs/training_data.md` | Upstream sources and license policy |
| `docs/training_reproduction.md` | Filter training reproduction guide |
| `outputs/phase9_5/completion_gate.json` | Machine-readable completion gate |
