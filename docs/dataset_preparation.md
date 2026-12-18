# Dataset Preparation

## Overview

Phase 9.5 provides a reproducible dataset preparation pipeline that acquires
images from three upstream sources (GameIR, Open Images V7, PD12M), builds a
portable Parquet manifest, and integrates with the RAISR Phase 2
training/evaluation infrastructure.

Images are **not** distributed with this repository. Users acquire them
directly from upstream. The pipeline is deterministic: given the same config
file and upstream content, every run produces the same sample set (seed = 42,
SHA-256 stable ordering).

## Prerequisites

- **uv** installed (`pip install uv` or see https://docs.astral.sh/uv/)
- Dependencies synced: `uv sync`
- HuggingFace Hub account for GameIR and PD12M (free registration at
  https://huggingface.co)
- Sufficient local storage:
  - smoke: ~1 GB
  - pilot: ~10 GB
  - standard: up to 100 GB

## Quick Start

### Smoke dataset (30 samples, ~1 GB ceiling)

```powershell
uv run python -m tools.dataset build `
    --config configs/dataset/smoke.yaml `
    --root D:\Datasets\RAISR-Smoke
```

### Pilot dataset (1,000 samples, ~10 GB ceiling)

```powershell
uv run python -m tools.dataset build `
    --config configs/dataset/pilot.yaml `
    --root D:\Datasets\RAISR
```

### Standard dataset (10,000 samples, up to 100 GB ceiling)

```powershell
uv run python -m tools.dataset build `
    --config configs/dataset/standard.yaml `
    --root D:\Datasets\RAISR `
    --max-storage-gb 100 `
    --resume
```

## Subcommands

All subcommands share `--root <path>` (workspace root directory) and, where
applicable, `--config <yaml>` (preset config file).

### `plan`

Prints the estimated sample allocation, source quotas, and split plan without
performing any downloads.

```powershell
uv run python -m tools.dataset plan `
    --config configs/dataset/pilot.yaml `
    --root D:\Datasets\RAISR
```

Add `--check-revisions` to also fetch the upstream revision identifiers (HEAD
commit SHA for HuggingFace datasets, metadata version for Open Images). This
requires a network connection.

```powershell
uv run python -m tools.dataset plan `
    --config configs/dataset/pilot.yaml `
    --root D:\Datasets\RAISR `
    --check-revisions
```

### `build`

Downloads and validates samples from all enabled sources in the config.

Key flags:

| Flag | Default | Description |
|------|---------|-------------|
| `--config` | (required) | Path to dataset YAML config |
| `--root` | `RAISR-Dataset` | Workspace root directory |
| `--sources` | all enabled | Comma-separated source filter, e.g. `gameir,pd12m` |
| `--resume` | off | Resume from an existing construction state |
| `--max-storage-gb` | from config | Override `storage.max_bytes` at runtime |

Example — build only the GameIR portion of a pilot run:

```powershell
uv run python -m tools.dataset build `
    --config configs/dataset/pilot.yaml `
    --root D:\Datasets\RAISR `
    --sources gameir
```

### `status`

Displays the per-source, per-status breakdown stored in the SQLite construction
state. Does not require a config file.

```powershell
uv run python -m tools.dataset status --root D:\Datasets\RAISR
```

### `validate`

Re-validates all previously accepted (VALIDATED) samples: checks the file
exists, re-runs image format and minimum-short-edge checks, and optionally
re-computes SHA-256. Samples that fail are downgraded to REJECTED or FAILED.

```powershell
uv run python -m tools.dataset validate `
    --config configs/dataset/pilot.yaml `
    --root D:\Datasets\RAISR
```

Returns exit code 0 if all pass, 1 if any fail.

### `freeze`

Exports a portable Parquet manifest from the current build state and writes a
companion `_info.json` summary alongside it.

```powershell
uv run python -m tools.dataset freeze `
    --config configs/dataset/pilot.yaml `
    --root D:\Datasets\RAISR `
    --version raisr-dataset-v1
```

| Flag | Default | Description |
|------|---------|-------------|
| `--version` | from `dataset.version` in config | Override version string in filename |
| `--output` | `<root>/manifest_<version>.parquet` | Explicit output path |

The frozen manifest is suitable for `restore` and for the Phase 2 training
loader (`tools/dataset/training_loader.py`).

### `restore`

Re-acquires all images listed in a previously frozen Parquet manifest,
verifying SHA-256 checksums after download.

```powershell
uv run python -m tools.dataset restore `
    --config configs/dataset/pilot.yaml `
    --manifest D:\Datasets\RAISR\manifest_raisr-dataset-v1.parquet `
    --root D:\Datasets\RAISR-Restored
```

### `cleanup`

Removes partial download files (`*.part`). Use `--temporary-only` to restrict
removal to `.part` files only (skips `__pycache__`). Use `--dry-run` to
preview without deleting.

```powershell
uv run python -m tools.dataset cleanup `
    --root D:\Datasets\RAISR `
    --temporary-only `
    --dry-run
```

## Workspace layout

After a successful build the workspace root contains:

```
<root>/
  .build/
    state.db              # SQLite construction state (resumable)
  images/
    gameir/               # Downloaded GameIR images
    openimages/           # Downloaded Open Images V7 images
    pd12m/               # Downloaded PD12M images
  manifest_<version>.parquet   # Frozen Parquet manifest (after freeze)
  manifest_<version>_info.json # Companion dataset info (after freeze)
  training/
    raisr_train.jsonl     # Phase 2 training manifest (after conversion)
    models/               # Trained model outputs
```

The `.build/state.db` file tracks every sample through its lifecycle:
`PENDING` → `DOWNLOADING` → `VALIDATED` (or `REJECTED`/`FAILED`).

## Resuming interrupted builds

Pass `--resume` to `build`. The command reads the existing `state.db` and
skips samples that are already `VALIDATED`. Re-attempting failed or rejected
samples requires resetting their state manually or restarting from scratch.

```powershell
uv run python -m tools.dataset build `
    --config configs/dataset/standard.yaml `
    --root D:\Datasets\RAISR `
    --resume
```

Check progress at any time with:

```powershell
uv run python -m tools.dataset status --root D:\Datasets\RAISR
```

## Freezing a manifest

Once all sources report an acceptable number of `VALIDATED` samples, export
the Parquet manifest:

```powershell
uv run python -m tools.dataset freeze `
    --config configs/dataset/standard.yaml `
    --root D:\Datasets\RAISR `
    --version raisr-dataset-v1
```

The command prints:
- Output path
- Record count
- SHA-256 fingerprint of the manifest (stable identifier for the exact sample set)

Store the fingerprint alongside your experiment results to record which dataset
version was used.

## Restoring from a manifest

To reproduce a build on a different machine or after deleting images:

1. Copy the `.parquet` manifest file to the target machine.
2. Run `restore` with the same config and the manifest path:

```powershell
uv run python -m tools.dataset restore `
    --config configs/dataset/standard.yaml `
    --manifest D:\Datasets\RAISR\manifest_raisr-dataset-v1.parquet `
    --root D:\Datasets\RAISR-New
```

The restore command downloads each listed image and verifies its SHA-256
checksum. Any mismatch is reported as `CHECKSUM MISMATCH` in the output.

## Config field reference

The preset YAMLs under `configs/dataset/` expose the following top-level
sections:

| Section | Key fields |
|---------|-----------|
| `dataset` | `name`, `version`, `seed`, `target_samples` |
| `storage` | `max_bytes`, `working_reserve_bytes` |
| `sources.gameir` | `enabled`, `repository`, `ratio`, `subset`, `prefer_mini`, `preserve_official_splits` |
| `sources.openimages` | `enabled`, `version`, `ratio`, `preserve_official_splits` |
| `sources.pd12m` | `enabled`, `repository`, `ratio` |
| `sampling` | `method` (`deterministic_random`), `group_aware` |
| `splits` | `training`, `validation`, `test` |
| `images` | `minimum_short_edge`, `preserve_original_resolution`, `allow_animated` |
| `downloads` | `workers`, `per_host_concurrency`, `retries`, `connection_timeout_s`, `read_timeout_s`, `retry_backoff_s`, `max_file_bytes` |
| `degradation` | `scale`, `primary_track`, `retain_native_gameir_pairs`, `generate_training_pairs_on_demand` |
| `training` | `preserve_existing_thresholds`, `preserve_existing_solver`, `persist_training_patches` |
