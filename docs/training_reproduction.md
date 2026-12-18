# Training Reproduction

## Overview

This document describes how to reproduce RAISR filter training from a Phase 9.5
dataset manifest. The pipeline has two stages:

1. **Convert** the Parquet manifest to a Phase 2 JSONL training manifest using
   `tools/dataset/training_loader.py`.
2. **Train** one or more model families with `raisr train`.

Training is deterministic given the same manifest, the same NumPy/BLAS
installation, and the same config file. See [Repeatability](#repeatability) for
caveats.

## Prerequisites

- A frozen Parquet manifest produced by `uv run python -m tools.dataset freeze`
  (see `docs/dataset_preparation.md`).
- Images present on disk at the paths recorded in the manifest.
- Dependencies synced: `uv sync`.

## Convert manifest to JSONL training format

### Step 1 — Freeze the manifest (if not already done)

```powershell
uv run python -m tools.dataset freeze `
    --config configs/dataset/standard.yaml `
    --root D:\Datasets\RAISR `
    --version raisr-dataset-v1
```

This writes `D:\Datasets\RAISR\manifest_raisr-dataset-v1.parquet`.

### Step 2 — Convert Parquet to JSONL

```powershell
uv run python -c "
from tools.dataset.training_loader import manifest_to_jsonl
n = manifest_to_jsonl(
    parquet_path='D:/Datasets/RAISR/manifest_raisr-dataset-v1.parquet',
    root='D:/Datasets/RAISR',
    output_jsonl='D:/Datasets/RAISR/training/raisr_train.jsonl',
    split='train',
)
print(f'Wrote {n} training records.')
"
```

For the validation split:

```powershell
uv run python -c "
from tools.dataset.training_loader import manifest_to_jsonl
n = manifest_to_jsonl(
    parquet_path='D:/Datasets/RAISR/manifest_raisr-dataset-v1.parquet',
    root='D:/Datasets/RAISR',
    output_jsonl='D:/Datasets/RAISR/training/raisr_val.jsonl',
    split='val',
)
print(f'Wrote {n} validation records.')
"
```

#### `manifest_to_jsonl` signature

```python
manifest_to_jsonl(
    parquet_path: str | Path,
    root: str | Path,
    output_jsonl: str | Path,
    split: str | None = None,      # 'train', 'val', 'test', or None for all
    sources: list[str] | None = None,  # e.g. ['gameir', 'pd12m'] or None for all
    scale: int = 2,                # written to every record
) -> int  # number of records written
```

The function is idempotent: it writes to a `.tmp` file and atomically replaces
the output on success.

Only samples with `local_relative_path` set **and** `validation_status == "ok"`
are included. Records that were registered but never downloaded are silently
skipped.

## Train frozen model families

### J9 (non-adaptive, production default)

J9 uses `configs/polyphase_exact_x2.toml` and trains a polyphase model from
the Phase 2 JSONL manifest:

```powershell
uv run raisr train `
    --dataset D:\Datasets\RAISR\training\raisr_train.jsonl `
    --config configs/polyphase_exact_x2.toml `
    --output D:\Datasets\RAISR\training\models\J9\model.npz `
    --split train `
    --verbose
```

Resume a previously interrupted run:

```powershell
uv run raisr train `
    --dataset D:\Datasets\RAISR\training\raisr_train.jsonl `
    --config configs/polyphase_exact_x2.toml `
    --output D:\Datasets\RAISR\training\models\J9\model.npz `
    --checkpoint D:\Datasets\RAISR\training\models\J9\model.npz `
    --resume `
    --split train
```

### J0 (adaptive, 25-tap dense kernel)

J0 uses the original Phase 0 config:

```powershell
uv run raisr train `
    --dataset D:\Datasets\RAISR\training\raisr_train.jsonl `
    --config configs/original_x2.toml `
    --output D:\Datasets\RAISR\training\models\J0\model.npz `
    --split train `
    --verbose
```

### `raisr train` argument reference

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | (required) | Path to Phase 2 JSONL manifest |
| `--config` | `configs/original_x2.toml` | TOML config (Phase 0 or polyphase) |
| `--output` | (required) | Output model `.npz` path |
| `--split` | `train` | Which split to train on |
| `--checkpoint` | — | Load this model before training (for resume) |
| `--resume` | off | Skip training if `--checkpoint` already exists |
| `--verbose` | off | Log structured progress to stdout |
| `--thresholds` | — | Calibrated thresholds JSON (polyphase LR-feature models only) |
| `--workers` | `1` | Parallel accumulation workers (polyphase only) |
| `--blas-threads` | — | Override BLAS thread count |
| `--memory-budget` | — | Memory budget in MiB |

### Calibrating feature thresholds (polyphase LR-feature models)

Before training a polyphase model that uses LR-domain feature classification,
calibrate the strength and coherence thresholds from the training split:

```powershell
uv run raisr calibrate `
    --dataset D:\Datasets\RAISR\training\raisr_train.jsonl `
    --config configs/polyphase_exact_x2.toml `
    --output D:\Datasets\RAISR\training\thresholds\J9_thresholds.json
```

Then pass `--thresholds` to `raisr train`:

```powershell
uv run raisr train `
    --dataset D:\Datasets\RAISR\training\raisr_train.jsonl `
    --config configs/polyphase_exact_x2.toml `
    --output D:\Datasets\RAISR\training\models\J9\model.npz `
    --thresholds D:\Datasets\RAISR\training\thresholds\J9_thresholds.json `
    --split train
```

## Repeatability

Training repeatability has the following properties:

- **Deterministic sample ordering:** `manifest_to_jsonl` sorts records by
  `sample_id` before writing. Given the same frozen manifest, the JSONL file
  is byte-for-byte identical across runs.

- **Deterministic filter accumulation:** The RAISR filter accumulation is a
  sum of outer products. With IEEE 754 floating-point and a fixed sample order,
  the result is reproducible on the same BLAS implementation and thread count.

- **BLAS sensitivity:** Different BLAS libraries (OpenBLAS, MKL, Apple
  Accelerate) or different values of `--blas-threads` / `OMP_NUM_THREADS` may
  produce numerically different results due to floating-point reassociation.
  Record the BLAS library and thread count alongside your experiment.

- **Phase 9.5 seed:** All three preset configs use `dataset.seed: 42`. Changing
  the seed produces a different (but equally deterministic) sample set.

To characterize repeatability in your environment, train the same model twice
with identical settings and compare filter coefficients using `raisr inspect`.

## Verifying exported models

After training, verify the model loads and reports expected statistics:

```powershell
uv run raisr inspect --model D:\Datasets\RAISR\training\models\J9\model.npz
```

The output includes variant name, filter size, number of occupied buckets, and
fallback usage. For a polyphase model, it also shows LR filter dimensions and
coefficient-energy statistics.

To run a quick evaluation on the test split:

```powershell
uv run raisr evaluate `
    --dataset D:\Datasets\RAISR\training\raisr_val.jsonl `
    --model D:\Datasets\RAISR\training\models\J9\model.npz `
    --methods raisr `
    --output D:\Datasets\RAISR\training\eval\J9 `
    --split val
```
