# Polyphase training

```
uv run raisr calibrate --dataset D --config configs/polyphase_lr_hash_x2.toml --output outputs/phase1/calibration/thresholds.json
uv run raisr train     --dataset D --config configs/polyphase_lr_hash_x2.toml --thresholds outputs/phase1/calibration/thresholds.json --output models/m.npz
uv run raisr train     --dataset D --config configs/polyphase_hr_hash_x2.toml --output models/m2.npz     # V2, fixed thresholds
```

**Calibration** (`threshold_mode = "file"`): training split only; quantiles over non-flat pixels (evenly spaced over
the requested bin count); fails loudly on repeated values or too few samples; writes histograms, percentiles, flat
ratio, hash-occupancy CSV; thresholds are frozen into the model metadata (no hidden changes later).
**Samples**: for each LR/HR pair the HR target is deinterleaved into `(H, W, 4)` phase targets aligned with the LR window.
**Accumulation**: bounded-memory batches (`iter_sample_batches`); shared (V3) or per-phase (V2) accumulators.
**Checkpoint** (`--checkpoint`, `--resume`): atomic write; resumes only if filter size, thresholds, feature domain, hash
granularity, coordinate convention, filter domain and dataset fingerprint all match (`PolyCheckpointError` otherwise);
completed image ids prevent duplicates (test: resumed run equals an uninterrupted run).
**Solving/fallback**: see `polyphase_algorithm.md`. Per-filter counts, solver and fallback level are stored in the model.
