# Phase 2 initial audit

Written before Phase 2 code changes (spec §4). Everything here was observed in the repository, not assumed.

## Starting state
- Branch `featrues/phase1`; Phase 0 and Phase 1 work is uncommitted in the working tree. Nothing was committed by Phase 2.
- Phase 1 test suite at start: **182 passed** (`uv run pytest -q`, Windows 11, Python 3.14.9, uv).
- Phase 1 deliverables present: `src/raisr/polyphase/`, `reference/polyphase_scalar.py`, `docs/polyphase_*.md`, `docs/phase1_report.md`,
  models in `models/` (V0 `raisr_original_x2`, V1 `raisr_exact_lr_x2`, V2 `raisr_polyphase_hr_hash`, V3 `raisr_polyphase_lr_hash`, plus 7x7/3x3 variants),
  outputs in `outputs/phase1/`.
- Phase 1 result carried into Phase 2: V3 (5x5, shared hash) **failed** the quality budget (PSNR >= -0.20 dB, SSIM >= -0.005 vs V0). The cause was not established in Phase 1.

## Findings that shape Phase 2
| # | Finding | Consequence |
|---|---------|-------------|
| 1 | No natural-image dataset exists in the repository or on this machine (`datasets/` holds only the procedural synthetic set and Phase 1 prepared sets). | Natural-image stages cannot be run. Production-candidate approval is **BLOCKED**; infrastructure and synthetic experiments proceed. |
| 2 | No CI configuration existed. | `.github/workflows/ci.yml` added (Windows + Linux `uv sync` + `uv run pytest`). Linux is **not verified** locally. |
| 3 | The Phase 1 prepared manifest (`datasets/prepared/canon`) stores absolute paths and a single JSON file. | Phase 2 manifest v2 (JSONL, relative paths, fingerprint independent of location). Legacy directories remain readable. |
| 4 | Phase 1 synthetic pattern families can straddle train/val/test splits. | Phase 2 splitting is group-aware (`source_group`), with leakage detection. Phase 1 numbers therefore carry some family leakage. |
| 5 | Phase 0 trainer only accepted the legacy manifest. | `trainer.train` now reads via `open_dataset` (legacy behaviour unchanged; JSONL also accepted) so V0 can be retrained on the same split. |
| 6 | Phase 1 accumulators were per-image sequential with no weights or worker support. | Rebuilt as a deterministic, chunk-ordered engine (`training/`); checkpoint v3 reads v2. |

## Metric definitions confirmed (from code)
- `luma_border_psnr/ssim`: BT.601 luma, border of 8 HR pixels cropped (reduced for tiny images), PSNR on [0,1] with peak 1.
- `block_boundary_ratio` (Phase 1): mean |d| across 2x2 block boundaries / mean |d| inside blocks, on the **output** image. Phase 2 adds error-based metrics (`quality/phase_metrics.py`) because the output ratio is dominated by image content.
- Phase 1 `phase_periodic_ratio`: energy in the (x, y, xy) period-2 components of the signed error. Phase 2 adds a windowed variant (sign changes between regions cancel in the global one).
- Block-boundary implementation: boundary pairs are (odd, even) columns/rows, i.e. pairs that straddle two LR pixels' 2x2 outputs; inside pairs are (even, odd).

## Platform assumptions
Windows 11, Python 3.14.9, NumPy/SciPy from `uv.lock`, FP64 CPU. Timings are single-machine and not portable. `spawn` multiprocessing (the only start method available on Windows) is used everywhere so Windows and Linux behave alike.
