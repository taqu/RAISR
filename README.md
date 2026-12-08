# RAISR — Phase 0: CPU reference implementation

Rapid and Accurate Image Super-Resolution (Romano, Isidoro, Milanfar, [arXiv:1606.01299](https://arxiv.org/abs/1606.01299)),
fixed 2x upscaling, **HR-domain** 11x11 filters, in Python/NumPy. Goal: an *algorithmically correct, testable*
numerical reference for later phases (LR-domain polyphase filtering, HLSL, quantization). Speed is secondary.

## Status

Phase 0 implementation is complete and validated on **synthetic** data only. No natural-image dataset
(DIV2K, ...) was available, so the final quality baseline has **not** been frozen — see
[`docs/phase0_report.md`](docs/phase0_report.md) for what was and was not executed.

Implemented: degradation, explicit bilinear/bicubic, BT.601 YCbCr, gradients, structure tensor (analytic
eigen-analysis), 24x3x3 hash + 4 pixel types (864 filters), streaming normal-equation accumulation with atomic
checkpoints/resume, three solvers (reference / Tikhonov / DC-constrained) with deterministic sparse-bucket
fallback, NPZ model format, scalar + vectorized inference, Census blending (structure / Hamming), optional
back projection, metrics, evaluation artifacts, debug intermediates, CPU benchmark, golden data, 67 tests.

## Setup

```bash
uv sync                 # Python >= 3.11; numpy, scipy, pillow, scikit-image, pytest (dev)
uv run pytest           # unit + integration (no downloads needed)
```

## Workflow

```bash
# 1. synthetic HR images (deterministic)
uv run python tools/generate_synthetic.py --output datasets/synthetic --seed 42 --size 96 96 --extra-sizes --scenes 24

# 2. prepare: writes float32 LR arrays + manifest.json (image-level split; --split auto = seeded train/val/test)
uv run raisr prepare --input datasets/synthetic --output datasets/prepared/canon --config configs/original_x2.toml --split auto
#    your own data: --input <HR dir> [--lr-input <LR dir>]  (paired mode, HR must be exactly 2x LR)

# 3. train (resumable)
uv run raisr train --dataset datasets/prepared/canon --config configs/original_x2.toml \
    --checkpoint outputs/ckpt.npz --resume --output models/raisr_original_x2.npz --verbose

# 4. inference
uv run raisr upscale --input in.png --model models/raisr_original_x2.npz --output outputs/out.png \
    --blend none|structure|hamming --backend vectorized|scalar --back-projection-iterations 0 \
    --tile-size 32 --save-intermediates

# 5. evaluation (summary.json, metrics.csv, report.md, images/, comparisons/, error_maps/)
uv run raisr evaluate --dataset datasets/prepared/canon --model models/raisr_original_x2.npz \
    --methods bilinear,bicubic,raisr,raisr-structure,raisr-hamming,raisr-bp --output outputs/evaluation

# 6. inspection / benchmark / golden data
uv run raisr inspect --model models/raisr_original_x2.npz --visualize outputs/filterbank
uv run python benchmarks/benchmark_cpu.py --iterations 3 --output outputs/benchmark.json
uv run python tools/make_golden.py --force      # deliberate golden update only
```

Configs: `configs/original_x2.toml` (canonical), `configs/smoke_test.toml` (5x5, 8x2x2 bins),
`configs/exp_e3_tikhonov.toml`, `configs/exp_e4_dc.toml`. Every command has `--help`; invalid input gives
`error: ...` on stderr and exit code 2.

## Documentation

[architecture](docs/architecture.md) · [algorithm](docs/algorithm.md) (paper vs. decisions) ·
[coordinates](docs/coordinate_conventions.md) · [model format](docs/model_format.md) ·
[training](docs/training.md) · [evaluation](docs/evaluation.md) · [Phase 0 report](docs/phase0_report.md)

## Known limitations

* Thresholds, Gaussian sigma, Census mappings and back-projection operators are not specified by the paper;
  they are documented decisions, not verified reproductions.
* Only synthetic training/evaluation was run; results are not representative of natural images.
* Unconstrained HR-domain least squares is intrinsically rank-deficient (bilinear-upsampled patches have
  ~36 degrees of freedom for 121 taps); minimum-norm pseudoinverse is used.
* Reproducibility: BLAS reduction order/threading can change results at ~1e-12 relative; bin boundaries are exact.
* The scalar backend is slow (use images up to ~32x32 LR).
* Only scale 2, `filter_domain="hr"`, clamp boundary, BT.601 full-range, float [0,1] SDR.
