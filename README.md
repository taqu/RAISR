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

## Phase 1: LR-domain polyphase RAISR

Exact conversion (`raisr convert-model`), direct LR training (`raisr calibrate`, `raisr train --thresholds`),
`raisr compare-models`, `raisr validate-conversion`, `raisr analyze-support`; configs `configs/polyphase_*.toml`;
benchmark `benchmarks/benchmark_polyphase.py`. Docs: [algorithm](docs/polyphase_algorithm.md) ·
[coordinates](docs/polyphase_coordinates.md) · [model format](docs/polyphase_model_format.md) ·
[training](docs/polyphase_training.md) · [evaluation](docs/polyphase_evaluation.md) · [Phase 1 report](docs/phase1_report.md).
The provisional quality budget for V3 5x5 was **not met** (see the report).

## Phase 2: training pipeline, datasets, quality recovery

Versioned dataset manifests (`raisr prepare --dataset-type`, `raisr validate-dataset`), deterministic parallel streaming
training with checkpoint recovery (`raisr accumulate`, `raisr solve`), streaming calibration (`raisr calibrate --strategy`),
bucket/conditioning analysis, paired-bootstrap `raisr compare-models --bootstrap-iterations`, V4/V5 feature variants and
regularized solvers. Experiments: `experiments/run_experiment_suite.py`, `summarize_results.py`, `paired_claims.py`.
Docs: [audit](docs/phase2_initial_audit.md) · [datasets](docs/dataset_pipeline.md) · [degradation](docs/degradation_models.md) ·
[training](docs/scalable_training.md) · [regularization](docs/filter_regularization.md) · [features](docs/feature_ablation.md) ·
[phase consistency](docs/phase_consistency.md) · [statistics](docs/statistical_evaluation.md) ·
[Phase 3 recommendation](docs/phase3_recommendation.md) · [Phase 2 report](docs/phase2_report.md).
All Phase 2 quality results use a synthetic dataset; production-candidate approval is **blocked** pending natural-image validation.

## Known limitations

* Thresholds, Gaussian sigma, Census mappings and back-projection operators are not specified by the paper;
  they are documented decisions, not verified reproductions.
* Only synthetic training/evaluation was run; results are not representative of natural images.
* Unconstrained HR-domain least squares is intrinsically rank-deficient (bilinear-upsampled patches have
  ~36 degrees of freedom for 121 taps); minimum-norm pseudoinverse is used.
* Reproducibility: BLAS reduction order/threading can change results at ~1e-12 relative; bin boundaries are exact.
* The scalar backend is slow (use images up to ~32x32 LR).
* Only scale 2, `filter_domain="hr"`, clamp boundary, BT.601 full-range, float [0,1] SDR.

## Phase 3: HLSL FP32 reference shader prototype

Windows/D3D12 validation harness, shader config generator, golden fixtures and CPU/GPU comparison tools for the reduced-hash V3 architecture. Prototype only; production approval remains blocked on natural-image validation.
Docs: [initial audit](docs/phase3_initial_audit.md) · [architecture](docs/shader_architecture.md) · [model format](docs/shader_model_format.md) · [integration](docs/shader_integration.md) · [numerical validation](docs/shader_numerical_validation.md) · [Phase 3 report](docs/phase3_report.md).

## Phase 4: RAISR Studio (interim, headless)

`RAISRStudio.exe --headless` runs nearest/bilinear/bicubic/RAISR upscaling, ground-truth evaluation and reproducible GPU benchmarks on top of the reusable `raisr::Upscaler` runtime. **The interactive Win32/ImGui viewer is not implemented yet**, so there are no screenshots. Models are experimental (synthetic-only evidence); production approval remains blocked.
Docs: [initial audit](docs/phase4_initial_audit.md) · [architecture](docs/application_architecture.md) · [usage](docs/application_usage.md) · [GPU benchmarking](docs/gpu_benchmarking.md) · [graphics capture (not validated)](docs/graphics_capture.md) · [Phase 4 report](docs/phase4_report.md).
