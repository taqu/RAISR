# Phase 2 — Training Pipeline, Dataset Expansion, and Quality Recovery

## 1. Objective

Expand the RAISR training and evaluation infrastructure, investigate the unresolved image-quality regressions identified in Phase 1, and establish a validated algorithmic baseline for the future HLSL implementation.

Phase 2 must address both dataset scalability and algorithmic quality.

The primary objective is to determine whether direct LR-domain polyphase filtering with shared feature hashing can achieve image quality comparable to the original RAISR implementation while retaining its intended GPU performance advantages.

Do not assume that the current V3 5×5 configuration is suitable for production.

The final outcome of Phase 2 must be an evidence-based recommendation of which algorithm variants should be implemented in HLSL during Phase 3.

## 2. Phase 1 Findings

Treat the following findings from the Phase 1 report as established observations within the limitations of the experiments performed.

### 2.1 Observed Results

- Training used only 120 synthetic images.
- Evaluation used a single random dataset split.
- Confidence intervals were not calculated.
- V1 exact LR-domain conversion preserved the image quality of V0.
- V2 with a 5×5 LR filter outperformed V0 in the reported evaluation.
- V3 with a 5×5 LR filter failed to meet the provisional quality budget.
- Only 420 of the 864 phase-specific filters were solved using their own feature buckets.
- The maximum absolute learned coefficient was approximately 35.
- Learned models exhibited a higher block-boundary ratio than bilinear and bicubic interpolation.
- V3 with a 7×7 filter was not evaluated.
- Larger LR feature windows were not evaluated.
- Tikhonov regularization and DC-constrained solving were not evaluated.
- Only Windows execution was validated.

### 2.2 Unverified Hypotheses

The following are possible explanations for the V3 quality regression, not established conclusions:

- Insufficient training data.
- Sparse feature buckets.
- Poorly calibrated quantization thresholds.
- Loss of spatial information in the LR-domain feature extractor.
- Sharing one feature hash across four output phases.
- Insufficient 5×5 filter support.
- Insufficient 3×3 structure tensor support.
- Poorly conditioned normal equations.
- Excessively large filter coefficients.
- Lack of DC preservation.
- Insufficient consistency between output phases.

Phase 2 must investigate these hypotheses independently wherever practical.

Do not describe an untested hypothesis as the root cause of the quality regression.

## 3. Scope

### 3.1 In Scope

- Large-scale natural-image dataset support.
- Real-rendered LR/HR image pair support.
- Dataset manifests and integrity validation.
- Duplicate and data leakage detection.
- Configurable degradation pipelines.
- Streaming feature calibration.
- Scalable bounded-memory training.
- Parallel training accumulation.
- Checkpoint and resume improvements.
- Filter conditioning analysis.
- Regularized filter training.
- DC-constrained filter training.
- Feature-domain ablation experiments.
- Shared-hash ablation experiments.
- Phase-aware feature extraction experiments.
- Filter support sensitivity analysis.
- Feature window sensitivity analysis.
- Phase consistency evaluation.
- Experimental phase consistency regularization.
- Statistical image-quality evaluation.
- CPU performance and memory analysis.
- GPU implementation cost estimation.
- Model selection for Phase 3.
- Windows and Linux validation.

### 3.2 Out of Scope

Do not implement:

- Production HLSL compute shaders.
- Direct3D 12 integration.
- Vulkan integration.
- FP16 runtime coefficient packing.
- Integer coefficient quantization.
- Wave intrinsics.
- Groupshared memory optimization.
- Approximate trigonometric functions.
- Production filter symmetry compression.
- Temporal reconstruction.
- Motion vector processing.
- Arbitrary upscaling ratios.
- Full HDR support.
- Exhaustive production hash-count optimization.

The comprehensive filter size and hash-count optimization will remain part of Phase 5.

Phase 2 may perform limited hash-count sensitivity experiments when necessary to investigate bucket sparsity.

## 4. Initial Repository Audit

Before implementing new functionality:

1. Review `docs/phase0_report.md`.
2. Review `docs/phase1_report.md`.
3. Review all existing model configurations.
4. Execute the existing Phase 0 and Phase 1 test suites.
5. Inspect the Phase 1 evaluation artifacts.
6. Inspect the trained filter coefficient distributions.
7. Inspect feature bucket occupancy and fallback statistics.
8. Confirm the exact definitions of existing quality metrics.
9. Confirm the current block-boundary ratio implementation.
10. Confirm interpolation and pixel phase conventions.
11. Identify reusable training and evaluation components.
12. Identify platform-specific implementation assumptions.

Preserve the Phase 0 and Phase 1 reference implementations.

Do not silently replace existing algorithms or reinterpret previous evaluation results.

Create:

```text
docs/phase2_initial_audit.md
```

Record all discovered issues, assumptions, and required compatibility changes.

If the Phase 1 models or evaluation artifacts are unavailable, state this explicitly and reproduce the synthetic experiments before drawing new conclusions.

## 5. Technical Environment

Continue using:

- Python 3.11 or later.
- NumPy.
- SciPy.
- Pillow.
- scikit-image.
- pytest.
- uv.

Additional dependencies may include:

- pandas for evaluation tables.
- matplotlib for diagnostic plots.
- psutil for process memory measurements.
- threadpoolctl for controlling BLAS thread pools.

Introduce additional dependencies only when justified.

Do not require PyTorch, TensorFlow, CUDA, or dedicated GPU hardware for training.

The core training pipeline must run on a conventional CPU workstation.

Maintain compatibility with Windows and Linux.

### 5.1 Numerical Precision

| Operation | Precision |
|---|---|
| Input image storage | FP32 |
| Reference feature computation | FP64 |
| Feature calibration statistics | FP64 |
| Normal equation accumulation | FP64 |
| Matrix decomposition | FP64 |
| Filter solving | FP64 |
| Master coefficients | FP64 |
| Runtime reference coefficients | FP32 |
| Reference filtering | FP64 accumulation |
| Evaluation metrics | FP64 |

Do not introduce FP16 arithmetic or coefficient quantization during Phase 2.

## 6. Repository Structure

Extend the existing repository rather than replacing it.

Use the following proposed structure:

```text
RAISR/
├── configs/
│   ├── ...
│   └── phase2/
│       ├── datasets/
│       ├── degradation/
│       ├── calibration/
│       ├── models/
│       ├── experiments/
│       └── smoke_test.toml
├── src/
│   └── raisr/
│       ├── ...
│       ├── datasets/
│       │   ├── manifest.py
│       │   ├── discovery.py
│       │   ├── validation.py
│       │   ├── deduplication.py
│       │   ├── splitting.py
│       │   ├── augmentation.py
│       │   ├── paired.py
│       │   └── sampling.py
│       ├── training/
│       │   ├── calibration.py
│       │   ├── streaming.py
│       │   ├── parallel.py
│       │   ├── accumulator.py
│       │   ├── checkpoint.py
│       │   ├── conditioning.py
│       │   ├── regularization.py
│       │   ├── constraints.py
│       │   └── diagnostics.py
│       ├── polyphase/
│       │   ├── ...
│       │   ├── shared_hr_features.py
│       │   ├── phase_aware_features.py
│       │   └── phase_consistency.py
│       └── evaluation/
│           ├── metrics.py
│           ├── edge_metrics.py
│           ├── phase_metrics.py
│           ├── statistics.py
│           ├── cost_model.py
│           └── comparison.py
├── tools/
│   ├── prepare_dataset.py
│   ├── validate_dataset.py
│   ├── analyze_dataset.py
│   ├── analyze_buckets.py
│   ├── analyze_conditioning.py
│   └── compare_experiments.py
├── experiments/
│   ├── run_experiment.py
│   ├── run_experiment_suite.py
│   └── summarize_results.py
├── datasets/
│   └── README.md
├── models/
├── outputs/
├── benchmarks/
├── tests/
└── docs/
    ├── phase2_initial_audit.md
    ├── dataset_pipeline.md
    ├── degradation_models.md
    ├── scalable_training.md
    ├── filter_regularization.md
    ├── feature_ablation.md
    ├── phase_consistency.md
    ├── statistical_evaluation.md
    ├── phase3_recommendation.md
    └── phase2_report.md
```

Adapt the proposed structure to the existing repository.

Avoid creating duplicate training implementations when existing components can be extended safely.

## 7. Dataset Strategy

### 7.1 Dataset Categories

Support four independent dataset categories.

| Category | Purpose |
|---|---|
| Natural images | General reconstruction quality |
| Urban and architectural images | Repeating structures and fine edges |
| Synthetic images | Numerical and geometric diagnostics |
| Rendered images | Future real-time graphics applications |

Maintain category metadata throughout training and evaluation.

Do not combine all categories into a single aggregate metric without also reporting category-specific results.

### 7.2 Recommended Natural-Image Datasets

Support the following standard datasets:

| Dataset | Primary Use |
|---|---|
| DIV2K training | Training |
| DIV2K validation | Development validation |
| Flickr2K | Additional training |
| Set5 | External benchmark |
| Set14 | External benchmark |
| BSD100 | External benchmark |
| Urban100 | External benchmark |
| Manga109 | Optional line-art benchmark |

Support user-provided dataset paths.

Do not hardcode a particular directory layout beyond the requirements of each dataset adapter.

Do not automatically download large datasets without explicit user authorization.

Document dataset acquisition instructions and applicable usage conditions.

Do not redistribute third-party datasets.

### 7.3 Dataset Profiles

Provide the following dataset profiles.

**Smoke**

- Small deterministic synthetic dataset.
- Used for unit and integration testing.
- Must not require external downloads.

**Development**

- Approximately 100 to 200 natural training images.
- Independent validation images.
- Used for rapid ablation experiments.
- Configurable image and patch sampling limits.

**Standard**

- Full available DIV2K training dataset.
- Independent development validation set.
- Standard external evaluation datasets.

**Extended**

- DIV2K and Flickr2K training images.
- Independent validation and test sets.
- Optional rendered-image pairs.

Do not require the Extended profile to execute every experiment.

Use the Development profile to eliminate poor configurations before expensive full-dataset experiments.

## 8. Dataset Manifest

Implement a versioned dataset manifest.

Each record must contain at least:

```json
{
  "image_id": "example_0001",
  "dataset": "DIV2K",
  "category": "natural",
  "split": "train",
  "hr_path": "HR/0001.png",
  "lr_path": null,
  "hr_width": 2048,
  "hr_height": 1024,
  "scale": 2,
  "source_group": "example_0001",
  "degradation": "bicubic_antialiased",
  "hr_sha256": "...",
  "lr_sha256": null
}
```

The format above is illustrative.

Support additional metadata for:

- Explicit LR/HR image pairs.
- Rendered-image sequences.
- Camera or scene identifiers.
- Source provenance.
- Color space.
- Bit depth.
- Exposure and tone mapping information.
- Downsampling settings.
- Dataset adapter version.

Use relative paths where practical.

Do not make manifests dependent on the absolute path of a specific workstation.

### 8.1 Dataset Validation

Validate:

- File existence.
- Image readability.
- Supported image formats.
- Image dimensions.
- LR/HR size relationships.
- Image identifiers.
- Duplicate records.
- Split assignments.
- Color representation.
- Invalid or corrupted image data.

Produce a structured validation report.

Invalid image pairs must be rejected rather than silently resized.

### 8.2 Data Leakage Prevention

Detect exact duplicate source images using file hashes.

Where practical, also support decoded-pixel hashes and optional perceptual duplicate detection.

Prevent the following from crossing training, validation, and test boundaries:

- Crops from the same source image.
- Augmented versions of the same image.
- Duplicate images from different dataset directories.
- LR variants generated from the same HR source.
- Frames from the same rendered sequence when sequence-level isolation is required.

Split datasets before augmentation and patch extraction.

For rendered data, prefer scene-level or sequence-level splitting.

Do not use standard external benchmark images for training, threshold calibration, solver selection, or hyperparameter optimization.

## 9. Degradation Pipeline

Preserve the Phase 0 degradation pipeline and extend it with explicit degradation profiles.

### 9.1 Required Profiles

| Profile | Description |
|---|---|
| Bicubic-AA | Antialiased bicubic downsampling |
| Bilinear-AA | Antialiased bilinear downsampling |
| Area | Area-based downsampling |
| Gaussian | Gaussian prefilter followed by downsampling |
| Explicit Pair | User-provided LR/HR images |
| Rendered Pair | Independently rendered LR and HR images |

Use Bicubic-AA as the primary controlled natural-image comparison profile.

The exact implementation must match the existing validated Phase 0 degradation operator for reproduction experiments.

Document any differences between library-specific bicubic implementations.

### 9.2 Degradation Metadata

Record:

- Downsampling operator.
- Antialiasing behavior.
- Coordinate convention.
- Filter kernel parameters.
- Boundary handling.
- Input and output precision.
- Random parameters, when applicable.

The same LR images must be used across all models within a controlled experiment.

Do not generate different random degradations independently for each model.

### 9.3 Rendered Image Pair Support

Allow LR and HR images to be rendered independently.

Require consistent:

- Camera position.
- Camera orientation.
- Field of view.
- Scene state.
- Animation time.
- Exposure.
- Tone mapping.
- Output color representation.

Record differences in antialiasing and texture sampling behavior where available.

Do not assume that independently rendered LR images are equivalent to downsampled HR images.

The rendered-pair pipeline must be operational during Phase 2, but collecting a comprehensive game-rendering dataset remains a later-phase task.

## 10. Data Augmentation

Support lossless geometric augmentation:

- Horizontal reflection.
- Vertical reflection.
- Rotation by 90 degrees.
- Rotation by 180 degrees.
- Rotation by 270 degrees.
- Axis transposition.

Apply identical geometric transformations to corresponding LR and HR images.

Preserve the LR/HR spatial relationship.

Recompute feature hashes and phase assignments after augmentation.

Do not reuse feature hashes computed before transformation.

Validate phase mapping for all supported transformations.

### 10.1 Important Constraints

Do not introduce:

- Arbitrary-angle rotations requiring resampling.
- Random sharpening.
- Random color grading.
- Uncontrolled image compression.
- Noise augmentation.

These operations may be supported as explicit degradation experiments later.

The primary feature-domain ablation experiments must use identical augmentation policies.

## 11. Scalable Training Infrastructure

Extend the existing streaming normal equation accumulation pipeline.

The complete dataset must not be required to fit in memory.

Support processing by:

- Image.
- Image strip.
- Tile.
- Bounded patch batch.

For V3 and other shared-hash variants:

```text
X.shape = (N, T)
Y.shape = (N, 4)

Q = XᵀX
V = XᵀY
```

Where:

- N is the number of training samples.
- T is the number of filter taps.

Preserve FP64 accumulation.

Do not materialize all patches from a complete high-resolution image unless the configured memory budget explicitly permits it.

### 11.1 Sampling Modes

Support:

```text
all_valid
uniform_random
stratified_hash
stratified_strength
```

Provide configurable limits for:

- Maximum images.
- Maximum samples per image.
- Maximum total samples.
- Batch size.
- Tile size.
- Random seed.
- Memory budget.

Use uniform or all-valid sampling as the primary controlled baseline.

Stratified sampling is an experimental option for improving rare-bucket coverage.

Record sampling probabilities and effective sample counts.

Do not silently change the training objective by oversampling selected image categories or feature buckets.

If weighted sampling is used, accumulate weighted normal equations:

```text
Q = Xᵀ D X
V = Xᵀ D Y
```

Where D contains the sample weights.

Document whether the weighting is intended to preserve the original sample distribution or deliberately emphasize selected features.

## 12. Parallel Training

Implement optional parallel processing of training images.

Use independent worker-local accumulation buffers.

Reduce worker results into the global accumulator in a deterministic order where practical.

Do not permit multiple workers to update the same NumPy accumulator without synchronization.

Support:

```text
--workers
--blas-threads
--memory-budget
```

Prevent nested BLAS thread oversubscription.

Estimate worker memory requirements before starting parallel training.

Do not allocate a complete Phase 0 accumulator per worker without considering the total memory cost.

### 12.1 Reproducibility

The same seed and configuration must produce equivalent models within documented floating-point tolerances.

Changing worker count may change floating-point reduction order.

Bitwise equality across all worker counts and operating systems is not required.

However:

- Sample counts must match exactly.
- Dataset membership must match exactly.
- Completed image identifiers must match exactly.
- Numerical differences must remain within justified tolerances.

Record the actual execution environment in the training report.

## 13. Training Checkpoint Improvements

Extend checkpointing to support long-running training experiments.

A checkpoint must include:

- Algorithm variant.
- Dataset manifest fingerprint.
- Dataset sampling configuration.
- Feature calibration fingerprint.
- Filter configuration.
- Q matrices.
- V matrices.
- Target statistics.
- Sample counts.
- Completed image identifiers.
- Completed work units where applicable.
- Random generator state.
- Accumulation format version.

Use atomic checkpoint replacement.

Do not merge partially completed worker results more than once.

When an interruption occurs, the resumed process must either repeat an uncommitted work unit or continue from a fully committed one.

Do not silently skip incomplete work.

Provide checkpoint inspection tools.

Validate checkpoint recovery by intentionally interrupting a training smoke test.

## 14. Feature Threshold Calibration

Investigate whether the thresholds obtained from the 120-image synthetic dataset contributed to the V3 regression.

Implement a scalable feature calibration pipeline.

### 14.1 Calibration Strategies

Support:

1. Original Phase 0 thresholds.
2. Thresholds from the Phase 1 synthetic dataset.
3. Quantile thresholds from natural training images.
4. Fixed user-defined thresholds.
5. Conditional quantile thresholds, as an experimental option.

For conditional calibration, explicitly document whether thresholds depend on angle, strength, or another feature.

Do not change the canonical hash layout without corresponding model metadata changes.

### 14.2 Streaming Statistics

Calculate feature distributions without retaining every feature value from the entire dataset.

Use a documented bounded-memory method such as:

- Deterministic reservoir sampling.
- Fixed or adaptive histograms.
- A validated streaming quantile estimator.

Record approximation accuracy where applicable.

The calibration implementation must handle:

- Flat regions.
- Repeated feature values.
- Empty histogram intervals.
- Extremely sparse feature categories.
- Nearly isotropic structure tensors.

Reject invalid or non-monotonic threshold definitions.

### 14.3 Calibration Comparisons

Compare:

```text
Synthetic calibration + synthetic training
Synthetic calibration + natural-image training
Natural calibration + natural-image training
```

For the latter two configurations, use the same natural training images and sampling policy.

This comparison helps isolate the effect of threshold calibration from the effect of training dataset size.

Do not recalibrate thresholds using validation or test images.

## 15. Hash Bucket Occupancy Analysis

The Phase 1 report stated that only 420 of 864 phase-specific filters were solved using their own buckets.

Phase 2 must provide a more detailed explanation of this statistic.

### 15.1 Required Statistics

For each feature bucket and phase, report:

- Number of raw samples.
- Number of accepted samples.
- Number of contributing source images.
- Effective weighted sample count, if applicable.
- Samples per filter tap.
- Numerical rank.
- Estimated condition number.
- Direct-solve eligibility.
- Actual solver selection.
- Fallback source.
- Evaluation-time usage frequency.

Distinguish:

```text
Empty bucket
Nonempty but undersampled bucket
Numerically rank-deficient bucket
Poorly conditioned bucket
Directly solved bucket
Regularized bucket
Pooled fallback bucket
Bilinear fallback bucket
```

These categories may overlap where appropriate.

Do not classify all fallback filters as empty buckets.

### 15.2 Shared-Hash Accounting

For V3, distinguish:

```text
Number of feature buckets: 216
Number of phase-specific filters: 864
```

A single shared-hash bucket contains four output filters.

Report both bucket-level and phase-specific filter statistics.

Do not confuse four output filters with four independent feature buckets.

### 15.3 Occupancy-Weighted Evaluation

Report:

```text
direct_filter_coverage =
    evaluation pixels using directly solved filters
    /
    total evaluation pixels
```

Also report pooled-fallback and bilinear-fallback usage.

A large number of unused or sparse filters may have little practical impact if those filters are rarely selected.

Conversely, a small number of poorly trained frequently used filters may significantly affect output quality.

## 16. Filter Conditioning Analysis

The Phase 1 model reportedly contained coefficients with a maximum absolute magnitude of approximately 35.

Investigate whether this is associated with unstable filter estimation.

Do not assume that a large coefficient alone proves numerical instability.

### 16.1 Required Diagnostics

For each normal equation matrix Q, calculate:

- Matrix trace.
- Minimum eigenvalue.
- Maximum eigenvalue.
- Numerical rank.
- Condition number or a documented estimate.
- Effective sample count.
- Samples per tap.

For each solved filter, calculate:

- Coefficient sum.
- Maximum absolute coefficient.
- L1 norm.
- L2 norm.
- Positive coefficient sum.
- Negative coefficient sum.
- Training residual.
- Validation residual.
- Constant-input response.

Generate coefficient distributions both with and without weighting by evaluation usage.

### 16.2 Sensitivity Analysis

For a fixed linear filter h, the maximum output perturbation caused by bounded input perturbations satisfies:

```text
|delta_y| <= ||h||₁ * ||delta_x||∞
```

Use this relationship as a diagnostic for potential noise amplification.

The bound applies to a fixed selected filter.

It does not include discontinuities caused by changes in the feature hash.

Do not use coefficient norms as a replacement for actual reconstruction quality measurements.

### 16.3 Rank and Conditioning

Normal equations may be poorly conditioned even when the number of samples is large.

Do not determine solver eligibility solely from sample count.

Use configurable criteria based on:

- Sample count.
- Numerical rank.
- Condition number.
- Regularization configuration.

Record all solver decisions.

Do not explicitly invert Q.

## 17. Regularized Filter Training

Implement or validate the following solver configurations.

### 17.1 Unconstrained Reference

```text
QW = V
```

Preserve the existing Phase 1 behavior for reference comparisons.

### 17.2 Tikhonov Regularization

```text
(Q + alpha * I)W = V
```

Use scale-aware regularization:

```python
scale = max(np.trace(Q) / taps, epsilon)
alpha = regularization_strength * scale
```

Use the following initial candidate values:

```text
0
1e-8
1e-7
1e-6
1e-5
1e-4
1e-3
1e-2
```

These values are initial search candidates, not validated optimal parameters.

Use staged experiments rather than immediately evaluating every possible configuration.

### 17.3 DC-Constrained Regularization

Enforce:

```text
sum(W[:, phase]) = 1
```

for every output phase.

Compare:

```text
Unconstrained
Tikhonov
DC-constrained
Tikhonov + DC-constrained
```

Do not modify the unconstrained reference model.

### 17.4 Bilinear-Prior Regularization

Implement an experimental regularizer that penalizes deviations from the phase-specific bilinear interpolation filter.

The objective is:

```text
minimize:

||XW - Y||²
+
alpha * ||W - W_prior||²
```

The corresponding normal equations are:

```text
(Q + alpha * I)W = V + alpha * W_prior
```

Where:

```text
W_prior.shape = (taps, 4)
```

Construct the prior using the validated half-pixel interpolation convention.

This regularizer may be particularly useful for:

- Sparse feature buckets.
- Flat image regions.
- Poorly conditioned systems.
- Reducing excessively large coefficients.

Do not assume it will improve all image regions.

Evaluate reconstruction sharpness and high-frequency detail preservation separately.

### 17.5 Solver Reuse

Regularization experiments must reuse compatible accumulated normal equations.

Do not recompute gradients, feature hashes, patches, and Q matrices for every regularization value.

Separate:

```text
Feature calibration
Sample accumulation
Filter solving
Model evaluation
```

This separation is mandatory for practical hyperparameter exploration.

## 18. Sparse Bucket Recovery

Compare the existing hierarchical pooling strategy with regularized alternatives.

Required candidates:

- Existing pooled fallback.
- Tikhonov regularization before pooling.
- Bilinear-prior regularization before pooling.
- Minimum sample-count-based pooling.

Use pooled normal equations rather than averaging unrelated solved coefficients.

Record the fallback source for every filter.

### 18.1 Important Restrictions

Do not reduce the number of feature buckets as the first response to sparse occupancy.

First investigate:

- Dataset size.
- Threshold calibration.
- Sampling strategy.
- Regularization.
- Numerical rank.

Limited reduced-hash experiments are permitted later in Phase 2 to determine whether sparsity is materially affecting quality.

Comprehensive hash-count optimization remains deferred to Phase 5.

## 19. Algorithm Variants

Preserve the existing Phase 1 variants.

| Variant | Filter Domain | Feature Domain | Hash Granularity |
|---|---|---|---|
| V0 | HR | HR | HR pixel |
| V1 | LR | HR | HR pixel |
| V2 | LR | HR | HR pixel |
| V3 | LR | LR | LR pixel |

Introduce two experimental variants:

| Variant | Filter Domain | Feature Domain | Hash Granularity |
|---|---|---|---|
| V4 | LR | HR | Shared 2×2 output block |
| V5 | LR | LR-derived phase-aware | HR output phase |

V4 is mandatory for the feature-sharing investigation.

V5 is an experimental extension.

V5 must not delay completion of the mandatory Phase 2 training and evaluation infrastructure.

## 20. V4 — Shared HR Feature Hash

The purpose of V4 is to investigate the effect of sharing one feature hash across four output phases while retaining HR-domain feature extraction.

For each LR coordinate, define the corresponding HR coordinates:

```text
P0 = (2x,     2y)
P1 = (2x + 1, 2y)
P2 = (2x,     2y + 1)
P3 = (2x + 1, 2y + 1)
```

Compute HR-domain structure tensors at those coordinates:

```text
J0, J1, J2, J3
```

### 20.1 V4-A — Anchor Feature

Select a fixed HR phase as the shared feature representative.

Initial candidate:

```text
J_shared = J0
```

Derive angle, strength, coherence, and hash from this tensor.

Use the resulting hash for all four output phases.

This is the simplest experimental control.

Document the spatial asymmetry introduced by the selected anchor phase.

### 20.2 V4-B — Tensor Pooling

Construct a shared structure tensor:

```text
J_shared = (J0 + J1 + J2 + J3) / 4
```

Derive the shared features and hash from the pooled tensor.

Do not directly average angles or quantized hash indices.

Orientation periodicity makes direct angle averaging inappropriate in this context.

### 20.3 Experimental Controls

Compare V2, V4-A, and V4-B using:

- Identical LR filter sizes.
- Identical training images.
- Identical LR/HR pairs.
- Identical training sample coordinates.
- Identical feature definitions.
- Identical solver settings.
- Identical hash dimensions.

First use fixed Phase 0 HR thresholds for all three variants.

Perform threshold recalibration as a separate experiment if the pooled tensor distribution changes significantly.

This comparison must distinguish the effects of feature sharing and threshold recalibration.

### 20.4 Cost Limitation

V4-B may still require four HR-domain structure tensor evaluations.

Do not describe it as equivalent in execution cost to V3.

V4 is primarily an algorithmic diagnostic variant.

Its purpose is to explain the quality gap, not necessarily to become the production GPU implementation.

## 21. V5 — LR-Derived Phase-Aware Features

Investigate an intermediate architecture between V2 and V3.

The objective is to recover some of the phase-specific spatial information lost in V3 without materializing a full HR luminance image.

### 21.1 Candidate Implementation

Compute an LR structure tensor field:

```text
J_lr(x, y)
```

For each HR output phase, obtain a phase-dependent tensor by bilinearly sampling the LR tensor field at the corresponding half-pixel coordinate.

```text
P0 offset = (-0.25, -0.25)
P1 offset = (+0.25, -0.25)
P2 offset = (-0.25, +0.25)
P3 offset = (+0.25, +0.25)
```

Interpolate the tensor components:

```text
A
B
C
```

Derive angle, strength, coherence, and hash after interpolation.

Do not interpolate quantized hash indices.

Do not directly interpolate dominant gradient angles.

### 21.2 Expected Properties

V5 may allow reuse of:

- LR luminance samples.
- LR gradient calculations.
- LR structure tensor components.
- LR input patches.

However, V5 may still require four eigenvalue and hash calculations.

Do not claim that V5 reduces total feature execution cost by a specific factor before measurement.

### 21.3 Mathematical Limitations

Interpolating LR structure tensors is not mathematically equivalent to computing structure tensors from a bilinearly upscaled image.

The structure tensor includes nonlinear gradient product operations.

V5 requires independent training and validation.

### 21.4 Halo Analysis

Derive the input support required by phase-dependent tensor interpolation.

For a centered finite-difference gradient operator, a 3×3 tensor window, and bilinear interpolation of neighboring LR tensors:

```text
Gradient radius = 1
Tensor window radius = 1
Tensor interpolation radius = 1

Feature halo = 3 LR pixels
```

The required total halo must account for filtering, feature extraction, and color reconstruction.

Do not assume that V5 can use the same two-pixel halo as the current V3 configuration.

## 22. Filter Size Experiments

Support the following LR filter sizes:

```text
3×3
5×5
7×7
```

Use 5×5 as the primary controlled experiment.

Use 7×7 to investigate whether insufficient spatial support contributed to the V3 quality regression.

Use 3×3 as a lower-cost reference.

Do not immediately select the largest filter based on PSNR alone.

The final architecture must balance image quality and intended GPU cost.

### 22.1 Theoretical Filtering Cost

| Filter | MACs per HR Pixel | MACs per LR Pixel |
|---|---:|---:|
| 11×11 HR | 121 | 484 |
| 7×7 LR | 49 | 196 |
| 5×5 LR | 25 | 100 |
| 3×3 LR | 9 | 36 |

These values exclude feature extraction, coefficient access, color reconstruction, and post-processing.

## 23. Feature Window Experiments

Support the following LR structure tensor windows:

```text
3×3
5×5
7×7
```

Keep the gradient operator unchanged during the primary experiments.

Use normalized Gaussian weights.

Expose Gaussian standard deviation as an explicit configuration parameter.

Changing window size while keeping the same Gaussian standard deviation may produce little effective change in spatial support.

Define and document the Gaussian scaling policy.

Compare fixed-sigma and window-relative sigma only when necessary.

### 23.1 Required Halo

For a centered finite-difference operator:

```text
feature_radius =
    gradient_window_radius + 1

required_halo =
    max(filter_radius, feature_radius, color_sampling_radius)
```

For the raw V3 pipeline:

| Filter | Feature Window | Required LR Halo |
|---|---|---:|
| 5×5 | 3×3 | 2 |
| 5×5 | 5×5 | 3 |
| 5×5 | 7×7 | 4 |
| 7×7 | 3×3 | 3 |
| 7×7 | 5×5 | 3 |
| 7×7 | 7×7 | 4 |

These values assume phase-specific bilinear chrominance reconstruction and no additional post-processing.

Report the halo requirement for every candidate model.

A larger feature window may increase future tile-loading cost even if the filtering cost remains unchanged.

## 24. Phase Consistency Analysis

The Phase 1 report identified an increased block-boundary ratio in learned models.

Investigate whether independently trained phase filters introduce undesirable 2×2 periodic artifacts.

### 24.1 Required Diagnostic Images

Use:

- Constant images.
- Smooth horizontal ramps.
- Smooth vertical ramps.
- Diagonal ramps.
- Low-frequency sinusoidal patterns.
- Subpixel-positioned thin lines.
- Slanted edges.
- Checkerboards.
- Natural-image smooth regions.
- Natural-image textured regions.

Evaluate both raw luminance and reconstructed RGB outputs.

### 24.2 Per-Phase Error

Define:

```text
E = HR_estimate - HR_reference
```

For each output phase p, calculate:

```text
Mean error
Mean absolute error
Root mean squared error
Error variance
```

Analyze differences between phases.

A model may achieve acceptable aggregate PSNR while introducing a systematic phase-dependent bias.

### 24.3 Boundary Gradient Error

For horizontal neighbors:

```text
D_x(x, y) =
    abs(E(x + 1, y) - E(x, y))
```

For vertical neighbors:

```text
D_y(x, y) =
    abs(E(x, y + 1) - E(x, y))
```

Separate samples into:

- Within-block transitions.
- Between-block transitions.

For a 2×2 reconstruction block, the transition from an odd coordinate to the next even coordinate crosses a block boundary.

Report both the absolute boundary gradient error and the ratio between boundary and within-block errors.

Use a documented epsilon for near-zero denominators.

Do not rely exclusively on the ratio.

A ratio may become unstable for nearly perfect reconstructions.

Using reconstruction error rather than only output-image gradients helps distinguish artificial block boundaries from genuine image edges.

### 24.4 Periodic Error Analysis

Measure residual energy associated with 2×2 periodic patterns.

At minimum, analyze the three alternating-sign components:

```text
(-1)^x
(-1)^y
(-1)^(x+y)
```

Use the reconstruction residual rather than the original output image.

Report signed phase bias and normalized periodic error energy.

Where practical, calculate local or windowed statistics to avoid cancellation of periodic artifacts across an entire image.

Preserve the original Phase 1 block-boundary metric for historical comparisons.

## 25. Experimental Phase Consistency Regularization

Investigate whether a joint multi-output objective improves phase consistency.

Do not simply force all four phase filters to be identical.

Such a constraint would eliminate legitimate subpixel reconstruction differences.

### 25.1 Within-Block Difference Objective

For shared-hash models:

```text
X.shape = (N, T)
W.shape = (T, 4)
Y.shape = (N, 4)
```

Define a phase difference matrix D:

```text
D = [
    [-1, -1,  0,  0],
    [ 1,  0, -1,  0],
    [ 0,  1,  0, -1],
    [ 0,  0,  1,  1]
]
```

The columns represent:

```text
P1 - P0
P2 - P0
P3 - P1
P3 - P2
```

Define the objective:

```text
L(W) =
    ||XW - Y||²
    +
    beta * ||(XW - Y)D||²
```

This objective penalizes reconstruction errors in phase-to-phase differences rather than penalizing the actual ground-truth differences.

### 25.2 Important Mathematical Requirement

Do not assume that the within-block difference objective alone changes the unconstrained least-squares solution.

When every phase shares the same input matrix X and the same sample weights, the objective can be expressed using a common positive-definite weighting in output space.

Without other coupled constraints or appropriate regularization, its minimizer may remain identical to ordinary multi-output least squares.

Implement an analytical test demonstrating this property.

Do not claim an improvement merely because a phase-difference term was added to the loss.

### 25.3 Effective Alternative Objectives

Investigate one or more of the following:

- Regularization toward phase-specific bilinear priors.
- Constant-input consistency constraints.
- Linear-ramp reproduction constraints.
- Constraints on phase-specific first moments.
- Cross-block reconstruction difference objectives.

Prefer the simplest effective method.

### 25.4 First-Moment Constraints

For an LR filter with coefficient weights `w_i` and tap offsets `(dx_i, dy_i)`, investigate the constraints:

```text
sum(w_i) = 1

sum(w_i * dx_i) = phase_offset_x

sum(w_i * dy_i) = phase_offset_y
```

For half-pixel 2× upscaling, the target phase offsets are:

```text
P0 = (-0.25, -0.25)
P1 = (+0.25, -0.25)
P2 = (-0.25, +0.25)
P3 = (+0.25, +0.25)
```

These constraints allow the filter to reproduce constant and affine intensity fields in the interior of an image.

They must not be interpreted as a guarantee of exact affine reproduction at clamp-to-edge boundaries.

Implement the constraints using a numerically stable constrained solver.

Evaluate:

- Smooth-ramp reconstruction.
- Phase bias.
- Block-boundary artifacts.
- Natural-image PSNR.
- Edge sharpness.
- Coefficient magnitude.

Do not enable first-moment constraints by default until their impact has been evaluated.

### 25.5 Cross-Block Objectives

A true cross-block objective may depend on different input patches and different feature buckets.

Such an objective may couple the coefficients of multiple filter buckets and invalidate independent bucket solving.

Do not implement an incorrect independent-bucket approximation while claiming to optimize a globally coupled objective.

A full cross-bucket solver is optional during Phase 2.

If not implemented, document the required mathematical formulation and defer it.

## 26. Controlled Experiment Design

Use staged experiments rather than a full Cartesian product of all configuration parameters.

The purpose of Phase 2 is to identify important factors, not to exhaustively optimize every parameter.

### 26.1 Stage A — Phase 1 Reproduction

Reproduce the existing Phase 1 synthetic experiments.

| Experiment | Configuration |
|---|---|
| A0 | Bilinear |
| A1 | Bicubic |
| A2 | V0 original |
| A3 | V1 exact conversion |
| A4 | V2 5×5 |
| A5 | V3 5×5, 3×3 feature window |

Record differences from the original report.

If the original seed, dataset, or model configuration is unavailable, clearly identify the experiment as a new reproduction attempt rather than an exact reproduction.

### 26.2 Stage B — Dataset Expansion

Use the same algorithm and solver configurations with increasingly large natural-image training datasets.

| Experiment | Training Dataset |
|---|---|
| B0 | Original synthetic dataset |
| B1 | Natural-image development subset |
| B2 | DIV2K training |
| B3 | DIV2K + Flickr2K, if available |

Evaluate V0, V2, and V3 on a common independent validation dataset.

For controlled learning-curve experiments, use nested training subsets.

Evaluate whether additional data improves:

- Bucket occupancy.
- Direct-filter coverage.
- Conditioning.
- Maximum coefficient magnitude.
- Reconstruction quality.
- Phase consistency.

### 26.3 Stage C — Feature Calibration

Using identical natural-image training data:

| Experiment | Calibration |
|---|---|
| C0 | Phase 1 thresholds |
| C1 | Natural-image quantile thresholds |
| C2 | Alternative validated threshold strategy |

Keep hash dimensions unchanged.

The primary configuration remains:

```text
24 angle bins
3 strength bins
3 coherence bins
216 feature buckets
864 phase-specific filters
```

### 26.4 Stage D — Feature Sharing

Use a fixed 5×5 LR filter and identical training samples.

| Experiment | Configuration |
|---|---|
| D0 | V2 HR independent |
| D1 | V4-A HR anchor |
| D2 | V4-B HR pooled |
| D3 | V3 LR shared |
| D4 | V5 LR phase-aware, optional |

Interpret the comparisons carefully:

- D0 versus D1: impact of sharing an anchored HR feature.
- D1 versus D2: impact of the HR feature aggregation method.
- D2 versus D3: combined effect of feature domain and feature support.
- D0 versus D4: quality impact of approximating phase-specific HR features using LR-derived information.
- D3 versus D4: practical benefit of restoring phase-dependent features.

D2 versus D3 is not a perfectly isolated feature-domain comparison because spatial support and tensor construction may differ.

Document these confounding factors.

### 26.5 Stage E — Feature Window

Use V3 with a fixed 5×5 LR filter.

| Experiment | Feature Window |
|---|---|
| E0 | 3×3 LR |
| E1 | 5×5 LR |
| E2 | 7×7 LR |

Keep all other settings fixed initially.

Perform domain-specific recalibration separately where required.

### 26.6 Stage F — Filter Support

Use V3 with a fixed selected feature configuration.

| Experiment | Filter Size |
|---|---|
| F0 | 3×3 LR |
| F1 | 5×5 LR |
| F2 | 7×7 LR |

Also evaluate the following specific candidate:

```text
V3
7×7 LR filter
5×5 LR feature window
```

This candidate has a three-pixel feature and filter halo under the selected gradient definition.

It may provide a useful quality-oriented alternative to the initial V3 5×5 profile.

### 26.7 Stage G — Regularization

Reuse compatible accumulated normal equations.

Compare:

```text
Unconstrained
Tikhonov
DC-constrained
Tikhonov + DC
Bilinear-prior regularization
```

Select promising regularization strengths using the development validation set.

Do not tune against external test benchmarks.

### 26.8 Stage H — Phase Consistency

Compare:

```text
Unconstrained reference
DC constraints
Bilinear-prior regularization
DC + first-moment constraints
```

Evaluate:

- Phase bias.
- Block-boundary gradient error.
- Periodic reconstruction residual.
- Smooth-ramp accuracy.
- Edge reconstruction.
- Natural-image quality.

### 26.9 Stage I — Limited Hash Sensitivity

Only after investigating dataset coverage and numerical conditioning, evaluate a limited set of reduced-hash configurations.

| Configuration | Angle | Strength | Coherence | Filters |
|---|---:|---:|---:|---:|
| Reference | 24 | 3 | 3 | 864 |
| Reduced A | 12 | 3 | 3 | 432 |
| Reduced B | 12 | 3 | 2 | 288 |
| Reduced C | 8 | 3 | 2 | 192 |

Use a fixed selected filter size and feature window.

The purpose is to determine whether over-partitioning contributes to sparse and poorly conditioned filter buckets.

Do not perform a comprehensive production-profile search.

### 26.10 Stage J — Final Candidate Evaluation

Select a small number of promising configurations using development validation results.

Retrain selected candidates on the intended standard or extended training dataset.

Evaluate the frozen configurations on independent external benchmark datasets.

Do not modify hyperparameters after examining final test results without creating a new experiment and explicitly recording the additional selection process.

## 27. Experiment Configuration and Reproducibility

Every experiment must be defined by a versioned configuration file.

Example:

```toml
[experiment]
id = "phase2_v3_k5_g5_dc"
seed = 42

[dataset]
profile = "standard"
manifest = "datasets/manifests/div2k.jsonl"

[degradation]
profile = "bicubic_aa"

[model]
variant = "v3"
scale = 2
filter_size = 5

[features]
domain = "lr"
gradient_operator = "central_difference"
gradient_window = 5
angle_bins = 24
strength_bins = 3
coherence_bins = 3

[calibration]
strategy = "quantile"
split = "train"

[solver]
method = "tikhonov"
regularization = 0.0001
dc_constraint = true
first_moment_constraint = false

[training]
workers = 4
blas_threads = 1
checkpoint = true

[evaluation]
blend = "none"
back_projection_iterations = 0
```

The exact configuration schema may be adapted to the existing repository.

Every experiment must record:

- Full resolved configuration.
- Configuration fingerprint.
- Dataset fingerprint.
- Calibration fingerprint.
- Accumulator fingerprint.
- Model fingerprint.
- Source code revision.
- Random seed.
- Platform information.
- Dependency versions.
- Execution status.

Use immutable experiment output identifiers.

Do not overwrite previously completed experiment results unless explicitly requested.

## 28. Accumulator Caching

Implement reusable accumulated normal equation artifacts.

The cache key must include all settings that affect training sample assignment or values, including:

- Dataset fingerprint.
- Degradation configuration.
- Data augmentation configuration.
- Sampling configuration.
- Filter size.
- Feature domain.
- Feature window.
- Gradient operator.
- Gaussian weighting.
- Feature thresholds.
- Hash granularity.
- Pixel phase convention.
- Boundary handling.
- Sample weighting.
- Accumulator format version.

Solver settings that do not change accumulated statistics must not unnecessarily invalidate the accumulator cache.

For example:

```text
Tikhonov strength changes:
    Reuse Q and V

DC constraint changes:
    Reuse Q and V

Feature threshold changes:
    Recompute bucket accumulation

Filter size changes:
    Recompute or derive a compatible submatrix

Feature window changes:
    Recompute features and bucket accumulation
```

Do not reuse incompatible normal equations.

### 28.1 Nested Filter Support Reuse

When the feature configuration, valid sample coordinates, and sampling weights are identical, a smaller centered filter can be derived from a larger filter's accumulated normal equations.

For example:

```text
Q_5x5 = Q_7x7[selected_taps, selected_taps]
V_5x5 = V_7x7[selected_taps, :]
```

Implement this optimization only when equivalence conditions are satisfied.

The selected tap indices must preserve row-major ordering.

Use a common valid training margin for controlled nested-support experiments.

Otherwise, larger and smaller filter configurations may accumulate different training samples.

Validate submatrix-derived accumulators against independently accumulated reference results.

## 29. Evaluation Metrics

Preserve all existing Phase 0 and Phase 1 metrics.

Add the following metrics.

### 29.1 Reconstruction Quality

- Luminance PSNR.
- RGB PSNR.
- Luminance SSIM.
- RGB SSIM.
- Mean absolute error.
- Root mean squared error.
- Maximum absolute error.
- Per-phase reconstruction error.

### 29.2 Artifact Metrics

- Block-boundary gradient error.
- Within-block gradient error.
- Block-boundary ratio.
- Phase-dependent mean error.
- Periodic 2×2 residual energy.
- Overshoot magnitude.
- Undershoot magnitude.
- Out-of-range pixel ratio before clipping.
- Flat-region reconstruction error.
- Edge-region reconstruction error.
- Noise amplification.

### 29.3 Filter Stability Metrics

- Maximum absolute coefficient.
- Occupancy-weighted coefficient magnitude percentiles.
- Coefficient L1 norm.
- Coefficient L2 norm.
- DC response.
- Numerical rank.
- Condition number.
- Direct-filter coverage.
- Pooled-fallback coverage.
- Bilinear-fallback coverage.

### 29.4 Evaluation Protocol

Use identical:

- Input LR images.
- HR reference images.
- Color conversion.
- Intensity normalization.
- Coordinate conventions.
- Evaluation border crops.
- Output clipping policy.
- Metric definitions.

Use raw-filtering mode for the primary comparisons.

Evaluate Census blending and back projection separately.

Do not hide raw model regressions using additional post-processing.

## 30. Statistical Evaluation

The Phase 1 report used a single random split and did not provide confidence intervals.

Phase 2 must improve statistical reliability.

### 30.1 Paired Comparisons

Calculate per-image metric differences between each candidate and the reference.

For PSNR:

```text
delta_i =
    PSNR_candidate_i - PSNR_reference_i
```

Calculate the mean paired difference.

Do not rely exclusively on comparing independently aggregated means.

### 30.2 Bootstrap Confidence Intervals

Implement paired image-level bootstrap resampling.

Use an initial configuration of:

```text
Bootstrap iterations = 10,000
Confidence level = 95%
Random seed = configurable
```

Resample source images rather than individual pixels or patches.

For rendered sequences, use scene-level or sequence-level resampling where appropriate.

Report:

- Mean paired difference.
- Median paired difference.
- Standard deviation.
- Confidence interval.
- Worst-image regression.
- Regression frequency.

For very small datasets such as Set5, explicitly state that statistical uncertainty remains high.

### 30.3 Repeated Training Runs

For selected finalist configurations, perform repeated training with at least three independent seeds when sampling or augmentation introduces randomness.

If the training pipeline is deterministic and uses all eligible samples, repeated identical runs are not necessary to estimate sampling variation.

Instead, use controlled training subset or augmentation variations.

Do not require repeated full-dataset training for every development experiment.

Distinguish:

- Variation caused by evaluation image selection.
- Variation caused by training sample selection.
- Variation caused by numerical execution order.

## 31. Quality Acceptance Targets

Retain the provisional Phase 1 quality budget.

For a candidate intended to replace V0:

```text
Mean luminance PSNR difference:
    >= -0.20 dB

Mean luminance SSIM difference:
    >= -0.005
```

These values are engineering targets and must not be presented as universal image-quality standards.

### 31.1 Statistical Quality Status

Classify the result as:

**Validated within budget**

The lower bound of the paired confidence interval satisfies the configured regression margin.

**Promising but inconclusive**

The mean difference satisfies the margin, but uncertainty remains too large to establish the result confidently.

**Outside budget**

The measured mean difference fails the configured regression margin.

Evaluate PSNR and SSIM separately.

Report dataset-specific classifications.

### 31.2 Artifact Acceptance

A candidate must not be selected solely because its aggregate PSNR satisfies the quality budget.

Inspect:

- Visible ringing.
- Checkerboard artifacts.
- Fine-line reconstruction.
- Block discontinuities.
- Color reconstruction errors.
- Coefficient instability.

There is no established numerical acceptance threshold for the new phase artifact metrics at the beginning of Phase 2.

Establish provisional thresholds using development validation results and synthetic diagnostic images before final candidate testing.

Document the selected thresholds and their rationale.

Do not adjust thresholds after final testing merely to approve a candidate.

## 32. GPU Cost Model

Although Phase 2 remains CPU-based, every candidate must have a documented GPU-oriented cost model.

Report:

- Filter domain.
- Filter size.
- Number of filter taps.
- Hash count.
- Number of phase-specific filters.
- Feature evaluation count.
- Gradient evaluation requirements.
- Structure tensor support.
- Eigenvalue evaluation requirements.
- Hash quantization count.
- Required input halo.
- Unique LR samples per output block.
- Coefficient bytes per output block.
- Theoretical coefficient table size.
- Materialized HR intermediate requirements.
- Expected suitability for one-thread-per-LR-pixel execution.

Do not present estimated GPU cost as measured shader execution time.

### 32.1 Coefficient Table Size

For 216 feature buckets:

| LR Filter | FP32 | Future FP16 |
|---|---:|---:|
| 3×3 | 30.38 KiB | 15.19 KiB |
| 5×5 | 84.38 KiB | 42.19 KiB |
| 7×7 | 165.38 KiB | 82.69 KiB |

These figures exclude padding and metadata.

### 32.2 Tile Loading Estimates

For a thread group of width GX and height GY:

```text
tile_width  = GX + 2 * halo
tile_height = GY + 2 * halo

tile_samples = tile_width * tile_height

samples_per_lr_pixel =
    tile_samples / (GX * GY)
```

For an 8×8 thread group:

| Halo | Tile | Samples per LR Pixel |
|---|---|---:|
| 2 | 12×12 | 2.25 |
| 3 | 14×14 | 3.0625 |
| 4 | 16×16 | 4.0 |

Use these values to evaluate the future cost of increasing feature support.

Actual GPU texture cache behavior, memory access patterns, occupancy, and register pressure must be measured in later phases.

## 33. Candidate Selection and Pareto Analysis

Generate quality-versus-cost comparisons.

Do not reduce all metrics to a single arbitrary weighted score.

Identify candidate models that are non-dominated across relevant objectives.

Include:

- Reconstruction quality.
- Phase consistency.
- Filter stability.
- Filter MAC count.
- Feature complexity.
- Required halo.
- Coefficient storage.
- Intermediate image requirements.

Generate plots such as:

```text
PSNR versus filter MAC count
SSIM versus coefficient table size
PSNR versus required halo
Phase artifact error versus PSNR
Maximum coefficient magnitude versus PSNR
Direct-filter coverage versus dataset size
```

Use theoretical GPU cost indicators until actual GPU timing becomes available.

Do not describe this theoretical Pareto frontier as a measured GPU performance frontier.

## 34. Required Candidate Profiles

At the end of Phase 2, identify the following profiles where sufficient evidence exists.

### 34.1 Safe Reference Profile

Expected candidate:

```text
V1
Exact LR-domain conversion
Independent HR feature hashes
Derived LR support
```

This profile provides an established quality-preserving reference.

Revalidate boundary equivalence and complete raw-filter equivalence.

Document the cost of retaining HR-domain features and interpolation.

### 34.2 High-Quality Learned Profile

Expected candidates:

```text
V2
5×5 or 7×7 LR filter
Independent HR feature hashes
Validated regularization
```

Select the actual configuration based on independent validation results.

Do not assume that the Phase 1 synthetic ranking will remain unchanged on natural images.

### 34.3 GPU-Oriented Profile

Expected candidates:

```text
V3
5×5 or 7×7 LR filter
Shared LR feature hash
Selected feature window
Validated regularization
```

Prefer the smallest configuration that satisfies the required quality and artifact criteria.

### 34.4 Intermediate Profile

Optional candidate:

```text
V5
LR-derived phase-aware features
Phase-specific hashes
Selected LR filter
```

Select this profile only if measured quality improvements justify its additional feature complexity.

### 34.5 Selection Policy

If V3 5×5 satisfies the quality budget, retain it as the primary high-performance HLSL candidate.

If V3 5×5 fails but V3 7×7 succeeds, recommend both configurations where useful:

- V3 7×7 as a quality-oriented GPU candidate.
- V3 5×5 as an experimental lower-cost candidate.

If all V3 configurations fail:

- Do not approve V3 as a quality-equivalent replacement.
- Preserve V1 as the safe quality reference.
- Consider V2 as the learned quality candidate.
- Consider V5 if its results are promising.
- Document the cost and quality trade-offs.

Do not force selection of V3 simply because it was the originally proposed architecture.

## 35. Model Export and Phase 3 Preparation

Preserve NPZ master model storage and FP64 master coefficients.

Provide a deterministic FP32 coefficient export for every selected Phase 3 candidate.

For shared-hash models, preserve:

```text
weights[hash][tap][phase]
```

For independent-hash variants, retain the same logical coefficient layout where possible, but document phase-specific hash selection.

The runtime model package must provide:

- Coefficients.
- Hash dimensions.
- Feature thresholds.
- Gradient operator.
- Gaussian weights.
- Feature window.
- Filter support.
- Phase ordering.
- Tap ordering.
- Color conversion constants.
- Boundary handling.
- Coordinate convention.
- Required halo.
- Model fingerprint.

Export a machine-readable metadata description.

Do not require future C++ or HLSL implementations to import Python modules to obtain numerical constants.

Do not implement FP16 packing during this phase.

## 36. Command-Line Interface

Extend the existing CLI without breaking Phase 0 and Phase 1 commands.

The following commands illustrate required functionality.

### 36.1 Prepare Dataset

```bash
uv run raisr prepare \
    --dataset-type div2k \
    --input datasets/DIV2K \
    --output datasets/manifests/div2k.jsonl
```

### 36.2 Validate Dataset

```bash
uv run raisr validate-dataset \
    --manifest datasets/manifests/div2k.jsonl \
    --check-duplicates \
    --output outputs/dataset_validation
```

### 36.3 Calibrate Features

```bash
uv run raisr calibrate \
    --dataset datasets/manifests/div2k.jsonl \
    --config configs/phase2/models/v3_k5_g3.toml \
    --output outputs/calibration/v3_k5_g3.json
```

### 36.4 Accumulate Training Statistics

```bash
uv run raisr accumulate \
    --dataset datasets/manifests/div2k.jsonl \
    --config configs/phase2/models/v3_k5_g3.toml \
    --thresholds outputs/calibration/v3_k5_g3.json \
    --workers 4 \
    --blas-threads 1 \
    --output outputs/accumulators/v3_k5_g3.npz
```

### 36.5 Solve Filters

```bash
uv run raisr solve \
    --accumulator outputs/accumulators/v3_k5_g3.npz \
    --solver tikhonov \
    --regularization 0.0001 \
    --dc-constraint \
    --output models/v3_k5_g3_regularized.npz
```

### 36.6 Analyze Buckets

```bash
uv run raisr analyze-buckets \
    --model models/v3_k5_g3_regularized.npz \
    --output outputs/bucket_analysis
```

### 36.7 Analyze Conditioning

```bash
uv run raisr analyze-conditioning \
    --accumulator outputs/accumulators/v3_k5_g3.npz \
    --output outputs/conditioning
```

### 36.8 Execute Experiment Suite

```bash
uv run python experiments/run_experiment_suite.py \
    --suite configs/phase2/experiments/feature_ablation.toml \
    --output outputs/phase2/feature_ablation
```

### 36.9 Compare Candidates

```bash
uv run raisr compare-models \
    --dataset datasets/manifests/validation.jsonl \
    --models models/v0.npz models/v2.npz models/v3.npz \
    --bootstrap-iterations 10000 \
    --output outputs/phase2/comparison
```

The exact command syntax may be adapted to the existing CLI.

All commands must:

- Provide meaningful help output.
- Validate arguments.
- Produce structured logs.
- Return nonzero exit codes on failure.
- Support machine-readable output where appropriate.

Document equivalent invocation examples for Windows and Linux.

## 37. Training Logging

Provide clear progress information for large training runs.

Required progress fields:

```text
Experiment ID
Dataset profile
Processed images
Total eligible images
Accepted samples
Rejected samples
Samples per second
Elapsed time
Estimated remaining time
Active feature buckets
Direct-solve eligible buckets
Memory usage
Checkpoint status
```

Separate calibration, accumulation, solving, and evaluation timings.

Avoid logging every individual patch or pixel.

Provide optional verbose diagnostics.

Log training failures with sufficient context to reproduce the failing work unit.

## 38. Unit and Integration Tests

Preserve all existing Phase 0 and Phase 1 tests.

Add tests for the following components.

### 38.1 Dataset Tests

- Manifest parsing.
- Relative path handling.
- Duplicate detection.
- Split leakage detection.
- Invalid image rejection.
- Explicit LR/HR pair validation.
- Dataset fingerprinting.
- Deterministic sampling.
- Augmentation phase correctness.

### 38.2 Training Tests

- Streaming accumulation.
- Worker-local accumulation.
- Deterministic reduction.
- Worker-count numerical equivalence.
- Weighted accumulation.
- Checkpoint recovery.
- Accumulator cache compatibility.
- Nested support extraction.
- Memory limit enforcement.

### 38.3 Feature Tests

- HR anchor feature selection.
- HR tensor pooling.
- LR tensor interpolation.
- Phase-dependent tensor sampling.
- Angle periodicity.
- Threshold calibration.
- Flat-region handling.
- Degenerate tensor handling.
- Required halo derivation.

### 38.4 Solver Tests

- Recovery of known coefficients.
- Tikhonov regularization.
- Bilinear-prior regularization.
- DC constraints.
- First-moment constraints.
- Singular systems.
- Sparse bucket fallback.
- Non-finite input rejection.
- Independent versus multi-output solving.

### 38.5 Phase Consistency Tests

- Constant-input response.
- Affine-ramp response.
- Phase-specific output bias.
- Known artificial checkerboard errors.
- Boundary versus within-block classification.
- Periodic residual measurement.
- Mathematical equivalence of the unconstrained within-block difference objective.

### 38.6 Statistical Evaluation Tests

- Paired image comparison.
- Deterministic bootstrap resampling.
- Confidence interval calculation.
- Small dataset handling.
- Perfect reconstruction handling.
- NaN and infinity handling.
- Grouped bootstrap sampling.

### 38.7 End-to-End Smoke Test

The smoke test must:

1. Generate synthetic images.
2. Build and validate a dataset manifest.
3. Calibrate feature thresholds.
4. Accumulate training statistics.
5. Save the accumulator.
6. Solve multiple regularization configurations.
7. Serialize trained models.
8. Reload models.
9. Evaluate independent synthetic test images.
10. Produce quality and phase metrics.
11. Generate a comparison report.
12. Verify checkpoint resume behavior.

Do not require network access or external dataset downloads.

## 39. Cross-Platform Validation

Phase 1 was validated only on Windows.

Phase 2 must target Windows and Linux.

Avoid:

- Hardcoded drive letters.
- Windows-only path separators.
- Platform-specific shell assumptions.
- Implicit process-fork behavior.
- Machine-specific BLAS settings.

Use portable Python APIs.

Validate multiprocessing under the Windows spawn model.

Add or extend continuous integration to execute:

```text
uv sync
uv run pytest
```

on both operating systems.

Run the synthetic training smoke test on both platforms where practical.

Do not claim Linux compatibility has been verified if only Windows testing was performed.

If a platform is unavailable, document that limitation explicitly.

## 40. CPU Performance Benchmark

Benchmark training and inference separately.

### 40.1 Training Measurements

Report:

- Images processed per second.
- Samples accumulated per second.
- Calibration time.
- Accumulation time.
- Solver time.
- Evaluation time.
- Checkpoint write time.
- Peak process memory.
- Worker count.
- BLAS thread count.

Evaluate single-worker and multi-worker performance.

Identify memory-bandwidth or BLAS oversubscription issues.

### 40.2 Inference Measurements

Preserve the Phase 1 benchmark resolutions:

```text
640×360   -> 1280×720
960×540   -> 1920×1080
1920×1080 -> 3840×2160
```

Measure:

- Feature extraction.
- Hash computation.
- Patch extraction.
- Adaptive filtering.
- Color reconstruction.
- Total raw inference time.
- Peak memory consumption.

Report optional post-processing separately.

Exclude image decoding and encoding from core measurements.

Use warm-up iterations and repeatable benchmark inputs.

Do not compare timings collected under different worker or BLAS configurations without documenting the differences.

## 41. Experiment Output Artifacts

Use a consistent experiment output structure.

```text
outputs/phase2/
├── audit/
├── datasets/
│   ├── manifests/
│   ├── validation/
│   └── statistics/
├── calibration/
│   ├── thresholds/
│   └── histograms/
├── accumulators/
├── experiments/
│   └── experiment_id/
│       ├── config.toml
│       ├── environment.json
│       ├── training_summary.json
│       ├── bucket_statistics.csv
│       ├── filter_statistics.csv
│       ├── metrics.csv
│       ├── confidence_intervals.json
│       ├── phase_metrics.csv
│       ├── cost_model.json
│       ├── benchmark.json
│       ├── comparisons/
│       └── report.md
├── comparisons/
│   ├── learning_curves/
│   ├── feature_ablation/
│   ├── regularization/
│   ├── phase_consistency/
│   └── pareto/
└── final/
    ├── candidate_summary.json
    ├── candidate_comparison.csv
    └── recommendation.md
```

Do not generate placeholder metrics.

Clearly identify:

```text
Completed
Failed
Skipped
Not executed
Blocked by unavailable dataset
```

Do not include skipped or failed experiments in aggregate performance claims.

## 42. Documentation Requirements

### 42.1 Dataset Pipeline

Document:

- Supported datasets.
- Directory layouts.
- Manifest format.
- Dataset preparation.
- Dataset validation.
- Duplicate detection.
- Split policy.
- Degradation profiles.
- Rendered-pair requirements.

### 42.2 Scalable Training

Document:

- Feature calibration.
- Streaming accumulation.
- Parallel processing.
- Sampling modes.
- Checkpoint recovery.
- Accumulator caching.
- Memory requirements.
- Reproducibility guarantees and limitations.

### 42.3 Filter Regularization

Document:

- Numerical conditioning.
- Tikhonov regularization.
- DC constraints.
- Bilinear priors.
- First-moment constraints.
- Sparse bucket fallback.
- Solver diagnostics.

### 42.4 Feature Ablation

Document:

- V0 through V5.
- Feature domains.
- Hash granularity.
- Feature support.
- Controlled comparison methodology.
- Confounding factors.
- Measured quality differences.
- Expected GPU implementation implications.

### 42.5 Phase Consistency

Document:

- Phase bias.
- Block-boundary artifacts.
- Periodic residual analysis.
- Constraint formulations.
- Limitations of independent filter solving.
- Experimental results.

### 42.6 Phase 3 Recommendation

Create:

```text
docs/phase3_recommendation.md
```

Include:

1. Recommended reference model.
2. Recommended high-performance candidate.
3. Recommended quality-oriented candidate.
4. Alternative architecture candidates.
5. Exact model configurations.
6. Model fingerprints.
7. Coefficient layout.
8. Required feature calculations.
9. Required input halo.
10. Intermediate image requirements.
11. Numerical validation requirements.
12. Expected implementation complexity.
13. Known quality regressions.
14. Unresolved algorithmic issues.

Do not recommend an unvalidated architecture without identifying it as experimental.

## 43. Phase 2 Report

Create:

```text
docs/phase2_report.md
```

The report must contain:

1. Executive summary.
2. Phase 1 reproduction results.
3. Dataset availability and composition.
4. Dataset validation results.
5. Training infrastructure changes.
6. Learning-curve results.
7. Feature calibration analysis.
8. Hash bucket occupancy analysis.
9. Filter conditioning analysis.
10. Regularization experiments.
11. Feature-domain ablation experiments.
12. Shared-hash ablation experiments.
13. Filter support experiments.
14. Feature window experiments.
15. Phase consistency analysis.
16. Statistical evaluation results.
17. Natural-image benchmark results.
18. Rendered-image results, if available.
19. CPU performance measurements.
20. GPU-oriented theoretical cost analysis.
21. Candidate Pareto analysis.
22. Quality-budget status.
23. Recommended Phase 3 architectures.
24. Windows and Linux validation status.
25. Known limitations.
26. Unresolved issues.
27. Deferred experiments.
28. Final acceptance status.

For every hypothesized cause of the Phase 1 V3 regression, assign one of the following statuses:

```text
Supported by experiment
Not supported by experiment
Partially supported
Inconclusive
Not tested
```

Do not claim that Phase 2 identified the root cause if the experimental evidence remains inconclusive.

## 44. Implementation Constraints

Follow these constraints throughout Phase 2:

- Preserve the original RAISR reference implementation.
- Preserve existing model compatibility.
- Preserve Phase 1 exact conversion behavior.
- Separate dataset changes from algorithm changes.
- Separate feature calibration from filter solving.
- Separate feature domain from hash granularity where practical.
- Separate regularization effects from dataset-size effects.
- Use independent validation and test sets.
- Do not tune on external test benchmarks.
- Avoid unbounded memory allocations.
- Avoid redundant training accumulation.
- Avoid hidden sample weighting.
- Avoid silent fallback behavior.
- Avoid invalid filter coefficients.
- Avoid unsupported GPU performance claims.
- Avoid hardcoded machine-specific paths.
- Do not commit large datasets or generated checkpoints.
- Do not introduce unrelated architectural changes.

Prioritize controlled experiments over the number of experiments performed.

## 45. Acceptance Criteria

### 45.1 Infrastructure

- [ ] Existing Phase 0 tests pass.
- [ ] Existing Phase 1 tests pass.
- [ ] Dataset manifests are versioned.
- [ ] Dataset validation is implemented.
- [ ] Data leakage prevention is implemented.
- [ ] Natural-image datasets are supported.
- [ ] Explicit rendered LR/HR pairs are supported.
- [ ] Streaming calibration is implemented.
- [ ] Bounded-memory training is implemented.
- [ ] Parallel accumulation is implemented.
- [ ] Checkpoint recovery is validated.
- [ ] Compatible accumulators can be reused.

### 45.2 Algorithmic Investigation

- [ ] Phase 1 synthetic results are reproduced or discrepancies documented.
- [ ] V4 shared HR feature hashing is implemented.
- [ ] Feature sharing experiments are operational.
- [ ] LR feature-window experiments are operational.
- [ ] V3 7×7 training is supported.
- [ ] Regularized solving is validated.
- [ ] DC-constrained solving is validated.
- [ ] Bilinear-prior regularization is validated.
- [ ] Sparse bucket analysis is implemented.
- [ ] Filter conditioning analysis is implemented.
- [ ] Phase consistency metrics are implemented.
- [ ] First-moment constraints are evaluated on synthetic images.

V5 remains optional unless it is selected as a Phase 3 candidate.

### 45.3 Evaluation

- [ ] Mandatory synthetic experiments are executed.
- [ ] Dataset expansion experiments are supported.
- [ ] Natural-image evaluation is executed when datasets are available.
- [ ] Paired metric differences are reported.
- [ ] Bootstrap confidence intervals are generated.
- [ ] Bucket occupancy and evaluation usage are reported separately.
- [ ] Coefficient magnitude and conditioning are analyzed.
- [ ] Block-boundary artifacts are evaluated.
- [ ] Theoretical GPU costs are documented.
- [ ] Candidate selection is evidence-based.

### 45.4 Platform and Documentation

- [ ] Windows tests pass.
- [ ] Linux tests pass or unavailable validation is explicitly documented.
- [ ] Dataset documentation is complete.
- [ ] Training documentation is complete.
- [ ] Feature ablation documentation is complete.
- [ ] Phase consistency documentation is complete.
- [ ] Phase 2 report is complete.
- [ ] Phase 3 recommendation is complete.

## 46. Completion Policy

Distinguish the following completion levels.

### 46.1 Infrastructure Complete

The training and evaluation infrastructure is implemented, mandatory tests pass, and synthetic end-to-end validation succeeds.

External datasets are not required for this completion level.

### 46.2 Algorithm Investigation Complete

The mandatory controlled experiments have been executed using sufficient independent data to investigate the Phase 1 quality regression.

Remaining uncertainty is documented.

### 46.3 Production Candidate Approved

A specific model configuration has been trained and evaluated on suitable independent natural-image or rendered-image datasets.

It satisfies the selected quality and artifact requirements.

Its model coefficients and metadata are frozen for Phase 3.

Do not describe infrastructure completion as production model approval.

If natural-image datasets are unavailable, complete the infrastructure and synthetic experiments, but explicitly mark production candidate approval as blocked.

## 47. Preparation for Phase 3

Phase 3 will implement HLSL compute shaders.

The Phase 2 deliverables must allow the shader implementation to proceed without making new undocumented algorithmic decisions.

For every selected candidate, provide:

- FP64 master coefficients.
- FP32 runtime coefficients.
- Exact feature definitions.
- Calibrated thresholds.
- Gaussian weights.
- Filter dimensions.
- Hash dimensions.
- Coefficient layout.
- Phase ordering.
- Required halo.
- Color reconstruction rules.
- Golden numerical fixtures.
- Representative input images.
- Expected output images.
- Numerical tolerances.

Preserve separate golden fixtures for:

```text
Feature extraction
Structure tensor calculation
Eigenvalue calculation
Feature hashing
Coefficient indexing
Adaptive filtering
Phase output placement
Color reconstruction
Boundary handling
```

Include cases near feature quantization boundaries.

Provide separate fixed-hash filtering fixtures to isolate shader filtering errors from feature hashing differences.

The HLSL implementation must be able to validate each stage independently.

## 48. Final Deliverables

At the end of Phase 2, provide:

1. Scalable dataset preparation and validation tools.
2. Natural-image and rendered-pair dataset adapters.
3. Streaming feature calibration.
4. Parallel bounded-memory accumulation.
5. Improved checkpoint and resume support.
6. Reusable accumulator artifacts.
7. Filter conditioning diagnostics.
8. Regularized filter solvers.
9. DC and first-moment constrained solvers.
10. Bilinear-prior regularization.
11. V4 shared HR feature implementation.
12. Optional V5 phase-aware LR feature implementation.
13. Hash bucket occupancy diagnostics.
14. Phase consistency evaluation tools.
15. Statistical comparison tools.
16. Reproducible experiment configurations.
17. Executed synthetic and available natural-image experiments.
18. CPU benchmark results.
19. GPU-oriented theoretical cost models.
20. Candidate model packages.
21. Updated golden numerical fixtures.
22. Cross-platform validation results.
23. Phase 2 implementation report.
24. Phase 3 architecture recommendation.

Do not begin production HLSL implementation until the mandatory Phase 2 infrastructure and numerical acceptance criteria have been satisfied.

If the preferred V3 architecture remains outside the quality budget, proceed to Phase 3 only with an explicitly documented safe reference implementation or an approved experimental candidate.

Do not conceal unresolved quality regressions.
