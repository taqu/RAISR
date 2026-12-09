# Phase 1 — Direct LR-Domain Polyphase Filter Implementation

## 1. Objective

Implement and validate a low-resolution-domain polyphase filtering architecture for RAISR, with the ultimate goal of achieving high-performance real-time image super-resolution using HLSL compute shaders.

Phase 0 established the original HR-domain RAISR CPU reference implementation.

Phase 1 must introduce an alternative architecture that directly reconstructs high-resolution pixels from low-resolution image patches without requiring a materialized, initially upscaled luminance image in the final raw-filtering pipeline.

The primary objectives are:

- Reduce the number of filter taps.
- Eliminate unnecessary intermediate image generation.
- Reuse input samples across multiple output pixels.
- Share feature extraction and hash computation across output phases.
- Reduce filter coefficient storage.
- Establish a GPU-friendly coefficient layout.
- Preserve as much reconstruction quality as possible.
- Establish numerical reference data for the future HLSL implementation.

This phase remains CPU-based.

Do not implement HLSL shaders or graphics API integration during Phase 1.

## 2. Reference and Prerequisites

The implementation must build upon the Phase 0 implementation and the original RAISR paper:

**RAISR: Rapid and Accurate Image Super Resolution**

Yaniv Romano, John Isidoro, and Peyman Milanfar.

https://arxiv.org/abs/1606.01299

Before beginning implementation:

1. Review the existing repository structure.
2. Review `docs/phase0_report.md`.
3. Verify the Phase 0 implementation status.
4. Execute the existing unit and integration tests.
5. Verify the canonical HR-domain model format.
6. Verify interpolation and coordinate conventions.
7. Verify gradient, strength, coherence, and hash definitions.
8. Identify reusable components.
9. Record any unresolved Phase 0 issues.

Do not rewrite the Phase 0 reference implementation unnecessarily.

Preserve backward compatibility with existing configurations, models, commands, and evaluation tools.

If Phase 0 contains unresolved numerical correctness issues, resolve them before using it as the reference for Phase 1.

## 3. Scope

### 3.1 In Scope

- Mathematical conversion of HR-domain filters into LR-domain filters.
- Exact bilinear interpolation and convolution fusion.
- Polyphase filter representation.
- Direct LR-domain filter training.
- LR-domain gradient computation.
- LR-domain structure tensor computation.
- Shared feature extraction across four output phases.
- Phase-specific filter coefficients.
- Multi-output least-squares accumulation.
- Multi-output filter solving.
- Scalar and vectorized CPU inference.
- Filter-domain-aware model serialization.
- GPU-oriented logical coefficient layout.
- Filter support analysis.
- Image quality comparison.
- Numerical equivalence testing.
- CPU performance benchmarking.
- Golden reference data generation.
- Technical documentation.

### 3.2 Out of Scope

Do not implement:

- HLSL compute shaders.
- Direct3D 12 integration.
- Vulkan integration.
- FP16 coefficient quantization.
- Integer coefficient quantization.
- Filter symmetry compression.
- Approximate angle computation.
- Wave intrinsics.
- Groupshared memory optimization.
- Temporal accumulation.
- Motion vector processing.
- HDR processing.
- Arbitrary scaling ratios.
- Comprehensive hash-count optimization.
- Automatic selection of production filter sizes.

These features will be addressed in subsequent phases.

Phase 1 may expose configurable filter sizes, but comprehensive performance-quality parameter exploration belongs to Phase 5.

## 4. Development Strategy

Implement the following variants independently.

| Variant | Filter Domain | Feature Domain | Hash Frequency | Filter Generation |
|---|---|---|---|---|
| V0 | HR | HR | Per HR pixel | Original Phase 0 |
| V1 | LR | HR | Per HR pixel | Exact analytical conversion |
| V2 | LR | HR | Per HR pixel | Direct LR training |
| V3 | LR | LR | Per LR pixel | Direct LR training |

### 4.1 V0 — Original RAISR

Preserve the Phase 0 implementation without changing its algorithmic behavior.

Use it as the primary reference for numerical equivalence and image quality evaluation.

### 4.2 V1 — Exact Fused RAISR

Convert existing HR-domain filter coefficients into equivalent LR-domain filter coefficients.

Preserve:

- Original HR-domain feature extraction.
- Original hash quantization.
- Original pixel type classification.
- Original interpolation convention.
- Original filtering behavior.

The purpose of V1 is to validate that bilinear interpolation and subsequent linear filtering can be mathematically combined.

V1 must not require filter retraining.

V1 may still generate an initially upscaled image for feature extraction.

### 4.3 V2 — Direct LR Training with HR Features

Train LR-domain filters directly using corresponding LR patches and HR ground-truth pixels.

Preserve HR-domain feature extraction and phase-specific hash classification.

This variant isolates the quality impact of changing the filter domain and filter support.

V2 may use different hashes for the four output phases associated with a single LR pixel.

### 4.4 V3 — Direct LR Training with Shared LR Features

Compute image features directly in the LR domain.

Use one feature hash per LR pixel to reconstruct four HR output pixels.

This is the primary architecture intended for the future GPU implementation.

V3 must support:

- One input patch per LR pixel.
- One feature hash per LR pixel.
- Four phase-specific output filters.
- Four reconstructed HR pixels.
- No materialized HR luminance intermediate in raw-filtering mode.

V3 is not expected to be numerically equivalent to V0.

It must instead be evaluated using reconstruction quality, artifact analysis, and execution cost.

## 5. Technical Requirements

Continue using the Phase 0 development environment:

- Python 3.11 or later.
- NumPy.
- SciPy.
- Pillow.
- scikit-image.
- pytest.
- uv.

Do not introduce a GPU runtime dependency.

Maintain Windows and Linux compatibility.

### 5.1 Numerical Precision

| Operation | Precision |
|---|---|
| Input image storage | FP32 |
| Feature extraction reference | FP64 |
| Filter transformation | FP64 |
| Training accumulation | FP64 |
| Linear system solving | FP64 |
| Master filter coefficients | FP64 |
| Runtime coefficient export | FP32 |
| Scalar filtering accumulation | FP64 |
| Vectorized reference accumulation | FP64 |
| Output image storage | FP32 |

Preserve FP64 master coefficients for future quantization experiments.

Do not introduce FP16 arithmetic during Phase 1.

## 6. Repository Structure

Extend the existing Phase 0 repository.

The following structure is proposed:

```text
RAISR/
├── configs/
│   ├── original_x2.toml
│   ├── polyphase_exact_x2.toml
│   ├── polyphase_hr_hash_x2.toml
│   ├── polyphase_lr_hash_x2.toml
│   └── polyphase_smoke_test.toml
├── src/
│   └── raisr/
│       ├── ...
│       └── polyphase/
│           ├── __init__.py
│           ├── config.py
│           ├── coordinates.py
│           ├── support.py
│           ├── interpolation_basis.py
│           ├── filter_conversion.py
│           ├── features.py
│           ├── hashing.py
│           ├── patches.py
│           ├── accumulator.py
│           ├── solver.py
│           ├── model.py
│           ├── trainer.py
│           ├── inference.py
│           ├── color.py
│           └── diagnostics.py
├── reference/
│   ├── scalar.py
│   └── polyphase_scalar.py
├── tools/
│   ├── convert_filters.py
│   ├── inspect_polyphase.py
│   ├── analyze_filter_support.py
│   └── compare_models.py
├── benchmarks/
│   ├── benchmark_cpu.py
│   └── benchmark_polyphase.py
├── tests/
│   ├── unit/
│   │   └── polyphase/
│   ├── integration/
│   └── fixtures/
│       └── polyphase_golden/
├── models/
├── outputs/
└── docs/
    ├── polyphase_algorithm.md
    ├── polyphase_coordinates.md
    ├── polyphase_model_format.md
    ├── polyphase_training.md
    ├── polyphase_evaluation.md
    └── phase1_report.md
```

Adapt this structure to the actual repository when necessary.

Avoid duplicating existing functionality that can be reused safely.

In particular, reuse the Phase 0 implementations of:

- Image loading.
- Dataset manifests.
- Color conversion.
- Degradation.
- Metric calculation.
- Checkpoint management.
- Logging.
- Configuration validation.

Keep the original RAISR and polyphase implementations independently selectable.

## 7. Baseline Configuration

### 7.1 Reference Configuration

Preserve the Phase 0 baseline:

| Parameter | Value |
|---|---|
| Upscaling factor | 2× |
| Filter domain | HR |
| Filter size | 11×11 |
| Gradient window | 9×9 HR |
| Angle bins | 24 |
| Strength bins | 3 |
| Coherence bins | 3 |
| Pixel types | 4 |
| Hash buckets | 216 |
| Total phase-specific filters | 864 |

### 7.2 Exact Conversion Configuration

| Parameter | Value |
|---|---|
| Upscaling factor | 2× |
| Filter domain | LR |
| Filter size | Derived from interpolation support |
| Expected maximum support | 7×7 |
| Feature domain | HR |
| Gradient window | Identical to Phase 0 |
| Angle bins | 24 |
| Strength bins | 3 |
| Coherence bins | 3 |
| Pixel types | 4 |
| Training required | No |

The exact support must be derived mathematically rather than hardcoded.

### 7.3 Direct Training Configuration

Use the following initial configuration for V2:

| Parameter | Value |
|---|---|
| Upscaling factor | 2× |
| Filter domain | LR |
| Filter size | 5×5 |
| Feature domain | HR |
| Gradient window | 9×9 HR |
| Angle bins | 24 |
| Strength bins | 3 |
| Coherence bins | 3 |
| Pixel types | 4 |
| Hash buckets | 216 |
| Total phase-specific filters | 864 |

### 7.4 Shared LR Feature Configuration

Use the following initial configuration for V3:

| Parameter | Value |
|---|---|
| Upscaling factor | 2× |
| Filter domain | LR |
| Filter size | 5×5 |
| Feature domain | LR |
| Gradient window | 3×3 LR |
| Gradient operator | Centered finite difference |
| Gradient weighting | Gaussian |
| Angle bins | 24 |
| Strength bins | 3 |
| Coherence bins | 3 |
| Output phases | 4 |
| Hash buckets | 216 |
| Total phase-specific filters | 864 |
| Output pixels per input pixel | 4 |
| Master coefficient precision | FP64 |
| Runtime coefficient precision | FP32 |

Keep the original hash dimensions during the main comparison experiments.

Do not simultaneously reduce the filter size, hash count, coefficient precision, and feature complexity.

The following smaller configuration may be implemented for smoke tests:

```toml
[filter]
domain = "lr"
size = 3

[features]
domain = "lr"
gradient_window = 3
angle_bins = 8
strength_bins = 2
coherence_bins = 2

[upscale]
factor = 2
```

This smoke-test configuration must not replace the primary evaluation profile.

## 8. Coordinate and Pixel Phase Conventions

Reuse the Phase 0 coordinate conventions.

For an LR pixel at coordinate `(x, y)`, reconstruct the following four HR pixels:

```text
P0 = (2x,     2y)
P1 = (2x + 1, 2y)
P2 = (2x,     2y + 1)
P3 = (2x + 1, 2y + 1)
```

The phase mapping is:

```text
+--------+--------+
|   P0   |   P1   |
+--------+--------+
|   P2   |   P3   |
+--------+--------+
```

Use:

```python
phase = phase_y * 2 + phase_x
```

For the inverse mapping:

```python
phase_x = phase & 1
phase_y = phase >> 1
```

Given an HR coordinate:

```python
lr_x = hr_x // 2
lr_y = hr_y // 2

phase_x = hr_x % 2
phase_y = hr_y % 2
```

For half-pixel-aligned interpolation:

```python
sample_x = (hr_x + 0.5) / 2.0 - 0.5
sample_y = (hr_y + 0.5) / 2.0 - 0.5
```

The fractional LR coordinates relative to the associated LR pixel are:

| Phase | X Offset | Y Offset |
|---|---:|---:|
| P0 | -0.25 | -0.25 |
| P1 | +0.25 | -0.25 |
| P2 | -0.25 | +0.25 |
| P3 | +0.25 | +0.25 |

The filter patch center must correspond to the associated LR pixel.

Maintain absolute coordinate conventions when processing tiles and cropped image regions.

Do not allow tile-local coordinates to change output phase selection.

## 9. Mathematical Formulation of Exact Filter Conversion

The original RAISR filtering operation can be expressed as:

```text
H(q) = sum K(k, p, d) * U(q + d)
```

Where:

- `H` is the reconstructed HR image.
- `U` is the initially upscaled image.
- `K` is an original HR-domain filter.
- `k` is the feature hash.
- `p` is the pixel phase.
- `d` is an HR filter tap offset.
- `q` is the HR output coordinate.

Bilinear interpolation can be represented as a weighted sum of LR samples:

```text
U(q) = sum B(q, i) * L(i)
```

Where:

- `L` is the LR image.
- `B` is the bilinear interpolation basis.

Substituting the interpolation expression into the filtering expression gives:

```text
H(q) = sum_d K(k, p, d) * sum_i B(q + d, i) * L(i)
```

Reordering the sums:

```text
H(q) = sum_i W(k, p, i) * L(i)
```

Where:

```text
W(k, p, i) = sum_d K(k, p, d) * B(q + d, i)
```

Therefore, the initial bilinear interpolation and subsequent linear filtering can be combined into a single LR-domain linear filter for each fixed hash and output phase.

This equivalence applies to the linear filtering operation.

It does not imply that the nonlinear RAISR feature extraction, hash selection, Census blending, or back projection operations can be removed without changing the algorithm.

## 10. Exact LR Filter Support

Do not assume that an 11×11 HR filter can always be converted exactly into a 5×5 LR filter.

For the Phase 0 half-pixel interpolation convention, the relative LR sampling coordinate along one axis is:

```python
s = (phase + offset + 0.5) / 2.0 - 0.5
```

Where:

```text
phase  = 0 or 1
offset = -5 through +5
```

For phase 0:

```text
Minimum sample coordinate = -2.75
Maximum sample coordinate = +2.25
```

For phase 1:

```text
Minimum sample coordinate = -2.25
Maximum sample coordinate = +2.75
```

Because bilinear interpolation accesses neighboring integer coordinates, both phases may require LR samples within:

```text
-3 through +3
```

Therefore, the maximum required support is:

```text
7 × 7 LR samples
```

Implement a general support derivation function:

```python
def derive_lr_support(
    hr_filter_size: int,
    scale: int,
    interpolation: str,
    coordinate_convention: str,
):
    ...
```

The function must determine:

- Minimum LR tap offset.
- Maximum LR tap offset.
- Required filter width.
- Required filter height.
- Per-phase support.
- Unified support across phases.

The exact conversion path must preserve all nonzero contributions.

Do not truncate coefficients in V1.

A smaller kernel must be treated as an approximation or a separately trained filter.

## 11. Exact Filter Conversion Implementation

Implement an FP64 filter conversion algorithm.

The following pseudocode illustrates the required behavior:

```python
def convert_hr_filter_to_lr(
    hr_filter,
    phase_x,
    phase_y,
    lr_radius,
    scale=2,
):
    lr_size = lr_radius * 2 + 1

    result = np.zeros(
        (lr_size, lr_size),
        dtype=np.float64,
    )

    hr_radius = hr_filter.shape[0] // 2

    for dy in range(-hr_radius, hr_radius + 1):
        for dx in range(-hr_radius, hr_radius + 1):
            h = hr_filter[
                dy + hr_radius,
                dx + hr_radius,
            ]

            sx = (
                (phase_x + dx + 0.5) / scale
                - 0.5
            )

            sy = (
                (phase_y + dy + 0.5) / scale
                - 0.5
            )

            ix = math.floor(sx)
            iy = math.floor(sy)

            fx = sx - ix
            fy = sy - iy

            contributions = (
                (ix,     iy,     (1-fx) * (1-fy)),
                (ix + 1, iy,     fx * (1-fy)),
                (ix,     iy + 1, (1-fx) * fy),
                (ix + 1, iy + 1, fx * fy),
            )

            for ox, oy, w in contributions:
                tx = ox + lr_radius
                ty = oy + lr_radius

                if w == 0.0:
                    continue

                if not (
                    0 <= tx < lr_size
                    and 0 <= ty < lr_size
                ):
                    raise ValueError(
                        "Insufficient LR filter support"
                    )

                result[ty, tx] += h * w

    return result
```

Use the actual Phase 0 interpolation convention.

If Phase 0 uses a different coordinate mapping, derive the conversion accordingly.

The example above must not override a previously validated coordinate convention.

### 11.1 Conversion Requirements

The conversion tool must:

- Load a Phase 0 model.
- Read its interpolation metadata.
- Validate its filter domain.
- Derive the required LR support.
- Convert every filter independently.
- Preserve hash indices.
- Preserve pixel phase indices.
- Preserve FP64 master coefficients.
- Generate conversion statistics.
- Serialize the converted model.
- Record the source model fingerprint.

Reject unsupported interpolation operators.

Do not silently approximate unsupported interpolation methods.

### 11.2 Coefficient Sum Preservation

Bilinear interpolation weights sum to one.

Consequently, exact filter conversion must preserve the original coefficient sum:

```text
sum(W_lr) = sum(K_hr)
```

Validate this property for every converted filter.

The conversion must not introduce DC normalization when the original filter does not preserve DC.

### 11.3 Boundary Handling

The equivalence derivation must account for image boundaries.

Validate that:

- The LR interpolation boundary policy matches Phase 0.
- HR patch boundary handling is reproduced.
- No intermediate clamping or quantization invalidates the linear transformation.
- Border pixels are evaluated independently from interior pixels.

If exact equivalence cannot be achieved at boundaries using a single position-independent LR filter, implement a documented boundary-specific reference path.

Do not silently ignore boundary errors.

## 12. Exact Conversion Validation

Validate V1 against V0 using identical feature hash maps.

Use both synthetic and trained filter banks.

Required test inputs:

- Identity filters.
- Normalized random filters.
- Non-normalized random filters.
- Filters containing negative coefficients.
- Impulse filters at every HR tap position.
- Trained Phase 0 filters.
- Constant images.
- Gradient images.
- Checkerboard images.
- Random images.
- Single-pixel LR images.
- Odd-sized LR images.

### 12.1 Mathematical Oracle

Implement an independent scalar oracle that evaluates bilinear interpolation and HR filtering directly in FP64 without intermediate FP32 rounding.

Compare this oracle against exact LR-domain filtering.

Initial acceptance tolerance:

```text
atol = 1e-10
rtol = 1e-8
```

### 12.2 Phase 0 Runtime Comparison

Compare the exact converted model against the actual Phase 0 runtime.

If Phase 0 stores an intermediate image in FP32, small numerical differences may occur due to intermediate rounding.

Use the initial runtime tolerance:

```text
atol = 1e-5
rtol = 1e-5
```

Record the maximum and mean absolute errors.

If a test fails, investigate the cause rather than simply increasing the tolerance.

### 12.3 Hash Map Isolation

Perform equivalence testing using a fixed externally supplied HR hash map.

This isolates the linear filtering transformation from feature extraction and quantization behavior.

After validating filtering equivalence, validate the complete V1 pipeline.

## 13. Direct LR-Domain Filter Training

Implement a separate training pipeline that learns LR-domain filters directly.

Do not derive these filters by cropping converted HR-domain filters.

For each LR coordinate `(x, y)`, extract an LR neighborhood:

```text
X = [
    L(x-r, y-r),
    ...,
    L(x+r, y+r)
]
```

For a 5×5 filter:

```text
X.shape = (25,)
```

Read the corresponding four HR ground-truth values:

```text
Y = [
    H(2x,     2y),
    H(2x + 1, 2y),
    H(2x,     2y + 1),
    H(2x + 1, 2y + 1)
]
```

Therefore:

```text
Y.shape = (4,)
```

The training procedure differs depending on whether the model uses independent HR hashes or a shared LR hash.

### 13.1 V2 Training

For V2:

1. Generate the initially upscaled HR image.
2. Compute the original HR feature map.
3. Extract one LR patch.
4. Read the four HR targets.
5. Read the corresponding four HR hashes.
6. Assign each phase-specific sample to its own filter bucket.

The four phases may select different feature hashes.

Maintain independent normal equations for each combination of hash and phase.

```text
Q.shape = (hash_count, 4, taps, taps)
V.shape = (hash_count, 4, taps)
```

### 13.2 V3 Training

For V3:

1. Compute the feature map directly from the LR image.
2. Extract one LR patch.
3. Determine one shared feature hash.
4. Read four corresponding HR targets.
5. Accumulate all four output phases simultaneously.

The four output phases share the same input matrix and feature hash.

Use a multi-output least-squares formulation.

## 14. LR-Domain Feature Extraction

Implement LR-domain feature extraction independently from the original HR feature extraction path.

The LR feature extractor must support:

- Horizontal gradient.
- Vertical gradient.
- Structure tensor.
- Dominant gradient orientation.
- Structure strength.
- Coherence.
- Feature hash quantization.

Use the same mathematical definitions as the Phase 0 baseline.

Do not introduce approximate angle computation or simplified coherence formulas.

### 14.1 Gradient Computation

Use centered finite differences as the initial LR gradient operator:

```text
Gx(x, y) = (L(x+1, y) - L(x-1, y)) / 2

Gy(x, y) = (L(x, y+1) - L(x, y-1)) / 2
```

Reuse the Phase 0 implementation where appropriate.

### 14.2 Structure Tensor

Use a configurable local gradient weighting window.

The initial LR profile uses a normalized 3×3 Gaussian window.

```text
A = sum(w * Gx * Gx)
B = sum(w * Gx * Gy)
C = sum(w * Gy * Gy)
```

Compute the structure tensor:

```text
J = | A  B |
    | B  C |
```

Use the original analytical eigenvalue computation.

```text
D = sqrt((A-C)^2 + 4*B^2)

lambda1 = (A+C+D) / 2

lambda2 = (A+C-D) / 2
```

Use the original feature definitions, including:

```text
theta = 0.5 * atan2(2*B, A-C)
```

Normalize theta to `[0, PI)`.

Preserve the Phase 0 definition of strength.

Use the original coherence expression:

```text
coherence =
    (sqrt(lambda1) - sqrt(lambda2))
    /
    (sqrt(lambda1) + sqrt(lambda2))
```

Handle flat regions deterministically.

### 14.3 Gradient Window Selection

Support at least:

```text
3×3 LR
5×5 LR
```

The 3×3 LR gradient window is the initial GPU-oriented candidate.

With centered finite differences, a 3×3 gradient window requires a 5×5 LR input neighborhood.

This allows the feature extractor and the 5×5 adaptive filter to share the same input samples in the future HLSL implementation.

A 5×5 gradient window requires a 7×7 LR neighborhood.

Keep the feature window independent from the filter size.

Do not perform comprehensive gradient-window optimization during this phase.

## 15. LR Feature Threshold Calibration

Do not blindly reuse HR-domain strength thresholds for LR-domain gradients.

The feature distributions may change because of:

- Different spatial sampling intervals.
- Initial interpolation smoothing.
- Different gradient windows.
- Different Gaussian weighting.
- Image degradation characteristics.
- Differences between rendered LR images and downsampled images.

Implement a calibration tool that measures feature distributions from the training dataset.

Support:

- Explicit fixed thresholds.
- Quantile-based threshold initialization.
- User-provided threshold files.

Quantile-based initialization must account for flat regions and repeated feature values.

The default procedure must produce strictly increasing, finite thresholds or fail with a clear diagnostic.

Calibration must use training data only.

Do not derive thresholds from validation or test images.

Once calibrated, freeze the thresholds in the model metadata.

Inference must never recompute thresholds from the input image.

### 15.1 Required Calibration Statistics

Report:

- Strength minimum.
- Strength maximum.
- Strength mean.
- Strength percentiles.
- Coherence distribution.
- Angle distribution.
- Flat-region ratio.
- Per-bin occupancy.
- Combined hash occupancy.

Generate histograms for both HR-domain and LR-domain features.

For the main V2 versus V3 comparison, retain the same number of bins but permit domain-specific calibrated thresholds.

Document this difference explicitly.

## 16. Shared Feature Hash

For V3, compute exactly one feature hash per LR pixel.

Preserve the canonical hash layout:

```python
hash_id = (
    (angle_bin * strength_bins + strength_bin)
    * coherence_bins
    + coherence_bin
)
```

For the primary configuration:

```text
24 × 3 × 3 = 216 hash buckets
```

Each hash bucket contains four output-phase filters.

```text
216 × 4 = 864 phase-specific filters
```

The phase is not part of the shared feature extraction.

It only selects the appropriate output coefficients.

Do not compute four separate hashes in the V3 inference path.

Instrument the implementation so that the number of feature evaluations can be verified.

For an LR image containing `N` pixels:

```text
V0 feature evaluations: 4N
V3 feature evaluations: N
```

This represents a theoretical 75% reduction in the number of feature evaluations.

It does not directly imply a 75% reduction in total feature extraction time.

## 17. Multi-Output Least-Squares Accumulation

For V3, define:

```text
X.shape = (N, taps)
Y.shape = (N, 4)
```

Where each row of X is an LR patch and each row of Y contains four HR output values.

The objective is:

```text
minimize ||XW - Y||²
```

The coefficient matrix is:

```text
W.shape = (taps, 4)
```

For each hash bucket, accumulate:

```text
Q = XᵀX
V = XᵀY
```

The accumulator layout is:

```text
Q.shape      = (hash_count, taps, taps)
V.shape      = (hash_count, taps, 4)
counts.shape = (hash_count,)
```

Use FP64 accumulation.

Example:

```python
def accumulate(
    hash_id,
    patches,
    targets,
    Q,
    V,
    counts,
):
    X = np.asarray(
        patches,
        dtype=np.float64,
    )

    Y = np.asarray(
        targets,
        dtype=np.float64,
    )

    Q[hash_id] += X.T @ X
    V[hash_id] += X.T @ Y

    counts[hash_id] += X.shape[0]
```

Maintain additional target statistics:

```text
target_square_sum.shape = (hash_count, 4)
```

This allows the training residual to be calculated independently for each phase.

### 17.1 Memory Requirements

For the default configuration:

```text
Hash buckets = 216
Filter taps  = 25
Output phases = 4
```

The Q matrix contains:

```text
216 × 25 × 25 = 135,000 FP64 values
```

The V matrix contains:

```text
216 × 25 × 4 = 21,600 FP64 values
```

The combined theoretical storage is approximately:

```text
Q: 1.03 MiB
V: 0.16 MiB

Total: 1.19 MiB
```

This excludes statistics and temporary buffers.

Compared with the Phase 0 dense accumulator, this substantially reduces persistent training memory requirements.

### 17.2 Bounded-Memory Processing

Do not materialize every LR patch in the complete training dataset.

Use bounded batches, strips, or tiles.

Training memory must be independent of the total dataset size.

Expose the same training limits and checkpoint options as Phase 0.

## 18. Multi-Output Filter Solving

Solve:

```text
QW = V
```

Where W contains four phase-specific filters.

Use a matrix right-hand side rather than solving four independent systems when the selected numerical solver supports it.

Do not explicitly invert Q.

Support:

- Unconstrained least squares.
- Regularized least squares.
- DC-constrained least squares.
- Deterministic sparse-bucket fallback.

Reuse validated Phase 0 solver functionality where possible.

### 18.1 Regularization

Support:

```text
(Q + alpha * I)W = V
```

Use optional scale-aware regularization:

```python
scale = max(
    np.trace(Q) / taps,
    epsilon,
)

A = Q + regularization * scale * np.eye(taps)
```

The regularization strength must be configurable.

Do not assume a single regularization value is optimal for all filter sizes.

### 18.2 DC Preservation

Support the following constraint independently for each output phase:

```text
sum(W[:, phase]) = 1
```

A multi-output constrained solution may be implemented as:

```python
def solve_dc_constrained(Q, V, regularization):
    taps = Q.shape[0]

    scale = max(
        np.trace(Q) / taps,
        1e-12,
    )

    A = (
        Q
        + regularization
        * scale
        * np.eye(taps)
    )

    ones = np.ones((taps, 1))

    W = np.linalg.solve(A, V)
    Z = np.linalg.solve(A, ones)

    correction = (
        1.0 - ones.T @ W
    ) / (ones.T @ Z)

    return W + Z @ correction
```

Handle singular and poorly conditioned systems explicitly.

The code above illustrates the constrained solution for an invertible regularized system.

Do not use it without an appropriate numerical fallback policy.

### 18.3 Sparse Bucket Fallback

Use a deterministic fallback hierarchy:

1. Exact feature hash.
2. Same angle and strength, pooled across coherence.
3. Same angle, pooled across strength and coherence.
4. Global pooled filter.
5. Phase-specific bilinear interpolation filter.

Pool normal equations and target statistics rather than averaging solved coefficients arbitrarily.

For V2, preserve independent phase-specific fallback statistics.

For V3, preserve the multi-output matrix structure.

### 18.4 Bilinear Fallback

Do not use a single center-tap identity filter as the default final fallback for all four LR-domain output phases.

Such a filter would reproduce nearest-neighbor upscaling.

Instead, construct phase-specific bilinear interpolation filters.

For P0 under the half-pixel coordinate convention:

```text
+--------+--------+
| 0.0625 | 0.1875 |
+--------+--------+
| 0.1875 | 0.5625 |
+--------+--------+
```

The support covers offsets:

```text
X: -1, 0
Y: -1, 0
```

Construct the other three phase filters from their corresponding sampling coordinates.

Embed these weights into the configured LR kernel.

Validate that the bilinear fallback reproduces the Phase 0 interpolation output.

### 18.5 Solver Diagnostics

Record per hash and per phase:

- Training sample count.
- Coefficient sum.
- Minimum coefficient.
- Maximum coefficient.
- L1 norm.
- L2 norm.
- Numerical rank.
- Estimated condition number.
- Training residual.
- Solver type.
- Regularization strength.
- Fallback source.

Reject models containing non-finite coefficients.

## 19. Polyphase Coefficient Layout

The primary V3 runtime coefficient layout must be:

```text
weights[hash_id][tap_id][phase]
```

For the default configuration:

```text
weights.shape = (216, 25, 4)
```

Each filter tap contains four output-phase coefficients:

```text
tap = {
    weight_p0,
    weight_p1,
    weight_p2,
    weight_p3
}
```

This layout is selected to support the future HLSL implementation.

A conceptual runtime representation is:

```hlsl
struct FilterTap
{
    float4 weights;
};
```

Do not implement the actual GPU buffer or shader during Phase 1.

### 19.1 Flattened Index

The flattened coefficient index must be:

```python
index = (
    (hash_id * tap_count + tap_id)
    * phase_count
    + phase
)
```

Use:

```text
phase_count = 4
```

Tap ordering must be row-major:

```python
tap_id = tap_y * filter_size + tap_x
```

### 19.2 Alternative Views

Support inspection and conversion to:

```text
weights[hash_id][phase][tap_id]
```

And:

```text
weights[
    angle_bin,
    strength_bin,
    coherence_bin,
    phase,
    tap_y,
    tap_x
]
```

These alternative layouts must preserve coefficient ordering exactly.

The canonical V3 exported runtime layout remains:

```text
[hash][tap][phase]
```

### 19.3 Coefficient Storage

For 216 hash buckets and four output phases:

| Filter Size | Coefficients | FP64 | FP32 | Future FP16 |
|---|---:|---:|---:|---:|
| 3×3 LR | 7,776 | 60.75 KiB | 30.38 KiB | 15.19 KiB |
| 5×5 LR | 21,600 | 168.75 KiB | 84.38 KiB | 42.19 KiB |
| 7×7 LR | 42,336 | 330.75 KiB | 165.38 KiB | 82.69 KiB |
| 11×11 HR | 104,544 | 816.75 KiB | 408.38 KiB | 204.19 KiB |

FP16 values are theoretical storage estimates only.

Do not implement FP16 coefficient export during this phase.

## 20. Polyphase Inference Pipeline

Implement the V3 raw-filtering pipeline as follows:

```text
LR RGB Input
     |
     v
LR Color Conversion
     |
     +------------------------+
     |                        |
     v                        v
LR Structure Tensor       LR Image Patch
     |                        |
     v                        |
LR Feature Hash               |
     |                        |
     +-----------+------------+
                 |
                 v
       Multi-Output Filtering
                 |
                 v
        Four HR Luma Values
                 |
                 v
       HR Color Reconstruction
                 |
                 v
             HR Output
```

Do not generate an initially upscaled luminance image in the V3 raw-filtering path.

The LR image and the final HR output must be sufficient for adaptive luminance reconstruction, together with model coefficients and LR feature information.

CPU-side temporary feature arrays are permitted.

Do not claim that the CPU implementation already satisfies the future single-dispatch GPU memory requirements.

### 20.1 Scalar Reference

Implement:

```python
def apply_polyphase_filter(
    patch,
    hash_id,
    weights,
):
    result = np.zeros(
        4,
        dtype=np.float64,
    )

    for tap_id in range(len(patch)):
        sample = float(patch[tap_id])

        for phase in range(4):
            result[phase] += (
                sample
                * weights[
                    hash_id,
                    tap_id,
                    phase,
                ]
            )

    return result
```

Write the four results to:

```python
output[2*y,     2*x]     = result[0]
output[2*y,     2*x + 1] = result[1]
output[2*y + 1, 2*x]     = result[2]
output[2*y + 1, 2*x + 1] = result[3]
```

Preserve a readable scalar implementation for future shader validation.

### 20.2 Vectorized Inference

Implement a bounded-memory vectorized path.

Possible approaches include:

- Grouping patches by feature hash.
- Batched matrix multiplication.
- NumPy `einsum`.
- Strip-based processing.
- Tile-based processing.

Do not allocate an unrestricted per-pixel coefficient tensor.

For example, avoid materializing:

```text
[image_height][image_width][25][4]
```

for a complete large image.

Use configurable batching limits.

The scalar and vectorized paths must produce equivalent numerical results.

### 20.3 V1 and V2 Inference

V1 and V2 retain independent HR feature hashes for each output phase.

They must not accidentally reuse the V3 shared-hash implementation.

Their inference logic must select:

```text
weights[hash_for_phase][tap][phase]
```

for each output phase.

This distinction must be explicit in the model metadata and inference dispatcher.

## 21. Color Reconstruction

Preserve the Phase 0 color space and normalization conventions.

For V3:

1. Convert LR RGB into luminance and chrominance.
2. Reconstruct four HR luminance values using the adaptive filter.
3. Obtain four phase-specific bilinear chrominance values.
4. Reconstruct the four HR RGB pixels.
5. Apply the configured output range policy.

Do not allocate a full HR chrominance intermediate unless required by the selected CPU backend.

Implement an independent phase-specific bilinear sampling function for color reconstruction.

Verify its output against the existing Phase 0 bilinear interpolation implementation.

The future HLSL implementation should be able to reuse the four phase coordinates for both luminance reconstruction and chrominance interpolation.

Do not change the color representation to YCoCg or linear RGB in the primary comparison experiments.

Such changes would introduce additional variables into the evaluation.

## 22. Census Blending and Back Projection

Maintain compatibility with Phase 0 post-processing operations.

The following inference modes must remain available where applicable:

```text
none
structure
hamming
```

Use raw filtering as the primary Phase 1 comparison mode.

Census blending may require a bilinearly upscaled luminance reference.

Back projection may require additional HR and LR intermediate data.

When these features are enabled:

- Record their execution cost separately.
- Record additional memory allocations.
- Document whether an HR intermediate is generated.
- Preserve the original post-processing behavior.

Do not describe a configuration that materializes these intermediates as an intermediate-free pipeline.

Do not replace Census blending with Neighborhood Clamp during Phase 1.

GPU-oriented artifact suppression will be addressed in Phase 9.

## 23. Model Format Extension

Extend the Phase 0 model format in a backward-compatible manner.

Use NPZ for model storage.

Required model metadata:

```text
model_format_version
algorithm
filter_domain
feature_domain
hash_granularity
filter_generation_method
upscale_factor
filter_size
filter_radius
filter_tap_count
phase_count
phase_layout
coefficient_layout
coefficient_precision
gradient_operator
gradient_window
gradient_sigma
strength_definition
coherence_definition
angle_bins
strength_thresholds
coherence_thresholds
interpolation
coordinate_convention
boundary_handling
color_space
solver_configuration
training_dataset_fingerprint
training_sample_count
```

Example V3 metadata:

```json
{
  "model_format_version": 2,
  "algorithm": "raisr_polyphase",
  "filter_domain": "lr",
  "feature_domain": "lr",
  "hash_granularity": "lr_pixel",
  "filter_generation_method": "direct_training",
  "upscale_factor": 2,
  "filter_size": 5,
  "filter_radius": 2,
  "filter_tap_count": 25,
  "phase_count": 4,
  "phase_layout": "row_major_2x2",
  "coefficient_layout": "hash_tap_phase",
  "coefficient_precision": "float64",
  "gradient_window": 3,
  "angle_bins": 24,
  "strength_bins": 3,
  "coherence_bins": 3,
  "interpolation": "bilinear",
  "coordinate_convention": "half_pixel",
  "boundary_handling": "clamp_to_edge"
}
```

The example is illustrative and omits some required metadata fields.

For converted models, additionally store:

```text
source_model_fingerprint
source_filter_size
source_interpolation
conversion_method
derived_filter_support
```

The model loader must dispatch to the correct inference path using explicit metadata.

Do not infer model type solely from coefficient array dimensions.

## 24. Checkpointing

Extend checkpoint support to V2 and V3 training.

A checkpoint must include:

- Model variant.
- Filter size.
- Feature domain.
- Hash configuration.
- Q matrices.
- V matrices.
- Sample counts.
- Target statistics.
- Calibrated thresholds.
- Dataset manifest fingerprint.
- Completed image identifiers.
- Random generator state.
- Checkpoint format version.

Reject checkpoints with incompatible:

- Filter domains.
- Feature domains.
- Hash granularity.
- Filter sizes.
- Threshold definitions.
- Coordinate conventions.
- Dataset fingerprints.
- Accumulator layouts.

Resume operations must not recalibrate thresholds implicitly.

Do not duplicate training samples after resuming.

## 25. Command-Line Interface

Extend the existing `raisr` CLI.

The exact option syntax may be adapted to the existing Phase 0 CLI, provided all required functionality remains available.

### 25.1 Convert an Existing HR Model

```bash
uv run raisr convert-model \
    --input models/raisr_original_x2.npz \
    --output models/raisr_exact_lr_x2.npz \
    --method exact-polyphase
```

### 25.2 Analyze Filter Support

```bash
uv run raisr analyze-support \
    --model models/raisr_original_x2.npz \
    --output outputs/filter_support
```

Report derived support, coefficient distributions, and phase-specific support maps.

### 25.3 Calibrate LR Feature Thresholds

```bash
uv run raisr calibrate \
    --dataset datasets/prepared/train \
    --config configs/polyphase_lr_hash_x2.toml \
    --output outputs/lr_thresholds.json
```

### 25.4 Train V2

```bash
uv run raisr train \
    --dataset datasets/prepared/train \
    --config configs/polyphase_hr_hash_x2.toml \
    --output models/raisr_polyphase_hr_hash.npz
```

### 25.5 Train V3

```bash
uv run raisr train \
    --dataset datasets/prepared/train \
    --config configs/polyphase_lr_hash_x2.toml \
    --thresholds outputs/lr_thresholds.json \
    --output models/raisr_polyphase_lr_hash.npz
```

### 25.6 Run Inference

```bash
uv run raisr upscale \
    --input input.png \
    --model models/raisr_polyphase_lr_hash.npz \
    --output outputs/polyphase.png \
    --backend vectorized \
    --blend none
```

### 25.7 Compare Models

```bash
uv run raisr compare-models \
    --dataset datasets/prepared/test \
    --models \
        models/raisr_original_x2.npz \
        models/raisr_exact_lr_x2.npz \
        models/raisr_polyphase_hr_hash.npz \
        models/raisr_polyphase_lr_hash.npz \
    --output outputs/phase1_comparison
```

### 25.8 Validate Exact Conversion

```bash
uv run raisr validate-conversion \
    --source models/raisr_original_x2.npz \
    --converted models/raisr_exact_lr_x2.npz \
    --dataset datasets/prepared/test \
    --output outputs/conversion_validation
```

### 25.9 Inspect Model

```bash
uv run raisr inspect \
    --model models/raisr_polyphase_lr_hash.npz
```

Display:

- Filter domain.
- Feature domain.
- Hash granularity.
- Filter size.
- Coefficient layout.
- Coefficient precision.
- Coefficient storage size.
- Hash occupancy.
- Phase statistics.
- Sparse bucket fallback usage.

All commands must provide meaningful help output and return nonzero exit codes on failure.

## 26. Evaluation Strategy

Use the same datasets, degradation settings, color conventions, and evaluation metrics established during Phase 0.

Do not change the Phase 0 model or evaluation dataset to improve Phase 1 comparison results.

### 26.1 Mandatory Comparisons

| Experiment | Variant | Filter Size | Feature Domain |
|---|---|---|---|
| E0 | Bilinear | N/A | N/A |
| E1 | Bicubic | N/A | N/A |
| E2 | V0 Original RAISR | 11×11 HR | HR |
| E3 | V1 Exact Conversion | Derived LR support | HR |
| E4 | V2 Direct Training | 7×7 LR | HR |
| E5 | V2 Direct Training | 5×5 LR | HR |
| E6 | V3 Shared Hash | 5×5 LR | LR |
| E7 | V3 Shared Hash | 3×3 LR | LR |

The purpose of E7 is to provide an initial lower-cost reference point.

Do not perform an exhaustive parameter sweep.

### 26.2 Isolated Comparisons

Interpret the comparisons as follows:

- E2 versus E3: mathematical equivalence of interpolation fusion.
- E3 versus E4: effect of direct filter training at comparable support.
- E4 versus E5: effect of reducing LR filter support.
- E5 versus E6: effect of LR-domain shared feature extraction.
- E6 versus E7: initial sensitivity to reduced filter size.

Keep other parameters fixed whenever possible.

Record any remaining differences, including threshold calibration and regularization settings.

### 26.3 Image Quality Metrics

Report:

- Luminance PSNR.
- RGB PSNR.
- Luminance SSIM.
- RGB SSIM, using documented channel handling.
- Mean absolute error.
- Root mean squared error.
- Maximum absolute error.
- Edge-region error.
- Flat-region error.
- Overshoot magnitude.
- Undershoot magnitude.
- Out-of-range output ratio before final clipping.

Calculate metrics using identical evaluation settings.

Report both full-image and border-cropped results.

Use a shared border exclusion setting when comparing methods.

Do not select a different evaluation crop for each model.

### 26.4 Quality Regression Budget

Use the following provisional targets for the V3 5×5 profile:

```text
Mean luminance PSNR regression versus V0:
    No greater than 0.20 dB

Mean luminance SSIM regression versus V0:
    No greater than 0.005
```

These are initial engineering targets, not guaranteed properties of the algorithm.

Report per-image regressions in addition to aggregate values.

Inspect images with the largest regressions manually or through generated visual comparison artifacts.

Failure to meet the provisional quality budget must be reported.

Do not conceal regressions or modify the evaluation protocol to make a model pass.

If the implementation is numerically correct but does not meet the quality budget, document the results and recommend alternative configurations for later optimization.

## 27. Synthetic Image Evaluation

Reuse the Phase 0 synthetic image generator.

Evaluate at least:

- Constant black, gray, and white images.
- Horizontal and vertical gradients.
- Horizontal and vertical step edges.
- Diagonal edges.
- Thin lines.
- Subpixel-positioned lines.
- Checkerboard patterns.
- Siemens star.
- Zone plate.
- Impulse patterns.
- Random noise.
- Saturated color boundaries.

Pay particular attention to artifacts that may become more visible when four output phases share a feature hash.

### 27.1 Phase Discontinuity

Measure whether the four independently trained phase filters introduce periodic 2×2 artifacts.

Evaluate:

- Constant-image phase consistency.
- Smooth-ramp reconstruction.
- Horizontal phase transitions.
- Vertical phase transitions.
- Differences across adjacent LR reconstruction blocks.
- Periodic patterns in the reconstruction error.

Do not assume that independently solving the four phase filters automatically guarantees phase continuity.

### 27.2 Fine Geometry

Evaluate reconstruction of:

- One-pixel-wide lines.
- Subpixel thin geometry.
- High-contrast diagonal edges.
- Antialiased boundaries.
- Repeating fine textures.

These patterns are particularly important for future real-time rendering applications.

## 28. Filter Support Analysis

Implement a filter support inspection tool.

For each converted 7×7 LR filter, report the distribution of coefficient magnitude and energy.

For the outermost coefficient ring:

```text
outer_l1_ratio =
    sum(abs(outer_coefficients))
    /
    sum(abs(all_coefficients))
```

Also calculate:

```text
outer_l2_ratio =
    sum(outer_coefficients²)
    /
    sum(all_coefficients²)
```

Handle zero-energy filters explicitly.

Generate aggregate statistics weighted by training bucket occupancy.

Analyze the amount of coefficient energy retained within:

```text
3×3 center support
5×5 center support
7×7 full support
```

This analysis may help identify whether smaller LR filters are likely to be effective.

However, coefficient magnitude alone is not sufficient to predict image reconstruction quality.

Do not automatically truncate filters based solely on this analysis.

Directly trained smaller filters must be evaluated against ground truth.

## 29. Performance Analysis

Provide a CPU benchmark for all Phase 1 variants.

Use the same benchmark environment as Phase 0 where possible.

### 29.1 Theoretical Filtering Cost

For each LR pixel, four HR pixels are reconstructed.

| Filter | MACs per HR Pixel | MACs per LR Pixel |
|---|---:|---:|
| 11×11 HR | 121 | 484 |
| 7×7 LR | 49 | 196 |
| 5×5 LR | 25 | 100 |
| 3×3 LR | 9 | 36 |

For 1920×1080 LR input and 3840×2160 HR output:

| Filter | MACs per Frame |
|---|---:|
| 11×11 HR | 1,003,622,400 |
| 7×7 LR | 406,425,600 |
| 5×5 LR | 207,360,000 |
| 3×3 LR | 74,649,600 |

Report theoretical reductions relative to the Phase 0 filtering stage.

These values exclude:

- Feature extraction.
- Hash quantization.
- Memory access.
- Color conversion.
- Interpolation.
- Post-processing.
- Output writes.

Do not present theoretical MAC reductions as measured GPU execution-time improvements.

### 29.2 Benchmark Resolutions

Use:

| LR Input | HR Output |
|---|---|
| 640×360 | 1280×720 |
| 960×540 | 1920×1080 |
| 1920×1080 | 3840×2160 |

### 29.3 Required Measurements

Measure independently:

- Color conversion.
- Initial HR interpolation, where applicable.
- Gradient computation.
- Structure tensor computation.
- Hash quantization.
- LR patch extraction.
- HR patch extraction, where applicable.
- Filter coefficient access.
- Adaptive filtering.
- Output phase interleaving.
- Chrominance reconstruction.
- Census blending.
- Back projection.
- Total inference time.

Report:

- Minimum time.
- Median time.
- 95th percentile time.
- Output megapixels per second.
- Peak process memory.
- Temporary allocation sizes where measurable.
- Model coefficient storage size.
- Number of feature evaluations.
- Number of filtering taps.
- CPU and BLAS configuration.

Exclude image decoding and encoding from core inference measurements.

Use warm-up iterations and repeatable benchmark inputs.

### 29.4 Intermediate Memory Analysis

For each variant, identify:

- Materialized HR luminance images.
- Materialized HR feature maps.
- Materialized LR feature maps.
- Temporary patch buffers.
- Temporary coefficient buffers.
- Output image storage.

For V3 raw-filtering mode, explicitly verify that no initially upscaled HR luminance image is allocated.

Report any temporary buffers introduced by the vectorized CPU implementation.

### 29.5 Future GPU Data Reuse

Calculate theoretical input reuse for processing four phases simultaneously.

For a 5×5 LR filter:

```text
Unique LR samples per output block = 25

Phase-specific coefficients = 25 × 4

Output pixels = 4
```

Compare this with a naive implementation that independently extracts a patch for every HR output pixel.

The intended GPU architecture must reuse each input sample across all four phase accumulators.

Do not claim that NumPy vectorization guarantees equivalent GPU hardware behavior.

## 30. Unit Tests

Implement comprehensive tests for all newly introduced components.

### 30.1 Coordinate Tests

Verify:

- HR-to-LR coordinate mapping.
- LR-to-HR phase mapping.
- Half-pixel offsets.
- Absolute phase handling.
- Tile-boundary behavior.
- Cropped-region behavior.
- Odd LR dimensions.

### 30.2 Filter Support Tests

Verify:

- Exact support derivation.
- Default 11×11 HR to 7×7 LR conversion.
- Per-phase support.
- Rejection of insufficient support.
- Non-square support handling or explicit rejection.
- Unsupported interpolation handling.

### 30.3 Filter Conversion Tests

Verify:

- Identity filter conversion.
- Impulse filter conversion.
- Random filter conversion.
- Negative coefficient handling.
- Coefficient sum preservation.
- All four output phases.
- Interior numerical equivalence.
- Boundary numerical equivalence.

### 30.4 LR Feature Tests

Verify:

- Constant-image behavior.
- Gradient directions.
- Structure tensor correctness.
- Eigenvalue correctness.
- Angle periodicity.
- Strength calculation.
- Coherence calculation.
- Threshold classification.
- Flat-region classification.
- Deterministic feature hashing.

### 30.5 Multi-Output Accumulation Tests

Verify:

- Correct Q matrix dimensions.
- Correct V matrix dimensions.
- Scalar versus batched accumulation.
- Multi-output versus independent per-phase accumulation.
- Sample counts.
- Target statistics.
- Checkpoint round-trip behavior.

### 30.6 Multi-Output Solver Tests

Generate synthetic known coefficient matrices.

Verify that the solver can recover:

```text
W.shape = (taps, 4)
```

Test:

- Unconstrained recovery.
- Regularized recovery.
- Rank-deficient systems.
- Empty buckets.
- Sparse bucket pooling.
- Per-phase DC constraints.
- Non-finite input rejection.
- Bilinear fallback.

### 30.7 Layout Tests

Verify:

- Hash-major indexing.
- Tap-major indexing.
- Phase ordering.
- Flattened coefficient ordering.
- Conversion between supported views.
- Serialization round trips.
- FP64-to-FP32 coefficient export.

### 30.8 Inference Tests

Verify:

- Scalar versus vectorized inference.
- Correct output dimensions.
- Correct output phase placement.
- Bilinear fallback equivalence.
- Tile-size independence.
- Boundary handling.
- Single-pixel input.
- No invalid output values.
- No materialized initial HR luminance image in the V3 raw path.

### 30.9 Model Compatibility Tests

Verify:

- Existing Phase 0 models still load.
- V1 models select the correct backend.
- V2 models select independent HR hash processing.
- V3 models select shared LR hash processing.
- Invalid metadata is rejected.
- Incompatible coefficient layouts are rejected.

## 31. Golden Reference Data

Generate deterministic golden data for future C++ and HLSL implementations.

Use the independent scalar V3 reference implementation.

The proposed fixture structure is:

```text
tests/fixtures/polyphase_golden/
├── metadata.json
├── input_lr_rgb.npy
├── input_lr_luma.npy
├── gradient_x.npy
├── gradient_y.npy
├── structure_tensor.npy
├── eigenvalues.npy
├── angle.npy
├── strength.npy
├── coherence.npy
├── angle_bin.npy
├── strength_bin.npy
├── coherence_bin.npy
├── hash.npy
├── selected_patches.npy
├── weights_fp64.npy
├── weights_fp32.npy
├── output_phases.npy
├── output_hr_luma.npy
├── output_hr_rgb.npy
└── boundary_cases/
```

The output phase tensor must use:

```text
output_phases[y][x][phase]
```

Record the exact mapping from the phase tensor to the final HR image.

Include golden cases for:

- Constant images.
- Horizontal edges.
- Vertical edges.
- Diagonal edges.
- Random images.
- Boundary pixels.
- Nearly isotropic structure tensors.
- Feature values near quantization thresholds.
- Nontrivial phase-specific filters.

Store selected patch coordinates rather than materializing unnecessary large patch tensors.

### 31.1 Numerical Tolerances

Use the following initial tolerances:

| Comparison | Requirement |
|---|---|
| Coordinate mapping | Exact |
| Phase indexing | Exact |
| Hash indices | Exact for unambiguous cases |
| Coefficient ordering | Exact |
| Exact conversion FP64 oracle | `atol=1e-10`, `rtol=1e-8` |
| FP64 scalar/vectorized output | `atol=1e-10`, `rtol=1e-8` |
| FP32 runtime comparison | `atol=1e-5`, `rtol=1e-5` |
| DC-constrained coefficient sum | Error ≤ 1e-10 in FP64 |
| Conversion coefficient sum | Scale-aware FP64 tolerance |

Define separate handling for degenerate orientations and feature values close to quantization boundaries.

Do not hide unexpected hash differences by excluding all difficult samples.

Record boundary-sensitive cases explicitly for future GPU parity testing.

## 32. Integration Tests

Implement the following end-to-end tests.

### 32.1 Exact Conversion Integration Test

1. Generate synthetic images.
2. Train a Phase 0 model.
3. Convert the model into the exact LR representation.
4. Run original inference.
5. Run converted inference.
6. Compare output images.
7. Validate coefficient sum preservation.
8. Generate conversion diagnostics.

The test must pass without external datasets.

### 32.2 V2 Training Integration Test

1. Generate synthetic HR/LR image pairs.
2. Compute original HR features.
3. Train LR-domain phase-specific filters.
4. Serialize the model.
5. Reload the model.
6. Run inference.
7. Verify independent phase hash selection.
8. Generate evaluation metrics.

### 32.3 V3 Training Integration Test

1. Generate synthetic HR/LR image pairs.
2. Calibrate LR feature thresholds.
3. Compute LR feature hashes.
4. Accumulate multi-output normal equations.
5. Solve the filter bank.
6. Serialize the model.
7. Reload the model.
8. Run scalar inference.
9. Run vectorized inference.
10. Compare the outputs.
11. Verify one feature evaluation per LR pixel.
12. Verify correct output phase placement.
13. Verify absence of an initial HR luminance intermediate.
14. Generate evaluation artifacts.

### 32.4 Backward Compatibility Test

Execute the complete Phase 0 test suite.

Do not remove or weaken Phase 0 tests to accommodate the new architecture.

## 33. Evaluation Artifacts

Generate the following outputs:

```text
outputs/phase1/
├── conversion/
│   ├── summary.json
│   ├── numerical_errors.csv
│   └── support_analysis.csv
├── calibration/
│   ├── thresholds.json
│   ├── strength_histogram.png
│   ├── coherence_histogram.png
│   └── hash_occupancy.csv
├── training/
│   ├── v2_statistics.json
│   ├── v3_statistics.json
│   └── filter_statistics.csv
├── evaluation/
│   ├── summary.json
│   ├── metrics.csv
│   ├── images/
│   ├── comparisons/
│   ├── phase_error_maps/
│   └── error_maps/
├── benchmarks/
│   ├── results.json
│   ├── results.csv
│   └── memory_analysis.json
└── report.md
```

The report must contain actual results from executed experiments.

Do not generate placeholder benchmark or quality values.

If external datasets are unavailable, run the synthetic experiments and document the limitation.

## 34. Preparation for HLSL Implementation

Design the V3 architecture so that the future HLSL compute shader can implement the following logical execution model:

```text
One thread
    |
    +-- Read one LR neighborhood
    |
    +-- Compute one structure tensor
    |
    +-- Compute one feature hash
    |
    +-- Initialize four accumulators
    |
    +-- For every LR tap:
    |       Load one input value
    |       Load four phase coefficients
    |       Accumulate four outputs
    |
    +-- Reconstruct four RGB pixels
    |
    +-- Write a 2×2 HR output block
```

The conceptual filtering operation is:

```hlsl
float4 result = 0.0;

for (uint tap = 0; tap < TAP_COUNT; ++tap)
{
    float sample = LoadInputTap(tap);
    float4 weights = LoadWeights(hash, tap);

    result = mad(sample, weights, result);
}
```

This code illustrates the intended future execution model.

Do not add a production HLSL implementation during Phase 1.

### 34.1 Required GPU-Oriented Properties

The Phase 1 architecture must support:

- A fixed-size LR patch.
- Compile-time-specializable filter dimensions.
- Four independent output accumulators.
- A single shared feature hash.
- Row-major tap iteration.
- Tap-major phase-interleaved coefficient storage.
- Predictable coefficient indexing.
- Explicit boundary handling.
- Explicit output phase ordering.
- No dependency on a materialized HR luminance image in raw-filtering mode.

### 34.2 Required Halo Analysis

Provide a function that derives the required LR input halo.

For centered finite differences:

```text
gradient_operator_radius = 1

feature_radius =
    gradient_window_radius
    + gradient_operator_radius
```

The required input halo is:

```text
halo = max(filter_radius, feature_radius)
```

For the initial V3 configuration:

```text
filter_radius = 2

gradient_window_radius = 1

feature_radius = 1 + 1 = 2

halo = 2
```

Therefore, a future 8×8 thread group would require a 12×12 input tile for luminance filtering and feature extraction.

This is a design calculation only.

Actual groupshared memory allocation and occupancy optimization are deferred to Phase 6.

## 35. Documentation Requirements

Create or update the following documents.

### 35.1 `docs/polyphase_algorithm.md`

Document:

- Original RAISR filtering.
- Mathematical interpolation fusion.
- Exact LR filter support.
- Direct LR training.
- Polyphase reconstruction.
- Shared feature hashing.
- Differences between V0, V1, V2, and V3.
- Mathematical limitations.

### 35.2 `docs/polyphase_coordinates.md`

Document:

- Pixel-center conventions.
- LR-to-HR coordinate mapping.
- Four output phases.
- Tap offsets.
- Bilinear sampling coordinates.
- Boundary handling.
- Tile handling.
- Required halo size.

### 35.3 `docs/polyphase_model_format.md`

Document:

- Model format version.
- Metadata fields.
- Coefficient layouts.
- Hash ordering.
- Phase ordering.
- Filter tap ordering.
- FP64 master storage.
- FP32 export.
- Backward compatibility.

A future C++ or HLSL implementation must be able to reproduce coefficient indexing without reading the Python implementation.

### 35.4 `docs/polyphase_training.md`

Document:

- Dataset preparation.
- Feature threshold calibration.
- Direct LR training.
- V2 accumulation.
- V3 multi-output accumulation.
- Regularization.
- DC constraints.
- Sparse bucket fallback.
- Checkpoint recovery.

### 35.5 `docs/polyphase_evaluation.md`

Document:

- Evaluation methodology.
- Comparison experiments.
- Quality metrics.
- Phase-specific artifact measurements.
- Benchmark methodology.
- Known limitations.
- Provisional quality targets.

### 35.6 `docs/phase1_report.md`

The final report must include:

1. Implementation summary.
2. Phase 0 compatibility status.
3. Mathematical conversion results.
4. Derived LR filter support.
5. Exact conversion error statistics.
6. Direct training results.
7. LR feature calibration results.
8. Hash occupancy analysis.
9. Image quality comparisons.
10. Phase artifact analysis.
11. CPU benchmark results.
12. Memory consumption.
13. Theoretical GPU operation counts.
14. Test results.
15. Provisional quality target status.
16. Known limitations.
17. Unresolved issues.
18. Recommendations for Phase 2.

Clearly distinguish measured results from theoretical estimates.

## 36. Implementation Constraints

Follow these constraints throughout Phase 1:

- Preserve the Phase 0 reference implementation.
- Do not combine unrelated optimizations prematurely.
- Keep exact conversion separate from direct training.
- Keep HR feature extraction separate from LR feature extraction.
- Preserve numerical precision.
- Preserve coordinate conventions.
- Preserve deterministic behavior.
- Avoid hidden changes to threshold definitions.
- Avoid hidden changes to color conversion.
- Avoid unnecessary intermediate images.
- Avoid unbounded temporary memory allocations.
- Avoid duplicate dataset processing after checkpoint recovery.
- Avoid silent fallback behavior.
- Avoid invalid filter coefficients.
- Avoid hardcoded machine-specific paths.
- Avoid introducing GPU runtime dependencies.
- Do not commit large datasets or generated checkpoints.

Keep all newly introduced components independently testable.

## 37. Acceptance Criteria

### 37.1 Phase 0 Compatibility

- [ ] All existing Phase 0 mandatory tests pass.
- [ ] Existing Phase 0 models remain loadable.
- [ ] Existing Phase 0 inference behavior is preserved.
- [ ] Original evaluation results can be reproduced within the documented numerical reproducibility limits.

### 37.2 Exact Conversion

- [ ] Exact LR filter support is derived correctly.
- [ ] Default 11×11 HR filters convert into 7×7 LR filters under the validated half-pixel convention.
- [ ] All output phases are converted correctly.
- [ ] Converted coefficients preserve the original coefficient sum.
- [ ] Exact conversion passes the FP64 mathematical oracle tests.
- [ ] Boundary behavior is validated.
- [ ] Converted models can be serialized and loaded.
- [ ] Unsupported conversion configurations are rejected.

### 37.3 Direct LR Training

- [ ] V2 direct LR-domain training is implemented.
- [ ] V3 direct LR-domain training is implemented.
- [ ] LR patches are extracted correctly.
- [ ] Four HR targets are associated with each LR pixel.
- [ ] Multi-output accumulation is implemented.
- [ ] Multi-output solving is implemented.
- [ ] Regularized solving is supported.
- [ ] Optional DC-constrained solving is supported.
- [ ] Sparse bucket fallback is deterministic.
- [ ] Phase-specific bilinear fallback is validated.
- [ ] Checkpoint recovery is supported.

### 37.4 LR Feature Extraction

- [ ] LR gradient computation is implemented.
- [ ] LR structure tensor computation is implemented.
- [ ] LR feature thresholds can be calibrated.
- [ ] Calibrated thresholds are serialized.
- [ ] Shared hash selection is implemented.
- [ ] V3 computes one feature hash per LR pixel.
- [ ] V2 retains independent HR feature hashes.

### 37.5 Inference

- [ ] Scalar polyphase inference is implemented.
- [ ] Vectorized polyphase inference is implemented.
- [ ] Scalar and vectorized results agree.
- [ ] Four output phases are reconstructed correctly.
- [ ] Color reconstruction is implemented.
- [ ] Boundary handling is correct.
- [ ] V3 raw filtering does not generate an initial HR luminance image.
- [ ] Existing optional post-processing remains available.
- [ ] No invalid coefficients or output values are generated.

### 37.6 Evaluation

- [ ] Mandatory comparison experiments are supported.
- [ ] Synthetic evaluation experiments are executed.
- [ ] Exact conversion errors are measured.
- [ ] Phase-specific reconstruction artifacts are evaluated.
- [ ] Filter support statistics are generated.
- [ ] CPU benchmark tools are operational.
- [ ] Memory requirements are analyzed.
- [ ] Theoretical operation counts are documented.
- [ ] Provisional image quality targets are evaluated when suitable datasets are available.

### 37.7 Documentation

- [ ] Polyphase mathematical formulation is documented.
- [ ] Coordinate conventions are documented.
- [ ] Model metadata and coefficient ordering are documented.
- [ ] Training procedures are documented.
- [ ] Evaluation methodology is documented.
- [ ] Golden reference data is generated.
- [ ] Future HLSL execution requirements are documented.
- [ ] The Phase 1 report is completed.

## 38. Completion Policy

Distinguish implementation completion from production-profile approval.

Phase 1 implementation is complete when:

- Mandatory functional requirements are satisfied.
- Numerical equivalence requirements are satisfied.
- Mandatory tests pass.
- Synthetic training and inference succeed.
- Required documentation is complete.

The proposed V3 5×5 profile may be approved as a quality baseline only after evaluation on suitable independent natural-image or rendered-image datasets.

If the provisional quality targets are not achieved:

- Do not claim successful quality validation.
- Identify the likely sources of regression.
- Compare the 5×5 and 7×7 alternatives.
- Preserve all working implementations.
- Document recommended future experiments.

Unavailable external datasets must not prevent completion of the implementation and synthetic validation.

However, they must prevent unsupported claims of production image quality.

## 39. Preparation for Phase 2

Phase 2 will expand the training pipeline and dataset infrastructure.

The Phase 1 implementation must therefore provide reusable interfaces for:

- HR/LR paired datasets.
- Synthetic degradation.
- Domain-specific feature calibration.
- Configurable filter support.
- Configurable gradient windows.
- Independent hash configurations.
- Multi-output training.
- Streaming normal equation accumulation.
- Checkpoint recovery.
- Model validation.
- Dataset-independent evaluation.

Do not couple the implementation to a single dataset.

Do not assume that all future LR inputs are generated using bicubic downsampling.

Future datasets may include actual low-resolution rendering outputs paired with higher-resolution reference renders.

Preserve explicit metadata describing how each LR/HR pair was generated.

## 40. Final Deliverables

At the end of Phase 1, provide:

1. Preserved Phase 0 CPU reference implementation.
2. Exact HR-to-LR filter conversion implementation.
3. LR filter support derivation tools.
4. Direct LR training with HR-domain features.
5. Direct LR training with shared LR-domain features.
6. LR feature threshold calibration tools.
7. Multi-output least-squares accumulation.
8. Multi-output filter solving.
9. Polyphase scalar inference.
10. Polyphase vectorized inference.
11. GPU-oriented phase-interleaved coefficient layout.
12. Backward-compatible model serialization.
13. Model conversion and inspection tools.
14. Canonical Phase 1 configurations.
15. Successfully trained synthetic test models.
16. Numerical equivalence tests.
17. Golden reference fixtures.
18. Image quality comparison tools.
19. CPU performance benchmarks.
20. Filter support analysis.
21. Technical documentation.
22. Phase 1 implementation report.

The final report must clearly identify completed work, measured results, theoretical estimates, deferred experiments, and unresolved issues.

Do not begin Phase 2 implementation until the mandatory Phase 1 implementation acceptance criteria have been satisfied.
