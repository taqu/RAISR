# Phase 0 — Original RAISR CPU Reference Implementation

## 1. Objective

Implement a correct, reproducible, and testable CPU reference implementation of RAISR (Rapid and Accurate Image Super-Resolution).

This implementation will serve as the numerical and image-quality reference for subsequent development phases, including:

- Direct low-resolution polyphase filtering.
- HLSL compute shader implementation.
- Filter size reduction.
- Hash bucket reduction.
- FP16 coefficient quantization.
- GPU memory access optimization.
- Real-time rendering integration.
- Temporal stability improvements.

The primary objective of this phase is **algorithmic correctness rather than execution performance**.

Nevertheless, training and inference must be sufficiently efficient to allow practical experiments on a standard desktop workstation.

## 2. Reference Paper

The implementation must be based on the following paper:

**RAISR: Rapid and Accurate Image Super Resolution**

Yaniv Romano, John Isidoro, and Peyman Milanfar.

https://arxiv.org/abs/1606.01299

The coding agent must review the original paper before implementing the algorithm.

Do not substitute the original algorithm with an unofficial simplified implementation without documenting the differences.

Where the paper does not specify an implementation detail sufficiently, make a reasonable engineering decision, document it, and expose it as a configuration parameter when appropriate.

## 3. Scope

### 3.1 In Scope

- Python-based CPU reference implementation.
- Fixed 2× spatial upscaling.
- Low-resolution image generation.
- Initial image interpolation.
- Luminance and chrominance separation.
- Gradient computation.
- Local structure tensor computation.
- Angle, strength, and coherence estimation.
- Hash quantization.
- Pixel type classification.
- Training patch extraction.
- Streaming least-squares accumulation.
- Filter coefficient estimation.
- Adaptive filtering.
- Census Transform-based blending.
- Optional iterative back projection.
- Model serialization and deserialization.
- Image quality evaluation.
- CPU execution time measurement.
- Unit and integration tests.
- Reproducible command-line tools.
- Technical documentation.

### 3.2 Out of Scope

Do not implement the following features during Phase 0:

- HLSL shaders.
- Direct3D 12 integration.
- Vulkan integration.
- Direct LR-domain polyphase filtering.
- Filter symmetry compression.
- FP16 coefficient storage.
- Integer coefficient quantization.
- Approximate angle computation.
- GPU-specific memory layouts.
- Temporal super-resolution.
- Motion vector processing.
- Arbitrary scaling ratios.
- HDR processing.
- Neural network-based super-resolution.

These features will be addressed in later phases.

## 4. Technical Requirements

### 4.1 Development Environment

Use the following technologies:

- Python 3.11 or later.
- NumPy.
- SciPy.
- Pillow.
- scikit-image.
- pytest.
- uv for dependency and environment management.

Additional dependencies may be introduced only when they provide a clear technical benefit.

Do not require PyTorch, TensorFlow, CUDA, or a dedicated GPU.

The implementation must support Windows and Linux.

### 4.2 Numerical Precision

Use the following precision policy:

| Operation | Precision |
|---|---|
| Input image representation | Float32 |
| Reference gradient computation | Float64 |
| Reference structure tensor | Float64 |
| Normal equation accumulation | Float64 |
| Linear system solving | Float64 |
| Master filter coefficients | Float64 |
| Exported runtime coefficients | Float32 |
| Reference convolution accumulation | Float64 |
| Output image representation | Float32 |

Retain the master coefficients in FP64 to allow subsequent precision and quantization experiments.

Do not introduce FP16 arithmetic during this phase.

## 5. Repository Structure

Create or extend the repository using the following structure:

```text
RAISR/
├── pyproject.toml
├── uv.lock
├── README.md
├── .gitignore
├── configs/
│   ├── original_x2.toml
│   └── smoke_test.toml
├── src/
│   └── raisr/
│       ├── __init__.py
│       ├── config.py
│       ├── image_io.py
│       ├── color.py
│       ├── degradation.py
│       ├── interpolation.py
│       ├── gradients.py
│       ├── structure_tensor.py
│       ├── hashing.py
│       ├── pixel_type.py
│       ├── patches.py
│       ├── accumulator.py
│       ├── solver.py
│       ├── filters.py
│       ├── census.py
│       ├── back_projection.py
│       ├── model.py
│       ├── trainer.py
│       ├── inference.py
│       ├── metrics.py
│       └── cli.py
├── reference/
│   └── scalar.py
├── tools/
│   ├── prepare_dataset.py
│   ├── generate_synthetic.py
│   └── inspect_model.py
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
├── datasets/
│   └── README.md
├── models/
│   └── README.md
├── benchmarks/
│   └── benchmark_cpu.py
├── outputs/
└── docs/
    ├── architecture.md
    ├── algorithm.md
    ├── coordinate_conventions.md
    ├── model_format.md
    ├── training.md
    ├── evaluation.md
    └── phase0_report.md
```

Do not overwrite unrelated existing files.

Keep the implementation modular so that individual components can be replaced or optimized in later phases.

## 6. Baseline Configuration

Implement the following initial configuration.

| Parameter | Value |
|---|---|
| Upscaling factor | 2 |
| Filter domain | High-resolution space |
| Filter size | 11×11 |
| Filter radius | 5 |
| Gradient window | 9×9 |
| Gradient weighting | Gaussian |
| Angle bins | 24 |
| Strength bins | 3 |
| Coherence bins | 3 |
| Pixel types | 4 |
| Hash buckets | 216 |
| Total filters | 864 |
| Initial interpolation | Bilinear |
| Filtered channel | Luminance |
| Chrominance interpolation | Bilinear |
| Boundary handling | Clamp-to-edge |
| Census blending | Configurable |
| Back projection | Configurable |

The default configuration is a paper-based reference profile, not a GPU-optimized profile.

The gradient operator, Gaussian standard deviation, strength thresholds, coherence thresholds, regularization parameters, and blending parameters must be explicitly configured and documented.

Verify paper-specific values and their numerical normalization before finalizing the configuration.

Do not reuse thresholds from a different gradient operator or image intensity range without validating their meaning.

### 6.1 Filter Count

The number of feature hash buckets is:

```text
24 × 3 × 3 = 216
```

For 2× upscaling, each bucket contains four phase-specific filters.

```text
216 × 4 = 864 filters
```

Each filter contains 121 coefficients.

```text
864 × 121 = 104,544 coefficients
```

The theoretical coefficient storage requirements are:

```text
FP64: 816.75 KiB
FP32: 408.375 KiB
FP16: 204.1875 KiB
```

FP16 storage is listed for future comparison only.

## 7. Coordinate Conventions

Define all coordinate conventions before implementing training or inference.

Use the following conventions:

- Image origin is the upper-left corner.
- X increases toward the right.
- Y increases toward the bottom.
- NumPy image indexing is `[y, x]`.
- Filter coefficients use row-major ordering.
- The filter center is located at `(radius, radius)`.
- Pixel phase is calculated from absolute HR image coordinates.

For 2× upscaling:

```python
phase_x = x % 2
phase_y = y % 2

pixel_type = phase_y * 2 + phase_x
```

The pixel type mapping must be:

```text
+-----+-----+
|  0  |  1  |
+-----+-----+
|  2  |  3  |
+-----+-----+
```

Define an explicit pixel-center convention for interpolation.

The proposed initial convention is:

```text
lr_x = (hr_x + 0.5) / scale - 0.5
lr_y = (hr_y + 0.5) / scale - 0.5
```

Implement bilinear interpolation explicitly or verify that the selected library reproduces this convention.

Do not depend on undocumented library defaults.

Training, inference, evaluation, and future HLSL implementations must use identical coordinate conventions.

When extracting cropped patches or processing tiles, preserve the absolute pixel phase.

## 8. Image Input and Color Processing

### 8.1 Supported Image Formats

Support at least:

- PNG.
- JPEG.
- BMP.
- TIFF.

The initial implementation targets SDR images.

Normalize 8-bit image samples to the floating-point range `[0, 1]`.

Explicitly document handling of grayscale images, alpha channels, and embedded color profiles.

### 8.2 Luminance and Chrominance

Implement a deterministic RGB-to-luminance/chrominance transformation and its inverse.

Use a documented BT.601-compatible YCbCr transformation as the initial baseline.

For the default SDR profile, operate on gamma-encoded RGB values rather than silently converting the input to linear RGB.

The implementation must:

1. Convert the LR image into luminance and chrominance channels.
2. Apply RAISR only to the luminance channel.
3. Upscale chrominance channels using bilinear interpolation.
4. Reconstruct the RGB output.
5. Clamp the final output to the valid SDR range.

Color conversion and inverse conversion must be covered by numerical tests.

Do not perform repeated 8-bit quantization between processing stages.

## 9. Training Dataset Preparation

Support two dataset modes.

### 9.1 Synthetic LR Generation

Generate LR images from HR source images using a configurable degradation pipeline.

Support:

- Bicubic downsampling with antialiasing.
- Bilinear downsampling with antialiasing.
- Area downsampling.
- Optional Gaussian prefiltering.

Use antialiased bicubic downsampling as the initial default.

Crop HR dimensions to multiples of the upscaling factor before generating LR images.

The generated LR image must have exactly half the width and height of the corresponding HR image.

### 9.2 Explicit LR/HR Image Pairs

Allow users to provide already paired LR and HR images.

This mode is required for future game rendering datasets, where an image rendered at low resolution may differ from an image generated by downsampling a high-resolution render.

Validate that:

```text
HR width  = LR width  × 2
HR height = LR height × 2
```

Reject inconsistent pairs with a clear error message.

### 9.3 Recommended Datasets

Support user-provided datasets, including:

- DIV2K.
- Flickr2K.
- Set5.
- Set14.
- BSD100.
- Urban100.
- Synthetic test images.
- Game screenshots.

Do not automatically download large datasets without explicit user authorization.

Do not redistribute third-party datasets.

### 9.4 Dataset Separation

Maintain independent training, validation, and test sets.

Split datasets at the image level before patch extraction.

Do not randomly divide patches from the same image across training and validation datasets.

Generate a deterministic dataset manifest containing:

- Image identifier.
- HR image path.
- LR image path, if applicable.
- Image dimensions.
- Dataset split.
- Degradation settings.
- Source file checksum.

Use a configurable random seed.

## 10. Initial Upsampling

Generate an initially upscaled luminance image from each LR input.

```text
LR image
    |
    v
Bilinear interpolation
    |
    v
Initially upscaled HR image
```

This image is the input to both the feature extraction stage and the adaptive filtering stage.

All Phase 0 filter training must operate in the initially upscaled HR domain.

Do not train directly on LR patches during this phase.

The distinction between HR-domain filtering and LR-domain filtering must remain explicit in the code and model metadata.

Implement bilinear and bicubic interpolation as independent evaluation baselines.

## 11. Gradient Computation

Implement horizontal and vertical image gradients.

For a centered finite-difference implementation:

```text
Gx(x, y) = (I(x + 1, y) - I(x - 1, y)) / 2

Gy(x, y) = (I(x, y + 1) - I(x, y - 1)) / 2
```

Use the original paper's gradient definition where sufficiently specified.

Document any deviation from the paper.

Provide:

- A straightforward scalar reference implementation.
- A vectorized NumPy implementation.

Both implementations must use identical boundary handling.

Do not substitute a Sobel operator without updating the configuration and validating the resulting strength distribution.

## 12. Structure Tensor

Construct a local structure tensor for every valid HR pixel.

The structure tensor is:

```text
J = | A  B |
    | B  C |
```

Where:

```text
A = sum(w * Gx * Gx)
B = sum(w * Gx * Gy)
C = sum(w * Gy * Gy)
```

Use a normalized 9×9 Gaussian weighting window.

The Gaussian weights must sum to one.

Implement the vectorized computation by constructing the three gradient product images and applying the configured spatial weighting.

Validate the vectorized implementation against the scalar reference.

### 12.1 Eigenvalue Computation

Use the analytical solution for a symmetric 2×2 matrix.

```text
trace = A + C

delta = sqrt((A - C)^2 + 4 * B^2)

lambda1 = (trace + delta) / 2

lambda2 = (trace - delta) / 2
```

Ensure that:

```text
lambda1 >= lambda2 >= 0
```

Clamp small negative eigenvalues caused by floating-point rounding.

Do not silently accept significantly invalid structure tensors.

Validate the analytical implementation against `numpy.linalg.eigh()`.

### 12.2 Angle

Compute the dominant gradient orientation.

```text
theta = 0.5 * atan2(2 * B, A - C)
```

Normalize the orientation to:

```text
0 <= theta < PI
```

The orientation represents the dominant gradient direction, not the edge tangent direction.

The implementation must use a deterministic angle for isotropic and flat regions.

### 12.3 Strength

Use the dominant eigenvalue as the reference strength definition, subject to confirmation against the paper's notation.

```text
strength = lambda1
```

Do not replace it with gradient magnitude or its square root without updating the quantization thresholds and documenting the change.

### 12.4 Coherence

Use the original RAISR coherence definition:

```text
coherence =
    (sqrt(lambda1) - sqrt(lambda2))
    /
    (sqrt(lambda1) + sqrt(lambda2))
```

Handle zero denominators explicitly.

For flat regions:

```text
strength  = 0
coherence = 0
angle     = 0
```

Do not introduce the simplified GPU-oriented coherence formula during Phase 0.

## 13. Hash Quantization

Quantize the three local image features into discrete buckets.

### 13.1 Angle Quantization

```python
angle_bin = min(
    int(theta / np.pi * angle_bins),
    angle_bins - 1,
)
```

The normalized angle must be nonnegative before quantization.

### 13.2 Strength and Coherence Quantization

Use configurable threshold arrays.

```text
strength_thresholds  = [s0, s1]
coherence_thresholds = [c0, c1]
```

Define threshold equality consistently.

For example:

```python
strength_bin = np.searchsorted(
    strength_thresholds,
    strength,
    side="right",
)
```

Use the same threshold convention during training and inference.

Validate threshold ordering and feature ranges.

### 13.3 Hash Layout

Use the following canonical feature hash layout:

```python
hash_id = (
    (angle_bin * strength_bins + strength_bin)
    * coherence_bins
    + coherence_bin
)
```

The final filter index is:

```python
filter_id = hash_id * pixel_type_count + pixel_type
```

The default ranges are:

```text
Hash ID:   0 through 215
Filter ID: 0 through 863
```

Keep this layout stable for future C++ and HLSL integration.

Provide tests that exhaustively verify the mapping for every possible bin combination.

## 14. Training Patch Extraction

For every eligible pixel in the initially upscaled HR image:

1. Compute its feature hash.
2. Determine its pixel type.
3. Extract an 11×11 neighborhood.
4. Flatten the neighborhood in row-major order.
5. Read the corresponding ground-truth HR luminance.
6. Assign the sample to its filter bucket.

The training input vector is:

```text
x = [p0, p1, ..., p120]
```

The training target is:

```text
y = HR luminance at the patch center
```

Exclude training samples whose required filter or gradient neighborhoods extend outside the image.

Calculate the required valid margin from the complete algorithm configuration.

For the default centered-difference and 9×9 gradient-window configuration, both the feature analysis and 11×11 filter require a five-pixel margin.

Inference must still support image boundary pixels using the configured boundary handling.

### 14.1 Memory Requirements

Do not materialize all training patches from an entire dataset.

Use bounded batches, image strips, or tiles.

A sliding-window view may be used, but avoid accidentally materializing a complete image-sized patch tensor.

Expose configurable limits for:

- Training batch size.
- Maximum pixels per image.
- Maximum images.
- Maximum training samples.
- Random seed.

The complete training dataset must not be required to fit in system memory.

## 15. Streaming Least-Squares Accumulation

Train one independent linear filter for each combination of feature hash and pixel type.

For each filter bucket, accumulate:

```text
Q = sum(x * transpose(x))

V = sum(x * y)
```

For batched samples:

```python
Q[filter_id] += X.T @ X
V[filter_id] += X.T @ Y
```

Convert input matrices to FP64 before multiplication.

Maintain:

```text
Q.shape      = (864, 121, 121)
V.shape      = (864, 121)
counts.shape = (864,)
```

Store `Q` and `V` using FP64.

The complete default dense accumulator requires approximately 97.3 MiB, excluding temporary buffers.

Accumulate additional statistics for:

- Sample count per filter.
- Target squared sum.
- Feature distribution.
- Training image count.
- Total accepted samples.
- Total rejected samples.

### 15.1 Checkpointing

Support saving and restoring accumulated normal equations.

A checkpoint must contain:

- Q matrices.
- V vectors.
- Sample counts.
- Accumulated target statistics.
- Training configuration.
- Dataset manifest fingerprint.
- Completed image identifiers.
- Random generator state when applicable.
- Checkpoint format version.

Reject incompatible checkpoints.

Resuming training must not process already completed images a second time.

Write checkpoints atomically to avoid corruption.

## 16. Filter Solving

Solve the least-squares problem independently for each filter bucket.

```text
Q * h = V
```

Do not explicitly calculate the inverse of Q.

Use a numerically stable linear solver.

Support the following solving modes:

### 16.1 Reference Least Squares

Solve the original unconstrained normal equations.

For singular or rank-deficient matrices, use a documented least-squares or pseudoinverse fallback.

Record rank-deficient buckets in the training report.

### 16.2 Regularized Least Squares

Provide optional Tikhonov regularization:

```text
(Q + alpha * I) * h = V
```

Allow scale-aware regularization based on the trace of Q.

Regularization must be configurable and disabled in the strict unconstrained reference profile.

### 16.3 DC-Preserving Filters

Provide an optional constrained solving mode:

```text
sum(h) = 1
```

This mode is intended to preserve constant image intensity.

It must be implemented separately from the unconstrained reference solver.

Do not silently enable DC normalization in the original reference profile.

### 16.4 Sparse Buckets

Some filter buckets may contain insufficient training samples.

Implement a deterministic fallback policy using the following hierarchy:

1. The corresponding filter bucket, if sufficiently supported.
2. A pooled filter for the same angle, strength, and pixel type.
3. A pooled filter for the same angle and pixel type.
4. A global filter for the same pixel type.
5. An identity filter.

Pooled filters must be derived from pooled normal equations, not arbitrary averaging of unrelated coefficients.

Record the fallback source for every affected filter.

Never leave uninitialized coefficients in the model.

### 16.5 Filter Validation

For every solved filter, record:

- Sample count.
- Coefficient sum.
- Minimum coefficient.
- Maximum coefficient.
- L1 norm.
- L2 norm.
- Estimated condition number.
- Numerical rank.
- Training residual.
- Solver type.
- Fallback source.

Fail model generation if any coefficient contains NaN or infinity.

## 17. Model Serialization

Use NumPy NPZ as the initial model format.

Store the master filter table using the canonical layout:

```text
weights[
    angle_bin,
    strength_bin,
    coherence_bin,
    pixel_type,
    tap_y,
    tap_x
]
```

Default shape:

```text
(24, 3, 3, 4, 11, 11)
```

Also support a flattened view:

```text
weights[filter_id][tap_id]
```

The model must include sufficient metadata to reproduce inference without accessing the original training configuration.

Required metadata includes:

- Model format version.
- Algorithm identifier.
- Filter domain.
- Upscaling factor.
- Filter size.
- Gradient operator.
- Gradient window size.
- Gaussian standard deviation.
- Angle bin count.
- Strength thresholds.
- Coherence thresholds.
- Pixel type layout.
- Color space.
- Intensity normalization.
- Interpolation method.
- Coordinate convention.
- Boundary handling.
- Solver configuration.
- Training dataset fingerprint.
- Training sample count.

Provide FP64 master coefficients and an FP32 export option.

Do not introduce a GPU-specific binary format in this phase.

Do not use pickle-based model serialization.

## 18. Reference Inference Pipeline

Implement the following inference pipeline:

```text
Input LR RGB Image
        |
        v
RGB to YCbCr
        |
        v
Initial Bilinear Upsampling
        |
        +--------------------------+
        |                          |
        v                          v
Gradient Computation          HR Image Patch
        |                          |
        v                          |
Structure Tensor                   |
        |                          |
        v                          |
Feature Quantization               |
        |                          |
        v                          |
Hash and Pixel Type                |
        |                          |
        +------------+-------------+
                     |
                     v
             Adaptive Filtering
                     |
                     v
            Census-Based Blending
                 (Optional)
                     |
                     v
              Back Projection
                 (Optional)
                     |
                     v
             Color Reconstruction
                     |
                     v
                Output Image
```

For each HR pixel:

```text
output(x, y) = sum(patch * selected_filter)
```

The selected filter must depend on the feature hash and absolute pixel phase.

All filter reads must come from the immutable initially upscaled image.

Do not modify the source image in place while applying filters.

### 18.1 Scalar Reference

Implement a straightforward scalar inference path.

The scalar implementation must prioritize clarity and numerical correctness.

Use it as the oracle for testing vectorized implementations on small images.

### 18.2 Vectorized Reference

Implement a NumPy-based inference path.

Process images in bounded batches or tiles.

The vectorized implementation must produce numerically equivalent results to the scalar implementation.

Do not introduce GPU-oriented approximations.

## 19. Census Transform Blending

Implement Census Transform-based structure analysis and blending.

For a 3×3 neighborhood, compare the eight surrounding pixels against the center pixel.

Generate an 8-bit descriptor.

```text
+----+----+----+
| b0 | b1 | b2 |
+----+----+----+
| b3 | C  | b4 |
+----+----+----+
| b5 | b6 | b7 |
+----+----+----+
```

Use a configurable comparison threshold.

Implement the paper's blending methods, including:

- Structure-strength-based blending using the local Census descriptor.
- Structure-deformation-based blending using the difference between the initial and filtered descriptors.

For descriptor comparison, calculate Hamming distance using XOR and population count.

Verify the blending direction and weight mapping against the original paper.

Expose independent inference modes:

```text
none
structure
hamming
```

The raw adaptive-filter output must always remain accessible.

Do not introduce neighborhood clamping as a replacement for the original Census-based method in this phase.

## 20. Optional Back Projection

Implement iterative back projection as an independently selectable post-processing stage.

A generic back-projection formulation is:

```text
residual = LR_input - Downsample(HR_estimate)

HR_estimate =
    HR_estimate + beta * Upsample(residual)
```

The downsampling operator must be consistent with the configured degradation model.

Expose:

- Iteration count.
- Update strength.
- Downsampling operator.
- Residual upsampling operator.

Disable back projection by default in raw-filter evaluation.

Record whether back projection was used in every evaluation result.

Do not claim an exact reproduction of the paper's back-projection variant unless its operator and update rules have been verified.

## 21. Command-Line Interface

Provide a unified command-line interface through the Python package.

### 21.1 Environment Setup

```bash
uv sync
```

### 21.2 Synthetic Dataset Generation

```bash
uv run python tools/generate_synthetic.py \
    --output datasets/synthetic \
    --seed 42
```

### 21.3 Dataset Preparation

```bash
uv run raisr prepare \
    --input datasets/DIV2K/train \
    --output datasets/prepared/train \
    --config configs/original_x2.toml
```

### 21.4 Training

```bash
uv run raisr train \
    --dataset datasets/prepared/train \
    --config configs/original_x2.toml \
    --output models/raisr_original_x2.npz
```

### 21.5 Training Checkpoint

```bash
uv run raisr train \
    --dataset datasets/prepared/train \
    --config configs/original_x2.toml \
    --checkpoint outputs/training_checkpoint.npz \
    --output models/raisr_original_x2.npz
```

Support an explicit `--resume` option.

### 21.6 Inference

```bash
uv run raisr upscale \
    --input input.png \
    --model models/raisr_original_x2.npz \
    --output outputs/result.png \
    --blend none
```

Support the following options:

```text
--backend scalar|vectorized
--blend none|structure|hamming
--back-projection-iterations
--save-intermediates
--tile-size
```

### 21.7 Evaluation

```bash
uv run raisr evaluate \
    --dataset datasets/prepared/test \
    --model models/raisr_original_x2.npz \
    --methods bilinear,bicubic,raisr,raisr-hamming \
    --output outputs/evaluation
```

### 21.8 Model Inspection

```bash
uv run raisr inspect \
    --model models/raisr_original_x2.npz
```

The inspection command must display model metadata, filter statistics, bucket occupancy, and fallback usage.

### 21.9 Tests

```bash
uv run pytest
```

All commands must provide meaningful `--help` output.

Invalid inputs must produce clear error messages and nonzero exit codes.

## 22. Image Quality Evaluation

Implement the following objective metrics:

- PSNR.
- SSIM.
- Mean absolute error.
- Root mean squared error.
- Maximum absolute error.

Report luminance-domain and RGB-domain results separately.

Use an explicit metric data range of 1.0 for normalized images.

Support configurable border exclusion.

Report both full-image results and border-cropped results.

Use identical input images, ground truth, output dimensions, color conventions, and metric settings across all compared algorithms.

### 22.1 Baseline Methods

Compare at least:

| Method | Description |
|---|---|
| Bilinear | Basic interpolation |
| Bicubic | Higher-quality interpolation |
| RAISR Raw | Adaptive filtering only |
| RAISR Structure | Structure-based blending |
| RAISR Hamming | Deformation-based blending |
| RAISR Back Projection | Optional reconstruction refinement |

### 22.2 Output Artifacts

Generate the following evaluation artifacts:

```text
outputs/evaluation/
├── summary.json
├── metrics.csv
├── report.md
├── images/
├── comparisons/
└── error_maps/
```

The report must include:

- Per-image metrics.
- Aggregate metrics.
- Training configuration.
- Degradation configuration.
- Model identifier.
- Runtime configuration.
- Border exclusion settings.
- CPU processing time.
- Peak memory usage where available.

Save image comparisons and absolute error maps.

Do not fabricate evaluation results for datasets that are unavailable.

## 23. Debug Visualization

Provide optional intermediate output generation for investigating algorithm correctness.

Required debug outputs include:

- Initially upscaled luminance.
- Horizontal gradient magnitude.
- Vertical gradient magnitude.
- Dominant gradient orientation.
- Structure strength.
- Coherence.
- Angle bin map.
- Strength bin map.
- Coherence bin map.
- Pixel type map.
- Combined hash map.
- Raw adaptive-filter output.
- Census blending weight map.
- Final reconstructed luminance.
- Absolute reconstruction error.

Save floating-point intermediate arrays in NumPy format.

Generate PNG visualizations separately.

The visualization normalization must not modify the numerical data used by the algorithm.

Provide filter-bank visualizations and hash occupancy statistics.

These debug outputs will be used for CPU/HLSL parity testing in later phases.

## 24. Synthetic Test Images

Implement a deterministic synthetic image generator.

Include:

- Constant black image.
- Constant gray image.
- Constant white image.
- Horizontal gradient.
- Vertical gradient.
- Horizontal step edge.
- Vertical step edge.
- Diagonal edges at multiple orientations.
- Thin horizontal and vertical lines.
- Subpixel-positioned lines.
- Checkerboard patterns.
- Siemens star.
- Zone plate.
- Impulse pattern.
- High-frequency texture.
- Seeded random noise.
- Saturated color boundaries.

Generate configurable image sizes.

Use supersampling where necessary to produce meaningful antialiased reference images.

Include small images and odd-sized LR images for boundary testing.

These patterns must be suitable for investigating:

- Gradient orientation.
- Hash classification.
- Phase alignment.
- Edge reconstruction.
- Ringing.
- Overshoot.
- Aliasing.
- DC preservation.
- Numerical stability.

## 25. Unit Tests

Implement comprehensive unit tests for all core components.

### 25.1 Color Conversion

Verify:

- RGB-to-YCbCr conversion.
- YCbCr-to-RGB conversion.
- Round-trip accuracy.
- Constant grayscale preservation.
- Valid output ranges.

### 25.2 Interpolation

Verify:

- Output dimensions.
- Pixel-center alignment.
- Constant image preservation.
- Known bilinear interpolation values.
- Boundary behavior.
- Single-pixel input images.

### 25.3 Gradient Computation

Verify:

- Zero gradients for constant images.
- Horizontal gradient direction.
- Vertical gradient direction.
- Scalar and vectorized agreement.

### 25.4 Structure Tensor

Verify:

- Tensor symmetry.
- Nonnegative eigenvalues.
- Correct eigenvalue ordering.
- Expected dominant orientations.
- Flat-region behavior.
- Isotropic-region behavior.
- Agreement with a general eigensolver.

### 25.5 Hashing

Verify:

- All hash combinations.
- Minimum and maximum hash indices.
- Angle wraparound.
- Exact threshold behavior.
- Flat-region classification.
- Deterministic classification.

### 25.6 Pixel Type

Verify:

- Correct 2×2 phase mapping.
- Absolute coordinate handling.
- Correct phase handling across tile boundaries.
- Correct phase handling for cropped regions.

### 25.7 Training Accumulation

Verify:

- Batched and scalar accumulation agreement.
- Correct Q and V dimensions.
- Q matrix symmetry.
- Accurate sample counts.
- Checkpoint save and restore.
- No duplicate accumulation after resume.

### 25.8 Filter Solving

Verify:

- Recovery of known synthetic filter coefficients.
- Regularization behavior.
- Singular matrix handling.
- Sparse bucket fallback.
- DC constraints when enabled.
- Absence of invalid coefficients.

### 25.9 Adaptive Filtering

Verify:

- Identity filter behavior.
- Known convolution results.
- Filter indexing.
- Scalar and vectorized agreement.
- Tile-size independence.
- Correct image boundary handling.

### 25.10 Census Transform

Verify:

- Bit ordering.
- Threshold behavior.
- Known descriptors.
- Hamming distance.
- Blending weight range.
- Expected blending direction.

### 25.11 Model Serialization

Verify:

- Model round-trip accuracy.
- Preservation of coefficient ordering.
- Preservation of metadata.
- Rejection of unsupported model versions.
- Rejection of incompatible model configurations.

## 26. Numerical Reference and Golden Data

Generate a small deterministic golden dataset for future C++ and HLSL implementations.

Include:

```text
tests/fixtures/golden/
├── metadata.json
├── input_lr.npy
├── initial_hr.npy
├── gradient_x.npy
├── gradient_y.npy
├── structure_tensor.npy
├── eigenvalues.npy
├── angle.npy
├── strength.npy
├── coherence.npy
├── feature_hash.npy
├── pixel_type.npy
├── filter_id.npy
├── weights.npy
├── filtered_luma.npy
├── census_weights.npy
└── output_rgb.npy
```

The metadata must define:

- Image dimensions.
- Array shapes.
- Data types.
- Byte order.
- Coordinate conventions.
- Filter layout.
- Complete model configuration.

Use the scalar implementation to generate reference values independently of the vectorized implementation.

Do not regenerate golden data automatically when a test fails.

Any golden data update must be intentional and documented.

### 26.1 Initial Numerical Tolerances

Use the following starting tolerances:

| Comparison | Requirement |
|---|---|
| Hash indices | Exact |
| Pixel types | Exact |
| Filter indices | Exact |
| Census descriptors | Exact |
| FP64 scalar vs. vectorized intermediates | `atol=1e-10`, `rtol=1e-8` |
| FP32 output comparison | `atol=1e-5`, `rtol=1e-5` |
| DC-constrained coefficient sum, FP64 | Error ≤ 1e-10 |
| Identity filter output | Error ≤ 1e-7 |

For angles, account for orientation periodicity.

Use explicitly defined tolerances for nearly isotropic tensors and values near quantization boundaries.

Do not increase tolerances merely to hide an implementation error.

## 27. Integration Tests

Implement a complete end-to-end smoke test.

The test must:

1. Generate deterministic synthetic HR images.
2. Generate corresponding LR images.
3. Prepare a training dataset.
4. Train the filter bank.
5. Serialize the trained model.
6. Reload the model.
7. Upscale independent test images.
8. Generate evaluation metrics.
9. Compare scalar and vectorized outputs.
10. Verify that all expected output artifacts exist.

The smoke-test configuration may use smaller filters and fewer hash bins to reduce execution time.

However, at least one integration test must validate the canonical 11×11, 864-filter model layout.

The smoke test must not require external dataset downloads.

## 28. CPU Performance Benchmark

Provide a CPU benchmark even though CPU performance is not the primary objective.

Benchmark the following resolution pairs:

| LR Input | HR Output |
|---|---|
| 640×360 | 1280×720 |
| 960×540 | 1920×1080 |
| 1920×1080 | 3840×2160 |

Measure the following stages independently:

- Image interpolation.
- Color conversion.
- Gradient computation.
- Structure tensor computation.
- Hash quantization.
- Patch extraction.
- Adaptive filtering.
- Census blending.
- Back projection.
- Color reconstruction.

Report:

- Minimum execution time.
- Median execution time.
- 95th percentile execution time.
- Total execution time.
- Output megapixels per second.
- Peak memory consumption where available.
- CPU model.
- NumPy and BLAS configuration.
- Thread count.

Exclude image file decoding and encoding from the core inference benchmark.

Use warm-up iterations before timing.

Make the number of benchmark iterations configurable.

Do not establish a GPU execution-time claim based on CPU benchmark results.

## 29. Initial Training Experiments

Perform the following experiments when the required datasets are available.

| Experiment | Configuration |
|---|---|
| E0 | Bilinear interpolation |
| E1 | Bicubic interpolation |
| E2 | Original RAISR, unconstrained solver |
| E3 | Original RAISR with regularization |
| E4 | Original RAISR with DC constraint |
| E5 | Original RAISR with structure blending |
| E6 | Original RAISR with Hamming blending |
| E7 | Original RAISR with back projection |

Keep all unrelated configuration parameters fixed between experiments.

Report quality improvements and regressions independently.

Analyze:

- Filter bucket occupancy.
- Rarely used filters.
- Poorly conditioned filters.
- Coefficient magnitude distribution.
- Flat-region reconstruction.
- Edge reconstruction.
- Ringing and overshoot.
- Color reconstruction errors.
- CPU processing cost.

Do not require every optional enhancement to outperform the raw reference implementation on every metric.

Use the results to establish the baseline for later optimization phases.

## 30. Documentation Requirements

### 30.1 README.md

Document:

- Project objective.
- Current implementation status.
- Dependencies.
- Environment setup.
- Dataset preparation.
- Training commands.
- Inference commands.
- Evaluation commands.
- Testing commands.
- Known limitations.

### 30.2 Algorithm Documentation

Document:

- Mathematical formulation.
- Original paper references.
- Coordinate conventions.
- Gradient definitions.
- Structure tensor computation.
- Feature quantization.
- Filter layout.
- Training procedure.
- Solver behavior.
- Inference pipeline.
- Census Transform.
- Back projection.
- Boundary handling.

Explicitly distinguish:

```text
Original paper behavior
Implementation-specific decisions
Optional engineering extensions
```

### 30.3 Model Format Documentation

Document all metadata fields, array dimensions, coefficient precision, and indexing conventions.

Future implementations must be able to consume the model without inspecting the Python source code.

### 30.4 Phase 0 Report

Create `docs/phase0_report.md`.

The report must contain:

1. Implementation summary.
2. Algorithm coverage.
3. Repository changes.
4. Differences from the original paper.
5. Configuration decisions.
6. Test results.
7. Training results.
8. Image quality evaluation.
9. CPU benchmark results.
10. Numerical validation results.
11. Memory consumption.
12. Known issues and limitations.
13. Recommended next steps for Phase 1.

If full dataset training or benchmarking was not performed, clearly state the reason.

Do not mark unexecuted tests or experiments as successful.

## 31. Implementation Constraints

Follow these constraints throughout Phase 0:

- Prioritize correctness over optimization.
- Preserve a readable scalar reference implementation.
- Keep training and inference feature computation identical.
- Avoid undocumented constants.
- Avoid hidden image normalization.
- Avoid implicit coordinate transformations.
- Avoid unbounded memory allocation.
- Avoid dataset leakage.
- Avoid silent numerical failures.
- Avoid in-place modifications that change convolution inputs.
- Avoid introducing GPU-specific approximations.
- Avoid unnecessary abstractions.
- Do not hardcode machine-specific paths.
- Do not commit large generated datasets or checkpoints.
- Do not modify unrelated project functionality.

Use structured logging for training progress.

Training logs should include:

```text
Processed images
Accepted training samples
Rejected training samples
Active filter buckets
Empty filter buckets
Elapsed time
Samples per second
Checkpoint status
```

Use deterministic dataset ordering and configurable random seeds.

Document expected reproducibility limits caused by BLAS implementations, floating-point reduction order, and multithreading.

## 32. Acceptance Criteria

Phase 0 is considered complete when all mandatory criteria are satisfied.

### 32.1 Functional Requirements

- [ ] The Python environment can be initialized using `uv sync`.
- [ ] Synthetic HR and LR images can be generated.
- [ ] User-provided HR/LR image pairs are supported.
- [ ] Initial HR interpolation is implemented.
- [ ] Gradient computation is implemented.
- [ ] Structure tensor computation is implemented.
- [ ] Angle, strength, and coherence are computed correctly.
- [ ] Feature hash quantization is implemented.
- [ ] Four pixel types are classified correctly.
- [ ] The canonical 864-filter bank can be trained.
- [ ] Training uses bounded-memory accumulation.
- [ ] Training checkpoints can be resumed safely.
- [ ] Sparse filter buckets are handled deterministically.
- [ ] Models can be saved and loaded.
- [ ] Scalar inference is implemented.
- [ ] Vectorized inference is implemented.
- [ ] Census blending modes are implemented.
- [ ] Optional back projection is implemented.
- [ ] RGB output reconstruction is implemented.
- [ ] Evaluation tools are operational.

### 32.2 Numerical Requirements

- [ ] All hash indices are valid.
- [ ] All pixel type indices are valid.
- [ ] Analytical eigenvalue computation is validated.
- [ ] Scalar and vectorized implementations agree.
- [ ] Model serialization preserves coefficient ordering.
- [ ] No model coefficients contain NaN or infinity.
- [ ] No inference output contains NaN or infinity.
- [ ] Identity filters reproduce the initial HR image.
- [ ] DC-constrained filters preserve constant intensity within the specified tolerance.
- [ ] Golden numerical data is generated and documented.

### 32.3 Testing Requirements

- [ ] All mandatory unit tests pass.
- [ ] End-to-end integration tests pass.
- [ ] The synthetic training smoke test passes.
- [ ] Boundary cases are covered.
- [ ] Checkpoint recovery is tested.
- [ ] Invalid inputs are handled correctly.
- [ ] Tests require no external dataset downloads.

### 32.4 Documentation Requirements

- [ ] README is complete.
- [ ] Mathematical definitions are documented.
- [ ] Coordinate conventions are documented.
- [ ] Model format is documented.
- [ ] Training procedures are documented.
- [ ] Evaluation procedures are documented.
- [ ] Differences from the original paper are documented.
- [ ] Phase 0 report is completed.

Full-scale natural-image training is required before freezing the model as the final quality baseline, but unavailable external datasets must not prevent completion of the implementation and synthetic validation.

## 33. Preparation for Phase 1

Phase 1 will introduce direct LR-domain polyphase filtering.

The Phase 0 implementation must therefore preserve independently accessible components for:

- Degradation.
- Interpolation.
- Feature extraction.
- Hash quantization.
- Normal equation accumulation.
- Filter solving.
- Filter application.
- Model serialization.
- Evaluation.
- Benchmarking.

Avoid coupling these components to the assumption that all future filters operate in HR space.

The model must explicitly identify its filter domain:

```text
filter_domain = "hr"
```

Phase 1 will introduce:

```text
filter_domain = "lr"
```

The Phase 0 reference must remain available without being replaced by the optimized implementation.

Future filter comparisons must use consistent training and evaluation datasets and degradation settings.

Where a later phase changes feature extraction, interpolation, or color conventions, that change must be evaluated separately.

## 34. Final Deliverables

At the end of Phase 0, provide:

1. Complete Python CPU reference implementation.
2. Canonical RAISR configuration.
3. Synthetic smoke-test configuration.
4. Dataset preparation tools.
5. Streaming training pipeline.
6. Model inspection tools.
7. Scalar and vectorized inference implementations.
8. At least one successfully trained smoke-test model.
9. A validated canonical filter-bank layout.
10. Golden numerical reference data.
11. Unit and integration tests.
12. Image quality evaluation tools.
13. CPU benchmark tools.
14. Generated evaluation artifacts from executed experiments.
15. Technical documentation.
16. Phase 0 implementation report.

The final implementation report must clearly distinguish completed work, executed validation, deferred experiments, and unresolved issues.

Do not begin Phase 1 implementation until the Phase 0 reference implementation has passed its mandatory acceptance criteria.
