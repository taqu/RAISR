# Phase 5 — Filter Support, Hash Configuration, and Feature Complexity Optimization

## 1. Objective

Optimize the RAISR V3 architecture through controlled experiments involving filter support, sparse kernels, hash dimensions, feature removal, threshold calibration, and filter regularization.

Use the existing Direct3D 12 headless runtime and benchmark infrastructure developed during Phases 3, 4, and 4.5.

The primary objective is to establish an evidence-based quality-versus-performance Pareto frontier and select model architectures suitable for subsequent GPU optimization phases.

Optimize the following properties:

- Measured GPU execution time.
- Reconstruction quality.
- Filter arithmetic complexity.
- Feature extraction complexity.
- Coefficient table size.
- Input neighborhood requirements.
- Filter numerical stability.
- Constant-input reconstruction accuracy.
- Phase consistency.
- Sensitivity to feature quantization boundaries.

Preserve the original FP32 reference implementation throughout this phase.

Do not assume that reducing arithmetic operations or coefficient storage automatically reduces GPU execution time.

## 2. Existing Implementation Status

Review the following documents before beginning implementation:

- `docs/phase0_report.md`
- `docs/phase1_report.md`
- `docs/phase2_report.md`
- `docs/phase3_recommendation.md`
- `docs/phase3_report.md`
- `docs/phase4_report.md`
- `docs/phase4_5_report.md`
- `docs/phase5_benchmark_contract.md`

Inspect the actual repository and available experiment artifacts.

### 2.1 Phase 3 Results

The Phase 3 FP32 HLSL reference prototype was validated on an NVIDIA GeForce RTX 4060 Ti.

Reported results:

| Measurement | Result |
|---|---:|
| GPU fixture cases | 37/37 |
| D3D12 debug-layer errors | 0 |
| Representative hash agreement | 99.9971% |
| Adversarial hash agreement | 99.803% |
| Mean GPU/CPU PSNR difference | −5.8e-6 dB |
| Worst GPU/CPU PSNR difference | −0.00039 dB |
| 1080p-to-4K median GPU time | 0.638 ms |
| 1080p-to-4K p99 GPU time | Approximately 1.06 ms |

The historical performance measurement used RGBA32F input and output textures.

Known limitations:

- Orientation-boundary hash mismatches.
- Non-unit DC response of trained filters.
- Synthetic-only quality evaluation.
- Validation on a single hardware GPU.
- No hardware validation of the 72-hash and 216-hash trained configurations.

Preserve these findings.

Do not retroactively modify historical acceptance results.

### 2.2 Phase 4 Results

The following components were implemented and tested:

- Reusable `raisr_d3d12` library.
- Reusable `raisr::Upscaler` runtime.
- Nearest-neighbor interpolation.
- Manual bilinear interpolation.
- Bicubic interpolation.
- RAISR V3 inference.
- Headless execution.
- Image input and output.
- Native reconstruction metrics.
- TOML-configurable benchmark runner.

The application produced bitwise-identical output to the Phase 3 GPU harness on the evaluated fixture cases.

Historical benchmark results:

| Method | Median GPU Time Range |
|---|---:|
| Nearest | 0.641–0.642 ms |
| Bilinear | 0.656–0.657 ms |
| Bicubic | 0.762–0.779 ms |
| RAISR V3 FP32 | 0.639–0.640 ms |

The measurements suggest that RGBA32F output storage may dominate execution time.

This remains a performance hypothesis unless supported by subsequent measurements.

The interactive RAISR Studio application remains incomplete.

Do not make completion of the interactive application a prerequisite for Phase 5.

### 2.3 Phase 4.5 Results

The last available Phase 4.5 report identifies the following implemented infrastructure:

- RGBA16F texture support.
- RGBA8 UNORM texture support.
- Independent input and output format selection.
- Format-specific shader variants.
- Benchmark runner extensions.
- WriteOnly and ReadAndReplicate diagnostic shaders.
- Output range metadata correction.
- DC response diagnostics.

However, the report does not establish that the new hardware tests and benchmark experiments have completed.

The Phase 5 benchmark contract was still provisional.

Inspect the current repository and determine whether the subsequent Phase 4.5 completion tasks have been executed.

Do not invent missing results.

## 3. Phase 5.0 — Mandatory Readiness Audit

Create:

```text
docs/phase5_initial_audit.md
```

Verify the following prerequisites.

### 3.1 Build and Test Readiness

- Existing Python tests execute successfully.
- Existing C++ tests execute successfully.
- Existing shader compilation tests execute successfully.
- Phase 3 GPU reference tests remain operational.
- Phase 4 headless reconstruction remains operational.
- Phase 4.5 format tests have actually been executed.
- No unresolved correctness regression affects the selected benchmark environment.

Previously reported test results must not be treated as evidence that the current repository revision passes.

### 3.2 Benchmark Readiness

Verify that `docs/phase5_benchmark_contract.md` has been corrected and frozen using actual Phase 4.5 hardware results.

The contract must define:

- Actual GPU and driver.
- Input texture format.
- Output texture format.
- Historical reference format.
- Input workloads.
- Thread group dimensions.
- LR-based dispatch calculation.
- Queue type.
- Timestamp boundaries.
- Barrier policy.
- Resource reuse policy.
- Submission policy.
- Warm-up iterations.
- Measured iterations.
- Independent repetitions.
- Numerical acceptance criteria.

If the contract remains provisional, complete the mandatory Phase 4.5 benchmark-readiness tasks before beginning Phase 5 performance ranking.

CPU-side training and model-format development may proceed independently.

Do not approve a measured Pareto frontier using an unvalidated benchmark configuration.

### 3.3 Missing Model Policy

The previous reports identified missing trained model packages for:

```text
12 × 3 × 2
24 × 3 × 3
```

Attempt to recover these models from existing Phase 2 artifacts.

If unavailable, regenerate them using the Phase 5 matched-training procedure.

Do not fabricate trained coefficients.

Do not block all Phase 5 infrastructure development merely because historical alternative models are unavailable.

### 3.4 Deferred Phase 4 Requirements

The following are not mandatory Phase 5 prerequisites:

- Win32 interactive window.
- Dear ImGui viewer.
- Swap chain.
- Interactive image comparison.
- Interactive filter inspector.
- Interactive pixel inspector.
- Shader hot reload.
- Interactive GPU profiler.

Keep these items documented as unfinished Phase 4 requirements.

Headless model evaluation, diagnostic export, and GPU benchmarking are mandatory.

## 4. Benchmark Contract Corrections

Confirm that the following issues identified in the provisional benchmark contract have been resolved.

### 4.1 Dispatch Calculation

The RAISR V3 architecture processes one LR pixel per shader thread.

Use:

```cpp
const uint32_t groupCountX =
    (inputWidth + groupSizeX - 1) / groupSizeX;

const uint32_t groupCountY =
    (inputHeight + groupSizeY - 1) / groupSizeY;
```

For the primary workload:

```text
Input:        1920 × 1080
Output:       3840 × 2160
Thread group: 8 × 8
Dispatch:     240 × 135 × 1
```

Do not derive dispatch dimensions from HR output dimensions for LR-thread-mapped shaders.

Record actual dispatch dimensions for every workload.

### 4.2 Timestamp Boundaries

Maintain separate timing modes:

```text
DispatchOnly
CompleteGpuWorkload
```

Dispatch-only measurements must preserve the historical Phase 3 and Phase 4 measurement boundaries.

Complete GPU workload measurements may include required resource transitions and synchronization barriers.

Do not combine these timing modes in the same performance ranking.

### 4.3 Resource State Management

Verify actual resource states rather than relying on assumed transitions.

Avoid unnecessary transitions to `COPY_SOURCE` after every measured dispatch when no readback is required.

Ensure correct UAV ordering when output resources are reused.

Use identical resource reuse and barrier policies for primary candidate comparisons.

### 4.4 Resource Format Selection

Preserve RGBA32F as the numerical reference.

Use the practical performance format selected by actual Phase 4.5 measurements.

Potential configurations include:

```text
RGBA32F input → RGBA16F output
RGBA16F input → RGBA16F output
RGBA8 input   → RGBA8 output
```

Do not approve combined input/output quantization based only on output-only validation.

Keep filter coefficients and shader arithmetic in FP32.

Texture storage precision and filter coefficient precision are independent optimization dimensions.

### 4.5 Hash Agreement

For output-only resource format changes using identical input values, require per-pixel hash equality.

Histogram equality is insufficient.

For input-quantized configurations, compare against CPU inference using equivalently quantized inputs.

Preserve the distinction between:

- Numerical implementation errors.
- Input storage quantization.
- Legitimate feature-boundary transitions.

## 5. Scope

### 5.1 In Scope

- Configurable dense filter support.
- Fixed-shape sparse filter support.
- Explicit active tap offsets.
- Filter support optimization.
- Angle-bin optimization.
- Strength-bin optimization.
- Coherence-bin optimization.
- Feature removal through specialization.
- Feature threshold calibration.
- DC-constrained filter training.
- First-moment-constrained filter training.
- Bilinear-prior regularization.
- Accumulator projection.
- Compatible hash accumulator merging.
- Model format extensions.
- Shader specialization.
- Headless runtime integration.
- Numerical validation.
- GPU performance measurement.
- Quality and artifact evaluation.
- Pareto frontier analysis.
- Candidate profile selection.
- Phase 6 preparation.

### 5.2 Out of Scope

Do not implement the following optimization techniques during Phase 5:

- Groupshared memory.
- Cooperative tile loading.
- Shared gradient computation.
- Shared gradient-product computation.
- Wave intrinsic optimization.
- FP16 filter coefficient storage.
- FP16 feature arithmetic.
- FP16 filtering accumulation.
- Integer weight quantization.
- Approximate orientation calculation.
- Algebraic coherence simplification.
- Approximate square root.
- Dynamic per-pixel filter support.
- Filter symmetry compression.
- Dynamic hash blending.
- Production artifact suppression.
- Temporal reconstruction.
- Arbitrary scaling ratios.
- HDR processing.

Preserve these techniques for later phases.

An exact compile-time removal of an unused feature is permitted.

An approximation of a feature that remains active is not permitted.

## 6. Implementation Sequence

Execute the following subphases:

```text
5.0  Readiness audit and benchmark contract verification

5.1  Reference reproduction and matched-training baseline

5.2  DC response and solver refinement

5.3  Dense filter support optimization

5.4  Fixed sparse filter support optimization

5.5  Hash dimension optimization

5.6  Feature removal experiments

5.7  Shader specialization and runtime integration

5.8  Hardware GPU performance evaluation

5.9  Statistical evaluation and Pareto analysis

5.10 Candidate selection and Phase 6 preparation
```

Use staged candidate screening.

Do not execute the complete Cartesian product of all possible configurations.

Preserve intermediate training artifacts so that experiments can be resumed without repeating completed dataset processing.

## 7. Repository Structure

Extend the existing repository using the following proposed structure:

```text
RAISR/
├── configs/
│   └── phase5/
│       ├── datasets/
│       ├── kernels/
│       ├── hashing/
│       ├── solvers/
│       ├── profiles/
│       └── experiments/
├── src/
│   └── raisr/
│       ├── polyphase/
│       │   ├── kernel_support.py
│       │   ├── sparse_kernel.py
│       │   ├── tap_layout.py
│       │   └── hash_layout.py
│       ├── training/
│       │   ├── accumulator_projection.py
│       │   ├── accumulator_merge.py
│       │   └── model_search.py
│       └── evaluation/
│           ├── dc_response.py
│           ├── kernel_analysis.py
│           ├── pareto.py
│           └── profile_selection.py
├── shaders/
│   ├── RAISR.hlsl
│   ├── RAISRConfig.hlsli
│   ├── RAISRFilter.hlsli
│   ├── RAISRHash.hlsli
│   ├── RAISRSparseFilter.hlsli
│   └── generated/
├── runtime/
├── samples/
│   └── D3D12/
├── experiments/
│   └── phase5/
│       ├── run_reference.py
│       ├── run_solver_search.py
│       ├── run_kernel_search.py
│       ├── run_hash_search.py
│       ├── run_feature_ablation.py
│       ├── run_gpu_benchmarks.py
│       └── select_profiles.py
├── tools/
│   ├── inspect_kernel_support.py
│   ├── inspect_hash_layout.py
│   ├── analyze_dc_response.py
│   └── analyze_pareto.py
├── tests/
├── models/
│   └── phase5/
├── outputs/
│   └── phase5/
└── docs/
    ├── phase5_initial_audit.md
    ├── filter_support_optimization.md
    ├── sparse_kernel_format.md
    ├── hash_configuration_optimization.md
    ├── dc_constrained_training.md
    ├── profile_selection.md
    ├── phase6_recommendation.md
    └── phase5_report.md
```

Adapt this structure to the actual repository.

Reuse existing functionality.

Do not introduce an independent training framework or duplicate the existing Direct3D 12 runtime.

## 8. Reference Models

Maintain three independently identified references.

### 8.1 R0 — Historical GPU Reference

Preserve the original Phase 3 V3 model:

```text
Filter:          Dense 5×5
Tensor window:   3×3
Angle bins:      8
Strength bins:   3
Coherence bins:  2
Shared hashes:   48
Output phases:   4
Filters:         192
Weights:         FP32
Accumulation:    FP32
Table size:      19,200 bytes
```

Preserve its actual model fingerprint, coefficients, thresholds, shader configuration, and numerical behavior.

Use R0 to detect implementation regressions and reproduce historical performance measurements.

Do not replace its coefficients with a newly trained model.

### 8.2 R1 — Matched Training Reference

Train a new V3 model with the same architecture as R0 using the Phase 5 training environment.

Use the same:

- Training dataset.
- Degradation operator.
- Training sample coordinates.
- Feature definitions.
- Calibration policy.
- Solver selection policy.
- Validation dataset.

R1 is the primary architectural comparison reference.

Comparisons against R1 must isolate the effect of filter support and hash architecture changes from changes in training data.

### 8.3 R2 — Quality Reference

Preserve the strongest available CPU quality references:

- V0 original RAISR.
- V1 exact LR-domain conversion.
- V2 independently learned phase-specific filtering.
- Regularized V0, when available.

Use R2 to verify that an optimized V3 candidate remains suitable for the overall reconstruction objective.

Do not approve a candidate solely because it performs similarly to an inadequately trained R1 model.

## 9. Dataset Strategy

Preserve the Phase 2 dataset separation and leakage-prevention policies.

Support:

- Existing procedural synthetic datasets.
- DIV2K.
- Flickr2K.
- Set5.
- Set14.
- BSD100.
- Urban100.
- Manga109.
- User-provided natural-image datasets.
- Explicit rendered LR/HR pairs.

Do not automatically download large datasets without authorization.

### 9.1 Synthetic Reproduction

Reproduce the existing Phase 2 synthetic experiments where the original dataset and configuration are available.

The previous dataset contained:

```text
Training:    338 images
Validation:   78 images
Test:        104 images
Total:       520 images
```

Use the original dataset fingerprints and generation settings.

If the previously reported test split is reused to guide new architectural decisions, treat it as historical regression or development evidence rather than an untouched final holdout.

Generate an independent synthetic evaluation split for newly selected finalists.

### 9.2 Development Training

When natural images are available, use a configurable development subset.

An initial target of 100–200 training images is acceptable.

Use separate validation images.

Use nested training subsets when evaluating the effect of dataset size.

### 9.3 Standard Training

Train shortlisted models using DIV2K-class training data.

Use a separate validation split for:

- Filter support selection.
- Hash configuration selection.
- Threshold selection.
- Regularization selection.
- Constraint selection.

### 9.4 Extended Training

Where available, evaluate additional Flickr2K-class training data.

Investigate whether larger hash layouts become competitive as training sample coverage increases.

Do not assume that conclusions obtained from 338 synthetic training images remain valid for substantially larger training datasets.

### 9.5 External Test Datasets

Use independent external test datasets only after the final candidate configurations are frozen.

Do not use external test data to tune thresholds, supports, or solver parameters.

### 9.6 Dataset Availability Gate

If natural-image datasets remain unavailable:

- Complete the optimization infrastructure.
- Execute synthetic training experiments.
- Execute independent synthetic evaluation.
- Collect hardware GPU performance measurements.
- Select provisional candidates.

Production model approval must remain blocked.

## 10. Priority Experiment — DC Response

The Phase 3 report identified that the trained filters do not necessarily preserve constant luminance.

For a constant LR luminance value `v`, the reconstructed phase output is:

```text
output[p] = v × sum(weights[hash][tap][p])
```

A coefficient sum different from one introduces luminance bias.

Different coefficient sums between output phases may introduce a periodic 2×2 reconstruction pattern even in locally constant regions.

This issue must be investigated before broad filter support optimization.

### 10.1 Required Diagnostics

For every hash and phase, report:

- Coefficient sum.
- Deviation from unit DC gain.
- Minimum coefficient.
- Maximum coefficient.
- Maximum absolute coefficient.
- L1 norm.
- L2 norm.

Calculate:

```text
dc_error[hash][phase] =
    sum(weights[hash][:][phase]) - 1
```

Also report occupancy-weighted statistics using evaluation-time hash distributions.

### 10.2 Constant-Input Tests

Evaluate constant luminance levels covering the normalized range.

Use at least:

```text
0.00
0.01
0.05
0.10
0.25
0.50
0.75
0.90
0.99
1.00
```

Measure:

- Raw luminance bias.
- Per-phase luminance bias.
- Maximum output difference between phases.
- Final RGB error.
- Out-of-range output values before final clipping.

Test both the naturally selected flat-region hash and every filter bucket through fixed-hash diagnostic inference.

Do not hide luminance bias through final RGB saturation.

## 11. DC-Constrained Training

Implement or reuse an equality-constrained least-squares solver.

The mandatory DC constraint is:

```text
sum(w[p]) = 1
```

for each output phase.

### 11.1 Regularized Objective

Use the existing bilinear-prior formulation:

```text
minimize:

||XW - Y||²
+
alpha × ||W - W_prior||²
```

subject to:

```text
CᵀW = D
```

For a DC-only constraint:

```text
C = column vector of ones
D = row vector of four ones
```

Let:

```text
H = Q + alpha × I

R = V + alpha × W_prior
```

A corresponding KKT system is:

```text
| H    C | | W      |   | R |
| Cᵀ   0 | | Lambda | = | D |
```

Use a numerically appropriate linear solver.

Do not explicitly invert `H` or the KKT matrix.

Validate constraint feasibility and numerical rank.

Use FP64 arithmetic for training and solving.

### 11.2 Required Solver Comparisons

Evaluate:

| Solver | Description |
|---|---|
| S0 | Original unregularized least squares |
| S1 | Existing bilinear-prior regularization |
| S2 | DC-constrained least squares |
| S3 | Bilinear prior with DC constraint |
| S4 | Bilinear prior with DC and first-moment constraints |

Keep all other architectural parameters fixed during this comparison.

The primary reference configuration is:

```text
5×5 / 8×3×2
```

Use the preferred solver family identified by development validation for subsequent initial architecture screening.

Also retain fixed-solver comparisons to avoid confusing solver improvements with filter architecture improvements.

### 11.3 FP32 Export Validation

After exporting coefficients to FP32, recalculate:

- Coefficient sums.
- DC residual.
- First-moment residual, where applicable.
- Constant-input reconstruction.

A constraint satisfied by the FP64 master coefficients may exhibit a small residual after FP32 conversion.

Document this residual rather than silently renormalizing exported coefficients.

An initial engineering target is:

```text
FP64 DC constraint residual <= 1e-10

FP32 exported DC residual <= 1e-6
```

Adjust these targets only with documented numerical justification before final evaluation.

## 12. First-Moment Constraints

Investigate affine reconstruction constraints in addition to unit DC gain.

For output phase `p`:

```text
sum(w[t, p]) = 1

sum(dx[t] × w[t, p]) = phase_offset_x[p]

sum(dy[t] × w[t, p]) = phase_offset_y[p]
```

For the established half-pixel 2× convention:

```text
P0 = (-0.25, -0.25)
P1 = (+0.25, -0.25)
P2 = (-0.25, +0.25)
P3 = (+0.25, +0.25)
```

These constraints allow a fixed filter to reproduce affine luminance fields in the image interior.

They do not imply exact affine reconstruction at clamp-to-edge boundaries.

### 12.1 Validation

Test:

- Constant luminance.
- Horizontal ramps.
- Vertical ramps.
- Diagonal ramps.
- Low-contrast gradients.
- Multiple output phases.

Evaluate whether first-moment constraints improve phase consistency without producing unacceptable reconstruction quality regressions.

Reject supports for which the required constraints are infeasible.

Do not silently discard constraints.

## 13. Regularization Search

Retain the existing scale-aware regularization policy.

Use the Phase 2 bilinear-prior strength of `1e-3` as the initial reference.

Evaluate a limited candidate set:

```text
0
1e-6
1e-5
1e-4
1e-3
1e-2
```

Reuse compatible accumulated normal equations.

Perform broader regularization tuning only for promising configurations.

Report:

- Fixed-regularization comparisons.
- Independently tuned candidate comparisons.
- Training residual.
- Validation residual.
- Filter coefficient norms.
- Numerical conditioning.
- Fallback usage.
- DC response.

Do not interpret a regularization-related quality improvement as evidence that the filter architecture itself is superior.

## 14. Filter Support Representation

Represent filter support using explicit integer tap offsets.

Example:

```python
@dataclass(frozen=True)
class KernelSupport:
    name: str
    width: int
    height: int

    offsets: tuple[tuple[int, int], ...]

    @property
    def tap_count(self) -> int:
        return len(self.offsets)
```

Use signed coordinates relative to the associated LR pixel.

Preserve canonical ordering:

```text
Increasing Y coordinate,
then increasing X coordinate.
```

Validate:

- Nonempty support.
- Unique tap coordinates.
- Valid bounding dimensions.
- Presence of the center tap.
- Expected tap count.
- Canonical ordering.
- Required symmetry.
- Compatibility with the selected prior and constraints.

Keep the following properties independent:

```text
Kernel bounding dimensions

Active tap count

Maximum spatial radius

Feature extraction radius

Complete required input halo
```

Do not assume that the number of active taps determines the complete input neighborhood.

## 15. Dense Filter Candidates

Implement the following square support configurations.

| Kernel | Radius | Active Taps | MACs per LR Pixel |
|---|---:|---:|---:|
| 1×1 | 0 | 1 | 4 |
| 3×3 | 1 | 9 | 36 |
| 5×5 | 2 | 25 | 100 |
| 7×7 | 3 | 49 | 196 |

The primary candidates are:

```text
3×3
5×5
```

Use 7×7 as a lower-priority quality comparison.

Phase 2 did not observe a sufficient benefit from larger filter support on the available synthetic dataset.

Use 1×1 only as a diagnostic lower bound.

It cannot reproduce the standard phase-specific bilinear interpolation prior.

Do not include it in constrained experiments whose mathematical requirements cannot be satisfied.

## 16. Fixed Sparse Filter Candidates

Implement the following fixed geometric supports.

All hashes and phases must share the same active tap support.

The learned coefficients remain independent for each hash and phase.

### 16.1 S9 — Central 3×3

```text
. . . . .
. X X X .
. X X X .
. X X X .
. . . . .
```

```text
Active taps: 9
Radius:      1
```

### 16.2 D13 — Diamond

```text
. . X . .
. X X X .
X X X X X
. X X X .
. . X . .
```

Definition:

```python
abs(x) + abs(y) <= 2
```

```text
Active taps: 13
Radius:      2
```

### 16.3 K17 — Symmetric 17-Tap Support

Use the corrected D4-symmetric support:

```text
. X . X .
X X X X X
. X X X .
X X X X X
. X . X .
```

This support consists of:

- The complete central 3×3 neighborhood.
- Eight outer taps at the permutations and sign combinations of `(1, 2)`.

Definition:

```python
def is_active(x: int, y: int) -> bool:
    central = (
        abs(x) <= 1 and
        abs(y) <= 1
    )

    outer = (
        (abs(x) == 1 and abs(y) == 2) or
        (abs(x) == 2 and abs(y) == 1)
    )

    return central or outer
```

```text
Active taps: 17
Radius:      2
```

This definition replaces the inconsistent 17-tap mask proposed in the earlier Phase 5 draft.

### 16.4 N21 — Square Without Corners

```text
. X X X .
X X X X X
X X X X X
X X X X X
. X X X .
```

```text
Active taps: 21
Radius:      2
```

### 16.5 S25 — Dense 5×5

```text
X X X X X
X X X X X
X X X X X
X X X X X
X X X X X
```

```text
Active taps: 25
Radius:      2
```

### 16.6 Support Symmetry

Validate that all mandatory geometric supports are invariant under:

- Rotation by 90 degrees.
- Rotation by 180 degrees.
- Rotation by 270 degrees.
- Horizontal reflection.
- Vertical reflection.
- Diagonal reflection.

The support geometry must be symmetric.

The learned coefficients are not required to be symmetric.

Do not introduce coefficient symmetry compression.

## 17. Required Input Halo

Calculate the complete input support from all enabled algorithmic operations.

For the existing feature extractor:

```text
Gradient radius = 1

Tensor window radius = 1

Feature halo = 2
```

For the standard configuration:

| Support | Filter Radius | Feature Halo | Luma Halo |
|---|---:|---:|---:|
| S9 | 1 | 2 | 2 |
| D13 | 2 | 2 | 2 |
| K17 | 2 | 2 | 2 |
| N21 | 2 | 2 | 2 |
| S25 | 2 | 2 | 2 |
| 7×7 | 3 | 2 | 3 |

Include bilinear chrominance sampling in the complete resource support calculation.

Reducing a 25-tap filter to a 9-tap filter does not necessarily reduce the required input halo.

The existing 3×3 structure tensor still requires a radius-two luminance neighborhood.

If all adaptive features are disabled, recalculate the required halo using only the remaining filtering and color reconstruction operations.

Report filter support and feature support independently.

## 18. Sparse Kernel Training

Train every selected support independently.

For a sparse support:

```text
X = training matrix containing active taps only
```

Solve for a coefficient matrix of:

```text
[active_tap_count][4]
```

for every shared hash bucket.

Do not obtain sparse models merely by setting inactive dense coefficients to zero.

A post-training pruning experiment may be included as a diagnostic comparison.

The primary sparse candidates must be retrained.

### 18.1 Bilinear Prior

Construct phase-specific bilinear prior coefficients using the selected active tap offsets.

All mandatory 9-tap or larger supports contain the central 3×3 neighborhood and can represent the required half-pixel bilinear prior.

Reject supports that cannot represent the configured fallback or prior.

Do not silently redistribute missing coefficients.

### 18.2 Sparse Support Constraints

Construct DC and first-moment constraint matrices using the actual sparse tap offsets.

Do not use the dense kernel dimensions as a substitute for the active support.

Validate constraint feasibility before solving.

## 19. Accumulator Projection

Reuse existing normal-equation accumulators.

For a dense parent support:

```text
Q = XᵀX

V = XᵀY
```

Let `S` contain the active tap indices of a derived support.

For one hash:

```python
Q_reduced = Q[np.ix_(S, S)]
V_reduced = V[S, :]
```

For multiple hashes:

```python
Q_reduced = Q[:, S, :][:, :, S]

V_reduced = V[:, S, :]
```

This permits independent retraining of smaller supports without rescanning the dataset.

### 19.1 Exact Reuse Conditions

Projection is valid only when the parent and derived accumulators use identical:

- Training images.
- Sample coordinates.
- Sample weights.
- Feature definitions.
- Feature thresholds.
- Hash assignments.
- Target values.
- Boundary eligibility.
- Augmentation.
- Coordinate conventions.

Use a common training margin for controlled support comparisons.

If independent accumulation would include additional boundary samples, do not claim exact equivalence to projected accumulators.

### 19.2 Solver Recalculation

Recalculate support-dependent properties after projection:

- Numerical rank.
- Condition number.
- Trace-normalized regularization.
- Bilinear prior.
- DC constraint matrix.
- First-moment constraint matrix.
- Fallback eligibility.

Do not reuse a regularization matrix derived for a different support.

### 19.3 Validation

Compare projected accumulators against independently accumulated systems.

Verify:

- Q values.
- V values.
- Sample counts.
- Target-square statistics.
- Solved coefficients.
- Reconstruction output.

Use FP64 numerical tolerances.

## 20. Optional Data-Driven Support Search

After mandatory geometric supports have been evaluated, optionally investigate data-driven support selection.

Use symmetry-preserving tap groups.

Potential groups include:

- Center tap.
- Inner axial taps.
- Inner diagonal taps.
- Outer axial taps.
- Outer off-axis taps.
- Outer corners.

Evaluate removal of a tap group by:

1. Projecting the parent accumulator.
2. Retraining the reduced support.
3. Applying the selected solver.
4. Evaluating development validation quality.
5. Recording filtering cost.
6. Measuring GPU performance for shortlisted supports.

Do not select support masks using external test data.

Do not use coefficient magnitude as the sole pruning criterion.

This experiment is optional and must not delay mandatory fixed-support evaluation.

## 21. Hash Configuration Optimization

Preserve the canonical hash ordering:

```text
hash =
    (angle_bin × strength_bins + strength_bin)
    × coherence_bins
    + coherence_bin
```

Define:

```text
A = angle bin count

S = strength bin count

C = coherence bin count

H = A × S × C

F = H × 4

T = active tap count
```

The number of coefficients is:

```text
N = H × T × 4
```

FP32 coefficient storage is:

```text
bytes = H × T × 16
```

Keep shared hash counts separate from phase-specific filter counts.

## 22. Angle Bin Search

Support:

```text
1
2
4
8
12
16
24
```

The primary search range is:

```text
4
8
12
16
24
```

A single angle bin disables orientation-dependent filter selection.

Preserve the validated orientation definition and PI-periodic quantization.

Do not introduce approximate `atan2()` implementations during this phase.

### 22.1 Angular Resolution

| Angle Bins | Angular Width |
|---:|---:|
| 2 | 90° |
| 4 | 45° |
| 8 | 22.5° |
| 12 | 15° |
| 16 | 11.25° |
| 24 | 7.5° |

Evaluate orientation-dependent reconstruction quality.

Reducing angle resolution may cause:

- Diagonal edge degradation.
- Orientation-dependent ringing.
- Loss of thin geometry.
- Reconstruction discontinuities near angular boundaries.

Aggregate PSNR alone is insufficient.

## 23. Strength Bin Search

Support:

```text
1
2
3
4
```

Prioritize:

```text
2
3
```

A single strength bin disables strength-dependent filter selection.

For multiple bins, thresholds must be:

- Finite.
- Strictly increasing.
- Derived using training data.
- Serialized in the model.
- Consistent between CPU and GPU inference.

Evaluate strength reduction using:

- Constant inputs.
- Smooth gradients.
- Low-contrast textures.
- High-contrast edges.
- Noisy regions.

Do not assume that fewer strength bins preserve the distinction between flat and detailed image regions.

## 24. Coherence Bin Search

Support:

```text
1
2
3
```

A single coherence bin disables coherence-dependent filter selection.

The existing preferred configuration uses two coherence bins.

Evaluate whether coherence discrimination is necessary for:

- Oriented edges.
- Corners.
- Intersections.
- Thin geometry.
- Isotropic textures.
- Repeating patterns.
- Noise.

Disabling coherence may eliminate coherence-specific square roots and division.

Measure the actual shader performance improvement.

Do not introduce a simplified coherence formula when coherence remains active.

## 25. Feature Removal Through Specialization

A feature dimension containing one bin does not affect hash selection.

Remove unused feature calculations through compile-time specialization.

Example:

```hlsl
#if RAISR_ANGLE_BINS > 1
    uint angleBin =
        ComputeAngleBin(tensor);
#else
    uint angleBin = 0;
#endif
```

```hlsl
#if RAISR_COHERENCE_BINS > 1
    uint coherenceBin =
        ComputeCoherenceBin(eigenvalues);
#else
    uint coherenceBin = 0;
#endif
```

### 25.1 Required Feature Dependencies

| Active Features | Tensor | Orientation | Eigenvalues | Coherence |
|---|---|---|---|---|
| All features | Yes | Yes | Yes | Yes |
| Angle + strength | Yes | Yes | Yes | No |
| Angle + coherence | Yes | Yes | Yes | Yes |
| Strength + coherence | Yes | No | Yes | Yes |
| Angle only | Yes | Yes | No* | No |
| Strength only | Yes | No | Yes | No |
| Coherence only | Yes | No | Yes | Yes |
| No features | No | No | No | No |

*The angle-only path may still require additional calculations if the validated degeneracy policy depends on them. Preserve exact classification semantics.

### 25.2 Complete Feature Bypass

When:

```text
A = 1
S = 1
C = 1
```

the selected hash is always zero.

The model becomes a non-adaptive learned four-phase reconstruction filter.

Bypass feature extraction when no other required operation depends on it.

Evaluate this configuration as a diagnostic lower bound and a potentially useful performance profile.

Do not assume it will satisfy RAISR quality requirements.

### 25.3 Numerical Equivalence

For each feature-disabled model, compare:

1. A generic shader that computes all features but ignores disabled dimensions.
2. A specialized shader that removes disabled feature calculations.

Require identical hash selection and equivalent filtering results.

Inspect DXIL to verify that unused operations were removed.

## 26. Hierarchical Hash Accumulator Merging

Reuse higher-resolution hash accumulators when coarse and fine partitions are mathematically compatible.

For uniform angle quantization, a 24-angle configuration can potentially be merged into:

```text
12
8
6
4
3
2
1
```

For example:

```python
coarse_angle = fine_angle // 3
```

maps a compatible 24-angle partition to an 8-angle partition.

Merge normal equations:

```text
Q_coarse = sum(Q_fine)

V_coarse = sum(V_fine)

count_coarse = sum(count_fine)
```

Merge all required target and weighted-sample statistics.

### 26.1 Strength and Coherence Merging

Merge threshold-based partitions only when the coarse thresholds are exact subsets of the fine thresholds.

The feature definitions and equality conventions must remain identical.

Newly recalibrated thresholds generally require reassignment of training samples.

### 26.2 Non-Nested Configurations

Do not merge 24 angle bins directly into 16 angle bins.

The boundaries are not generally nested.

Use a separately accumulated partition or another mathematically compatible parent configuration.

A higher-resolution common parent may be investigated if its storage and accumulation cost remain acceptable.

### 26.3 Floating-Point Boundary Validation

Mathematical nesting alone is insufficient if floating-point quantization produces different boundary assignments.

Validate the actual implemented fine-to-coarse mapping against direct coarse quantization.

Include samples at and near every relevant boundary.

If assignments differ, do not classify the merge as exact.

### 26.4 Image Contribution Statistics

Per-bucket distinct-image contribution counts cannot generally be obtained by summing distinct-image counts from child buckets.

Preserve image identifiers or suitable exact contribution tracking where required.

Document statistics that cannot be reconstructed exactly from cached accumulators.

### 26.5 Prohibited Shortcut

Do not average solved filter coefficients as a substitute for merging accumulated normal equations.

Retrain the merged systems using the selected solver.

## 27. Threshold Calibration

The Phase 2 report identified feature threshold calibration as a major reconstruction quality factor.

Treat thresholds as part of the trained model.

Support:

- Historical Phase 0 thresholds where compatible.
- Historical Phase 2 thresholds.
- Training-data quantile thresholds.
- Nested threshold subsets.
- Explicit configured thresholds.
- Validation-selected thresholds derived from training-data statistics.

### 27.1 Controlled Comparisons

Separate:

**Capacity comparison**

Change the number of hash bins while retaining compatible nested threshold boundaries.

**Calibration comparison**

Change threshold values while retaining the same number of bins.

**Best-candidate comparison**

Allow both bin count and threshold calibration to change.

Report these experiment categories separately.

Do not attribute all changes in quality to hash count.

### 27.2 Calibration Cache

Reuse calibration statistics across filter supports when the training sample population and feature definitions are identical.

Do not recalibrate features solely because the active tap mask changed.

## 28. Mandatory Initial Candidate Matrix

Use the following configurations as initial experiment seeds.

| ID | Kernel | Taps | A | S | C | Hashes | Filters |
|---|---|---:|---:|---:|---:|---:|---:|
| P00 | S25 | 25 | 8 | 3 | 2 | 48 | 192 |
| P01 | S9 | 9 | 4 | 2 | 1 | 8 | 32 |
| P02 | S9 | 9 | 8 | 2 | 2 | 32 | 128 |
| P03 | S9 | 9 | 8 | 3 | 2 | 48 | 192 |
| P04 | D13 | 13 | 8 | 3 | 2 | 48 | 192 |
| P05 | D13 | 13 | 8 | 2 | 1 | 16 | 64 |
| P06 | K17 | 17 | 8 | 3 | 2 | 48 | 192 |
| P07 | N21 | 21 | 8 | 3 | 2 | 48 | 192 |
| P08 | S25 | 25 | 4 | 2 | 2 | 16 | 64 |
| P09 | S25 | 25 | 8 | 2 | 2 | 32 | 128 |
| P10 | S25 | 25 | 12 | 3 | 2 | 72 | 288 |
| P11 | S25 | 25 | 16 | 3 | 3 | 144 | 576 |
| P12 | S25 | 25 | 24 | 3 | 3 | 216 | 864 |
| P13 | 7×7 | 49 | 8 | 3 | 2 | 48 | 192 |
| P14 | S25 | 25 | 1 | 1 | 1 | 1 | 4 |

These candidates are not final production profiles.

Use additional single-variable configurations to isolate individual feature contributions.

The 7×7 experiment may be assigned lower priority when resources are constrained.

## 29. Theoretical Cost Model

Calculate filtering arithmetic and coefficient storage for every candidate.

| ID | FP32 Storage | Future FP16 Storage | MACs/LR Pixel |
|---|---:|---:|---:|
| P00 | 18.750 KiB | 9.375 KiB | 100 |
| P01 | 1.125 KiB | 0.5625 KiB | 36 |
| P02 | 4.500 KiB | 2.250 KiB | 36 |
| P03 | 6.750 KiB | 3.375 KiB | 36 |
| P04 | 9.750 KiB | 4.875 KiB | 52 |
| P05 | 3.250 KiB | 1.625 KiB | 52 |
| P06 | 12.750 KiB | 6.375 KiB | 68 |
| P07 | 15.750 KiB | 7.875 KiB | 84 |
| P08 | 6.250 KiB | 3.125 KiB | 100 |
| P09 | 12.500 KiB | 6.250 KiB | 100 |
| P10 | 28.125 KiB | 14.0625 KiB | 100 |
| P11 | 56.250 KiB | 28.125 KiB | 100 |
| P12 | 84.375 KiB | 42.1875 KiB | 100 |
| P13 | 36.750 KiB | 18.375 KiB | 196 |
| P14 | 0.390625 KiB | 0.1953125 KiB | 100 |

These values exclude metadata, resource allocation padding, and alignment.

The FP16 column is provided only for future Phase 7 planning.

Do not implement FP16 coefficient storage during Phase 5.

## 30. Staged Experiment Plan

### Stage A — Reference Reproduction

Reproduce:

- Historical Phase 3 GPU inference.
- Phase 4 headless inference.
- Selected Phase 4.5 format validation.
- Historical Phase 2 quality results where artifacts are available.

### Stage B — Solver and DC Investigation

Evaluate S0 through S4 using the reference 5×5, 8×3×2 architecture.

Measure constant response, phase consistency, reconstruction quality, and filter stability.

### Stage C — Dense Support Search

Evaluate:

```text
3×3
5×5
7×7
```

Keep the hash configuration fixed.

### Stage D — Sparse Support Search

Evaluate:

```text
S9
D13
K17
N21
S25
```

Use compatible accumulator projection.

### Stage E — Hash Dimension Search

Use shortlisted supports.

Change one hash dimension at a time before evaluating joint configurations.

### Stage F — Feature Ablation

Evaluate:

```text
Angle only
Strength only
Coherence only
Angle + strength
Angle + coherence
Strength + coherence
All features
No features
```

Train independent filter banks for every feature combination.

### Stage G — Joint Candidate Screening

Evaluate the mandatory candidate matrix.

Use development data to remove clearly unsuitable configurations.

### Stage H — GPU Screening

Compile and numerically validate shortlisted shaders.

Measure actual hardware execution time.

### Stage I — Final Training

Retrain finalists using the standard or extended training dataset where available.

Freeze:

- Support geometry.
- Hash dimensions.
- Feature thresholds.
- Solver configuration.
- Constraints.
- Fallback policy.

### Stage J — Independent Evaluation

Evaluate the frozen finalists on previously unused evaluation data.

Generate quality, artifact, performance, and uncertainty reports.

Do not return to parameter tuning based on the final external test results.

## 31. Model Format Extension

Extend the existing model format to support explicit sparse tap offsets.

Illustrative metadata:

```json
{
  "algorithm": "raisr_polyphase",
  "filter_domain": "lr",
  "feature_domain": "lr",
  "upscale_factor": 2,
  "kernel": {
    "name": "diamond_13",
    "width": 5,
    "height": 5,
    "tap_count": 13,
    "tap_order": "row_major",
    "offsets": [
      [0, -2],
      [-1, -1],
      [0, -1],
      [1, -1],
      [-2, 0],
      [-1, 0],
      [0, 0],
      [1, 0],
      [2, 0],
      [-1, 1],
      [0, 1],
      [1, 1],
      [0, 2]
    ]
  },
  "hash": {
    "angle_bins": 8,
    "strength_bins": 3,
    "coherence_bins": 2
  },
  "phase_count": 4,
  "coefficient_layout": "hash_tap_phase",
  "coefficient_precision": "float32"
}
```

This example omits other mandatory metadata already defined by the existing model format.

Version the format extension.

### 31.1 Dense Model Compatibility

Preserve compatibility with valid dense model packages.

Historical models containing the incorrect `output_clamp` description may require the documented Phase 4.5 metadata migration.

Do not claim compatibility with invalid metadata.

Preserve original trained coefficients during metadata migration.

### 31.2 Output Range Policy

The canonical output policy must match the corrected Phase 4.5 contract:

```text
Raw filtered luminance is not independently clipped.

Chrominance is reconstructed using the validated
bilinear interpolation convention.

YCbCr-to-RGB conversion is performed.

Final RGB is saturated to [0,1].

Alpha is set to one.
```

Do not reintroduce raw luminance clipping.

### 31.3 Coefficient Layout

Preserve:

```text
weights[hash][active_tap][phase]
```

The flattened coefficient index is:

```text
index =
    (hash × active_tap_count + tap)
    × 4
    + phase
```

Do not store zero-filled coefficients for inactive taps.

## 32. Shader Specialization

Extend the existing FP32 direct-load implementation.

Generate shader configuration constants from validated model metadata.

Example:

```hlsl
#define RAISR_FILTER_TAPS       13
#define RAISR_FILTER_RADIUS     2

#define RAISR_ANGLE_BINS        8
#define RAISR_STRENGTH_BINS     3
#define RAISR_COHERENCE_BINS     2

#define RAISR_FEATURE_RADIUS    2

#define RAISR_GROUP_SIZE_X      8
#define RAISR_GROUP_SIZE_Y      8
```

Generate tap offsets automatically:

```hlsl
static const int2 RAISR_TAP_OFFSETS[
    RAISR_FILTER_TAPS
] =
{
    int2( 0, -2),

    int2(-1, -1),
    int2( 0, -1),
    int2( 1, -1),

    int2(-2,  0),
    int2(-1,  0),
    int2( 0,  0),
    int2( 1,  0),
    int2( 2,  0),

    int2(-1,  1),
    int2( 0,  1),
    int2( 1,  1),

    int2( 0,  2)
};
```

Do not independently maintain incompatible tap offset definitions in Python, C++, and HLSL.

### 32.1 Luminance Patch Representation

Separate the loaded luminance neighborhood from the active filtering support.

For example:

```text
Feature neighborhood:
    5×5

Filter support:
    13 active taps

Chroma support:
    Existing validated bilinear neighborhood
```

Do not reduce the loaded feature neighborhood solely because the filter has fewer active taps.

Allow the compiler to eliminate samples that are provably unnecessary.

### 32.2 Sparse Filtering

Use FP32 coefficients and four FP32 accumulators.

Conceptual implementation:

```hlsl
float4 ApplySparseFilter(
    LumaPatch patch,
    uint hash)
{
    float4 result = 0.0f;

    uint base =
        hash * RAISR_FILTER_TAPS;

    [unroll]
    for (uint tap = 0;
         tap < RAISR_FILTER_TAPS;
         ++tap)
    {
        int2 offset =
            RAISR_TAP_OFFSETS[tap];

        float sample =
            LoadPatchSample(patch, offset);

        float4 weights =
            FilterWeights[base + tap];

        result = mad(
            sample,
            weights,
            result);
    }

    return result;
}
```

Prefer compile-time constant offsets.

If generated DXIL contains unnecessary dynamic indexing, evaluate generated explicit tap expressions.

Do not introduce per-pixel dynamic support masks.

### 32.3 Reference Preservation

Retain the original dense 5×5 Phase 3 shader.

Validate the generalized dense 5×5 implementation against the original shader using identical coefficients and configuration.

Preserve both variants for historical and architectural comparisons.

## 33. Runtime Integration

Extend the existing `raisr::Upscaler` and headless runtime.

Support:

- Dense model loading.
- Sparse model loading.
- Explicit tap offset validation.
- Multiple hash layouts.
- Feature-disabled configurations.
- Compatible shader selection.
- Independent input/output resource formats.
- Model fingerprint validation.
- Shader fingerprint validation.

### 33.1 Shader Specialization Selection

The runtime must not assume that every model uses the preferred 48-hash configuration.

Support multiple compiled shader configurations without manually replacing shader files between benchmark workloads.

At minimum, support a deterministic mapping between model configuration fingerprints and shader bytecode.

Runtime shader compilation is optional.

### 33.2 Pipeline Cache Key

Include all shader-affecting properties:

- Algorithm variant.
- Active tap offsets.
- Filter bounding dimensions.
- Hash dimensions.
- Feature definitions.
- Feature thresholds when embedded.
- Gaussian weights when embedded.
- Enabled feature set.
- Resource format specialization.
- Thread group dimensions.
- Shader source fingerprint.
- Compiler version and options.

Two models with identical tap counts but different tap offsets must not automatically share an incompatible shader.

### 33.3 Headless Execution

All Phase 5 experiments must be executable without:

- Dear ImGui.
- A visible application window.
- A swap chain.
- Interactive model selection.
- Manual shader file replacement.

The interactive viewer may be extended later.

## 34. Numerical Validation

Validate every shortlisted model against its corresponding CPU reference.

Do not compare a newly trained candidate against the historical model output and interpret legitimate model differences as implementation errors.

### 34.1 Fixed-Hash Validation

Verify:

- Active tap offsets.
- Tap ordering.
- Coefficient indexing.
- Phase ordering.
- Boundary handling.
- Raw filtered luminance.
- Final RGB reconstruction.

Use CPU-generated reference hash maps.

### 34.2 Feature Validation

Verify:

- Required gradients.
- Structure tensor.
- Orientation.
- Strength.
- Coherence.
- Disabled-feature behavior.
- Quantized feature bins.
- Combined hash.

Preserve the established mathematical feature definitions.

### 34.3 Direct Tap Probes

Generate diagnostic filter banks that activate one tap at a time.

Verify all active tap coordinates.

Include:

- Center tap.
- Negative X offsets.
- Positive X offsets.
- Negative Y offsets.
- Positive Y offsets.
- Outer sparse taps.
- Phase-specific coefficients.

### 34.4 Boundary Validation

Test:

- 1×1 images.
- 1×N images.
- N×1 images.
- Images smaller than the filter support.
- Odd image dimensions.
- Non-multiple-of-eight dimensions.
- Image corners.
- Partial thread groups.

Preserve the existing multi-stage boundary semantics of gradient computation and tensor aggregation.

### 34.5 Numerical Acceptance

Freeze acceptance criteria before evaluating finalists.

Preserve validated Phase 3 tolerances where applicable.

Require:

- Exact coefficient indexing.
- Exact phase mapping.
- Exact unambiguous hash classification.
- Valid hash ranges.
- No out-of-bounds accesses.
- No non-finite output values.
- Matching-hash reconstruction within validated tolerance.

Preserve the known adversarial orientation-boundary findings.

Classify all unexpected hash mismatches.

Do not use arbitrary threshold offsets or snapping to hide mismatches.

## 35. GPU Resource Format Policy

Maintain two separate evaluation paths.

### 35.1 Numerical Reference Path

Use RGBA32F input and output.

Preserve FP32 coefficients and FP32 shader arithmetic.

This path establishes algorithmic and implementation correctness.

### 35.2 Practical Performance Path

Use the selected Phase 4.5 benchmark configuration.

Evaluate the practical effects of resource storage quantization separately.

When practical input storage differs from RGBA32F, generate an equivalently quantized CPU reference input.

### 35.3 Cross-Format Comparisons

Report separately:

- Algorithm quality using RGBA32F.
- Input quantization effects.
- Hash changes caused by input quantization.
- Output storage quantization.
- Practical reconstructed image quality.
- Practical GPU execution time.

Do not interpret all differences between RGBA32F and RGBA16F as algorithmic regression.

Do not attribute all performance improvement from texture-format reduction to filter architecture optimization.

## 36. GPU Benchmarking

Use the frozen Phase 5 benchmark contract.

### 36.1 Primary Resolution

```text
LR input:
    1920 × 1080

HR output:
    3840 × 2160

Scale:
    2×

Thread group:
    8 × 8

Dispatch:
    240 × 135 × 1
```

Keep thread group dimensions unchanged during the primary architecture comparisons.

Thread group optimization belongs to Phase 6.

### 36.2 Additional Resolutions

Evaluate finalists at:

```text
640 × 360   → 1280 × 720

960 × 540   → 1920 × 1080

1280 × 720  → 2560 × 1440

1920 × 1080 → 3840 × 2160
```

Treat additional resolutions as supplementary unless included in the frozen contract.

### 36.3 Content Categories

Use:

- Flat images.
- Smooth gradients.
- Oriented edges.
- High-frequency textures.
- Fine geometry.
- Mixed synthetic scenes.
- Seeded random noise.
- Natural images, when available.
- Rendered images, when available.

Use identical input data for all compared candidates.

Record input fingerprints.

### 36.4 Benchmark Protocol

Use the frozen benchmark protocol.

If Phase 4.5 selected the following defaults, preserve them:

```text
Warm-up dispatches:       100

Measured dispatches:      500

Independent repetitions:  3
```

Interleave or randomize candidate execution order where practical.

Record actual order and environmental conditions.

Do not use a single flat image as the only workload.

### 36.5 Timing Metrics

Report:

- Minimum GPU time.
- Maximum GPU time.
- Mean GPU time.
- Median GPU time.
- Standard deviation.
- p1.
- p95.
- p99.
- Output megapixels per second.
- Speedup relative to R0.
- Speedup relative to R1.

Keep dispatch-only and complete-workload results separate.

For small timing differences, report independent-run variability.

Do not rank candidates using timing differences that cannot be distinguished reliably from measurement noise.

## 37. Bandwidth-Limitation Analysis

Retain the Phase 4.5 diagnostic workloads:

```text
WriteOnly
ReadAndReplicate
Nearest
Bilinear
Bicubic
FixedHashRAISR
FullRAISR
```

Use these workloads to interpret candidate performance.

### 37.1 Filtering Cost

For shortlisted configurations, compare fixed-hash filtering with full inference.

This provides supporting evidence about the effect of feature extraction.

Do not subtract two independently measured shader timings and claim the difference represents exact feature extraction cost.

GPU instruction scheduling, cache behavior, register pressure, and memory operations may overlap.

### 37.2 Output Bandwidth

If practical resource formats remain bandwidth-limited:

- Report this limitation.
- Preserve complete inference as the primary practical measurement.
- Use supplementary diagnostic workloads.
- Investigate candidate differences at additional resolutions.
- Use hardware profiling counters where available.

Do not replace practical full-image timing with artificial arithmetic-only timing when selecting real-time profiles.

A diagnostic speedup must be identified as such.

### 37.3 Logical Traffic

Calculate logical coefficient loads:

```text
coefficient_bytes_per_lr_pixel =
    active_tap_count × 16
```

| Taps | Logical Coefficient Bytes/LR Pixel |
|---:|---:|
| 9 | 144 |
| 13 | 208 |
| 17 | 272 |
| 21 | 336 |
| 25 | 400 |
| 49 | 784 |

These are logical shader accesses.

They are not measured external VRAM traffic.

Do not infer physical memory bandwidth from logical loads alone.

## 38. Hardware Profiling

Where available, collect:

- GPU memory throughput.
- Cache behavior.
- Shader occupancy.
- Register usage.
- Execution stalls.
- Arithmetic instruction distribution.
- Transcendental operation utilization.

Use suitable hardware profiling tools.

Do not infer actual hardware register pressure or occupancy solely from DXIL temporary values.

RenderDoc capture may be used to verify:

- Dispatch dimensions.
- Bound resources.
- Coefficient buffer sizes.
- Shader specialization.
- Resource formats.
- Absence of unexpected intermediate images.

Keep capture instrumentation outside the primary benchmark measurements.

Unavailable profiling tools must not block all candidate evaluation.

## 39. Shader Instruction Analysis

Inspect generated DXIL for the primary candidate families.

Record:

- Texture loads.
- Structured buffer loads.
- Floating-point multiply-add operations.
- Square roots.
- Orientation computation.
- Division.
- Dynamic indexing.
- Loop unrolling.
- Conditional branches.
- Output UAV stores.

Verify that:

- Sparse shaders execute only active filtering taps.
- Disabled features are eliminated.
- The complete feature path is bypassed for non-adaptive models.
- No unexpected intermediate image is allocated.
- Raw inference remains a single compute dispatch.

Treat DXIL inspection as supporting evidence rather than a substitute for hardware measurement.

## 40. Image Quality Evaluation

Preserve the existing evaluation methodology.

Report:

- Luminance PSNR.
- RGB PSNR.
- Luminance SSIM.
- RGB SSIM.
- Mean absolute error.
- Root mean squared error.
- Maximum absolute error.
- Flat-region reconstruction error.
- Edge-region reconstruction error.
- Per-phase error.
- Block-boundary gradient error.
- Periodic 2×2 residual energy.
- Overshoot.
- Undershoot.
- Out-of-range output ratio.
- Noise amplification.

The existing Phase 4 native metric implementation does not provide SSIM.

Use the existing Python reference evaluator for SSIM and advanced metrics.

Do not omit these metrics merely because the headless C++ runtime does not implement them natively.

Use identical:

- Source images.
- LR/HR alignment.
- Color representation.
- Border exclusion.
- Metric definitions.
- Output clipping policy.

## 41. Orientation-Dependent Quality Evaluation

Generate slanted edges spanning the PI-periodic orientation range.

Use a configurable increment, initially one or two degrees.

Evaluate:

- Edge reconstruction error.
- Ringing.
- Overshoot.
- Undershoot.
- Thin-line preservation.
- Per-phase error.
- Hash distribution.

Include multiple:

- Contrast levels.
- Edge positions.
- Subpixel offsets.
- Line widths.
- Background luminance levels.

Plot reconstruction quality against edge orientation.

Investigate discontinuities near hash boundaries.

Do not use only horizontal, vertical, and 45-degree test edges.

## 42. Phase Artifact Evaluation

The original V3 architecture generates four output pixels using independent phase-specific coefficients.

Evaluate artifacts associated with:

- Constant-region phase bias.
- 2×2 periodic reconstruction error.
- Block-boundary discontinuities.
- Gradient inconsistencies.
- Phase-dependent overshoot.

Compare:

- Unconstrained training.
- Bilinear-prior regularization.
- DC-constrained training.
- DC and first-moment constrained training.

Measure both raw luminance and final clipped RGB.

Do not use a simple phase-boundary error ratio without also reporting absolute error.

Ratios may become unstable when the denominator approaches zero.

## 43. Feature Boundary Sensitivity

Evaluate static reconstruction sensitivity to small controlled input perturbations.

Examples:

```text
Small intensity changes

Small contrast changes

Small edge rotations

Small subpixel translations
```

Measure:

- Hash transition rate.
- Raw luminance change.
- Maximum reconstruction change.
- Local error.
- Phase inconsistency.
- Sensitivity near quantization boundaries.

Distinguish input changes that legitimately alter the image from excess instability introduced by hard filter selection.

Where practical, compare reconstruction change against the corresponding ground-truth change.

This is a static sensitivity investigation.

Do not claim that temporal stability has been validated.

Temporal sequence evaluation belongs to Phase 11.

## 44. Filter Stability Analysis

Report for every model:

- Numerical rank.
- Condition number.
- Raw bucket sample count.
- Distinct contributing image count.
- Effective sample count where applicable.
- Directly solved bucket count.
- Regularized bucket count.
- Pooled-fallback bucket count.
- Bilinear-fallback bucket count.
- Evaluation-time fallback usage.
- Maximum absolute coefficient.
- L1 norm.
- L2 norm.
- DC residual.
- First-moment residual.

Use evaluation-time hash occupancy to calculate weighted filter statistics.

Do not select configurations based only on the percentage of directly solved filters.

Smaller hash layouts may improve bucket sample coverage while reducing feature discrimination.

Quantify both effects.

## 45. Hash Occupancy Export

Reuse or complete the Phase 4.5 headless hash occupancy infrastructure.

Export:

```text
hash_id

pixel_count

pixel_fraction

angle_bin

strength_bin

coherence_bin
```

Validate:

```text
sum(pixel_count) =
    input_width × input_height
```

Also report:

- Active hash count.
- Empty hash count.
- Most frequently selected hashes.
- Least frequently selected hashes.
- Feature dimension distributions.
- Occupancy-weighted coefficient norms.

Associate occupancy results with the model, shader, input image, and resource format fingerprints.

Do not introduce occupancy atomics into the normal reference shader.

## 46. Statistical Evaluation

Use paired per-image quality differences.

Initial bootstrap configuration:

```text
Iterations:       10,000

Confidence level: 95%

Seed:             Configurable
```

For rendered image sequences, group observations by scene or sequence where required.

Report:

- Mean paired difference.
- Median paired difference.
- Confidence interval.
- Worst-image regression.
- Regression frequency.

For GPU performance, report independent-run variation.

Do not treat hundreds of consecutive dispatches as independent hardware environments.

For final candidate selection, distinguish development screening from independent confirmation.

## 47. Provisional Quality Budgets

Use the following initial engineering budgets relative to R1.

| Profile | Maximum Mean PSNR Loss | Maximum Mean SSIM Loss |
|---|---:|---:|
| Quality | 0.05 dB | 0.001 |
| Balanced | 0.10 dB | 0.002 |
| Fast | 0.20 dB | 0.005 |
| Ultra Fast | 0.40 dB | 0.010 |

These are proposed engineering thresholds, not established perceptual quality standards.

Review their suitability using development validation results.

Freeze the final thresholds before independent evaluation.

### 47.1 Statistical Approval

Classify each candidate as:

```text
VALIDATED_WITHIN_BUDGET

PROMISING_BUT_INCONCLUSIVE

OUTSIDE_BUDGET

NOT_EVALUATED
```

For a statistically validated quality budget, the applicable confidence interval must support the declared non-inferiority margin.

A favorable mean result alone is insufficient.

### 47.2 Artifact Approval

A candidate must not be approved solely because its average PSNR is within budget.

Evaluate:

- Ringing.
- Checkerboard artifacts.
- Constant-region bias.
- Phase artifacts.
- Thin-line loss.
- Orientation-dependent defects.
- Noise amplification.

Establish artifact acceptance thresholds before independent finalist evaluation.

### 47.3 Overall Quality Gate

Preserve the Phase 2 quality requirements relative to an appropriate original or learned quality reference.

The Ultra Fast budget relative to R1 must not automatically override the broader architectural quality requirements.

If no configuration satisfies the required quality criteria, do not approve that profile.

## 48. Performance Targets

Retain the project's long-term performance objectives:

| Profile | Aspirational 1080p-to-4K GPU Time |
|---|---:|
| Ultra Fast | 0.25 ms |
| Fast | 0.50 ms |
| Balanced | 0.75 ms |
| Quality | 1.50 ms |

These are roadmap-level targets.

They are not mandatory Phase 5 acceptance thresholds.

Record the selected resource formats and GPU environment when evaluating progress toward these targets.

Do not directly compare a practical RGBA16F result against the historical RGBA32F result and attribute the complete improvement to filter optimization.

Measure architectural speedup against a matched reference using identical formats.

## 49. Pareto Frontier Analysis

Generate a measured quality-versus-performance Pareto frontier.

Candidate A nominally dominates candidate B when:

```text
quality_A >= quality_B

gpu_time_A <= gpu_time_B
```

with at least one strict improvement.

### 49.1 Required Comparisons

Generate:

- GPU time versus luminance PSNR.
- GPU time versus luminance SSIM.
- GPU time versus phase artifact metrics.
- GPU time versus coefficient storage.
- Active tap count versus GPU time.
- Hash count versus GPU time.
- Coefficient storage versus reconstruction quality.
- Feature complexity versus GPU time.
- Required halo versus reconstruction quality.

### 49.2 Separate Frontiers

Maintain separate results for:

```text
RGBA32F numerical reference

Selected practical performance format

Supplementary SDR format, when applicable
```

Do not combine timing results from different GPUs, formats, queue types, or timing policies into one undifferentiated frontier.

### 49.3 Uncertainty

Distinguish:

- Nominal domination.
- Statistically supported domination.
- Inconclusive performance differences.
- Inconclusive quality differences.

Do not discard a candidate merely because of a negligible measured difference within uncertainty.

### 49.4 Multi-Objective Selection

Do not collapse all measured properties into an arbitrary single weighted score.

Keep the trade-offs visible.

Retain candidates that provide a justified advantage in quality, execution time, coefficient storage, feature complexity, halo size, or numerical stability.

## 50. Candidate Profile Selection

Select profiles using actual measurements.

### 50.1 Reference

Always retain the original validated FP32 reference.

### 50.2 Ultra Fast

Select the lowest measured-cost configuration that satisfies the applicable quality and artifact requirements.

Potential candidates include:

```text
3×3 filters
13-tap diamond filters
Reduced angle bins
Reduced strength bins
Coherence disabled
```

### 50.3 Fast

Select a configuration offering a justified GPU performance improvement while meeting the Fast quality budget.

### 50.4 Balanced

Select a practical quality/performance compromise.

The original 5×5, 8×3×2 architecture remains an eligible candidate.

### 50.5 Quality

Select the strongest suitable reconstruction configuration.

Do not assume that more taps or hash buckets necessarily improve quality.

### 50.6 Selection Restrictions

Do not force the creation of four distinct profiles.

If multiple profile categories select the same architecture, document the result.

If no candidate satisfies a category, mark it unapproved.

If natural-image validation is unavailable, all newly selected profiles must remain provisional.

## 51. Phase 6 Candidate Selection

Retain a small set of representative configurations for Groupshared memory optimization.

Select, where supported by evidence:

1. The historical dense 5×5 reference.
2. The strongest practical optimized candidate.
3. A reduced-tap candidate.
4. A reduced-feature candidate, if materially different.

Do not require four configurations if fewer are sufficient.

Preserve representative architectural diversity so that Phase 6 does not optimize only one configuration that may later be rejected.

Freeze model coefficients and thresholds during subsequent Groupshared memory comparisons.

Phase 6 must measure shader execution improvements without simultaneously retraining the model.

## 52. Profile Metadata

Generate a machine-readable profile manifest.

Example:

```json
{
  "profile": "fast",
  "approval_status": "provisional",
  "algorithm": "v3",
  "scale": 2,
  "kernel": "diamond_13",
  "tap_count": 13,
  "filter_radius": 2,
  "feature_radius": 2,
  "required_halo": 2,
  "angle_bins": 8,
  "strength_bins": 2,
  "coherence_bins": 1,
  "hash_count": 16,
  "filter_count": 64,
  "coefficient_precision": "float32",
  "coefficient_bytes": 3328,
  "solver": "bilinear_prior_dc",
  "model_fingerprint": "...",
  "shader_fingerprint": "...",
  "quality_results": null,
  "gpu_benchmark_results": null
}
```

This example does not imply that the configuration has been selected.

Replace result fields only with actual measurements.

Include dataset provenance, numerical validation status, and production approval status.

## 53. Command-Line Tools

Extend the existing command-line and experiment infrastructure.

The following commands describe the required capabilities.

Adapt exact syntax to existing repository conventions.

### 53.1 Inspect Kernel Support

```powershell
uv run python tools/inspect_kernel_support.py `
    --kernel diamond_13
```

### 53.2 Analyze DC Response

```powershell
uv run python tools/analyze_dc_response.py `
    --model models/reference `
    --output outputs/phase5/dc
```

### 53.3 Project an Accumulator

```powershell
uv run raisr project-accumulator `
    --input outputs/accumulators/dense_5x5.npz `
    --kernel diamond_13 `
    --output outputs/accumulators/diamond_13.npz
```

### 53.4 Merge Hash Buckets

```powershell
uv run raisr merge-accumulator `
    --input outputs/accumulators/hash_24_3_3.npz `
    --angle-bins 8 `
    --output outputs/accumulators/hash_8_3_3.npz
```

Reject incompatible partitions.

### 53.5 Execute Solver Search

```powershell
uv run python experiments/phase5/run_solver_search.py `
    --config configs/phase5/experiments/solver_search.toml `
    --output outputs/phase5/solver_search
```

### 53.6 Execute Kernel Search

```powershell
uv run python experiments/phase5/run_kernel_search.py `
    --config configs/phase5/experiments/kernel_search.toml `
    --output outputs/phase5/kernel_search
```

### 53.7 Execute Hash Search

```powershell
uv run python experiments/phase5/run_hash_search.py `
    --config configs/phase5/experiments/hash_search.toml `
    --output outputs/phase5/hash_search
```

### 53.8 Execute Feature Ablation

```powershell
uv run python experiments/phase5/run_feature_ablation.py `
    --config configs/phase5/experiments/feature_ablation.toml `
    --output outputs/phase5/feature_ablation
```

### 53.9 Execute GPU Benchmarks

```powershell
RAISRStudio.exe `
    --headless `
    --benchmark `
    --config configs/phase5/experiments/gpu_benchmark.toml `
    --output-dir outputs/phase5/benchmarks
```

Use the actual existing executable name.

### 53.10 Generate Pareto Analysis

```powershell
uv run python tools/analyze_pareto.py `
    --quality outputs/phase5/quality `
    --benchmarks outputs/phase5/benchmarks `
    --output outputs/phase5/pareto
```

Provide meaningful help output, structured results, and nonzero exit codes on failure.

## 54. Experiment Reproducibility

Every training experiment must have a unique identity derived from:

- Dataset fingerprint.
- Degradation configuration.
- Sample eligibility.
- Sample coordinates or sampling configuration.
- Augmentation.
- Feature definitions.
- Feature thresholds.
- Hash dimensions.
- Kernel support.
- Solver configuration.
- Constraint configuration.
- Relevant random seeds.
- Source revision.

GPU benchmark identities must additionally include:

- Model fingerprint.
- Shader fingerprint.
- GPU adapter.
- Driver.
- Input format.
- Output format.
- Queue type.
- Thread group dimensions.
- Timing boundaries.
- Barrier and submission policies.
- Workload fingerprint.

Preserve intermediate artifacts.

Do not silently overwrite previous experiments.

## 55. Automated Tests

Preserve all existing Phase 0 through Phase 4.5 tests.

Add tests for the following components.

### 55.1 Kernel Support

- Dense support generation.
- Sparse support generation.
- Exact active tap counts.
- D4 support symmetry.
- Canonical tap ordering.
- Duplicate offset rejection.
- Bounding radius calculation.
- Complete input halo calculation.

### 55.2 Accumulator Projection

- Dense-to-dense projection.
- Dense-to-sparse projection.
- Q submatrix extraction.
- V row extraction.
- Sample count preservation.
- Target statistics preservation.
- Equivalence with independent accumulation.

### 55.3 Hash Merging

- Compatible angle-bin merging.
- Compatible threshold merging.
- Non-nested partition rejection.
- Boundary classification.
- Sample count preservation.
- Weighted-statistic preservation.
- Independent accumulation equivalence.

### 55.4 Solvers

- Bilinear-prior regularization.
- DC constraints.
- First-moment constraints.
- Sparse support solving.
- Infeasible constraint rejection.
- Prior compatibility.
- Numerical rank handling.
- Non-finite coefficient rejection.

### 55.5 Feature Removal

- Single-bin feature dimensions.
- Disabled orientation.
- Disabled strength.
- Disabled coherence.
- Complete feature bypass.
- Specialized versus generic shader equivalence.

### 55.6 Model Format

- Valid dense model compatibility.
- Sparse model serialization.
- Sparse model deserialization.
- Explicit tap ordering.
- Coefficient indexing.
- Output clamp metadata validation.
- Shader compatibility rejection.
- Fingerprint generation.

### 55.7 GPU Validation

- Dense candidate inference.
- Sparse candidate inference.
- Fixed-hash filtering.
- Direct tap probes.
- Feature-disabled inference.
- Output phase mapping.
- Boundary handling.
- Format-specific validation.
- Repeated dispatch correctness.

### 55.8 Analysis

- DC response calculation.
- Per-phase artifact metrics.
- Hash occupancy statistics.
- Paired bootstrap.
- Benchmark aggregation.
- Pareto domination.
- Profile selection.
- Missing result handling.

## 56. End-to-End Smoke Test

Implement a deterministic optimization smoke test that does not require external dataset downloads.

The test must:

1. Generate a small synthetic dataset.
2. Prepare aligned LR/HR image pairs.
3. Calibrate features.
4. Accumulate a dense reference system.
5. Project a 3×3 accumulator.
6. Project a 13-tap accumulator.
7. Project the corrected 17-tap accumulator.
8. Merge compatible hash buckets.
9. Solve DC-constrained filters.
10. Export runtime model packages.
11. Generate shader configurations.
12. Compile representative shader variants.
13. Execute CPU inference.
14. Execute GPU inference when supported.
15. Validate CPU/GPU parity.
16. Execute a short hardware benchmark.
17. Generate a candidate comparison report.

Do not require full-scale training or 500-iteration benchmark suites during ordinary CI execution.

## 57. Continuous Integration

Extend existing CI where practical.

Required validation categories:

| Environment | Validation |
|---|---|
| Windows | Python tests, C++ tests, shader compilation, runtime build |
| Linux | Portable Python training and analysis tests |
| WARP, if supported | Selected GPU functional tests |
| Hardware GPU runner | Numerical validation and candidate benchmarks |

Compile representative configurations covering:

```text
3×3 dense

5×5 dense

13-tap sparse

17-tap sparse

21-tap sparse

Reduced angle bins

Single strength bin

Single coherence bin

Single shared hash
```

Use explicit statuses:

```text
PASS
FAIL
SKIPPED_NO_GPU
SKIPPED_UNSUPPORTED_FORMAT
BLOCKED_MISSING_MODEL
BLOCKED_MISSING_DATASET
NOT_EXECUTED
```

Do not count skipped tests as successful GPU validation.

Do not compare WARP timings with hardware GPU timings.

## 58. Output Artifacts

Generate the following structure:

```text
outputs/phase5/
├── audit/
├── reference/
│   ├── historical_reference.json
│   ├── matched_reference.json
│   └── reproduction_results.json
├── datasets/
├── calibration/
├── accumulators/
├── dc_analysis/
│   ├── coefficient_sums.csv
│   ├── constant_response.csv
│   └── phase_bias.csv
├── solver_search/
├── kernel_search/
│   ├── metrics.csv
│   └── support_analysis.csv
├── hash_search/
│   ├── metrics.csv
│   └── bucket_statistics.csv
├── feature_ablation/
├── models/
├── gpu_validation/
│   ├── numerical_errors.csv
│   ├── hash_mismatches.csv
│   └── shader_compilation.json
├── benchmarks/
│   ├── historical_rgba32f/
│   ├── practical_format/
│   ├── diagnostic_workloads/
│   └── environment.json
├── occupancy/
├── quality/
│   ├── metrics.csv
│   ├── confidence_intervals.json
│   ├── orientation_metrics.csv
│   ├── phase_metrics.csv
│   └── boundary_sensitivity.csv
├── pareto/
│   ├── candidate_summary.csv
│   ├── frontier.json
│   └── plots/
└── final/
    ├── selected_profiles.json
    ├── profile_comparison.csv
    └── phase6_candidates.json
```

Generate only actual measured results.

Do not use fabricated performance measurements, hypothetical quality scores, or placeholder profiling counters.

## 59. Documentation

Create or update the following documents.

### `docs/filter_support_optimization.md`

Document:

- Dense filter support.
- Sparse support geometry.
- Tap ordering.
- Support symmetry.
- Halo requirements.
- Accumulator projection.
- Retraining requirements.
- Measured quality and performance.

### `docs/sparse_kernel_format.md`

Document:

- Model format extension.
- Active tap offsets.
- Coefficient layout.
- Backward compatibility.
- Metadata migration.
- Shader specialization.

### `docs/hash_configuration_optimization.md`

Document:

- Angle-bin experiments.
- Strength-bin experiments.
- Coherence-bin experiments.
- Feature removal.
- Threshold calibration.
- Compatible accumulator merging.
- Bucket statistics.

### `docs/dc_constrained_training.md`

Document:

- Historical DC response findings.
- Equality-constrained training.
- Bilinear-prior regularization.
- First-moment constraints.
- Constant-input results.
- Phase consistency results.

### `docs/profile_selection.md`

Document:

- Training datasets.
- Independent evaluation datasets.
- Quality budgets.
- Benchmark contract.
- Statistical uncertainty.
- Pareto frontier.
- Selected candidates.
- Rejected candidates.
- Approval status.

## 60. Phase 5 Report

Create:

```text
docs/phase5_report.md
```

Include:

1. Executive summary.
2. Initial repository audit.
3. Phase 4.5 completion status.
4. Frozen benchmark contract.
5. Reference model reproduction.
6. Dataset availability.
7. Natural-image validation status.
8. DC response investigation.
9. Constrained training results.
10. Regularization results.
11. Dense filter results.
12. Sparse filter results.
13. Accumulator projection validation.
14. Compatible hash merging validation.
15. Angle-bin optimization.
16. Strength-bin optimization.
17. Coherence-bin optimization.
18. Feature-removal experiments.
19. Threshold calibration.
20. Bucket occupancy.
21. Filter conditioning.
22. Orientation-dependent quality.
23. Phase consistency.
24. Boundary sensitivity.
25. CPU/GPU numerical validation.
26. DXIL inspection.
27. Resource-format-specific measurements.
28. Hardware GPU benchmarks.
29. Bandwidth limitation analysis.
30. Hardware profiling, where available.
31. Statistical evaluation.
32. Quality-versus-performance Pareto frontier.
33. Selected provisional profiles.
34. Rejected candidates.
35. Automated test results.
36. Remaining limitations.
37. Phase 6 recommendations.
38. Final acceptance status.

Clearly distinguish:

```text
Measured results

Theoretical calculations

Provisional engineering targets

Unverified hypotheses

Skipped experiments

Blocked experiments
```

Do not silently leave failed or incomplete work out of the report.

## 61. Preparation for Phase 6

Create:

```text
docs/phase6_recommendation.md
```

For every selected candidate, provide:

- Model identifier.
- Model fingerprint.
- Shader fingerprint.
- Active tap offsets.
- Tap count.
- Filter radius.
- Feature window.
- Gradient radius.
- Complete required halo.
- Chroma support.
- Enabled feature calculations.
- Measured GPU time.
- Benchmark format.
- Coefficient storage.
- Numerical validation status.
- Known artifact limitations.

### 61.1 Candidate Shared-Memory Architectures

Recommend experiments for:

```text
A. Shared luminance tile

B. Shared luminance and RGB/chroma tile

C. Shared luminance and gradient vectors

D. Shared gradient-product fields

E. Shared luminance with separable
   structure tensor aggregation
```

Prioritize candidates using actual Phase 5 bottleneck evidence.

Do not implement these architectures during Phase 5.

### 61.2 Thread Group Candidates

Prepare theoretical requirements for:

```text
8×8
16×8
8×16
16×16
```

For a symmetric halo:

```text
TileWidth =
    GroupWidth + 2 × Halo

TileHeight =
    GroupHeight + 2 × Halo
```

Calculate:

- Thread count.
- Luminance tile dimensions.
- Luminance storage.
- Gradient field dimensions.
- Gradient-product field dimensions.
- Required synchronization stages.
- Cooperative load count.

Account for the fact that gradient-product fields may require a different halo from the source luminance field.

Do not declare the optimal thread group without Phase 6 measurements.

### 61.3 Reference Preservation

Phase 6 must compare shared-memory variants against the corresponding Phase 5 direct-load shader using identical:

- Model coefficients.
- Feature definitions.
- Thresholds.
- Resource formats.
- Input workloads.
- Numerical policies.

Do not combine Groupshared memory optimization with model retraining.

## 62. Acceptance Criteria

### 62.1 Readiness

- [ ] Existing implementation status has been audited.
- [ ] Phase 4.5 mandatory format validation is complete for the selected benchmark configuration.
- [ ] The benchmark contract has been corrected and frozen.
- [ ] Actual dispatch dimensions are verified.
- [ ] Timing boundaries are verified.
- [ ] Existing regression tests have been executed.

### 62.2 Reference Preservation

- [ ] Historical CPU references remain operational.
- [ ] The original Phase 3 FP32 shader remains available.
- [ ] Historical model coefficients are preserved.
- [ ] Matched-training reference R1 is available.
- [ ] Valid existing dense models remain loadable.

### 62.3 DC and Solver Investigation

- [ ] Historical DC response is measured.
- [ ] Constant-input reconstruction is evaluated.
- [ ] DC-constrained training is operational.
- [ ] First-moment-constrained training is operational.
- [ ] Constraint feasibility is validated.
- [ ] FP32 export residuals are measured.
- [ ] Regularization comparisons are completed.

### 62.4 Filter Support

- [ ] Dense 3×3 and 5×5 supports are supported.
- [ ] Fixed sparse support is supported.
- [ ] D13 is implemented.
- [ ] Corrected K17 is implemented.
- [ ] N21 is implemented.
- [ ] Tap counts and symmetry are validated.
- [ ] Sparse supports are independently retrained.
- [ ] Accumulator projection is validated.
- [ ] Complete halo calculation is correct.

### 62.5 Hash Optimization

- [ ] Multiple hash layouts are supported.
- [ ] Single-bin feature dimensions are supported.
- [ ] Feature removal is validated.
- [ ] Compatible accumulator merging is validated.
- [ ] Incompatible merging is rejected.
- [ ] Threshold calibration is reproducible.
- [ ] Missing historical models are regenerated or explicitly blocked.

### 62.6 GPU Implementation

- [ ] Dense candidate shaders compile.
- [ ] Sparse candidate shaders compile.
- [ ] Feature-disabled shaders compile.
- [ ] Fixed-hash tests pass.
- [ ] Active tap mapping tests pass.
- [ ] Full-pipeline numerical tests pass.
- [ ] Format-specific numerical tests pass.
- [ ] Headless multi-model benchmarking is operational.

### 62.7 Evaluation

- [ ] Mandatory synthetic experiments are executed.
- [ ] Independent synthetic finalist evaluation is performed.
- [ ] Natural-image evaluation is performed when suitable data is available.
- [ ] DC response and phase artifacts are evaluated.
- [ ] Orientation-dependent quality is evaluated.
- [ ] Feature boundary sensitivity is evaluated.
- [ ] Hardware GPU benchmarks are collected when hardware is available.
- [ ] Measurement uncertainty is reported.
- [ ] Pareto frontier analysis is generated.
- [ ] Candidate selection is evidence-based.

### 62.8 Documentation

- [ ] Sparse model format is documented.
- [ ] DC-constrained training is documented.
- [ ] Hash optimization is documented.
- [ ] Benchmark methodology is documented.
- [ ] Phase 5 report is complete.
- [ ] Phase 6 recommendations are complete.
- [ ] Production approval restrictions remain explicit.

## 63. Completion Policy

Distinguish three completion levels.

### Level A — Optimization Infrastructure Complete

The following infrastructure is implemented and tested:

- Configurable filter support.
- Sparse model training.
- Constrained solvers.
- Accumulator projection.
- Compatible hash merging.
- Shader specialization.
- Headless runtime integration.
- Candidate analysis tools.

This level may be completed without external natural-image datasets.

### Level B — GPU Optimization Candidates Validated

Candidate models have been trained.

Mandatory numerical validation has passed.

Actual hardware GPU measurements are available.

The benchmark contract is frozen.

A measured quality-versus-performance Pareto frontier has been generated.

This is the primary Phase 5 completion target.

If Phase 4.5 benchmark readiness remains unresolved, this level cannot be approved.

### Level C — Production Profiles Approved

Selected profiles have been independently evaluated using suitable natural-image datasets.

Additional rendered-image validation is performed where required by the intended game-rendering use case.

The selected models satisfy the required reconstruction quality, artifact, and numerical criteria.

Hardware performance is documented under validated benchmark conditions.

Do not claim this completion level using synthetic-only evidence.

## 64. Final Deliverables

Provide:

1. Phase 5 readiness audit.
2. Historical reference reproduction results.
3. Matched-training reference model.
4. DC response analysis.
5. DC-constrained training implementation.
6. First-moment-constrained training implementation.
7. Configurable dense filter supports.
8. Fixed sparse filter supports.
9. Corrected 17-tap support.
10. Sparse model format extension.
11. Accumulator projection implementation.
12. Compatible hash accumulator merging.
13. Configurable hash dimensions.
14. Feature-removal shader specialization.
15. Automated candidate training workflow.
16. Dense and sparse FP32 HLSL variants.
17. Headless multi-model runtime integration.
18. Model-specific CPU/GPU validation results.
19. Format-specific numerical validation results.
20. Actual hardware GPU benchmark results.
21. Hash occupancy analysis.
22. Filter conditioning analysis.
23. Orientation-dependent quality analysis.
24. Phase artifact analysis.
25. Statistical evaluation results.
26. Quality-versus-performance Pareto frontier.
27. Selected provisional candidate profiles.
28. Versioned runtime model packages.
29. Automated unit and integration tests.
30. Technical documentation.
31. Phase 5 implementation report.
32. Phase 6 optimization recommendations.

## 65. Final Implementation Requirements

Throughout Phase 5:

- Preserve the validated FP32 reference.
- Preserve existing coordinate conventions.
- Preserve phase ordering.
- Preserve color-space behavior.
- Preserve raw luminance before final RGB clipping.
- Preserve exact active feature definitions.
- Use FP32 shader arithmetic.
- Use FP32 filter coefficients.
- Retrain sparse supports.
- Validate accumulator reuse mathematically.
- Separate model architecture from solver tuning.
- Separate hash capacity from threshold calibration.
- Separate texture precision from coefficient precision.
- Separate measured GPU performance from theoretical operation counts.
- Freeze acceptance criteria before independent evaluation.
- Keep external test datasets isolated.
- Avoid unnecessary GUI implementation.
- Avoid premature Groupshared memory optimization.
- Avoid premature FP16 coefficient conversion.
- Avoid approximate feature hashing.
- Avoid fabricated measurements.
- Avoid unsupported production-quality claims.

Phase 5 is successful when the project has a reproducible, numerically validated, and measured understanding of which filter supports, hash configurations, and feature combinations provide the best practical quality and GPU performance trade-offs.

Do not begin Phase 6 performance optimization until the selected Phase 5 model configurations are numerically validated, their direct-load GPU baselines are measured, and all remaining blockers are explicitly documented and reviewed.
