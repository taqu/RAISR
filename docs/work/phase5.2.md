# Phase 5 — Completion Task 2: Sparse Inference and Candidate Quality Evaluation

## 1. Objective

Complete the missing inference and evaluation functionality required to evaluate the Phase 5 trained models.

The latest Phase 5 report establishes meaningful progress:

- 433 Python tests passed, with 73 GPU/build-related skips.
- R1 reference model trained successfully.
- S0–S4 solver variants executed.
- S9, D13, K17, N21, and S25 filter supports trained.
- DC constraints satisfied to approximately FP64 machine precision.
- Accumulator projection implemented and used successfully.

However, sparse reconstruction quality remains unknown because the existing Python inference implementation assumes rectangular filter support.

The highest priority is to remove this blocker and obtain actual PSNR, SSIM, and artifact measurements for the already trained models.

Do not redesign the training infrastructure or begin Phase 6.

## 2. Preserve Existing Results

Preserve all existing trained models, accumulators, test results, and experiment artifacts.

Inspect:

- `outputs/phase5/reference/r1/`
- `outputs/phase5/dc_analysis/`
- `outputs/phase5/solver_search/`
- `outputs/phase5/kernel_search/`
- `src/raisr/polyphase/accumulator.py`
- Existing polyphase model serialization.
- Existing polyphase CPU inference.
- Existing Phase 5 experiment runners.

Reuse the trained coefficients where their provenance and compatibility can be verified.

Do not retrain models unnecessarily.

## 3. Resolve Report Inconsistencies

Before comparing models, verify their actual metadata and solver configurations.

The current report contains inconsistencies:

1. Stage B selects S3, while Stage D states that S2 was used.
2. S25 reports the same 27.68 dB PSNR as the S1-trained R1 reference.
3. R0 is described as unregularized, although the Phase 2 preferred V3 configuration used bilinear-prior regularization.
4. Some DC residuals exceed 1e-14 despite the executive summary describing them as below 1e-14.
5. The stated cause of R0/R1 DC differences has not been isolated through a controlled experiment.
6. The hash merge sequence A24→A12→A8 is ambiguous. A direct 12-to-8 merge is not valid for ordinary uniform angle partitions.

Resolve these discrepancies using actual model artifacts and experiment configurations.

Do not resolve them by guessing or editing measured values.

Record the actual model fingerprints and solver settings.

## 4. Implement Dense Expansion for Sparse Quality Evaluation

Implement a reference conversion that expands sparse coefficients into an equivalent dense filter.

The canonical sparse coefficient layout is:

```text
weights[hash][active_tap][phase]
```

For every active tap, copy its coefficient into the corresponding dense spatial position.

Inactive taps must contain zero.

Example:

```python
def expand_sparse_weights(
    weights,
    offsets,
    radius=2,
):
    size = radius * 2 + 1

    hashes, taps, phases = weights.shape

    if taps != len(offsets):
        raise ValueError("Inconsistent tap count")

    dense = np.zeros(
        (hashes, size * size, phases),
        dtype=weights.dtype,
    )

    occupied = set()

    for tap, (dx, dy) in enumerate(offsets):
        if not (-radius <= dx <= radius):
            raise ValueError("Invalid X offset")

        if not (-radius <= dy <= radius):
            raise ValueError("Invalid Y offset")

        if (dx, dy) in occupied:
            raise ValueError("Duplicate tap offset")

        occupied.add((dx, dy))

        index = (
            (dy + radius) * size
            + dx + radius
        )

        dense[:, index, :] = weights[:, tap, :]

    return dense
```

Adapt the conversion to the actual model representation.

Preserve:

- Feature definitions.
- Feature thresholds.
- Hash ordering.
- Phase ordering.
- Coordinate conventions.
- Boundary behavior.
- Original active coefficients.
- Color representation.
- Output clipping policy.

For the initial comparison, expand S9, D13, K17, and N21 to a common 5×5 dense representation.

Use the existing dense CPU inference implementation for immediate quality evaluation.

Clearly label expanded models as evaluation-only models.

Do not use expanded dense models to claim sparse GPU execution performance.

## 5. Implement Native Sparse CPU Inference

Implement an explicit-offset inference path after dense expansion is operational.

The reference operation is:

```python
result = np.zeros(4, dtype=np.float64)

for tap, (dx, dy) in enumerate(offsets):
    sample = load_clamped_luma(
        x + dx,
        y + dy,
    )

    result += (
        sample * weights[hash_id, tap, :]
    )
```

Reuse the existing feature extractor.

The sparse filter support must not change the required feature neighborhood.

Keep filtering support separate from gradient and tensor support.

Support all mandatory kernel shapes:

- S9.
- D13.
- K17.
- N21.
- S25.

Implement bounded-memory vectorized execution where practical.

Preserve a simple scalar sparse reference for correctness testing.

## 6. Validate Sparse Inference

Compare:

1. Native sparse scalar inference.
2. Native sparse vectorized inference.
3. Expanded dense reference inference.

Use identical input images, model coefficients, and externally supplied hash maps.

Then compare complete feature-driven inference.

Validate:

- Active tap offsets.
- Canonical tap ordering.
- Hash indexing.
- Phase mapping.
- Constant-input response.
- Raw luminance output.
- RGB reconstruction.
- Image boundaries.
- Small and odd-sized images.

Use existing Phase 1–3 numerical tolerances where applicable.

Do not require bitwise equality when floating-point summation order differs.

Investigate discrepancies exceeding the documented numerical tolerance.

## 7. Validate Accumulator Projection

The existing projection implementation has been used for training but has not yet been independently validated.

Use a small deterministic dataset.

Accumulate a dense 5×5 parent system.

Independently accumulate each sparse support using identical:

- Images.
- Sample coordinates.
- Feature definitions.
- Thresholds.
- Hash assignments.
- Sample weights.
- Target values.
- Boundary eligibility.

Compare projected and independently accumulated:

- Q.
- V.
- Sample counts.
- Target-square statistics.
- Solved coefficients.
- Reconstruction results.

Execute this test for S9, D13, K17, and N21.

Do not claim exact projection equivalence until the comparison passes.

A small deterministic fixture is sufficient for mathematical validation. Full-dataset independent accumulation is not mandatory.

## 8. Implement Normal-Equation Residual Evaluation

Where the accumulator stores target-square sums, calculate reconstruction residuals directly from accumulated statistics.

For each hash and phase:

```text
SSE =
    w^T Q w
    - 2 w^T v
    + target_square_sum
```

Aggregate SSE using the actual sample counts and weighting policy.

Calculate training MSE without reprocessing the original images.

Optionally create an independent validation accumulator for rapid solver and support screening.

Use FP64 arithmetic.

Account for floating-point cancellation when residuals are very small.

Do not silently clamp materially negative SSE values. Treat such values as a potential implementation or numerical-conditioning defect.

Clearly distinguish accumulator-derived raw-luma metrics from complete reconstructed-image metrics.

Accumulator-derived PSNR does not replace final RGB, SSIM, or artifact evaluation.

## 9. Complete Solver Quality Evaluation

Evaluate all existing S0–S4 models using the same validation images.

| Solver | Configuration |
|---|---|
| S0 | Unregularized |
| S1 | Bilinear prior |
| S2 | DC constraint |
| S3 | Bilinear prior + DC |
| S4 | Bilinear prior + DC + first moments |

Report:

- Training MSE.
- Validation luma PSNR.
- Validation RGB PSNR.
- Luma SSIM.
- RGB SSIM.
- Constant-input error.
- Phase-dependent bias.
- Block-boundary error.
- Periodic 2×2 residual energy.
- Overshoot and undershoot.
- Coefficient norms.
- Fallback usage.

Evaluate the configured regularization sweep using compatible cached normal equations.

At minimum, evaluate a representative subset around the existing 1e-3 regularization strength.

Do not select S3 solely because its DC residual is small.

Select the solver using development validation quality and artifact measurements.

## 10. Validate Constraints After FP32 Export

For every constrained model, evaluate both FP64 master coefficients and FP32 exported coefficients.

Report:

```text
maximum_dc_residual_fp64
maximum_dc_residual_fp32

maximum_first_moment_x_residual
maximum_first_moment_y_residual
```

Apply first-moment checks to models that actually use those constraints.

Test constant luminance values and affine ramps using the CPU inference path.

Do not describe affine reconstruction as exact at clamp-to-edge image boundaries.

Do not renormalize coefficients during runtime model loading.

Preserve the exported coefficient values.

## 11. Complete Sparse Kernel Quality Evaluation

Evaluate all five previously trained kernel supports:

| Kernel | Active Taps |
|---|---:|
| S9 | 9 |
| D13 | 13 |
| K17 | 17 |
| N21 | 21 |
| S25 | 25 |

Use identical:

- Training sample populations.
- Hash configurations.
- Feature thresholds.
- Solver settings.
- Evaluation images.
- Border exclusion.
- Metric definitions.

If the previously trained models use different solver settings, preserve them and generate a separate matched-solver comparison.

Produce the following table with actual measurements:

```text
kernel
tap_count
hash_count
coefficient_bytes
solver
luma_psnr
luma_ssim
rgb_psnr
delta_psnr_vs_s25
dc_residual_fp32
phase_error
block_boundary_error
overshoot
undershoot
```

Use S25 trained with the same solver as the primary reference.

Do not copy the historical S1 PSNR value into an S2 or S3 comparison row.

## 12. Expand Beyond the Smoke Dataset

The current R1 uses:

```text
100 synthetic images
80 training images
10 validation images
10 test images
64×64 HR resolution
```

Treat this as the initial development and smoke-test dataset.

After sparse inference and solver evaluation are operational, use the available Phase 2 dataset:

```text
338 training images
78 validation images
104 historical test images
```

Preserve the original data splits.

Use the historical test set for historical reproduction, not repeated candidate selection.

Generate a separate independent synthetic holdout for newly selected finalists.

Record dataset fingerprints, generator settings, sample counts, and source groups.

Do not describe the 100-image smoke dataset as sufficient production-quality evidence.

## 13. Execute Hash Search

After the matched-solver kernel comparison is complete, execute the initial hash search.

Prioritize:

| Kernel | Angle | Strength | Coherence |
|---|---:|---:|---:|
| S25 | 8 | 3 | 2 |
| S25 | 12 | 3 | 2 |
| S25 | 24 | 3 | 3 |
| S25 | 8 | 2 | 1 |
| D13 | 8 | 3 | 2 |
| D13 | 8 | 2 | 1 |
| S9 | 8 | 2 | 2 |
| S9 | 4 | 2 | 1 |
| S25 | 1 | 1 | 1 |

Select additional supports based on measured kernel-search results.

Reuse compatible accumulators.

For uniform angle partitions, validate:

```text
24 → 12
24 → 8
24 → 4
```

as independent mappings.

Do not derive 8 angle bins directly from 12 angle bins by merging complete buckets.

Validate threshold subset compatibility before merging strength and coherence bins.

Regenerate accumulators when thresholds or sample assignments are incompatible.

## 14. Execute Feature Ablation

Evaluate the eight configured feature combinations:

- All features.
- Angle only.
- Strength only.
- Coherence only.
- Angle + strength.
- Angle + coherence.
- Strength + coherence.
- No adaptive features.

Train a corresponding model for each configuration.

Measure reconstruction quality and artifacts before GPU optimization.

Determine whether coherence removal is acceptable based on actual validation results.

Do not assume that fewer feature calculations imply acceptable reconstruction quality.

## 15. Complete Sparse Runtime Model Export

Export actual runtime model packages containing:

```text
metadata.json
weights_fp32.bin
```

Preserve explicit active tap offsets.

Include:

- Kernel name.
- Active tap count.
- Bounding dimensions.
- Tap offsets.
- Tap ordering.
- Hash dimensions.
- Feature thresholds.
- Gradient and tensor configuration.
- Phase ordering.
- Coefficient layout.
- Output range policy.
- Model fingerprint.

Keep:

```text
weights[hash][active_tap][phase]
```

as the runtime representation.

Do not zero-pad sparse runtime coefficient buffers.

The expanded dense representation is only a reference evaluation method.

Generate the corresponding HLSL specialization constants and `RAISR_TAP_OFFSETS`.

Validate that exported binary size is:

```text
hash_count × active_tap_count × 4 × 4 bytes
```

## 16. Prepare GPU Validation Packages

For shortlisted models, generate:

- Runtime model package.
- Shader specialization configuration.
- Input fixtures.
- CPU reference hash maps.
- Raw reconstructed luminance.
- Final RGB reference output.
- Fixed-hash diagnostic fixtures.
- Expected coefficient buffer size.
- Expected dispatch dimensions.

The GPU validation procedure must not require retraining the model.

If Direct3D 12 hardware is unavailable in the current execution environment, provide exact commands for execution on the target Windows workstation.

Use actual model packages, not placeholder files.

## 17. Complete the Independent GPU Workstream

Phase 4.5 hardware validation remains pending.

If suitable hardware is available, execute:

- Existing GPU regression tests.
- Phase 4.5 resource-format validation.
- Bandwidth diagnostics.
- Historical R0 benchmark reproduction.
- Benchmark contract finalization.
- Sparse candidate numerical validation.
- Candidate GPU benchmarks.

Preserve the existing Phase 4.5 completion requirements.

Do not block CPU training or CPU quality evaluation on these GPU tasks.

If hardware remains unavailable, report the exact environment limitation and provide reproducible commands.

Do not claim GPU validation based on successful Python tests or shader source implementation.

## 18. Generate CPU Candidate Shortlist

Generate a quality-versus-complexity comparison containing:

- Measured reconstruction quality.
- Measured artifact metrics.
- Active tap count.
- Coefficient storage.
- Required halo.
- Enabled features.
- Theoretical filtering MAC count.

Clearly identify theoretical properties.

Do not fabricate GPU execution times.

Select promising candidates for hardware evaluation, including:

1. The matched dense reference.
2. A promising reduced-tap model.
3. A promising reduced-feature model.
4. A combined reduced-tap and reduced-feature model, if supported by quality evidence.

A CPU shortlist is not a measured GPU Pareto frontier.

## 19. Required Artifacts

Generate actual result files:

```text
outputs/phase5/
├── solver_search/
│   ├── quality_metrics.csv
│   └── constraint_residuals.csv
├── kernel_search/
│   ├── quality_metrics.csv
│   ├── sparse_dense_parity.json
│   └── projection_validation.json
├── hash_search/
│   └── quality_metrics.csv
├── feature_ablation/
│   └── quality_metrics.csv
├── models/
├── gpu_validation/
│   └── fixtures/
└── final/
    ├── cpu_candidate_summary.csv
    └── cpu_shortlist.json
```

Adapt filenames to the existing project.

Do not generate empty placeholders.

## 20. Update Tests and Reports

Add regression tests for:

- Sparse-to-dense coefficient expansion.
- Native sparse inference.
- Sparse/dense numerical equivalence.
- Accumulator projection equivalence.
- Normal-equation residual evaluation.
- Sparse runtime model serialization.
- FP32 constraint residuals.
- Compatible hash accumulator merging.

Execute the full available test suite.

Update `docs/phase5_report.md` using actual results.

Resolve the inconsistent solver and model descriptions.

Separate the following statuses:

```text
TRAINED
CPU_QUALITY_VALIDATED
GPU_NUMERICALLY_VALIDATED
GPU_BENCHMARKED
BLOCKED_NO_GPU
BLOCKED_MISSING_NATURAL_DATASET
```

Do not describe CPU stages as complete while required sparse reconstruction quality remains unmeasured.

## 21. Acceptance Criteria

- [ ] Existing trained models are preserved.
- [ ] Report inconsistencies are resolved.
- [ ] Sparse-to-dense expansion is implemented.
- [ ] Native sparse CPU inference is implemented.
- [ ] Sparse and dense reference outputs agree within tolerance.
- [ ] Accumulator projection is independently validated.
- [ ] All S0–S4 solver quality metrics are measured.
- [ ] FP32 constraint residuals are measured.
- [ ] All five kernel supports have actual PSNR and SSIM results.
- [ ] Matched-solver comparisons are available.
- [ ] Larger synthetic dataset evaluation is executed.
- [ ] Initial hash search is executed.
- [ ] Feature ablation is executed.
- [ ] Actual sparse runtime model packages are exported.
- [ ] Model-specific GPU validation fixtures are available.
- [ ] CPU candidate shortlist is generated.
- [ ] All available regression tests are executed.
- [ ] GPU limitations are explicitly documented.
- [ ] The Phase 5 report contains actual measured results.

## 22. Final Execution Directive

The immediate priority is to obtain quality measurements for the models that have already been trained.

Start with sparse-to-dense expansion so that reconstruction quality can be evaluated using the existing dense reference implementation.

Then implement and validate native sparse inference.

Do not spend another implementation cycle adding experiment configurations without executing the available experiments.

Do not begin Phase 6 until the selected Phase 5 models have established numerical reference outputs and corresponding hardware performance baselines, or remaining hardware-validation blockers have been explicitly reviewed.

Production approval remains blocked until suitable independent natural-image validation is completed.
