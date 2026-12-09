# Phase 5 — Completion Task 3: Joint Configuration Search and GPU Validation

## 1. Objective

Complete Phase 5 by evaluating combined filter-support and hash configurations, validating the existing exported models on hardware, and selecting representative candidates for Phase 6.

The latest Phase 5 report establishes that:

- Sparse CPU inference is implemented.
- Sparse-to-dense numerical parity is validated.
- Accumulator projection is independently validated.
- Five filter supports have been trained and evaluated.
- Nine hash configurations have been evaluated.
- Eight feature ablation configurations have been evaluated.
- Sparse runtime model packages have been exported.
- GPU validation fixtures have been generated.

Do not repeat completed implementation tasks unnecessarily.

The remaining priorities are:

1. Joint architecture evaluation.
2. Controlled solver and threshold comparisons.
3. Statistical quality validation.
4. Phase 4.5 hardware benchmark completion.
5. Candidate GPU numerical validation.
6. Measured GPU performance comparison.
7. Phase 6 candidate selection.

## 2. Preserve Existing Results

Review:

- `docs/phase5_report.md`
- `docs/phase4_5_report.md`
- `docs/phase5_benchmark_contract.md`
- Existing Phase 5 completion task specifications.

Inspect actual artifacts under:

```text
outputs/phase5/
    reference/
    solver_search/
    kernel_search/
    hash_search/
    feature_ablation/
    models/
    gpu_validation/
    final/
```

Preserve existing models, coefficients, accumulators, dataset manifests, and measured results.

Do not overwrite previously measured experiments.

Reuse cached training statistics when mathematically compatible.

## 3. Reconcile Report Inconsistencies

Resolve the following issues using actual experiment artifacts:

- Feature ablation dataset size: 100 images versus 520 images.
- Preferred solver S3 versus kernel-search solver S2.
- Missing complete S0–S4 quality comparison.
- FP64 master DC residual versus FP32-exported coefficient residual.
- Excluded CLI test failures.
- Availability of exported 72-hash and 216-hash models.
- Dataset generation fingerprints and actual sample counts.

Do not assume that a historical dataset has been reproduced solely because its image count and split sizes match.

Record exact model fingerprints, dataset fingerprints, solver configurations, and evaluation split identities.

## 4. Establish a Common Evaluation Dataset

Use the available 520-image synthetic dataset for the next controlled experiment series.

```text
Training:    338 images
Validation:   78 images
Historical test: 104 images
```

Use the validation split for architecture, solver, and threshold selection.

The existing 10-image smoke-test results remain useful as historical development evidence.

Do not compare absolute PSNR values across different datasets as if they were matched experiments.

Because existing test results have already been used to guide architectural decisions, prepare a new independent holdout before final candidate confirmation.

Ensure source groups and generated scenes do not overlap with training or development validation data.

Production approval remains blocked until suitable independent natural-image evaluation is available.

## 5. Complete Solver Selection

Using a common training accumulator and validation set, compare:

| ID | Solver |
|---|---|
| S0 | Unregularized |
| S1 | Bilinear prior |
| S2 | DC-constrained |
| S3 | Bilinear prior + DC |
| S4 | Bilinear prior + DC + first moments |

Report:

- Luma PSNR.
- RGB PSNR.
- SSIM.
- Constant-input response.
- Phase consistency.
- Block-boundary error.
- Overshoot and undershoot.
- Coefficient norms.
- Numerical conditioning.

Include a limited regularization sweep around the current prior strength of `1e-3`.

Use compatible cached normal equations.

Select a common solver policy before joint architecture screening.

Do not select a solver solely because its constraint residual is small.

## 6. Validate Constraint Precision

Report constraint residuals separately for:

1. Original FP64 master coefficients.
2. FP32 exported coefficients evaluated using FP64 summation.
3. FP32 exported coefficients evaluated using FP32 summation.
4. Actual CPU and GPU constant-input reconstruction.

Do not label FP32 coefficients converted back to FP64 as original FP64 master coefficients.

For first-moment-constrained models, report both X and Y moment residuals.

Preserve the trained coefficients without runtime renormalization.

## 7. Joint Configuration Search

Train and evaluate the following initial configurations.

| ID | Kernel | Angle | Strength | Coherence |
|---|---|---:|---:|---:|
| J0 | S25 | 8 | 3 | 2 |
| J1 | S25 | 8 | 2 | 2 |
| J2 | S25 | 8 | 2 | 1 |
| J3 | D13 | 8 | 3 | 2 |
| J4 | D13 | 8 | 2 | 2 |
| J5 | D13 | 8 | 2 | 1 |
| J6 | D13 | 4 | 2 | 1 |
| J7 | D13 | 8 | 1 | 1 |
| J8 | S9 | 4 | 2 | 1 |
| J9 | D13 | 1 | 1 | 1 |
| J10 | S9 | 1 | 1 | 1 |

Use J0 as the matched architectural reference.

Evaluate N21 and S9 with additional hash configurations if development results justify them.

Retain K17 as a historical comparison, but do not prioritize additional K17 experiments unless new evidence supports them.

Do not assume that the quality effects of sparse support and feature removal are additive.

Train the combined architectures directly.

## 8. Controlled Threshold Calibration

The previous hash search used adapted historical thresholds without complete per-configuration calibration.

For the shortlisted architectures, compare:

- Historical thresholds.
- Compatible nested threshold subsets.
- Training-data quantile thresholds.
- Recalibrated thresholds selected using development validation.

Separate fixed-threshold capacity comparisons from independently calibrated best-candidate comparisons.

Do not calibrate thresholds on the independent holdout.

Serialize exact thresholds in the model packages.

## 9. Accumulator Reuse

Reuse the independently validated `PolyAccumulator.project()` implementation.

For compatible supports, derive reduced normal equations from the dense parent accumulator.

Recalculate support-dependent:

- Regularization scaling.
- Prior coefficients.
- Constraint matrices.
- Numerical rank.
- Conditioning.

Compatible hash merging remains unimplemented according to the latest report.

It is not mandatory to implement hash merging before completing the next experiments.

Independent accumulation is acceptable.

Do not classify hash merging as implemented or validated.

If implemented, validate fine-to-coarse mappings independently and reject non-nested partitions.

## 10. Evaluate Non-Adaptive Polyphase Models

The no-features model uses:

```text
Angle bins:     1
Strength bins:  1
Coherence bins: 1
Shared hashes:  1
```

Evaluate S9, D13, and the existing S25 non-adaptive reference.

The specialized GPU implementation must bypass all feature extraction operations that are not otherwise required.

This includes:

- Gradient calculation.
- Structure tensor aggregation.
- Orientation calculation.
- Eigenvalue calculation.
- Coherence calculation.
- Adaptive hash selection.

Preserve the learned four-phase filtering and validated color reconstruction.

Recalculate the required input halo.

Inspect generated DXIL to verify that the feature extraction path is actually eliminated.

Treat this architecture as a candidate learned spatial upscaler, not as an automatically approved RAISR profile.

## 11. Quality and Artifact Evaluation

For every joint configuration, report:

- Luma PSNR.
- RGB PSNR.
- Luma and RGB SSIM using the documented metric definitions.
- Constant-input error.
- Phase-dependent bias.
- Periodic residual energy.
- Block-boundary error.
- Edge reconstruction error.
- Overshoot.
- Undershoot.
- Thin-line preservation.
- Noise amplification.

Execute orientation-dependent tests.

Include small input perturbations near feature quantization boundaries.

Use identical evaluation settings for every matched comparison.

## 12. Statistical Validation

Use the existing paired-bootstrap implementation.

Initial configuration:

```text
Bootstrap iterations: 10,000
Confidence level: 95%
Seed: Configurable
```

Report paired per-image differences relative to J0.

Distinguish:

- Mean quality difference.
- Confidence interval.
- Worst-image regression.
- Regression frequency.

Do not classify small differences such as 0.02 dB as meaningful improvements without supporting statistical evidence.

Use development validation for selection and an independent holdout for final confirmation.

## 13. Export Shortlisted Models

Export actual trained runtime model packages containing:

```text
metadata.json
weights_fp32.bin
```

Preserve the coefficient layout:

```text
weights[hash][active_tap][phase]
```

Include:

- Active tap offsets.
- Filter support.
- Feature configuration.
- Feature thresholds.
- Solver configuration.
- Dataset provenance.
- Model fingerprint.
- Required halo.
- Output range policy.

Do not zero-pad sparse runtime coefficient buffers.

Generate model-specific GPU fixtures.

The workstation validation process must not require retraining.

## 14. Prepare Hardware Execution Package

The latest report identifies unavailable hardware as the remaining GPU execution blocker.

Prepare a reproducible Windows workstation execution procedure.

Use the existing build system and executable names.

Provide exact commands for:

1. Dependency installation.
2. CMake configuration.
3. Release build.
4. DXC shader compilation.
5. C++ tests.
6. GPU numerical validation.
7. Phase 4.5 format experiments.
8. Bandwidth diagnostic benchmarks.
9. Phase 5 candidate benchmarks.
10. Result aggregation.

Provide a single PowerShell entry point where practical:

```powershell
.\scripts\Run-Phase5GpuValidation.ps1
```

The script name is proposed and may be adapted to repository conventions.

The script must:

- Detect required dependencies.
- Verify model package availability.
- Select the requested hardware adapter.
- Stop on build or numerical validation failure.
- Preserve logs.
- Record source revision.
- Generate structured result artifacts.
- Return a nonzero exit code on failure.

Do not report script generation as successful GPU execution.

## 15. Complete Phase 4.5 Hardware Validation

Execute supported format configurations F0–F8 according to the corrected benchmark contract.

Preserve RGBA32F as the numerical reference.

Validate practical lower-bandwidth configurations independently.

Execute:

- WriteOnly.
- ReadAndReplicate.
- Nearest.
- Bilinear.
- Bicubic.
- FixedHashRAISR.
- FullRAISR.

Use FP32 coefficients and FP32 arithmetic.

Verify actual dispatch dimensions and timestamp placement.

Select the practical benchmark format using measured evidence.

Freeze the benchmark contract to v1.0 only after hardware validation.

## 16. Candidate GPU Numerical Validation

Validate each shortlisted model against its matching CPU reference.

Execute fixed-hash filtering before full inference.

Verify:

- Coefficient buffer size.
- Active tap indexing.
- Phase mapping.
- Boundary handling.
- Required feature calculations.
- Disabled-feature behavior.
- Hash agreement.
- Raw luma parity.
- Final RGB parity.

Use RGBA32F for primary numerical validation.

For quantized input formats, use equivalently quantized CPU inputs.

Do not compare newly trained models against unrelated historical golden outputs.

## 17. Candidate GPU Performance Measurement

Benchmark numerically validated models using the frozen contract.

Primary workload:

```text
LR input: 1920 × 1080
HR output: 3840 × 2160
Thread group: 8 × 8
Dispatch: 240 × 135 × 1
```

Preserve the current direct-load architecture.

Do not introduce Groupshared memory optimization.

Report:

- Median GPU time.
- Mean GPU time.
- p95.
- p99.
- Independent-run variation.
- Output throughput.
- Relative speedup against a format-matched reference.
- Coefficient storage.
- Active tap count.
- Required halo.

Measure multiple representative content patterns.

Keep historical RGBA32F results separate from practical-format results.

Do not attribute texture-format performance improvements to filter architecture optimization.

## 18. Generate Pareto Frontiers

Generate two independently identified analyses.

### CPU Quality-versus-Complexity Frontier

Use:

- Measured PSNR.
- Measured SSIM.
- Artifact metrics.
- Active tap count.
- Coefficient storage.
- Feature requirements.
- Required halo.

### Hardware Quality-versus-Performance Frontier

Use actual hardware GPU execution times.

Include statistical uncertainty.

Do not populate hardware timing fields using theoretical MAC counts.

If hardware execution remains unavailable, mark the hardware frontier as blocked while completing the CPU frontier.

## 19. Select Phase 6 Candidates

Retain a small representative set.

Potential candidates:

- Historical S25 / 8×3×2 reference.
- Best matched-training full-feature architecture.
- D13 reduced-tap architecture.
- D13 reduced-feature architecture.
- Non-adaptive learned polyphase architecture, if supported by quality results.

Do not assume that D13 / 8×2×1 has already been validated.

Use actual joint-search results.

For every selected candidate, record:

- Model fingerprint.
- Shader fingerprint.
- Filter offsets.
- Required halo.
- Enabled features.
- Coefficient table size.
- Numerical validation status.
- Measured GPU execution time.
- Reconstruction quality.
- Known limitations.

Freeze the selected model coefficients for Phase 6 implementation comparisons.

## 20. Resolve Remaining Test Failures

Correct the Python package installation and subprocess environment.

Ensure required dependencies are declared in the repository dependency configuration rather than installed only as undocumented local fixes.

Execute the complete test suite.

Resolve:

```text
test_cli_errors_and_help
test_cli_commands_and_errors
```

Do not permanently exclude these tests merely because they require a correctly installed package.

Report pass, failure, and skip counts separately.

## 21. Required Artifacts

Generate actual results under:

```text
outputs/phase5/
    joint_search/
        model_manifest.json
        quality_metrics.csv
        per_image_metrics.csv
        constraint_residuals.csv
        confidence_intervals.json

    gpu_validation/
        fixtures/
        numerical_results.csv

    benchmarks/
        format_validation.csv
        diagnostic_timings.csv
        candidate_timings.csv
        environment.json

    final/
        cpu_frontier.json
        gpu_frontier.json
        selected_profiles.json
        phase6_candidates.json
```

Generate GPU result files only after actual GPU execution.

Missing results must be explicitly identified.

## 22. Acceptance Criteria

- [ ] Existing completed work is preserved.
- [ ] Report inconsistencies are resolved.
- [ ] Joint kernel/hash configurations are trained.
- [ ] All joint candidates are evaluated on a common dataset.
- [ ] Solver selection is supported by quality measurements.
- [ ] Threshold calibration comparisons are completed.
- [ ] Statistical uncertainty is reported.
- [ ] Independent finalist evaluation is completed.
- [ ] CPU quality-versus-complexity frontier is generated.
- [ ] Runtime model packages are exported.
- [ ] GPU validation fixtures are generated.
- [ ] Reproducible workstation execution commands are provided.
- [ ] Existing CLI test failures are resolved.
- [ ] Phase 4.5 hardware validation is executed where hardware is available.
- [ ] Candidate GPU numerical validation is executed.
- [ ] Candidate hardware timings are collected.
- [ ] Measured GPU Pareto frontier is generated.
- [ ] Phase 6 candidate recommendations are documented.

## 23. Completion Policy

Distinguish:

```text
CPU_ARCHITECTURE_EVALUATION_COMPLETE

GPU_EXECUTION_PACKAGE_READY

GPU_NUMERICAL_VALIDATION_COMPLETE

GPU_PERFORMANCE_EVALUATION_COMPLETE

PRODUCTION_APPROVAL_BLOCKED
```

Do not report GPU performance evaluation as complete without actual hardware execution.

If the development environment cannot execute Direct3D 12, complete the CPU evaluation and workstation execution package.

The remaining GPU work must be executable using the exported models without retraining.

Do not continue adding unrelated infrastructure.

The objective of this task is to complete architectural selection and establish validated direct-load GPU baselines for Phase 6.
