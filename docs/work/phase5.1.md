# Phase 5 — Completion Task: Test Execution, Model Training, and Hardware Evaluation

## 1. Objective

Complete the existing Phase 5 optimization experiments using the infrastructure that has already been implemented.

This is an execution and validation task, not another architecture design phase.

The current `docs/phase5_report.md` reports that the optimization infrastructure is implemented, but training, numerical validation, GPU benchmarking, and candidate selection remain pending.

The primary deliverables of this task are actual trained models, executed test results, measured reconstruction quality, hardware GPU timings where available, and evidence-based candidate recommendations.

Do not finish this task by adding more configuration files, experiment definitions, placeholder reports, or unexecuted test implementations.

Execute the existing infrastructure and fix any defects discovered during execution.

## 2. Required References

Review:

- `docs/phase5_report.md`
- `docs/phase5_initial_audit.md`
- `docs/phase4_5_report.md`
- `docs/phase5_benchmark_contract.md`
- The existing Phase 5 implementation specification.

Inspect:

- `configs/phase5/`
- `experiments/phase5/`
- `tests/unit/phase5/`
- Existing polyphase training modules.
- Existing accumulator implementations.
- Existing constrained solvers.
- Existing model exporters.
- Existing Direct3D 12 runtime.
- `shaders/RAISRSparseFilter.hlsli`

Reuse existing implementations.

Do not rewrite working subsystems merely because their execution has not yet been verified.

## 3. Correct the Current Completion Status

The current report declares Level A complete while listing the Phase 5 unit tests as not executed.

This does not satisfy the original Level A acceptance criteria.

Until the tests have actually passed, classify the current status as:

```text
Level A:
    INFRASTRUCTURE_IMPLEMENTED
    VALIDATION_PENDING

Level B:
    EXPERIMENTS_PENDING

Level C:
    BLOCKED_MISSING_NATURAL_DATASET
```

Update the final status according to actual execution results.

Do not classify source implementation alone as successful validation.

## 4. Remove the Incorrect CPU/GPU Dependency

CPU model training must not depend on Phase 4.5 GPU benchmark completion.

The following operations can proceed independently of GPU availability:

- Dataset preparation.
- Feature calibration.
- Normal-equation accumulation.
- Accumulator projection.
- Compatible hash merging.
- Constrained least-squares solving.
- Model training.
- CPU reconstruction.
- Quality metric calculation.
- Model export.
- Coefficient analysis.
- CPU-side candidate screening.

Remove unnecessary readiness checks that prevent these operations from executing without a validated GPU benchmark contract.

Maintain separate readiness gates for:

1. CPU training and evaluation.
2. GPU numerical validation.
3. GPU performance ranking.
4. Production model approval.

A missing GPU must not prevent CPU model training.

A missing natural-image dataset must not prevent synthetic training and evaluation.

## 5. Execute the Existing Test Suites

Before conducting full experiments, execute the current Python test suite.

For example:

```powershell
uv sync

uv run pytest tests/unit/phase5 -v

uv run pytest -ra
```

Adapt the commands to the actual repository configuration.

Execute the available C++ and shader tests:

```powershell
cmake --build build --config Release

ctest --test-dir build -C Release --output-on-failure
```

Record:

- Number of collected tests.
- Number of passed tests.
- Number of failed tests.
- Number of skipped tests.
- Execution environment.
- Source revision.
- Failure details.

Fix actual implementation defects.

Do not modify tests solely to conceal incorrect behavior.

Do not report preserved but unexecuted tests as passing.

## 6. Prepare the Existing Synthetic Dataset

The Phase 5 report states that the original Phase 2 synthetic dataset is available:

| Split | Images |
|---|---:|
| Training | 338 |
| Validation | 78 |
| Historical test | 104 |
| Total | 520 |

Use the existing dataset immediately.

Verify:

- Dataset paths.
- Manifest validity.
- Image dimensions.
- LR/HR alignment.
- Degradation configuration.
- Dataset fingerprints.
- Existing split boundaries.

Use the historical test set for reproduction of Phase 2 results.

Use the validation set for Phase 5 candidate selection.

Generate an independent synthetic holdout for final evaluation of selected candidates using distinct source groups and generation seeds.

Do not require DIV2K or Flickr2K to begin this work.

Natural-image validation remains a separate production approval requirement.

## 7. Train the R1 Matched Reference

Train a new matched-reference V3 model using:

```text
Algorithm: V3
Filter: Dense 5×5
Tensor window: 3×3
Angle bins: 8
Strength bins: 3
Coherence bins: 2
Shared hashes: 48
Output phases: 4
Solver: Bilinear prior
Prior strength: 1e-3
```

Use the existing Phase 2 definitions for:

- Gradient computation.
- Structure tensor computation.
- Feature definitions.
- Coordinate conventions.
- Boundary handling.
- Color representation.
- Phase ordering.

For historical reproduction, use the original thresholds and solver configuration where available.

For the matched Phase 5 reference, document the actual calibration and training policy.

Preserve R0 independently.

Export:

```text
outputs/phase5/reference/r1/
    metadata.json
    weights_fp32.bin
    model_master.npz
    training_summary.json
    evaluation.json
```

Adapt filenames to the existing model format.

Do not merely create the directory structure.

The exported coefficient files must contain actual trained coefficients.

## 8. Execute Historical DC Response Analysis

Execute the existing DC response diagnostics for R0 and R1.

Use:

```text
src/raisr/evaluation/dc_response.py
tools/dc_response_diagnostics.py
```

Inspect the actual CLI before invoking it.

For every hash and phase, calculate:

```text
coefficient_sum
dc_residual
minimum_coefficient
maximum_coefficient
maximum_absolute_coefficient
L1_norm
L2_norm
```

Evaluate constant-input luminance levels between zero and one.

Measure:

- Raw luminance bias.
- Phase-to-phase luminance differences.
- Constant-region reconstruction error.
- Maximum deviation from unit DC gain.

Preserve the original trained coefficients.

Do not normalize filters at runtime.

## 9. Execute Solver Search

Use the existing solver configuration:

```text
configs/phase5/solvers/solver_search.toml
```

Execute the existing experiment runner rather than writing another solver-search framework.

Evaluate:

| Solver | Configuration |
|---|---|
| S0 | Unregularized least squares |
| S1 | Bilinear prior |
| S2 | DC-constrained least squares |
| S3 | Bilinear prior + DC |
| S4 | Bilinear prior + DC + first moments |

Use identical accumulated training statistics.

Evaluate the configured regularization strengths:

```text
0
1e-6
1e-5
1e-4
1e-3
1e-2
```

An initial reduced sweep is acceptable if the full sweep is expensive, provided the actual executed configurations are recorded.

For constrained models, validate:

```text
sum(weights) = 1
```

For first-moment-constrained models, additionally validate:

```text
sum(dx * weights) = phase_offset_x

sum(dy * weights) = phase_offset_y
```

Validate both FP64 master coefficients and FP32 exported coefficients.

Measure:

- Luminance PSNR.
- Luminance SSIM.
- RGB PSNR.
- Constant-input response.
- Phase bias.
- Block-boundary error.
- Coefficient norms.
- Numerical conditioning.
- Fallback usage.

Select the initial solver for architecture screening using development validation data.

Do not use the independent holdout for solver selection.

## 10. Validate Accumulator Projection

Before relying on projected normal equations for sparse training, compare them against independently accumulated systems.

Use a small deterministic dataset.

Test:

```text
S25 → S9
S25 → D13
S25 → K17
S25 → N21
```

For every projection, verify:

- Q submatrix values.
- V row values.
- Sample counts.
- Target statistics.
- Sample eligibility.
- Independently solved coefficients.
- Reconstruction equivalence.

Use identical sample coordinates and boundary eligibility.

Recalculate regularization scaling and constraint matrices for the projected support.

Do not classify accumulator projection as validated until the independent comparison has actually executed successfully.

## 11. Execute Dense and Sparse Kernel Search

Use the existing kernel-search runner and configurations.

Train:

| Kernel | Active Taps |
|---|---:|
| S9 | 9 |
| D13 | 13 |
| K17 | 17 |
| N21 | 21 |
| S25 | 25 |

Initially keep:

```text
Angle bins: 8
Strength bins: 3
Coherence bins: 2
Tensor window: 3×3
```

Use the selected solver from the solver-search experiment.

Validate the exact tap count and D4 symmetry of every support.

The corrected K17 support must contain the central 3×3 neighborhood and the eight outer taps corresponding to signed permutations of `(1, 2)`.

Train sparse filters using their active support.

Do not generate sparse models by simply discarding coefficients from a solved dense model.

Export an actual runtime model package for every evaluated support.

Measure reconstruction quality and artifacts using the same validation images.

The 7×7 experiment may remain lower priority.

If executed, accumulate sufficient parent support or independently accumulate the 7×7 model.

Do not derive a larger support from a smaller accumulator.

## 12. Validate Compatible Hash Merging

Execute independent validation of hierarchical hash merging.

Verify compatible angle layouts, including:

```text
24 → 12

24 → 8

24 → 4
```

These are separate mappings from the compatible parent layout.

Do not merge 12 angle bins directly into 8 bins.

Verify compatible strength and coherence threshold subsets.

Test values exactly at and near bin boundaries.

Compare merged accumulators against independently accumulated coarse-hash systems.

Reject non-nested partitions.

Do not average solved coefficients.

## 13. Execute Initial Hash Search

Train the following initial configurations:

| ID | Kernel | Angle | Strength | Coherence |
|---|---|---:|---:|---:|
| H0 | S25 | 8 | 3 | 2 |
| H1 | S25 | 12 | 3 | 2 |
| H2 | S25 | 24 | 3 | 3 |
| H3 | S25 | 8 | 2 | 2 |
| H4 | S25 | 8 | 2 | 1 |
| H5 | D13 | 8 | 3 | 2 |
| H6 | D13 | 8 | 2 | 1 |
| H7 | S9 | 8 | 2 | 2 |
| H8 | S9 | 4 | 2 | 1 |
| H9 | S25 | 1 | 1 | 1 |

Reuse already trained candidates when the complete configuration matches.

Use compatible accumulator merging where mathematically valid.

Recalibrate and reaccumulate samples where required.

The 72-hash and 216-hash models must be exported from actual training results.

Newly trained alternatives must not be described as recovered historical Phase 2 models unless their provenance and coefficients establish that identity.

Execute the broader configured hash search after the initial matrix is operational.

## 14. Execute Feature Ablation

Use the existing:

```text
configs/phase5/experiments/feature_ablation.toml
```

Train and evaluate:

- Angle only.
- Strength only.
- Coherence only.
- Angle and strength.
- Angle and coherence.
- Strength and coherence.
- All features.
- No adaptive features.

Use independently trained models for each configuration.

A single-bin feature dimension must not influence hash selection.

Do not introduce approximate feature mathematics.

For configurations with disabled features, validate the corresponding specialized HLSL implementation against a generic reference that ignores the disabled dimensions.

Inspect generated DXIL after compilation.

If the single-bin bypass exists only as a documented design, complete the missing implementation before claiming this experiment is operational.

## 15. Generate CPU Candidate Results

Before GPU benchmarking, generate a CPU candidate comparison table containing:

```text
model_id
model_fingerprint
kernel_name
tap_count
filter_radius
feature_radius
required_halo
angle_bins
strength_bins
coherence_bins
hash_count
filter_count
coefficient_bytes
solver
regularization
luma_psnr
luma_ssim
rgb_psnr
dc_residual
phase_error
block_boundary_error
maximum_absolute_coefficient
L1_norm
fallback_usage
```

Generate per-image metrics as well as aggregate metrics.

Use actual computed values.

Do not fill missing measurements with zero.

Do not rank CPU candidates using theoretical GPU execution times.

The CPU results may establish a quality-versus-complexity shortlist.

They do not establish a measured GPU performance Pareto frontier.

## 16. Complete Phase 4.5 Hardware Validation Independently

Execute the remaining Phase 4.5 tasks as an independent workstream.

At minimum, complete supported format configurations:

| ID | Input | Output |
|---|---|---|
| F0 | RGBA32F | RGBA32F |
| F1 | RGBA32F | RGBA16F |
| F2 | RGBA32F | RGBA8 |
| F3 | RGBA16F | RGBA32F |
| F4 | RGBA16F | RGBA16F |
| F8 | RGBA8 | RGBA8 |

Execute remaining configurations where supported and required by the Phase 4.5 contract.

Use the historical R0 model for reference reproduction.

Verify:

- Actual LR-based dispatch dimensions.
- Actual timestamp placement.
- Resource states.
- Format conversion.
- Per-pixel hash agreement for output-only format changes.
- Matching quantized CPU inputs for input-format changes.
- Existing numerical acceptance criteria.

Execute bandwidth diagnostic workloads:

```text
WriteOnly
ReadAndReplicate
Nearest
Bilinear
Bicubic
FixedHashRAISR
FullRAISR
```

Use validated implementations only.

Keep FP32 coefficients and FP32 arithmetic.

Do not assume that changing the texture storage format requires native FP16 arithmetic.

## 17. Handle GPU Unavailability Explicitly

Determine whether the current execution environment provides a suitable Direct3D 12 hardware GPU.

If it does:

- Build the runtime.
- Compile the shaders.
- Execute GPU numerical validation.
- Execute hardware benchmarks.
- Record actual results.

If it does not:

- Complete all CPU training and evaluation tasks.
- Export trained runtime model packages.
- Generate shader configurations.
- Compile shaders if DXC is available.
- Generate model-specific validation fixtures.
- Provide exact commands for workstation execution.
- Mark GPU-dependent results as `BLOCKED_NO_GPU`.

Do not stop the entire Phase 5 task because GPU execution is unavailable.

Do not repeatedly generate implementation reports without executing the available CPU experiments.

## 18. Freeze the Benchmark Contract

After actual Phase 4.5 hardware validation, update:

```text
docs/phase5_benchmark_contract.md
```

Promote the contract from provisional v0.2 to v1.0 only when supported by actual measurements.

Freeze:

- GPU adapter and driver.
- Practical benchmark input format.
- Practical benchmark output format.
- Historical RGBA32F reference format.
- Queue type.
- Thread group.
- Dispatch mapping.
- Timing boundaries.
- Barrier policy.
- Resource reuse.
- Warm-up count.
- Measured iteration count.
- Independent repetition count.
- Numerical acceptance criteria.
- Workload identities.

Keep dispatch-only timing and complete GPU workload timing separate.

Do not change acceptance criteria after observing final candidate results.

## 19. Complete Headless Hash Occupancy Export

The current report states that hash occupancy export is still not connected to the headless runtime.

Complete this missing integration.

Reuse the existing diagnostic hash shader.

Export:

- Per-pixel LR hash map.
- Hash counts.
- Hash fractions.
- Angle-bin distribution.
- Strength-bin distribution.
- Coherence-bin distribution.
- Active bucket count.

Verify that the sum of all bucket counts equals the number of LR pixels.

Keep diagnostic readback outside timed benchmark regions.

No GUI implementation is required.

## 20. Validate Sparse Model GPU Execution

The sparse HLSL path has been implemented but has not yet been exercised with an actual trained sparse model.

Generate compatible shader variants for:

```text
S9
D13
K17
N21
S25
```

Execute fixed-hash validation first.

Verify:

- Active tap offsets.
- Coefficient buffer dimensions.
- Coefficient indexing.
- Phase ordering.
- Boundary behavior.
- Raw luminance.
- Final RGB output.

Then execute full-pipeline validation against each candidate's matching CPU reference.

Do not reuse R0 golden outputs for newly trained models.

Test odd dimensions, small images, image boundaries, and partial thread groups.

Require valid hash ranges and finite reconstruction outputs.

Record actual numerical errors.

## 21. Execute Candidate GPU Benchmarks

After the benchmark contract has been frozen, benchmark numerically validated shortlisted models.

Use the existing headless runtime.

Primary workload:

```text
LR input: 1920 × 1080
HR output: 3840 × 2160
Thread group: 8 × 8
Dispatch: 240 × 135 × 1
```

Use the same resource formats and workloads for all primary comparisons.

Preserve R0 and R1 direct-load performance references.

Report:

- Minimum GPU time.
- Median GPU time.
- Mean GPU time.
- p95.
- p99.
- Independent-run variability.
- Output megapixels per second.
- Relative execution time.
- Speedup against a format-matched reference.

Do not attribute resource-format improvements to kernel optimization.

Do not infer GPU speedup solely from reduced tap count or coefficient storage.

## 22. Generate Actual Pareto Results

Use the existing Pareto analysis and profile selection modules.

Generate separate comparisons for:

- Historical RGBA32F configuration.
- Validated practical benchmark format.
- Supplementary configurations where available.

Combine actual CPU/GPU reconstruction quality results with actual hardware execution times.

Include statistical uncertainty.

If GPU timings are unavailable, generate only quality-versus-complexity analysis and label the measured performance frontier as blocked.

Do not fabricate timings to complete Pareto plots.

## 23. Select Phase 6 Candidates

Select a small representative set of validated architectures.

Prefer retaining:

1. R0 historical dense reference.
2. Best matched-training practical candidate.
3. A promising reduced-tap candidate.
4. A promising reduced-feature candidate.

Retain fewer models if additional candidates are dominated or offer no meaningful architectural distinction.

Record:

- Exact model fingerprint.
- Exact shader fingerprint.
- Active tap offsets.
- Feature definitions.
- Feature thresholds.
- Required halo.
- Coefficient storage.
- Numerical validation status.
- Measured GPU execution time.
- Reconstruction quality.
- Artifact limitations.

Do not approve a production profile using synthetic-only evidence.

Do not select a candidate solely because its theoretical arithmetic count is lower.

## 24. Required Execution Artifacts

Generate actual result artifacts under:

```text
outputs/phase5/
    test_results/
    reference/
    dc_analysis/
    solver_search/
    kernel_search/
    hash_search/
    feature_ablation/
    models/
    gpu_validation/
    benchmarks/
    occupancy/
    quality/
    pareto/
    final/
```

At minimum, CPU-side completion must produce:

```text
test_summary.json
reference_model_metadata.json
solver_metrics.csv
kernel_metrics.csv
hash_metrics.csv
feature_ablation_metrics.csv
candidate_summary.csv
cpu_shortlist.json
```

Include trained model packages.

GPU-side completion must additionally produce:

```text
format_validation.csv
gpu_numerical_errors.csv
gpu_timings.csv
gpu_environment.json
pareto_frontier.json
phase6_candidates.json
```

Generate these files only from actual execution.

Do not create empty placeholder result files merely to satisfy deliverable names.

## 25. Update the Phase 5 Report

Update the existing:

```text
docs/phase5_report.md
```

Do not create another planning-only report.

Replace pending sections with actual results wherever execution has completed.

Include:

- Executed unit tests.
- Executed regression tests.
- R1 training results.
- DC response measurements.
- Constrained solver results.
- Dense and sparse kernel results.
- Accumulator projection validation.
- Hash merging validation.
- Hash search results.
- Feature ablation results.
- Exported model identifiers.
- GPU numerical validation.
- Actual hardware timings.
- Statistical evaluation.
- Selected and rejected candidates.
- Remaining blockers.

Use explicit statuses:

```text
PASS
FAIL
COMPLETED
PARTIALLY_COMPLETED
BLOCKED_NO_GPU
BLOCKED_MISSING_DATASET
BLOCKED_MISSING_MODEL
NOT_EXECUTED
```

For every blocked or unexecuted experiment, identify the concrete reason.

Distinguish unavailable hardware from unimplemented functionality.

## 26. Completion Criteria

### CPU Experiment Completion

- [ ] Existing Python tests have been executed.
- [ ] Phase 5 unit tests pass.
- [ ] The available synthetic dataset has been validated.
- [ ] R1 has been trained.
- [ ] DC response diagnostics have been executed.
- [ ] Solver search has been executed.
- [ ] Accumulator projection has been independently validated.
- [ ] Dense and sparse models have been trained.
- [ ] Compatible hash merging has been validated.
- [ ] Initial hash search has been executed.
- [ ] Feature ablation has been executed.
- [ ] Actual model packages have been exported.
- [ ] CPU quality measurements are available.
- [ ] A CPU candidate shortlist has been generated.

### GPU Experiment Completion

- [ ] Phase 4.5 format validation has been executed.
- [ ] Bandwidth diagnostic workloads have been measured.
- [ ] Benchmark contract v1.0 has been frozen.
- [ ] Historical R0 performance has been reproduced.
- [ ] Alternative model specializations have been validated.
- [ ] Sparse model GPU validation has passed.
- [ ] Candidate hardware GPU timings are available.
- [ ] A measured quality-versus-performance Pareto frontier has been generated.
- [ ] Phase 6 candidate recommendations have been produced.

### Production Approval

Production approval remains blocked until suitable independent natural-image evaluation has been completed.

Synthetic experiment completion does not waive this requirement.

## 27. Final Execution Directive

Prioritize execution over additional infrastructure design.

Do not terminate the task after creating new scripts, configurations, or documentation.

Execute every available test and CPU experiment.

If an experiment fails, investigate the failure and correct the relevant implementation.

If hardware execution is unavailable, finish the CPU work and provide a reproducible hardware validation procedure using actual trained model packages.

The next Phase 5 report must contain actual experimental measurements, not merely a more detailed description of planned experiments.

Do not begin Phase 6 optimization until the corresponding Phase 5 candidate models and direct-load reference implementations have been established and validated, or their remaining hardware-validation blockers have been explicitly reviewed.
