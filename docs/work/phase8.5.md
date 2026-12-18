# Phase 8.5 — Finalization and Completion Gate

## 1. Objective

Complete Phase 8.5 from the current revision 3 state and establish a validated baseline for Phase 9.

This is a finalization task, not a new research phase.

The necessary frozen models, effective thresholds, compiler, GPU hardware, PIX installation, Nsight Graphics installation, and benchmark infrastructure are already available.

Continue through implementation, execution, numerical validation, performance measurement, analysis, and documentation.

Do not stop after implementing a script, generating an artifact, or documenting a procedure.

Do not defer internally solvable tasks to the user or Phase 9.

## 2. Preserve Completed Work

Preserve the validated results and fixes from previous revisions:

- Frozen Phase 5 model recovery.
- Effective threshold recovery.
- Phase 6 boundary semantics correction.
- Windows SDK DXC selection.
- PIX and Nsight Graphics integration.
- GPU event markers.
- Input texture format support.
- CTest GPU suite with 37 successful inference cases.
- Existing workload timing matrices.
- Extended threshold-aware CPU tensor validation.

Reuse existing artifacts where they are valid and reproducible.

Do not repeat expensive experiments unnecessarily.

## 3. Automate Model-Specific DXIL Compilation

This is the primary remaining dependency.

Implement or complete an automated compilation pipeline for all frozen candidate models:

| Model | Support | Hash configuration | Active taps |
|---|---|---|---|
| J0 | S25 dense | 8×3×2 | 25 |
| J3 | D13 sparse | 8×3×2 | 13 |
| J7 | D13 sparse | 8×1×1 | 13 |
| J9 | D13 sparse | 1×1×1 | 13 |
| J10 | S9 dense | 1×1×1 | 9 |

Requirements:

- Discover the existing frozen runtime model packages.
- Use the existing model-specific generated HLSL configuration.
- Compile all shader variants required by the remaining experiments.
- Use the validated Windows SDK DXC toolchain.
- Prevent accidental inclusion of the golden model configuration.
- Verify active tap counts, tap ordering, hash dimensions, coefficient strides, and specification fingerprints.
- Record compiler arguments, compiler version, shader hashes, and model hashes.
- Store compiled shaders in isolated model-specific directories.
- Make compilation reproducible without manual file copying.

Do not weaken or bypass fingerprint validation to make mismatched shaders execute.

Treat J10 as a dense S9 model, not a sparse D13 model.

Execute the compilation pipeline and resolve all compilation failures.

## 4. Complete GPU Runtime Numerical Validation

Execute numerical validation for every frozen model.

### 4.1 Synthetic tests

Use the existing synthetic D13 and S9 diagnostic models to validate:

- Tap geometry.
- Tap ordering.
- Coefficient indexing.
- Polyphase indexing.
- Boundary behavior.
- Impulse responses.
- Identity reconstruction.

Include negative tests for incompatible model and shader configurations.

### 4.2 Frozen model tests

Validate J0, J3, J7, J9, and J10 against matching CPU references.

Use actual frozen coefficients and thresholds.

Cover standard content, boundary cases, randomized content, and threshold-adjacent cases.

Validate all applicable execution modes.

Do not consider a successful process exit or correct output dimensions sufficient numerical evidence.

Record numerical error distributions and all acceptance criteria.

## 5. Complete FixedHashRAISR

Implement the missing hash-map binding in the benchmark and validation paths.

Requirements:

- Use the existing hash-map representation or define a compatible representation.
- Validate hash-map dimensions and indexing.
- Ensure that the fixed hash map matches the intended classifier output.
- Measure hash-map preparation separately.
- Measure reconstruction-only execution separately.
- Include hash-map read traffic in the interpretation of results.
- Ensure that fixed-hash reconstruction is numerically equivalent to the corresponding full reconstruction when the same hash indices are supplied.

Execute the diagnostic benchmark.

Use the results to distinguish classifier cost, coefficient access cost, reconstruction arithmetic, and output-store cost.

Do not interpret the timing difference as pure classifier cost without accounting for the additional hash-map memory accesses.

## 6. Complete Input and Output Format Validation

Revisit the current F3, F4, and F8 validation results.

The current maximum differences of approximately 0.015–0.018 require a more rigorous explanation.

Do not accept the assumed 30× filter gain as sufficient evidence.

Separate the following sources of error:

1. Input quantization.
2. Texture upload and conversion.
3. Shader-visible input values.
4. Hash classification differences.
5. Reconstruction arithmetic.
6. Output texture conversion.

Implement matching CPU references that reproduce the intended GPU format semantics.

Verify rounding, normalization, saturation, and handling of out-of-range values.

When comparing GPU-converted inputs against Python-prequantized inputs, verify that both paths expose equivalent input values to the shader.

Report:

- Maximum absolute error.
- Mean absolute error.
- RMSE.
- Error percentiles.
- Hash mismatch counts.
- Threshold-aware explanations.
- Unexplained differences.

Execute the required format validation for all frozen candidate models.

Preserve the established numerical acceptance policy. Do not loosen tolerances merely to obtain passing results.

Keep RGBA16F as a production candidate until the validation is complete.

R10G10B10A2_UNORM may be investigated as an optional extension, but it is not a new mandatory completion requirement for Phase 8.5.

## 7. Complete GPU Tensor Validation

Execute the outstanding 10-million-tensor GPU comparison using the existing threshold-aware CPU reference infrastructure.

Cover the configurations defined by the existing Phase 8 validation plan.

Record:

- Total processed tensors.
- Tensor generation parameters.
- GPU and CPU classification results.
- Angle, strength, and coherence mismatch counts.
- Explained and unexplained deviations.
- Threshold margins.
- Reproducible random seeds.

Use bounded batches if necessary to avoid unnecessary GPU memory consumption.

Do not substitute the completed CPU-only extended validation for GPU validation.

Resolve unexplained deviations or report an explicit failure.

## 8. Complete Hardware Counter Analysis

The existing PIX and Nsight Graphics capture artifacts have been successfully generated.

Capture generation alone does not complete the bottleneck investigation.

Inspect and analyze the captured RAISR measured region.

Where supported, collect:

- GPU execution time.
- SM activity and occupancy.
- Shader instruction throughput.
- Relevant execution and stall metrics.
- Register usage.
- L1 and L2 cache behavior.
- L2 traffic.
- DRAM read and write throughput.
- Memory pipeline utilization.
- Available output-store-related metrics.
- GPU clock behavior.

Use installed profiler capabilities and verified export or reporting mechanisms.

Do not invent metric names or fabricate unavailable values.

Exclude warmup from measured-region conclusions.

If the existing captures do not isolate the necessary workload, generate additional targeted captures.

Compare representative workloads:

- WriteOnly.
- ReadAndReplicate.
- Nearest.
- Full RAISR.
- FixedHashRAISR.

Cover RGBA32F, RGBA16F, and RGBA8 where supported.

Distinguish the following hypotheses:

- DRAM bandwidth saturation.
- Output-store throughput limitation.
- Cache or memory pipeline limitation.
- Coefficient access limitation.
- Shader execution limitation.
- Occupancy or latency limitation.

Do not declare a specific bottleneck confirmed solely because RAISR and Nearest have similar timings.

If a hardware metric is unavailable, record the limitation and use alternative evidence where possible.

If a profiler artifact requires GUI inspection that cannot be automated in the current environment, document the exact minimal manual inspection required. Complete all unrelated work first.

## 9. Correct Existing Analysis Errors

Correct all numerical and interpretive inconsistencies in the existing reports.

In particular:

- RGBA32F uses 16 bytes per pixel.
- RGBA16F uses 8 bytes per pixel.
- RGBA8 uses 4 bytes per pixel.
- RGBA32F to RGBA8 reduces logical output volume by 4×, not 8×.
- Logical output bytes are not measured DRAM traffic.
- The observed approximately 6.8× WriteOnly speedup must not be explained as an 8× reduction in data volume.
- Correct the inconsistent RGBA16F RAISR-versus-WriteOnly speedup statement.
- Do not classify RGBA8 as definitively ALU-limited without supporting evidence.
- Do not describe captured but unanalyzed hardware counters as completed bottleneck analysis.

Verify GPU architecture and shader-model terminology.

Do not confuse Direct3D Shader Model versions with NVIDIA compute capability.

Recalculate all reported speedups directly from the corresponding measurements.

Clearly distinguish measured facts, compiler-derived facts, theoretical quantities, and inferred conclusions.

## 10. Execute Per-Model Hardware Benchmarks

Benchmark all five frozen candidate models.

Do not use the Phase 3 golden stand-in as the final J0 baseline.

Include:

- Direct-load baseline.
- Applicable Phase 6 architecture variants.
- Applicable Phase 7 coefficient variants.
- Applicable Phase 8 hash variants.
- Non-adaptive bypass for one-hash models.
- Validated input and output format combinations.

Use consistent measurement conditions within each comparison.

Record GPU identity, driver version, resolution, input content, shader configuration, texture formats, warmup count, measured iteration count, repetition count, and stability metrics.

Preserve separate results for:

- RTX 4070 Ti SUPER.
- RTX 4060 Ti.
- Intel UHD 770.

Execute additional experiments on available hardware.

Do not require access to hardware that is currently unavailable.

Do not pool measurements collected on different hardware or under incompatible benchmark settings.

Investigate unstable measurements before drawing conclusions.

## 11. Complete Cumulative Optimization Validation

Execute the existing C0–C3 cumulative optimization plan.

Preserve the previously defined meaning of each cumulative configuration.

Do not redefine the configurations to simplify implementation.

For each configuration:

- Validate numerical correctness.
- Measure performance using the frozen models.
- Compare against the matching baseline.
- Record interactions between optimization stages.
- Determine whether the speedup is greater than measurement uncertainty.
- Identify regressions on secondary GPUs where available.

An optimization that does not produce a reproducible benefit must not become the production default solely because its theoretical operation count is lower.

Retain H0 as the default unless new measurements establish a meaningful advantage for another hash variant.

## 12. Restore Regression Coverage

Audit the complete regression suite.

Requirements:

- Preserve the successful 37-case CTest GPU suite.
- Extend coverage to the frozen model configurations.
- Audit every previously deselected DXC compilation test.
- Re-enable tests whose original failure conditions have been resolved.
- Resolve remaining failures where feasible.
- Report passed, failed, skipped, and deselected tests separately.
- Document the concrete reason for any remaining skip or deselection.

Do not hide failing tests by broadening skip conditions.

Run the final regression suite after completing all implementation changes.

## 13. Establish the Phase 9 Baseline

Select and freeze the Phase 9 baseline using actual validated results.

The baseline must identify:

- Frozen model package.
- Model fingerprint.
- Effective thresholds.
- Kernel support.
- Hash configuration.
- Shader configuration.
- Coefficient representation.
- Input texture format.
- Output texture format.
- Selected architecture optimization.
- Selected coefficient optimization.
- Selected hash implementation.
- Non-adaptive bypass policy.
- Validated numerical acceptance criteria.
- Measured GPU performance.
- Known limitations.

Maintain separate reference and optimized configurations where necessary.

Do not select a production configuration based solely on stand-in model measurements.

Do not start Phase 9 artifact suppression until its baseline is validated.

## 14. Required Deliverables

Produce and preserve:

- Automated model-specific shader compilation tooling.
- Compiled shader artifacts for all frozen candidate models.
- Model-specific GPU validation results.
- FixedHashRAISR implementation and diagnostic results.
- Input/output format validation results.
- GPU tensor validation results.
- Hardware counter analysis and supporting artifacts.
- Per-model benchmark results.
- Phase 6, 7, and 8 comparison results.
- Cumulative C0–C3 validation results.
- Final regression test logs.
- Machine-readable Phase 9 baseline manifest.

Update the following documents:

- `docs/phase8_5_report.md`
- `docs/phase8_5_user_actions.md`
- `docs/gpu_bottleneck_analysis.md`
- `docs/phase9_recommendation.md`

Remove stale instructions, obsolete status statements, contradictory conclusions, and resolved user-action requirements.

## 15. Execution and External Blocker Policy

Continue through all remaining feasible tasks.

Do not stop simply because a task requires:

- Additional shader compilation.
- C++ or HLSL changes.
- Python or PowerShell implementation.
- Benchmark harness modifications.
- Long-running validation.
- Repeated GPU measurements.
- Analysis of existing profiling artifacts.

These are internal engineering tasks.

A genuine external blocker must be supported by concrete evidence.

For any such blocker, report:

- Exact failed command or operation.
- Exit code and error message.
- Relevant environment information.
- Attempted remediation.
- Remaining technical limitation.
- Minimum required user action.
- Tasks affected by the blocker.

Complete every independent task before requesting user intervention.

Do not silently reduce the original validation scope.

## 16. Final Completion Gate

The final report must explicitly provide the following statuses:

```text
MODEL_RECOVERY_COMPLETE
MODEL_SPECIFIC_DXIL_COMPLETE
SPARSE_RUNTIME_VALIDATED
DENSE_S9_RUNTIME_VALIDATED
FROZEN_MODEL_NUMERICS_VALIDATED
FORMAT_EVALUATION_COMPLETE
FIXED_HASH_RAISR_VALIDATED
GPU_TENSOR_VALIDATION_COMPLETE
GPU_EVENT_MARKERS_VALIDATED
PIX_CAPTURE_VALIDATED
NSIGHT_GPU_TRACE_VALIDATED
HARDWARE_COUNTER_ANALYSIS_COMPLETE
GPU_BOTTLENECK_INVESTIGATION_COMPLETE
PER_MODEL_BENCHMARKS_COMPLETE
PHASE6_COMPARISON_COMPLETE
PHASE7_COMPARISON_COMPLETE
PHASE8_COMPARISON_COMPLETE
CUMULATIVE_OPTIMIZATION_VALIDATED
REGRESSION_SUITE_COMPLETE
PHASE9_BASELINE_READY
PHASE8_5_COMPLETE
```

For each status, provide supporting artifact paths and execution evidence.

Do not mark an item YES merely because implementation exists.

Use PARTIAL or BLOCKED only when justified by concrete remaining work or execution evidence.

Set `PHASE8_5_COMPLETE = YES` only after satisfying the existing Phase 8.5 acceptance criteria and validating the Phase 9 baseline.

The expected outcome of this task is a completed Phase 8.5, not another intermediate implementation report.
