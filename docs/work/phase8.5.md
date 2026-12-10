# Phase 8.5 — Completion and Execution Follow-up

## Objective

Continue from Phase 8.5 revision 2 and complete all remaining feasible work.

The required models, thresholds, compiler, GPU hardware, PIX, and Nsight Graphics are already available.

Do not stop after implementing scripts or documenting execution procedures. Execute the experiments, validate the results, and collect the required artifacts.

Do not classify unimplemented functionality or unexecuted scripts as external blockers.

## 1. Complete Model-Specific Shader Compilation

Implement an automated model-specific DXIL compilation pipeline.

- Compile matching shaders for J0, J3, J7, J9, and J10.
- Use each model's generated shader configuration.
- Verify shader configuration and model fingerprints.
- Validate D13 sparse and S9 dense execution independently.
- Execute both synthetic geometric tests and frozen-model numerical tests.
- Do not use the Phase 3 golden model as a substitute for J0 in final results.

## 2. Complete Numerical Validation

Complete all remaining numerical validation tasks.

- Implement Python CPU references for F3, F4, and F8.
- Match actual GPU format-conversion semantics.
- Validate input and output quantization independently.
- Complete FixedHashRAISR hash-map binding.
- Complete the outstanding GPU tensor comparison.
- Preserve frozen models, effective thresholds, and existing acceptance criteria.

## 3. Execute GPU Profiling

Execute the existing scripts:

- `scripts/Run-Phase8_5PixCapture.ps1`
- `scripts/Run-Phase8_5NsightGpuTrace.ps1`

Do not report successful profiling based solely on tool discovery or script creation.

Verify that:

- The profiler launches successfully.
- The target process executes the intended RAISR workload.
- Valid capture artifacts are produced.
- GPU event markers are recognized.
- The measured workload can be distinguished from warmup.
- Available hardware counters are collected.

If necessary, implement a profiling-specific execution mode that separates warmup and measured command submissions.

Keep normal benchmark execution unchanged.

If profiling fails, investigate and correct the failure before requesting user intervention.

## 4. Complete Hardware Benchmarks

Execute the outstanding benchmark matrix:

- Frozen-model direct-load baselines.
- Phase 6 architecture comparisons.
- Phase 7 coefficient comparisons.
- Phase 8 hash comparisons.
- Cumulative C0–C3 optimization comparisons.
- Supported input/output format combinations.

Use consistent measurement conditions and distinguish stable results from measurement noise.

Investigate the reported output-format-dependent performance improvement using actual profiling evidence.

## 5. Restore Complete Regression Coverage

Do not treat skipped GPU tests as successful GPU validation.

- Configure CTest with valid model and shader paths.
- Verify that `gpu_suite` actually executes and passes.
- Audit all previously deselected DXC compilation tests.
- Re-enable all tests whose original failure conditions have been resolved.
- Report passed, failed, skipped, and deselected tests separately.

## 6. Reconcile Documentation

Update the following documents based on actual execution results:

- `docs/phase8_5_report.md`
- `docs/phase8_5_user_actions.md`
- `docs/gpu_bottleneck_analysis.md`
- `docs/phase9_recommendation.md`

Remove stale or contradictory status descriptions.

Separate implemented, executed, validated, and externally blocked work.

## 7. User Intervention Policy

Request user intervention only when a concrete execution attempt demonstrates an external constraint, such as:

- Missing administrator permissions.
- Restricted GPU performance counter access.
- Unavailable hardware.
- Unsupported driver functionality.
- Profiler interaction that cannot be performed in the current execution environment.

For each genuine external blocker, provide the exact failed command, exit code, error message, attempted remediation, and minimum required user action.

Do not request manual execution of commands that can be executed by the coding agent.

## 8. Completion Gate

Do not mark Phase 8.5 complete until all feasible numerical validations, hardware benchmarks, profiling experiments, and regression tests have been executed.

Do not proceed to Phase 9 until a validated baseline is available.

If a genuine external constraint remains, document it with concrete evidence and complete all unrelated work first.
