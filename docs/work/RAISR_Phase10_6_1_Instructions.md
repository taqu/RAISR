# RAISR Phase 10.6.1 — GPU Benchmark Integrity and Numerical Validation

**Coding agent implementation brief · Windows x64 · Direct3D 12 · 2× spatial upscaling**

## 1. Decision to support

Determine whether the measured RAISR latency near Bilinear is reproducible, whether the intended shaders actually execute, and whether the images used for the FSR1 quality comparison represent the GPU implementation. Report which Phase 10.6 claims survive the audit and which require a rerun.

Implement the changes, execute every available test, and deliver a reproducible Windows run package. Preserve the Phase 10.6 evidence. Keep training, model selection, filter optimization, HDR, format changes and new human trials outside this phase. A slower corrected result is a valid outcome.

## 2. Starting evidence

Phase 10.6 imported 27 unique method/resolution pairs on a GeForce RTX 4070 Ti SUPER, driver `32.0.16.1088`. Each repetition used 30 warmups and 200 measured iterations. The table reports the median of three repetition medians and the median of three repetition P95 values. The original JSON contains summaries only. A pooled P95 cannot be reconstructed from them.

| Method ID | 4K median (ms) | 4K P95 summary (ms) |
|---|---:|---:|
| bilinear | 0.288768 | 0.690381 |
| bicubic | 0.479232 | 1.030860 |
| lanczos2 | 0.486400 | 1.054870 |
| fsr1_easu | 0.402448 | 0.407910 |
| fsr1_easu_rcas | 0.854512 | 0.861005 |
| j10_r1 | 0.290816 | 0.702566 |
| j3_r1 | 0.287744 | 0.721254 |
| j3_d1 | 0.287744 | 0.729907 |
| j9_d1 | 0.288768 | 0.702413 |

Investigate these observations independently.

- At QHD, Bilinear and all four RAISR models report exactly 0.128000 ms. Check timestamp resolution, conversion, rounding and aggregation against raw ticks.
- At 4K, J9-D1 repetition medians are 0.288768, 0.288768 and 0.841728 ms. Preserve the third repetition. Determine whether the slowdown follows the model, the execution order or the test environment.
- RAISR and the conventional filters share a much longer upper tail than FSR1. Audit the separate session implementations before attributing the difference to hardware.
- All 27 rows passed a finite/nonzero smoke check. That check cannot establish numerical accuracy, especially when alpha is always one.
- The FSR1 CPU report passed eight synthetic fixtures and three GameIR image checks with zero GPU reference comparisons. Its status remains `PROVISIONAL`. The reported EASU-to-RCAS difference measures sharpening, not CPU/GPU error.

## 3. Establish the actual build and inputs

1. Inspect the current tree, including `CMakeLists.txt`, `cmake/RaisrShaders.cmake`, `tools/generate_shader_config.py`, the runtime loader, `tools/benchmark/main.cpp`, the D3D12 context, RAISR and FSR1 sessions, HLSL, PowerShell runner, Python importer and FSR1 validation scripts. Locate any fixes applied locally during Phase 10.6. Record the commit, working-tree differences relevant to the run, compiler, DXC, shader flags, SDK, driver and adapter.
2. Preserve `artifacts/phase10_6/` and the original reports. Write to `artifacts/phase10_6_1/<run-id>/`. Use a fresh run ID and unique native output paths. Do not append to JSON arrays from previous invocations.
3. Use the existing runtime exports under `outputs/phase10/runtime_models/`. Resolve metadata and weights from the same directory. Verify the following expectations against the actual exports before compiling.

| Method | Directory | Support | Active taps | Hash bins |
|---|---|---|---:|---:|
| j10_r1 | J10-R1 | Dense 3×3 | 9 | 1 |
| j3_r1 | J3-R1 | Sparse D13 on 5×5 | 13 | 48 |
| j3_d1 | J3-D1 | Sparse D13 on 5×5 | 13 | 48 |
| j9_d1 | J9-D1 | Sparse D13 on 5×5 | 13 | 1 |

4. Configure each specialization with its own absolute `RAISR_MODEL_DIR` and isolated build output. Pass the corresponding directory containing both `shader_config.json` and `raisr_raw.dxil` to `--shader-dir`. Preserve working DXC settings. Use one Release benchmark executable across methods where compatible. Keep baseline and FSR1 shader selection explicit.
5. Record paths and SHA-256 digests for the executable, model metadata, weights, generated config and every loaded DXIL. Compare support, tap order, phase order, bin counts, thresholds and weight strides at load time. Reject incompatible pairs before timing. J3-R1 and J3-D1 can share code when their specialization inputs match. Verify the correct weights and thresholds independently.
6. Save DXC disassembly and reflection summaries. Check active texture reads, weight bindings, classification logic, tap addressing, dispatch dimensions and output writes. Allow compiler folding for single-bin models. Confirm execution with a known input whose CPU results distinguish J3 from J9 and Bilinear. If necessary, use a diagnostic-only hash-index output or a disposable weight perturbation. Never alter the production model exports.

## 4. Validate images before collecting performance data

### 4.1 Common input and comparison contract

- Use identical input bytes and documented color space, channel order, pixel centers, scale, border handling, rounding, clamp rules and output mode on both sides. Record actual SRV/UAV formats and precision per method. Preserve the existing FP32 path. Report any differences in resource traffic that limit comparisons.
- Reuse the eight fixtures `constant_0`, `constant_half`, `constant_1`, `ramp_x`, `ramp_y`, `edge_45deg`, `checkerboard` and `impulse`. Add an asymmetric pattern, seeded noise, an edge near a classification threshold and an odd LR size such as 37×29. Exercise all four 2× output phases. Verify incomplete thread groups and border pixels.
- Reuse the three local GameIR frames named in the FSR1 report. Record input hashes and crop coordinates. Keep dataset images local. Report unavailable inputs separately. Do not silently replace missing tests.
- Read GPU results back as floats outside timed regions. Compare RGB separately from alpha, including the full image and border/interior subsets. Report dimensions, finite counts, MAE, RMSE, maximum absolute error, P99 absolute error, failing pixel count and worst coordinate with expected/actual values. Save a small error map and machine-readable details for failures.
- Use established project tolerances where available. Otherwise define and check in a per-path tolerance policy before inspecting results. For normalized FP32 values, begin with an investigation threshold of `abs(error) <= 1e-5 + 1e-4 * abs(reference)`. Document the rationale for any path-specific limits, including approximate arithmetic. Never tune limits to make a recorded failure pass. Keep unexplained deviations open. Reject NaN/Inf unconditionally. A black fixture may legitimately produce zero RGB.

### 4.2 RAISR and baselines

For all four models, compare the actual benchmark output against an independent CPU evaluation of the same raw runtime model. Verify sparse offsets, selected bins, polyphase ordering, coefficient indexing and any residual or postprocessing operations. For mismatches, separate classification disagreement from convolution error by replaying identical bin indices. Report threshold-sensitive pixels separately and include them in the full-image totals.

Check Bilinear, Bicubic and Lanczos2 against matching CPU kernels or existing golden tests. Confirm the actual sampling path in each shader. Describe Bilinear as the measured implementation. Avoid extrapolating to hardware texture filtering unless that path is established.

### 4.3 FSR1 reference

- Inspect `artifacts/phase10_6/fsr1_reference/run_gpu_reference.md` if present. Pin the AMD header revision and compile options. Compare the CPU port with an independently verified AMD GPU reference on all eight original fixtures and three GameIR frames, for both EASU and EASU+RCAS. Record at least 22 paired outputs. Compare the benchmark wrapper to the reference as well. Establish independence if sharing headers or shader code.
- Match FP32 inputs, explicit sRGB conventions, viewport and resource sizes, sampler, border loads and RCAS sharpness 0.3. Verify EASU constants against the reference helper. Check EASU separately, RCAS on identical intermediate data, and the combined path.
- Audit the FSR1 PSO root signature, static sampler, separate aligned constant-buffer ranges and UAV-to-SRV transition before RCAS. Verify restoration before reuse and after readback. Run a debug-layer correctness pass separately from timing.
- Keep CPU-port status `PROVISIONAL` while reference comparisons are missing. If corrections materially change the displayed FSR1 images, identify affected prior quality metrics and human comparisons. Preserve the original responses and flag affected conclusions for reevaluation.

## 5. Audit GPU timing

### 5.1 One measurement contract

Implement shared timestamp collection or equivalent tested instrumentation for all nine methods. Document the exact first and last GPU commands inside each interval.

- Use timestamp queries on the executing queue, retain integer start/end ticks and the queue frequency, and calculate milliseconds with double precision as `1000.0 * (end - start) / frequency`. Check query indices, slot reuse, offsets, fence completion, positive deltas and frequency. Cross-check an independent Python conversion against every sample.
- Measure one complete upscaling operation. Include both dispatches and the required intermediate transition for EASU+RCAS. Define a consistent rule for output restoration and reuse barriers. Report an additional end-to-end interval if implementations require materially different work outside the primary interval.
- Keep PSO creation, uploads, CPU waits, query resolves, readback and validation outside the measured interval. Ensure each iteration starts with equivalent valid resource states. Keep debug layers, PIX captures and diagnostic shader variants out of published timing runs.
- Compare the original submit-and-wait pattern with a batched command list containing individually timestamped dispatches. Use sufficient query storage and explicit dependencies for reused resources. Measure an empty bracket and two different batch sizes to diagnose overhead and quantization. Report control measurements separately. Do not subtract a guessed overhead.
- Add PIX event markers with model, resolution, pass and repetition. Inspect representative Bilinear, J3-D1, J9-D1, EASU and EASU+RCAS dispatches in PIX for Windows, including a 4K comparison. Check real GPU work, PSOs, resources, barriers and dispatch counts. Use a timing capture to investigate queue gaps. Report capture overhead and any mismatch with native timings. If PIX is unavailable, provide a capture recipe and mark the cross-check pending.

### 5.2 Reproduction matrix

| Label | LR input | HR output |
|---|---|---|
| FHD | 960×540 | 1920×1080 |
| QHD | 1280×720 | 2560×1440 |
| 4K | 1920×1080 | 3840×2160 |

Run the nine methods listed in Section 2 across all three resolutions. Use the same deterministic input per resolution. Record its hash. Reproduce the original order and protocol once, then run the audited protocol with a recorded seed and balanced method order across repetitions. Retain 30 warmups, 200 measured iterations and three repetitions per cell for each full run. This yields 27 cells and 16,200 measured samples per full run. Separate protocols and run IDs.

For the 4K investigation, collect at least ten independent repetition blocks each for J9-D1, J3-D1, Bilinear and EASU. Rotate J9-D1 through early, middle and late positions. Compare both submission strategies. Record ordering, GPU utilization, clock, temperature, power and competing workload where available. Record unavailable telemetry explicitly. Inspect time-series plots and slow runs. Keep every sample, including outliers. A failure to reproduce the historical slowdown does not identify its cause.

Report per-repetition min, median, mean, P95, P99 and max, plus the historical median of repetition medians. Also calculate pooled percentiles from raw samples, with a documented interpolation rule. Label each statistic precisely. Report repetition spread, P95/median and paired differences in ms. Flag a repetition median beyond 10% of the cell median or P95/median above 1.5 for investigation. These are diagnostic triggers. Avoid ranking tiny differences when repeatability is insufficient. Separate evidence about observed latency from hypotheses about bandwidth or ALU limits.

## 6. Make the workflow reproducible

Implement the following repository-root commands, or provide equivalent commands and update all examples together. Keep the current Windows workflow usable. Use PowerShell for orchestration, CMake for shader builds, C++ for measurement and Python for import and analysis.

~~~powershell
# Proposed entry points to implement in this phase
.\scripts\Run-Phase10_6_1.ps1 -Mode Preflight
.\scripts\Run-Phase10_6_1.ps1 -Mode Validate
.\scripts\Run-Phase10_6_1.ps1 -Mode Benchmark -Seed 1061
.\scripts\Run-Phase10_6_1.ps1 -Mode Investigate -Seed 1061
.\scripts\Run-Phase10_6_1.ps1 -Mode All -Seed 1061
~~~

Support a short per-model probe, adapter selection, explicit run directory and CPU-only tests. Verify artifact compatibility before reusing a build. Run all probes before the long matrix. Persist stdout, stderr, resolved paths and exact arguments. A requested model load failure, missing shader, unknown method, invalid result or missing row must produce a nonzero exit with the original error. A diagnostic-only partial run must never replace a complete result.

Define one versioned schema and keep a tested legacy importer. Preserve the native method, label and canonical method ID. Map `raisr` plus the label to the four lower-case model IDs. Preserve `resolution_label` and expose `resolution` to legacy consumers. Export `gpu_time_ms_median` as the median of repetition medians. Serialize the actual warmup count in C++. Distinguish smoke checks, numerical validation, skipped checks and timing validity. Reject skipped validation as evidence of correctness. Store raw ticks losslessly, separate from aggregate rows if useful. Never fabricate historical samples.

Automate regression tests for all 27 keys, duplicate/missing rows, empty arrays, malformed or nonfinite data, zero or reversed timestamps, missing fields, mismatched shader/model pairs, incorrect warmup, invalid labels, skipped validation and accidental append on rerun. Include a legacy import test against Phase 10.6 data when available. Verify that a failed import leaves the previous valid output intact.

## 7. Deliverables and acceptance

Commit source changes, tests, schema documentation and a Windows runbook following the repository layout. Keep large local artifacts out of version control. Produce the following under the run directory.

| Artifact | Required evidence |
|---|---|
| `manifest.json` | Environment, toolchain, hashes, commands, run order and seed |
| `shader_audit.md` | Model-to-DXIL mapping, disassembly findings and binding checks |
| `numerical_validation.json` | Per-case metrics, tolerances, failure details and FSR1 reference status |
| `raw_samples.jsonl` | Protocol, method, resolution, repetition, iteration, ticks and frequency |
| `validated_timings.json` | 27 unique primary rows with legacy fields and separate validation states |
| `timing_audit.md` | Before/after comparison, plots, diagnostics, PIX findings and limitations |
| `phase10_6_1_report.md` | Decision, evidence links, tests executed, unresolved issues and next steps |

Keep separate output directories for each timing protocol. Link related runs in the final report. Include a small synthetic test dataset for the importer and a command that regenerates all tables from raw evidence without a GPU.

### Decision rules

- **PASS** requires verified specialization and dispatch paths, passing numerical comparisons including independent FSR1 reference results, a complete audited matrix, reproducible aggregation, PIX cross-checks and a documented disposition of the timing anomalies. State the scope of the supported latency claims.
- **CONDITIONAL** applies when the usable evidence is bounded by unresolved timing variation, missing reference data or pending hardware checks. Identify exactly which claims remain provisional. Keep an unresolved but non-reproduced anomaly visible.
- **FAIL** applies to demonstrated incorrect output, wrong specialization, invalid timestamps, incomplete results presented as complete or broken aggregation. Fix and rerun the affected tests. Retain the failing evidence.
- **BLOCKED** applies to individual tests that could not run. Record the missing dependency, specific command and expected artifact. On a machine without D3D12, complete the code, CPU tests and analysis tooling, then deliver the Windows package with GPU results pending.

Conclude with separate decisions on RAISR correctness, FSR1 CPU-port validity, typical latency, tail latency and readiness for Phase 10.7. State whether the original near-Bilinear claim holds for the tested implementation and hardware. Do not promote a model solely because it has the lowest recorded median.
