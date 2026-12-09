# Phase 4.5 — Benchmark Readiness and Resource Format Optimization

## 1. Objective

Resolve the performance evaluation blockers identified in the Phase 3 and Phase 4 implementation reports before beginning Phase 5 filter and hash optimization.

The existing headless RAISR Studio implementation is sufficient as the foundation for this phase.

Prioritize reliable GPU performance measurements, numerical validation, and support for multiple model configurations.

Completion of the interactive Dear ImGui application is not mandatory for this phase.

Do not claim that the original Phase 4 application acceptance criteria have been fully satisfied.

## 2. Existing Implementation Status

Review:

- `docs/phase3_report.md`
- `docs/phase4_report.md`
- The existing Phase 5 instruction document.

The Phase 3 report established:

- Successful execution on an NVIDIA GeForce RTX 4060 Ti.
- 37 of 37 GPU fixture cases executed successfully.
- No Direct3D 12 debug-layer errors.
- 99.9971% hash agreement on the representative synthetic test split.
- Mean GPU versus CPU PSNR difference of approximately −5.8e-6 dB.
- A median GPU execution time of approximately 0.638 ms for 1920×1080 to 3840×2160 using RGBA32F resources.

The Phase 4 report established:

- A reusable `raisr_d3d12` library.
- A reusable `raisr::Upscaler` runtime.
- Working nearest-neighbor, bilinear, bicubic, and RAISR compute shaders.
- A working headless application.
- Image loading and saving.
- Native quality metrics.
- A TOML-configurable benchmark runner.
- 353 passing Python tests.
- Bitwise agreement between application reconstruction and the Phase 3 GPU harness on 12 fixture cases.

Phase 4 remains incomplete because the interactive application and several required runtime features were not implemented.

Preserve all existing validated functionality.

## 3. Primary Performance Concern

The measured Phase 4 execution times were:

| Method | Median GPU Time Range |
|---|---:|
| Nearest | 0.641–0.642 ms |
| Bilinear | 0.656–0.657 ms |
| Bicubic | 0.762–0.779 ms |
| RAISR V3 FP32 | 0.639–0.640 ms |

These results were obtained using:

- RTX 4060 Ti.
- Driver 32.0.16.1088.
- Compute queue.
- RGBA32F input and output.
- 1920×1080 LR input.
- 3840×2160 HR output.
- 100 warm-up dispatches.
- 500 measured dispatches.
- Dispatch-only GPU timing.
- Debug layer disabled.

The similar nearest-neighbor, bilinear, and RAISR execution times suggest that output bandwidth may dominate the measured workload.

This is an unverified hypothesis.

Do not treat it as an established hardware profiling result.

Phase 4.5 must investigate this hypothesis before Phase 5 candidate benchmarking.

## 4. Scope

Implement:

- Additional input and output texture formats.
- Independent input and output format selection.
- Format-specific numerical validation.
- Minimal bandwidth diagnostic shaders.
- Multiple shader specialization execution.
- GPU validation of alternative V3 hash layouts.
- Model and shader compatibility improvements.
- Metadata consistency fixes.
- Hash occupancy diagnostics.
- GPU resource naming.
- GPU event markers.
- Reproducible benchmark extensions.
- Updated acceptance criteria and reports.

Do not implement:

- Filter support optimization.
- Sparse filter training.
- Groupshared memory optimization.
- FP16 coefficient packing.
- FP16 shader arithmetic.
- Approximate feature hashing.
- Temporal reconstruction.
- Full interactive GUI requirements.

These remain assigned to their corresponding phases.

## 5. Resource Format Support

Extend the existing runtime to support the following formats:

```text
DXGI_FORMAT_R32G32B32A32_FLOAT
DXGI_FORMAT_R16G16B16A16_FLOAT
DXGI_FORMAT_R8G8B8A8_UNORM
```

Use independent input and output format configuration.

Do not require the input and output formats to be identical.

Maintain FP32 shader arithmetic and FP32 filter coefficients for every configuration.

The use of RGBA16F textures must not implicitly enable native FP16 arithmetic.

### 5.1 Format Capability Validation

Validate the required device capabilities for:

- Texture creation.
- Shader resource views.
- Unordered access views.
- Typed UAV stores.
- Resource copying.
- Readback.

Reject unsupported configurations with clear diagnostics.

Do not silently substitute another resource format.

### 5.2 Color Representation

Preserve the existing model color representation.

Do not introduce implicit sRGB decoding.

Document:

- Input value normalization.
- FP16 texture conversion.
- UNORM texture conversion.
- Output clipping.
- Raw luminance handling.
- Alpha handling.

Distinguish texture storage quantization from algorithmic reconstruction error.

## 6. Required Format Experiment Matrix

Execute the following configurations where supported.

| ID | Input Format | Output Format |
|---|---|---|
| F0 | RGBA32F | RGBA32F |
| F1 | RGBA32F | RGBA16F |
| F2 | RGBA32F | RGBA8 |
| F3 | RGBA16F | RGBA32F |
| F4 | RGBA16F | RGBA16F |
| F5 | RGBA16F | RGBA8 |
| F6 | RGBA8 | RGBA32F |
| F7 | RGBA8 | RGBA16F |
| F8 | RGBA8 | RGBA8 |

F0 is the historical numerical reference.

F1 and F2 isolate the effect of reducing output storage precision.

F3 and F6 help isolate the effect of reducing input storage precision.

F4 and F8 represent practical lower-bandwidth configurations.

Execute at least F0, F1, F2, F3, and F4 when supported.

Report unsupported format combinations explicitly.

Use the same source images for every configuration.

## 7. Format-Specific Numerical Validation

Evaluate separately:

1. Input texture quantization.
2. Feature changes caused by input quantization.
3. Hash changes caused by input quantization.
4. Filtering differences.
5. Output texture quantization.
6. Final reconstruction quality.

### 7.1 Output-Only Format Changes

When the input texture remains RGBA32F, changing only the output format must not alter feature extraction or hash selection.

Compare the stored GPU output against the FP32 reference converted into the target storage representation.

Account for the defined clipping and conversion behavior of the selected output format.

### 7.2 Input Format Changes

For RGBA16F and RGBA8 inputs, generate corresponding CPU reference inputs with equivalent storage quantization.

Compare the GPU implementation against the CPU reference using those quantized inputs.

Also compare the complete result against the original unquantized input reference to measure the practical quality impact.

Report:

- Hash agreement.
- Raw output differences.
- PSNR.
- SSIM.
- Maximum absolute error.
- Per-phase error.
- Out-of-range output ratio before storage conversion.

Do not require output agreement with the unquantized CPU reference when input quantization legitimately changes the selected feature hash.

## 8. Metadata Consistency Fix

The Phase 3 report identified an inconsistency between the exported `output_clamp` metadata and the actual output policy.

Investigate the existing exporter, model loader, CPU implementation, and shader.

Correct the metadata and validation contract.

Do not silently modify the existing reference shader's numerical behavior.

If the metadata format requires versioning, preserve backward compatibility and document the migration policy.

Add regression tests for inconsistent output range metadata.

## 9. Numerical Acceptance Policy

Preserve the existing validated fixed-hash and feature extraction tests.

Define acceptance criteria before executing the new experiment suite.

Use separate categories for:

- Unambiguous feature classifications.
- Representative image datasets.
- Adversarial feature-boundary fixtures.

Preserve the historical Phase 3 results:

```text
Representative test split:
    99.9971% hash agreement

Adversarial fixtures:
    99.803% hash agreement
```

The original 99.9% adversarial agreement target was not achieved.

Do not retroactively classify that result as passing the original target.

Any revised acceptance policy must be documented and frozen before evaluating new candidates.

All unexpected hash mismatches must remain investigation targets.

Do not implement approximate angle calculation or threshold snapping during Phase 4.5.

## 10. DC Response Diagnostics

The Phase 3 report established that flat-image reconstruction depends on the coefficient sum of the selected filter.

The trained reference model is not unit-DC-gain constrained.

Add diagnostics reporting:

- Coefficient sums for all hashes and phases.
- Constant-image output response.
- Phase-dependent constant-image bias.
- Maximum deviation from unit DC gain.

Preserve the original coefficients.

Do not normalize trained filters after loading.

DC-constrained retraining belongs to the Phase 5 optimization experiments.

## 11. Bandwidth Diagnostic Shaders

Implement minimal diagnostic compute shaders that help distinguish output storage cost from algorithmic computation.

### 11.1 Required Diagnostic Workloads

Provide:

**WriteOnly**

Write a deterministic value to every output pixel without reading the LR texture.

**ReadAndReplicate**

Load one LR input pixel and write four corresponding HR output pixels.

**Bilinear**

Use the existing validated bilinear shader.

**FixedHashRAISR**

Execute the existing adaptive filtering operation using a known hash without full feature extraction.

**FullRAISR**

Execute the complete validated RAISR shader.

### 11.2 Fair Dispatch Mapping

Use the same one-thread-per-LR-pixel execution mapping wherever applicable.

Preserve equivalent output dimensions and write coverage.

Use the same input and output formats for comparable workloads.

### 11.3 Diagnostic Limitations

Prevent the compiler from eliminating required output writes.

Validate the generated output.

Document differences in resource usage and arithmetic.

Do not assume that subtracting WriteOnly execution time from FullRAISR execution time gives the exact algorithmic arithmetic cost.

GPU execution stages, memory operations, cache behavior, and instruction scheduling may overlap.

## 12. Benchmark Extension

Use the existing headless benchmark runner.

Preserve the previous benchmark protocol:

```text
Warm-up dispatches: 100
Measured dispatches: 500
Primary resolution: 1920×1080 to 3840×2160
Queue: Compute
Timing: Dispatch-only
```

Make the configuration reproducible.

Execute at least three independent benchmark repetitions for major configurations.

Interleave workload order where practical.

Measure:

- Minimum.
- Median.
- Mean.
- Standard deviation.
- 95th percentile.
- 99th percentile.
- Output megapixels per second.

Record:

- Input format.
- Output format.
- Model fingerprint.
- Shader fingerprint.
- Dispatch dimensions.
- Queue type.
- Barrier policy.
- GPU adapter.
- Driver.
- Timestamp frequency.
- Debug-layer status.

Do not mix results obtained using different measurement boundaries.

## 13. Memory Bandwidth Analysis

Calculate logical resource transfer volumes.

For 1920×1080 input and 3840×2160 output:

| Format | Input Bytes | Output Bytes |
|---|---:|---:|
| RGBA32F | 33,177,600 | 132,710,400 |
| RGBA16F | 16,588,800 | 66,355,200 |
| RGBA8 | 8,294,400 | 33,177,600 |

Use these values as analytical indicators.

Do not describe logical texture sizes divided by measured execution time as measured physical VRAM bandwidth.

Actual memory traffic depends on:

- Texture caching.
- Memory compression.
- Repeated sampling.
- Coefficient accesses.
- Resource layout.
- Hardware architecture.

Where available, collect hardware memory throughput counters using an appropriate GPU profiling tool.

Clearly distinguish measured counters from calculated logical bandwidth.

## 14. Multiple Shader Specializations

The Phase 4 report indicates that the current runtime supports only one specialization per shader directory.

Extend the runtime and benchmark runner to select compatible shader specializations for multiple model configurations.

Support at least:

| Configuration | Shared Hashes | Filters |
|---|---:|---:|
| 8×3×2 | 48 | 192 |
| 12×3×2 | 72 | 288 |
| 24×3×3 | 216 | 864 |

Reuse existing Phase 3 compiled shaders and model exports where available.

Do not invent trained coefficients for missing models.

If a model is unavailable, record the corresponding validation as blocked.

### 14.1 Pipeline Cache

Use a cache key that includes all shader-affecting parameters:

- Filter dimensions.
- Feature window.
- Hash dimensions.
- Feature definitions.
- Embedded thresholds.
- Embedded Gaussian weights.
- Thread group dimensions.
- Compiler settings.
- Shader source fingerprint.

Model coefficients may share a pipeline only when the complete specialization contract is compatible.

### 14.2 Benchmark Integration

Allow one benchmark suite to select multiple model and shader combinations.

Do not require manually replacing files between workloads.

Preserve rejection of incompatible model and shader configurations.

Add regression tests for threshold and specialization mismatches.

## 15. Alternative Model GPU Validation

The 72-hash and 216-hash configurations were previously compile-tested but not GPU-tested.

Execute available corresponding models on hardware.

For each configuration:

- Validate resource binding.
- Validate coefficient layout.
- Execute fixed-hash tests.
- Execute feature hashing tests.
- Execute complete inference.
- Compare with the corresponding CPU reference.
- Record numerical differences.
- Measure GPU performance.

Do not reuse the preferred 48-hash model's golden outputs for another trained model.

Generate model-specific fixtures where required.

## 16. Hash Occupancy Diagnostics

Reuse the existing Phase 3 diagnostic shader.

Read back the LR hash map and calculate:

- Per-hash pixel count.
- Active hash count.
- Hash distribution.
- Angle distribution.
- Strength distribution.
- Coherence distribution.

Export CSV and JSON statistics.

Associate the results with:

- Input image identifier.
- Model fingerprint.
- Input texture format.
- Shader fingerprint.

Keep diagnostic execution outside normal benchmark timing.

Do not introduce histogram atomics into the normal reference shader.

A GUI visualization is not required.

## 17. GPU Debugging Support

Add meaningful Direct3D 12 resource names.

Examples:

```text
RAISR.Input.LR
RAISR.Output.HR
RAISR.Model.Weights
RAISR.Debug.Hash

Benchmark.WriteOnly
Benchmark.ReadAndReplicate
Benchmark.FixedHash
Benchmark.FullRAISR
```

Add meaningful GPU event markers where supported.

Keep graphics debugging dependencies optional.

If RenderDoc or PIX is available, capture a representative headless workload and verify:

- Correct compute pipeline.
- Correct model coefficient buffer.
- Correct texture formats.
- Correct resource dimensions.
- Correct dispatch dimensions.
- Correct output contents.

Record the actual capture result.

Do not make RenderDoc installation a mandatory runtime requirement.

## 18. Deferred Interactive Application Work

The following original Phase 4 requirements may be deferred:

- Win32 window and swap chain.
- Dear ImGui integration.
- Interactive pan and zoom.
- Split comparison viewer.
- Interactive pixel inspection.
- Interactive filter visualization.
- Interactive feature visualization.
- Continuous reconstruction display.
- Shader hot reload.
- Rolling interactive GPU profiler.
- GUI screenshots.

Keep these items explicitly listed as unfinished Phase 4 work.

Do not mark them complete.

The decision to proceed using the headless application must be documented as a project scope adjustment.

## 19. Automated Tests

Preserve all existing tests.

Add tests covering:

- Texture format capability validation.
- Independent input and output format selection.
- FP16 input quantization.
- UNORM input quantization.
- Output storage conversion.
- Format-specific readback.
- Model metadata consistency.
- DC response diagnostics.
- Multiple shader specializations.
- Pipeline cache compatibility.
- Alternative model inference.
- Hash occupancy statistics.
- Benchmark configuration parsing.
- Invalid format rejection.
- Numerical acceptance reporting.

Do not count skipped hardware tests as passing GPU validation.

## 20. Output Artifacts

Generate:

```text
outputs/phase4_5/
├── format_validation/
│   ├── numerical_results.csv
│   ├── hash_agreement.csv
│   └── quality_metrics.csv
├── bandwidth/
│   ├── diagnostic_timings.csv
│   ├── logical_traffic.csv
│   └── profiling_counters.json
├── model_validation/
│   ├── hash_48/
│   ├── hash_72/
│   └── hash_216/
├── occupancy/
├── benchmarks/
├── captures/
└── report.md
```

Produce profiling counter artifacts only when actual counters are available.

Do not fabricate missing measurements.

## 21. Phase 5 Benchmark Format Selection

Select a primary performance evaluation format for Phase 5 using actual measurements.

Retain RGBA32F as the numerical reference.

Evaluate RGBA16F as the preferred practical GPU benchmark format.

Use RGBA8 as an additional SDR performance and quality comparison.

The selected primary format must:

- Be supported by the target GPU.
- Have a documented numerical conversion contract.
- Produce acceptable reconstruction quality.
- Provide meaningful performance discrimination between candidate shaders.

Do not automatically select RGBA16F solely because its logical storage size is smaller.

If execution remains bandwidth-limited, document this finding and retain supplementary diagnostic benchmarks.

## 22. Documentation

Create:

```text
docs/phase4_5_report.md
docs/phase5_benchmark_contract.md
```

The Phase 4.5 report must include:

1. Initial repository status.
2. Metadata corrections.
3. Supported resource formats.
4. Format-specific numerical validation.
5. Bandwidth diagnostic results.
6. Actual GPU benchmark results.
7. Analysis of the bandwidth-limitation hypothesis.
8. Alternative model validation.
9. Hash occupancy results.
10. Graphics capture results, if executed.
11. Automated test results.
12. Deferred Phase 4 functionality.
13. Natural-image validation status.
14. Recommended Phase 5 benchmark configuration.
15. Remaining blockers.

The Phase 5 benchmark contract must freeze:

- Primary GPU.
- Primary resource formats.
- Historical reference format.
- Input workloads.
- Resolution.
- Queue type.
- Thread group configuration.
- Timing boundaries.
- Barrier policy.
- Warm-up policy.
- Statistical reporting.
- Numerical acceptance criteria.

## 23. Acceptance Criteria

- [ ] Existing Phase 0 through Phase 4 tests remain operational.
- [ ] RGBA16F resource support is implemented and validated.
- [ ] RGBA8 resource support is implemented where supported.
- [ ] Input and output formats can be selected independently.
- [ ] Format-specific numerical validation passes.
- [ ] Metadata output range inconsistency is resolved.
- [ ] DC response diagnostics are available.
- [ ] Numerical acceptance criteria are frozen before evaluation.
- [ ] Bandwidth diagnostic shaders are operational.
- [ ] Historical RGBA32F benchmark results can be reproduced.
- [ ] Lower-bandwidth resource formats are benchmarked.
- [ ] Multiple model specializations can be selected.
- [ ] Available 48-, 72-, and 216-hash models are GPU-validated.
- [ ] Hash occupancy statistics can be exported.
- [ ] GPU resource names and event markers are available.
- [ ] A reproducible Phase 5 benchmark contract is established.
- [ ] The Phase 4.5 report is completed.
- [ ] Deferred interactive Phase 4 requirements remain explicitly documented.

## 24. Completion Policy

Phase 4.5 is complete when the project has a numerically validated and reproducible GPU benchmark environment suitable for meaningful filter support and hash configuration comparisons.

The interactive application may remain incomplete.

Production quality approval remains blocked until suitable independent natural-image validation is completed.

Do not begin Phase 5 performance optimization using the existing RGBA32F measurements alone.

Preserve the Phase 3 FP32 reference and use the newly established benchmark contract for subsequent optimization experiments.
