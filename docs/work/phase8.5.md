# Phase 8.5 — GPU Bottleneck Investigation and End-to-End Optimization Validation

## 1. Objective

Consolidate and validate the GPU optimizations implemented during Phases 4.5 through 8.

Phase 8 demonstrated that algebraic hash classification can eliminate transcendental operations, square roots, and division from the adaptive hash stage.

However, no measurable GPU speedup was observed on the available RTX 4060 Ti benchmark.

This phase must determine the actual GPU bottleneck and establish validated performance baselines for the real trained models before proceeding to Phase 9 artifact suppression.

This is primarily an execution, integration, profiling, and measurement task.

Do not expand the algorithmic optimization scope unnecessarily.

## 2. Existing Evidence

Review:

- `docs/phase4_5_report.md`
- `docs/phase5_report.md`
- `docs/phase5_benchmark_contract.md`
- `docs/phase6_report.md`
- `docs/phase7_report.md`
- `docs/phase8_report.md`
- `docs/phase9_recommendation.md`

Phase 8 reported:

- 48 of 48 shader variants compiled.
- 123 Phase 7 and Phase 8 unit tests passed.
- H4 eliminates atan, sqrt, and fdiv operations from the inspected DXIL.
- H2 and H3 are hash-identical to H0 on the evaluated images.
- H1 and H4 differ from H0 at eight of 29,485 LR pixels.
- All observed classification deviations were explained.
- GPU execution time remains approximately 0.655–0.657 ms.
- Measured speedup remains approximately 0.997–1.002.
- Hardware evaluation used a J0-shaped stand-in rather than the frozen trained models.
- RGBA16F and RGBA8 performance experiments were not executed.
- Sparse model runtime execution remains incomplete.

Do not reinterpret the stand-in measurements as trained-model measurements.

## 3. Recover the Frozen Models

Recover the original trained model packages:

| Model | Kernel | Taps | Hash Configuration |
|---|---|---:|---|
| J0 | S25 | 25 | 8×3×2 |
| J3 | D13 | 13 | 8×3×2 |
| J7 | D13 | 13 | 8×1×1 |
| J9 | D13 | 13 | 1×1×1 |
| J10 | S9 | 9 | 1×1×1 |

Recover:

- Original FP32 coefficients.
- Model metadata.
- Explicit tap offsets.
- Exact feature thresholds.
- Training provenance.
- Existing packed FP16 representations.
- Existing CPU evaluation results.

Use actual effective model thresholds rather than guessed values.

Generate stable SHA-256 identities.

Do not retrain models merely to replace missing files without explicitly identifying the resulting models as new models.

If original artifacts cannot be recovered, report the blocker.

## 4. Complete Sparse Model Runtime Integration

Implement the missing GPU runtime support for D13 and S9 models.

The runtime must consume:

- Explicit signed tap offsets.
- Actual active tap counts.
- Model-specific hash dimensions.
- Model-specific feature thresholds.
- Correct coefficient element stride.
- Correct phase-interleaved coefficient layout.

Preserve:

```text
weights[hash][active_tap][phase]
```

Execute only the active filtering taps.

Do not expand sparse runtime coefficient buffers into dense 5×5 representations.

Validate:

- J0 dense filtering.
- J3 sparse adaptive filtering.
- J7 sparse angle-only filtering.
- J9 sparse non-adaptive filtering.
- J10 non-adaptive 3×3 filtering.

Execute actual fixed-hash and complete reconstruction tests.

Successful shader compilation alone is insufficient.

## 5. Establish a Frozen Benchmark Contract

Use a common benchmark environment for the primary comparison.

Record:

- GPU adapter.
- Driver.
- Source revision.
- Shader compiler version.
- Compiler options.
- Model SHA-256.
- Shader SHA-256.
- Coefficient representation.
- Resource formats.
- Thread group dimensions.
- Queue type.
- Dispatch dimensions.
- Timing boundaries.
- Resource states.
- Barrier policy.
- Resource reuse policy.

Primary resolution:

```text
LR input: 1920 × 1080
HR output: 3840 × 2160
Scale: 2×
```

Preserve the established one-LR-pixel-per-thread execution mapping.

For an 8×8 thread group:

```text
Dispatch: 240 × 135 × 1
```

Keep dispatch-only timing separate from complete GPU workload timing.

## 6. Complete Resource Format Experiments

Execute the Phase 4.5 resource-format matrix.

At minimum:

| ID | Input Format | Output Format |
|---|---|---|
| F0 | RGBA32F | RGBA32F |
| F1 | RGBA32F | RGBA16F |
| F2 | RGBA32F | RGBA8 |
| F3 | RGBA16F | RGBA32F |
| F4 | RGBA16F | RGBA16F |
| F8 | RGBA8 | RGBA8 |

Evaluate remaining mixed-format combinations where supported and useful.

Initially preserve FP32 filtering arithmetic and FP32 coefficients.

Changing resource storage format must not unintentionally change feature arithmetic precision.

For input-format changes, use equivalently quantized CPU reference inputs.

For output-format changes, validate the expected storage conversion.

Output-only format changes must preserve per-pixel hash assignments.

Do not use incompatible format combinations merely to obtain lower timings.

## 7. Output Bandwidth Diagnostics

Execute independently validated diagnostic workloads:

```text
WriteOnly

ReadAndReplicate

Nearest

Bilinear

Bicubic

FixedHashRAISR

FullRAISR
```

Use identical output dimensions and compatible resource formats.

The diagnostic implementations must write the intended complete output image.

Evaluate different content patterns, including:

- Constant fields.
- Gradients.
- Smooth noise.
- White noise.
- Repeating textures.
- Mixed image content.

Constant data may behave differently from random data because of memory-system behavior.

Do not infer the exact cost of one shader stage by subtracting two unrelated diagnostic dispatch times.

## 8. Investigate the Output Bandwidth Hypothesis

The current observations suggest a possible output-store or memory-throughput limitation.

This remains an unverified hypothesis.

Evaluate whether changing output storage from RGBA32F to RGBA16F or RGBA8 materially changes:

- WriteOnly timing.
- ReadAndReplicate timing.
- Baseline interpolation timing.
- Full RAISR timing.
- Relative optimization speedup.

Report theoretical logical data volumes separately from measured hardware traffic.

Do not report logical bytes divided by dispatch time as measured VRAM bandwidth.

Classify the output bandwidth hypothesis as:

```text
SUPPORTED

PARTIALLY_SUPPORTED

NOT_SUPPORTED

INCONCLUSIVE
```

Use actual measurements and hardware profiling evidence.

## 9. Hardware Profiling

Use PIX, NVIDIA Nsight Graphics, or other suitable hardware profiling tools where available.

Investigate:

- External memory throughput.
- L2 cache behavior.
- Texture-cache behavior.
- UAV store throughput.
- Shader arithmetic utilization.
- Transcendental utilization.
- Memory dependency stalls.
- Register pressure.
- Occupancy.
- Groupshared memory usage.
- Synchronization stalls.
- Branch divergence.
- Active wave utilization.

Do not require every counter to be available.

Record unavailable counters explicitly.

Keep profiling runs separate from ordinary benchmark timing.

Do not describe DXIL instruction counts as physical hardware utilization.

## 10. Reproduce Direct-Load References

Execute every retained model using the validated direct-load shader.

Initial baseline:

```text
Architecture: Direct load

Thread group: 8×8

Coefficient storage: FP32 structured buffer

Hash implementation: H0
```

Measure each model using:

- Historical RGBA32F configuration.
- Validated practical resource format.

Validate actual reconstruction before benchmarking.

Generate independent per-model baseline timings.

Do not use J0-shaped stand-in timings as J0 baseline results.

## 11. Complete Phase 6 Architecture Evaluation

Evaluate the existing Groupshared variants against the corresponding direct-load model.

Prioritize:

- Shared luminance.
- Shared color.
- Shared gradient products.
- Selected thread group configurations.

Use:

```text
J0
J3
J7
J9
J10
```

Do not assume that every model benefits from Groupshared memory.

Compare:

```text
8×8

16×8

8×16

16×16
```

where supported and useful.

Use matching model coefficients and resource formats.

Select the best validated architecture independently for each model.

Retaining direct load is an acceptable result.

## 12. Complete Phase 7 Coefficient Representation Evaluation

Use the selected or provisional Phase 6 architecture for controlled coefficient-layout comparisons.

Required comparisons:

| Model | Representations |
|---|---|
| J0 | FP32 structured, packed FP16 |
| J3 | FP32 structured, packed FP16 |
| J7 | FP32 structured, packed FP16, FP32 CBV |
| J9 | FP32 structured, packed FP16, FP32 CBV, embedded FP32 |
| J10 | FP32 structured, packed FP16, FP32 CBV, embedded FP32 |

Preserve FP32 filtering accumulation.

Validate coefficient decoding and reconstruction before benchmarking.

Do not force FP16 storage when it provides no practical benefit.

Preserve the existing non-adaptive shader bypass.

## 13. Reevaluate Phase 8 Hash Variants

Evaluate:

```text
J0:
    H0, H1, H2, H3, H4

J3:
    H0, H4
    Additional individual variants where useful

J7:
    H0, H5
```

Use the real trained models and effective thresholds.

Execute comparisons using RGBA32F and the selected practical resource format.

Preserve matching:

- Model coefficients.
- Coefficient representation.
- Thread group.
- Shared-memory architecture.
- Input content.
- Timing policy.

Retain H0 as the default reference.

Do not implement additional H6 or H7 variants unless new evidence establishes a need.

## 14. Complete Threshold-Aware Tensor Validation

Extend the randomized CPU tensor generator beyond angle boundaries.

Generate cases around:

- Strength thresholds.
- Coherence thresholds.
- Flat epsilon.
- Tensor-snap boundaries.
- Rank-one tensors.
- Nearly isotropic tensors.
- Nearly invalid numerical tensors.

Execute the extended validation scale:

```text
10,000,000 tensors
```

Use deterministic seeds and chunked execution.

Report:

- Exact agreement count.
- Explained boundary mismatch count.
- Unexplained mismatch count.
- Invalid hash count.
- Numerical range violations.

Preserve the existing derived numerical error bounds.

Do not modify thresholds to eliminate discrepancies.

## 15. Cumulative Optimization Evaluation

Establish a staged comparison for each adaptive model.

Example:

```text
C0:
    Direct load
    FP32 coefficients
    H0

C1:
    Selected Phase 6 architecture
    FP32 coefficients
    H0

C2:
    Selected Phase 6 architecture
    Selected Phase 7 coefficient representation
    H0

C3:
    Selected Phase 6 architecture
    Selected Phase 7 coefficient representation
    Selected Phase 8 hash
```

Evaluate the complete pipeline.

Use the same resource formats throughout a comparison series.

Report individual stage speedups and cumulative speedup.

Do not combine unmatched historical measurements to calculate cumulative performance improvements.

If optimization interactions justify it, evaluate a small number of additional combinations.

Do not perform an uncontrolled full Cartesian search.

## 16. Cross-GPU Evaluation

Evaluate the RTX 4060 Ti and the available Intel UHD 770 where supported.

Use each GPU's actual capability profile.

Do not force unsupported native FP16 storage or shader features.

Measure:

- Direct-load baseline.
- Practical resource-format performance.
- Selected shared-memory architecture.
- Selected coefficient representation.
- H0 versus H4.
- J7 H0 versus H5.
- Non-adaptive reference models.

Maintain independent benchmark series per GPU.

Do not assume the same implementation is optimal on discrete and integrated GPUs.

If an adapter cannot execute a configuration, record the actual capability or execution blocker.

## 17. Benchmark Repetitions

Use:

```text
Warm-up dispatches:       100
Measured dispatches:      500
Independent repetitions:    5
```

unless the frozen benchmark contract requires stricter settings.

Interleave variants and workload order.

Record:

- Minimum.
- Median.
- Mean.
- Maximum.
- Standard deviation.
- p95.
- p99.
- Independent-run spread.
- Relative speedup.

Do not classify differences smaller than measurement uncertainty as established speedups.

## 18. Numerical Regression Validation

Before ranking performance, verify:

- Correct model loading.
- Coefficient decoding.
- Sparse tap indexing.
- Hash index ranges.
- Fixed-hash reconstruction.
- Complete adaptive reconstruction.
- Per-pixel hash agreement.
- Raw luminance.
- Final RGB.
- Constant-input response.
- Image boundaries.
- Partial thread groups.
- Odd input dimensions.

Use actual model-specific CPU references.

Record all explained and unexplained discrepancies.

Do not rank configurations that fail the frozen numerical acceptance criteria.

## 19. Execute the Complete Regression Suite

Execute the complete available Python regression suite.

Execute available C++ tests and shader compilation tests.

Example:

```powershell
uv run pytest -ra

cmake --build build --config Release

ctest --test-dir build -C Release --output-on-failure
```

Adapt commands to the actual repository.

Record passed, failed, skipped, and blocked tests independently.

Resolve actual regressions.

Do not permanently exclude failing tests solely to produce a successful report.

## 20. Workstation Execution Package

Provide a consolidated execution entry point:

```powershell
.\scripts\Run-Phase8_5GpuValidation.ps1
```

Reuse the existing Phase 5 through Phase 8 scripts and runtime infrastructure.

Support:

- Explicit model directory.
- Explicit threshold path where required.
- Adapter selection.
- Benchmark configuration.
- Output directory.
- Validation-only execution.
- Benchmark execution.

Required execution order:

1. Verify model files and identities.
2. Verify effective thresholds.
3. Verify runtime support.
4. Build the runtime and shaders.
5. Execute numerical validation.
6. Execute format diagnostics.
7. Execute direct-load benchmarks.
8. Execute selected optimization comparisons.
9. Aggregate actual results.

Do not require model retraining.

Do not generate placeholder hardware measurements.

## 21. Required Artifacts

Generate actual execution results under:

```text
outputs/phase8_5/
├── audit/
│   └── readiness.json
├── models/
│   └── verified_manifest.json
├── numerical_validation/
│   ├── sparse_model_results.csv
│   ├── hash_agreement.csv
│   └── reconstruction_errors.csv
├── formats/
│   ├── format_validation.csv
│   └── format_timings.csv
├── diagnostics/
│   └── workload_timings.csv
├── profiling/
│   └── bottleneck_analysis.json
├── phase6_comparison/
│   └── architecture_timings.csv
├── phase7_comparison/
│   └── coefficient_layout_timings.csv
├── phase8_comparison/
│   └── hash_variant_timings.csv
├── tensor_validation/
│   └── extended_results.json
├── cumulative/
│   └── optimization_timings.csv
├── cross_gpu/
│   └── adapter_comparison.csv
└── final/
    ├── selected_configurations.json
    ├── bottleneck_summary.json
    └── phase9_baselines.json
```

Generate result files only from actual execution.

Missing results must be identified explicitly.

## 22. Final Configuration Selection

Select an independently validated configuration for each model and hardware environment.

Record:

- Model SHA-256.
- Shader SHA-256.
- Filter support.
- Feature configuration.
- Resource formats.
- Thread group dimensions.
- Shared-memory architecture.
- Coefficient representation.
- Hash implementation.
- Numerical validation status.
- Median GPU execution time.
- p95 execution time.
- Timing uncertainty.
- Measured speedup.
- Remaining limitations.

Do not force every optimization to be enabled.

A valid configuration may use:

- Direct load.
- FP32 coefficients.
- H0 reference hashing.

Select according to measured evidence.

## 23. Documentation

Create:

```text
docs/phase8_5_report.md
docs/gpu_bottleneck_analysis.md
```

Update:

```text
docs/phase9_recommendation.md
```

The report must include:

- Frozen model recovery status.
- Sparse loader validation.
- Complete regression test results.
- Resource-format experiments.
- Output bandwidth diagnostics.
- Hardware profiling results.
- Phase 6 architecture comparisons.
- Phase 7 coefficient comparisons.
- Phase 8 hash comparisons.
- Cumulative performance results.
- Cross-GPU results.
- Selected configurations.
- Unresolved blockers.

Distinguish theoretical data volumes, compiler statistics, actual hardware measurements, and inferred bottlenecks.

## 24. Acceptance Criteria

- [ ] Actual frozen model packages are available and verified.
- [ ] Effective feature thresholds are available.
- [ ] D13 and S9 models execute on the GPU.
- [ ] Model-specific numerical validation is complete.
- [ ] RGBA32F, RGBA16F, and RGBA8 experiments are executed where supported.
- [ ] Output bandwidth diagnostics are executed.
- [ ] Actual GPU bottlenecks are investigated.
- [ ] Phase 6 architecture comparisons are executed.
- [ ] Phase 7 coefficient-layout comparisons are executed.
- [ ] Phase 8 hash comparisons are executed.
- [ ] Extended threshold-aware tensor validation is executed.
- [ ] Cumulative optimization results are measured.
- [ ] Available secondary GPU hardware is evaluated.
- [ ] Complete available regression tests are executed.
- [ ] Validated baseline configurations are selected for Phase 9.
- [ ] Remaining limitations are explicitly documented.

## 25. Completion Policy

Distinguish:

```text
MODEL_RECOVERY_COMPLETE

SPARSE_RUNTIME_VALIDATED

FORMAT_EVALUATION_COMPLETE

GPU_BOTTLENECK_INVESTIGATION_COMPLETE

CUMULATIVE_OPTIMIZATION_VALIDATED

PHASE9_BASELINE_READY

PRODUCTION_APPROVAL_BLOCKED
```

Do not declare the GPU bottleneck identified if profiling and diagnostic evidence remain inconclusive.

Do not declare production approval based solely on synthetic workloads.

Natural-image and rendered-image quality requirements remain applicable.

## 26. Final Directive

Prioritize execution over further algorithmic development.

The project already contains substantial optimization infrastructure from Phases 5 through 8.

The immediate requirement is to determine which optimizations actually reduce complete GPU execution time under practical resource formats.

Preserve the mathematically validated fast hash implementations, but do not enable them by default without supporting performance and numerical evidence.

Do not implement Phase 9 artifact suppression until the corresponding spatial reconstruction baseline has been established, or remaining blockers have been explicitly reviewed.

Phase 8.5 is successful when the project has a reproducible, numerically validated, hardware-measured understanding of its actual reconstruction performance and remaining GPU bottlenecks.
