# Phase 9 — Artifact Suppression and Quality–Performance Optimization

## 1. Objective

Improve the visual robustness and practical rendering quality of the RAISR implementation while preserving its low GPU execution cost.

Phase 8.5 established a validated runtime baseline, completed frozen-model GPU validation, and identified the dominant GPU bottleneck on the primary development GPU.

Phase 9 shall focus on:

- Identifying and quantifying RAISR-specific reconstruction artifacts.
- Developing lightweight artifact suppression techniques.
- Preserving legitimate high-frequency image details.
- Evaluating intermediate and output texture formats.
- Establishing the quality–performance Pareto frontier.
- Selecting validated runtime configurations suitable for real-time rendering.

The objective is not to maximize image-quality metrics at any computational cost.

The objective is to produce a robust, practical, and efficient RAISR implementation suitable for integration into real-time rendering pipelines.

Prefer simple, reproducible solutions over complex heuristics with marginal benefits.

---

## 2. Starting Point

### 2.1 Required baseline

Use the validated Phase 8.5 baseline manifest:

```text
outputs/phase8_5/final/phase9_baselines.json
```

Use the following documents as references:

```text
docs/phase8_5_report.md
docs/gpu_bottleneck_analysis.md
docs/phase9_recommendation.md
```

Verify the model fingerprints, shader configuration, DXIL SHA-256 hashes, coefficient files, effective thresholds, and numerical acceptance criteria before starting experiments.

Do not regenerate, retrain, or modify the frozen model coefficients.

### 2.2 Frozen candidate models

| Model | Kernel support | Hash configuration | Active taps |
|---|---|---|---:|
| J0 | S25 dense | 8×3×2 | 25 |
| J3 | D13 sparse | 8×3×2 | 13 |
| J7 | D13 sparse | 8×1×1 | 13 |
| J9 | D13 sparse | 1×1×1 | 13 |
| J10 | S9 dense | 1×1×1 | 9 |

All five models shall remain available throughout Phase 9.

Do not assume that J0 is the best production model merely because it has the largest kernel or the highest number of hash buckets.

Do not assume that J10 is the best production model merely because it has the lowest computational complexity.

### 2.3 Frozen runtime configuration

| Component | Configuration |
|---|---|
| Shader architecture | G0 direct-load |
| Coefficient storage | FP32 structured buffer |
| Hash classifier | H0 |
| Thread group size | 8×8 |
| Reference input format | RGBA32F |
| Reference output format | RGBA32F |
| Non-adaptive bypass | Enabled for J9 and J10 |
| FixedHashRAISR | Diagnostic use only |

Preserve an unmodified reference execution path.

All Phase 9 modifications must be independently selectable and must not change the behavior of the frozen reference configuration.

---

## 3. Findings and Constraints from Phase 8.5

The following findings must guide Phase 9.

### 3.1 GPU memory bandwidth

On the RTX 4060 Ti, the RGBA32F RAISR workload is primarily constrained by DRAM traffic.

Measured observations include:

- Approximately 131 MB of DRAM writes per 4K output.
- Approximately 35 MB of DRAM reads.
- Approximately 88–91% VRAM throughput.
- Approximately 19% SM throughput for full RAISR.
- Nearly identical RGBA32F execution times for all five frozen models.

The previous arithmetic optimizations did not produce reproducible improvements under these conditions.

Do not repeat the complete Phase 6, Phase 7, or Phase 8 optimization searches.

### 3.2 Smaller output formats

RGBA16F and RGBA8 reduce the logical output data volume and improve measured performance.

However, production suitability has not been established.

RGBA8 is not conclusively ALU-limited. Occupancy and latency limitations remain hypotheses.

Do not treat the selection of a smaller texture format as a purely performance-related decision.

### 3.3 Integrated GPU behavior

The Intel UHD 770 exhibits substantially different scaling characteristics.

Kernel size, tap count, and classifier cost are visible in its measured execution times.

Preserve lightweight model candidates and the non-adaptive execution path.

Do not extrapolate discrete GPU conclusions to integrated GPUs.

### 3.4 Floating-point classification differences

Phase 8.5 demonstrated that CPU and GPU hash classifications may differ at threshold-adjacent or degenerate tensors.

Reuse the existing threshold-aware validation policy.

Do not require bit-identical hash classifications across GPU vendors, shader variants, or floating-point contraction behaviors.

Unexplained classification differences remain failures.

### 3.5 Development environment

The project is developed on two separate workstations.

Available GPU devices may differ between execution sessions.

Known devices include:

- NVIDIA GeForce RTX 4060 Ti.
- NVIDIA GeForce RTX 4070 Ti SUPER.
- Intel UHD Graphics 770.

Do not assume that every device is available on the current workstation.

The absence of a GPU belonging to another workstation is not, by itself, a blocker for Phase 9.

---

## 4. Scope and Non-Goals

### 4.1 In scope

- Reconstruction artifact analysis.
- Lightweight spatial artifact suppression.
- Local range constraints.
- Adaptive blending with a stable interpolation reference.
- Detail-preserving reconstruction.
- Output format evaluation.
- Intermediate texture format evaluation.
- Numerical validation.
- Image-quality evaluation.
- GPU performance measurement.
- Quality–performance Pareto analysis.
- Runtime integration and configuration.

### 4.2 Out of scope

- Retraining the frozen RAISR models.
- Searching for new filter coefficients.
- Redesigning the Phase 5 model search.
- Repeating the complete Phase 6–8 optimization process.
- Neural-network-based post-processing.
- Temporal super-resolution.
- Motion-vector-dependent reconstruction.
- Multi-frame accumulation.
- Mandatory engine-specific integration.
- Mandatory acquisition of new external datasets.

Do not expand Phase 9 into a general-purpose image restoration research project.

---

## 5. Stage 9.1 — Baseline Reproduction

Before implementing artifact suppression, reproduce the Phase 8.5 baseline.

### 5.1 Runtime validation

Verify that:

- All five frozen models can be loaded.
- Model-specific shaders are selected correctly.
- Specification fingerprints match.
- Shader artifact hashes match.
- Effective thresholds are unchanged.
- The expected input and output dimensions are produced.
- The reference path reproduces the existing numerical acceptance results.

Do not bypass shader compatibility validation.

### 5.2 Baseline measurements

Collect or reuse validated baseline results for:

- Reconstruction quality.
- GPU execution time.
- Artifact-specific measurements.
- Output texture formats.
- Model-specific characteristics.

Previously collected results may be reused only when their configuration, model fingerprints, shader hashes, and measurement conditions are compatible.

### 5.3 Deliverables

```text
outputs/phase9/baseline/
    baseline_manifest.json
    baseline_validation.json
    baseline_quality.csv
    baseline_timings.csv
```

The baseline must be reproducible independently of all Phase 9 experimental features.

---

## 6. Stage 9.2 — Artifact Taxonomy and Evaluation Infrastructure

Implement an evaluation framework that identifies and measures undesirable reconstruction behavior.

Do not rely exclusively on PSNR or SSIM.

### 6.1 Artifact categories

Investigate the following categories:

| ID | Artifact |
|---|---|
| A0 | Ringing near high-contrast edges |
| A1 | Overshoot above the expected local range |
| A2 | Undershoot below the expected local range |
| A3 | Halo formation |
| A4 | Noise amplification |
| A5 | Staircase artifacts and directional aliasing |
| A6 | Checkerboard or polyphase discontinuities |
| A7 | Color shifts and chromatic inconsistencies |
| A8 | Boundary artifacts |
| A9 | Detail loss caused by excessive suppression |
| A10 | Banding and format-induced quantization artifacts |

Determine which categories are actually present in the frozen models.

Do not assume that every listed artifact requires a dedicated suppression mechanism.

### 6.2 Synthetic test content

Generate deterministic synthetic evaluation images covering:

- Constant fields.
- Linear ramps.
- Smooth gradients.
- Step edges.
- Subpixel-shifted edges.
- Slanted edges.
- Thin horizontal, vertical, and diagonal lines.
- Single-pixel impulses.
- Checkerboards.
- Sinusoidal gratings.
- Zone plates.
- Smooth noise.
- White noise.
- High-contrast text-like patterns.
- Low-contrast textures.
- Saturated color boundaries.
- Near-black gradients.
- Values outside the normalized [0, 1] range.

Include multiple edge orientations, contrasts, spatial frequencies, and subpixel phases.

Use fixed seeds for randomized content.

Where appropriate, generate an analytic high-resolution reference and derive the low-resolution input using a documented degradation process.

### 6.3 Natural image evaluation

Reuse the existing legally usable project evaluation images.

Where available, use paired high-resolution and low-resolution images generated through the established degradation pipeline.

Include rendering-oriented content when available:

- Fine geometry.
- Foliage-like structures.
- Repetitive surface patterns.
- High-frequency textures.
- Thin object silhouettes.
- High-contrast object boundaries.
- Smooth shading gradients.

Do not introduce a mandatory dependency on datasets restricted to academic or non-commercial use.

Record dataset provenance, applicable licensing information, and image hashes.

Keep parameter-development images separate from held-out evaluation images.

If the available natural-image dataset is insufficient, report the limitation and complete all synthetic and existing-data experiments first.

### 6.4 Quality metrics

Implement or reuse:

- PSNR.
- SSIM.
- MAE.
- RMSE.
- Maximum absolute error.
- Error percentiles.
- Gradient magnitude error.
- Edge-region reconstruction error.
- Flat-region noise amplification.
- Overshoot magnitude and frequency.
- Undershoot magnitude and frequency.
- Ringing energy near known synthetic edges.
- Polyphase residual differences.
- Boundary-region error.
- Clipped pixel counts.
- Quantization error statistics.

Define artifact-specific metrics mathematically and document their intended interpretation.

A local-range violation is a diagnostic signal, not automatically an image-quality failure. Legitimate high-frequency reconstruction can exceed a local input range.

For paired reference images, distinguish desirable detail recovery from erroneous overshoot.

### 6.5 Visual inspection

Generate:

- Reference images.
- Bilinear results.
- Bicubic results.
- Unmodified RAISR results.
- Artifact-suppressed RAISR results.
- Absolute error images.
- Magnified region-of-interest comparisons.
- Edge intensity profiles.
- Artifact distribution plots.

Use consistent display transforms and visualization ranges.

Preserve the original numerical output separately from visualization images.

Do not silently clamp images before numerical evaluation.

### 6.6 Deliverables

```text
outputs/phase9/artifact_analysis/
    artifact_definitions.json
    synthetic_manifest.json
    dataset_manifest.json
    artifact_metrics.csv
    model_artifact_summary.json
    visual_comparisons/
    edge_profiles/
```

---

## 7. Stage 9.3 — Artifact Suppression Candidates

Implement a small set of lightweight suppression candidates.

Every candidate must have:

- A documented mathematical definition.
- A CPU reference implementation.
- An HLSL implementation.
- Independently configurable parameters.
- Unit tests.
- Numerical GPU validation.
- An explicit identity or disabled mode.

The following candidates define the initial experiment family.

The precise mathematical implementation may be refined using the Stage 9.2 findings.

### 7.1 P0 — Unmodified reconstruction

P0 is the frozen Phase 8.5 RAISR implementation.

It is the control configuration for all experiments.

Do not modify its numerical behavior.

### 7.2 P1 — Hard local-range constraint

Constrain the reconstructed value using the minimum and maximum of a defined low-resolution neighborhood.

Conceptually:

```text
result = clamp(reconstructed, local_min, local_max)
```

Investigate small neighborhoods such as:

- The relevant 2×2 interpolation footprint.
- A 3×3 neighborhood.
- Existing samples in the reconstruction support.

Prefer reusing already loaded samples.

Evaluate:

- Overshoot reduction.
- Undershoot reduction.
- Ringing reduction.
- Peak intensity loss.
- Fine-detail loss.
- Color consistency.
- Additional sample and instruction cost.

Treat P1 as a simple reference suppression method.

Do not assume that a strict local-range constraint preserves all legitimate reconstructed details.

### 7.3 P2 — Relaxed local-range constraint

Extend the valid local range using a configurable margin.

Conceptually:

```text
local_range = local_max - local_min
margin = relative_margin * local_range + absolute_margin

lower_bound = local_min - margin
upper_bound = local_max + margin

result = clamp(reconstructed, lower_bound, upper_bound)
```

Investigate:

- Relative range margins.
- Absolute numerical margins.
- Behavior in nearly constant regions.
- Behavior near high-contrast edges.
- Behavior outside [0, 1].

The method must preserve more legitimate detail than strict clamping where possible.

Use scale-aware parameters when evaluating HDR-like input.

### 7.4 P3 — Residual limiting

Express RAISR reconstruction as a residual relative to a stable interpolation reference.

Conceptually:

```text
residual = reconstructed - reference
limited_residual = limit(residual, local_statistics)
result = reference + limited_residual
```

Use bilinear interpolation as the initial reference.

Evaluate hard and smooth residual limiting functions.

Prefer functions with:

- Low arithmetic cost.
- Predictable numerical behavior.
- Continuous transitions.
- No unnecessary transcendental operations.
- No unnecessary division.

Ensure the disabled mode exactly reproduces P0.

Investigate whether existing polyphase calculations or input samples can provide the reference without introducing redundant texture reads.

### 7.5 P4 — Adaptive reference blending

Blend RAISR reconstruction with a stable interpolation reference when reconstruction confidence is low or artifact risk is high.

Conceptually:

```text
result = lerp(reference, reconstructed, confidence)
```

Confidence may depend on inexpensive local signals, including:

- Local contrast.
- Gradient strength.
- Gradient coherence.
- Reconstruction residual magnitude.
- Local-range violations.
- Existing hash-classification information.

Reuse already computed features where available.

Do not introduce a second full structure-tensor calculation.

The non-adaptive J9 and J10 models must not acquire an expensive classifier solely for artifact suppression.

If additional features are required for non-adaptive models, measure their cost separately and retain a classifier-free suppression alternative.

### 7.6 P5 — Chroma-preserving suppression

Investigate a lightweight method that reduces reconstruction-induced color artifacts while preserving luminance detail.

Depending on the existing reconstruction pipeline, evaluate:

- Independent RGB constraints.
- Shared-channel suppression weights.
- Luminance-guided residual limiting.
- Preservation of the existing chroma reconstruction path.

First inspect the current color reconstruction semantics.

Do not introduce unnecessary color-space transformations.

Do not apply independent channel clamping if it causes unacceptable hue shifts or saturation changes.

### 7.7 Combined candidates

After evaluating the individual candidates, investigate only combinations supported by measured results.

Possible combinations include:

- Relaxed range constraints with adaptive blending.
- Residual limiting with chroma-preserving suppression.

Do not execute an unrestricted combinatorial search.

Retain only combinations that demonstrate an improvement beyond the individual techniques.

---

## 8. Stage 9.4 — CPU Reference and Parameter Evaluation

### 8.1 Reference implementation

Implement the artifact suppression functions in the existing Python reference framework.

Preserve the current reconstruction and classification references.

Support:

- All five frozen models.
- Existing boundary semantics.
- Existing polyphase ordering.
- Relevant input and output formats.
- Explicit suppression parameters.
- Disabled suppression.

Use a high-precision mathematical reference and an FP32 execution-order reference where appropriate.

### 8.2 Parameter search

Use a bounded, deterministic parameter search.

Start with a small number of meaningful parameter values.

Refine the search only around candidates demonstrating a useful trade-off.

Avoid large exhaustive parameter sweeps that increase experimental cost without providing meaningful information.

Do not tune parameters independently for each evaluation image.

Prefer:

1. A shared parameter configuration across models.
2. A small number of model-family-specific configurations, if justified.
3. Individual model configurations only when necessary.

### 8.3 Selection procedure

Separate parameter development from final evaluation.

Use development images to choose candidate parameters.

Use held-out images to evaluate the selected parameters.

Record:

- Parameter definitions.
- Search ranges.
- Evaluated configurations.
- Selection criteria.
- Rejected configurations.
- Final parameter values.

Do not change selection criteria after observing final evaluation results without explicitly documenting the change and rerunning the affected comparisons.

### 8.4 Quality trade-offs

A suppression method shall not be selected solely because it minimizes overshoot.

Evaluate the accompanying cost in:

- Edge sharpness.
- Fine texture reconstruction.
- Contrast preservation.
- PSNR and SSIM.
- Color accuracy.
- Flat-region quality.

Retain the unmodified P0 result as a valid Pareto candidate.

If no suppression method provides a defensible improvement, retain P0 and document the negative result.

---

## 9. Stage 9.5 — HLSL Runtime Implementation

### 9.1 Shader integration

Integrate the selected artifact suppression candidates into the existing RAISR shader architecture.

Prefer suppression inside the reconstruction shader, before the final output store.

The preferred execution sequence is:

```text
Input sample loading
    ↓
Hash classification or non-adaptive bypass
    ↓
RAISR reconstruction
    ↓
Artifact suppression
    ↓
Output format conversion
    ↓
Output store
```

Avoid a separate full-resolution artifact suppression pass.

A separate pass may be implemented as an experimental comparison only when justified by a demonstrated quality or implementation requirement.

### 9.2 Memory constraints

Phase 8.5 established that full-resolution output traffic is a dominant cost.

Therefore:

- Reuse existing loaded samples.
- Avoid redundant texture reads.
- Avoid additional full-resolution intermediate textures.
- Avoid additional full-resolution UAV writes.
- Avoid materializing per-pixel confidence maps unless experimentally justified.
- Avoid a separate hash-map pass in the production path.
- Do not add unnecessary synchronization or UAV barriers.

### 9.3 Shader specialization

Provide compile-time specialization for suppression modes where practical.

For example:

```text
RAISR_ARTIFACT_SUPPRESSION_MODE
```

Use a small, documented set of shader variants.

The disabled configuration must not execute suppression instructions or allocate unnecessary suppression resources.

Do not introduce runtime per-pixel branching unless supported by performance measurements.

### 9.4 Register pressure

Avoid keeping unnecessary input samples, gradients, statistics, and reconstructed values live simultaneously.

Prefer short-lived intermediate values.

Record compiler-derived register information where available.

A suppression candidate that materially increases register pressure must be investigated, particularly for 32-bit-per-pixel output formats.

Do not assume that lower instruction count implies lower register pressure or higher performance.

### 9.5 Numerical semantics

Preserve:

- Existing boundary behavior.
- Polyphase ordering.
- Sparse tap ordering.
- Hash classification semantics.
- Coefficient indexing.
- Non-adaptive bypass.
- Model compatibility checks.

Do not silently clamp all output values to [0, 1].

Format-specific saturation must be distinguished from artifact suppression.

---

## 10. Stage 9.6 — Texture Format Evaluation

Evaluate texture formats as both quality and performance variables.

### 10.1 Candidate formats

| ID | DXGI format | Bytes per pixel | Role |
|---|---|---:|---|
| T0 | R32G32B32A32_FLOAT | 16 | Frozen reference |
| T1 | R16G16B16A16_FLOAT | 8 | Floating-point production candidate |
| T2 | R10G10B10A2_UNORM | 4 | Compact normalized RGB candidate |
| T3 | R8G8B8A8_UNORM | 4 | Compact normalized baseline |

Do not replace the RGBA32F numerical reference.

### 10.2 Input and output format matrix

Evaluate the following initial combinations:

| ID | Input | Output |
|---|---|---|
| QF0 | RGBA32F | RGBA32F |
| QF1 | RGBA32F | RGBA16F |
| QF2 | RGBA16F | RGBA16F |
| QF3 | RGBA16F | RGBA32F |
| QF4 | RGBA32F | R10G10B10A2 |
| QF5 | RGBA16F | R10G10B10A2 |
| QF6 | R10G10B10A2 | R10G10B10A2 |
| QF7 | RGBA32F | RGBA8 |
| QF8 | RGBA8 | RGBA8 |

Evaluate unsupported combinations only through an explicitly documented alternative path.

Prioritize QF0, QF1, QF2, QF4, QF5, and QF7 before expanding the matrix.

These Phase 9 format IDs must not replace the existing Phase 8.5 format identifiers.

### 10.3 D3D12 format capability checks

Before enabling a format, query its actual device capabilities.

Use `CheckFeatureSupport` with `D3D12_FEATURE_FORMAT_SUPPORT`.

Verify the capabilities required by the selected execution path, including:

- Texture resource support.
- Shader access.
- Typed UAV creation.
- Typed UAV store support.
- Typed UAV load support, only where required.

Do not assume that all adapters support the same typed UAV formats.

In particular, validate direct UAV output for `DXGI_FORMAT_R10G10B10A2_UNORM` on each available adapter.

If direct typed UAV stores are unsupported:

- Record the unsupported capability.
- Keep the format disabled for the direct-store path.
- Do not silently substitute another resource format.
- Evaluate explicit packing only if it is useful and practical.
- Include any required conversion, copy, or unpacking cost in end-to-end measurements.

Do not make unsupported optional format paths a blocker for Phase 9 completion.

### 10.4 R10G10B10A2 requirements

Implement and validate the format-specific reference semantics.

Cover:

- 10-bit RGB quantization.
- 2-bit alpha quantization.
- Normalization.
- Rounding.
- Saturation.
- Values outside [0, 1].
- Near-black gradients.
- Smooth color gradients.
- High-contrast reconstruction.
- Quantization behavior after suppression.

If alpha is not used by the RAISR application, document the alpha policy explicitly.

Do not silently discard meaningful alpha information.

Compare R10G10B10A2 directly against RGBA8 and RGBA16F.

R10G10B10A2 has the same logical storage size as RGBA8, but equivalent GPU performance must be demonstrated rather than assumed.

### 10.5 HDR and color-space policy

Distinguish at least two application scenarios:

**Scenario LDR**

- Normalized input and output.
- Values expected to remain within [0, 1], except for reconstruction overshoot.
- Compact UNORM formats are valid candidates.

**Scenario HDR / extended linear range**

- Floating-point input and output.
- Values may exceed 1.0.
- Negative intermediate values may be meaningful.
- RGBA16F is a primary candidate.
- UNORM formats require an explicit encoding or range-reduction policy.

Do not apply tone mapping, gamma correction, or exposure adjustment implicitly.

Do not interpret UNORM storage as a color-space conversion.

Use the color representation already defined by the project unless an alternative is explicitly evaluated.

### 10.6 Quantization analysis

Separate the following effects:

1. Intrinsic input quantization.
2. Hash classification changes caused by input quantization.
3. Reconstruction changes.
4. Artifact suppression changes.
5. Output quantization.
6. Output saturation.

Reuse the rigorous Stage 8.5 format validation infrastructure.

Do not attribute unexplained GPU/reference differences to assumed filter gain.

Report numerical implementation correctness separately from image-quality loss.

### 10.7 Deliverables

```text
outputs/phase9/formats/
    format_capabilities.json
    format_validation.json
    format_quality.csv
    format_timings.csv
    quantization_analysis.json
    saturation_analysis.csv
    visual_comparisons/
```

---

## 11. Stage 9.7 — GPU Numerical Validation

Validate all retained artifact suppression candidates on the GPU.

### 11.1 Required coverage

Cover:

- J0.
- J3.
- J7.
- J9.
- J10.
- P0 reference mode.
- All retained suppression modes.
- Supported candidate formats.
- Synthetic artifact cases.
- Boundary cases.
- Randomized inputs.
- Threshold-adjacent inputs.
- Constant fields.
- Near-zero local ranges.
- Extended-range floating-point inputs.

### 11.2 Validation requirements

Compare GPU outputs against matching CPU references.

Validate:

- Suppression calculations.
- Disabled-mode identity.
- Local statistics.
- Residual calculations.
- Blending weights.
- Sparse reconstruction compatibility.
- Color-channel behavior.
- Output format conversion.
- Boundary semantics.

Check explicitly for:

- NaN.
- Infinity.
- Invalid confidence weights.
- Negative or invalid margin parameters.
- Uninitialized values.
- Invalid texture accesses.
- Incomplete output writes.

Reuse existing numerical tolerances where applicable.

Derive and document any new tolerance required by additional arithmetic or texture-format conversion.

Do not loosen existing tolerances merely to obtain passing results.

### 11.3 Threshold-aware validation

Continue to distinguish:

- Explained floating-point classification differences.
- Degenerate orientation cases.
- Historical reference boundary differences.
- New unexplained numerical deviations.

Report artifact suppression errors independently of hash classification differences.

Where appropriate, compare both implementations using the same fixed hash indices to isolate suppression behavior.

### 11.4 Required invariants

Verify relevant invariants, including:

- Disabled suppression reproduces the reference output.
- Confidence weights remain within the defined valid interval.
- Hard-range suppression obeys its specified bounds.
- Relaxed-range suppression obeys its expanded bounds.
- Constant-field behavior is preserved within the established DC and numerical tolerances.
- No new polyphase indexing errors are introduced.
- J9 and J10 retain their non-adaptive execution path.
- The original model coefficients and thresholds remain unchanged.

---

## 12. Stage 9.8 — Image Quality Evaluation

Evaluate the selected configurations using the established image-quality infrastructure.

### 12.1 Comparison baselines

Include:

- Bilinear interpolation.
- Bicubic interpolation.
- Frozen RAISR J0.
- Frozen RAISR J3.
- Frozen RAISR J7.
- Frozen RAISR J9.
- Frozen RAISR J10.
- Artifact-suppressed variants.
- Supported output format variants.

Use identical source images and degradation procedures.

### 12.2 Quality reporting

Report results separately for:

- Synthetic content.
- Natural images.
- Edge-heavy content.
- Fine-detail content.
- Smooth gradients.
- Noise-sensitive content.
- LDR content.
- Extended-range content, where an appropriate reference exists.

Do not pool incompatible image domains into a single quality score without reporting the individual results.

### 12.3 Candidate acceptance

Define quantitative acceptance criteria before final held-out evaluation.

The criteria must account for:

- Artifact reduction.
- Reconstruction fidelity.
- Detail preservation.
- Color preservation.
- Numerical correctness.
- Output format compatibility.
- Performance overhead.

If no existing quality budget is available, establish a provisional experimental budget using baseline measurements and development images.

Document that budget as an engineering assumption rather than a previously approved production requirement.

A candidate must demonstrate a defensible improvement over P0 to be selected.

Do not manufacture a positive conclusion when the results do not support one.

### 12.4 Robustness analysis

Identify:

- Worst-case images.
- Worst-case artifact categories.
- Models that respond poorly to suppression.
- Content that becomes excessively blurred.
- Content affected by quantization.
- Content affected by saturation.
- Cases where compact formats are unsuitable.

Include representative failure cases in the final report.

---

## 13. Stage 9.9 — GPU Performance Evaluation

### 13.1 Measurement principles

Use the validated Phase 8.5 benchmark infrastructure.

Primary measurements shall use GPU timestamps.

Separate:

- Dispatch-only execution time.
- Resource preparation.
- Additional format conversion.
- Additional compute passes.
- Additional synchronization.
- End-to-end GPU processing time.

Profiling instrumentation must not contaminate normal benchmark results.

### 13.2 Resolutions

Evaluate at least:

| Low-resolution input | High-resolution output |
|---|---|
| 960×540 | 1920×1080 |
| 1280×720 | 2560×1440 |
| 1920×1080 | 3840×2160 |

Use the existing 2× upsampling implementation.

Additional resolutions are optional.

### 13.3 Workloads

Include representative content from:

- Constant fields.
- Smooth gradients.
- Smooth noise.
- White noise.
- Zone plates.
- High-contrast edges.
- Natural images.

The benchmark must expose content-dependent performance variation.

### 13.4 Measurement configuration

Use:

- Release builds.
- Disabled D3D12 debug layer for performance runs.
- Verified model-specific shader binaries.
- Sufficient warmup.
- At least 100 measured iterations for standard final measurements.
- At least three independent repetitions.
- Rotated or interleaved variant ordering.

Increase iteration and repetition counts when measurements are unstable.

Reuse the Phase 8.5 stability and significance criteria unless a documented improvement is necessary.

Do not claim a performance improvement that is smaller than measurement uncertainty.

### 13.5 Suppression overhead

For each retained candidate, report:

```text
suppression_overhead_ms =
    suppressed_time_ms - baseline_time_ms

suppression_overhead_ratio =
    suppressed_time_ms / baseline_time_ms
```

Compare against the same:

- GPU.
- Model.
- Resolution.
- Input format.
- Output format.
- Content.
- Benchmark conditions.

As an initial engineering target, prefer fused suppression methods with no more than approximately 5% measured overhead.

This is a screening target, not an existing production acceptance threshold.

Candidates exceeding it may remain on the Pareto frontier if their quality improvements justify the cost.

### 13.6 Hardware counter analysis

Collect targeted hardware counters for representative retained candidates where the relevant tools are available.

Investigate:

- DRAM reads.
- DRAM writes.
- VRAM throughput.
- L2 traffic and hit rate.
- SM throughput.
- Occupancy-related metrics.
- Register-allocation stalls.
- Shader execution and memory stalls.

Do not repeat the full Phase 8.5 profiling matrix.

Use additional captures to answer specific questions raised by Phase 9.

Distinguish counter measurements from theoretical logical texture sizes.

Do not compare PIX replay timings directly against uninstrumented benchmark timings as if they were identical measurement conditions.

---

## 14. Stage 9.10 — Targeted Occupancy Experiment

This stage is conditional.

Execute it only if a smaller output format remains a viable production candidate and measurements indicate that GPU execution is constrained by register pressure, occupancy, or latency.

### 14.1 Candidate changes

Investigate a small number of targeted changes:

- Reducing live temporary values.
- Shortening sample lifetime.
- Incremental accumulation.
- Reducing unnecessary local statistics.
- Reusing existing intermediate values.
- Simplifying suppression expressions.
- Specializing the selected suppression mode.

Avoid changing the frozen coefficient representation, hash algorithm, or reconstruction architecture unless new evidence justifies doing so.

### 14.2 Acceptance

Compare:

- Numerical output.
- Image quality.
- Shader register information.
- Occupancy-related counters.
- Register-allocation stalls.
- GPU execution time.

A reduction in register usage is not sufficient evidence of a performance improvement.

Retain the original shader when the measured improvement is not reproducible.

Do not expand this stage into another general shader architecture search.

---

## 15. Stage 9.11 — Quality–Performance Pareto Frontier

Construct a Pareto frontier using the validated experimental results.

### 15.1 Configuration dimensions

Each candidate must identify:

- Frozen model.
- Kernel support.
- Active tap count.
- Hash configuration.
- Suppression mode.
- Suppression parameters.
- Input format.
- Output format.
- Shader fingerprint.
- GPU identity.
- Numerical validation status.
- Quality metrics.
- Artifact-specific metrics.
- GPU execution time.
- End-to-end processing cost.

### 15.2 Dominance criteria

Only consider numerically valid configurations.

A configuration is dominated when another valid configuration is no worse in every selected evaluation dimension and strictly better in at least one dimension, subject to the established measurement uncertainty.

Do not combine all quality metrics into an arbitrary weighted score without documenting the weights and their rationale.

Provide separate views for relevant application domains.

Examples:

- LDR quality versus GPU execution time.
- Floating-point output quality versus GPU execution time.
- Artifact suppression strength versus detail preservation.
- Model complexity versus integrated GPU execution time.

### 15.3 Runtime profiles

Based on measured results, consider the following runtime profiles:

**Reference**

- Frozen RGBA32F configuration.
- No artifact suppression.
- Used for numerical and quality comparisons.

**Quality**

- Selected model and suppression configuration.
- Prioritizes reconstruction fidelity and artifact reduction.
- Uses a format suitable for its intended image domain.

**Balanced**

- Selected quality–performance compromise.
- Prefer a compact format when supported and validated.
- Avoid unnecessary runtime complexity.

**Performance**

- Lightweight model candidate.
- Prefer non-adaptive execution when justified.
- Prioritizes low GPU execution cost while satisfying the provisional quality requirements.

Do not force all four profiles to exist if the measured results do not justify distinct configurations.

Do not automatically assign J0 to Quality or J10 to Performance before completing the evaluation.

### 15.4 Per-device interpretation

Generate separate Pareto frontiers for each available GPU.

Do not pool incompatible device measurements.

A configuration may be Pareto-optimal on one GPU and dominated on another.

Prefer a small portable configuration set.

Introduce GPU-specific runtime choices only when supported by meaningful, reproducible differences.

---

## 16. Multi-Workstation Execution Policy

The project has two development workstations.

The benchmark and validation tooling must support execution on either workstation without assuming identical hardware or installed profiling tools.

### 16.1 Environment identification

Record:

- Workstation identifier.
- GPU adapter name.
- Vendor ID.
- Device ID.
- Adapter LUID, where useful.
- Driver version.
- Dedicated or shared memory characteristics.
- D3D12 shader model.
- Supported texture-format capabilities.
- DXC version.
- Build configuration.
- Source revision.
- Model fingerprint.
- DXIL SHA-256.
- Benchmark parameters.

Use a stable workstation identifier and a separate adapter identity.

Do not rely solely on adapter indices.

### 16.2 Result isolation

Store raw hardware results under distinct directories.

For example:

```text
outputs/phase9/hardware/
    <workstation_id>/
        <adapter_id>/
            <run_id>/
```

Do not overwrite results collected on another workstation.

Provide an aggregation tool that discovers and combines compatible result manifests without modifying the original raw measurements.

### 16.3 Cross-device validation

Execute required tests on the currently available primary GPU.

Execute secondary GPU tests when a suitable device is available.

Preserve missing-device statuses explicitly.

The following are not automatic Phase 9 blockers:

- RTX 4070 Ti SUPER is unavailable on the current workstation.
- RTX 4060 Ti is unavailable on the current workstation.
- Intel UHD 770 is unavailable.
- Nsight Graphics is installed only on the other workstation.
- A specific hardware counter is unsupported.

Complete the portable implementation and available-device experiments first.

Additional cross-workstation coverage may remain pending without blocking Phase 9 completion, unless it is necessary for a specific production claim.

---

## 17. Tooling and Automation

Integrate Phase 9 with the existing project tooling.

Prefer extending existing scripts and shared infrastructure over creating redundant implementations.

Suggested entry points:

```text
scripts/Run-Phase9Validation.ps1
scripts/Run-Phase9QualityEvaluation.ps1
scripts/Run-Phase9Benchmark.ps1
scripts/Run-Phase9.ps1
```

Suggested Python modules or tools:

```text
tools/run_phase9_pipeline.py
tools/validate_phase9_suppression.py
tools/evaluate_phase9_quality.py
tools/validate_phase9_formats.py
tools/benchmark_phase9.py
tools/build_phase9_pareto.py
tools/build_phase9_completion_manifest.py
```

The exact file organization may follow the existing repository conventions.

### 17.1 Execution modes

Provide independently executable stages for:

- Baseline reproduction.
- Artifact analysis.
- CPU candidate evaluation.
- Shader compilation.
- GPU numerical validation.
- Format validation.
- Image-quality evaluation.
- Performance benchmarking.
- Targeted profiling.
- Pareto analysis.
- Regression testing.
- Final report generation.

Support resumable execution.

Reuse completed results only when their input manifests, source revision, model configuration, shader artifacts, and experiment parameters remain compatible.

### 17.2 Validation-only mode

Provide a reduced validation mode suitable for development and regression testing.

It must not be presented as a substitute for the full quality and performance evaluation.

### 17.3 Failure behavior

Scripts must:

- Check prerequisites.
- Validate input paths.
- Preserve command lines.
- Preserve stdout and stderr.
- Record exit codes.
- Detect incomplete outputs.
- Return failure on genuine validation failures.
- Clearly distinguish unsupported, skipped, failed, and completed experiments.

Do not report successful completion based solely on script execution or artifact existence.

---

## 18. Required Regression Coverage

Preserve all validated Phase 8.5 functionality.

Add unit, integration, and GPU tests covering:

- Suppression-disabled identity.
- Hard and relaxed range constraints.
- Residual limiting.
- Adaptive blending.
- Constant-field preservation.
- Edge and impulse responses.
- Sparse D13 compatibility.
- Dense S9 compatibility.
- Non-adaptive bypass.
- Boundary handling.
- Format capability detection.
- R10G10B10A2 conversion semantics, where supported.
- Floating-point extended-range behavior.
- Invalid parameter rejection.
- NaN and infinity handling according to the existing runtime contract.
- Shader fingerprint validation.
- DXIL artifact validation.
- Multi-workstation result isolation.

Run the complete existing regression suite after all implementation changes.

Do not weaken existing tests or numerical acceptance criteria.

Report passed, failed, skipped, deselected, and unsupported cases separately.

---

## 19. Required Deliverables

### 19.1 Source code

Deliver:

- CPU artifact suppression references.
- HLSL artifact suppression implementations.
- Runtime suppression configuration.
- Texture-format capability checks.
- Supported texture-format implementations.
- Automated evaluation infrastructure.
- GPU numerical validation.
- Benchmark integration.
- Pareto analysis tooling.
- Regression tests.

### 19.2 Experimental artifacts

Preserve the following logical directory structure:

```text
outputs/phase9/
    baseline/
    artifact_analysis/
    suppression_search/
    gpu_validation/
    formats/
    quality/
    hardware/
    profiling/
    pareto/
    regression/
    final/
```

The final directory must include:

```text
outputs/phase9/final/
    completion_gate.json
    selected_configurations.json
    quality_performance_pareto.json
    runtime_profiles.json
    limitations.json
```

Every selected configuration must be traceable to its raw experimental evidence.

### 19.3 Documentation

Produce:

```text
docs/phase9_report.md
docs/phase9_artifact_analysis.md
docs/phase9_format_analysis.md
docs/phase9_quality_performance.md
docs/phase9_user_actions.md
docs/phase10_recommendation.md
```

The final report must explain:

- Which artifacts were actually observed.
- Which suppression methods were evaluated.
- Which methods were rejected and why.
- Which methods improved image quality.
- Which methods introduced detail loss.
- Which formats are supported.
- Which formats are appropriate for normalized and extended-range applications.
- The measured performance overhead.
- The selected runtime configurations.
- Remaining hardware-specific limitations.
- The recommended next development phase.

---

## 20. External Blocker Policy

Do not classify internally solvable implementation work as an external blocker.

The following are internal engineering tasks:

- Implementing CPU references.
- Implementing HLSL suppression methods.
- Compiling model-specific shaders.
- Adding runtime configuration.
- Implementing texture-format support.
- Generating synthetic test images.
- Executing existing benchmark infrastructure.
- Running numerical validation.
- Performing parameter evaluation.
- Generating quality comparisons.
- Analyzing results.
- Updating documentation.

Continue through implementation, execution, validation, and analysis.

Do not stop after creating scripts or documenting procedures.

Request user intervention only when a concrete external constraint has been demonstrated.

Examples include:

- An unavailable hardware device required for a specific claim.
- Missing permissions that cannot be resolved internally.
- An unavailable licensed dataset required for a particular evaluation.
- An unavailable external profiling capability.
- A production-quality requirement that cannot be inferred from existing project documentation.

For each genuine external blocker, provide:

- Exact attempted operation.
- Command line, where applicable.
- Exit code.
- Error message.
- Relevant environment information.
- Attempted remediation.
- Affected experiments.
- Minimum required user action.

Complete all unrelated work before requesting user intervention.

---

## 21. Completion Gate

Generate the completion gate from actual result files and validation artifacts.

Do not manually assert successful completion.

Report the following statuses:

```text
PHASE8_5_BASELINE_REPRODUCED
FROZEN_MODELS_VERIFIED
ARTIFACT_TAXONOMY_COMPLETE
SYNTHETIC_EVALUATION_COMPLETE
AVAILABLE_DATASET_EVALUATION_COMPLETE
ARTIFACT_METRICS_VALIDATED
CPU_SUPPRESSION_REFERENCE_COMPLETE
SUPPRESSION_CANDIDATES_EVALUATED
HLSL_SUPPRESSION_IMPLEMENTED
SUPPRESSION_GPU_NUMERICS_VALIDATED
FROZEN_REFERENCE_BEHAVIOR_PRESERVED
NON_ADAPTIVE_BYPASS_PRESERVED
RGBA16F_EVALUATION_COMPLETE
RGBA8_EVALUATION_COMPLETE
R10G10B10A2_CAPABILITIES_CHECKED
R10G10B10A2_EVALUATION_STATUS
COLOR_SPACE_AND_RANGE_POLICY_DOCUMENTED
IMAGE_QUALITY_EVALUATION_COMPLETE
PER_MODEL_BENCHMARKS_COMPLETE
PRIMARY_GPU_VALIDATION_COMPLETE
CROSS_WORKSTATION_VALIDATION_STATUS
SUPPRESSION_OVERHEAD_MEASURED
TARGETED_OCCUPANCY_EXPERIMENT_STATUS
QUALITY_PERFORMANCE_PARETO_COMPLETE
RUNTIME_CONFIGURATIONS_SELECTED
REGRESSION_SUITE_COMPLETE
PHASE10_BASELINE_READY
PRODUCTION_APPROVAL_STATUS
PHASE9_COMPLETE
```

Use explicit status values:

```text
YES
NO
PARTIAL
FAILED
BLOCKED
UNSUPPORTED
NOT_REQUIRED
DEFERRED
```

`UNSUPPORTED`, `NOT_REQUIRED`, and `DEFERRED` must be justified and may be used only where appropriate.

The absence of optional hardware, unsupported optional formats, or a non-beneficial optimization must not automatically prevent Phase 9 completion.

### 21.1 Mandatory completion conditions

Phase 9 is complete when:

1. The Phase 8.5 baseline has been reproduced.
2. All frozen models remain numerically valid.
3. Artifact behavior has been characterized.
4. Suppression candidates have been implemented and evaluated.
5. Selected candidates have passed CPU/GPU numerical validation.
6. The disabled mode preserves the original reconstruction.
7. Available image-quality evaluations have been completed.
8. Required format evaluations and capability checks have been completed.
9. Performance overhead has been measured on the available primary GPU.
10. A quality–performance Pareto frontier has been established.
11. Validated runtime configurations have been selected.
12. The regression suite has completed successfully.
13. Remaining limitations are explicitly documented.
14. The next-phase baseline has been frozen.

A positive artifact suppression result is not mandatory.

If all suppression candidates introduce unacceptable quality loss or performance overhead, retaining P0 is a valid outcome, provided that the experiments and evidence are complete.

Production approval is separate from Phase 9 research completion.

### 21.2 Final report

The final report must distinguish:

- Implemented functionality.
- Executed experiments.
- Validated results.
- Rejected candidates.
- Measured facts.
- Inferred conclusions.
- Unsupported hardware capabilities.
- Optional deferred experiments.
- Genuine external blockers.
- Proposed production configurations.
- Approved production configurations.

The expected result of this task is a completed Phase 9 with a reproducible quality–performance baseline, not another intermediate implementation report.

---

## 22. Final Engineering Principles

Preserve the simplicity of the existing validated RAISR implementation.

Do not add complexity without measurable benefits.

Do not sacrifice legitimate image details merely to reduce artifact metrics.

Do not sacrifice numerical correctness for performance.

Do not optimize arithmetic when memory traffic is the dominant cost.

Do not introduce additional full-resolution passes unless the measured quality benefit justifies their end-to-end cost.

Do not assume that the same model or output format is optimal on every GPU.

Prefer a small number of well-validated configurations over a large collection of experimental shader variants.

A rejected optimization is a valid research result.

A negative experimental result is not an incomplete experiment.

Select the final configuration based on measured evidence rather than theoretical operation counts or anticipated improvements.
