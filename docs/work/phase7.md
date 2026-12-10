# Phase 7 — Addendum: Integration of Phase 6 Recommendations

## 1. Purpose

This addendum supplements the existing Phase 7 implementation specification using the actual recommendations recorded in `docs/phase7_recommendation.md`.

Where this addendum conflicts with the original Phase 7 specification, this addendum takes precedence.

Preserve all existing numerical reference implementations and frozen model packages.

## 2. Authoritative Candidate Model Fingerprints

The Phase 6 recommendation identifies the following frozen models:

| Model | Source Model Fingerprint | Taps | Hashes |
|---|---|---:|---:|
| J0 | 10168611121400547321 | 25 | 48 |
| J3 | 13290490751528607002 | 13 | 48 |
| J7 | 5773766863261666396 | 13 | 8 |
| J9 | 12432258302916328872 | 13 | 1 |
| J10 | 8322623299274739337 | 9 | 1 |

Verify these fingerprints using the existing model fingerprint implementation before executing coefficient conversion.

Do not overwrite or silently regenerate the frozen source models.

If a fingerprint differs, investigate the actual model provenance and report the discrepancy.

Preserve 64-bit fingerprint values without precision loss.

Use decimal strings when exchanging fingerprints through JSON environments that cannot represent unsigned 64-bit integers exactly.

Every derived FP16 package must have its own payload fingerprint and retain the original FP32 source fingerprint.

## 3. Phase 6 Readiness Verification

The recommendation document identifies model characteristics but does not provide measured Phase 6 GPU performance results.

Before beginning performance ranking, inspect:

- `docs/phase6_report.md`
- `outputs/phase6/final/selected_variants.json`
- `outputs/phase6/final/phase7_candidates.json`
- Actual Phase 6 benchmark results.

For each model, establish:

- Selected shader variant.
- Shader fingerprint.
- Thread group dimensions.
- Groupshared layout.
- Input and output resource formats.
- Numerical validation status.
- Measured FP32 execution time.

Do not infer that Phase 6 hardware validation is complete merely because its recommendation document exists.

CPU coefficient quantization experiments may proceed independently.

## 4. Primary Per-Model Experiments

Use the following mandatory experiment matrix:

| Model | Required Representations |
|---|---|
| J0 | FP32 structured buffer, packed FP16 |
| J3 | FP32 structured buffer, packed FP16 |
| J7 | FP32 structured buffer, packed FP16, FP32 constant buffer |
| J9 | FP32 structured buffer, packed FP16, FP32 constant buffer, embedded FP32 |
| J10 | FP32 structured buffer, packed FP16, FP32 constant buffer, embedded FP32 |

Prioritize packed FP16 for J0 and J3.

Prioritize constant-buffer comparisons for J7.

Prioritize constant-buffer and embedded-weight representations for J9.

Prioritize embedded FP32 coefficients for J10.

These priorities are experimental recommendations, not predetermined performance conclusions.

## 5. Coefficient Storage Contract

Preserve the existing logical layout:

```text
weights[hash][tap][phase]
```

Use the following vector element index:

```hlsl
uint index = hash * RAISR_FILTER_TAPS + tap;
```

The four phase coefficients occupy the four vector components.

For packed FP16:

```text
uint.x low 16 bits  = P0
uint.x high 16 bits = P1

uint.y low 16 bits  = P2
uint.y high 16 bits = P3
```

Preserve an eight-byte element stride.

Do not introduce phase-dependent vector indexing or change the existing phase order.

## 6. Revised Quantization Quality Criteria

The Phase 6 recommendation proposes a PSNR degradation limit of 0.1 dB.

Retain 0.1 dB as the maximum permitted degradation for the ordinary packed FP16 investigation, subject to additional artifact and numerical requirements.

Use the following proposed classification:

```text
PREFERRED:
    Mean luma PSNR loss <= 0.01 dB

CONDITIONAL:
    Mean luma PSNR loss > 0.01 dB
    Mean luma PSNR loss < 0.1 dB

REJECTED:
    Mean luma PSNR loss >= 0.1 dB
```

A conditional candidate requires explicit justification based on measured GPU performance or storage advantages.

The preferred initial SSIM degradation target remains 0.0005.

Evaluate worst-image regressions, DC response, phase artifacts, and edge artifacts independently.

Freeze the final evaluation criteria before independent confirmation.

Do not approve a representation solely because its average PSNR satisfies the threshold.

## 7. No Coefficient Modification Policy

The frozen FP32 source models are read-only.

The primary packed FP16 experiment must use ordinary IEEE binary16 conversion with round-to-nearest, ties-to-even.

Do not:

- Normalize coefficients.
- Renormalize coefficients after loading.
- Modify filter support.
- Change trained thresholds.
- Retrain models.
- Apply quantization-aware training.
- Silently adjust coefficients to satisfy the original DC constraint.

If ordinary FP16 conversion fails the quality requirements, retain FP32 as a valid outcome.

Move DC-corrected coefficient representations to a separate optional investigation.

Do not make W6 implementation a prerequisite for Phase 7 completion.

Any future coefficient-correction experiment must use a separate derived package and must not be described as ordinary storage-only quantization.

## 8. Required Coefficient Statistics

Measure actual coefficient distributions for every model.

Do not assume that RAISR coefficients lie within [-1, +1].

Report:

- Minimum and maximum coefficient.
- Maximum absolute coefficient.
- Mean absolute coefficient.
- Coefficient L1 and L2 norms.
- Binary16 conversion error.
- Subnormal count.
- Underflow-to-zero count.
- Overflow count.
- DC constraint residual.

Calculate these statistics for every hash and phase.

Verify all coefficients before binary16 conversion.

## 9. High-Gradient Hash Sensitivity

For J0 and J3, investigate whether coefficient quantization has different effects across:

- Angle bins.
- Strength bins.
- Coherence bins.
- Frequently selected hashes.
- Rarely selected hashes.
- High-gradient image regions.
- Thin geometry and high-contrast edges.

Use the original model's hash assignments for matched comparisons.

Coefficient storage conversion must not change adaptive feature selection.

For each hash bucket, report:

```text
hash_id
pixel_count
coefficient_error_l1
coefficient_error_l2
raw_luma_quantization_mse
raw_luma_quantization_max_error
reference_reconstruction_mse
quantized_reconstruction_mse
dc_residual_fp32
dc_residual_fp16
```

Where PSNR is reported for a hash bucket, identify the exact sample population and metric definition.

Do not average per-hash PSNR values as a substitute for complete-image PSNR.

Empty hash buckets must be reported as unavailable rather than assigned fabricated quality values.

## 10. Polyphase Symmetry Analysis

Add an independent diagnostic for polyphase coefficient symmetry.

The existing trained models are not required to possess exact rotational or reflection symmetry.

The objective is to measure whether coefficient quantization changes existing approximate symmetry relationships.

Begin with J9 and J10.

For horizontal reflection, compare corresponding phase and tap pairs:

```text
P0(dx, dy) <-> P1(-dx, dy)

P2(dx, dy) <-> P3(-dx, dy)
```

For vertical reflection:

```text
P0(dx, dy) <-> P2(dx, -dy)

P1(dx, dy) <-> P3(dx, -dy)
```

For 180-degree rotation:

```text
P0(dx, dy) <-> P3(-dx, -dy)

P1(dx, dy) <-> P2(-dx, -dy)
```

Validate the coordinate and phase conventions against the existing model format.

Report:

- FP32 symmetry residual.
- FP16 symmetry residual.
- Change in maximum absolute residual.
- Change in RMS residual.

For adaptive models, implement symmetry comparisons only when the corresponding transformed orientation-bin mapping has been validated.

Do not compare unrelated orientation buckets.

Do not enforce symmetry or compress coefficients using symmetry during Phase 7.

## 11. Constant Buffer Requirements

For FP32 constant-buffer variants, report logical payload and aligned CBV size separately.

Expected payload sizes:

| Model | Logical Payload | Minimum Aligned CBV Size |
|---|---:|---:|
| J7 | 1664 B | 1792 B |
| J9 | 208 B | 256 B |
| J10 | 144 B | 256 B |

Validate the actual runtime allocation and descriptor requirements.

Do not assume that all constant-buffer accesses are faster or that all coefficients remain cache-resident.

Measure actual execution performance.

## 12. Embedded Coefficient Requirements

For J9 and J10, generate embedded FP32 coefficients directly from the verified frozen source models.

Preserve exact FP32 values.

Include the source coefficient fingerprint in the generated shader identity.

Verify:

- Correct tap ordering.
- Correct phase ordering.
- Correct coefficient values.
- Numerical equivalence with FP32 structured-buffer inference.
- Elimination of external coefficient-buffer loads where supported by compilation.
- Correct root signature and resource binding behavior.

Record shader bytecode size and compilation overhead.

Zero external coefficient-buffer storage does not imply zero coefficient storage or zero runtime overhead.

Do not assume that embedded coefficients become immediate hardware operands without inspecting compiler output.

## 13. Revised Completion Criteria

Phase 7 must provide:

- Verified frozen model fingerprints.
- Actual coefficient statistics.
- Ordinary packed FP16 model packages.
- CPU quantized-weight reconstruction results.
- Per-hash quantization sensitivity.
- DC response measurements.
- Polyphase symmetry measurements.
- Constant-buffer implementations for small models.
- Embedded FP32 implementations for J9 and J10.
- Model-specific GPU validation fixtures.
- Actual hardware measurements where available.
- Per-model coefficient representation recommendations.

DC correction, quantization-aware retraining, and symmetry compression are not mandatory Phase 7 deliverables.

Do not expand the scope unnecessarily.

The primary goal remains identifying the most efficient coefficient storage and access representation while preserving the numerical behavior of the frozen reconstruction models.

If GPU hardware is unavailable, complete the CPU experiments and executable workstation validation package, and explicitly report the remaining hardware-validation blocker.
