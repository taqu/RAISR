# Phase 7 — Completion Task: Stable Model Identity and GPU Validation Readiness

## 1. Objective

Complete the remaining Phase 7 validation and runtime integration tasks without repeating completed coefficient quantization experiments.

The current Phase 7 report establishes that ordinary IEEE binary16 coefficient conversion provides excellent CPU reconstruction quality for all five retained models.

Reported results:

- All five models classified as PREFERRED.
- Maximum mean PSNR loss: 0.0001 dB at the reported precision.
- Maximum worst-image PSNR loss: 0.0027 dB.
- Maximum SSIM loss: 0.000015.
- Maximum FP16 DC residual: 7.51e-4.
- No coefficient underflow to zero.
- Logical coefficient payload reduced by 50%.

Preserve these results.

Do not introduce coefficient correction, normalization, or retraining.

The remaining priorities are stable model identity, GPU shader integration, model-specific validation fixtures, and hardware execution.

## 2. Correct Historical Fingerprint Verification

The current report states that historical fingerprints cannot be reproduced because Python hash values are randomized.

Matching model shape, dtype, and DC residual does not establish identical coefficient content.

Correct the reported status:

- Structural validation: PASS.
- Historical fingerprint reproduction: NOT_REPRODUCIBLE.
- Historical model identity: UNVERIFIED unless independently established.
- Stable SHA-256 fingerprint: GENERATED.

Do not report historical identity verification as successful without sufficient evidence.

If immutable historical model packages or recorded coefficient digests are available, compare their actual content.

Otherwise, establish the current frozen models as the new SHA-256 reference baseline.

Do not fabricate historical digests.

## 3. Implement Stable Fingerprints

Replace process-dependent Python hash usage for persistent artifact identity.

Maintain independent identifiers for:

1. Source coefficient content.
2. Complete model configuration and coefficients.
3. Derived packed FP16 payload.
4. Generated shader configuration.
5. Compiled shader bytecode.

Use SHA-256 with a documented canonical serialization.

Canonical coefficient representation:

- Little-endian FP32.
- C-contiguous ordering.
- Logical layout `[hash][tap][phase]`.
- Explicit shape validation.

Include relevant model metadata in the complete model identity.

Preserve the full SHA-256 digest in machine-readable manifests.

Truncated digests may be used for display only.

Add regression tests demonstrating that fingerprints remain identical across separate Python processes.

## 4. Preserve Existing Quantization Results

Do not retrain the five retained models.

Do not normalize their FP16 coefficients.

Do not implement DC correction as a mandatory Phase 7 requirement.

All reported ordinary FP16 DC residuals satisfy the proposed maximum residual of 1e-3.

Retain the following independent coefficient representations:

- Original frozen FP32.
- Ordinary packed FP16.
- FP32 constant buffer where applicable.
- Embedded FP32 where applicable.

Do not overwrite source coefficient files.

## 5. Verify the CPU Quality Evaluation Contract

Inspect the actual Phase 7 evaluation artifacts.

Record:

- Dataset fingerprint.
- Validation split identity.
- Number of evaluated images.
- Metric definitions.
- Luminance and RGB evaluation domains.
- Border exclusion.
- Input preprocessing.
- Accumulation precision.
- Output clipping policy.

Confirm that the quantized inference path decodes binary16 coefficients and does not unintentionally perform FP16 accumulation.

Report the difference between:

- High-precision reconstruction using quantized coefficients.
- Shader-like FP32 reconstruction using quantized coefficients.

Perform paired bootstrap evaluation using the existing per-image measurements where available.

Use the previously specified 10,000 bootstrap iterations for final confirmation.

Do not retrain models merely to recalculate confidence intervals.

Do not classify validation-split results as independent production-quality approval.

## 6. Complete DC and Phase Response Validation

The coefficient-sum diagnostics establish small FP16 DC residuals.

Additionally, execute constant-image reconstruction.

Evaluate multiple normalized luminance levels.

Report:

- Actual raw luminance error.
- Per-phase DC gain.
- Maximum phase-to-phase difference.
- Periodic 2×2 residual energy.
- Final RGB error.

Evaluate both the naturally selected flat-region hash and externally forced hash buckets.

Do not infer actual reconstruction response solely from coefficient sums.

Preserve original coefficient values.

## 7. Validate Packed FP16 Shader Integration

Inspect the actual HLSL implementation and runtime coefficient binding.

The required portable packed representation is:

```hlsl
StructuredBuffer<uint2> PackedFilterWeights
    : register(t1);

float4 LoadFilterWeights(uint index)
{
    uint2 p = PackedFilterWeights[index];

    return float4(
        f16tof32(p.x & 0xFFFFu),
        f16tof32(p.x >> 16u),
        f16tof32(p.y & 0xFFFFu),
        f16tof32(p.y >> 16u)
    );
}
```

Use an eight-byte structured-buffer stride.

Preserve FP32 sample values and FP32 filtering accumulation.

Ensure compatibility with:

- Phase 5 direct-load shaders.
- Available Phase 6 Groupshared shaders.
- Dense filter supports.
- Sparse filter supports.
- Orientation-only models.
- Non-adaptive models.

Do not report packed binary export as successful GPU runtime integration.

## 8. Validate Subnormal Coefficients

J0 contains two binary16 subnormal coefficients according to the current report.

Record their exact:

- Hash index.
- Tap index.
- Phase index.
- Original FP32 value.
- Packed binary16 bit pattern.
- Expected decoded FP32 value.

Generate explicit GPU decoding fixtures for these coefficients.

Verify the portable `f16tof32()` path.

If native FP16 structured storage is implemented, validate its behavior separately.

Do not silently replace subnormal coefficients with zero.

## 9. Complete Constant Buffer Runtime Integration

Constant buffer sizing has been validated for J7, J9, and J10.

Expected sizes:

| Model | Payload | Aligned CBV Size |
|---|---:|---:|
| J7 | 1664 bytes | 1792 bytes |
| J9 | 208 bytes | 256 bytes |
| J10 | 144 bytes | 256 bytes |

Verify actual implementation of:

- Constant buffer allocation.
- Constant buffer upload.
- CBV creation.
- Root signature compatibility.
- HLSL constant buffer declaration.
- Shader selection.
- Model compatibility validation.

Do not classify sizing calculations alone as completed constant-buffer integration.

## 10. Complete Embedded FP32 Integration

The current report identifies generated HLSL files:

```text
outputs/phase7/hlsl/J9_embedded_fp32.hlsli
outputs/phase7/hlsl/J10_embedded_fp32.hlsli
```

Verify that these files are used by actual shader specializations.

Validate:

- Exact FP32 coefficient values.
- Tap ordering.
- Phase ordering.
- Source coefficient fingerprint.
- Shader specialization identity.
- Runtime model compatibility.

Compile the embedded variants where DXC is available.

Inspect whether external coefficient buffer accesses have been eliminated.

Record compiled shader size.

Do not assume generated HLSL constants become immediate hardware operands.

## 11. Generate GPU Validation Fixtures Without Hardware

GPU fixture generation must not depend on the availability of a D3D12 hardware adapter.

For every retained model, generate:

- Source model manifest.
- Packed FP16 coefficient payload.
- Expected decoded coefficient values.
- Input images.
- CPU reference hash maps.
- Fixed-hash reference reconstruction.
- Quantized-weight raw luminance.
- Quantized-weight final RGB.
- Constant-input reconstruction.
- Boundary and partial-group fixtures.

Generate appropriate FP32 references for constant-buffer and embedded-weight variants.

Include model fingerprints and numerical tolerance metadata.

The workstation validation procedure must not require model retraining.

## 12. Execute Available Tests

Execute all available CPU-side and build-related tests.

Add or complete tests for:

- Stable fingerprint reproducibility.
- Binary16 conversion.
- Packed coefficient round trip.
- Phase ordering.
- Subnormal coefficient preservation.
- Derived model serialization.
- Constant buffer configuration.
- Embedded coefficient generation.
- GPU fixture generation.

Compile representative shader variants when DXC is available.

Report actual pass, failure, skip, and blocked counts.

Do not claim successful compilation for uncompiled shader source.

## 13. Complete the Hardware Execution Package

Provide or complete:

```powershell
.\scripts\Run-Phase7GpuValidation.ps1
```

The script must use existing model packages and validation fixtures.

Required execution order:

1. Verify dependencies and model fingerprints.
2. Verify D3D12 hardware availability.
3. Verify the applicable Phase 6 FP32 baseline.
4. Compile the required shader variants.
5. Build the runtime.
6. Execute coefficient decoding tests.
7. Execute fixed-hash numerical validation.
8. Execute complete reconstruction validation.
9. Verify per-pixel hash equality.
10. Execute matched hardware benchmarks.
11. Aggregate actual results.

Stop performance ranking for configurations that fail numerical validation.

Record actual commands, hardware adapter, driver, compiler version, shader fingerprints, and exit codes.

Do not generate placeholder measurements.

## 14. Hardware Benchmark Matrix

Use the selected Phase 6 architecture and thread group for each model.

Mandatory primary comparisons:

| Model | Representations |
|---|---|
| J0 | FP32 structured, packed FP16 |
| J3 | FP32 structured, packed FP16 |
| J7 | FP32 structured, packed FP16, FP32 CBV |
| J9 | FP32 structured, packed FP16, FP32 CBV, embedded FP32 |
| J10 | FP32 structured, packed FP16, FP32 CBV, embedded FP32 |

Maintain identical input workloads, texture formats, timing boundaries, and resource reuse policies.

Evaluate additional raw-buffer or native FP16 variants only when justified.

Do not force every model to adopt FP16.

If the Phase 6 hardware baseline remains unavailable, complete the prerequisite validation before claiming Phase 7 speedup.

## 15. Update the Phase 7 Report

Update:

```text
docs/phase7_report.md
```

Add:

- Corrected historical identity status.
- Full stable fingerprint manifests.
- Evaluation dataset provenance.
- CPU accumulation precision.
- Paired quality confidence intervals.
- Actual constant-image reconstruction results.
- Runtime integration status.
- Shader compilation status.
- Executed regression test results.
- GPU validation fixture availability.
- Workstation execution commands.
- Remaining hardware blockers.

Do not classify generated source files, sizing calculations, or prepared benchmark configurations as successful GPU execution.

## 16. Prepare Phase 8 Handoff

Create or update:

```text
docs/phase8_recommendation.md
```

For J0, J3, and J7, record:

- Verified model identity.
- Actual coefficient representation.
- Feature definitions.
- Angle bin count.
- Strength bin count.
- Coherence bin count.
- Exact feature thresholds.
- Tensor calculation method.
- Orientation degeneracy policy.
- Current hash calculation operations.
- Known feature-boundary discrepancies.
- Selected Phase 6 shader architecture.
- Measured baseline timing, when available.

Retain J9 and J10 as non-adaptive performance references.

Do not begin approximate hash optimization within this completion task.

## 17. Completion Criteria

- [ ] Historical fingerprint verification status is corrected.
- [ ] Stable SHA-256 identities are implemented.
- [ ] Original frozen models remain unchanged.
- [ ] Existing CPU quantization measurements are preserved.
- [ ] Actual constant-image and phase-response tests are executed.
- [ ] Packed FP16 shader integration is verified.
- [ ] Constant-buffer runtime integration is verified.
- [ ] Embedded FP32 shader integration is verified.
- [ ] Subnormal coefficient fixtures are generated.
- [ ] Model-specific GPU fixtures are generated without requiring hardware.
- [ ] Available CPU and compilation tests are executed.
- [ ] Workstation validation script is operational at the available validation level.
- [ ] Hardware numerical validation is executed where available.
- [ ] Hardware benchmarks are executed where available.
- [ ] Missing hardware measurements are explicitly identified.
- [ ] Phase 8 recommendations are documented.

## 18. Final Directive

Prioritize completing the existing implementation and validation package.

Do not expand Phase 7 into additional model optimization research.

Ordinary packed FP16 has already demonstrated excellent CPU reconstruction quality on the reported validation dataset.

The remaining question is whether packed coefficients, constant buffers, or embedded FP32 coefficients provide the best measured GPU performance.

If hardware execution remains unavailable, complete all hardware-independent work and report the remaining blocker accurately.

Do not report Phase 7 GPU optimization as complete without actual hardware evidence.
