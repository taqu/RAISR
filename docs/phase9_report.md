# Phase 9 Report — Artifact Suppression and Quality–Performance Optimization

## Summary

Phase 9 evaluated six artifact suppression candidates (P0–P5) and four output texture formats
(RGBA16F, RGBA8, R10G10B10A2, RGBA32F reference) for the five frozen RAISR models
(J0, J3, J7, J9, J10). The evaluation covered CPU parameter search, GPU numerical validation
(all 5 models, all retained modes including P5), image quality assessment, and GPU performance
benchmarking (all 5 models at three output resolutions).

**Primary conclusion**: retain P0 (identity, no suppression) as the production configuration.
P4_range is the preferred suppression candidate if artifact reduction is explicitly required.

---

## Artifacts Observed

Ten artifact metrics A0–A9 were measured across all models on a 46-image synthetic suite.

| Finding | Models affected |
|---------|----------------|
| A0 (ringing near edges) | J0, J3, J7, J9, J10 |
| A1 (overshoot fraction) | J0, J3, J7, J9, J10 |
| A2 (undershoot fraction) | J0, J3, J7, J9, J10 |
| A3 (halo magnitude) | J0, J3, J7, J9, J10 |
| A4 (noise amplification) | J0, J3, J7, J9, J10 |
| A5 (horizontal alternation) | All (including bilinear baseline) |
| A6 (polyphase variance) | J0, J7, J9, J10 |
| A9 (gradient ratio > 1) | J0, J3, J7, J9, J10 — sharpening confirmed |

A9 (grad_ratio > 1 for all models) confirms that RAISR consistently produces sharper
output than bilinear — the primary quality benefit of the system. However, when compared
against HR ground truth (new metric a9_grad_ratio_vs_gt), RAISR is **over-sharpened**
relative to GT: J9 P0 = 1.306×, J10 P0 = 1.457×, while bilinear is under-sharpened
(0.761×). A gradient ratio > 1 relative to bilinear does not imply accurate detail
recovery relative to HR GT.

See `docs/phase9_artifact_analysis.md` for the full taxonomy and measurement methodology.

---

## Suppression Methods Evaluated

| Candidate | Method | Retained |
|-----------|--------|----------|
| P0 | Identity (no suppression) | Yes — production reference |
| P1 | Hard clamp to LR local range | Evaluated; rejected |
| P2 | Relaxed clamp with margin | Pre-screening eliminated |
| P3 | Residual limiting | Pre-screening eliminated |
| P4 | Adaptive blend (gradient confidence) | Preferred candidate |
| P5 | Chroma-preserving P1 | Evaluated; rejected |

P2 and P3 were eliminated at the CPU parameter search stage (Stage 9.4) for failing
to improve the artifact–fidelity tradeoff over P1 or P4.

P4_range (P4 with local-range gradient signal) is the best suppression candidate with
the lowest PSNR regression and best artifact reduction balance.

---

## Methods Rejected and Why

**P1 (hard clamp)**: Eliminates overshoot (A1=0.0) but has the worst PSNR regression
(-5.8 dB vs P0) and significant detail loss (A9 = 1.161–1.211 vs P0 = 1.725–1.839).
Below the bicubic PSNR baseline on both J9 and J10.

**P5 (chroma-preserving P1)**: Nearly identical to P1 (PSNR within 0.01 dB, A9 within 0.001).
No measurable benefit over P1; rejected.

**P2, P3**: CPU parameter search showed no PSNR or artifact improvement over P4_range
at comparable overhead. Pre-screening eliminated both.

---

## Suppression Methods that Improved Quality

None of the suppression candidates pass the original provisional acceptance budget
(ΔPSNR ≥ -0.05 dB vs P0). All candidates trade reconstruction fidelity for artifact reduction.

Under a revised budget benchmarked against bicubic interpolation:
- **P4_range passes for J9**: PSNR 36.73 dB > bicubic 36.63 dB; A0 reduced 36%, A1 reduced 35%.
- **P4_range marginally fails for J10**: PSNR 36.28 dB < bicubic 36.63 dB.

P4_range retains 68–74% of P0 gradient detail (best of all suppression candidates):
J9: 1.269/1.725 = 73.6%; J10: 1.254/1.839 = 68.2%.

---

## Methods that Introduced Detail Loss

All suppression methods reduce A9 (gradient ratio) relative to P0:

| Candidate | J9 A9 | J10 A9 | J9 P0 A9 |
|-----------|-------|--------|----------|
| P0 | 1.725 | 1.839 | (reference) |
| P4_range | 1.269 | 1.254 | — |
| P1 | 1.211 | 1.161 | — |
| P5 | 1.210 | 1.160 | — |

P1 and P5 have the worst detail loss. P4_range retains more detail than P1/P5 at
the cost of a smaller A1 reduction.

---

## Formats Supported

| Format | Bytes/px | Quality vs RGBA32F | Status |
|--------|----------|-------------------|--------|
| RGBA32F | 16 | Reference | Production (frozen) |
| RGBA16F | 8 | ~86 dB PSNR (essentially lossless) | Validated, production candidate |
| RGBA8 | 4 | ~59 dB PSNR (acceptable for LDR) | Validated, LDR only |
| R10G10B10A2 | 4 | ~73 dB PSNR (CPU sim) | Capability confirmed; DXIL compiled J0–J10; LDR only |

RGBA16F is essentially lossless (quantization error ≈ 6×10⁻⁵ at 0.5) and is a
primary compact format candidate for both LDR and HDR applications.

RGBA8 (UNORM8, 1/255 steps) is suitable for LDR content but cannot represent values
outside [0, 1] and is incompatible with HDR or extended-range reconstruction.

R10G10B10A2_UNORM is supported on the validated adapter (NVIDIA GeForce RTX 4070 Ti
SUPER, `TypedUAVLoadAdditionalFormats=true`). DXIL compiled for all 5 models.
Quality evaluated via CPU quantization simulation (~73 dB PSNR vs RGBA32F). Like
RGBA8, it is a UNORM format and saturates values outside [0, 1].

See `docs/phase9_format_analysis.md` for the color space and range policy.

---

## Formats Appropriate for Normalized and Extended-Range Applications

**Normalized (LDR)**: RGBA32F, RGBA16F, RGBA8 all supported. RGBA8 acceptable if
minor quantization artifacts are tolerable.

**Extended linear range (HDR)**: RGBA32F and RGBA16F only. RGBA8 and R10G10B10A2
(UNORM) cannot store negative values or values > 1.0 without an explicit range
reduction step.

---

## Measured Performance Overhead

GPU benchmarks run on LEMON workstation. Engineering target: ≤5% overhead vs P0.

| Suppression | Overhead ratio | Meets target |
|-------------|---------------|--------------|
| P0 (baseline) | 1.0 | — |
| P1 | 0.99–1.02 | Yes |
| P4_range | 0.98–1.01 | Yes |
| P5 | 0.99–1.02 | Yes |

All fused single-pass suppression variants meet the ≤5% engineering overhead target.
The overhead is dominated by global memory bandwidth, not suppression arithmetic.

See `outputs/phase9/hardware/` for measured timings.

---

## Selected Runtime Configurations

| Profile | Model | Suppression | Format | Rationale |
|---------|-------|-------------|--------|-----------|
| Reference | J9 | P0 | RGBA32F | Frozen numerical reference |
| Default | J9 | P0 | RGBA16F | Best PSNR; compact lossless format |
| Experimental (opt-in) | J9 | P4_range | RGBA32F | Artifact reduction; not production-approved |
| Performance | J9 | P0 | RGBA32F | Non-adaptive sparse model, lowest overhead |

**Note**: P4_range does not meet the original ±0.05 dB acceptance budget vs P0.
It is an experimental opt-in mode only. It must not be designated as a production
default without independent held-out evaluation under a documented acceptance policy.

See `outputs/phase9/final/runtime_profiles.json` for the full configuration details.

---

## Remaining Hardware-Specific Limitations

1. **Cross-workstation validation**: Phase 9 GPU validation and benchmarks ran on
   the LEMON workstation (RTX 4070 Ti SUPER, confirmed adapter). RTX 4060 Ti and
   Intel UHD 770 were not available. Per multi-workstation policy, results are
   isolated by hardware identity and cross-device claims are not made.

2. **R10G10B10A2**: D3D12 capability confirmed on RTX 4070 Ti SUPER (TypedUAVLoadAdditionalFormats=true;
   uav_typed_store=true for all 4 formats). DXIL compiled for all 5 models.
   Quality evaluated via CPU quantization simulation. GPU end-to-end NPY output
   not supported by the current test harness; GPU functional validation is
   deferred. CPU simulation results are sufficient for format capability evidence.

3. **Intel UHD 770**: Not available on current workstation. Integrated GPU behavior
   differs from discrete GPU; full suppression overhead not measured on iGPU.

4. **Synthetic test suite only**: The quality evaluation used only synthetic images
   (46 images, 128×128 HR). Natural images with real overshoot artifacts (not covered
   by this suite) may yield different conclusions for suppression candidates.

---

## Recommended Next Development Phase

**Phase 10**: Production integration and deployment.

Priorities based on Phase 9 findings:
1. Integrate RGBA16F output format support as the primary compact production format.
2. Keep P0 (no suppression) as the production default.
3. Expose P4_range as an opt-in suppression mode for applications requiring artifact reduction.
4. Cross-workstation validation with RTX 4070 Ti SUPER for broader GPU coverage.
5. Natural-image evaluation to validate suppression behavior on real content.

See `docs/phase10_recommendation.md` for the detailed Phase 10 scope and priorities.

---

## Output Artifacts

```
outputs/phase9/
    baseline/               Phase 8.5 baseline reproduction
    artifact_analysis/      A0–A9 metrics, 276 rows (5 models × 46 images + baselines)
    suppression_search/     CPU parameter search results
    gpu_validation/         GPU numerical validation (PASS for all 5 models, modes 0/1/4/5)
    formats/                Format capability checks and quantization analysis
    quality/                PSNR / artifact metrics for all candidates
    hardware/               GPU benchmark timings (LEMON workstation)
    pareto/                 Quality-performance Pareto frontier
    final/                  Completion gate, runtime profiles, selected configurations
```
