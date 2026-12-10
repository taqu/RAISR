# Phase 7 Recommendation: FP16 Coefficient Storage Investigation

**Generated:** 2026-12-10
**Required by:** phase6.md §56
**Prerequisite:** Phase 6 GPU performance evaluation complete

---

## Overview

Phase 7 investigates reducing coefficient buffer memory footprint and bandwidth by moving from FP32 to FP16 coefficient storage. This document records per-model recommendations based on model characteristics known after Phase 6, and specifies the numerical sensitivities to investigate.

**Constraint:** Phase 7 must NOT normalize or modify exported weights during Phase 6. The frozen coefficient files in `outputs/phase5/models/` are read-only references.

---

## Current Coefficient Buffer Layout

All Phase 5/6 models use the following layout:

```hlsl
StructuredBuffer<float4> CoefficientBuffer;  // weights[hash][tap][phase]
```

Coefficients are stored as FP32 (4 bytes per value). Each `float4` packs four coefficients. Buffer is indexed as:

```
index = (hashIndex * TAP_COUNT * PHASE_COUNT + tapIndex * PHASE_COUNT + phaseIndex) / 4
```

where `PHASE_COUNT = 4` for 2× upscaling (2×2 polyphase phases).

---

## Per-Model Analysis

### J0 — S25 Reference

| Field | Value |
|---|---|
| Model fingerprint | 10168611121400547321 |
| Kernel | s25 |
| Tap count | 25 |
| Hash count | 48 |
| FP32 coefficient storage | 19,200 bytes (19.2 KB) |
| Coefficient count | 25 × 48 × 4 = 4,800 |
| float4 entries | 1,200 |

**FP32 buffer layout:** `StructuredBuffer<float4>` with 1,200 entries.

**Phase 7 investigation:** Packed FP16 (`StructuredBuffer<uint2>`, 2 FP16 per uint, 4 FP16 per uint2). Halves buffer to 9,600 bytes. J0 is the largest model; memory savings are most significant here (9.6 KB saved).

**Numerical sensitivity:** J0 uses full adaptive hash (8×3×2). Coefficients are trained with L2 regularization. Magnitude statistics should be recorded before conversion. FP16 range is ±65504; RAISR filter coefficients are typically in [-1, +1] range, well within FP16 representable range. Precision loss risk: low to moderate for strong edges (high-strength hash bins).

**Recommendation:** Investigate packed FP16 (`StructuredBuffer<uint2>`). Measure per-pixel PSNR impact. Accept if PSNR drop < 0.1 dB on validation set.

---

### J3 — D13 Full Hash

| Field | Value |
|---|---|
| Model fingerprint | 13290490751528607002 |
| Kernel | d13 |
| Tap count | 13 |
| Hash count | 48 |
| FP32 coefficient storage | 9,984 bytes (9.98 KB) |
| Coefficient count | 13 × 48 × 4 = 2,496 |
| float4 entries | 624 |

**Phase 7 investigation:** Packed FP16. Buffer reduces to 4,992 bytes. Full-hash model; same sensitivity analysis as J0 but with 13 taps. D13 sparse offsets mean coefficients correspond to non-contiguous spatial positions — verify that FP16 approximation does not disproportionately affect edge taps.

**Recommendation:** Packed FP16 (`StructuredBuffer<uint2>`). Same acceptance criterion as J0.

---

### J7 — D13 Reduced Hash (Orientation Only)

| Field | Value |
|---|---|
| Model fingerprint | 5773766863261666396 |
| Kernel | d13 |
| Tap count | 13 |
| Hash count | 8 |
| FP32 coefficient storage | 1,664 bytes (1.66 KB) |
| Coefficient count | 13 × 8 × 4 = 416 |
| float4 entries | 104 |

**Phase 7 investigation:** Packed FP16. Buffer reduces to 832 bytes. Very small buffer — may already fit in L1 cache on target GPU. Memory bandwidth savings less significant than J0/J3; benefit depends on cache behavior.

**Alternative:** Constant buffer. 416 FP32 values = 1,664 bytes; well within D3D12 constant buffer limit (65,536 bytes). Constant buffer loads may be faster than structured buffer loads if all 416 values fit in constant cache.

**Recommendation:** Evaluate both packed FP16 and constant buffer. Prefer constant buffer if it shows measurable speedup on hardware.

---

### J9 — Non-Adaptive D13

| Field | Value |
|---|---|
| Model fingerprint | 12432258302916328872 |
| Kernel | d13 |
| Tap count | 13 |
| Hash count | 1 |
| FP32 coefficient storage | 208 bytes |
| Coefficient count | 13 × 1 × 4 = 52 |
| float4 entries | 13 |

**Phase 7 investigation:** With only 208 bytes (52 FP32 values), J9 coefficients are trivially small. Structured buffer overhead dominates. Options:

1. **Constant buffer:** 208 bytes, well within limit. Single buffer bind. All 52 values cache-resident.
2. **Compile-time embedding:** `static const float4 Coeffs[13] = { ... };` in HLSL. Zero buffer binding overhead; coefficients compile into the shader. Requires recompile per model but J9 is non-adaptive (single filter — practical for embedding).
3. **Packed FP16:** Reduces to 104 bytes. Minimal benefit given size.

**Recommendation:** Investigate constant buffer (Phase 7a) and compile-time embedding (Phase 7b) for J9. Embedding is feasible given the single hash bin.

**Numerical sensitivity:** Very small coefficient set. Magnitude statistics at 13 taps, 1 hash — record DC constraint residual (sum of filter coefficients should be ≈ 1.0 for DC preservation). Verify FP16 does not violate DC constraint more than FP32.

---

### J10 — Non-Adaptive S9

| Field | Value |
|---|---|
| Model fingerprint | 8322623299274739337 |
| Kernel | s9 |
| Tap count | 9 |
| Hash count | 1 |
| FP32 coefficient storage | 144 bytes |
| Coefficient count | 9 × 1 × 4 = 36 |
| float4 entries | 9 |

**Phase 7 investigation:** 144 bytes (36 FP32 values). Even smaller than J9. Structured buffer is a significant overhead relative to payload.

Options:
1. **Constant buffer:** 144 bytes, trivially within limit.
2. **Compile-time embedding:** `static const float4 Coeffs[9] = { ... };` — 9 `float4` values. Practical for a non-adaptive 3×3 filter. Zero buffer binding overhead.
3. **Packed FP16:** Reduces to 72 bytes. Minimal benefit.

**Recommendation:** Compile-time embedding is strongly preferred for J10. The 36 FP32 coefficient values for a 3×3 non-adaptive filter can be embedded as shader constants. This eliminates the coefficient buffer entirely for J10.

**Numerical sensitivity:** 9-tap dense 3×3 filter. DC constraint residual for all 4 polyphase phases. FP16 precision at 9 values per phase is very low risk. Embedding as FP32 literals retains full precision.

---

## Common Numerical Sensitivities to Investigate in Phase 7

| Sensitivity | Description | Measure |
|---|---|---|
| DC constraint residual | Sum of filter coefficients per phase should be ≈ 1.0 | Record `abs(sum - 1.0)` before and after FP16 conversion |
| Coefficient magnitude statistics | Min/max/mean magnitude per hash bin | Verify all values within FP16 representable range |
| High-gradient hash bins | Coefficients in strong-edge/high-coherence bins may differ most | Compare per-hash-bin PSNR contribution |
| Polyphase phase symmetry | Phases 0–3 may have partial symmetry depending on training | Record symmetry residual; FP16 may break near-symmetry |
| Filter DC gain | Per-phase DC gain (output / input for flat input) | Should remain ≈ 1.0 after conversion |

---

## Phase 7 Must-Not Rules

The following rules apply throughout Phase 7, carried forward from Phase 6:

1. **No normalization of exported weights.** The coefficient files at `outputs/phase5/models/` must not be modified. FP16 conversion occurs at load time or in a separate converted buffer — the source remains FP32.
2. **No retraining.** Phase 7 investigates storage format only. If FP16 is unacceptable numerically, the conclusion is "FP32 required" — not "retrain with FP16-aware loss."
3. **Fingerprint preservation.** Model fingerprints are computed from FP32 coefficient data. Any FP16 buffer must be identified as a derived artifact with its own fingerprint, not a replacement for the FP32 source.
4. **Separate benchmarks.** Phase 7 FP16 benchmarks are not mixed with Phase 6 FP32 benchmarks. Results are stored separately.
