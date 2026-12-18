# Phase 9 Format Analysis

## Overview

This document describes the texture format evaluation performed in Stage 9.6,
including capability checks, quantization analysis, and format selection policy.

## Formats Evaluated

| Format | Type | UAV Typed Store (RTX 4070 Ti SUPER) | Quality vs RGBA32F | Use Case |
|--------|------|------------------------------------|--------------------|----------|
| RGBA32F | FP32 | Yes | Reference | Reference; numerical validation; HDR content |
| RGBA16F | FP16 | Yes | ~86.5 dB (mean), ≥77.9 dB (min) | Compact floating-point; HDR-compatible |
| RGBA8 | UNORM8 | Yes | ~59.2 dB (mean), ≥54.2 dB (min) | LDR compact output; lossy quantization |
| R10G10B10A2_UNORM | UNORM10 | Yes | ~73.0 dB (mean); CPU sim | LDR compact; 10-bit RGB; DXIL compiled |

Capability query source: `outputs/phase9/formats/format_capabilities.json`
(D3D12_FEATURE_FORMAT_SUPPORT via `--query-format-support`; TypedUAVLoadAdditionalFormats=true).

Quality measurements are from CPU quantization simulation (not GPU end-to-end).
See `outputs/phase9/formats/format_validation.json` for per-model results.

## Color Space and Range Policy

- RAISR processes normalized inputs (LR values in [0, 1] typical range).
- Output clipping to [0, 1] is applied at the HLSL `StoreOutputBlock` stage.
- **LDR scenario**: Inputs expected in [0, 1]; UNORM formats valid candidates.
- **HDR / extended linear range**: Values may exceed [0, 1] in intermediate stages;
  RGBA16F is the primary compact candidate. UNORM formats require explicit
  range reduction before storage and are unsuitable for HDR content.
- No tone mapping, gamma correction, or exposure adjustment is applied implicitly.
- UNORM storage is not treated as a color-space conversion.

## Quantization Analysis

**RGBA16F**: Minimal quantization loss for [0, 1] LR content. FP16 represents
values in [0, 1] with ~3.3 ULPs at 0.5, giving maximum rounding error ≈ 2⁻¹⁴ ≈ 6×10⁻⁵.

**RGBA8**: UNORM8 quantizes to 1/255 ≈ 3.9×10⁻³ steps. For images with RAISR
overshoot (values > 1.0), clipping occurs before UNORM conversion, potentially
changing artifact appearance compared to RGBA32F output.

**R10G10B10A2_UNORM**: 10 bits per RGB channel, 2-bit alpha fixed at 3. Manual
packing in HLSL via `RWTexture2D<uint>` and `WriteOutputPixel`. Supported on
RTX 4070 Ti SUPER (D3D12 capability confirmed). DXIL compiled for all 5 models
(e.g. `raisr_raw_r10g10b10a2.dxil`). Quality evaluated via CPU quantization
simulation (~73 dB PSNR vs RGBA32F). Like RGBA8, it is a UNORM format and
saturates values outside [0, 1]. GPU end-to-end NPY output is deferred
(test harness limitation). Capability should be queried at runtime on other
adapters before use.

## Format Validation Results

Validation used CPU quantization simulation (`cpu_format_simulation`) when GPU
runs were not available. See `outputs/phase9/formats/` for full results.

The format validation tool (`tools/validate_phase9_formats.py`) supports both
GPU execution mode and CPU simulation fallback.

## Outputs

```
outputs/phase9/formats/
    format_capabilities.json
    format_validation.json
    format_quality.csv
    quantization_analysis.json
    saturation_analysis.csv
```
