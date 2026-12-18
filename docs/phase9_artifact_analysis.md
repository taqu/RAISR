# Phase 9 Artifact Analysis

## Overview

This document describes the artifact taxonomy, measurement methodology, and
per-model findings from Stage 9.2 of the RAISR Phase 9 evaluation.

## Artifact Taxonomy

Ten artifact metrics A0–A9 were defined and measured for each model:

| Metric | Name | Description |
|--------|------|-------------|
| A0 | ringing_near_edge | Mean absolute error between RAISR and reference in dilated edge regions |
| A1 | overshoot_frac | Fraction of pixels where RAISR output exceeds the LR local maximum |
| A2 | undershoot_frac | Fraction of pixels where RAISR output falls below the LR local minimum |
| A3 | halo_magnitude | Mean absolute error in the halo region near edges |
| A4 | noise_amplification_ratio | Ratio of std(RAISR) to std(reference) in flat regions |
| A5 | horiz_alternation | Mean horizontal inter-pixel alternation (polyphase banding) |
| A6 | polyphase_variance_ratio | Inter-polyphase variance normalized by overall variance |
| A7 | chroma_to_luma_ratio | Ratio of chroma error to luma error |
| A8 | boundary_ratio | Boundary MAE normalized by interior MAE |
| A9 | grad_ratio | Mean gradient magnitude ratio RAISR / bilinear reference |
| A9_vs_gt | grad_ratio_vs_gt | Mean gradient magnitude ratio RAISR / HR ground truth |
| A9_bil_vs_gt | bilinear_ratio_vs_gt | Mean gradient magnitude ratio bilinear / HR ground truth (always ~0.76) |

## Findings

All five frozen models (J0, J3, J7, J9, J10) exhibit A0–A5 artifacts relative
to bilinear interpolation. Models J0, J7, J9, and J10 also exhibit A6
(polyphase variance). Bilinear itself only exhibits A5 (horizontal alternation),
confirming that A0–A4 and A6 arise from RAISR filter reconstruction.

A9 (grad_ratio > 1.0 for all models) confirms that RAISR consistently produces
sharper output than bilinear — the primary quality benefit.

**Interpretation of A9 relative to bilinear vs HR ground truth**: The original
A9 metric compares RAISR gradient magnitude to bilinear interpolation. Because
bilinear is softer than HR GT (a9_bilinear_ratio_vs_gt ≈ 0.761), A9 > 1 is
expected even without over-sharpening. When comparing RAISR against HR GT
directly (a9_grad_ratio_vs_gt), all 5 models are over-sharpened at P0:

| Model | A9 vs bilinear (P0) | A9 vs HR GT (P0) |
|-------|---------------------|------------------|
| J0    | 1.981 | 1.556 |
| J3    | 1.410 | 1.042 |
| J7    | 1.565 | 1.182 |
| J9    | 1.725 | 1.306 |
| J10   | 1.839 | 1.457 |
| bilinear | 0.935 | 0.761 |

A9 vs bilinear > 1 is therefore a measure of sharpening intensity relative to a
blurry baseline, not a measure of gradient accuracy relative to HR GT.
Overshoot reduction (A1) must be distinguished from legitimate high-frequency
detail loss.

## Test Suite

The evaluation used the Phase 9 synthetic suite (46 images, 256×256 HR) spanning:
- Constant fields, gradients, edges, diagonal lines
- Sinusoidal gratings at 2–16 cycles/width
- Smooth bandlimited noise, white noise
- Zone plate, Siemens star, checkerboard
- Near-black gradients, HDR content (values outside [0,1])
- Text-like high-contrast patterns
- Subpixel-shifted step edges

## CPU Reference Pipeline

The CPU reference uses `reference/polyphase_fp32.py` with:
- Luma extraction → gradient → tensor → eigen decomposition → quantize
- Hash lookup → filter coefficient selection → reconstruction
- Sparse filter support via `tap_offsets_x`/`tap_offsets_y` (J3, J7, J9)

Outputs are intentionally **unclipped** for artifact analysis (to measure overshoot).

## Outputs

```
outputs/phase9/artifact_analysis/
    artifact_definitions.json  — metric definitions and thresholds
    synthetic_manifest.json    — per-image metadata
    artifact_metrics.csv       — 276 rows (5 models × 46 images + baselines)
    model_artifact_summary.json — per-model mean artifact metrics
```
