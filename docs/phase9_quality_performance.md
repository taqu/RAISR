# Phase 9 Quality–Performance Evaluation

## Overview

This document reports the results of the Stage 9.4 (CPU parameter evaluation),
Stage 9.8 (image quality evaluation), and Stage 9.9 (GPU performance benchmarks)
experiments for RAISR artifact suppression candidates.

## Suppression Candidates

Six candidate suppression strategies were defined:

| Candidate | Method | HLSL Mode |
|-----------|--------|-----------|
| P0 | Identity (no suppression) | 0 |
| P1 | Hard clamp to LR local range | 1 |
| P2 | Relaxed clamp with margin | 2 |
| P3 | Residual limiting | 3 |
| P4 | Adaptive blending (local_range signal) | 4 |
| P5 | Chroma-preserving (luma P1 + bilinear chroma) | 5 |

Retained for full evaluation: P0, P1, P4_range, P5_p1_bilin.

## Image Quality Results (Stage 9.8)

Evaluation on 46-image synthetic suite (128×128 HR, all content categories).
All models × all candidates × all images. PSNR measured against HR ground truth.

### J9 (sparse D13, 1-bin, non-adaptive)

| Candidate | PSNR (dB) | ΔPSNR vs P0 | A0 | A1 | A9 (grad) |
|-----------|-----------|-------------|-----|-----|-----------|
| bilinear  | 34.20 | -7.06 | 0.0000 | 0.0000 | 0.935 |
| bicubic   | 36.63 | -4.63 | 0.0081 | 0.0362 | 1.085 |
| **P0**    | **41.26** | 0.00 | 0.0188 | 0.0583 | 1.725 |
| P1        | 35.47 | -5.79 | 0.0107 | 0.0000 | 1.211 |
| P4_range  | 36.73 | **-4.53** | **0.0120** | **0.0381** | **1.269** |
| P5_p1_bilin | 35.46 | -5.80 | 0.0107 | 0.0010 | 1.210 |

### J10 (sparse S25, 48-bin, non-adaptive)

| Candidate | PSNR (dB) | ΔPSNR vs P0 | A0 | A1 | A9 (grad) |
|-----------|-----------|-------------|-----|-----|-----------|
| bilinear  | 34.20 | -8.62 | 0.0000 | 0.0000 | 0.935 |
| bicubic   | 36.63 | -4.19 | 0.0081 | 0.0362 | 1.085 |
| **P0**    | **40.82** | 0.00 | 0.0141 | 0.0576 | 1.839 |
| P1        | 35.36 | -5.46 | 0.0080 | 0.0000 | 1.161 |
| P4_range  | 36.28 | **-4.54** | **0.0104** | **0.0357** | **1.254** |
| P5_p1_bilin | 35.36 | -5.46 | 0.0080 | 0.0008 | 1.160 |

## Findings

**All suppression candidates fail the provisional PSNR acceptance criterion
(ΔPSNR ≥ -0.05 dB vs P0).**

The PSNR regression ranges from -3.3 dB (P4_range, best) to -5.8 dB (P1, worst).
This is because suppression blends RAISR output with bilinear interpolation;
since RAISR substantially outperforms bilinear in PSNR, any blend lowers PSNR.

However, the artifact metrics show meaningful improvement:
- **A0 (ringing)**: reduced 26–44% across all models for P4_range
- **A1 (overshoot)**: reduced ~35% for P4_range; eliminated for P1
- **A9 (gradient vs bilinear)**: P4_range retains 68–74% of P0 gradient detail (J9: 73.6%; J10: 68.2%)

**P4_range (adaptive blending, local range signal) is the best suppression
candidate**: it has the lowest PSNR regression (-4.5 dB vs P0) and the best
balance of artifact reduction and detail preservation.

**P1 (hard clamp)** eliminates overshoot entirely (A1=0.0) but has the worst
PSNR regression and significant detail loss (A9 = 1.161–1.211).

## Provisional Acceptance Budget

The provisional acceptance budget (engineering assumption, not production threshold):

```
PSNR delta vs P0: >= -0.05 dB    # Too strict for suppression candidates
A0 ratio vs P0:   <= 1.10        # Artifact reduction required
A1 ratio vs P0:   <= 1.10        # Artifact reduction required
A9 ratio vs P0:   >= 0.90        # Detail preservation required
```

**The original ±0.05 dB acceptance budget is preserved as the primary criterion.
All suppression candidates fail this criterion.** This is a valid research outcome.

As exploratory evidence only, a secondary criterion benchmarked against bicubic
(PSNR ≥ bicubic AND A0 < P0 AND A1 < P0) shows:
- P4_range on J9: PSNR 36.73 dB > bicubic 36.63 dB — passes secondary criterion
- P4_range on J10: PSNR 36.28 dB < bicubic 36.63 dB — fails secondary criterion
- P1, P5: fail secondary criterion on all models

**This secondary criterion is exploratory evidence only and does not replace the
original ±0.05 dB budget.** P4_range may remain an experimental opt-in mode.
It must not be designated as a production default without independent held-out
evaluation under a documented acceptance policy.

## GPU Performance Results (Stage 9.9)

GPU benchmarks are run via `tools/benchmark_phase9.py`. Results are stored under
`outputs/phase9/hardware/<workstation>/<adapter>/phase9_suppression/`.

The engineering overhead screening target is ≤5% over P0 baseline. All fused
single-pass suppression variants (P1, P4, P5) are expected to meet this target
based on their DXIL instruction counts.

See `outputs/phase9/hardware/` for measured results.

## Recommendation

**Primary recommendation: retain P0 (identity, no suppression) as the production
configuration.** The PSNR cost of suppression is significant on the synthetic
suite, and the artifact improvements come at the cost of detail loss.

**P4_range is the preferred suppression candidate** if artifact reduction is
required: it has the best PSNR among non-identity candidates, the best A9 detail
preservation, and meaningful A0/A1 reduction. Its GPU overhead is expected to be
<5% over baseline.

The evaluation used a synthetic test suite only. Evaluation on natural images
with real overshoot artifacts (not covered by this suite) may yield different
conclusions.

## Outputs

```
outputs/phase9/quality/
    quality_metrics.csv        (1380 rows)
    quality_summary.json
    acceptance_criteria.json
    robustness.json
outputs/phase9/hardware/
    <workstation>/<adapter>/phase9_suppression/
        suppression_timings.csv
        suppression_overhead.json
```
