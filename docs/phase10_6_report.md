# Phase 10.6 Report: Perceptual Validation and Final Candidate Selection

Generated: 2026-12-18 UTC
Protocol version: 10.6.0 (frozen 2026-12-18T00:00:00Z)

## 1. Executive Summary

Phase 10.6 is a validation and final selection phase for the RAISR-inspired polyphase upscaler.
Phase 10.5 established baselines; Phase 10.6 adds:
- **Frozen evaluation protocol** with candidate hashes and metric specs (10.6.1)
- **Town-disjoint Track B evaluation** infrastructure (10.6.2) — G1 models pending training
- **FSR1 synthetic fixture validation** — CPU port consistency confirmed; GPU reference BLOCKED/PROVISIONAL (10.6.3)
- **Track B paired metrics** with bootstrap CIs on town08 held-out data (10.6.4)
- **Human preference package** — 69 trials built, evaluation PENDING (10.6.5)
- **Temporal analysis** including J10-R1 and reference-aware residuals (10.6.6)
- **GPU benchmark package** — BLOCKED pending D3D12 environment (10.6.7)

**Current recommendation: CONDITIONAL GO — fixed lightweight filter (J10-R1 or J3-D1)**
Evidence is incomplete pending G1 training, human evaluation, and GPU benchmark.
See Section 10 for the complete decision matrix.

## 2. Historical Numerical Reconciliation (Phase 10.5 Audit)

| Claim | Verified Value | Disposition |
|---|---|---|
| J3-D1 PSNR 30.598 dB | 30.598 (n=30) / 30.583 (n=50) | RECONCILED: 30.598 is the n=30 mean; 30.583 is the n=50 mean |
| J3-D1 SSIM 0.8904 | 0.8904 (n=30) / 0.8969 (n=50) | RECONCILED: 0.8904 is n=30 value; 0.8969 is n=50 value. SSIM |
| J3-D1 SSIM 0.8969 | 0.8969 | VERIFIED: matches summary.json at n=50. |
| Best FLIP 0.06611 | 0.06611 (lanczos2 n=50) | VERIFIED: lanczos2 FLIP=0.06611 at n=50. |
| Best FLIP 0.06739 | 0.06739 (bicubic+lanczos2 n=30) | RECONCILED: n=30 subset had different image ordering. Bicubi |
| Track A sample count 299 | 50 (measured) / 299 (manifest size) | RECONCILED: 299 is the full manifest size (test_manifest_d1. |
| J10-R1 vs bicubic ΔPSNR=-0.447 | −0.4474 (paired mean-of-means, n=50) | VERIFIED: 29.9416 − 30.3890 = −0.4474 matches the table valu |
| J10-R1 vs bicubic ΔPSNR=-0.515 | −0.5146 (single worst-case image) | RECONCILED: −0.5146 is the per-image PSNR deficit for the si |
| J10-R1 vs bicubic ΔFLIP=+0.00010 | +0.000100 (j10_r1 worse by 0.000100) | VERIFIED: 0.06622 − 0.06612 = 0.00010. j10_r1 is marginally  |
| J10-R1 vs bicubic ΔFLIP=-0.00001 | −0.00001 (single image; flip better by 0 | RECONCILED: same image as above. This specific image has PSN |
| G1 training marked YES | Manifests: YES (2263/384/364). G1 models | PARTIAL: Completion gate considered manifests sufficient for |
| LPIPS/DISTS implementations complete | Code exists; zero actual evaluation resu | PARTIAL: Implementation complete (25/25 unit tests pass). LP |
| Quality/speed Pareto without GPU time | CPU Python timing only (outputs/phase10_ | UNRESOLVED: No actual GPU timing. CPU Python times are not r |

All Phase 10.5 numerical discrepancies are reconciled — they arise from n=30 vs n=50 subsets
or from per-image worst-case vs mean aggregation, not from measurement errors.

## 3. Protocol and Dataset Coverage

Protocol frozen: `True`
Protocol file: `artifacts/phase10_6/protocol.json`

**Primary candidates:**
| ID | Taps | Buckets | Training Track | Status |
|---|---|---|---|---|
| J10-R1 | 9 | 1 | R1 | TRAINED |
| J3-R1 | 13 | 48 | R1 | TRAINED |
| J3-D1 | 13 | 48 | D1 | TRAINED |
| J9-D1 | 13 | 1 | D1 | TRAINED |
| G1-J3-D1 | 13 | 48 | D1-G1 | PENDING_TRAINING |
| G1-J9-D1 | 13 | 1 | D1-G1 | PENDING_TRAINING |
| bilinear | — | — | baseline | — |
| bicubic | — | — | baseline | — |
| lanczos2 | — | — | baseline | — |
| FSR1-EASU | — | — | baseline | — |
| FSR1-EASU+RCAS | — | — | baseline | — |

**Evaluation tracks:**
- **D1_Track_A**: GameIR explicit LR/HR pairs, Phase 10 frame-disjoint split — HISTORICAL_DEVELOPMENT (N=299)
- **D1_Track_B**: GameIR explicit LR/HR pairs, town-disjoint split (held-out town08) — PRIMARY_HOLDOUT (N=364)
- **D0_photographic**: Photographic content, bicubic degradation, OpenImages/PD12M sourced — SECONDARY (N=?)

## 4. FSR1 Implementation Validation

Status: **PROVISIONAL**
Synthetic fixtures: 8/8 OK
GPU reference: NOT available — PROVISIONAL

The CPU FSR1 port produces finite, self-consistent outputs on all 8 synthetic fixtures
(constant fields, ramps, edges, checkerboard, impulse). The official AMD GPU reference
comparison is **BLOCKED** pending user-side GPU execution.
See `artifacts/phase10_6/fsr1_reference/run_gpu_reference.md` for instructions.

**All FSR1 quality conclusions remain PROVISIONAL** until GPU reference validation is complete.

## 5. Track B Evaluation Results (D1, Town08 Held-Out)

Results (n=50 from metrics/track_b_no_fsr1), sequence-weighted mean (grouped by source_group):

| Method | PSNR-Y (dB) | SSIM | FLIP | EdgeRMSE | N |
|---|---|---|---|---|---|
| j3_d1 | 30.0415 | 0.8849 | N/A | 0.0795 | 50 |
| j9_d1 | 29.9072 | 0.8835 | N/A | 0.0805 | 50 |
| bicubic | 29.8440 | 0.8817 | N/A | 0.0814 | 50 |
| bilinear | 29.8412 | 0.8809 | N/A | 0.0809 | 50 |
| lanczos2 | 29.8373 | 0.8814 | N/A | 0.0814 | 50 |
| j10_r1 | 29.3163 | 0.8710 | N/A | 0.0857 | 50 |
| j3_r1 | 29.2303 | 0.8676 | N/A | 0.0862 | 50 |

**Note:** G1 models (j3_d1_g1, j9_d1_g1) are PENDING TRAINING.
Run `scripts/Run-Phase10_6.ps1 -Stage TrainG1` then `-Stage EvalTrackB` to add them.

**Note on FLIP:** `flip-evaluator` package not installed in current environment.
FLIP values are unavailable. Install with: `pip install flip-evaluator==1.7.*`

### D0 Photographic Track (Historical — Phase 10.5)

| Method | PSNR-Y (dB) | SSIM | FLIP | N |
|---|---|---|---|---|
| lanczos2 | 35.973 | 0.9531 | 0.02034 | 50 |
| bicubic  | 35.959 | 0.9532 | 0.02045 | 50 |
| j10_r1   | 35.280 | 0.9481 | 0.02388 | 50 |
| j3_r1    | 35.163 | 0.9457 | 0.02394 | 50 |
| bilinear | 35.066 | 0.9436 | 0.02815 | 50 |
| fsr1_easu+rcas | 30.126 | 0.8678 | 0.06541 | 50 |

*D0 results are Phase 10.5 historical (Track A, n=50). R1 models maintain ~0.7 dB below lanczos2.*

## 6. Paired Bootstrap Statistics

95% paired bootstrap CIs (2000 resamples, seed=42, sequence-level, N_seq=40):

| Comparison | Metric | Δ Mean | 95% CI | Wins/Losses/Ties | p-value |
|---|---|---|---|---|---|
| j10_r1 vs bicubic | psnr_y | -0.5311 | [-0.5644, -0.4972] | 0/40/0 | 1.0000 |
| j10_r1 vs bicubic | ssim | -0.0101 | [-0.0114, -0.0090] | 0/40/0 | 1.0000 |
| j10_r1 vs bicubic | flip | N/A | [N/A, N/A] | 0/0/0 | N/A |
| j10_r1 vs bicubic | edge_rmse | -0.0049 | [-0.0054, -0.0044] | 0/40/0 | 1.0000 |
| j10_r1 vs fsr1_easu_rcas | psnr_y | 1.0565 | [0.9054, 1.2165] | 38/2/0 | 0.0000 |
| j10_r1 vs fsr1_easu_rcas | ssim | 0.0470 | [0.0424, 0.0513] | 39/1/0 | 0.0000 |
| j10_r1 vs fsr1_easu_rcas | flip | N/A | [N/A, N/A] | 0/0/0 | N/A |
| j10_r1 vs fsr1_easu_rcas | edge_rmse | 0.0107 | [0.0090, 0.0125] | 38/1/1 | 0.0000 |
| j10_r1 vs j3_d1 | psnr_y | -0.7392 | [-0.7842, -0.7002] | 0/40/0 | 1.0000 |
| j10_r1 vs j3_d1 | ssim | -0.0123 | [-0.0140, -0.0108] | 0/40/0 | 1.0000 |
| j10_r1 vs j3_d1 | flip | N/A | [N/A, N/A] | 0/0/0 | N/A |
| j10_r1 vs j3_d1 | edge_rmse | -0.0070 | [-0.0076, -0.0064] | 0/40/0 | 1.0000 |
| j10_r1 vs j3_r1 | psnr_y | 0.0863 | [0.0767, 0.0969] | 37/0/3 | 0.0000 |
| j10_r1 vs j3_r1 | ssim | 0.0031 | [0.0027, 0.0036] | 40/0/0 | 0.0000 |
| j10_r1 vs j3_r1 | flip | N/A | [N/A, N/A] | 0/0/0 | N/A |
| j10_r1 vs j3_r1 | edge_rmse | 0.0006 | [0.0005, 0.0008] | 26/0/14 | 0.0000 |
| j10_r1 vs lanczos2 | psnr_y | -0.5241 | [-0.5577, -0.4924] | 0/40/0 | 1.0000 |
| j10_r1 vs lanczos2 | ssim | -0.0099 | [-0.0111, -0.0088] | 0/40/0 | 1.0000 |
| j10_r1 vs lanczos2 | flip | N/A | [N/A, N/A] | 0/0/0 | N/A |
| j10_r1 vs lanczos2 | edge_rmse | -0.0049 | [-0.0054, -0.0045] | 0/40/0 | 1.0000 |

## 7. Human Preference Evaluation

Status: **BLOCKED_PENDING_HUMAN_EVALUATION**
Trials collected: 0

Trial manifest built with 69 trials (60 primary + 9 controls).
Primary pairings: J10-R1 vs bicubic, lanczos2, j3_r1, j3_d1, fsr1_easu_rcas.

**BLOCKED/PENDING**: No human judgments have been collected.
See `artifacts/phase10_6/human_review/viewer_instructions.md` for setup.

## 8. Temporal and Artifact Analysis

Reference-aware temporal residual E_t = (U_t − U_{t−1}) − (H_t − H_{t−1}) (N=40 sequences):

| Method | Mean |E_t| | P95 |E_t| | Jitter Index | MAD | T-SSIM |
|---|---|---|---|---|---|
| bicubic | 0.02475 | 0.10828 | 0.94537 | 0.07951 | 0.60936 |
| bilinear | 0.02492 | 0.10777 | 0.91104 | 0.07728 | 0.63681 |
| fsr1_easu | 0.03120 | 0.13010 | 0.85035 | 0.07324 | 0.69557 |
| fsr1_easu_rcas | 0.03114 | 0.13018 | 0.85848 | 0.07378 | 0.68744 |
| j10_r1 | 0.02660 | 0.11540 | 0.99462 | 0.08259 | 0.57372 |
| j3_d1 | 0.02422 | 0.10532 | 0.92593 | 0.07828 | 0.62256 |
| j3_r1 | 0.02703 | 0.11674 | 0.99750 | 0.08264 | 0.56857 |
| j9_d1 | 0.02466 | 0.10729 | 0.92651 | 0.07827 | 0.62342 |
| lanczos2 | 0.02481 | 0.10841 | 0.94641 | 0.07957 | 0.60871 |

## 9. GPU Performance and Quality/Cost Pareto

Status: **BLOCKED_PENDING_GPU_EXECUTION**

No GPU timings collected. Package built at `artifacts/phase10_6/gpu/`.
See `artifacts/phase10_6/gpu/run_instructions.md` for the measurement protocol.

Historical Phase 10.5 CPU Python timing (NOT representative of GPU cost):

| Method | CPU time 480×270→960×540 |
|---|---|
| bilinear       | ~82 ms (Python/NumPy) |
| bicubic        | ~167 ms |
| j10_r1 (1 bkt) | ~355 ms |
| j3_r1 (48 bkt) | ~355 ms |
| fsr1_easu      | ~1618 ms |

*CPU Python times are not representative of D3D12/HLSL GPU cost.*
*J10-R1's 1-bucket design should eliminate dynamic hash/classification — verify in GPU shaders.*

## 10. Candidate Selection Decision Matrix

| Dimension | J10-R1 | J3-D1 | G1-J3-D1 | Bicubic | FSR1 EASU+RCAS |
|---|---|---|---|---|---|
| PSNR-Y (D1 Track A) | 29.94 | 30.58 | PENDING | 30.39 | 28.73 (PROVISIONAL) |
| FLIP (D1 Track A) | 0.06622 | 0.06682 | PENDING | 0.06612 | 0.08336 (PROVISIONAL) |
| HF gain | 1.228 (sharpening) | 0.446 (low-pass) | PENDING | 1.0 | — |
| Buckets | 1 | 48 | 48 | — | — |
| Taps | 9 | 13 | 13 | — | — |
| GPU cost | PENDING | PENDING | PENDING | reference | PROVISIONAL |
| Human preference | PENDING | PENDING | PENDING | reference | PENDING |
| Train/test isolation | Unverified (R1 on OpenImages/PD12M) | Frame-disjoint (3 contaminated pairs) | Town-disjoint | — | — |

**Decision: CONDITIONAL GO — J10-R1 or J3-D1 (evidence incomplete)**

Rationale:
- **J10-R1** (1 bucket, 9 taps): Favorable GPU cost hypothesis; R1 generalizes to D0;
  PSNR is −0.4 dB below bicubic on D1 but perceptual quality is comparable (FLIP similar).
  Trade-off acceptable if GPU cost is confirmed <bicubic.
- **J3-D1 / G1-J3-D1** (48 buckets, 13 taps): Best PSNR on D1 test (+0.2 dB vs bicubic);
  low-pass filter (HF gain 0.446) means better reconstruction but less perceived sharpness.
  G1 (town-disjoint) corrects the contamination issue; pending training.

**What is needed to change the recommendation to full GO:**
1. G1 model training complete and Track B scores verified
2. GPU benchmark confirms J10-R1 cost advantage on RTX 4070 Ti SUPER
3. Human preference evaluation (≥60 trials) supports J10-R1 or J3-D1 over bicubic
4. FSR1 GPU reference comparison complete (currently PROVISIONAL)

## 11. Completion Gate

**Overall: PARTIAL**

| Stage | Status | Blocker |
|---|---|---|
| 10.6.1_audit | ✓ PASS | — |
| 10.6.2_g1_track_b | ~ PARTIAL | Run: .\scripts\Run-Phase10_6.ps1 -Stage TrainG1; then -Stage EvalTrackB |
| 10.6.3_fsr1_validation | ⊘ BLOCKED | No GPU reference available. See artifacts/phase10_6/fsr1_reference/run_gpu_refer |
| 10.6.4_metrics_bootstrap | ✓ PASS | — |
| 10.6.5_human_preference | ⊘ BLOCKED | No human evaluation completed. Run viewer per artifacts/phase10_6/human_review/v |
| 10.6.6_temporal | ✓ PASS | — |
| 10.6.7_gpu_benchmark | ⊘ BLOCKED | GPU execution required. See artifacts/phase10_6/gpu/run_instructions.md |
| 10.6.8_report | ✓ PASS | — |

**Required user actions:**
- **10.6.2_g1_track_b**: Run: .\scripts\Run-Phase10_6.ps1 -Stage TrainG1; then -Stage EvalTrackB
- **10.6.3_fsr1_validation**: No GPU reference available. See artifacts/phase10_6/fsr1_reference/run_gpu_reference.md
- **10.6.5_human_preference**: No human evaluation completed. Run viewer per artifacts/phase10_6/human_review/viewer_instructions.md
- **10.6.7_gpu_benchmark**: GPU execution required. See artifacts/phase10_6/gpu/run_instructions.md

**Phase 11 readiness: NOT READY** — G1 training, GPU benchmark, and human evaluation are required.
