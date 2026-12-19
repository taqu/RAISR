# Phase 10.6 Report: Perceptual Validation and Final Candidate Selection

Generated: 2026-12-19 UTC
Protocol version: 10.6.0 (frozen 2026-12-18T00:00:00Z)

## 1. Executive Summary

Phase 10.6 is a validation and final selection phase for the RAISR-inspired polyphase upscaler.
Phase 10.5 established baselines; Phase 10.6 adds:
- **Frozen evaluation protocol** with candidate hashes and metric specs (10.6.1)
- **Town-disjoint Track B evaluation** (10.6.2) — G1 models trained on towns 01–06, evaluated on held-out town08 (N=364)
- **FSR1 synthetic fixture validation** — CPU port consistency confirmed on 8/8 fixtures; GPU reference BLOCKED/PROVISIONAL (10.6.3)
- **Track B paired metrics** with bootstrap CIs on 364 town08 frames, all 11 methods (10.6.4)
- **Human preference package** — 6-pairing trial manifest built, evaluation PENDING (10.6.5)
- **Temporal analysis** on 40 sequences, 324 frame pairs, 11 methods (10.6.6)
- **GPU benchmark package** — BLOCKED pending D3D12 environment (10.6.7)

**Current recommendation: CONDITIONAL GO — leading candidates are G1-J9-D1 (1-bucket, low-cost) and G1-J3-D1 (48-bucket, best fidelity)**
G1 (town-disjoint) training is complete. Evidence is incomplete pending GPU benchmark, FSR1 GPU validation, and human evaluation.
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

Results (n=364, town08 held-out), sequence-weighted mean (grouped by source_group).
All 11 methods evaluated on N=364 frames. LPIPS and DISTS computed at ≤512 px (downsampled from 1920×1440) for tractable CPU evaluation; values are relative comparisons, not full-resolution absolutes.

| Method | PSNR-Y (dB) | SSIM | FLIP | EdgeRMSE | LPIPS↓ | DISTS↓ | N |
|---|---|---|---|---|---|---|---|
| j3_d1 | 29.1133 | 0.8712 | 0.0751 | 0.0806 | 0.02321 | 0.02848 | 364 |
| g1_j3_d1 | 29.0976 | 0.8715 | 0.0748 | 0.0808 | 0.02300 | 0.02808 | 364 |
| j9_d1 | 28.9908 | 0.8696 | 0.0762 | 0.0814 | 0.02380 | 0.02943 | 364 |
| g1_j9_d1 | 28.9831 | 0.8700 | 0.0756 | 0.0816 | 0.02349 | 0.02898 | 364 |
| bilinear | 28.9526 | 0.8668 | 0.0771 | 0.0815 | 0.02592 | 0.03170 | 364 |
| bicubic | 28.9052 | 0.8690 | 0.0750 | 0.0827 | 0.03577 | 0.03462 | 364 |
| lanczos2 | 28.8983 | 0.8688 | 0.0750 | 0.0826 | 0.02318 | 0.02810 | 364 |
| j10_r1 | 28.3741 | 0.8589 | 0.0752 | 0.0876 | 0.02349 | 0.02815 | 364 |
| j3_r1 | 28.2878 | 0.8558 | 0.0760 | 0.0882 | 0.02337 | 0.02861 | 364 |
| fsr1_easu | 27.3259 | 0.8112 | 0.0999 | 0.0977 | 0.05484 | 0.05824 | 364 |
| fsr1_easu_rcas | 27.3176 | 0.8119 | 0.0990 | 0.0983 | 0.05042 | 0.05404 | 364 |

**G1 models** (j3_d1_g1 / j9_d1_g1) trained on towns 01–06, tested on held-out town08. Town-disjoint split removes cross-town content contamination present in D1 training.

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

**Delta sign convention:** For higher-is-better metrics (PSNR-Y, SSIM): Δ = candidate − reference (positive = candidate better).
For lower-is-better metrics (FLIP, EdgeRMSE, LPIPS, DISTS): Δ = reference − candidate (positive = candidate better).
All deltas are therefore *benefit-oriented*: positive always means the candidate improved over the reference.
p-value is the fraction of bootstrap resamples where Δ ≤ 0 (i.e., candidate not better); p < 0.05 (*) indicates statistically significant benefit.
Non-significance does not imply equivalence. LPIPS/DISTS evaluated at ≤512 px.

95% paired bootstrap CIs (2000 resamples, seed=42, sequence-level, N_seq=40):

| Comparison | Metric | Δ Mean | 95% CI | Wins/Losses/Ties | p-value |
|---|---|---|---|---|---|
| g1_j3_d1 vs bicubic | psnr_y | 0.1924 | [0.1793, 0.2050] | 40/0/0 | 0.0000 * |
| g1_j3_d1 vs bicubic | ssim | 0.0025 | [0.0020, 0.0030] | 35/0/5 | 0.0000 * |
| g1_j3_d1 vs bicubic | flip | 0.0002 | [0.0000, 0.0004] | 3/1/36 | 0.0080 * |
| g1_j3_d1 vs bicubic | edge_rmse | 0.0019 | [0.0018, 0.0020] | 40/0/0 | 0.0000 * |
| g1_j3_d1 vs bicubic | lpips | 0.0128 | [0.0030, 0.0260] | 27/0/13 | 0.0000 * |
| g1_j3_d1 vs bicubic | dists | 0.0065 | [0.0025, 0.0116] | 28/0/12 | 0.0000 * |
| g1_j3_d1 vs fsr1_easu_rcas | psnr_y | 1.7800 | [1.6428, 1.9127] | 40/0/0 | 0.0000 * |
| g1_j3_d1 vs fsr1_easu_rcas | ssim | 0.0596 | [0.0557, 0.0635] | 40/0/0 | 0.0000 * |
| g1_j3_d1 vs fsr1_easu_rcas | flip | 0.0243 | [0.0227, 0.0259] | 40/0/0 | 0.0000 * |
| g1_j3_d1 vs fsr1_easu_rcas | edge_rmse | 0.0176 | [0.0162, 0.0190] | 40/0/0 | 0.0000 * |
| g1_j3_d1 vs fsr1_easu_rcas | lpips | 0.0274 | [0.0262, 0.0286] | 40/0/0 | 0.0000 * |
| g1_j3_d1 vs fsr1_easu_rcas | dists | 0.0260 | [0.0252, 0.0268] | 40/0/0 | 0.0000 * |
| g1_j3_d1 vs g1_j9_d1 | psnr_y | 0.1145 | [0.1016, 0.1274] | 40/0/0 | 0.0000 * |
| g1_j3_d1 vs g1_j9_d1 | ssim | 0.0015 | [0.0013, 0.0018] | 31/0/9 | 0.0000 * |
| g1_j3_d1 vs g1_j9_d1 | flip | 0.0009 | [0.0008, 0.0010] | 16/0/24 | 0.0000 * |
| g1_j3_d1 vs g1_j9_d1 | edge_rmse | 0.0008 | [0.0007, 0.0009] | 35/0/5 | 0.0000 * |
| g1_j3_d1 vs g1_j9_d1 | lpips | 0.0005 | [0.0003, 0.0006] | 6/0/34 | 0.0000 * |
| g1_j3_d1 vs g1_j9_d1 | dists | 0.0009 | [0.0007, 0.0011] | 18/0/22 | 0.0000 * |
| g1_j3_d1 vs j3_d1 | psnr_y | -0.0158 | [-0.0191, -0.0123] | 0/0/40 | 1.0000 |
| g1_j3_d1 vs j3_d1 | ssim | 0.0003 | [0.0001, 0.0004] | 0/1/39 | 0.0000 * |
| g1_j3_d1 vs j3_d1 | flip | 0.0003 | [0.0003, 0.0004] | 0/0/40 | 0.0000 * |
| g1_j3_d1 vs j3_d1 | edge_rmse | -0.0002 | [-0.0002, -0.0001] | 0/0/40 | 1.0000 |
| g1_j3_d1 vs j3_d1 | lpips | 0.0002 | [0.0002, 0.0003] | 0/0/40 | 0.0000 * |
| g1_j3_d1 vs j3_d1 | dists | 0.0004 | [0.0003, 0.0005] | 0/0/40 | 0.0000 * |
| g1_j9_d1 vs bicubic | psnr_y | 0.0779 | [0.0671, 0.0892] | 30/0/10 | 0.0000 * |
| g1_j9_d1 vs bicubic | ssim | 0.0009 | [0.0005, 0.0015] | 13/0/27 | 0.0000 * |
| g1_j9_d1 vs bicubic | flip | -0.0007 | [-0.0008, -0.0005] | 0/14/26 | 1.0000 |
| g1_j9_d1 vs bicubic | edge_rmse | 0.0011 | [0.0010, 0.0012] | 40/0/0 | 0.0000 * |
| g1_j9_d1 vs bicubic | lpips | 0.0123 | [0.0024, 0.0255] | 20/0/20 | 0.0000 * |
| g1_j9_d1 vs bicubic | dists | 0.0056 | [0.0017, 0.0108] | 15/1/24 | 0.0000 * |
| g1_j9_d1 vs fsr1_easu_rcas | psnr_y | 1.6655 | [1.5359, 1.7964] | 40/0/0 | 0.0000 * |
| g1_j9_d1 vs fsr1_easu_rcas | ssim | 0.0580 | [0.0542, 0.0619] | 40/0/0 | 0.0000 * |
| g1_j9_d1 vs fsr1_easu_rcas | flip | 0.0234 | [0.0218, 0.0250] | 40/0/0 | 0.0000 * |
| g1_j9_d1 vs fsr1_easu_rcas | edge_rmse | 0.0167 | [0.0155, 0.0180] | 40/0/0 | 0.0000 * |
| g1_j9_d1 vs fsr1_easu_rcas | lpips | 0.0269 | [0.0257, 0.0282] | 40/0/0 | 0.0000 * |
| g1_j9_d1 vs fsr1_easu_rcas | dists | 0.0251 | [0.0243, 0.0258] | 40/0/0 | 0.0000 * |
| g1_j9_d1 vs j10_r1 | psnr_y | 0.6090 | [0.5658, 0.6553] | 40/0/0 | 0.0000 * |
| g1_j9_d1 vs j10_r1 | ssim | 0.0111 | [0.0096, 0.0128] | 40/0/0 | 0.0000 * |
| g1_j9_d1 vs j10_r1 | flip | -0.0004 | [-0.0007, -0.0001] | 3/9/28 | 0.9900 |
| g1_j9_d1 vs j10_r1 | edge_rmse | 0.0060 | [0.0054, 0.0066] | 40/0/0 | 0.0000 * |
| g1_j9_d1 vs j10_r1 | lpips | 0.0000 | [-0.0003, 0.0003] | 5/4/31 | 0.4905 |
| g1_j9_d1 vs j10_r1 | dists | -0.0008 | [-0.0012, -0.0005] | 2/13/25 | 1.0000 |
| g1_j9_d1 vs j3_d1 | psnr_y | -0.1302 | [-0.1430, -0.1181] | 0/40/0 | 1.0000 |
| g1_j9_d1 vs j3_d1 | ssim | -0.0013 | [-0.0015, -0.0010] | 0/27/13 | 1.0000 |
| g1_j9_d1 vs j3_d1 | flip | -0.0006 | [-0.0007, -0.0005] | 0/2/38 | 1.0000 |
| g1_j9_d1 vs j3_d1 | edge_rmse | -0.0010 | [-0.0011, -0.0009] | 0/38/2 | 1.0000 |
| g1_j9_d1 vs j3_d1 | lpips | -0.0003 | [-0.0004, -0.0001] | 0/3/37 | 1.0000 |
| g1_j9_d1 vs j3_d1 | dists | -0.0005 | [-0.0007, -0.0003] | 1/10/29 | 1.0000 |
| j10_r1 vs bicubic | psnr_y | -0.5311 | [-0.5644, -0.4972] | 0/40/0 | 1.0000 |
| j10_r1 vs bicubic | ssim | -0.0101 | [-0.0114, -0.0090] | 0/40/0 | 1.0000 |
| j10_r1 vs bicubic | flip | -0.0003 | [-0.0005, -0.0001] | 0/4/36 | 0.9995 |
| j10_r1 vs bicubic | edge_rmse | -0.0049 | [-0.0054, -0.0044] | 0/40/0 | 1.0000 |
| j10_r1 vs bicubic | lpips | 0.0123 | [0.0027, 0.0263] | 24/0/16 | 0.0000 * |
| j10_r1 vs bicubic | dists | 0.0065 | [0.0022, 0.0119] | 24/1/15 | 0.0000 * |
| j10_r1 vs fsr1_easu_rcas | psnr_y | 1.0565 | [0.8838, 1.2162] | 38/2/0 | 0.0000 * |
| j10_r1 vs fsr1_easu_rcas | ssim | 0.0470 | [0.0426, 0.0512] | 39/1/0 | 0.0000 * |
| j10_r1 vs fsr1_easu_rcas | flip | 0.0238 | [0.0221, 0.0256] | 40/0/0 | 0.0000 * |
| j10_r1 vs fsr1_easu_rcas | edge_rmse | 0.0107 | [0.0089, 0.0125] | 38/1/1 | 0.0000 * |
| j10_r1 vs fsr1_easu_rcas | lpips | 0.0269 | [0.0255, 0.0285] | 40/0/0 | 0.0000 * |
| j10_r1 vs fsr1_easu_rcas | dists | 0.0259 | [0.0249, 0.0269] | 40/0/0 | 0.0000 * |
| j10_r1 vs j3_d1 | psnr_y | -0.7392 | [-0.7824, -0.6995] | 0/40/0 | 1.0000 |
| j10_r1 vs j3_d1 | ssim | -0.0123 | [-0.0140, -0.0108] | 0/40/0 | 1.0000 |
| j10_r1 vs j3_d1 | flip | -0.0002 | [-0.0005, 0.0001] | 3/7/30 | 0.8710 |
| j10_r1 vs j3_d1 | edge_rmse | -0.0070 | [-0.0077, -0.0064] | 0/40/0 | 1.0000 |
| j10_r1 vs j3_d1 | lpips | -0.0003 | [-0.0007, 0.0001] | 5/9/26 | 0.9085 |
| j10_r1 vs j3_d1 | dists | 0.0003 | [-0.0002, 0.0008] | 14/7/19 | 0.0965 |
| j10_r1 vs j3_r1 | psnr_y | 0.0863 | [0.0764, 0.0967] | 37/0/3 | 0.0000 * |
| j10_r1 vs j3_r1 | ssim | 0.0031 | [0.0027, 0.0036] | 40/0/0 | 0.0000 * |
| j10_r1 vs j3_r1 | flip | 0.0007 | [0.0006, 0.0008] | 4/0/36 | 0.0000 * |
| j10_r1 vs j3_r1 | edge_rmse | 0.0006 | [0.0005, 0.0008] | 26/0/14 | 0.0000 * |
| j10_r1 vs j3_r1 | lpips | -0.0001 | [-0.0002, -0.0000] | 0/0/40 | 0.9975 |
| j10_r1 vs j3_r1 | dists | 0.0005 | [0.0003, 0.0006] | 6/1/33 | 0.0000 * |
| j10_r1 vs lanczos2 | psnr_y | -0.5242 | [-0.5583, -0.4942] | 0/40/0 | 1.0000 |
| j10_r1 vs lanczos2 | ssim | -0.0099 | [-0.0110, -0.0088] | 0/40/0 | 1.0000 |
| j10_r1 vs lanczos2 | flip | -0.0003 | [-0.0005, -0.0001] | 0/4/36 | 0.9995 |
| j10_r1 vs lanczos2 | edge_rmse | -0.0049 | [-0.0054, -0.0045] | 0/40/0 | 1.0000 |
| j10_r1 vs lanczos2 | lpips | -0.0003 | [-0.0005, -0.0001] | 1/5/34 | 0.9975 |
| j10_r1 vs lanczos2 | dists | -0.0001 | [-0.0003, 0.0002] | 3/5/32 | 0.6860 |

## 7. Human Preference Evaluation

Status: **BLOCKED_PENDING_HUMAN_EVALUATION**
Trials collected: 0

Updated trial manifest: 69 trials (60 primary + 9 controls) covering 6 primary pairings:

| Pair | Purpose |
|---|---|
| J10-R1 vs G1-J9-D1 | Choose between lightweight fixed candidates |
| J10-R1 vs Bicubic | Sharpening vs classical baseline |
| G1-J9-D1 vs Bicubic | Low-pass reconstruction vs classical baseline |
| G1-J9-D1 vs G1-J3-D1 | Test whether 48-bucket adaptive classification adds value |
| J10-R1 vs FSR1 EASU+RCAS | vs game upscaling baseline (PROVISIONAL) |
| G1-J9-D1 vs FSR1 EASU+RCAS | vs game upscaling baseline (PROVISIONAL) |

**BLOCKED/PENDING**: No human judgments have been collected. This is a single-reviewer engineering pilot;
results will be labeled as such and not interpreted as population preference evidence.
See `artifacts/phase10_6/human_review/viewer_instructions.md` for setup and Japanese guide.

## 8. Temporal and Artifact Analysis

Reference-aware temporal residual E_t = (U_t − U_{t−1}) − (H_t − H_{t−1}) (N=40 sequences):

| Method | Mean |E_t| | P95 |E_t| | Jitter Index | MAD | T-SSIM |
|---|---|---|---|---|---|
| bicubic | 0.02475 | 0.10828 | 0.94537 | 0.07951 | 0.60936 |
| bilinear | 0.02492 | 0.10777 | 0.91104 | 0.07728 | 0.63681 |
| fsr1_easu | 0.03120 | 0.13010 | 0.85035 | 0.07324 | 0.69557 |
| fsr1_easu_rcas | 0.03114 | 0.13018 | 0.85848 | 0.07378 | 0.68744 |
| g1_j3_d1 | 0.02424 | 0.10556 | 0.93109 | 0.07861 | 0.61798 |
| g1_j9_d1 | 0.02465 | 0.10735 | 0.93158 | 0.07861 | 0.61981 |
| j10_r1 | 0.02660 | 0.11540 | 0.99462 | 0.08259 | 0.57372 |
| j3_d1 | 0.02422 | 0.10532 | 0.92593 | 0.07828 | 0.62256 |
| j3_r1 | 0.02703 | 0.11674 | 0.99750 | 0.08264 | 0.56857 |
| j9_d1 | 0.02466 | 0.10729 | 0.92651 | 0.07827 | 0.62342 |
| lanczos2 | 0.02481 | 0.10841 | 0.94641 | 0.07957 | 0.60871 |

### 8b. Synthetic Subpixel Motion Tests

Deterministic synthetic patterns with subpixel horizontal shifts (0 to 7/8 px, 8 steps).
Measures phase-response stability and DC preservation for all methods.

| Method | Thin-line phase std↓ | Checkerboard phase std↓ | Flat-field DC err↓ |
|---|---|---|---|
| bicubic | 0.01006 | 0.13759 | 0.00000 |
| fsr1_easu_rcas | 0.00790 | 0.00038 | 0.00000 |
| g1_j10_d1 | 0.00843 | 0.02577 | 0.00054 |
| g1_j3_d1 | 0.00927 | 0.04920 | 0.00031 |
| g1_j9_d1 | 0.00852 | 0.02276 | 0.00054 |
| j10_r1 | 0.01047 | 0.35082 | 0.00008 |
| j3_d1 | 0.00931 | 0.04962 | 0.00043 |
| lanczos2 | 0.00934 | 0.14314 | 0.00000 |

**Key findings:** J10-R1 shows high checkerboard phase instability (phase_std≈0.35) indicating
Nyquist-frequency aliasing under subpixel motion. G1 models (G1-J9-D1: 0.023, G1-J3-D1: 0.049)
are substantially more stable. FSR1 EASU+RCAS is most stable (0.0004) due to aggressive low-pass filtering.
All methods have zero overshoot/undershoot — no clipping artifacts.
Motion-compensated temporal analysis is not available (no optical flow in test dataset).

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

Leading candidates: **J10-R1** (1-bucket sharpening, lowest cost hypothesis), **G1-J9-D1** (1-bucket low-pass, town-disjoint),
**G1-J3-D1** (48-bucket adaptive, best fidelity). FSR1 values remain PROVISIONAL (CPU-port only).

| Dimension | J10-R1 | G1-J9-D1 | G1-J3-D1 | Bicubic | FSR1 EASU+RCAS |
|---|---|---|---|---|---|
| PSNR-Y Track B (N=364) | 28.3741 | 28.9831 | 29.0976 | 28.9052 | 27.3176 (PROV) |
| SSIM Track B | 0.8589 | 0.8700 | 0.8715 | 0.8690 | 0.8119 (PROV) |
| FLIP Track B | 0.0752 | 0.0756 | 0.0748 | 0.0750 | 0.0990 (PROV) |
| LPIPS Track B (≤512px) | 0.0235 | 0.0235 | 0.0230 | 0.0358 | 0.0504 (PROV) |
| PSNR-Y Track A (hist.) | 29.94 | N/A | N/A | 30.39 | 28.73 (PROV) |
| FLIP Track A (hist.) | 0.06622 | N/A | N/A | 0.06612 | 0.08336 (PROV) |
| HF gain | 1.228 (sharpening) | 0.498 (low-pass) | 0.474 (low-pass) | 1.0 (ref) | — |
| Buckets | 1 | 1 | 48 | — | — |
| Taps | 9 | 13 | 13 | — | — |
| Training isolation | R1/OpenImages (unverified) | Town-disjoint G1 | Town-disjoint G1 | — | — |
| GPU cost | PENDING | PENDING | PENDING | reference | PROVISIONAL |
| Human preference | PENDING | PENDING | PENDING | reference | PENDING |

**Decision: CONDITIONAL GO — G1-J9-D1 or J10-R1 (evidence incomplete)**

Rationale:
- **G1-J9-D1** (1 bucket, 13 taps, town-disjoint): Best balance of cost hypothesis and reconstruction quality among fixed-filter candidates.
  PSNR 28.9831 dB, beats bicubic (28.9052) by ~0.078 dB.
  HF gain ~0.50 (mild low-pass); better temporal stability than J10-R1; GPU cost pending.
- **J10-R1** (1 bucket, 9 taps, R1): Stronger sharpening (HF gain 1.228) may be preferred perceptually for game content.
  PSNR is 28.3741 (below bicubic) but FLIP is comparable. GPU cost likely lowest.
- **G1-J3-D1** (48 buckets, 13 taps): Best PSNR overall; adaptive classification adds cost and complexity.
  Bootstrap shows G1-J3-D1 vs G1-J9-D1 PSNR Δ=+0.11 dB [0.10, 0.13] — statistically significant but small.
  Preferred only if GPU cost of 48-bucket dispatch is acceptable.

**What is needed to change the recommendation to full GO:**
1. GPU benchmark confirms cost of J10-R1, G1-J9-D1, G1-J3-D1 on RTX 4070 Ti SUPER
2. Human preference pilot (≥60 trials) distinguishes J10-R1 vs G1-J9-D1 preference
3. FSR1 GPU reference comparison complete (currently PROVISIONAL)

## 11. Completion Gate

**Overall: PARTIAL**

| Stage | Status | Blocker |
|---|---|---|
| 10.6.1_audit | ✓ PASS | — |
| 10.6.2_g1_track_b | ✓ PASS | — |
| 10.6.3_fsr1_validation | ⊘ BLOCKED | No GPU reference available. See artifacts/phase10_6/fsr1_reference/run_gpu_refer |
| 10.6.4_metrics_bootstrap | ✓ PASS | — |
| 10.6.5_human_preference | ⊘ BLOCKED | No human evaluation completed. Run viewer per artifacts/phase10_6/human_review/v |
| 10.6.6_temporal | ✓ PASS | — |
| 10.6.7_gpu_benchmark | ⊘ BLOCKED | GPU execution required. See artifacts/phase10_6/gpu/run_instructions.md |
| 10.6.8_report | ✓ PASS | — |

**Required user actions:**
- **10.6.3_fsr1_validation**: No GPU reference available. See artifacts/phase10_6/fsr1_reference/run_gpu_reference.md
- **10.6.5_human_preference**: No human evaluation completed. Run viewer per artifacts/phase10_6/human_review/viewer_instructions.md
- **10.6.7_gpu_benchmark**: GPU execution required. See artifacts/phase10_6/gpu/run_instructions.md

**Phase 11 readiness: NOT READY** — G1 models trained and evaluated ✓; GPU benchmark and human evaluation still required.
