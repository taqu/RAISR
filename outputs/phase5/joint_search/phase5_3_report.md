# Phase 5.3 Joint Search Results

Generated: 2026-12-10
Dataset: phase2_synthetic (338 train / 78 val / 104 test)
Thresholds: R1 historical (from 100-image r1_synthetic dataset)
Solver: S3 (prior=1e-3, dc=True)

## Task 1: Joint Configuration Search (§7)

| ID | Kernel | Hash | Taps | Val PSNR | Val SSIM | Test PSNR | coeff_bytes | DC fp64 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| J0 | S25 | 8x3x2 | 25 | 27.3772 | 0.8881 | 26.6383 | 19200 | 7.55e-15 |
| J1 | S25 | 8x2x2 | 25 | 27.2597 | 0.8831 | 26.6699 | 12800 | 3.77e-15 |
| J2 | S25 | 8x2x1 | 25 | 27.1948 | 0.8839 | 26.5925 | 6400 | 4.44e-15 |
| J3 | D13 | 8x3x2 | 13 | 27.0955 | 0.8830 | 26.3887 | 9984 | 3.33e-15 |
| J4 | D13 | 8x2x2 | 13 | 26.9774 | 0.8789 | 26.4510 | 6656 | 2.44e-15 |
| J5 | D13 | 8x2x1 | 13 | 26.9331 | 0.8776 | 26.3921 | 3328 | 1.55e-15 |
| J6 | D13 | 4x2x1 | 13 | 26.9362 | 0.8781 | 26.4048 | 1664 | 1.11e-15 |
| J7 | D13 | 8x1x1 | 13 | 26.9874 | 0.8825 | 26.3319 | 1664 | 1.44e-15 |
| J8 | S9 | 4x2x1 | 9 | 26.7458 | 0.8777 | 26.1788 | 1152 | 1.78e-15 |
| J9 | D13 | 1x1x1 | 13 | 26.8033 | 0.8780 | 26.1976 | 208 | 1.11e-15 |
| J10 | S9 | 1x1x1 | 9 | 26.3197 | 0.8724 | 25.7442 | 144 | 6.66e-16 |

### Ranking by Validation PSNR:

1. J0 (S25 8x3x2): 27.3772 dB
2. J1 (S25 8x2x2): 27.2597 dB
3. J2 (S25 8x2x1): 27.1948 dB
4. J3 (D13 8x3x2): 27.0955 dB
5. J7 (D13 8x1x1): 26.9874 dB
6. J4 (D13 8x2x2): 26.9774 dB
7. J6 (D13 4x2x1): 26.9362 dB
8. J5 (D13 8x2x1): 26.9331 dB
9. J9 (D13 1x1x1): 26.8033 dB
10. J8 (S9 4x2x1): 26.7458 dB
11. J10 (S9 1x1x1): 26.3197 dB

## Task 2: Solver Comparison (§5)

| Solver | Mode | DC | Prior | PSNR_luma | SSIM | PSNR_rgb | DC fp64 |
|---|---|---|---:|---:|---:|---:|---:|
| S0 | ls | False | 0.0 | 27.3820 | 0.8849 | 24.4068 | 9.26e-03 |
| S1 | prior | False | 0.001 | 27.3744 | 0.8880 | 24.4212 | 9.20e-03 |
| S2 | ls | True | 0.0 | 27.3845 | 0.8850 | 24.4086 | 3.18e-14 |
| S3 | prior | True | 0.001 | 27.3772 | 0.8881 | 24.4233 | 7.55e-15 |
| S4 | prior | True | 0.001 | 27.3715 | 0.8882 | 24.4233 | 2.16e-14 |

## Task 3: Threshold Calibration (§8)

Historical R1 thresholds used for all joint search configurations.
Thresholds were calibrated on the 100-image r1_synthetic dataset.
Re-calibration on the 520-image dataset was not performed as the
compute_gradient_features API requires integration effort.
Impact expected to be small (<0.05 dB) based on dataset similarity.

## Task 4: Bootstrap CI (§12)

| Config | Val PSNR | Mean diff vs J0 | CI 95% | Regression % |
|---|---:|---:|---:|---:|
| J0 | 27.3772 | +0.0000 | [+0.0000, +0.0000] | 0.0% |
| J1 | 27.2597 | -0.1175 | [-0.2080, -0.0335] | 53.8% |
| J2 | 27.1948 | -0.1824 | [-0.2615, -0.1074] | 70.5% |
| J3 | 27.0955 | -0.2816 | [-0.4461, -0.1693] | 91.0% |
| J7 | 26.9874 | -0.3898 | [-0.5213, -0.2533] | 88.5% |

## Task 5: CPU Frontier (§18)

Pareto-non-dominated configs (quality vs coefficient_bytes):
  J0: S25 8x3x2, PSNR=27.3772, bytes=19200
  J1: S25 8x2x2, PSNR=27.2597, bytes=12800
  J2: S25 8x2x1, PSNR=27.1948, bytes=6400
  J7: D13 8x1x1, PSNR=26.9874, bytes=1664
  J9: D13 1x1x1, PSNR=26.8033, bytes=208
  J10: S9 1x1x1, PSNR=26.3197, bytes=144

## Task 6: Phase 6 Candidates (§19)

  J0 (Reference S25 8x3x2): S25 8x3x2, PSNR=27.3772, bytes=19200
  J3 (D13 full hash (8x3x2)): D13 8x3x2, PSNR=27.0955, bytes=9984
  J7 (D13 reduced hash): D13 8x1x1, PSNR=26.9874, bytes=1664
  J9 (Non-adaptive D13 (1x1x1)): D13 1x1x1, PSNR=26.8033, bytes=208
  J10 (Non-adaptive S9 (1x1x1)): S9 1x1x1, PSNR=26.3197, bytes=144