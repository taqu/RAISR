# Phase 1 report — direct LR-domain polyphase RAISR (CPU)

Date of runs: 2026-12-08. Environment: Windows 11, Python 3.14.9, NumPy 2.5.5, OpenBLAS (scipy-openblas 0.3.34),
Intel64 Family 6 Model 183, 32 logical CPUs. **Linux was not available; execution there is unverified.**
All data is synthetic (120 train / 15 test images from the Phase 0 `canon` dataset). Every number below was measured by
the commands named here; theoretical values are labelled **THEORETICAL**.

## 1. Implementation summary
New package `src/raisr/polyphase/` (config, coordinates, exact `Fraction` interpolation basis, support derivation,
filter conversion, model v2, LR/HR features, patches, multi-output accumulator, solver with pooled fallback, trainer,
calibration, inference scalar+vectorized, chroma, diagnostics, analysis), scalar oracle `reference/polyphase_scalar.py`,
CLI commands `convert-model`, `analyze-support`, `calibrate`, `compare-models`, `validate-conversion` (plus `train --thresholds`,
polyphase-aware `upscale/evaluate/inspect`), tools, `benchmarks/benchmark_polyphase.py`, configs, golden fixtures,
docs. Variants V0 (unchanged), V1 exact conversion, V2 direct LR training with HR features, V3 direct LR training with
shared LR features.

## 2. Phase 0 compatibility status
Phase 0 tests untouched and passing. One deliberate Phase 0 change: the angle of an exactly *isotropic* structure tensor
is now pinned to 0 (`structure_tensor.py`, `reference/scalar.py`); previously it was rounding noise, which golden testing
exposed (hash differed between scalar and vectorized on a Gaussian blob). Covered by a new test in
`tests/unit/test_features.py`; Phase 0 golden data still matches. Phase 0 models load and run; `load_model` rejects v2 files.

## 3. Mathematical conversion results
Exact `W = M_yᵀ K M_x` per phase. Validated against an independent scalar oracle (bilinear then HR filtering), the
Phase 0 runtime, odd sizes, 1×1 LR images and borders (`outputs/phase1/conversion/`).

## 4. Derived LR filter support
11×11 HR filter → **7×7** LR filter, offsets −3..+3 for both phases and axes (exact rational support). Smaller HR
filters: 3→3, 5→5, 1→3 (bilinear phase filter, asymmetric per phase). Bicubic / corner-aligned sources rejected.

## 5. Exact conversion error statistics (measured, 15 test images, V0 vs V1)
| quantity | value |
|---|---|
| coefficient-sum max error | 4.77e-15 |
| oracle max error | 2.22e-15 |
| runtime (Phase 0 vs converted) max / mean error | 4.44e-15 / 3.53e-16 |
V1 metrics are identical to V0 to all printed digits (luma PSNR 27.532, SSIM 0.8906).

## 6. Direct training results (test split, 15 images, border 8 px; `outputs/phase1/evaluation`)
| model | luma PSNR | luma SSIM | RGB PSNR | note |
|---|---|---|---|---|
| bilinear | 23.379 | 0.8260 | 21.822 | |
| bicubic | 24.551 | 0.8633 | 23.048 | |
| V0 original 11×11 | 27.532 | 0.8906 | 25.374 | reference |
| V1 exact 7×7 | 27.532 | 0.8906 | 25.374 | identical to V0 |
| V2 HR-hash 5×5 | 28.249 | 0.8860 | 26.254 | +0.72 dB, −0.0046 SSIM vs V0 |
| V2 HR-hash 7×7 | 27.238 | 0.8693 | 25.367 | |
| V3 LR-hash 5×5 | 27.139 | 0.8780 | 25.149 | −0.393 dB, −0.0126 SSIM vs V0 |
| V3 LR-hash 3×3 | 26.227 | 0.8894 | 24.027 | |
Training statistics (`outputs/phase1/training/`): V2 5×5 97,764 samples, 251/864 filters solved from their own bucket
(613 pooled over coherence); V3 5×5 109,540 samples, 420/864 own, 420 pooled over coherence, 24 pooled over
strength+coherence; no filter fell to bilinear. V3 has 4 filters (one hash × 4 phases) with zero samples. Max |coefficient|
V2 11.3, V3 35.5 (reference solver, **no regularization used**).

## 7. LR feature calibration (training split, 120 images, non-flat quantiles)
LR strength thresholds [7.29e-4, 9.29e-3], coherence thresholds [0.651, 0.919]; LR flat-pixel ratio 33.9 %.
Files: `outputs/phase1/calibration/` (thresholds.json, histograms, hash_occupancy.csv).

## 8. Hash occupancy
216 hashes. V3: median 245 samples/hash, max 37,018, 4 filters (1 hash) empty. V2: min 32, median 173, max 30,223 per
filter. Occupancy is highly skewed (a few angle/coherence cells dominate); this drives the pooling in §6.

## 9. Image quality comparisons
See §6 and `outputs/phase1/evaluation/report.md` (edge/flat RMSE, overshoot, per-image regressions). Edge RMSE: V0 0.0609,
V2-5×5 0.0578, V3-5×5 0.0651; flat RMSE: V0 0.0179, V2 0.0125, V3 0.0160. Largest per-image V3 regressions: `scene_06`
(−5.47 dB, SSIM −0.10), `scene_02_16x16`; 3×3 V3 on `checker_8` −11.9 dB.
**Not run:** V3 7×7, V3 with Tikhonov/DC solvers, a separate synthetic-pattern (§27) evaluation beyond the pattern images
already in the `canon` split (checker, edges, etc.), real photographs.

## 10. Phase artifact analysis
Phase-periodic error ratio (lower is better): bilinear 0.0064, V0 0.0142, V1 0.0142, V2-5×5 0.0098, V3-5×5 0.0113,
V3-3×3 0.0076. Block-boundary ratio: V0 1.768, V2-5×5 1.988, V3-5×5 1.873, V3-3×3 1.740. V3 5×5 shows less phase
periodicity than V0 but does not show fewer 2×2 block boundary artifacts. Per-phase error maps are in `phase_error_maps/`.

## 11. CPU benchmark results (measured; median of 3 runs after 1 warm-up; NumPy/BLAS, not an optimized kernel; total RGB pipeline excl. image I/O)
| LR size | V0 | V1 | V2 | V3 |
|---|---|---|---|---|
| 640×360 | 0.666 s (1.38 MP/s out) | 0.389 s (2.37) | 0.343 s (2.68) | **0.172 s (5.35)** |
| 960×540 | 1.509 s (1.37) | 0.875 s (2.37) | 0.777 s (2.67) | **0.376 s (5.51)** |
| 1920×1080 | 6.501 s (1.28) | 3.926 s (2.11) | 3.435 s (2.41) | **1.932 s (4.29)** |
Feature evaluations (measured): V1/V2 4 per LR pixel (HR features), V3 1 per LR pixel (e.g. 2,073,600 vs 8,294,400 at 1080p).
Per-stage min/median/p95 in `outputs/phase1/benchmarks/results.json`. Speed-ups are for this CPU implementation only.

## 12. Memory consumption (measured tracemalloc peak, MiB)
| LR size | V0 | V1 | V2 | V3 |
|---|---|---|---|---|
| 640×360 | 252 | 149 | 149 | 47 |
| 960×540 | 483 | 334 | 334 | 100 |
| 1920×1080 | 1591 | 1337 | 1337 | 396 |
Coefficient storage fp64: V0 816.75 KiB, V1 7×7 330.75 KiB, V2/V3 5×5 168.75 KiB (fp32 half). Analytic buffer table:
`memory_analysis.json` (V3 materializes no initial HR luma in the raw path; Census blending / back projection do).

## 13. Theoretical GPU operation counts (**THEORETICAL**, derived, not measured)
MACs per frame for luma filtering at 1080p-LR (output 4K): V0 11×11 1,003,622,400; V1 7×7 406,425,600; V2/V3 5×5
207,360,000. Per 2×2 block a polyphase thread loads T LR samples (not 4T) and 4T coefficients: 4× input reuse.
Feature-extraction work (not in the MAC figures) is 4× lower for V3 than V1/V2 — measured counts in §11.

## 14. Test results (measured)
`uv run pytest -q`: **182 passed** (Phase 0: 67 original + 1 new isotropic test; Phase 1: unit tests in
`tests/unit/polyphase/` — coordinates, support, conversion, features, accumulation, solver, layout, inference, model
dispatch, golden — and `tests/integration/test_poly_end_to_end.py`, incl. one `slow` canonical 216-hash layout test).
Golden fixtures `tests/fixtures/polyphase_golden/` come from the scalar V3 reference only; the generator refuses to
overwrite without `--force`. Integration smoke models are trained on 19 tiny images, so those tests assert sanity
(finite, 15–80 dB), not quality gains.

## 15. Provisional quality target status — **FAIL**
V3 5×5 vs V0 on the test split: ΔPSNR **−0.393 dB** (budget −0.2 dB) and ΔSSIM **−0.0126** (budget −0.005). Both limits
are exceeded. The protocol was not changed to make a model pass. For reference, V2 5×5 (not the variant the budget targets) is within
both limits: ΔPSNR +0.72 dB, ΔSSIM −0.0046.

## 16. Known limitations
- Synthetic data only; 120 training images; single random split; no confidence intervals.
- Likely, **not tested** causes of the V3 gap: coarser 3×3 LR feature window, quantile thresholds from 120 images, sparse
  hash buckets (only 420/864 filters own their bucket), 5×5 support narrower than the 7×7 an exact V0 conversion needs,
  unregularized fits (max |coef| 35).
- Census blending and back projection allocate HR buffers; benchmarks cover the raw path.
- Only ×2, bilinear, 2×2 phases. Windows only.

## 17. Unresolved issues
- Why V2 5×5 beats V0 while V3 5×5 does not has not been isolated (feature domain vs shared hash vs bucket sparsity).
- Experiments for V3 7×7, regularization (`tikhonov`/`dc`) and larger LR windows were not run in Phase 1.
- Block-boundary ratio of the learned models is higher than bilinear/bicubic.

## 18. Recommendations for Phase 2
Do not treat V3 5×5 as meeting the quality budget. Candidate paths: (a) use V1 (exact, identical quality) as the safe
HLSL target; (b) run V3 7×7 / larger feature window / regularized solvers on a larger, real-image dataset before
committing to V3; (c) V2-style per-phase hashes are costlier in features (4×) but were the best learned variant here.
Halo for V3 5×5 with a 3×3 window is 2 LR pixels; coefficient layout `weights[hash][tap][phase]` is already
GPU-friendly (one 4-vector per tap). Phase 2 was not started.
