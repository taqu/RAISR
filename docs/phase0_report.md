# Phase 0 report

Date of runs: 2026-12-08. Environment: Windows 11, Python 3.14.9 (uv-managed; project requires >= 3.11),
NumPy 2.5.5, SciPy 1.18.1, scikit-image 0.26.0; CPU Intel64 Family 6 Model 183 (32 logical CPUs), OpenBLAS 0.3.34
(SkylakeX kernels); no thread env vars set.

## 1. Implementation summary
Complete CPU reference in `src/raisr` plus the scalar oracle `reference/scalar.py`, CLI (`prepare`, `train`,
`upscale`, `evaluate`, `inspect`), tools (`generate_synthetic`, `prepare_dataset`, `inspect_model`, `make_golden`),
`benchmarks/benchmark_cpu.py`, docs, 67 tests. Linux was not available; paths are `pathlib`-based and no
Windows-only calls are used, but **Linux execution was not verified**.

## 2. Algorithm coverage
All "In Scope" items of the Phase 0 spec are implemented (see README). Out-of-scope items (HLSL, LR-domain filters,
symmetry compression, FP16/int quantization, ...) are not present. Filter-bank symmetry augmentation from the
paper (§IV-B) is deliberately not implemented.

## 3. Repository changes
New: `pyproject.toml`, `uv.lock`, `configs/`, `src/raisr/`, `reference/`, `tools/`, `tests/` (incl.
`tests/fixtures/golden/`), `benchmarks/`, `docs/*`, `datasets/README.md`, `models/README.md`; `.gitignore` extended.
Additions beyond the suggested tree: `dataset.py`, `synthetic.py`, `evaluation.py`, `model_inspect.py`,
`tools/make_golden.py`, `configs/exp_e3_tikhonov.toml`, `configs/exp_e4_dc.toml`. `docs/work/*` untouched.

## 4. Differences from the paper
No symmetry reduction; initial interpolation bilinear (paper's SISR experiments use bicubic); no sharpening layers;
Census weight mappings, thresholds, Gaussian sigma, gradient operator, type mapping, back-projection operators are
decisions where the paper is silent (docs/algorithm.md). Strength uses lambda1 as in Alg. 1 (text mentions sqrt).

## 5. Configuration decisions
See `configs/original_x2.toml` (every value explicit). Notable: sigma 1.5; strength thresholds `[2e-4, 2e-3]`
(unvalidated on natural images); coherence `[0.25, 0.5]`; `min_samples = 1000`; flat epsilon 1e-12.

## 6. Test results
`uv run pytest`: **67 passed** (6.8 s) incl. canonical 24x3x3x4x11x11 / 864-filter train-save-load-infer test and
scalar-vs-vectorized golden comparison. Covers color, interpolation, gradients, tensor/eigen (vs `eigh`),
exhaustive hash mapping, pixel phase across crops/tiles, accumulation (batched vs scalar), checkpoint save/restore/
rejection/resume (resumed training equals uninterrupted), solvers (known filter recovery, regularization, singular,
DC, fallback levels), tile independence, Census, model round trip/rejection, dataset split/pairing, CLI errors.
Not tested: Linux; very large images in tests; JPEG-specific color management.

## 7. Training results (synthetic only)
Dataset: 150 deterministic synthetic images (96x96 and 16x16 / 74x62 variants), seeded image-level split
120 / 15 / 15 (train/val/test). Canonical config, 120 training images: 414,128 accepted samples,
129,760 rejected border samples, all 864 buckets non-empty (min 35, median 183, max 32,206 samples) but only
**45 / 864 filters have >= 1000 samples**, so 156 use pooled angle+strength+type and 663 pooled angle+type fallback;
none use global/identity. Every filter is rank-deficient (expected, algorithm.md §5). Training took ~16 s
(wall, incl. startup). Training peak memory was not measured; the dense accumulator is 97.3 MiB (+ one 20k-sample batch).
This is *not* a full-scale natural-image baseline.

## 8. Image quality evaluation (15 synthetic test images, canonical model, border 8)
Luma, border-cropped / full:

| Exp | Method | PSNR border | PSNR full | SSIM border |
|---|---|---|---|---|
| E0 | bilinear | 23.379 | 23.933 | 0.8260 |
| E1 | bicubic | 24.551 | 25.061 | 0.8633 |
| E2 | RAISR raw, unconstrained | 27.532 | 26.774 | 0.8906 |
| E3 | RAISR, Tikhonov alpha=1e-6 rel. | 27.543 | 26.797 | 0.8913 |
| E4 | RAISR, DC-constrained | 27.568 | 26.788 | 0.8910 |
| E5 | structure blend (on E2) | 26.456 | 26.547 | 0.8863 |
| E6 | Hamming blend (on E2) | 26.330 | 26.711 | 0.8964 |
| E7 | back projection x3 (on E2) | 27.803 | 27.015 | 0.8963 |

Observations (not claims about natural images): raw RAISR gains ~3 dB over bicubic on this synthetic family.
The two blends lower PSNR but raise (Hamming) SSIM and reduce overshoot: on a vertical step edge, over/undershoot
vs. ground truth was 0.047/0.066 (raw) and 0.007/0.007 (Hamming), vs 0.014 (bicubic); the structure blend did not
reduce it on that image. Constant images are reproduced exactly by all methods (the unconstrained filters' sums are
within 0.995-1.012). Color boundaries: RAISR RGB error is *worse* than bicubic (RMSE 0.073 vs 0.066) because only
luma is filtered and chroma is bilinear. Test images share the generator family with training data, so the gain is
optimistic. DC/Tikhonov differences vs E2 are within ~0.04 dB — not meaningful here. E2..E7 used one trained model
per solver and identical other parameters. Artifacts: `outputs/eval_canon/` (+ `eval_e3_tikhonov`, `eval_e4_dc`),
not committed.

## 9. CPU benchmark (median of 3, 1 warm-up, raw filtering + Hamming blend + 1 BP iteration, decode/encode excluded)

| LR -> HR | pipeline median [s] | min | p95 | MP/s | traced peak MiB |
|---|---|---|---|---|---|
| 640x360 -> 1280x720 | 1.021 | 1.008 | 1.038 | 0.90 | 204 |
| 960x540 -> 1920x1080 | 1.988 | 1.838 | 1.991 | 1.04 | 461 |
| 1920x1080 -> 3840x2160 | 6.789 | 6.720 | 6.985 | 1.22 | 1616 |

Largest stage (1080p->4K, median ms): patch extraction + filter gather 3026, hash quantization 1005,
adaptive filtering 720, census 644, structure tensor 517, color reconstruction 389, back projection 210,
interpolation 127, color conversion 72, gradients 70. Full per-stage min/median/p95/total in
`outputs/benchmark.json` (regenerate with the command in README). CPU timings carry no GPU claim.

## 10. Numerical validation
Scalar vs vectorized: gradients, tensor, eigenvalues, strength, coherence agree to 1e-12 on random data; hashes,
pixel types, filter ids, Census descriptors exact; filtered luma within 1e-10; golden test (canonical model shape,
20x24 HR) passes for both backends with FP32 output at atol/rtol 1e-5. Analytical eigenvalues match
`numpy.linalg.eigh` (1e-10/1e-8). Identity filters reproduce the initial image (<= 1e-7); DC filters have
coefficient sum error <= 1e-10 and preserve a constant image. No NaN/inf in coefficients or outputs in any run.
Golden data: `tests/fixtures/golden/` (17 files; generator refuses to overwrite without `--force`).

## 11. Memory
Accumulator 97.3 MiB (canonical). Inference at 1080p->4K: ~1.6 GiB tracemalloc peak (features are full-image
float64; only filtering is tiled). Training memory was not profiled.

## 12. Known issues / limitations
* No natural-image training/evaluation; thresholds unvalidated; baseline not frozen.
* Sparse buckets dominate with a small dataset (819/864 filters pooled); `min_samples` should be revisited with real data.
* CPU speed ~1 MP/s (NumPy); patch gather dominates. Whole-image features limit memory scaling at 4K.
* `benchmark` peak memory uses tracemalloc (NumPy allocations only).
* Scalar backend only practical on tiny images. Linux unverified. Angle bin boundaries have an inherent discontinuity
  at 0/pi (handled deterministically via `B` snapping, but inputs within ~1e-12 relative of the boundary may differ
  between BLAS/SciPy builds).
* Hamming/structure blending reduced PSNR in these runs; the paper's mappings are unspecified, so tuning
  (`hamming_max`, `lcc_saturation`, `census_threshold`) is open.

## 13. Recommended next steps for Phase 1
1. Train/evaluate on DIV2K (+ Set5/14, BSD100, Urban100) to freeze the E2 baseline; calibrate thresholds
   from feature quantiles; revisit `min_samples`.
2. Evaluate unquantized variants separately: bicubic initial image (paper VI-A) and gradient operator.
3. Introduce LR-domain polyphase filters (`filter_domain = "lr"`) with the same degradation, features and metrics,
   keeping this HR path as the reference; reuse golden data format.
4. Consider chroma handling for saturated boundaries.
