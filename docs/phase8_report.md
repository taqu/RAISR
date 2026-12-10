# Phase 8 report: algebraic hash classification

## 1. Result in one paragraph
Transcendental-free classification (angle by sector tests, strength and coherence by squared inequalities with offline-transformed thresholds) is implemented, mathematically
validated on the CPU, and validated at tensor level and full-image level on one GPU (RTX 4060 Ti). **No speedup was measured.** On the only executable model (the golden
J0-shaped *stand-in*), every variant is within +-0.3% of H0. Production approval remains **BLOCKED**. Evidence level reached: **A** (mathematical classification validated) plus
**partial C** (GPU tensor and full-image hash/reconstruction on a stand-in). No level D/E claim.

## 2. What exists
`src/raisr/phase8/` (references, classifiers, bounds, fixtures, shader config), `shaders/RAISR{Angle,Strength,Coherence}Classification.hlsli`, `RAISRFastHash.hlsli`, `RAISRHashDegeneracy.hlsli`,
`Phase8TensorClassify.hlsl`, tools (`generate_phase8_hash_config`, `compile_phase8_variants`, `run_phase8_gpu`, `run_phase8_pipeline`), experiments (`run_tensor_validation`, `run_readiness_audit`),
`scripts/Run-Phase8GpuValidation.ps1`, 123 passing unit tests (phase7 + phase8). Variants: H0, H1, H2, H3, H4, H5 (angle-only, needs 1 strength and 1 coherence bin). **H6 not implemented** (no deviation outside the derived bounds justified a hybrid). **H7**: angle implementation B0 (branches) and B1 (selects) exist, bit-identical on the GPU; B2-B4 and lookup tables not implemented and not benchmarked.

## 3. Correctness
* CPU: FP64 algebraic classifiers are exactly equivalent to the reference; FP32 deviations all lie inside derived bounds (`docs/hash_boundary_behavior.md`). 0 unexplained.
* GPU tensor level: algebraic angle bit-reproducible CPU<->GPU; no deviation outside bounds.
* GPU full image (37 images, 29,485 px): H2/H3 hash-identical to H0; H1/H4 differ in 8 px, all explained (reference-side).
* Reconstruction vs H0 (same coefficients): H2/H3 identical on 37/37 images; H1/H4 identical on 35/37, max abs difference 6.6e-2, mean abs 2.4e-6, min PSNR 56.7 dB. This is variant-vs-H0 difference, **not** quality against ground truth (no HR dataset available).

## 4. Static shader cost (DXIL, **not** hardware measurements)
H4 contains 0 `atan`, 0 `sqrt`, 0 `fdiv`; H0 contains atan 1, sqrt 3, fdiv 2 for the adaptive 48-hash shader. H1 removes atan only, H3 removes the coherence square roots; H2 keeps sqrt because coherence still needs it. 48/48 compile variants built.

## 5. Hardware benchmark (RTX 4060 Ti, golden stand-in, 1920x1080 LR, rgba32f, debug layer **off**, warm-up 100, 500 iterations, 5 interleaved repetitions)
Medians 0.655-0.657 ms for all variants and workloads (constant, ramp, smooth noise, zoneplate, white noise); speedup 0.997-1.002; run-to-run spread <= 0.62% (all stable). **Conclusion: no measurable change.**
Timing is also identical across workloads whose hash divergence differs strongly (1 to 8 distinct hashes per 8x8 group), so on this model the dispatch is not limited by hash arithmetic or divergence; I did not profile further, so the actual bound is unidentified. rgba16f/rgba8 output benchmarks were not run (the runner supports `--format` but it was not executed). Only one GPU, one driver, one model shape.

## 6. Not done / blocked
Frozen J0/J3/J7/J9/J10 and thresholds (missing); sparse D13 GPU loader (not implemented); Phase 6 baseline (missing); H6; B2-B4; rgba16f/8 benchmarks; the hash-only benchmark for 8x1x1 H5 on a derived stand-in (not run); a threshold-aware randomized CPU run (the random generator is angle-boundary-only); full `pytest` suite (not re-run this phase, only tests/unit/phase7 and phase8: 123 passed). Debug-dump bins reflect the reference path, so variant bins are decoded from the hash.
The J9/J10 sizes in `docs/phase7_report.md` predate the non-adaptive bypass fix and are stale.

## 7. Decision
Select H0 as the production hash. H4 is mathematically sound but offers no measured benefit on available evidence and adds 8 explained angle-bin differences per ~29k px. Revisit with frozen models, a sparse loader and a slower target GPU.
