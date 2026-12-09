# Phase 4 report — RAISR Studio (interim: headless slice)

**Status: PARTIAL. The runtime, baselines, headless application, evaluation and benchmark runner are implemented and tested on one GPU. The interactive Direct3D 12 / Dear ImGui viewer and most inspection tooling are NOT implemented, so the "Application Implementation Complete" and "GPU Application Validated" states of §50 are not reached.** Production approval stays blocked (synthetic-only evidence). No superiority claim is made.

## Implemented and tested
| Item | Evidence |
|---|---|
| `raisr_d3d12` library (Phase 3 infrastructure promoted, unchanged) | Phase 3 harness still builds; ctest 2/2 and 10 Phase 3 GPU pytest pass. |
| `raisr::Upscaler` runtime (nearest, bilinear, bicubic, RAISR), no GUI dependency | `runtime/include/raisr/Upscaler.h` |
| Baseline compute shaders | GPU vs `src/raisr/interpolation.py`: bilinear ≤ 6e-8, bicubic ≤ 1.2e-7, nearest exact (scene1); pytest on 3 images × 2 methods, odd sizes 1×1/7×1/13×17. |
| RAISR via the application | Bitwise identical to the Phase 3 harness on 12 fixture cases incl. adversarial (checker, siemens, zoneplate, dramp); ≤ 2e-5 vs the FP32 reference on non-adversarial cases. |
| Model compatibility refusal | Thresholds perturbed → exit 12, no output written. |
| Image I/O (WIC PNG/JPEG/BMP/TIFF, lossless `.npy`) | `studio_unit_tests` (round trips, corrupt/missing files rejected); PNG path through the CLI preserves 8-bit codes exactly. |
| Native metrics + Python parity | PSNR/MAE/RMSE/max for RGB and luma, border, per-phase; matches `evaluate_pair` within 1e-4 dB / 1e-6; perfect reconstruction → `"inf"`; SSIM Python-only. |
| Benchmark runner, TOML configs, artefacts | smoke suite (4 workloads), failure reporting (exit 1), invalid configs (exit 2). |
| Tests | C++ `studio_unit` (statistics, timestamp conversion, config parsing, metrics, patterns, image I/O) passes in ctest (3/3); 40 application pytest tests pass; full pytest suite: 353 passed. |

## Measured results (RTX 4060 Ti, driver 32.0.16.1088, compute queue, RGBA32F in/out, 100 warm-up / 500 measured, dispatch-only, debug layer off)
1920×1080 → 3840×2160, medians over five content patterns (`outputs/phase4/benchmarks/20261209_165254`, untracked):

| Method | Median ms (range over patterns) |
|---|---:|
| Nearest | 0.641 – 0.642 |
| Bilinear (manual) | 0.656 – 0.657 |
| Bicubic | 0.762 – 0.779 |
| RAISR V3 8×3×2 FP32 | 0.639 – 0.640 |

**Interpretation caveat (inference, not measured):** nearest, bilinear and RAISR share a ~0.64 ms floor. The logical traffic (132.7 MB output write + 33.2 MB input read) at 0.638 ms is ≈ 260 GB/s, close to this card's nominal memory bandwidth (≈ 288 GB/s, from the published specification, not measured here). The RGBA32F configuration is therefore most likely **store-bandwidth bound**, which hides arithmetic differences; these numbers must not be read as "RAISR costs the same as nearest-neighbour". RGBA16F/RGBA8 experiments (E7/E8), which would expose the arithmetic cost, are not implemented. This is consistent with the Phase 3 benchmark (0.638 ms), as expected for the same shader on the same queue.

## Not implemented (brief section → status)
* Win32 window, swap chain, direct queue, Dear ImGui UI, drag-and-drop, high-DPI (§9, §15) — **Not implemented**.
* Image viewer: pan/zoom, side-by-side/split/alternating, difference views, pixel grid, display sampling (§16–17) — **Not implemented**.
* Pixel/phase inspection, LR patch inspection, filter visualization (§18–19) — **Not implemented**.
* Feature/tensor/hash visualization and hash occupancy (§20–21) — **Not implemented** (Phase 3 debug shaders exist and are the intended source).
* Synthetic pattern generator UI (§22): only a benchmark-only native generator; evaluation fixtures remain the Python ones.
* Model manager (discovery, switching UI, reload), shader specialization cache, runtime shader compile/hot reload, 12×3×2 / 24×3×3 on GPU (§11, §28) — **Not implemented** (one specialization per shader dir; incompatibility is refused).
* Resource formats RGBA16F / RGBA8, HR-from-LR degradation, Lanczos, hardware-sampler bilinear (§10.2, §10.4, §13) — **Not implemented**.
* Reconstruction scheduling/continuous mode, deferred resource destruction, descriptor allocator, resource accounting (§8.4, §14, §40) — **Not implemented**.
* GPU profiler class with ring buffer and rolling statistics (§24): timestamps exist in the benchmark path only — **Partially implemented**.
* RenderDoc/PIX markers, resource names, capture validation (§29–30) — **Not implemented, not executed**.
* Application config file, structured logging (§31, §36) — **Not implemented** (stdout/stderr only).
* CI (§43): `.github/workflows/ci.yml` unchanged; Windows runs pytest where GPU/compile tests skip. Build/WARP/hardware statuses are **not reported**.
* Natural-image validation: **Blocked**. Intel UHD 770, WARP, Linux: **not executed**. Screenshots: none exist (no GUI).

## Findings
0. A flaky smoke test exposed a real defect: percentile interpolation could overshoot the maximum by 1 ulp when samples were equal (`median > p99` by rounding). Fixed (`a + (b-a)*f` interpolation) with a regression unit test.
1. Baselines first used one thread per HR pixel while the session dispatches per LR pixel; output was wrong (0.98 max error). Fixed by mapping one LR pixel per thread (also the fairer comparison). Caught by the CPU-reference test.
2. Application vs FP32 reference differs on adversarial content only because of the known Phase 3 angle-boundary finding; the correct acceptance test (application vs validated harness, bitwise) passes everywhere.

## Recommendations
Next slice: Win32 + swap chain + direct queue + deferred destruction, ImGui viewer with comparison/difference/pixel inspection, debug-shader visualization and hash occupancy, resource naming/markers, then RGBA16F/RGBA8 experiments so timings are no longer bandwidth-dominated. Do not start Phase 5 before these blockers are accepted or reviewed.

## Final acceptance status
Phase 4 **incomplete**. §49.1 and §49.3 are mostly unmet; §49.2 partially met (headless reconstruction, baselines, RAISR, save, no model switching/continuous mode); §49.4 met for headless numerical regression; §49.5 partially met (headless benchmarks and metadata; no rolling stats); §49.6, §49.7 partially met.
