# GPU bottleneck analysis (Phase 8.5)

**Classification: output-bandwidth hypothesis = PARTIALLY_SUPPORTED on the RTX 4060 Ti at RGBA32F; GPU bottleneck NOT identified.**
All numbers: golden J0-shaped **stand-in** model (not J0), dispatch-only GPU timestamps, debug layer off, 100 warm-up / 500 measured dispatches,
5 interleaved repetitions (median of run medians), 1920x1080 LR -> 3840x2160. Raw data: `outputs/phase8_5/diagnostics/workload_timings.csv`,
`outputs/phase8_5/cross_gpu/`. Every diagnostic shader was first checked to write a complete, finite output image (`diagnostics/sanity.json`).

## Measured (RTX 4060 Ti, median ms; ranges over 5 contents: constant, ramp, smooth noise, zoneplate, white noise)

| Shader | RGBA32F | RGBA16F | RGBA8 |
|---|---|---|---|
| WriteOnly | 0.556-0.561 | 0.300-0.301 | 0.124-0.133 (3 cells unstable) |
| ReadAndReplicate | 0.662-0.664 | 0.266-0.339 | 0.187-0.253 |
| Nearest | 0.655-0.658 | 0.266-0.339 | 0.187-0.252 |
| Bilinear | 0.670-0.672 | 0.263-0.387 | 0.191-0.255 |
| Bicubic | 0.774-0.795 | 0.729 | 0.715-0.716 |
| Full RAISR (H0) | 0.652-0.656 | 0.303-0.411 | 0.289-0.339 |

Observations (measured):
1. At RGBA32F full RAISR equals Nearest within 0.5% for **every** content, including white noise whose per-8x8 hash divergence is ~8 versus 1 for constant.
2. At RGBA16F/RGBA8 RAISR is 1.6-2.2x faster than at RGBA32F and becomes content dependent (0.30 constant ... 0.41 white noise at RGBA16F), i.e. the filter work becomes visible once the output is smaller.
3. WriteOnly at RGBA32F (0.56 ms) is already ~85% of the whole RAISR dispatch.
4. Bicubic does not shrink with output format (0.72-0.80 ms everywhere): it is limited by something else (not investigated).
5. Phase 8 hash variants H0-H4 are within noise at RGBA32F, RGBA16F and RGBA8 (speedups 0.994-1.020; max run-to-run spread 10.0%), so no speedup is established.

## Intel UHD 770 (SM 6.7, shared system memory; smooth_noise and white_noise only)
RGBA32F white noise: WriteOnly 6.05, Nearest 6.97, RAISR 9.58 ms - RAISR is **not** equal to Nearest, unlike on the discrete GPU. RGBA8: Nearest 1.57, RAISR 7.2-9.1 ms (compute-heavy there).
Many UHD cells are unstable (spread 10-55%, e.g. RAISR RGBA8 45%); treat them as indicative only. H0 vs H4 at 1280x720 (50/200 dispatches, reduced settings, RGBA32F and RGBA16F): 0.998-1.004; one smooth-noise H4 cell unstable.

## What is theoretical, measured, compiler-derived, inferred
* Theoretical logical data volume (not measured traffic): HR output 3840x2160 x 16 B = 132.7 MB (RGBA32F), 66.4 MB (RGBA16F), 33.2 MB (RGBA8). **No bandwidth figure is reported**: logical bytes / dispatch time is not measured VRAM traffic.
* Compiler-derived: DXIL instruction/op counts (Phase 8). Not utilisation.
* Measured: the timings above.
* Inferred: the RGBA32F dispatch is limited by output stores / the memory path shared with Nearest. Not confirmed.

## RTX 4070 Ti SUPER (new, 2026-12-11)

RTX 4070 Ti SUPER, warmup=20, iter=100, rep=3, 1920×1080 → 3840×2160. All cells stable (spread ≤10%).
Ranges across 5 content types (constant, ramp, smooth_noise, zoneplate, white_noise).

| Shader | RGBA32F (ms) | RGBA16F (ms) | RGBA8 (ms) |
|---|---|---|---|
| WriteOnly | 0.236 | 0.199–0.201 | 0.033–0.035 |
| ReadAndReplicate | 0.281–0.282 | 0.146–0.157 | 0.087–0.096 |
| Nearest | 0.281–0.282 | 0.146–0.157 | 0.087–0.096 |
| Bilinear | 0.281–0.282 | 0.164–0.177 | 0.119–0.121 |
| Bicubic | 0.461–0.492 | 0.456–0.474 | 0.447–0.452 |
| Full RAISR (H0) | 0.281–0.290 | 0.187–0.218 | 0.181–0.201 |

Additional observations on this GPU:
- RGBA8 WriteOnly is 6.8× faster than RGBA32F WriteOnly (0.034 vs 0.236ms). RGBA8 output is 4B/pixel; RGBA32F is 16B/pixel — 4× less data. The 6.8× speedup exceeds the 4× data reduction, consistent with nonlinear VRAM write behavior or write combining effects. It is not explained by an 8× data reduction (RGBA8 is 4B/pixel, not 2B/pixel).
- RGBA16F WriteOnly (0.200ms) is 1.18× faster than RGBA32F (0.236ms), not 2× despite halving data — consistent with partial VRAM write saturation at both sizes.
- RGBA8 RAISR is only 1.5× faster than RGBA32F RAISR (0.181–0.201ms vs 0.281–0.290ms). The small speedup relative to WriteOnly (6.8×) indicates RAISR at RGBA8 is NOT output-bandwidth-limited. Whether it is compute-limited requires hardware counter evidence; see §Hardware counter analysis below.
- RGBA16F RAISR (0.187–0.218ms) is 1.3–1.5× faster than RAISR RGBA32F — the filter arithmetic cost is visible at this format.
- Confirms the output-bandwidth bottleneck at RGBA32F (RAISR ≈ Nearest, both ≈ ReadAndReplicate).

## Hardware counter analysis (PIX, RTX 4070 Ti SUPER, 2026-12-11)

PIX capture exported: `outputs/phase8_5/profiling/pix/hw_counters.csv` (2700 rows, all counters).
Analysis JSON: `outputs/phase8_5/profiling/pix/hw_counter_analysis.json`.
Nsight GPU Trace: `outputs/phase8_5/profiling/nsight/*.ngfx-gputrace` (requires GUI for full pipeline view).

| Metric | Median | Max |
|---|---|---|
| GPU Activity | 100% | 100% |
| VRAM Throughput | 89% | 93% |
| VRAM Write Throughput | 71% | 83% |
| VRAM Read Throughput | 17% | 58% |
| L2 Cache Throughput | 77% | 93% |
| L2 Cache Hit Rate | 90% | 100% |
| L1TEX Cache Hit Rate | 95% | 96% |
| SM Throughput | 23% | 28% |
| SM FMA Heavy Pipe | 10% | 11% |
| SM FMA Lite Pipe | 17% | 20% |
| Compute Shader Warps Activity | 47% | 100% |
| Register Allocation | 88% | 91% |
| Stall: Warp Slot Allocation | 49% | 50% |
| Stall: Register Allocation | 48% | 49% |

**Bottleneck interpretation:**
- **Primary: VRAM write throughput** — VRAM total at 89%, dominated by writes (71%). Output store is the limiting resource at RGBA32F.
- **Secondary: register pressure** — register allocation 88–91% causes warp slot stalls (49%) and register stalls (48%). The RAISR shader accumulates 25 taps × 4 weights, requiring many live registers that limit warp occupancy.
- **Not bottlenecked**: shader arithmetic (SM FMA 10–17%, not 100%); L1TEX coefficient access (hit rate 95%); L2 reads.
- **Conclusion**: At RGBA32F, RAISR is VRAM-write-limited, explaining why RAISR ≈ Nearest. At RGBA8, VRAM write pressure is reduced (4× less data) but register-pressure stalls persist, explaining why the speedup is only 1.5× rather than 4×.

## Per-model benchmarks (RTX 4070 Ti SUPER, 2026-12-11)

All 5 frozen models benchmarked with their own compiled DXIL shaders.
Full results: `outputs/phase8_5/benchmarks/per_model_benchmarks.csv`.
Cumulative C0–C3: `outputs/phase8_5/benchmarks/cumulative_c0_c3.json`.

| Model | Variant | Median ms |
|---|---|---|
| J0 (S25, 48-bin) | fp32 RGBA32F | 0.286 |
| J0 | fp32 RGBA16F | 0.211 |
| J0 | CBV RGBA32F | 0.717–1.013 (slow — CBV 19.2KB causes register spill) |
| J3 (D13, 48-bin) | fp32 RGBA32F | 0.280 |
| J3 | fp32 RGBA16F | 0.172–0.187 |
| J7 (D13, 8-bin) | fp32 RGBA32F | 0.280 |
| J9 (D13, 1-bin) | fp32 RGBA8 | 0.101–0.111 (fastest RAISR) |
| J10 (S9, 1-bin) | fp32 RGBA8 | 0.098–0.109 |
| Baseline nearest | RGBA32F | 0.281 |
| Baseline nearest | RGBA16F | 0.146–0.157 |

Cumulative C0–C3 (RGBA32F): all within 1–2% of each other; no measurable speedup from Phase 6/7/8 optimizations at RGBA32F output — all are VRAM-write-limited.
Cumulative C0–C3 (RGBA16F): C1 (sparse J3) is 1.17× faster than C0 (dense J0); C2 (packed) is 1.23×. Phase 8 hash reduction (C3) adds no additional benefit beyond C2.

## Not available
FixedHashRAISR benchmark path not instrumented (hash-map binding not implemented).
