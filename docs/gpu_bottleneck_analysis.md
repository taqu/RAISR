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

## Not available
No hardware counters (PIX / Nsight not installed; no `ncu`/`nsys`): external memory throughput, L2, texture cache, UAV store throughput, ALU and transcendental utilisation, stalls, registers, occupancy, groupshared, divergence and active waves are all **unavailable** (`outputs/phase8_5/profiling/bottleneck_analysis.json`). FixedHashRAISR was not executed (benchmark path has no hash-map binding). RGBA16F/RGBA8 *input* diagnostics were not executed (harness input is RGBA32F). ReadAndReplicate "RGBA16F input" in the Phase 4.5 table therefore still reads an RGBA32F texture.
