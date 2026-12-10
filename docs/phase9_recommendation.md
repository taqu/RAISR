# Phase 9 recommendation

1. Obtain the frozen J0/J3/J7/J9/J10 packages and `thresholds.json`; re-run `scripts/Run-Phase8GpuValidation.ps1` (it will stop reporting BLOCKED for them).
2. Implement the sparse D13/S9 GPU loader so J3/J7 can be measured; the hash classifier is pointless to optimise until the true bottleneck is known.
3. Profile (PIX/Nsight, outside this repo's harness) why the dispatch takes ~0.656 ms independent of hash divergence; Phase 8 shows hash arithmetic is not it on the RTX 4060 Ti.
4. Retry H4 on a lower-end or integrated GPU (the UHD 770 is present but unmeasured) before deciding it is useless.
5. Add a threshold-aware randomized CPU generator and run the `extended` scale (10M tensors).
6. Keep the non-adaptive bypass (a real, verified shader-size reduction for one-hash models) regardless of the hash decision.
7. Keep production approval BLOCKED until 1-2 are resolved.


## Update after Phase 8.5 completion (2026-12-11)

`PHASE9_BASELINE_READY`: NO. Revised order:

1. Compile sparse DXIL for J3/J7/J9/J10 (see `docs/phase8_5_user_actions.md §1`).
   This unblocks per-model benchmarks, Phase 6/7 comparisons, and the cumulative series.
2. Validate RGBA16F/RGBA8 *input* format numerics for the sparse models once DXIL is available.
   F3/F4/F8 output-format validation is DONE (all PASS, max_diff < 2e-2).
3. PIX and Nsight captures are available (`outputs/phase8_5/profiling/`). Open in respective
   tools to confirm whether the RTX 4070 Ti SUPER RGBA32F dispatch is output-bandwidth-bound
   (inferred from diagnostics — not yet confirmed by hardware counters).
4. The 1.3–1.6× RGBA16F speedup is consistent on the RTX 4070 Ti SUPER; at RGBA8 RAISR becomes
   compute-limited (~1.5× faster, not 8× as WriteOnly would be). Adopt RGBA16F output for production.
5. Phase 6 regression fix is confirmed (22/22 pass). Phase 6 Python references are reliable.
6. Do not start Phase 9 artifact suppression on stand-in measurements.
