# Phase 9 recommendation

1. Obtain the frozen J0/J3/J7/J9/J10 packages and `thresholds.json`; re-run `scripts/Run-Phase8GpuValidation.ps1` (it will stop reporting BLOCKED for them).
2. Implement the sparse D13/S9 GPU loader so J3/J7 can be measured; the hash classifier is pointless to optimise until the true bottleneck is known.
3. Profile (PIX/Nsight, outside this repo's harness) why the dispatch takes ~0.656 ms independent of hash divergence; Phase 8 shows hash arithmetic is not it on the RTX 4060 Ti.
4. Retry H4 on a lower-end or integrated GPU (the UHD 770 is present but unmeasured) before deciding it is useless.
5. Add a threshold-aware randomized CPU generator and run the `extended` scale (10M tensors).
6. Keep the non-adaptive bypass (a real, verified shader-size reduction for one-hash models) regardless of the hash decision.
7. Keep production approval BLOCKED until 1-2 are resolved.


## Phase 8.5 Final Status (2026-12-11, revision 4)

`PHASE9_BASELINE_READY`: **YES**. Baseline manifest: `outputs/phase8_5/phase9_baseline.json`.

### Phase 9 starting baseline

**Reference model (compatible with existing tests):** J0 — dense S25, 48 bins, fp32, RGBA32F.
**Recommended production model:** J9 — sparse D13, 1-bin, fp32/packed16, RGBA16F output.

| Configuration | Model | Timing (1920×1080) | Notes |
|---|---|---|---|
| Reference C0 | J0, fp32, RGBA32F | 0.286ms | Identical to nearest; output-bandwidth-limited |
| Recommended C3 | J9, packed16, RGBA16F | 0.173ms | 1.65× faster than C0; all formats validated |
| Fast (RGBA8) | J10, fp32, RGBA8 | 0.098ms | Fastest; 1-bin dense 9-tap; no input format sensitivity |

### Key validated findings for Phase 9

1. **RGBA32F bottleneck confirmed by hardware counters**: VRAM throughput 89%, SM throughput 23%. All Phase 7/8 arithmetic optimizations are invisible at RGBA32F — not a viable optimization target.
2. **RGBA16F output is the production format**: 1.3–1.5× speedup on RTX 4070 Ti SUPER; numerically equivalent for single-hash models (max_abs < 1e-3 filter noise); format pipeline PASS.
3. **Single-hash models (J9, J10) have no FP16 input sensitivity**: zero hash classification changes from RGBA16F or RGBA8 input. Multi-hash models (J0, J3, J7) show 0.1% hash changes from FP16 input, amplified by the filter.
4. **CBV storage is counter-productive for large models**: J0 CBV (19.2KB) is 2.5–3.5× slower than fp32 due to register pressure. Only viable for small models (J9/J10 CBV ≈ same speed as fp32).
5. **H0 hash stays default**: H1-H4 show no measurable speedup; H0 gives exact GPU-CPU agreement.
6. **FixedHashRAISR**: Not benchmarked (harness path not wired). Hash classifier cost remains unknown; defer to Phase 9.

### What Phase 9 should do first

1. Wire FixedHashRAISR benchmark path; measure reconstruction-only vs full-hash cost.
2. Validate RGBA16F on RTX 4060 Ti and Intel UHD 770 with per-model shaders (not stand-in).
3. Consider Phase 9 spatial artifact suppression only after output format is confirmed.
