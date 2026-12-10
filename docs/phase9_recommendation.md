# Phase 9 recommendation

1. Obtain the frozen J0/J3/J7/J9/J10 packages and `thresholds.json`; re-run `scripts/Run-Phase8GpuValidation.ps1` (it will stop reporting BLOCKED for them).
2. Implement the sparse D13/S9 GPU loader so J3/J7 can be measured; the hash classifier is pointless to optimise until the true bottleneck is known.
3. Profile (PIX/Nsight, outside this repo's harness) why the dispatch takes ~0.656 ms independent of hash divergence; Phase 8 shows hash arithmetic is not it on the RTX 4060 Ti.
4. Retry H4 on a lower-end or integrated GPU (the UHD 770 is present but unmeasured) before deciding it is useless.
5. Add a threshold-aware randomized CPU generator and run the `extended` scale (10M tensors).
6. Keep the non-adaptive bypass (a real, verified shader-size reduction for one-hash models) regardless of the hash decision.
7. Keep production approval BLOCKED until 1-2 are resolved.


## Update after Phase 8.5
Phase 8.5 did not establish Phase 9 baselines (`PHASE9_BASELINE_READY`: NO). Revised order:
1. Recover or regenerate the frozen J0/J3/J7/J9/J10 packages (a regenerated set must be labelled as new models) and thresholds.
2. Implement the sparse D13/S9 runtime and validate it per model against CPU references.
3. Add a readback path for RGBA16F/RGBA8 outputs (and RGBA16F/RGBA8 inputs) and validate the numerics before treating the 1.6-2.2x output-format gain as usable.
4. Install PIX or Nsight and collect counters; until then the RGBA32F bottleneck stays PARTIALLY_SUPPORTED (output stores), not identified.
5. Then run Phase 6/7 and the cumulative series at the validated format; hash variants only if a model is not output-bound.
6. Fix or triage the 15 pre-existing Phase 6 failures (`test_boundary_semantics`, `test_gradient_reuse`) before relying on the Phase 6 Python references.
Do not start Phase 9 artifact suppression on the stand-in measurements.
