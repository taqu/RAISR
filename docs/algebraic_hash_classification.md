# Algebraic hash classification (Phase 8)

Scope: classify a structure tensor straight into discrete angle / strength / coherence bins **without** `atan2`, eigenvalue `sqrt`,
coherence `sqrt` or coherence division, while preserving the trained feature definitions, thresholds and hash ordering.
Implementation: `src/raisr/phase8/` (CPU, FP64 and FP32), `shaders/RAISR*Classification.hlsli`, `shaders/RAISRFastHash.hlsli` (HLSL).
This is a *mathematically equivalent* reformulation, not an approximation; FP32 behaviour at decision boundaries is analysed in
`docs/hash_boundary_behavior.md`.

## Reference tensor and feature definitions (audited against the source)

Tensor `G = [[A, B], [B, C]]` (Gaussian-weighted sums of `gx*gx`, `gx*gy`, `gy*gy`).  Audited in `src/raisr/structure_tensor.py::eigen_analysis`,
`reference/scalar.py::eigen_scalar` and `shaders/RAISRHash.hlsli::ComputeFeatures` (the three agree):

```
tr = A + C         snap = tensor_snap_rel * tr          B <- 0 if |B| <= snap
x = A - C          y = 2 B (snapped)                    disc = x^2 + y^2
delta = sqrt(disc) l1 = 0.5 (tr + delta)                l2 = max(0.5 (tr - delta), 0)
flat  <=> l1 <= flat_epsilon          iso <=> |x| <= snap and B == 0
theta = 0.5 atan2(y, x) wrapped to [0, pi)   (iso or flat -> 0)
strength = l1 (flat -> 0)     coherence = (sqrt l1 - sqrt l2)/(sqrt l1 + sqrt l2) (flat -> 0; no epsilon in the denominator)
bin = #{thresholds <= value} (equality -> upper bin);  angle = min(int(theta/pi*N), N-1)
hash = ((angle*S) + strength)*C + coherence
```

Audit answers (docs/work/phase8.md section 18): snapping happens *before* the eigenvalues and affects every B-derived quantity;
isotropy uses a tolerance (`|A-C| <= snap`) after snapping; there is **no** coherence denominator epsilon; `l2` is clamped to >= 0 (a clamped
`l2` gives coherence exactly 1); a **flat tensor does not force hash 0** - its zero features are quantised (angle 0, strength bin
`#{s <= 0}`, coherence bin `#{tau <= 0}`); the CPU raises on non-PSD tensors while the shader does not (the Phase 8 classifiers expose
`tensor_contract_violations` instead of clamping); CPU and GPU implement the same policy.

## Algebraic forms

| Feature | Condition | Algebraic form | Assumptions |
|---|---|---|---|
| angle (N=8) | sector of `(x, y)` | sign tests + one `|y|` vs `|x|` comparison (`docs/fast_angle_classification.md`) | iso / flat overrides applied |
| strength `l1 >= s` | `sqrt(disc) >= 2s - tr` | `k = 2s - tr`; `k <= 0 or disc >= k*k` | `disc >= 0` |
| flat `l1 <= e` | complement of `l1 > e` | `kf = 2e - tr`; `kf >= 0 and disc <= kf*kf` | strict vs inclusive kept distinct |
| coherence `c >= tau` | `sqrt(disc)/tr >= 2 tau/(1+tau^2)` | `disc >= K tr^2`, `K = (2 tau/(1+tau^2))^2` | `tr > 0` (non-flat), `0 <= tau <= 1` |

`K` is generated offline from the **original** threshold (FP64, rounded once to FP32) by `tools/generate_phase8_hash_config.py`; both values and
the SHA-256 of the emitted text are recorded. A rounding-clamped `l2` (`disc > tr^2`) yields reference coherence 1 and `K <= 1`, so the inequality
agrees; flat and invalid tensors are handled outside the inequality.

## Variants

H0 reference | H1 angle | H2 strength | H3 coherence | H4 all three | H5 angle-only (one strength bin and one coherence bin) | H6 hybrid **not
implemented** (no deviation outside the derived bounds was found, so no fallback is justified).  Compile-time `-D RAISR_HASH_VARIANT=n`
(default 0); no per-pixel variant branch.  H1-H3 replace only their own feature.

## FP32 limits (summary; details and bounds in `docs/hash_boundary_behavior.md`)

* Angle decisions are comparison-only, so GPU and CPU agree **bit-for-bit**; the only rounded value is `x = fl(A - C)` entering `|y|` vs `|x|`.
* Strength: `k = 2s - tr` cancels near `tr ~ 2s`; coherence: `K` is rounded once and `tr*tr` rounded once.  Error bounds were derived a priori and
  every observed deviation lies inside them.
* Exact ties (a tensor mathematically on a threshold) are *not* preserved bit-for-bit for coherence (K is not exactly representable; the reference
  sqrt/division chain has its own noise); they are guaranteed only to lie within the derived bound.
* No FP16 anywhere; squares of unbounded values are not guarded because the supported input contract (SDR, gradient <= 1) bounds `disc` far below
  FP32 overflow; out-of-contract tensors must be rejected by the caller (`tensor_contract_violations`).
