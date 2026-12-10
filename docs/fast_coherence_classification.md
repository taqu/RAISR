# Direct coherence classification (H3)

Coherence `c = (sqrt l1 - sqrt l2)/(sqrt l1 + sqrt l2)` (the **square-root form**, not `(l1-l2)/(l1+l2)`).  With
`r = (l1 - l2)/(l1 + l2) = sqrt(disc)/tr` one has `r = 2c/(1 + c^2)`, increasing on `[0, 1]`.  Hence for `tr > 0`:

```
c >= tau  <=>  sqrt(disc)/tr >= 2 tau/(1 + tau^2)  <=>  disc >= K tr^2,   K = (2 tau/(1 + tau^2))^2
```

## Threshold transformation

`K` is computed **offline in FP64 from the original threshold** and rounded once to FP32 (`raisr.phase8.algebraic_coherence`,
`tools/generate_phase8_hash_config.py` -> `RAISRHashConfig.hlsli`).  Both values are serialised (`hash_config.json`) and enter the SHA-256 of the
generated text, which belongs to the shader specialization identity.  Example (golden model): `tau = 0.7560918801604306 -> K = 0.9257286129910111`.
Never hand-written; `[0, 1]` enforced (`ValueError` otherwise; `FeatureConfig` itself requires `(0, 1)`).

## Assumptions and special cases

* Non-flat tensors only (`tr > 0`).  Flat -> reference coherence 0 -> bin `#{tau <= 0}`.
* **Eigenvalue clamping**: when FP32 gives `disc > tr^2` the reference clamps `l2 = 0` and returns coherence exactly 1; since `K <= 1`, `disc >= K tr^2`
  holds too (`test_coherence_rank_one_isotropic_and_clamped_negative_eigenvalue`, 200,000 FP32 rank-one tensors: >99% in the top bin for both,
  <0.1% differ).
* **Denominator policy**: the reference has no epsilon (`den > 0` guard only; never false for a non-flat tensor), so none is introduced.
* `tau = 0` -> `K = 0` -> always true (same as the reference); `tau = 1` -> `K = 1` (`disc >= tr^2`, true only for clamped / rank-one tensors).
* Exact ties are **not** bit-preserved: `K` is generally not exactly representable and the reference sqrt/division chain has its own rounding noise.
  Tensors a few ulps from a threshold can land on either side in either implementation (seen in an exploratory tie probe: tensors constructed to sit on tau = 0.5, 0.6, 0.2 differ between the FP64 reference and FP64 algebraic form in several cases; recorded in docs/phase8_report.md);
  the guarantee is agreement outside the derived bound.

## FP32 bounds

Algebraic: `|margin error| <= eps (4 disc + 5 K tr^2)`.  Reference R32 is *less* accurate near rank-one tensors because `l2 = 0.5(tr - delta)` cancels:
`|dl2| <= 6 eps l1`, `|ds2| <= min(dl2/(2 s2), sqrt(dl2))`, `|dc| <= 2 s1/(s1+s2)^2 |ds2| + 4 eps` (up to ~1e-3 absolute in the worst case).
