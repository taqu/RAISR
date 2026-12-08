# Algorithm

Legend: **[P]** original paper behavior, **[I]** implementation-specific decision (paper silent), **[E]** optional
engineering extension. Paper facts were checked against the ar5iv rendering of arXiv:1606.01299.

## 1. Pipeline
LR RGB -> YCbCr **[I]** -> luma: bilinear upscale (initial HR) -> features (gradient, structure tensor, angle /
strength / coherence) -> hash + pixel type -> per-pixel 11x11 filter on the initial HR **[P: filters learned on
the cheap-upscaled image, §III]** -> optional Census blend **[P]** -> optional back projection **[E]**;
chroma bilinear **[I]**; RGB, clamp [0,1].
The paper's SISR experiments initialize with *bicubic* (VI-A) while §III says bilinear; Phase 0 defaults to bilinear
as required, `interpolation = "bicubic"` is supported.

## 2. Features
* Gradient **[I]** (paper: "compute the image gradients"): `Gx = (I[x+1]-I[x-1])/2`, `Gy` likewise, clamp-to-edge.
* Structure tensor **[P: G^T W G, W separable normalized Gaussian, 9x9]**: `A,B,C = sum w Gx², GxGy, Gy²`.
  Gaussian sigma = 1.5 **[I]** (unspecified); kernel normalized to sum 1; clamp boundary.
* Eigenvalues: closed form for symmetric 2x2; `lambda2` clamped at 0; tensors with negative diagonal or
  significantly negative determinant raise. `B` is snapped to 0 when `|B| <= 1e-12 (A+C)` **[I]** so axis-aligned
  structure classifies deterministically. Checked vs `numpy.linalg.eigh`.
* Angle **[P: eigenvector of largest eigenvalue; range unspecified]**: `0.5*atan2(2B, A-C)` mapped to `[0, pi)` **[I]**.
* Strength **[P Alg. 1 quantizes lambda1; text calls sqrt(lambda1) "strength"]**: `lambda1` (as required in the spec).
* Coherence **[P Eq. 9]**: `(sqrt l1 - sqrt l2)/(sqrt l1 + sqrt l2)`, 0 for flat.
* Flat (`lambda1 <= 1e-12`): strength = coherence = angle = 0 **[I]**.
* Quantization **[P: 24/3/3 bins]**; thresholds are **[I]** (paper gives none): strength on `lambda1` of luma in
  [0,1] with a sum-1 window: `[2e-4, 2e-3]`; coherence `[0.25, 0.5]`. They were chosen from gradient magnitudes of
  [0,1] images (typical natural gradient ~0.02-0.05 -> lambda1 ~ 4e-4..2.5e-3) and **not tuned or validated on natural
  images** (no dataset available). They are config parameters and stored in the model; re-derive (e.g. tertiles of
  the training distribution) before freezing a baseline. Equality goes to the upper bin.

## 3. Hash and filters
`hash = (angle*S + strength)*C + coherence` (216), `filter_id = hash*4 + (y%2)*2 + (x%2)` (864) **[I: layout;
paper does not define type mapping]**. No symmetry reduction (paper §IV-B uses it for training augmentation; out of
scope in Phase 0 and documented).

## 4. Training **[P Alg. 2]**
Per filter: `Q = sum x x^T`, `V = sum x y`, solve `Q h = V` (float64). Samples exclude a 5-pixel border **[I]**.
No bias term, no mean subtraction **[P]**.

## 5. Why the unconstrained solve is rank deficient
A 2x bilinear-upscaled 11x11 patch is a linear function of ~6x6 LR pixels, so `Q` has rank <= ~36 << 121 for every
filter. The reference solver therefore returns the **minimum-norm** pseudoinverse solution (eigh, relative cutoff
1e-12), records rank and condition number. Outputs are unaffected on the data subspace. (Phase 1's LR-domain filters
remove this degeneracy.)

## 6. Solvers and sparse buckets **[I/E]**
`reference`; `tikhonov`: `(Q + alpha*trace(Q)/n * I) h = V`; `dc`: `min ||Xh-y||² s.t. sum h = 1` via KKT
(`lstsq`). A bucket with `< min_samples` samples falls back, using **pooled normal equations**: (1) same angle &
strength & type (sum over coherence), (2) same angle & type, (3) global per type, (4) identity filter. The source is
stored per filter.

## 7. Census blending **[P §IV-D; weight mappings I]**
Descriptor: bit i = 1 iff neighbor > center + threshold, raster bit order b0..b7 **[I]**. Directions follow the paper
(structured/small-change -> filtered output; flat/large-change -> initial image):
* `structure` (scheme 1): LCC = smallest run of equal bits on the circular 8-ring (0 if single run);
  `w = min(LCC, 3)/3` weights the filtered output **[I]** (paper gives no LCC->weight function; it says "the larger
  the LCC the higher the weight").
* `hamming` (scheme 2): `d = popcount(CT(initial) xor CT(filtered))`, `w = clip(1 - d/4, 0, 1)` weights the
  filtered output **[I]**.
* `out = init + w (filtered - init)`. The raw filter output is always retained (`LumaResult.raw`).
The paper also describes a sharpening/Gaussian "SISR" post-filter (Eq. 10) — out of scope.

## 8. Back projection **[E]**
`res = LR - D(HR); HR += beta * U(res)`; D = configured degradation (default antialiased bicubic), U = explicit
bilinear. The paper (Appendix A) specifies only the objective and gradient descent; this is a generic variant and
makes no claim of reproducing it. Off by default; `raisr-bp` is the only evaluation method that uses it.

## 9. Color, I/O **[I]**
BT.601 full-range YCbCr on gamma-encoded RGB (no linearization); RAISR on Y only; Cb/Cr bilinear. Grayscale is
replicated; alpha is dropped; ICC profiles ignored; 8-bit normalized by 1/255; no intermediate quantization.

## 10. Boundaries
Clamp-to-edge for interpolation, gradients, Gaussian window, filter taps and Census. Training excludes pixels whose
support leaves the image; inference processes all pixels.
