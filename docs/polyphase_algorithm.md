# Polyphase RAISR (Phase 1)

Phase 1 moves the adaptive filter from the HR grid to the LR grid. For ×2 each LR pixel `(y, x)` owns four HR outputs
`HR[2y+py, 2x+px]`, phase `p = py*2 + px`. One LR window (T = `filter_size²` taps) is multiplied by a `(T, 4)` matrix
selected by the hash, producing all four phases at once. No initial HR luma image is needed.

## Variants
| | filter domain | feature domain | hash | filters | how obtained |
|---|---|---|---|---|---|
| V0 | HR 11×11 | HR | per HR pixel | 4 types × hash | Phase 0 (unchanged) |
| V1 | LR 7×7 | HR (per-phase maps) | per HR pixel | `[hash][tap][phase]` | exact analytical conversion of V0, no training |
| V2 | LR (config) | HR | per phase (taken from the HR hash map by deinterleaving) | per-phase solves | direct LR training |
| V3 | LR (config) | LR (3×3 window, σ 1.0) | **one hash per LR pixel** | 4 phases share the hash | direct LR training, multi-output LS |

## Exact conversion (V0 → V1)
Phase 0 computes `HR = K ⊛ U(LR)` with `U` = bilinear ×2 (`src = (hr+0.5)/2 − 0.5`, clamp-to-edge). Because `U` is
separable and bilinear, each output phase is a fixed linear map of an LR neighbourhood:
`W_phase[ty,tx] = M_yᵀ K M_x` where `M` holds the exact `Fraction` bilinear taps for that phase. For an 11×11 filter
both phases span LR offsets −3..+3, so the LR filter is 7×7 (smaller HR filters give smaller supports; see
`raisr analyze-support`). Borders are exact: clamping inside `U` equals edge-replicating the LR image, which is what the
polyphase runtime does. Bicubic and corner-aligned sources are **rejected** (not exact at borders / different grid).
Coefficient sums are preserved per phase filter (checked, max error 4.8e-15 on the trained model).

## V2 / V3 training (least squares)
For each hash `h` the normal equations are accumulated for all four outputs at once: `Q[h] (T,T) += xxᵀ`,
`V[h] (T,4) += x yᵀ`; the solve is `W = Q⁻¹V`. V3 shares `Q` across phases (4× less memory than independent
per-phase solves: 216×25×25 + 216×25×4 doubles = 1.19 MiB). V2 uses per-phase hashes, so each phase has its own
`Q`/`V`. Solver modes: `reference` (solve or min-norm pinv), `tikhonov` (`reg·max(trace/T,1e-12)·I`), `dc` (KKT
system forcing every phase filter to sum to 1).

Sparse buckets (< `min_samples`) fall back through pooled statistics: level 1 pool over coherence, level 2 over
strength+coherence, level 3 global, level 4 the phase-specific **bilinear** filter (never a centre-tap identity).
Level 0 means the bucket's own solve.

## Inference
`filter_polyphase` groups pixels by hash inside LR row strips (bounded memory) and applies one BLAS matmul per group.
Output is interleaved `out[2y+py,2x+px] = phases[y,x,py*2+px]`. Chroma uses the four phase-specific 3×3 bilinear
filters on edge-padded LR chroma (no HR chroma image). Census blending and back projection are optional; they need an
HR luma image, which is recorded in `info` (`hr_initial_luma_materialized`). The scalar backend
(`reference/polyphase_scalar.py`) is the oracle; the vectorized backend matches it to 1e-10.

## Hash
`hash = (angle_bin*S + strength_bin)*C + coherence_bin` — identical to Phase 0. Threshold equality goes to the upper bin.
Flat pixels give strength = coherence = angle = 0. Phase 1 additionally pins the angle of an *isotropic* tensor to 0
(its orientation is rounding noise); this tiny Phase 0 change was found by golden testing and is covered by a new
test in `tests/unit/test_features.py`.
