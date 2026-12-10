# Hash boundary behaviour

Method: each implementation is compared with **R64** (FP64 reference) on the *same FP32-rounded tensor*. A deviation is "explained" when the exact margin
(rational/FP64) is inside the derived rounding bound of that implementation (`boundary_analysis.explained_*`). Classes: `EXACT_MATCH`,
`HISTORICAL_REFERENCE_BOUNDARY_DIFFERENCE` (the *reference* path is the one off), `NEW_FLOATING_POINT_BOUNDARY_DIFFERENCE` (algebraic path, inside bound),
`DEGENERACY_POLICY_DIFFERENCE`, plus error classes (`ANGLE_/STRENGTH_/COHERENCE_CLASSIFICATION_ERROR`, unexplained). Error classes were **zero** everywhere.

## CPU (1,000,000 tensors per configuration, seed 123, 25% angle-boundary-enriched; `outputs/phase8/tensor_validation/`)

| Variant | classes vs R64 (all 5 configurations) |
|---|---|
| H0 (shader-like FP32 reference) | 5,044 historical-reference boundary differences |
| H1 / H4 / H5 | 893 new FP boundary differences, all inside the derived bound |
| H2 / H3 | same as H0 (strength / coherence introduce no deviation here) |

So the algebraic angle deviates from R64 ~5.6x less often than the atan2 reference. **Caveat:** the random generator is not threshold-aware, so this run exercises
angle boundaries only; strength and coherence threshold boundaries are covered by the boundary-fixture generator (`boundary_fixtures/*.npz`) and the unit tests, not by this table.
All thresholds in the synthetic configurations are test fixtures, not trained values; `golden_thresholds_8x3x2` uses the stand-in model's own metadata.

## GPU, full image (RTX 4060 Ti, golden stand-in, 37 images, 29,485 pixels)

| Variant | hash differs from H0 | differs from CPU reference hash | classes vs R64 |
|---|---|---|---|
| H0 | 0 | 58 | 29,477 exact, 8 historical-reference |
| H1, H4 | 8 | 64 | 29,485 exact |
| H2, H3 | 0 | 58 | 29,477 exact, 8 historical-reference |

Of the 8 H0-vs-H1/H4 disagreements, H0 agrees with the CPU reference hash in 7 and the variant in 1, neither in 0. The disagreements are angle-bin moves
(e.g. hash 41->35, 39->33: one angle bin, same strength/coherence); the 8 pixels sit where the **reference** `atan2` path is the inexact one. Higher H0-vs-CPU-hash counts (58) are the
existing GPU-vs-CPU reference difference, unchanged. Confusion matrices: `outputs/phase8/pipeline_golden_final/confusion_*_vs_H0.npy`.

Exact ties on coherence thresholds are not bit-preserved (K is not exactly representable); strength ties with representable thresholds and all angle sector ties are exact.
