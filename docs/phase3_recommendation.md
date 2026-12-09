# Phase 3 (HLSL) recommendation

**Status: PROVISIONAL. Production-candidate approval is BLOCKED** because no natural-image dataset was available in Phase 2. All
quality evidence below comes from a procedural synthetic dataset (520 images, 338/78/104 train/val/test, category `synthetic`) and
cannot be extrapolated to natural images. Production HLSL must not start from this document alone.

## What the evidence supports (synthetic data, test split, 104 images, 10,000-iteration paired bootstrap, vs V0 trained on the same split)
| profile | model | dPSNR [95 % CI] | dSSIM | budget class |
|---|---|---|---|---|
| Safe V1 | exact conversion of V0 (7x7 LR) | +0.000 | +0.0000 | validated (identical output) |
| High-quality V2 | V2 5x5, HR features, per-phase hash, prior 1e-3 | +0.272 [+0.176, +0.373] | +0.0079 | validated |
| GPU V3 (preferred) | V3 5x5, 3x3 LR window, shared hash 8x3x2, prior 1e-3 | +0.366 [+0.164, +0.572] | +0.0126 | validated |
| GPU V3 (alt.) | same, hash 12x3x2 | +0.268 [+0.045, +0.485] | +0.0115 | validated |
| GPU V3 (full hash) | hash 24x3x3, Phase 0 thresholds, prior 1e-3 | +0.127 [-0.133, +0.373] | +0.0091 | validated (CI touches 0) |
| Phase 1 style V3 | quantile thresholds, no solver | -0.521 [-0.901, -0.172] | -0.0083 | **outside budget** |
| Optional V5 | LR tensor interpolated per phase | +0.122 [-0.151, +0.371] | +0.0077 | validated, but no better than V3 and costs more |

Caveat that matters: V0 is an *unregularized* 864-filter solve trained on 338 images; the V2/V3 candidates are regularized toward bilinear.
Part of the "gain" over V0 is therefore regularization of an under-determined baseline, not an architectural benefit. A regularized V0 was
not tested. Relative to V0 the claim is only "within budget on synthetic data".

## Recommendation
1. **Prototype Phase 3 against the reduced-hash V3 (5x5 filter, 3x3 gradient window, shared LR hash 8x3x2)** with the bilinear-prior solver, because it
   needs 1 gradient and 1 tensor evaluation per LR pixel (V2/V4: 4), LR halo 2, and an 18.75 KiB FP32 table (full hash: 84.4 KiB). Keep V1 as the correctness
   baseline (bit-exact to V0) and V2 as a quality reference.
2. **Do not ship before natural-image validation.** Re-run stages C, G, I, K and J on DIV2K/Flickr2K-class training data, validate on
   Set5/Set14/BSD100/Urban100/Manga109 (external, never trained on). Re-tune thresholds, prior strength and hash layout; the
   present choices were tuned on validation data of one synthetic generator.
3. **Threshold calibration is the largest single lever and the most fragile**: the Phase 1 failure of V3 is largely reproduced by quantile
   thresholds (paired +0.31 dB for Phase 0 thresholds, SSIM +0.016 significant). Thresholds must be frozen in the model and treated as part of it.
4. Do not pursue V5 and do not pursue larger filters (7x7) or windows (5x5, 7x7): none helped.
5. Treat the hash-bin reduction result carefully: fewer buckets win on 338 training images. With more data the full layout may catch up.

## Hand-off material
`outputs/phase2/export/<model>/` holds `weights_fp32.bin`, `metadata.json` and `export_check.json` (FP32 table rounding changes the
output by at most ~1e-7 in [0,1] luma - storage precision only, not a shader validation). `tests/fixtures/phase2_golden/` has scalar-reference golden
data (hash map, raw output, threshold-edge probes) for the reduced-hash candidate. Cost numbers are THEORETICAL (`outputs/phase2/cost_model.json`);
measured CPU times are not GPU predictions. Open Phase 3 questions: FP16 tables, shader precision of the structure tensor near thresholds,
tile halo (2) loading, chroma path, edge handling.

## Blocked / not done
Natural-image validation; Linux test run (CI workflow added, not executed); cross-block phase objective; conditional-coherence hashing
(needs a model-format change); statistical power for sub-0.1 dB effects at 78-104 images.
