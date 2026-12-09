# Feature ablations

Variants: **V2** HR-domain features, 4 hashes per LR pixel (per-phase filters). **V3** LR-domain features (3x3 window), one hash
per LR pixel shared by the four phases. **V4-A** HR-domain tensor at the anchor position (2x, 2y), one shared hash. **V4-B**
HR tensors of the 2x2 block averaged *before* eigen analysis (tensor pooling, which is angle-periodicity safe; averaging angles
would give pi/2 for +-eps, tested), one shared hash. **V5** LR tensor field bilinearly sampled at the four phase offsets (+-0.25), then
eigen analysis per phase (halo 3).

All stages on the same synthetic data, common margin 3 in stage D, validation split, Phase 0 thresholds. Effects are *paired*
differences (`outputs/phase2/paired_claims.md`):

| contrast | dPSNR [95 % CI] | reading |
|---|---|---|
| V4-A vs V3 | +0.148 [-0.157, +0.472] | direction favours HR features; not significant |
| V4-B vs V3 | +0.137 [-0.171, +0.464] | same |
| V4-A (shared hash) vs V2 (per-phase hashes) | +0.010 [-0.014, +0.033] | sharing the hash across phases costs nothing when features are HR |
| V5 vs V3 | -0.009 [-0.090, +0.078] | per-phase LR interpolation gives no gain |
| window 5x5 vs 3x3 (V3) | -0.191 [-0.413, +0.010] | larger window not better |
| window 7x7 vs 3x3 | -0.092 [-0.271, +0.078] | |
| filter 7x7 vs 5x5 | +0.008 [-0.117, +0.128] | no gain from larger support |
| filter 3x3 vs 5x5 | -0.219 [-0.396, -0.063] | 3x3 too small |

Window scaling policy: sigma = window/3 (3 -> 1.0, 5 -> 1.667, 7 -> 2.333) in the main grid, plus a fixed-sigma control (5x5 window, sigma 1.0:
-0.241 vs -0.336 for scaled sigma, same-direction but no paired CI computed).
Caveat: the Phase 0 thresholds were designed for the HR 9x9 window; windows other than the one they match are confounded by threshold fit.

Reduced hash layouts (angle x strength x coherence bins), quantile thresholds, unregularized: 24/3/3 -0.454, 12/3/3 -0.233,
12/3/2 -0.038, 8/3/2 +0.136 (dPSNR vs V0). Reduced layouts need quantile calibration because Phase 0 thresholds exist only for 3 coherence bins.
