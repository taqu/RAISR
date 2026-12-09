# Phase 2 report: training pipeline, dataset expansion, quality recovery

All numbers are measured on this machine (Windows 11, Python 3.14.9) unless marked THEORETICAL. All quality numbers come from a
**procedural synthetic dataset**; no natural-image dataset was available. Nothing is committed.

## 1. Executive summary
- Phase 2 infrastructure is complete and tested (260 tests pass on Windows; Linux not executed): versioned dataset manifests, validation/leakage
  checks, deterministic parallel streaming training with checkpoint recovery and an accumulator cache, streaming calibration, regularized
  solvers, V4/V5 feature variants, phase-consistency and statistical tooling, CLI and experiment runner.
- On 520 synthetic images, the Phase 1 failure of V3 is **reproduced** (quantile thresholds, no solver: -0.52 dB on the test split, outside budget) and **largely
  recovered** with (a) Phase 0 thresholds, (b) a bilinear-prior solver, (c) fewer hash buckets. The best V3 (8x3x2 hash, prior 1e-3) is +0.366 dB [+0.164, +0.572]
  over V0 on the test split.
- The recovery is **not natural-image evidence**. Production-candidate approval is **BLOCKED**. See `docs/phase3_recommendation.md`.
- The root cause of the Phase 1 regression is **not established as a single cause**. Calibration, bucket sparsity and unregularized fitting each have experimental support (section 26 table);
  the shared-hash design and filter support do not.

## 2. Phase 1 reproduction results
Phase 1 models re-evaluated on the Phase 1 canon test split (`outputs/phase2/stage_A_phase1_repro`, 10,000-iteration bootstrap): V1 identical to V0 (+0.000 dB); V2 +0.717 dB [-0.391, +2.378];
V3 -0.393 dB [-1.371, +0.438] (Phase 1 reported +0.72 and -0.39). Phase 1 intervals are wide (few images) and V3 is classed outside budget. Stage A on the new dataset
(`outputs/phase2/stage_A*`): quantile-calibrated V3 -0.454 [-0.902, -0.045] val; with Phase 0 thresholds -0.146 [-0.511, +0.154].

## 3. Dataset availability and composition
No natural datasets exist locally and none were downloaded. Used: `datasets/synthetic_ext` (520 procedural scenes, `tools/make_phase2_synthetic.py`, seed 2026, 160-166 px,
category `synthetic`), manifest `outputs/phase2/data/ext.jsonl`, fingerprint `120a13b302c7`, split 338/78/104 (train/val/test, group-aware). Phase 1 synthetic sets were used only for reproduction.
Rendered and urban categories: not available.

## 4. Dataset validation results
`validate-dataset --check-duplicates --perceptual`: 520 records, 0 errors, 0 warnings, no exact or pixel duplicates, **1 perceptual (8x8 average-hash, Hamming 4) near-duplicate pair across val/test**
(`scene_0267`, `scene_0364`); no train/val or train/test leakage detected. The pair was kept and is reported; it affects at most two evaluation images.

## 5. Training infrastructure changes
See `docs/scalable_training.md`. Measured: results are identical for 1, 2 and 4 workers (`identical_to_first: true`). Throughput on 120 images (V3 5x5): 134, 120, 144 images/s for 1, 2, 4 workers;
the work is too small for spawn overhead to amortize, so **no parallel speed-up was demonstrated**. The Phase 0 trainer now reads either dataset format (needed to train V0 on the same split).

## 6. Learning-curve results (Stage B, V3 5x5 / V2 5x5, validation, dPSNR vs V0 trained on full train split)
| train images | V3 | V2 |
|---|---|---|
| 25 | -2.01 | -2.02 |
| 50 | -0.96 | -0.97 |
| 100 | -0.75 | -0.63 |
| 200 | -0.49 | -0.30 |
| 338 | -0.15 | -0.03 |
Subsets are nested. Neither curve has saturated: V3 338 vs 200 images +0.345 [+0.114, +0.608]. (V0 itself uses the full 338, so small-n rows measure data starvation of V2/V3 relative to a fully trained V0.)

## 7. Feature calibration analysis (Stage C)
Phase 0 thresholds vs quantile thresholds for V3: paired +0.308 dB [-0.041, +0.668], SSIM +0.0161 [+0.0028, +0.0309]. Phase 1 thresholds (calibrated on 120 images) -0.587 dB. Calibration is the largest single effect.
Caveat: the Phase 0 thresholds were chosen for HR features, so they are an external, not-tuned reference; why the quantile edges are worse here was not investigated. Streaming calibration error bounds: strength <= 0.45 %, coherence <= 1.2e-4.

## 8. Hash bucket occupancy analysis
Finalists (`outputs/phase2/analysis/buckets_*`): all filters directly solved, direct-filter coverage 1.0, 0 empty/undersampled for 216- and 48-bucket layouts with 338 images (min_samples 250). The minimum samples per tap is 48 (216 buckets) vs 903 (48 buckets).
The Phase 1 value of 420/864 direct filters came from 120 images and min_samples 1000. 216 feature buckets and 864 filters are distinguished throughout (V3 shares one system across 4 phases).

## 9. Filter conditioning analysis
V3 full hash, Phase 0 thresholds: condition number of Q median 2.7e4, p99 9.0e6, max 1.6e7, no rank deficiency. Phase 1 style (quantile) model: 4 poorly conditioned filters (> 1e8), max |coef| 8.71.

## 10. Regularization experiments (Stage G) - `docs/filter_regularization.md`
Paired vs unregularized: Tikhonov 1e-4 +0.053 [+0.016, +0.093]; DC +0.001; bilinear prior 1e-3 +0.154 [+0.028, +0.292]; prior 1e-2 and larger, and Tikhonov 1e-2, are clearly worse. V2 benefits as well (+0.148 vs V0 with prior 1e-3, -0.027 without).

## 11. Feature-domain ablation (Stage D) - `docs/feature_ablation.md`
V4-A +0.148 [-0.157, +0.472] and V4-B +0.137 [-0.171, +0.464] vs V3; V5 -0.009 [-0.090, +0.078]. Direction favours HR-domain features, but intervals include zero.

## 12. Shared-hash ablation
V4-A (HR features, hash shared by four phases) vs V2 (per-phase hashes): +0.010 [-0.014, +0.033]. Sharing alone costs nothing measurable.

## 13. Filter support experiments (Stage F)
3x3 -0.219 [-0.396, -0.063] vs 5x5; 7x7 +0.008 [-0.117, +0.128] vs 5x5 (SSIM -0.0046, significant, negative). 7x7 filter with a 5x5 window (`v3_k7_g5`, margin 3 = the margin of the 3x3 and 5x5 filters, so sample coordinates are common) gave -0.350 dB [-0.775, +0.038] vs V0, SSIM -0.0130: no benefit over 5x5 with a 3x3 window. Nested accumulator reuse is verified in unit tests but the experiments were not run through it.

## 14. Feature window experiments (Stage E)
Window 5x5 -0.191 [-0.413, +0.010], 7x7 -0.092 [-0.271, +0.078] vs 3x3 (scaled sigma). Fixed-sigma control -0.241 (5x5, same direction).

## 15. Phase consistency analysis (Stage H) - `docs/phase_consistency.md`
No block-boundary excess for V3 relative to V0; phase bias spread 4-6e-4 for every learned model (bilinear 3.6e-4). DC+first moment: +0.034 [+0.007, +0.070]. Within-block difference objective: shown analytically and numerically to leave the constrained minimizer unchanged. Cross-block objective: deferred.

## 16. Statistical evaluation results
Image-level paired bootstrap, 2,000 iterations in exploratory stages, 10,000 for finalists and for `paired_claims.md`. 78 validation images, 104 test images. Effects smaller than ~0.1-0.2 dB cannot be separated reliably.

## 17. Natural-image benchmark results
**Not executed - BLOCKED** (no natural images; external benchmark adapters exist and are tested on synthetic stand-ins only).

## 18. Rendered-image results
Not executed (no rendered data).

## 19. CPU performance measurements (`outputs/phase2/benchmarks/results.json`, NumPy vectorized, median of 2 runs)
| model | 640x360 | 960x540 | 1920x1080 LR |
|---|---|---|---|
| V2 (HR features) | 0.25 s | 0.58 s | 2.41 s |
| V3 full hash | 0.070 s | 0.169 s | 0.635 s |
| V3 8x3x2 hash | 0.069 s | 0.164 s | 0.654 s |
| V5 | 0.30 s | 0.70 s | 2.87 s |
CPU numbers say nothing about GPU speed.

## 20. GPU-oriented theoretical cost analysis (THEORETICAL, `outputs/phase2/cost_model.json`)
Per LR pixel: V3 1 gradient + 1 tensor + 1 eigen evaluation, 100 MACs (5x5 x 4 phases), halo 2, FP32 table 84.4 KiB (216 buckets) or 18.75 KiB (48 buckets). V2/V4-B: 4 tensor evaluations, halo 3. V5: 1 tensor but 4 eigen/hash, halo 3.

## 21. Candidate Pareto analysis
`outputs/phase2/pareto_psnr_vs_macs.png`, `pareto_psnr_vs_table.png`, `pareto.json` (validation split, all experiments). Filter MACs are equal for all 5x5 candidates, so coefficient-table size and feature cost separate them.

## 22. Quality-budget status (test split, vs V0; synthetic only)
V2+prior, V3 8x3x2+prior, V3 12x3x2+prior, V3 24x3x3+prior, V5+prior: validated_within_budget. Phase 1 style V3: outside_budget. The V3 24x3x3 and V5 intervals reach below zero; the budget limits are -0.20 dB / -0.005.

## 23. Recommended Phase 3 architectures
`docs/phase3_recommendation.md` (provisional; blocked on natural-image validation). Model fingerprints: V3 8x3x2 `84817e5e99143217`, V3 24x3x3 `ea112c6359103811`, V2 `76a79c9561d9d856`.

## 24. Windows and Linux validation status
Windows 11 / Python 3.14.9: `uv run pytest` 260 passed. Linux: **not executed**; `.github/workflows/ci.yml` runs `uv sync` + `uv run pytest` on both, unverified until pushed.

## 25. Known limitations
Synthetic-only data from one generator; a single dataset split and seed; V0 baseline is unregularized and trained on 338 images; hyperparameters (prior strength, thresholds, hash layout) were selected on the validation split of the same generator; window/threshold confounding; no repeats over seeds; no GPU measurements.

## 26. Hypothesis status (causes of the Phase 1 V3 regression)
| hypothesis | status | evidence |
|---|---|---|
| Insufficient training data | **Partially supported** | V3 improves strongly with data (+0.345 dB 200->338 images) and is unsaturated, but V2 improves too; the V3-V2 gap persists (~0.12 dB) |
| Sparse feature buckets | **Partially supported** | 48-bucket layout +0.59 dB [+0.330, +0.880] vs 216 (quantile thr.); +0.28 [-0.009, +0.574] vs 216 with Phase 0 thr. All filters are direct-solved at 338 images, so sparsity is about variance, not missing filters |
| Poorly calibrated thresholds | **Supported** (this data) | Phase 0 vs quantile: +0.308 dB, SSIM +0.016 significant; Phase 1 thr. -0.587 |
| Loss of spatial information in LR features | **Inconclusive** | V4-A/B vs V3 +0.14 dB, CI includes 0; V5 no gain |
| Sharing one hash across four phases | **Not supported** | V4-A (shared) vs V2 (per-phase): +0.010 [-0.014, +0.033] |
| Insufficient 5x5 filter support | **Not supported** | 7x7 vs 5x5 +0.008 [-0.117, +0.128]; SSIM -0.0046 |
| Insufficient 3x3 tensor support | **Not supported** | 5x5 window -0.191, 7x7 -0.092 vs 3x3 (confounded by thresholds) |
| Poorly conditioned normal equations | **Partially supported** | Phase 1 style model: 4 filters cond > 1e8; Tikhonov helps (+0.053), but with Phase 0 thresholds none are ill-conditioned |
| Excessively large coefficients | **Partially supported** | max |coef| 8.71 -> 2.11 (thresholds) -> 1.5 (prior); prior +0.154 dB |
| Lack of DC preservation | **Not supported** | DC +0.001 dB |
| Insufficient phase consistency | **Not supported** (within-block, per-block metrics); cross-block **Not tested** | boundary/bias metrics equal to V0; first moment +0.034 dB |

No single root cause is claimed. The combination "quantile thresholds + dense 216-bucket layout + unregularized fit" explains most of the loss on this data.

## 27. Deferred experiments
Natural/urban/rendered datasets; V0-class regularized baseline; cross-block phase objective; conditional-coherence hashing; multi-seed repeats; D4 augmentation sweep (implemented, not evaluated); degradation-robustness (non-bicubic profiles); FP16 tables; Linux run.

## 28. Final acceptance status
| item | status |
|---|---|
| Infrastructure, CLI, docs, tests (260 passing) | Completed |
| Synthetic experiments, stages A-K, finalists on test split | Completed |
| Stage B/D/E/F/G/H/I with natural data | **Blocked** |
| Natural-image benchmark, rendered results | **Not executed** |
| Linux validation | **Not executed** |
| Parallel speed-up | **Not demonstrated** |
| Production-candidate approval | **BLOCKED** |
| Production HLSL | Not started (by spec) |

## Reproduce
```
uv run python tools/make_phase2_synthetic.py --output datasets/synthetic_ext
uv run raisr prepare --input datasets/synthetic_ext --output outputs/phase2/data/ext.jsonl --dataset-type folder --dataset-name synth_ext --category synthetic --val-fraction 0.15 --test-fraction 0.2 --seed 11
uv run raisr train --config configs/original_x2.toml --dataset outputs/phase2/data/ext.jsonl --output outputs/phase2/data/v0_ext.npz
uv run python experiments/run_experiment_suite.py --stage A,B,C,D,E,F,G,H,K,I     # then --stage J (test split, once)
uv run python experiments/summarize_results.py ; uv run python experiments/paired_claims.py
```
Stages C and the `_quantile` directories use quantile thresholds; the other stage directories use Phase 0 thresholds (`--calib`). Note: stage D-I `_quantile` stage.json files contain model paths from before the directories were renamed.
