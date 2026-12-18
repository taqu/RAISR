# Phase 10.6 — Perceptual Validation and Final Candidate Selection

## Coding Agent Execution Instructions

### 1. Objective

Complete the experimental validation left unresolved by Phase 10.5 and produce an evidence-based recommendation for the final real-time spatial upscaler.

The project began with RAISR-inspired adaptive filtering, but its objective is a low-cost, high-quality HLSL upscaler for game rendering, not preservation of the original RAISR architecture. A fixed 9-tap filter is a valid outcome if it provides the best practical quality/cost balance.

**Do not treat maximization of PSNR as the project objective.** Evaluate fidelity, perceived sharpness, artifacts, temporal behavior, and measured GPU cost separately. A decrease in PSNR is acceptable if supported by credible evidence of a better overall result. A decrease in PSNR is not, by itself, evidence of better perception.

Phase 10.6 is a validation and selection phase, not an unrestricted model-search or new architecture phase.

### 2. Starting point and constraints

Read the repository instructions, existing Phase 10/10.5 reports, scripts, manifests, trained coefficients, HLSL kernels, prior GPU validation tooling, and dataset configuration before implementation. Reuse existing working infrastructure. Preserve all prior results and original model artifacts.

Phase 10.5 reports the following D1 Track A measurements (treat them as historical, not as verified Phase 10.6 results):

| Candidate | Buckets | Taps | PSNR-Y (dB) | FLIP (lower is better) | HF gain |
|---|---:|---:|---:|---:|---:|
| J10-R1 | 1 | 9 | 29.942 | 0.06622 | 1.228 |
| J3-R1 | 48 | 13 | 29.885 | 0.06658 | 1.387 |
| J3-D1 | 48 | 13 | 30.583 | 0.06682 | 0.446 |
| J9-D1 | 1 | 13 | 30.470 | 0.06810 | 0.479 |
| Bicubic | — | — | 30.389 | 0.06612 | — |
| Lanczos2 | — | — | 30.385 | 0.06611 | — |
| Bilinear | — | — | 30.394 | 0.06752 | — |
| FSR1 EASU | — | — | 28.728 | 0.08397 | — |
| FSR1 EASU + RCAS | — | — | 28.725 | 0.08336 | — |

J10-R1 is a **leading hypothesis**, not a preselected winner. Its reported single bucket and nine taps suggest a favorable GPU cost, but actual runtime and quality must be measured.

Use the existing data locations where available:
- `datasets/gameir/hr`
- `datasets/gameir/lr`
- `datasets/openimages`
- `datasets/pd12m`

Use Windows-first execution, PowerShell entry points, and existing D3D12/HLSL infrastructure. Use the existing project scale factor(s), with the established 2× path as the primary comparison if supported. Preserve the exact scale, pixel geometry, and processing domain across methods. Do not silently rescale native LR/HR pairs to manufacture compatibility.

Do not redistribute datasets, protected game assets, or third-party weights without the necessary permission. Record dataset and metric model provenance, licenses, and versions; do not require a new large dataset if the existing data are adequate. Do not bypass missing data, unavailable GPU resources, or missing human feedback by fabricating results.

### 3. Execution sequence

| Stage | Task |
|---|---|
| 10.6.1 | Evidence audit and experiment freeze |
| 10.6.2 | G1 training and town-disjoint evaluation |
| 10.6.3 | FSR1 reference validation |
| 10.6.4 | Full-reference metrics and paired statistical analysis |
| 10.6.5 | Blind human preference evaluation |
| 10.6.6 | Motion-aware temporal and artifact analysis |
| 10.6.7 | D3D12 GPU performance and quality/cost Pareto analysis |
| 10.6.8 | Candidate selection and final report |

Stage 10.6.3 must precede any final FSR1 quality comparison. Stage 10.6.1 must freeze the evaluation protocol before final test results are inspected. Prepare human and GPU execution packages even if the necessary user-side environment is unavailable.

## Stage 10.6.1 — Evidence audit and experiment freeze

### Audit Phase 10.5

Reconcile the following discrepancies against raw source artifacts, run IDs, manifests and metric logs:

- J3-D1 PSNR: 30.583 vs. 30.598 dB.
- J3-D1 SSIM: 0.8969 vs. 0.8904.
- Best FLIP: 0.06611 vs. 0.06739.
- Track A sample count: 50 vs. 299 images.
- J10-R1 vs. bicubic disagreement: the table implies ΔPSNR = −0.447 dB and ΔFLIP = +0.00010, whereas the disagreement summary reports −0.515 dB and −0.00001. Determine whether these are different subsets, pairwise aggregation methods, or stale results.
- G1 training is marked YES, but the report says it must be performed.
- Human preference viewer and LPIPS/DISTS implementations are reported as complete, but actual outcomes are absent.
- Quality/speed Pareto analysis does not include measured GPU time.

Do not overwrite historical measurements. Produce an audit table with historical claim, verified source, run ID, sample count, aggregation, resolution, and disposition (verified, reconciled, or unresolved). If raw artifacts are missing, say so and rerun the corresponding experiments when possible.

### Freeze the protocol

Create a versioned configuration specifying:
- Candidate IDs, coefficient hashes, training data provenance, reconstruction stages and precision.
- Dataset IDs and file hashes, split policy, seed, resolution and content categories.
- Image alignment, pixel centers, border policy, output clipping, RGB/luma conversion, transfer functions, numeric ranges and alpha treatment.
- Metric versions and weights, required metric direction, statistical unit, primary comparisons and any exclusion policy.
- FSR1 variants and RCAS settings, GPU benchmark conditions, human evaluation protocol and decision rules.

Freeze the protocol before accessing new held-out results. Previously published metrics are not a fresh blind holdout; report that limitation. Select hyperparameters, RCAS settings and any acceptance margins on validation data or from documented engineering requirements, never by optimizing held-out test scores.

Required primary candidates: J10-R1, J3-R1, J3-D1 or its G1 counterpart, J9-D1 or its G1 counterpart, bilinear, bicubic, Lanczos2, FSR1 EASU and FSR1 EASU+RCAS. Include J0-R1, J7-R1 and J9-R1 as secondary static candidates if their existing artifacts are usable. Use explicitly versioned IDs; do not label old D1 weights as G1.

**Exit criterion:** a reproducible protocol and an audit report exist; unsupported historical claims are identified, not silently accepted.

## Stage 10.6.2 — G1 training and town-disjoint evaluation

Use GameIR Track B to address the reported scene overlap in the Phase 10 frame-disjoint split.

The expected historical split is:

| Split | Towns | Frames |
|---|---|---:|
| Train | 01–06 | 2,263 |
| Validation | 07 | 384 |
| Test | 08 | 364 |
| Total | 01–08 | 3,011 |

Validate these counts against the actual dataset. If they differ, publish the actual counts and explain why. Verify separation by town, scene, sequence, frame ID, and exact-content hash; investigate near duplicates and mismatched LR/HR pairs. Preserve native GameIR degradation. Do not substitute synthetic bicubic degradation for native pairs.

1. Verify whether valid G1 artifacts already exist and whether their provenance proves isolation from validation/test data. Otherwise execute or repair the existing `Run-Phase10_5-G1Training.ps1` entry point.
2. Train G1 counterparts of J3-D1 and J9-D1 using the existing filter support, bucket scheme, solver and DC constraints. Preserve J10-R1 as an unchanged comparator. A G1 1-bucket/9-tap counterpart may be trained only if it is feasible using the established training path and declared before test evaluation; identify it as secondary, not a replacement for the original.
3. Select any training or model parameters on town07 only. Never update parameters using town08.
4. Verify export fidelity, finite coefficients, expected support/bucket count, DC response and CPU/runtime agreement according to existing project contracts. Record per-phase differences.
5. Determine whether any R1 training data intersect the test data. If provenance is incomplete, explicitly label that comparator's independence as unverified.
6. Evaluate all primary candidates on the same eligible Track B test IDs. Use all 364 eligible frames if the expected manifest matches. If resource limits require a subset, select it deterministically by sequence before viewing scores, publish the manifest, and mark full coverage incomplete.
7. Maintain Track A as a separate historical/development comparison; do not pool it with Track B.

For photographic D0 evaluation, reuse a documented independent held-out dataset drawn from the available photographic sources, with the established synthetic bicubic degradation. Verify train/test disjointness where feasible; if not provable, disclose it. D0 and D1 must remain separate evaluation tracks.

Town08 is a single held-out town: sequence-level confidence intervals quantify variation inside that town, not generalization over all possible towns. Do not claim universal generalization. Additional town folds are optional only if the original holdout remains untouched and existing infrastructure makes them practical.

**Exit criterion:** provenance-verified G1 models and reproducible, paired Track B results exist, with no known split overlap.

## Stage 10.6.3 — Validate the FSR1 baseline

The historical FSR1 CPU results are substantially worse than classical resamplers, including a large photographic PSNR deficit. This warrants checking the implementation before attributing it to the algorithm.

Use the official AMD FidelityFX FSR 1 reference shader/sample as the comparison authority. Identify the exact source version/commit, configuration, shader entry point, precision mode and license; reuse any existing legitimate reference integration. Do not invent a substitute implementation and call it official.

- Compare CPU EASU output against reference GPU EASU output with RCAS disabled.
- Compare CPU RCAS output against the reference as a standalone operation on identical intermediate images.
- Compare the full EASU+RCAS chain.
- Verify input/output dimensions, viewport vs. allocated resource extent, pixel centers, coordinate mapping, gather/component ordering, boundary handling, transfer functions, input range, clamp behavior, intermediate precision and RCAS parameter mapping.
- Use the documented FSR1 processing domain and pipeline placement. If a domain conversion is necessary, account for it explicitly and report both algorithm-only and end-to-end timings.
- Test constant fields, impulses, ramps, edges at multiple angles, checkerboards, and representative GameIR and photographic images.
- Compare FP32 intermediate values where available, and the final quantized output separately. Record max absolute error, mean absolute error, percentile error, mismatching pixel count and spatial error maps. Use a predeclared format/precision-aware numerical tolerance with justification; investigate spatially structured errors even when aggregates pass.
- Include EASU-only and EASU+RCAS with one documented default RCAS setting. A small sharpness sweep may be performed on validation data; freeze a single primary setting before the held-out test.
- If the CPU port is not sufficiently faithful, fix it and rerun affected results, or use the verified reference GPU output directly for evaluation. Preserve the original results separately.

FSR1 baseline validation cannot be declared complete merely because a CPU reference implementation runs. If the official GPU comparison is unavailable, label every FSR1 conclusion provisional and package the blocked reference test for user execution.

**Exit criterion:** verified output equivalence (within justified precision tolerances) or use of the official reference output; saved fixtures, logs, and error summaries.

## Stage 10.6.4 — Full-reference metrics and paired statistics

### Metrics

Compute on aligned LR/HR pairs using identical eligible IDs and processing conventions for all methods.

| Metric | Direction | Role |
|---|---|---|
| PSNR-Y (dB) | Higher | Pixel fidelity; diagnostic, not a sole gate |
| SSIM | Higher | Structural fidelity |
| FLIP (mean and upper-tail/error maps) | Lower | Full-reference perceptual error |
| LPIPS | Lower | Learned perceptual distance |
| DISTS | Lower | Structure/texture distance |
| EdgeRMSE | Lower | Edge reconstruction diagnostic |

Record exact implementations, versions, input domain, normalization, model weights/checksums, FLIP viewing/display parameters and any padding/cropping. Do not report missing metric weights, failures or unsupported images as zero error. Include coverage and failure reasons for each metric.

Produce per-frame rows and group summaries by sequence, scene and content category. Declare macro-average across sequences and frame-weighted average separately; primary Track B comparisons should give sequences equal weight. Report whether conclusions change under alternative aggregation. For D0 use source image as the statistical unit.

### Statistical analysis

- Calculate paired candidate-minus-baseline deltas on the same samples. Preserve native metric signs and label the beneficial direction. Include pairwise wins, losses and ties under a documented numerical tolerance.
- Estimate 95% paired bootstrap confidence intervals with at least 2,000 resamples and a recorded seed. Resample independent source images for D0 and whole sequences (or a more conservative scene-cluster analysis when sequences are dependent) for GameIR; retain paired observations together. Include cluster counts and a scene-level sensitivity check; report small-cluster limitations.
- Define primary comparisons in advance: J10-R1 vs. bicubic, Lanczos2, J3-R1, G1-J3 and verified FSR1 (EASU+RCAS); include bilinear and G1-J9 as practical comparators.
- Report effect sizes and uncertainty. For formal multiple superiority tests, control multiplicity or label exploratory comparisons. A confidence interval crossing zero does not establish equivalence; only claim non-inferiority/equivalence using a predeclared margin and the appropriate interval criterion.
- Reproduce the PSNR/FLIP disagreement analysis from paired raw observations; extend it to LPIPS/DISTS and human preference where feasible. Preserve disagreement cases and include representative visual examples, not only best-case examples.
- Use deterministic content categories including thin geometry, high-contrast edges, foliage, repeating detail, text/UI when present, flat/low-noise surfaces, and photographic textures. Document counts and overlapping tags.

Do not use an arbitrary weighted composite score as the primary decision mechanism. If reproducing the Phase 10.5 composite ranking, place it in a clearly labeled historical appendix.

**Exit criterion:** complete paired metrics, uncertainty, coverage and reproducible visual examples for D0 and D1 Track B (or clearly documented blockers).

## Stage 10.6.5 — Blind human preference evaluation

FLIP, LPIPS and DISTS are still proxies. Validate the project's practical visual-quality goal through real human judgments.

Reuse the Phase 10.5 A/B viewer where possible. Extend it to:
- Present anonymized outputs with randomized left/right assignment and randomized task order; do not expose model names, scores or filenames that reveal the method.
- Compare identical source frame regions, with synchronized pan/zoom, native-pixel viewing by default and optional identical nearest-neighbor magnification for diagnostics.
- Provide a separate reference-assisted artifact inspection mode using the HR target. Keep its judgments separate from the primary blind preference test (no HR reference shown during preference).
- Include A preferred, B preferred, no meaningful difference, and unable to judge. Allow optional reason tags: detail, edge clarity, blur, ringing/halo, aliasing, texture, unnatural sharpening, other.
- Provide a small number of repeat trials and identical-image controls; report consistency without excluding responses retroactively unless a predeclared rule applies.
- Save anonymized participant/session ID, task ID, source/ROI, hidden method mapping, randomized position, response, reason and display/viewing settings. Support pause/resume and export without identifiers or unnecessary personal data.

Use a deterministic, stratified task manifest generated before inspecting preference outcomes. Include representative random selections, separate diagnostic disagreement crops, and where feasible short matched clips to inspect shimmer. Do not cherry-pick examples that favor a candidate.

Primary pairings: J10-R1 versus verified FSR1 EASU+RCAS, bicubic, Lanczos2, J3-R1 and G1-J3. Include G1-J9 where practical. Default to approximately 60 non-control primary trials per participant, balanced across the five main pairings and content categories, split into short sessions if needed. Additional participants are desirable; use available real reviewers and record actual sample size. If workload is constrained, use a predeclared smaller balanced pilot and report the limitation.

Report win/tie/loss counts, rates and intervals, both with ties explicit and with decisive choices only; do not pool repeated decisions as independent participants. Account for clustering by participant and content when there are enough independent units; if only the project owner participates, label findings as individual engineering preference rather than population-level evidence.

The coding agent may implement and test the viewer, create trial packages and aggregate genuine responses. It **must not answer trials as a human, synthesize ratings, or infer preferences from metrics**. If no reviewer is available, provide an actionable user-side package and mark the human gate BLOCKED/PENDING.

**Exit criterion:** actual blinded judgments, interpretable summaries and traceable anonymized artifacts exist; a working viewer alone is not completion.

## Stage 10.6.6 — Motion-aware temporal and artifact analysis

Use native ordered GameIR sequences with contiguous frame IDs. Include J10-R1, which was missing from the historical temporal table, along with all primary available candidates. Evaluate all eligible Track B sequences with valid consecutive pairs if practical; otherwise use a predeclared stratified subset and disclose coverage. Do not treat scene cuts or missing frame gaps as consecutive motion.

Retain raw inter-frame MAD, T-SSIM and the existing jitter index for historical comparability only. A low raw frame difference can reflect blur or legitimate motion; it must not be interpreted alone as low flicker.

Implement two complementary comparisons:

1. **Reference-aware unwarped temporal residual.** On consistently represented output U and ground truth H, measure the difference between their frame increments:
   `E_t = (U_t - U_{t-1}) - (H_t - H_{t-1})`.
   Report mean absolute and upper-tail residual magnitudes. This is a reference-aware diagnostic, not a complete motion-compensated evaluation.
2. **Motion-compensated residual.** When reliable motion vectors are available, warp the previous HR and upscaled output into the current HR coordinates using the same field and valid visibility mask:
   `E_t = [U_t - W(U_{t-1})] - [H_t - W(H_{t-1})]`.
   Verify direction, scale, units and coordinate convention. Use provided motion vectors where possible; otherwise compute a single shared flow from the reference sequence, document the method and uncertainty, and use forward/backward consistency or equivalent masks. Exclude disocclusions, out-of-frame regions, cuts and unreliable estimates. Record valid-mask coverage. Never estimate a different flow for each method to make the comparison favorable.

Add deterministic synthetic subpixel translations of edges, thin lines, texture patterns and checkerboards generated from an oversampled reference, with consistent sampling of LR/HR targets. Measure edge displacement, contrast retention, ringing/overshoot/undershoot, phase-dependent response and temporal residuals. Test flat fields for DC stability. Report unclipped and displayed/clipped behavior when relevant.

Document filter frequency response conventions, per-phase DC/HF gain and directional behavior; do not infer full spatial or temporal quality from one aggregate HF gain.

Generate synchronized crops, difference maps, contact sheets and representative paired clips for the human review. Include statistically summarized results by sequence, and analyze texture/edge loss alongside temporal scores so a blurred method is not rewarded for suppressing all variation.

If motion data or a reliable shared flow cannot be obtained, complete reference-aware and synthetic tests, state the limitation and mark motion-compensated coverage incomplete rather than substituting raw MAD as proof.

**Exit criterion:** comparative temporal and artifact measurements exist, including J10-R1, with coverage and failure cases documented.

## Stage 10.6.7 — D3D12 GPU performance and quality/cost Pareto analysis

Use the existing Windows D3D12 benchmark and PIX tooling where available. Prefer the user's target GPU, NVIDIA GeForce RTX 4070 Ti SUPER, when accessible; measurements from another GPU must be labeled with exact hardware, driver, OS, and build settings. Do not estimate or fabricate GPU timing.

### Implementation validation

- Inspect whether the actual J10-R1 HLSL runtime eliminates dynamic hash/classification and coefficient lookup. A single bucket only makes that optimization possible; verify generated shaders/dispatches and measured behavior. Preserve subpixel phase selection if required by the model.
- Reuse the established HLSL precision and texture-format policy. If testing alternative formats (including R10G10B10A2), treat them as separate explicitly labeled experiments. Compare output precision and costs; do not silently change the baseline.
- Validate CPU vs. actual GPU outputs with the existing numeric tolerances and record error summaries; use the same end-to-end output for quality and timing, or explicitly document any variant.
- Benchmark verified FSR1 variants, classical baselines, J10-R1, J3-R1, G1-J3 and G1-J9 using comparable output processing. Include secondary candidates when feasible.

### Measurement protocol

- Required resolutions if supported by all candidates and existing buffers: 960×540 → 1920×1080, 1280×720 → 2560×1440, and 1920×1080 → 3840×2160 (2× per axis). If unsupported, list actual dimensions and reason.
- Use release builds, the same hardware, inputs, format/precision policy, command queue conditions and timing scope. Distinguish GPU timestamp duration from CPU submission/wall-clock time.
- Default measurement budget: at least 30 warm-up dispatches, 200 timed samples and three independent repetitions per method/resolution, adjusted only for documented limits. Rotate or randomize method order and monitor throttling/clock instability.
- Report median, p95 and variability across repetitions; include sample counts. Store raw measurements with run metadata.
- Report upscaling-only and full pipeline timings, including hash/classification, intermediate passes, conversion, RCAS if enabled, and relevant barriers. Do not compare a single pass from one method against a full chain from another without separate labeling.
- Record taps, buckets, phase count, dispatch count, temporary allocation, resource formats and shader configuration. Collect available GPU counters/PIX evidence only when useful; distinguish measured counters from unavailable counters and static estimates.

### Pareto analysis

Produce quality-vs-GPU-time plots at each output resolution. Use separate quality axes for FLIP, LPIPS, DISTS, PSNR, temporal residual and measured human preference where sufficient data exist. Use identical dataset scope for comparisons; do not average D0 and D1 into a single score. Include artifact rejection and uncertainty notes.

Identify nondominated candidates using declared dimensions and tolerance policy; distinguish exact numeric dominance from practical indifference. If a method is much faster but slightly worse on a fidelity metric, present the actual difference, not an unsupported claim of superiority. Include quality-only and performance-only frontiers if needed to explain conflicting metrics.

If GPU execution is unavailable in the agent environment, provide a runnable Windows package with exact commands, expected inputs/outputs, fixtures and result-import instructions. In that case the GPU gate remains BLOCKED/PENDING; CPU time and theoretical tap counts are not substitutes for GPU measurements.

**Exit criterion:** validated HLSL outputs, actual GPU timings, paired quality measurements and Pareto evidence, or explicit user-side execution blockers.

## Stage 10.6.8 — Final candidate selection

Apply the following order of decision:
1. Evidence integrity: correct reference implementation, held-out provenance, consistent comparison inputs and complete measurement coverage.
2. Reject invalid outputs or unacceptable systematic artifacts (ringing, halos, false fine detail, excessive blur, aliasing, temporal shimmer, DC/color error) using evidence and declared criteria.
3. Compare human preference with perceptual metrics and temporal results. Keep disagreements visible. A lower PSNR is acceptable if visual/perceptual evidence justifies the trade-off and fidelity remains suitable for the intended use.
4. Among practically comparable candidates, prioritize lower measured end-to-end GPU cost and simpler runtime architecture. Keep an adaptive or native-trained model only if its extra complexity has credible benefits.
5. Evaluate photographic behavior as a general-purpose guardrail, not a reason to optimize solely for bicubic degradation.

Where product-specific performance budgets or perceptual non-inferiority margins have not been established, report the actual trade-offs and a conditional recommendation rather than inventing a hard threshold after seeing test results. Do not claim equivalence from a nonsignificant result. If the evidence is inconclusive, return a shortlist and specify the minimum additional experiment needed.

Report one of:
- **GO — fixed lightweight filter:** a candidate such as J10-R1 is justified by quality/artifact evidence and measured cost.
- **GO — adaptive or alternative filter:** available evidence justifies the increased complexity or another candidate.
- **CONDITIONAL GO:** evidence supports an engineering candidate but explicitly identified limitations remain; not a final validation pass.
- **HOLD:** material verification or required experiments are incomplete, or no candidate meets the documented constraints.

Do not implement a new optional sharpening pass, new adaptive classifier, coefficient interpolation scheme, neural reconstruction, or new temporal upscaler during this phase. These may be recorded as future proposals based on specific observed deficiencies. Do not remove existing candidate implementations or alter the production default solely on the basis of Phase 10.5.

## 4. Deliverables and reproducibility

Follow repository naming/layout conventions. The following paths are suggested logical locations; document any mapping to existing directories. Do not create redundant pipelines if working equivalents exist.

- `docs/phase10_6_report.md` — final audit, results, graphs, limitations, decision and prerequisites.
- `artifacts/phase10_6/protocol.json` — frozen protocol, candidate IDs, versions and thresholds (or equivalent YAML).
- `artifacts/phase10_6/manifests/` — dataset splits, evaluation IDs, sequence lists, content tags and trial manifests.
- `artifacts/phase10_6/audit.csv` — source evidence and discrepancy disposition.
- `artifacts/phase10_6/metrics_per_frame.csv`, `metrics_summary.csv`, `paired_statistics.csv`, `metric_disagreements.csv` — include run ID, track, method/checkpoint, sample/group ID, metric, value, direction, status or missing reason; summaries include counts and aggregation.
- `artifacts/phase10_6/fsr1_reference/` — reference source identity, configuration, fixtures, errors and validation logs.
- `artifacts/phase10_6/human_review/` — anonymized viewer package/trial manifest, collected responses if available, aggregation and human-review instructions. Keep the mapping hidden from participants during trials.
- `artifacts/phase10_6/temporal/` — per-pair/per-sequence metrics, masks/coverage, synthetic tests and artifact summaries.
- `artifacts/phase10_6/gpu/` — raw timings, hardware/build metadata, output validation and run/import instructions.
- `artifacts/phase10_6/pareto/` — tables and plots, with data sources.
- `artifacts/phase10_6/completion.json` — machine-readable gate state, evidence paths, blockers and required next actions.

Provide a documented Windows PowerShell entry point, for example `scripts/Run-Phase10_6.ps1`, with equivalent subcommands or stage selection for:
- Audit and prepare
- G1 train/validate
- FSR1 verification
- Static and temporal evaluation
- Prepare and aggregate human evaluation
- GPU validation and benchmark
- Import externally executed results
- Report and gate evaluation

Example invocation contract (adapt to actual repository conventions and document the real commands):

```powershell
.\scripts\Run-Phase10_6.ps1 -Stage Audit
.\scripts\Run-Phase10_6.ps1 -Stage TrainG1
.\scripts\Run-Phase10_6.ps1 -Stage VerifyFsr1
.\scripts\Run-Phase10_6.ps1 -Stage Evaluate
.\scripts\Run-Phase10_6.ps1 -Stage PrepareHumanReview
.\scripts\Run-Phase10_6.ps1 -Stage Temporal
.\scripts\Run-Phase10_6.ps1 -Stage BenchmarkGpu
.\scripts\Run-Phase10_6.ps1 -Stage Report
```

Provide explicit prerequisites and documented commands for the actual viewer, review import and GPU result import. Scripts should support deterministic smoke testing, resumable runs and failure propagation. Cache by protocol/input/model/version hashes, not by filename alone. A smoke test validates infrastructure only and cannot stand in for a full evaluation.

Keep raw large image/video datasets and generated outputs outside source control according to existing rules. Preserve manifests, checksums, configurations, compact summaries and reproducible commands. Test data loaders, metric direction/aggregation, paired IDs, split checks, bootstrap reproducibility, temporal warping conventions and visibility masks, blind randomization, timing schema and completion-gate transitions using small fixtures. Run existing regression tests and record failures or unsupported tests.

## 5. Completion gate

Use evidence-based states: PASS, PARTIAL, BLOCKED, FAIL. A code path existing, a script returning zero, or a manifest being built is insufficient to establish experimental completion.

| Gate | PASS requires |
|---|---|
| 10.6.1 | Audit findings reconciled or explicitly invalidated; frozen reproducible protocol |
| 10.6.2 | Provenance-verified G1 weights, leakage checks and full paired Track B evaluation |
| 10.6.3 | Official FSR1 comparison within justified tolerances, or verified official reference output used |
| 10.6.4 | Required metrics, appropriate group-level uncertainty, full declared coverage, paired comparisons |
| 10.6.5 | Genuine blinded human feedback and documented limitations/coverage |
| 10.6.6 | Reference-aware, motion-compensated and synthetic temporal/artifact results, including primary candidates |
| 10.6.7 | Actual GPU output validation, timing samples and measured quality/cost Pareto analysis |
| 10.6.8 | Traceable recommendation or justified HOLD tied to the evidence |

Overall PASS requires all eight gates to pass. A HOLD can be a valid scientific conclusion once the experiments are complete; it does not authorize release selection. If external prerequisites are missing (e.g., user review, Windows GPU or metric weights), finish everything feasible, provide exact user actions and mark the affected gates PARTIAL/BLOCKED. Do not announce Phase 11 readiness until the required evidence supports a GO decision. Do not imply that a pilot involving a single reviewer establishes population-level preference.

## 6. Final report requirements

Include:
1. Executive summary: what changed since Phase 10.5, which results are verified, recommendation and its confidence.
2. Reconciled historical numerical inconsistencies, with provenance.
3. Frozen protocol and dataset coverage; training/test overlap checks and G1 model hashes.
4. FSR1 implementation validation and any corrected baseline values.
5. D0 and D1 tables kept separate; per-metric direction, uncertainty, coverage and meaningful differences.
6. Human blind preference summary (or pending exact actions), representative examples and disagreement analysis.
7. Reference-aware and compensated temporal results, synthetic tests and artifact failure cases.
8. GPU latency by resolution, actual costs of full and individual passes, and quality/cost Pareto plots.
9. Decision matrix covering quality, perceived detail, artifacts, temporal behavior, performance and complexity; justify any preference for fixed versus adaptive filtering.
10. Completion table, commands executed, tests, unresolved blockers, required user actions and explicit Phase 11 readiness.

End the report with a concise proposed production candidate and configuration (if supported by evidence), its trade-offs against bicubic, Lanczos2, adaptive filtering and verified FSR1, and the exact evidence required to change the recommendation. No fabricated measurements, human judgments, or unsupported completion claims.
