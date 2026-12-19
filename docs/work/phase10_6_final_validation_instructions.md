# Phase 10.6 — Final GPU Validation and Human Preference Evaluation

## Coding Agent instructions

### 1. Objective

Complete the remaining Phase 10.6 verification and deliver a defensible production-candidate decision for the RAISR-inspired spatial polyphase upscaler. This is the final validation continuation of Phase 10.6, not a new training/model-search phase. Do not begin Phase 11 or change the production default until the validation evidence supports a GO decision.

Use the existing repository, original frozen Phase 10.6 protocol, original instructions, completion instructions, latest `phase10_6_report.md` (including the updated report supplied as `phase10_6_report(1).md`), scripts, results and trained coefficients. Inspect AGENTS.md and repository conventions. Python is managed with uv; preserve the established dependency group and lockfile. Use existing Windows PowerShell, HLSL, D3D12 and PIX infrastructure.

### 2. Starting evidence and scope

The updated report presents the complete 364-frame Track B (town08) results and G1 outputs. Use the following as historical reported values until their source artifacts and provenance are checked.

| Candidate | Buckets | Taps | PSNR-Y | SSIM | FLIP | Reference-aware temporal error |
|---|---:|---:|---:|---:|---:|---:|
| J10-R1 | 1 | 9 | 28.3741 | 0.8589 | 0.0752 | 0.02660 |
| G1-J9-D1 | 1 | 13 | 28.9831 | 0.8700 | 0.0756 | 0.02465 |
| G1-J3-D1 | 48 | 13 | 29.0976 | 0.8715 | 0.0748 | 0.02424 |
| Bicubic | — | — | 28.9052 | 0.8690 | 0.0750 | 0.02475 |
| Lanczos2 | — | — | 28.8983 | 0.8688 | 0.0750 | 0.02481 |
| FSR1 EASU+RCAS (provisional) | — | — | 27.3176 | 0.8119 | 0.0990 | 0.03114 |

J10-R1 and G1-J9-D1 are the leading fixed-filter candidates. G1-J3-D1 is the adaptive quality comparator. Retain classical baselines, J3-R1, and verified FSR1 variants in the objective evaluation. The single-bucket models still require subpixel phase selection where applicable.

The reported FLIP differences among the leading candidates are small, but statistical non-inferiority and actual human preference have not been established. The reported LPIPS/DISTS paired improvements must be checked against their raw absolute values and delta convention.

Do not:
- Retrain valid G1 or R1 checkpoints, search new bucket/tap configurations, tune on town08, add sharpening passes or implement new algorithms during this phase.
- Recompute the entire static evaluation merely to refresh a report. Reuse validated artifacts with matching sample IDs, metric/configuration versions and model hashes; rerun only missing, inconsistent or affected portions.
- Treat a fixed filter as a foregone conclusion, PSNR as the sole objective, CPU timing as GPU timing, or a synthetic test passing as a completed experiment.
- Fabricate measurements or human judgments.

## Stage A — Reconcile evidence and freeze runtime candidates

1. Verify G1 checkpoint hashes, coefficient export, training/validation/test provenance (town01–06 / 07 / 08), dataset isolation and actual 364-image paired coverage. Reuse the existing checkpoints if valid; repair only demonstrably missing/invalid evidence.
2. Resolve stale statements claiming G1 training or FLIP is pending. The current report has G1 and FLIP tables, but conflicting narrative and status labels. Check actual source artifacts, not just those tables.
3. Publish absolute LPIPS/DISTS values, per-method denominators, sequence-weighted/frame-weighted means, paired statistics and coverage for all primary candidates. Verify model weights/loading and compare common paired IDs. Check D0 provenance and fill any required missing metrics using the existing independent photographic manifest; retain D0 separately from native GameIR D1.
4. Explicitly distinguish raw candidate-minus-baseline delta from benefit-oriented delta: for FLIP, EdgeRMSE, LPIPS and DISTS, lower raw error is better. Verify the full bootstrap table, tie tolerance and test direction; do not report finite-resampling estimates as exact zero probabilities. Do not infer equivalence from non-significance.
5. Update the decision matrix with J10-R1, G1-J9-D1 and G1-J3-D1. Record actual per-phase DC/frequency/precision properties of the G1 exports rather than copying the historical D1 high-frequency gains.
6. Freeze the exact runtime candidates, formats, RCAS primary setting, evaluation inputs, timing policy and human trial plan before acquiring new results. Version prospective amendments without overwriting historical protocol evidence.

Exit: source-backed evaluation records and a consistent candidate registry. Existing completed experiments remain complete if validated.

## Stage B — Finish official FSR1 baseline validation

Use `artifacts/phase10_6/fsr1_reference/run_gpu_reference.md` as the starting point. Inspect and repair the actual package and commands.

- Pin the official AMD FidelityFX FSR1 source identity/version and configuration. Use the official reference implementation as the authority, not another unverified port.
- Validate EASU alone, RCAS on identical intermediate inputs, and EASU+RCAS together on the existing eight fixtures plus representative native and photographic images.
- Check sample positions, gather order, viewport/resource sizes, pixel-center convention, edge behavior, numeric precision, clipping, color/transfer domain, and RCAS strength mapping.
- Use justified, predeclared precision-aware tolerances. Save max/mean/percentile errors, mismatch counts, and spatial error maps. A significant structured discrepancy must be investigated.
- If the CPU port differs materially, repair it and rerun affected objective metrics and temporal results, or use the verified official shader output directly in all affected comparisons. Do not build blind-review trials from provisional FSR1 output.
- Do not use FSR1 quality claims as final evidence until verified. If the environment lacks D3D12, prepare a concrete user-side Windows execution and import package, and leave this gate BLOCKED.

Exit: validated equivalence or verified official outputs with provenance, numerical evidence and updated comparison data.

## Stage C — Validate and benchmark final HLSL candidates

Use the existing package under `artifacts/phase10_6/gpu/` and its `run_instructions.md`. Target Windows D3D12 and the user's NVIDIA GeForce RTX 4070 Ti SUPER. If another machine is used, report its exact configuration and keep results separate.

### Runtime validation

- Verify actual HLSL output against each candidate's CPU reference using existing project tolerances and input/output format policy. Verify phase mapping and flat-field DC response; inspect edge handling and artifacts. Record shader variant hashes and coefficient identity.
- Verify J10-R1 and G1-J9-D1 actually skip gradient estimation, hash/bucket classification and unnecessary dynamic coefficient lookup. Do not merely infer this from bucket count. Inspect generated shader/disassembly and dispatch structure where available.
- Compare actual optimized shaders, not intentionally slow reference variants. For each candidate report taps, buckets, phase count, dispatches, intermediate resources, and precision.
- Keep texture/output format choice consistent. Separate any optional alternative-format experiment from the main comparison.

### Timing

Compare J10-R1, G1-J9-D1, G1-J3-D1, J3-R1, bilinear, bicubic, Lanczos2, and verified FSR1 EASU/EASU+RCAS where supported. Do not conceal unsupported baselines.

| LR resolution | HR resolution |
|---|---|
| 960 × 540 | 1920 × 1080 |
| 1280 × 720 | 2560 × 1440 |
| 1920 × 1080 | 3840 × 2160 |

Use equivalent images, resource formats, comparable processing domain, Release build, queue conditions and GPU timestamp scope. Follow the frozen protocol: 30 warm-up dispatches, 200 timed samples, three independent repetitions per method/resolution unless a documented prospective change is necessary. Rotate method order and record hardware/driver, clock/thermal conditions, build and sample counts.

Report median, p95, variability and raw samples. Include all required passes, conversions, barriers and RCAS in an end-to-end figure; separately report kernel-only times with the timing boundaries stated. Include CPU wall-clock times only as secondary metadata. Collect useful PIX/disassembly/counters where available, without making unavailable counters a blocker.

Publish quality-versus-GPU-time Pareto plots for each output resolution. Evaluate fidelity, FLIP, LPIPS, DISTS and temporal quality separately with matched evaluation scope. Do not require J10-R1 to beat bicubic in runtime unless an explicit pre-existing performance constraint requires it. A slightly costlier method may be justified by meaningful quality benefits.

Exit: actual output-validation evidence and measured GPU timing artifacts, or a documented BLOCKED gate awaiting user execution. The kit must be runnable, not a description of code yet to be written.

## Stage D — Close temporal/artifact gaps

Reuse the existing 40-sequence reference-aware measurements for validated outputs. Determine whether motion-compensated and synthetic tests already exist; execute only missing tests or affected variants.

- Evaluate the leading three candidates, classical references and verified FSR1 on eligible contiguous GameIR pairs. Retain reference-aware residuals. Use available reference motion vectors, or one shared motion field estimated from reference frames with documented reliability and validity masks for all methods.
- Verify motion field direction, scaling, coordinate convention, occlusion handling, frame gaps/cuts and mask coverage. Compare motion-compensated candidate error against HR behavior. Raw MAD alone is not a motion-corrected temporal error.
- Run deterministic synthetic subpixel motion over thin lines, diagonal edges, repeating textures and checkerboards, using oversampled ground truth. Measure phase-response stability, edge contrast, ringing, overshoot, undershoot and DC preservation. Save representative clips, magnified crops and difference maps.
- Evaluate temporal errors jointly with clarity/detail: smoothing that lowers inter-frame error can also remove real texture.
- If reliable motion estimation is genuinely unavailable, finish synthetic and reference-aware tests and mark motion-compensated coverage incomplete. Do not declare the temporal gate PASS without its required evidence.

Exit: comparative temporal and artifact results with coverage and known limitations.

## Stage E — Prepare the final blind human preference review

### E.1 Purpose and participant scope

The owner is an experienced game-graphics developer and can provide an initial engineering preference review. A large recruited study is not a prerequisite for a project-specific prototype selection; if one reviewer participates, label the result explicitly as a single-reviewer pilot, not evidence of population preference. Additional independent reviewers are optional, not a reason to block preparation. Any gate marked complete must specify its actual review scope.

The coding agent must prepare the evaluation, not act as a participant. Do not fabricate choices or use FLIP/LPIPS/DISTS to predict or substitute human responses.

### E.2 Refresh the existing viewer and trial package

Reuse the existing viewer described under `artifacts/phase10_6/human_review/viewer_instructions.md`. The old 69-trial manifest is outdated; do not ask the owner to complete that manifest.

The primary blind evaluation uses verified outputs for these six pairings (the updated comparison plan is a prospective amendment to the previous protocol):

| Pair | Reason |
|---|---|
| J10-R1 vs G1-J9-D1 | Decide between fixed lightweight candidates |
| J10-R1 vs Bicubic | Practical sharpness vs a classical baseline |
| G1-J9-D1 vs Bicubic | Practical reconstruction vs a classical baseline |
| G1-J9-D1 vs G1-J3-D1 | Test whether adaptive classification is worth its cost |
| J10-R1 vs verified FSR1 EASU+RCAS | Compare against a game upscaling baseline |
| G1-J9-D1 vs verified FSR1 EASU+RCAS | Compare against the same game baseline |

Aim for 10 independently selected source trials per pairing (60 primary trials) and nine interspersed repeat/identical-output controls, retaining the original 69-trial workload. Use predeclared stratification over available sequences/scenes and a deterministic random seed; balance A/B presentation, candidate pair order and content coverage. Avoid counting overlapping crops or repeat frames as independent evidence.

Select diverse GameIR content: thin geometry, foliage, high-contrast edges, fine textures, flat areas, distant details and UI/text when present. Do not cherry-pick favorable cases. Lanczos2 and J3-R1 may be included in optional diagnostic trials if useful. Preserve an identical common set of representative source IDs across pairings where practical, accounting for repeated-content dependence in analysis.

If FSR1 validation is blocked, prepare all other verified primary comparisons first and keep the 20 FSR1-dependent trials explicitly pending; do not silently replace them with different pairings or use unverified FSR1. Preserve a versioned non-FSR1 subset, and append the verified FSR1 block later with independent blinded order. Where possible, complete a full balanced 60-trial primary session once all verified data are available.

### E.3 Viewer behavior

- Anonymize outputs as A and B; conceal method names, filenames, metadata, scores, hidden mapping and previous aggregate results until the session is finished. Do not expose answer hints in the user-facing review guide.
- Show the exact same source region, resolution, output domain, scale and frame for both candidates. Default to 1:1 output pixels. Provide a single-position instant A/B toggle and synchronized side-by-side pan/zoom. If both full images cannot fit on the display at 1:1, use matching crops or the same-position toggle rather than differently downscaling them.
- Use identical display/pixel conversion and, if diagnostic zoom is available, identical integer nearest-neighbor zoom. Do not render candidates with different browser interpolation/color management or viewer scaling.
- Provide a neutral training example and controls:
  - A preferred
  - B preferred
  - No meaningful difference
  - Unable to judge
- Allow optional reason tags: clarity/detail, blur, ringing/halo, aliasing, texture/false detail, instability, other. Make them optional to minimize fatigue.
- No ground truth is visible during primary preference judgment. Provide separate, explicitly labeled reference-assisted artifact inspection after the blind block. Keep those judgments separate.
- Add a secondary synchronized clip or loop comparison for temporal behavior where existing frames are sufficient (e.g., 12 additional diagnostic clip trials balanced across leading pairings, not part of the static 60-trial count). Ensure equal playback time, synchronized frames, identical scaling, no dropped-frame or video compression differences that favor a method. If reliable playback is unavailable, provide matched frame sequences for diagnosis and label the limitation.
- Show progress, support pause/resume and export. Store pseudonymous session ID, task ID, response, optional reason, viewing conditions, manifest version and randomized-side mapping for later aggregation. Keep mapping separate from user-facing review data until completion. Do not collect identifying personal data unnecessarily.

### E.4 Participant instructions and handoff

Create a short Japanese guide for the owner, in addition to the technical English instructions. It must provide:
1. The exact tested command to start the existing viewer using the uv-managed environment.
2. How to display the images on the same monitor at 1:1 pixel scale (use normal viewing distance, stable display settings and normal game-rendering brightness; avoid arbitrary changes during the session).
3. The neutral question: "Which output would you prefer to see in the game at its intended display size?" Ask the reviewer to consider natural clarity, preservation of thin detail and absence of objectionable artifacts, not merely maximum sharpness.
4. When neither output is meaningfully preferable, select Tie; use Unable to judge for unsuitable or failed presentation, not as a disguised Tie.
5. A recommendation to complete the 69 trials in short blocks with breaks; approximately 15–30 minutes is a planning estimate, not a speed requirement. Do not force a choice or a time limit.
6. How to resume and where the response file is saved. Provide the exact tested import/aggregation command or automatic save/aggregate behavior.

The reviewer does not need to know model identities, generate images, write code, calculate statistics or manually edit CSV files. Do not require visual review before the new package is ready.

### E.5 Analyze genuine responses

- Validate session/manifest compatibility, trial IDs, side mapping, completeness and control-trial handling. Do not retroactively remove unfavorable trials or reviewers. Treat controls as consistency diagnostics, not primary preferences.
- Report each pairing's A/B mapped wins, losses, ties and unable-to-judge counts, with and without ties clearly labeled; report participant and independent source counts.
- Preserve per-participant outcomes; account for repeated sources and participant clustering when there are enough independent units. For a single reviewer, present descriptive counts and limitations rather than a population-level significance claim. Ten trials per pairing are an engineering pilot, not proof of equivalence.
- Compare diagnostic reason tags and clip observations separately. Retain representative disagreement cases with objective metrics.
- Do not declare either candidate visually equivalent solely because the reviewer chooses many ties or because a statistical test is nonsignificant.

If no genuine responses exist, status remains BLOCKED_PENDING_HUMAN_EVALUATION. Prepare the runnable package and ask the owner to execute it. Do not mark PASS merely because the viewer works.

## Stage F — Orchestration and external handoff

Reuse `scripts/Run-Phase10_6.ps1` and current native tooling. Do not invent a stage name or command: inspect the implementation, use its actual parameter contract, repair missing entry points, and test them as far as the environment permits. All Python calls use the established uv-managed interpreter and locked dependencies; run the existing tests.

Recommended order:
1. Evidence audit and candidate freeze.
2. GPU reference/output validation package and temporal work; perform all possible automated tasks.
3. Official FSR1 GPU validation and any affected metric reruns.
4. GPU benchmarks. In parallel with completed/verified candidate outputs, prepare and test the final blind-review package without collecting fake choices.
5. User executes only unavailable Windows GPU work and genuine review; safely import real results with matching run hashes.
6. Aggregate preferences, complete Pareto analysis, decision matrix, report and gate state.

Provide a concise user checklist with only genuinely required manual tasks. For each, include the exact command, prerequisites, expected output file/path, failure handling, and import/aggregation steps. If both FSR1 and GPU timings require the same Windows machine, preferably provide one automated run package/sequence instead of multiple undocumented manual steps.

Do not automatically migrate to a new phase, demand another G1 training run to regenerate already validated results, or defer CPU-capable tasks to the owner.

## Stage G — Final decision and completion gate

Compare the leading three candidates with the classical and verified FSR1 baselines. Use:
1. Output correctness and provenance.
2. Artifact severity, stability and real human preference in the intended game use.
3. Reference fidelity and perceptual metrics (PSNR, SSIM, FLIP, LPIPS, DISTS), with disagreement and uncertainty visible.
4. Actual end-to-end GPU costs and implementation complexity.

A fixed 9- or 13-tap filter is preferred when quality is practically suitable and cost evidence supports it, not because RAISR architecture must be retained. An adaptive filter remains eligible if its additional complexity has a credible and meaningful benefit. A PSNR penalty is acceptable if the observed practical trade-off is justified. Do not manufacture acceptance margins after seeing the results; if no hard product budget was specified, show actual performance/quality trade-offs and make a conditional recommendation where necessary.

Report one of GO_FIXED, GO_ADAPTIVE_OR_ALTERNATIVE, CONDITIONAL_GO, or HOLD. If a single reviewer provides sufficient evidence for the owner's engineering choice, describe it as such and retain uncertainty; do not claim universal visual superiority. A justified HOLD remains a valid scientific outcome.

Preserve the existing Phase 10.6 gates:
- 10.6.1: verified audit/protocol
- 10.6.2: verified G1 and full Track B
- 10.6.3: official FSR1 validation
- 10.6.4: verified full applicable metrics, coverage and paired statistics
- 10.6.5: genuine documented human pilot/review results
- 10.6.6: required temporal and artifact evidence
- 10.6.7: actual validated GPU measurements and Pareto evidence
- 10.6.8: evidence-traceable decision

Overall PASS requires evidence for all required gates, not a list of prepared scripts. Use PARTIAL/BLOCKED/FAIL when appropriate. No Phase 11 readiness unless an actual GO decision and required gates support it.

### Deliverables

Use existing repository layout and preserve historical runs:
- Updated Phase 10.6 report and completion JSON.
- Reconciled candidate registry, protocol amendments and evidence audit; checkpoint/shader hashes.
- Official FSR1 validation artifacts and corrected affected comparisons.
- GPU output error summaries, timing raw samples, hardware/build metadata and Pareto analyses.
- Motion-aware and synthetic temporal/artifact evidence, representative crops and clips.
- Final versioned human trial package, tested viewer invocation, Japanese user guide, genuine response data when available and aggregation summary.
- A final candidate matrix with measured latency at each resolution, metrics, preference counts, temporal/artifact results and runtime complexity.
- Exact Windows user-side command(s), output paths and remaining gate blockers. Keep raw datasets/large generated images outside source control under existing policy.

Conclude with the recommended candidate/configuration (if justified), the reasons against alternative candidates, remaining uncertainties, and precise Phase 11 readiness statement. No invented timings, ratings or completion claims.
