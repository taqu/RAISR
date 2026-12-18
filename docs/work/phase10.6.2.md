# Phase 10.6 — Completion Instructions (uv-managed Python Environment)

## 1. Objective and scope

Complete the outstanding experiments from Phase 10.6, based on the original Phase 10.6 instructions and `phase10_6_report.md`. This is a continuation of Phase 10.6, not Phase 10.7 or a new research phase. Preserve the existing work, protocol, published measurements, and model checkpoints.

The user has confirmed that **uv is available for managing the Python environment**. Use it to resolve missing Python dependencies and execute the existing evaluation and training tools. Do not leave work blocked merely because a dependency is absent from the current interpreter.

The final objective remains a practical, low-cost HLSL spatial upscaler for real-time game rendering. Do not optimize exclusively for PSNR. Do not select a candidate in advance, introduce new architectures, or modify the production default until the evidence supports a decision.

### Current status

The previous report identifies:
- G1 training pending; Track B has only 50 measured images out of 364 expected test images.
- FLIP unavailable because the dependency was missing; LPIPS and DISTS results absent.
- FSR1 CPU synthetic fixtures pass, but official GPU reference validation is pending.
- Human preference package prepared (60 primary trials + 9 controls), with zero human judgments.
- Reference-aware temporal evaluation completed for 40 sequences, but motion-compensated and synthetic subpixel results not reported.
- D3D12 GPU timing pending; no measured quality/cost Pareto frontier.
- Overall PARTIAL; Phase 11 NOT READY.

The most important candidates to resolve are:

| Candidate | Buckets | Taps | Purpose |
|---|---:|---:|---|
| J10-R1 | 1 | 9 | Lightweight, sharper general-purpose candidate |
| G1-J9-D1 | 1 | 13 | Lightweight, native-rendered reconstruction/temporal candidate |
| G1-J3-D1 | 48 | 13 | Adaptive native-rendered comparator |

Retain J3-R1, J3-D1, J9-D1, bilinear, bicubic, Lanczos2, FSR1 EASU and FSR1 EASU+RCAS as comparators under the original protocol. Historical D1 models are not equivalent to G1 models. J3-D1/G1-J3-D1 are adaptive, not fixed filters.

## 2. Inspect and repair the Python environment using uv

First inspect AGENTS.md, the repository layout, existing `pyproject.toml`, `uv.lock`, Python version constraints, requirements files, and Phase 10.6 PowerShell entry points. Reuse the existing project/environment rather than creating multiple conflicting virtual environments. If an isolated analysis project already exists, respect its structure.

### 2.1 Dependency management

- Use `uv` for all Python dependency resolution and environment setup. Do not install packages into the global interpreter or require activation of a virtual environment.
- Preserve existing project dependencies and lockfile constraints. If the repo lacks a managed Python project, establish a minimal uv project for the existing evaluation tooling, without changing unrelated application/build projects.
- Add the actual required distribution names for FLIP, LPIPS, DISTS and their dependencies to an existing evaluation dependency group or an appropriate new group named `evaluation`.
- The previous report suggested `flip-evaluator==1.7.*`. Verify the actual available package, compatible versions, import path, and API used by the repository before locking it. Do not assume that version specification is resolvable on the supported Python version and Windows architecture.
- Identify the existing LPIPS and DISTS implementations and their required libraries/model weights; do not replace them with unrelated perceptual metrics bearing similar names.
- Reuse the compatible PyTorch/Torchvision installation if present. Do not force a CUDA build or change the CUDA backend unless needed. If GPU acceleration is supported and available, use it; otherwise allow correct CPU evaluation. Record the device and precision.
- Prefer supported binary packages; if a native build or unavailable wheel is a genuine blocker, identify the exact constraint and supported alternative. Do not silently weaken evaluation coverage.
- Update and retain the lockfile. Record Python, uv, package and model-weight versions, checksums and data provenance. Ensure weights are loaded successfully and not random or uninitialized. Do not distribute third-party assets without authorization.
- Tested workflows must run from a clean environment with the declared dependency group and locked dependencies.

Illustrative commands (adapt the group and package names to the actual repository; test the final commands before publishing them):

```powershell
uv --version
uv python list
uv sync --locked

# Only when dependencies are missing, resolve appropriate versions:
uv add --group evaluation flip-evaluator
# Add the verified LPIPS and DISTS dependencies to the same group.
uv sync --locked --group evaluation

uv run --locked --group evaluation python -c "import sys; print(sys.executable); print(sys.version)"
```

If the group is already defined, do not create another group; use its actual name. If the lockfile requires a legitimate update, resolve it explicitly first, then validate with `uv sync --locked`. Preserve existing installation instructions outside the evaluation scope unless they actually fail.

### 2.2 Integrate uv into the PowerShell scripts

Update `scripts/Run-Phase10_6.ps1` and any necessary Python subprocess launchers so that they consistently use the uv-managed interpreter. Native D3D12/PIX commands are not Python commands and should retain their native execution path.

- Invoke Python using `uv run --locked` with the actual required dependency group (for example, `uv run --locked --group evaluation python ...`).
- Resolve the project root from the script location, not the caller's current working directory.
- Check uv availability with a useful error message.
- Propagate nonzero process exit codes; do not report success if an import, weight load, metric, training job, or benchmark fails.
- Eliminate hard-coded paths to a developer's Python executable and reliance on a globally activated environment.
- Add an environment preflight/check stage (reuse a suitable existing stage if available). It must validate imports, required weights, real calculations on deterministic image pairs, dataset paths and available device. Identical images and controlled perturbations should produce finite, sensible metric results and exercise the actual implementations.
- Run the existing unit tests via uv; record the actual commands, results and skipped tests.
- Record the preflight output in the Phase 10.6 artifact directory. A successful preflight is not sufficient to mark the metric evaluation complete.

**Execute the preflight and CPU-capable tasks in the agent environment whenever feasible.** Request user-side execution only for genuine unavailable prerequisites, not for routine installation or script repair.

## 3. Complete G1 training and Track B evaluation

Reuse and repair the existing commands:

```powershell
.\scripts\Run-Phase10_6.ps1 -Stage TrainG1
.\scripts\Run-Phase10_6.ps1 -Stage EvalTrackB
```

Expected GameIR split:

| Split | Towns | Frames |
|---|---|---:|
| Train | 01–06 | 2263 |
| Validation | 07 | 384 |
| Test | 08 | 364 |

- Revalidate actual manifests, native LR/HR alignment, exact hashes, town/scene/sequence separation and known or suspected duplicate images. Explain any deviations from the expected split.
- Train G1-J3-D1 and G1-J9-D1 using existing supports, bucket definitions, solver, DC constraints and export conventions. Use only the designated training data; choose parameters from validation, not town08.
- If valid G1 weights already exist, verify hashes and provenance before reusing them. Verify coefficient export, finite/DC behavior and runtime agreement.
- Evaluate the unchanged comparators and both G1 models on **all 364 eligible Track B test frames** (or the actual verified manifest count). Reuse results only if the exact protocol, checkpoint, metric version and sample IDs match. Do not label the old D1 models leakage-free.
- Check R1 training provenance separately; document any unknowns. Treat town08 as one held-out town, not evidence of generalization to every town.
- Report the actual exclusion reasons and paired coverage. A deterministic predeclared subset is permissible for a smoke test or limited run, but is not full experimental completion.

If practical, parallelize independent CPU work within available memory and CPU constraints; preserve deterministic results and resumable caches. Avoid retraining completed work or rerunning identical expensive metrics unnecessarily.

## 4. Complete the missing perceptual evaluation

Compute PSNR-Y, SSIM, EdgeRMSE, FLIP, LPIPS and DISTS for all primary eligible methods on the common Track B manifest, using the original frozen protocol and validated processing domains.

- Use the verified metric implementations and required model weights from the uv environment.
- Record color space/range, resize and border handling, FLIP viewing parameters, metric versions and normalization.
- Complete the independent photographic D0 evaluation under the existing bicubic-degradation protocol and frozen sample manifest. Reuse valid historical measurements when their provenance and compatibility can be verified; calculate missing metrics and evaluate new candidates on the same held-out images. Keep D0 and D1 separate.
- Report per-frame data, frame-weighted and sequence-weighted summaries, actual coverage, and failed/missing rows. Never fill missing metrics with zero.
- Recompute paired bootstrap confidence intervals (2,000 resamples, recorded seed) with sequence-level resampling on GameIR and independent source-image resampling on D0. Check scene-cluster sensitivity and report independent group counts.
- Include the primary comparisons of J10-R1, G1-J9-D1 and G1-J3-D1 against each other, classical baselines and validated FSR1.
- Fix the ambiguity in EdgeRMSE delta conventions. Store raw candidate-minus-baseline deltas consistently for every metric; if a benefit-oriented delta is also provided, use a distinct named field. A positive raw EdgeRMSE delta means worse.
- Specify p-value method, direction and multiplicity handling. Do not present a finite-resampling estimate as an exact zero probability. Report the resolution of the estimator and the actual method, or omit p-values if inference is unsupported.
- Reconcile differences between summary-means and paired-means by explicitly identifying sample sets, weights and grouping. Report win/loss/tie counts with a declared tolerance; non-significance is not proof of equivalence.
- Include metric-disagreement examples and diagnostic crops, without choosing only images favorable to a particular candidate.

Do not use a weighted composite score to obscure contradictory findings. Do not interpret the existing historical near-equal FLIP scores as proven perceptual equivalence.

## 5. Complete official FSR1 validation

The CPU fixture test is a useful smoke test, not reference validation.

Review and repair the existing user-side instructions:
`artifacts/phase10_6/fsr1_reference/run_gpu_reference.md`

- Compare against the pinned official AMD FidelityFX FSR1 reference implementation, recording source identity, license, HLSL configuration, exact RCAS strength/parameter mapping and processing domain.
- Validate EASU alone, RCAS alone on identical intermediate input, and the complete EASU+RCAS chain. Check pixel centers, viewport scaling, gather ordering, precision, boundary behavior, color transfer and clipping.
- Include existing synthetic fixtures and representative native/photographic inputs, and capture numerical error statistics and visual difference maps.
- Use predeclared, justified precision-aware tolerances. If the CPU implementation is not faithful, fix it and rerun affected comparisons, or use verified official GPU output for the evaluation.
- Do not use provisional FSR1 quality claims as evidence for production selection.

Perform this stage directly on an available D3D12 machine. Otherwise prepare a tested-as-far-as-possible Windows execution package and report the actual command, required files, outputs and import steps. Do not make the user reconstruct a pipeline from pseudocode.

## 6. Complete temporal and artifact analysis

Preserve the existing reference-aware temporal residual measurements for 40 sequences, and extend them to both G1 models and all primary methods using the validated inputs. Evaluate eligible contiguous pairs on the full Track B manifest where available.

- Include masked motion-compensated residuals using one common motion field and visibility mask per reference pair, with verified coordinate, direction, scale and valid coverage. Prefer available reference motion vectors; otherwise compute a shared reference-derived flow and document its reliability. Do not estimate different motion fields per candidate.
- Exclude cuts, gaps, out-of-bounds regions, disocclusions and unreliable flow using a documented shared policy.
- Implement/run deterministic synthetic subpixel translations of edges, thin geometry, checkerboards and repeating textures from oversampled references. Measure contrast/edge preservation, ringing, overshoot, undershoot, jitter and phase-dependent residuals; test flat-field DC behavior.
- Save representative synchronized video/crop comparisons and artifacts for the human review.
- Do not describe raw MAD or the existing jitter index as motion-corrected flicker. If reference motion or reliable shared flow is genuinely unavailable, mark that portion PARTIAL/BLOCKED and explain what evidence remains missing.

## 7. Complete GPU performance evaluation

Review the existing package:
`artifacts/phase10_6/gpu/run_instructions.md`

Use Windows D3D12 and the NVIDIA GeForce RTX 4070 Ti SUPER when available. If measurement is performed on different hardware, identify it explicitly. Reuse actual runtime HLSL paths and existing PIX tooling; do not invent timings or counters.

- Verify that the single-bucket J10-R1 and G1-J9-D1 shader variants truly eliminate unnecessary gradient/hash/classification work while retaining required subpixel phase selection. Check the generated shader/disassembly or dispatch structure.
- Validate CPU versus GPU output for the actual measured variants, with justified tolerances, format/precision and DC response.
- Measure end-to-end GPU time and individual passes fairly, using equivalent input/output formats, resolution and processing domains. Include classification, intermediate resources, synchronization/barriers, conversion, and RCAS if required.
- Default output resolutions: 1920×1080, 2560×1440, and 3840×2160 at 2× per axis, where supported by the existing pipeline.
- Follow the existing frozen protocol (30 warm-ups, 200 timed samples, three repetitions by default). Use GPU timestamps, report median/p95, variability, hardware/driver/build metadata and raw results. Record any justified deviation before results are interpreted.
- Compare J10-R1, G1-J9-D1, G1-J3-D1, J3-R1 and the verified classical/FSR1 baselines. Include other existing methods where useful.
- Produce actual quality/cost Pareto plots using complete paired measurements; show FLIP/LPIPS/DISTS/temporal quality and fidelity separately. CPU Python runtime is not evidence of GPU performance.

Do not introduce a new hard requirement that J10-R1 must outperform bicubic in speed unless it was agreed in the original protocol. Report the actual milliseconds, measured cost and quality trade-offs; record any user-specified performance budget explicitly.

If the agent lacks D3D12 access, validate setup and packaging as far as possible, and provide a single clear runnable Windows entry point or documented sequence for FSR1 reference validation, GPU output validation and timing. Record which parts genuinely require the user's PC.

## 8. Refresh and execute the blind human review

Update the prepared package after G1 training and FSR1 validation:
`artifacts/phase10_6/human_review/viewer_instructions.md`

- Preserve anonymization, randomized A/B ordering, common image IDs/crops, resume support, and the four response choices (A, B, no meaningful difference, unable to judge).
- Regenerate primary comparisons to include J10-R1 vs G1-J9-D1, G1-J3-D1, bicubic, Lanczos2, J3-R1 and verified FSR1 EASU+RCAS. Retain the original 60 primary + 9 control trial budget by default, balancing the six primary pairings (10 primary trials per pairing); clearly version the amended trial manifest and document coverage/limitations. Use the original frozen protocol's sampling approach, not cherry-picked preference examples.
- Include representative static native-resolution crops; where feasible also provide separate matched clip review for temporal artifacts. Keep HR-assisted inspection separate from blind preference.
- Store anonymized real human responses; calculate win/loss/tie counts and report participant count and uncertainty. A single reviewer is an engineering preference pilot, not population evidence.
- Do not have the coding agent answer trials or create ratings, and do not expose the hidden mapping during review.
- Test the viewer, controls, data export and resume behavior. Provide the exact uv/PowerShell invocation and results import/aggregation instructions. Do not ask the user to complete the outdated trial package.

The user must supply genuine responses. If feedback is not yet available, leave the gate BLOCKED_PENDING_HUMAN_EVALUATION and document the next action.

## 9. Orchestrate execution and user handoff

Do not defer all tasks to the user merely because the environment lacks a GPU or human reviewer.

Recommended dependency order:
1. uv preflight and infrastructure tests.
2. G1 training, manifest validation, static metrics and CPU temporal/synthetic tests.
3. Official FSR1 reference validation; rerun any affected metrics.
4. GPU validation and benchmarking (may run independently of human review).
5. Refresh human preference package using verified candidates; obtain actual responses.
6. Import completed external results; validate run IDs, manifests, hashes and expected schemas.
7. Regenerate final reports, pairwise statistics, visual examples, Pareto analyses and completion state.

Reuse existing stage names. If a new stage is needed (e.g., EnvironmentCheck or ImportResults), implement it rather than documenting an imaginary command. The documented user commands must match the actual PowerShell parameter contract. Validate that the entry points are runnable and paths resolve from a clean checkout. Provide explicit prerequisites, expected files, completion messages, errors and recovery steps for the user.

Do not repeatedly reinstall dependencies, regenerate unchanged trial packages, or invalidate previously completed work. Reuse only artifacts with matching provenance. Keep separate run IDs for superseded results and amended protocols.

## 10. Completion criteria and deliverables

Retain the original Phase 10.6 completion gates. The following corrections are mandatory:

| Gate | Required evidence |
|---|---|
| 10.6.1 Audit | Preserve the reconciled historical audit and frozen protocol; record any prospective amendments. |
| 10.6.2 G1 / Track B | Verified G1 checkpoints and full paired Track B output. |
| 10.6.3 FSR1 | Comparison with official reference or verified official output used. |
| 10.6.4 Metrics | Actual FLIP, LPIPS, DISTS and fidelity results; declared full coverage and paired uncertainty. |
| 10.6.5 Human preference | Genuine blind responses, traceable trial IDs and reported limitations. |
| 10.6.6 Temporal | Reference-aware, motion-compensated and synthetic subpixel/artifact measurements, including G1 candidates. |
| 10.6.7 GPU | Actual validated GPU output and measured timing/quality Pareto results. |
| 10.6.8 Decision | Evidence-based recommendation, even if HOLD. |

The previous PASS for 10.6.4 and 10.6.6 must be reconsidered using these criteria. Do not declare PASS based on code existence, a smoke test or artifact manifest alone.

Produce/update:
- uv project metadata and lockfile, modified scripts and tests as required.
- Environment/preflight report, reproducible command list and dependency/model-weight provenance.
- Existing Phase 10.6 manifests, checkpoints, metrics, paired statistics, FSR1 reference, temporal/artifact, GPU and human-review artifacts with actual run metadata.
- Updated `docs/phase10_6_report.md` (or the repository's existing report location), preserving the previous report or a versioned copy.
- Updated `artifacts/phase10_6/completion.json` with PASS/PARTIAL/BLOCKED/FAIL, evidence, actual coverage, blockers and exact remaining actions.
- A concise user execution checklist containing only tasks that cannot be completed by the agent.

The final report must compare the three leading candidates on verified visual quality, reconstruction fidelity, temporal artifacts, actual GPU cost and runtime complexity. Prefer a fixed lightweight filter if the evidence justifies it; retain adaptive filtering only if its benefit warrants the additional cost. A conditional decision or HOLD is valid when evidence is insufficient.

Do not begin Phase 11 or mark Phase 10.6 as fully complete until every required gate is supported by actual evidence. If unavoidable external work remains, stop with an honest partial report and runnable handoff, rather than fabricating results or creating another phase.
