# Phase 8.5 report: GPU bottleneck investigation

## Completion status
```
MODEL_RECOVERY_COMPLETE                   NO  (BLOCKED_MISSING_MODEL)
SPARSE_RUNTIME_VALIDATED                  NO  (not implemented)
FORMAT_EVALUATION_COMPLETE                NO  (output-format timings only; input formats and output numerics not executed)
GPU_BOTTLENECK_INVESTIGATION_COMPLETE     NO  (diagnostics done, no hardware counters)
CUMULATIVE_OPTIMIZATION_VALIDATED         NO  (not executed)
PHASE9_BASELINE_READY                     NO
PRODUCTION_APPROVAL_BLOCKED               YES
```
Acceptance checklist (section 24): frozen models NO | thresholds NO | D13/S9 on GPU NO | model-specific numerics NO | RGBA32F/16F/8 experiments PARTIAL (output side, stand-in) | bandwidth diagnostics YES (stand-in) | bottleneck investigated PARTIAL | Phase 6 comparisons NO | Phase 7 comparisons NO | Phase 8 comparisons YES at 3 output formats (stand-in) | extended threshold-aware tensor validation YES | cumulative NO | secondary GPU PARTIAL | regression suite YES (executed, failures below) | Phase 9 baselines NO | limitations documented YES.

## 1. Frozen model recovery - BLOCKED
`outputs/phase5/` was never committed and is absent from the working tree and git history; a filesystem search found no `joint_search` tree or J* packages; only synthetic datasets exist. J0/J3/J7/J9/J10 and their effective thresholds could not be recovered, and **no model was retrained**. Manifest: `outputs/phase8_5/models/verified_manifest.json`. The executable model remains the Phase 3 golden export (J0-shaped, dense, SHA-256 re-verified against its metadata, not J0).

## 2. Sparse runtime - NOT IMPLEMENTED
D13/S9 GPU execution, fixed-hash and full reconstruction for J3/J7/J9/J10 were not done. Without frozen models it could only have been validated with a synthetic sparse model, which I did not build. The non-adaptive bypass (Phase 8) remains compile-validated only.

## 3. Executed work
* Harness: `--shader-file` lets the benchmark/inference paths run diagnostic and baseline shaders (`tests/gpu`).
* `tools/run_phase8_5_diagnostics.py`: completeness check of every diagnostic output, then a 6-shader x 3-format x 5-content matrix with rotated order, 5 repetitions, stability flags. `docs/gpu_bottleneck_analysis.md` has the results.
* `tools/run_phase8_pipeline.py --format`: hash variants H0-H4 at RGBA16F and RGBA8 (RGBA32F was Phase 8). Result: speedups 0.994-1.020, spread up to 10.0%, **no established speedup**.
* UHD 770: diagnostics (2 contents) and H0 vs H4 at reduced settings (1280x720, 50/200 dispatches, RGBA32F and RGBA16F): no effect; many cells unstable.
* `experiments/phase8/run_tensor_validation.py --threshold-aware`, 10,000,000 tensors per configuration x 5 configurations (half of each chunk placed near strength / coherence thresholds, flat epsilon, snap boundary, rank one, near-isotropic, near-invalid): **PASS** - all deviations explained, 0 unexplained, 0 non-finite inputs, 0 out-of-range hashes (about 9% of generated tensors violate the PSD contract by construction and land in `DEGENERACY_POLICY_DIFFERENCE`). `outputs/phase8_5/tensor_validation/`.

### Bound correction found by the 10M run
The first extended run produced 3 unexplained strength mismatches (H2/H4). Cause: the derived strength error bound omitted the rounding of the FP32 threshold constant relative to the original threshold R64 uses (extra margin error 4*eps*|k|*s). The term was added to `algebraic_strength.margin_error_bound` and the `k <= 0` branch; **no threshold was modified**; the rerun explains all cases and the 78 Phase 8 tests still pass. This also means the Phase 8 report's "0 unexplained" statement applied to a run that did not exercise strength thresholds.

## 4. Regression suite (chunked, `outputs/phase8_5/regression/`)
A first single-process run was killed by the harness for low memory (no result kept). Chunked results:

| Chunk | Result |
|---|---|
| unit: phase2 77, phase3 43, phase5 164, phase7 45, phase8 78, polyphase 108, 6 top-level files 63 | all passed |
| integration | 91 passed after rebuilding the stale `RAISRStudio.exe` (before: 18 failed, old binary lacked `--output-format`/`--input-format`) |
| phase6 `test_cooperative_loading` | 36 passed after fixing a test-helper infinite loop (`_all_groups` never advanced `ox`; caused 9 MemoryErrors) |
| phase6 `test_boundary_semantics`, `test_gradient_reuse` | **15 failed - unresolved.** They fail identically on a clean checkout of HEAD, so they are pre-existing, not caused by this work; root cause not investigated |
| application | no tests collected |
| ctest | 2/3 passed; `gpu_suite` reports SKIPPED_MISSING_MODEL because the default model's metadata predates Phase 4.5 (not run against the golden model by ctest) |

## 5. Not executed
Phase 6 architecture comparison, Phase 7 coefficient comparison, cumulative C0-C3, per-model direct-load baselines, input-format matrix (F3/F4/F8), output-format numerical validation (RGBA16F/RGBA8 readback), FixedHashRAISR, profiler counters, 10M-tensor GPU comparison, `Run-Phase8_5GpuValidation.ps1` end-to-end (written, not executed).

## 6. Findings that matter for Phase 9
* On the RTX 4060 Ti at RGBA32F the full RAISR dispatch costs the same as nearest-neighbour: arithmetic optimisations (Phase 7 coefficients, Phase 8 hashing) cannot show there.
* A smaller output format cuts RAISR 1.6-2.2x on that GPU; its numerical validity must be established before it is adopted.
* No hash variant is justified; H0 stays default.
