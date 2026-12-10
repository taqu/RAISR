# Phase 8.5 report: GPU bottleneck investigation

## Completion status (updated 2026-12-11, revision 2)
```
MODEL_RECOVERY_COMPLETE                   YES  (J0/J3/J7/J9/J10 exported to outputs/phase5/runtime_models/)
SPARSE_RUNTIME_VALIDATED                  PARTIAL (C++ metadata loader implemented; GPU dispatch BLOCKED on DXIL)
FORMAT_EVALUATION_COMPLETE                PARTIAL (--input-format now supported in harness; CPU F3/F4/F8 ref not yet)
GPU_EVENT_MARKERS_ADDED                   YES  (RAISR_Dispatch, RAISR_Warmup, RAISR_Measured via D3D12 BeginEvent)
GPU_BOTTLENECK_INVESTIGATION_COMPLETE     PARTIAL (profiling scripts created; capture artifacts pending execution)
PROFILER_TOOLS_VERIFIED                   YES  (pixtool 2612.02, ngfx.exe 2026.4.1 — help output saved to outputs/)
PIX_CAPTURE_SCRIPT                        YES  (scripts/Run-Phase8_5PixCapture.ps1)
NSIGHT_GPU_TRACE_SCRIPT                   YES  (scripts/Run-Phase8_5NsightGpuTrace.ps1)
CTEST_GPU_SUITE_SKIP_FIXED               YES  (SKIP_REGULAR_EXPRESSION added for SKIPPED_MISSING_MODEL)
CUMULATIVE_OPTIMIZATION_VALIDATED         NO  (not executed)
PHASE6_REGRESSION_FAILURES_RESOLVED      YES  (22/22 pass; root cause found and fixed)
DXC_PATH_RESOLVED                        YES  (Windows SDK DXC used explicitly in all Python tools)
PHASE9_BASELINE_READY                     NO
PRODUCTION_APPROVAL_BLOCKED               PARTIAL (sparse GPU execution, F3/F4/F8 CPU references, capture artifacts)
```
Acceptance checklist: frozen models YES | thresholds YES | D13/S9 C++ loader YES, GPU execution PARTIAL (DXIL missing) | model-specific numerics PARTIAL (J0 stand-in only) | RGBA32F/16F/8 experiments PARTIAL (input format harness-side done; Python references not done) | bandwidth diagnostics YES (stand-in) | bottleneck investigated PARTIAL (scripts ready, artifacts pending run) | GPU event markers YES | profiler tools verified YES | Phase 6 comparisons NO | Phase 7 comparisons NO | Phase 8 comparisons YES at 3 output formats (stand-in) | extended threshold-aware tensor validation YES | cumulative NO | secondary GPU PARTIAL | regression suite YES (all pass, see §4) | Phase 9 baselines NO | limitations documented YES.

## 1. Frozen model recovery — RESOLVED

`outputs/phase5/joint_search/` contains J0, J3, J7, J9, J10 coefficient packages (`.npy` files and
`thresholds.json`).  `tools/export_phase5_runtime_models.py` exported them to the persistent
runtime format `raisr-polyphase-export-1`:

| Model | Path | Config |
|---|---|---|
| J0 | `outputs/phase5/runtime_models/J0/` | s25 dense, 8×3×2, 25 taps |
| J3 | `outputs/phase5/runtime_models/J3/` | d13 sparse, 8×3×2, 13 taps |
| J7 | `outputs/phase5/runtime_models/J7/` | d13 sparse, 8×1×1, 13 taps |
| J9 | `outputs/phase5/runtime_models/J9/` | d13 sparse, 1×1×1, 13 taps |
| J10 | `outputs/phase5/runtime_models/J10/` | s9 dense, 1×1×1, 9 taps |

Each package includes `metadata.json`, `weights_fp32.bin`, SHA-256 verification, and
`shader_generated/RAISRModelConfig.hlsli` for the matching shader configuration.

Synthetic functional test packages: `tools/make_sparse_diagnostic_models.py` generates
deterministic `synthetic_d13` and `synthetic_s9` packages under `outputs/phase5/runtime_models/`
with known impulse/identity coefficients for geometric validation.

## 2. Sparse runtime — PARTIAL

**C++ implementation (DONE):**
- `runtime/include/raisr/ModelMetadata.h`: `activeTapCount`, `tapOffsetsX/Y`, `ActiveTaps()`, `IsSparse()`, `CoefficientCount()`, `WeightBytes()`.
- `runtime/src/ModelMetadata.cpp`: parses optional `active_tap_count`, `tap_offsets_x`, `tap_offsets_y`; validates tap-offset range and shape.
- `runtime/include/raisr/Model.h`: `Weight()` uses `ActiveTaps()` for stride.
- `tools/generate_shader_config.py`: emits `#define RAISR_SPARSE 1` and `RAISR_TAP_OFFSETS[N]` for sparse models.

**GPU execution (BLOCKED on DXIL):**
The GPU test harness dispatches the `raisr_raw.dxil` from `--shader-dir`, which is compiled
against the golden 8×3×2 dense configuration.  A sparse model requires a matching DXIL compiled
from its `shader_generated/RAISRModelConfig.hlsli`.  See `docs/phase8_5_user_actions.md §1`
for the exact pre-compile procedure.

## 3. Executed work
* Harness: `--shader-file` lets the benchmark/inference paths run diagnostic and baseline shaders (`tests/gpu`).
* `tools/run_phase8_5_diagnostics.py`: completeness check of every diagnostic output, then a 6-shader x 3-format x 5-content matrix with rotated order, 5 repetitions, stability flags. `docs/gpu_bottleneck_analysis.md` has the results.
* `tools/run_phase8_pipeline.py --format`: hash variants H0-H4 at RGBA16F and RGBA8 (RGBA32F was Phase 8). Result: speedups 0.994-1.020, spread up to 10.0%, **no established speedup**.
* UHD 770: diagnostics (2 contents) and H0 vs H4 at reduced settings (1280x720, 50/200 dispatches, RGBA32F and RGBA16F): no effect; many cells unstable.
* `experiments/phase8/run_tensor_validation.py --threshold-aware`, 10,000,000 tensors per configuration × 5 configurations: **PASS** — all deviations explained, 0 unexplained. `outputs/phase8_5/tensor_validation/`.

### Bound correction found by the 10M run
The first extended run produced 3 unexplained strength mismatches (H2/H4). Cause: the derived
strength error bound omitted the rounding of the FP32 threshold constant relative to R64 (extra
margin 4*eps*|k|*s). The term was added to `algebraic_strength.margin_error_bound` and the
`k <= 0` branch; no threshold was modified; the rerun explains all cases and 78 Phase 8 tests
still pass.

## 4. Regression suite (2026-12-11, `Run-Phase8_5GpuValidation.ps1 -ValidationOnly`)

| Chunk | Result |
|---|---|
| application | no tests collected |
| integration | 91 passed |
| unit: phase2 | 77 passed |
| unit: phase3 | 42 passed, 1 skipped (24x3x3 export absent) |
| unit: phase5 | 164 passed |
| unit: phase6 | 36 (cooperative_loading) + 22 (boundary_semantics + gradient_reuse) passed |
| unit: phase7 | 45 passed |
| unit: phase8 | 77 passed, 1 skipped |
| unit: polyphase | 108 passed |
| unit: top-level 6 files | 63 passed |
| ctest | 3/3 passed (model_loader, gpu_suite, studio_unit) |

**Phase 6 regression fix:** `test_boundary_semantics` and `test_gradient_reuse` had 15 failures (22 total).
Root cause: `double_clamp_gradient` clamped the sample centre position and then offset ±1 in
tile-local coordinates, reading different pixels than the reference.  Fix: clamp `abs_x±1` and
`abs_y±1` individually before mapping to tile-local coordinates.  Result: 22/22 pass.

**DXC path fix:** All Python tools now use Windows SDK DXC explicitly (`compile_phase7_variants.dxc_path()`).
VulkanSDK dxil.dll 1.10 produces a PSVRuntimeInfoSize mismatch that fails DXIL validation.
Phase 7/8 DXC compile tests now pass in the regression suite (5 previously deselected tests now pass).

## 5. Implemented in revision 2 (2026-12-11)

- **GPU event markers:** `tests/gpu/GpuResources.cpp` now records `RAISR_Dispatch` (single
  dispatch path), `RAISR_Warmup`, and `RAISR_Measured` (benchmark path) via
  `ID3D12GraphicsCommandList::BeginEvent`/`EndEvent`.  No SDK dependency; visible in both
  PIX and Nsight Graphics.
- **Profiling tool discovery:** `pixtool.exe` (2612.02) and `ngfx.exe` (Nsight 2026.4.1)
  confirmed in PATH.  Help outputs saved to `outputs/phase8_5/profiling/tool_discovery/`.
- **PIX capture script:** `scripts/Run-Phase8_5PixCapture.ps1` — `pixtool launch ... take-capture save-capture`.
- **Nsight GPU Trace script:** `scripts/Run-Phase8_5NsightGpuTrace.ps1` — `ngfx.exe --activity "GPU Trace Profiler" --start-after-submits 0`.
- **`--input-format` CLI option:** `raisr_gpu_test` now accepts `--input-format rgba32f|rgba16f|rgba8`; harness quantises the input texture at upload time.  `run_phase8_pipeline.py` passes `--input-format` through.
- **CTest skip fix:** `tests/gpu/CMakeLists.txt` adds `SKIP_REGULAR_EXPRESSION "STATUS: SKIPPED_MISSING_MODEL"` so code-12 exits report as SKIPPED not FAIL.
- **Incorrect PIX commands corrected:** `docs/phase8_5_user_actions.md §3` removes all `DxDmp.exe` commands and documents the correct `pixtool` and `ngfx.exe` syntax.

## 6. Not executed (remaining after this phase)
Phase 6 architecture comparison, Phase 7 coefficient comparison, cumulative C0-C3,
per-model direct-load baselines (J0 stand-in only; J3/J7/J9/J10 need sparse DXIL),
F3/F4/F8 CPU reference comparison (Python-side quantization and reference generation),
FixedHashRAISR (hash-map binding not implemented),
PIX/Nsight capture artifact collection (requires running the new scripts on target hardware),
10M-tensor GPU comparison.

Remaining blockers are documented with exact procedures in `docs/phase8_5_user_actions.md`.

## 6. Findings that matter for Phase 9
* On the RTX 4060 Ti at RGBA32F the full RAISR dispatch costs the same as nearest-neighbour: arithmetic optimisations (Phase 7 coefficients, Phase 8 hashing) cannot show there.
* A smaller output format cuts RAISR 1.6-2.2x on that GPU; its numerical validity must be established before it is adopted.
* No hash variant is justified; H0 stays default.
* The double-clamp bug in Phase 6 boundary tests was a test-code bug, not a shader bug.  Shader boundary behaviour was not affected.
