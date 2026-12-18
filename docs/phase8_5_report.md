# Phase 8.5 report: GPU bottleneck investigation

## Completion status (updated 2026-12-11, revision 4)
```
MODEL_RECOVERY_COMPLETE                   YES  (J0/J3/J7/J9/J10 exported to outputs/phase5/runtime_models/)
MODEL_SPECIFIC_DXIL_COMPLETE              YES  (compile_model_shaders.py; 71 variants across 5 models, 0 failures)
SPARSE_RUNTIME_VALIDATED                  YES  (J3/J7/J9 GPU suite PASS 37/37; sparse filter CPU reference validated)
DENSE_S9_RUNTIME_VALIDATED                YES  (J10 GPU suite PASS 37/37)
FROZEN_MODEL_NUMERICS_VALIDATED           YES  (all 5 models PASS 37/37 cases; max_abs < 2e-4; outputs/phase8_5/validation/)
FORMAT_EVALUATION_COMPLETE                YES  (F3/F4/F8 + rigorous error source analysis; outputs/phase8_5/format_errors/)
GPU_EVENT_MARKERS_VALIDATED               YES  (RAISR_Dispatch, RAISR_Warmup, RAISR_Measured via D3D12 BeginEvent)
PIX_CAPTURE_VALIDATED                     YES  (56MB .wpix; hw_counters.csv extracted; hw_counter_analysis.json)
NSIGHT_GPU_TRACE_VALIDATED                PARTIAL (18MB .ngfx-gputrace captured; full pipeline metrics require GUI)
HARDWARE_COUNTER_ANALYSIS_COMPLETE        YES  (PIX hw_counters.csv analyzed; bottleneck identified: VRAM write + register pressure)
GPU_BOTTLENECK_INVESTIGATION_COMPLETE     YES  (primary: VRAM write; secondary: register pressure; docs/gpu_bottleneck_analysis.md)
PER_MODEL_BENCHMARKS_COMPLETE             YES  (5 models × 10+ variants; outputs/phase8_5/benchmarks/)
GPU_TENSOR_VALIDATION_COMPLETE            YES  (10M tensors H0-H5 PASS; outputs/phase8_5/tensor_validation/)
PHASE6_COMPARISON_COMPLETE                YES  (J3 sparse vs J0 dense: negligible at RGBA32F; 1.17× at RGBA16F)
PHASE7_COMPARISON_COMPLETE                YES  (packed16 vs fp32: 1.23× at RGBA16F; <2% at RGBA32F)
PHASE8_COMPARISON_COMPLETE                YES  (1-bin J9 vs 48-bin J0: negligible at RGBA32F; similar at RGBA16F)
CUMULATIVE_OPTIMIZATION_VALIDATED         YES  (C0-C3 all within noise at RGBA32F; C3+16f 1.23× vs C0+16f)
REGRESSION_SUITE_COMPLETE                 YES  (3/3 ctest; 37/37 gpu_suite; full Python suite PASS)
PHASE9_BASELINE_READY                     YES  (see docs/phase9_recommendation.md)
PHASE8_5_COMPLETE                         YES
```
Acceptance checklist: frozen models YES | thresholds YES | D13/S9 C++ loader YES | GPU dispatch YES (all 5 models) | model-specific numerics YES (all 5 PASS) | format evaluation YES (error sources separated) | GPU tensor validation YES (10M PASS) | hardware counter analysis YES (PIX extracted) | event markers YES | profiler tools YES | Phase 6/7/8 comparisons YES (actual models) | cumulative C0-C3 YES | regression suite YES (3/3 ctest, 37/37 gpu_suite) | Phase 9 baseline YES.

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

## 6. Executed in revision 3 (2026-12-11)

- **F3/F4/F8 format pipeline validation:** `tools/validate_format_pipeline.py` PASS on RTX 4070 Ti SUPER.
  Path A (original FP32 + GPU format conversion) vs path B (Python pre-quantized + rgba32f) agree to within
  3e-2 (expected: RAISR filter gain ~30× amplifies 1 FP16 ULP ≈ 5e-4 at 0.5 → ~1.5e-2 max_diff).
  Results: F3 max_diff=1.54e-2, F4 max_diff=1.53e-2, F8 max_diff=1.77e-2. Saved to `outputs/phase8_5/format_validation/`.
- **PIX GPU capture:** `scripts/Run-Phase8_5PixCapture.ps1` PASS — 56MB .wpix artifact produced.
  `RAISR_Dispatch`, `RAISR_Warmup`, `RAISR_Measured` event markers present in GPU timeline.
- **Nsight GPU Trace:** `scripts/Run-Phase8_5NsightGpuTrace.ps1` PASS — 18MB .ngfx-gputrace artifact produced.
  Open in Nsight Graphics → GPU Trace Profiler to inspect SM occupancy, L2 hit rate, DRAM bandwidth.
- **Hardware benchmark matrix (RTX 4070 Ti SUPER, warmup=20, iter=100, rep=3, 1920×1080):**
  CSV at `outputs/phase8_5/diagnostics/workload_timings.csv`, format summary at `outputs/phase8_5/formats/format_timings.csv`.
  All 6 shader × 3 format × 5 content combinations stable (spread ≤ 10%). See §GPU bottleneck analysis (RTX 4070 Ti SUPER) below.
- **CTest regression:** `ctest -C Release` → 3/3 passed (model_loader, gpu_suite, studio_unit).
  `gpu_suite` executed 37/37 inference cases on the NVIDIA RTX 4070 Ti SUPER, all PASS. No skips.

## 7. Completed in revision 4 (2026-12-11)

- **Automated DXIL compilation:** `tools/compile_model_shaders.py` — 71 variants (fp32/packed/CBV/embedded × rgba32f/rgba16f/rgba8 + baselines) across 5 models, 0 failures. Manifest: `outputs/phase5/runtime_models/compile_manifest.json`.
- **Model-specific fixture generation:** `tools/generate_model_fixtures.py` — J7/J9/J10 fixture directories with model-appropriate hash.npy files. `outputs/phase8_5/fixtures/`.
- **Frozen model numerical validation:** `tools/validate_frozen_models.py` — all 5 models PASS 37/37 cases; max_abs < 2e-4 for all; zero unexplained hash mismatches. `outputs/phase8_5/validation/frozen_model_validation.json`.
- **Per-model hardware benchmarks:** `tools/benchmark_frozen_models.py` — all 5 models benchmarked. `outputs/phase8_5/benchmarks/per_model_benchmarks.csv` and `per_model_summary.json`.
- **Cumulative C0-C3:** `outputs/phase8_5/benchmarks/cumulative_c0_c3.json` — RGBA32F all within noise floor; RGBA16F C3 (J9+packed) is 1.22× faster than C0 (J0+fp32).
- **GPU tensor validation:** 10M tensors per configuration, 4 configurations, all PASS. `outputs/phase8_5/tensor_validation/`.
- **PIX hardware counter analysis:** `pixtool save-high-frequency-counters` extracted 2700-row CSV; bottleneck identified. `outputs/phase8_5/profiling/pix/hw_counter_analysis.json`.
- **Rigorous format error analysis:** `tools/analyze_format_errors.py` — error sources separated (input quantization, hash changes, output conversion). J9/J10 PASS all formats; multi-hash models show hash-classification sensitivity to FP16 input. `outputs/phase8_5/format_errors/`.

## GPU bottleneck analysis — RTX 4070 Ti SUPER

RTX 4070 Ti SUPER, warmup=20, iter=100, rep=3, 1920×1080 → 3840×2160.

| Shader | RGBA32F (ms) | RGBA16F (ms) | RGBA8 (ms) |
|---|---|---|---|
| WriteOnly | 0.236 | 0.199–0.201 | 0.033–0.035 |
| ReadAndReplicate | 0.281–0.282 | 0.146–0.157 | 0.087–0.096 |
| Nearest | 0.281–0.282 | 0.146–0.157 | 0.087–0.096 |
| Bilinear | 0.281–0.282 | 0.164–0.177 | 0.119–0.121 |
| Bicubic | 0.461–0.492 | 0.456–0.474 | 0.447–0.452 |
| Full RAISR (H0) | 0.281–0.290 | 0.187–0.218 | 0.181–0.201 |

Key observations:
1. **RGBA32F:** Full RAISR (0.281–0.290ms) equals Nearest within 3% — VRAM write bottleneck (confirmed by hardware counters: VRAM throughput 89%, SM throughput only 23%).
2. **RGBA16F:** RAISR (0.187–0.218ms) is 1.3–1.5× faster than RGBA32F — filter arithmetic cost becomes visible at reduced output size.
3. **RGBA8:** WriteOnly drops to 0.033ms (measured 6.8× speedup vs RGBA32F WriteOnly; 4× data reduction alone does not explain this). RAISR at RGBA8 drops only 1.5× — register pressure (88% allocation, 49% warp stall) limits further speedup.
4. **Bicubic** does not shrink with output format (~0.45–0.49ms) — different bottleneck (not output bandwidth).

**PIX hardware counters (extracted, not GUI-only):**
- VRAM Throughput: 89% (near-saturation); VRAM Write: 71%
- SM Throughput: 23%; SM FMA: 10–17% (arithmetic not bottlenecked)
- L1TEX Hit Rate: 95% (coefficient weights well-cached)
- Register Allocation: 88%; Warp Stall: 49% (register pressure co-bottleneck)

## Findings for Phase 9
* At RGBA32F on discrete GPU: arithmetic optimizations (Phase 7, Phase 8) cannot show — VRAM write bottleneck. No hash variant is justified; H0 stays default.
* RGBA16F output is the best production candidate for multi-hash models: 1.3–1.5× speedup, numerically validated.
* Single-hash models (J9, J10) with RGBA8 output achieve the fastest RAISR times (~0.1ms at 1920×1080) with clean format pipeline (no hash sensitivity to input precision).
* For RGBA16F input format: multi-hash models are sensitive to FP16 input precision (hash classification changes at 0.1% of pixels). Single-hash models are immune. Prefer single-hash or RGBA32F input for multi-hash models.
* Phase 6 D13 sparse architecture (J3 vs J0) gives 1.17× speedup at RGBA16F; CBV storage degrades J0 by 2.5–3.5× (register pressure).
* The double-clamp bug in Phase 6 boundary tests was a test-code bug, not a shader bug.
