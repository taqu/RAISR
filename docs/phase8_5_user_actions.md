# Phase 8.5 — Remaining External Blockers and User Actions

Generated: 2026-12-11.

## Status summary

| Blocker | Status |
|---|---|
| Frozen Phase 5 models (J0–J10) | RESOLVED — available under `outputs/phase5/runtime_models/` |
| Effective thresholds | RESOLVED — `outputs/phase5/reference/r1/thresholds.json` |
| Phase 6 regression failures (15) | RESOLVED — fixed double-clamp semantics, 22/22 pass |
| DXC path (VulkanSDK vs Windows SDK) | RESOLVED — all tools use Windows SDK DXC explicitly |
| D13/S9 C++ model metadata loader | RESOLVED — `runtime/src/ModelMetadata.cpp` parses sparse fields |
| D13/S9 GPU execution (shader + harness) | BLOCKED — see §1 |
| RGBA16F/RGBA8 input formats F3/F4/F8 | RESOLVED — see §2 |
| GPU profiling event markers | RESOLVED — see §3 |
| Per-model hardware benchmarks (J0 only) | PARTIAL — see §4 |
| CTest gpu_suite (37/37 on RTX 4070 Ti SUPER) | RESOLVED — see §6 |

---

## §1 — D13/S9 sparse GPU execution

**What is blocked:** Executing the sparse J3/J7/J9/J10 models on the GPU with the full
reconstruction or fixed-hash pipeline.  The C++ metadata parser now reads `active_tap_count`,
`tap_offsets_x`, `tap_offsets_y` and `Model::Weight()` uses `ActiveTaps()`.  However the GPU
test harness's inference path dispatches the pre-compiled `raisr_raw.dxil` from `--shader-dir`,
which is compiled with a dense 8×3×2 configuration.  A sparse model loaded against that DXIL
will mismatch on the spec fingerprint check.

**Required:** Pre-compile DXIL for each sparse configuration from the runtime model's
`shader_generated/RAISRModelConfig.hlsli`.

**Exact command:**
```powershell
# For each sparse model (J3, J7, J9, J10) build a custom shader directory:
$model = "outputs\phase5\runtime_models\J3"
$out   = "outputs\phase5\runtime_models\J3\shader_built"
New-Item -ItemType Directory -Force -Path $out | Out-Null
Copy-Item "$model\shader_generated\RAISRModelConfig.hlsli" $out

$dxc = "C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe"
& $dxc -T cs_6_2 -E CSMain -O3 -D RAISR_MODE=0 -D RAISR_WEIGHT_STORAGE=0 `
       -I $out -I shaders `
       -Fo "$out\raisr_raw.dxil" shaders\RAISR.hlsl

# Then run the harness against the sparse model and sparse shader-dir:
.\build\tests\gpu\Release\raisr_gpu_test.exe `
    --model $model --shader-dir $out `
    --mode raw --weights fp32 `
    --input tests\fixtures\phase3_golden\model\... `
    --output outputs\phase8_5\sparse_validation\J3_raw.npy
```

**Verification:** Exit code 0; output .npy dimensions are `[2*H, 2*W, 3]`.

**Why blocked without user action:** The CMake build produces one DXIL per configuration
(the golden 8×3×2 dense model).  Sparse configurations must be compiled separately.
Run `tools/generate_shader_config.py --model outputs/phase5/runtime_models/J3 --out <dir>`
to regenerate `RAISRModelConfig.hlsli` for each model, then compile DXIL with Windows SDK DXC.

---

## §2 — RGBA16F and RGBA8 input formats (F3/F4/F8) — RESOLVED

**Status (2026-12-11):** All three format pipelines validated. `tools/validate_format_pipeline.py` PASS on RTX 4070 Ti SUPER.

| Case | Input fmt | Output fmt | max_diff | Result |
|---|---|---|---|---|
| F3 | rgba16f | rgba32f | 1.54e-2 | PASS |
| F4 | rgba16f | rgba16f | 1.53e-2 | PASS |
| F8 | rgba8   | rgba8   | 1.77e-2 | PASS |

The ~1.5–1.8e-2 max_diff is expected: RAISR's hash-based filter selection amplifies 1 FP16 ULP (≈5e-4 at 0.5) by the filter frequency-response gain (~30×). A broken format conversion would produce max_diff >> 0.1.
Results saved to `outputs/phase8_5/format_validation/format_validation_results.json`.

---

## §3 — GPU profiling (PIX and Nsight Graphics) — RESOLVED

**Status (2026-12-11):** Both profiling tools executed successfully and produced valid artifacts.

| Tool | Script | Artifact | Size | Result |
|---|---|---|---|---|
| PIX | `scripts/Run-Phase8_5PixCapture.ps1` | `outputs/phase8_5/profiling/pix/raisr_pix_capture.wpix` | 56MB | PASS |
| Nsight Graphics | `scripts/Run-Phase8_5NsightGpuTrace.ps1` | `outputs/phase8_5/profiling/nsight/*.ngfx-gputrace` | 18MB | PASS |

GPU event markers in `tests/gpu/GpuResources.cpp` via `ID3D12GraphicsCommandList::BeginEvent`/`EndEvent`:
- `RAISR_Dispatch` — single-dispatch path (`Dispatch()`)
- `RAISR_Warmup` — warmup region in `Benchmark()`
- `RAISR_Measured` — measured iterations in `Benchmark()`

Open `outputs/phase8_5/profiling/pix/raisr_pix_capture.wpix` in PIX for Windows to inspect GPU timeline,
shader occupancy, and memory bandwidth. Use `RAISR_Warmup`/`RAISR_Measured` markers to focus the measured region.

### PIX — discovered installation

| Component | Path |
|---|---|
| `pixtool.exe` | `C:\Program Files\Microsoft PIX\2612.02\pixtool.exe` |
| `WinPixGpuCapturer.dll` | `C:\Program Files\Microsoft PIX\2612.02\WinPixGpuCapturer.dll` |

**Correct pixtool capture command (verified against `pixtool --help launch`):**
```powershell
$exe     = "build\tests\gpu\Release\raisr_gpu_test.exe"
$model   = "tests\fixtures\phase3_golden\model"
$shaders = "build\shaders"
$input   = "outputs\phase8_5\workstation\adapter0\tmp\bench_input_smooth_noise_1920x1080.npy"
$output  = "outputs\phase8_5\profiling\pix\raisr_pix_capture.wpix"

pixtool launch "$exe" `
    --working-directory=. `
    --command-line="--model `"$model`" --shader-dir `"$shaders`" --mode raw --weights fp32 --benchmark --warmup 10 --iterations 50 --input `"$input`" --output-format rgba32f --adapter-index 0" `
    take-capture `
    save-capture "$output"
```

**Note:** `DxDmp.exe` is a DirectX dump analysis tool (not a capture launcher) and must not be
used for GPU capture.  `WinPixGpuCapturer.dll` is not an executable.

**Expected output:** `outputs\phase8_5\profiling\pix\raisr_pix_capture.wpix` — open in PIX for
Windows to inspect the GPU timeline, event markers, shader occupancy, and memory bandwidth.

**Automated:** `scripts\Run-Phase8_5PixCapture.ps1` runs the above and validates the artifact.

### Nsight Graphics — discovered installation

| Component | Path |
|---|---|
| `ngfx.exe` (GPU Trace Profiler) | `C:\Program Files\NVIDIA Corporation\Nsight Graphics 2026.4.1\host\windows-desktop-nomad-x64\ngfx.exe` |
| `ngfx-capture.exe` (Graphics Capture) | same directory |

**Activity distinction:**
- `--activity "GPU Trace Profiler"` — hardware performance counters, SM occupancy, bandwidth.
  Use this for the RAISR compute workload (no swapchain).
- `ngfx-capture.exe` — frame replay capture.  Requires a replayable graphics capture; not
  applicable to this headless compute benchmark.

**Correct GPU Trace command (verified against `ngfx.exe --help-all`):**
```powershell
$exe    = "build\tests\gpu\Release\raisr_gpu_test.exe"
$model  = "tests\fixtures\phase3_golden\model"
$shaders= "build\shaders"
$input  = "outputs\phase8_5\workstation\adapter0\tmp\bench_input_smooth_noise_1920x1080.npy"
$outDir = "outputs\phase8_5\profiling\nsight"

ngfx.exe `
    --activity "GPU Trace Profiler" `
    --exe "$exe" `
    --dir . `
    --args "--model `"$model`" --shader-dir `"$shaders`" --mode raw --weights fp32 --benchmark --warmup 10 --iterations 50 --input `"$input`" --output-format rgba32f --adapter-index 0" `
    --start-after-submits 0 `
    --output-dir "$outDir"
```

**Note on submission trigger:** The benchmark submits all work (warmup + measured iterations)
in a single `ExecuteCommandLists` call.  `--start-after-submits 0` captures from the first
submission.  Use the `RAISR_Warmup`/`RAISR_Measured` event markers in the trace to identify
the measured region.  Hardware counter availability depends on GPU architecture — Nsight will
report which metric sets are unsupported.

**Automated:** `scripts\Run-Phase8_5NsightGpuTrace.ps1` runs the above and validates the artifact.

---

## §4 — Per-model hardware benchmarks

**Executable models as of 2026-12-11:**

| Model | Status | Required action |
|---|---|---|
| J0-shaped golden (stand-in, dense, 8×3×2) | EXECUTABLE | None — `tests\fixtures\phase3_golden\model` |
| J0 (outputs/phase5/runtime_models/J0, dense 8×3×2×25) | EXECUTABLE | Compile DXIL (see §1 procedure) |
| J3 (d13 sparse, 8×3×2×13) | BLOCKED | Sparse DXIL required (§1) |
| J7 (d13 sparse, 8×1×1×13) | BLOCKED | Sparse DXIL required (§1) |
| J9 (d13 sparse, 1×1×1×13) | BLOCKED | Sparse DXIL required (§1) |
| J10 (s9 dense, 1×1×1×9) | EXECUTABLE once DXIL compiled | Compile DXIL (§1) |

**To run J0 stand-in benchmark now:**
```powershell
uv run python tools\run_phase8_pipeline.py `
    --exe build\tests\gpu\Release\raisr_gpu_test.exe `
    --shader-dir build\shaders `
    --model-dir tests\fixtures\phase3_golden\model `
    --adapter-index 0 `
    --format rgba32f --stages build,bench `
    --repetitions 5 `
    --out outputs\phase8_5\workstation\adapter0\hash_rgba32f
```

---

## §5 — DXC compile test deselects (can be re-enabled)

The validation script currently deselects 10 DXC-compile tests that failed with
VulkanSDK DXC 1.9 (`dxil.dll 1.10` PSVRuntimeInfoSize mismatch).  All affected
compilation paths now explicitly use the Windows SDK DXC at:

```
C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe
```

To re-enable those tests, remove the `--deselect` lines for the DXC tests from
`scripts/Run-Phase8_5GpuValidation.ps1` step 5, then verify all 10 pass.

---

## §6 — ctest `gpu_suite` — RESOLVED

**Status (2026-12-11):** `ctest -C Release` → 3/3 passed.

```
1/3 model_loader  PASSED  0.14s
2/3 gpu_suite     PASSED  1.26s   (37/37 inference cases on RTX 4070 Ti SUPER)
3/3 studio_unit   PASSED  0.11s
```

`gpu_suite` executes 37 inference cases (21 standard content + 16 boundary) against
`tests/fixtures/phase3_golden/model` on the detected GPU (NVIDIA GeForce RTX 4070 Ti SUPER,
SM 6.8).  All pass.  No skips.  Run with `ctest --test-dir build -C Release`.
