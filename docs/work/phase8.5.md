# Phase 8.5 — Profiling Integration and Blocker Resolution

## Objective

Complete the remaining Phase 8.5 work before proceeding to Phase 9.

The current `phase8_5_user_actions.md` contains incorrect profiler commands and incorrectly classifies several implementation tasks as external blockers.

Do not transfer implementation or command-line investigation tasks to the user.

## 1. Verify Installed Profiling Tools

Discover the actual installation paths and versions of:

- `pixtool.exe`
- `WinPixGpuCapturer.dll`
- WinPixEventRuntime
- `ngfx.exe`
- `ngfx-capture.exe`

Execute the relevant help commands and preserve their output under `outputs/phase8_5/profiling/tool_discovery/`.

Do not invent command-line arguments.

Treat the installed executable's help output as the authoritative source for version-specific syntax.

## 2. Correct PIX Integration

`DxDmp.exe` is a DirectX Dump analysis tool, not a GPU capture launcher.

Remove all incorrect `DxDmp.exe` capture commands.

Do not attempt to execute DLL files as PowerShell commands.

Implement PIX GPU capture using either:

- Verified `pixtool.exe` commands.
- Programmatic capture through WinPixEventRuntime and WinPixGpuCapturer.

Prefer programmatic capture for the headless compute benchmark.

Load the GPU capture library before D3D12 initialization when programmatic GPU capture is enabled.

Provide an optional capture mode without introducing a mandatory PIX installation dependency for normal RAISR execution.

## 3. Correct Nsight Graphics Integration

Distinguish between Graphics Capture and GPU Trace.

Use `ngfx.exe` with the GPU Trace Profiler activity for hardware performance analysis.

Use `ngfx-capture.exe` only when a replayable graphics capture is required.

Verify all arguments against:

- `ngfx.exe --help-all`
- `ngfx-capture.exe --help`

Do not assume that the benchmark presents swapchain frames.

Use submission-based triggers or supported programmatic capture APIs for the compute-only workload.

Select supported hardware metric sets for the detected GPU architecture.

## 4. Implement GPU Event Markers

Integrate WinPixEventRuntime using an optional build configuration.

Add meaningful GPU event ranges around existing pipeline stages, including:

- Input upload
- Warmup
- Hash computation
- Reconstruction
- Measured iterations
- Output readback

Ensure that event markers are visible in PIX and Nsight Graphics.

Do not introduce unnecessary GPU synchronization solely for profiling.

## 5. Implement Automated Profiling Scripts

Create:

- `scripts/Run-Phase8_5PixCapture.ps1`
- `scripts/Run-Phase8_5NsightGpuTrace.ps1`

The scripts must:

- Discover installed profiler versions.
- Validate executable paths and supported arguments.
- Validate model, shader, input, and adapter configuration.
- Capture the intended measured workload.
- Exclude warmup from performance conclusions.
- Preserve command lines, stdout, stderr, and exit codes.
- Validate generated capture artifacts.
- Avoid reporting success merely because the profiler process launched.

Keep instrumented profiling runs separate from normal performance benchmarks.

## 6. Resolve Remaining Implementation Blockers

Complete the remaining code-only tasks described in `phase8_5_user_actions.md`:

- Model-specific DXIL compilation.
- D13/S9 GPU execution.
- RGBA16F and RGBA8 input validation.
- Per-model hardware benchmarks.
- Re-enable previously deselected DXC compilation tests.
- Correct the CTest model configuration.

Do not substitute the Phase 3 golden model for frozen Phase 5 models in final benchmark results.

## 7. Required Deliverables

Produce:

- Corrected profiling scripts.
- Updated GPU benchmark harness.
- PIX capture artifacts.
- Nsight GPU Trace artifacts and exported metrics where supported.
- Per-model benchmark results.
- Updated `phase8_5_report.md`.
- Updated `phase8_5_user_actions.md`.
- Updated `phase9_recommendation.md`.

Report unsupported hardware metrics explicitly rather than estimating or fabricating values.

## 8. Acceptance Criteria

Phase 8.5 is complete only when:

- Profiler command lines are verified against installed versions.
- Capture artifacts are generated and validated.
- Captures contain the intended RAISR dispatch workload.
- GPU event markers identify relevant pipeline stages.
- All feasible implementation blockers are resolved.
- Remaining external blockers are supported by concrete execution evidence.

Only request user intervention for genuine environmental, hardware, permission, or installation constraints.

Do not proceed to Phase 9 while unresolved implementation tasks are incorrectly classified as external blockers.
