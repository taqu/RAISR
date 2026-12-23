# Phase 10.6 — Complete Missing GPU Validation Infrastructure

## Problem

The current GPU benchmark instructions require the following command:

`cmake --build build --config Release --target RaisrBenchmark`

However, no `RaisrBenchmark` project or CMake target exists in the repository.

The FSR1 GPU reference validation tool is also missing.

These are implementation deficiencies, not limitations of the user's execution environment.

The target Windows machine is equipped with an NVIDIA GeForce RTX 4070 Ti SUPER, and uv is available.

## 1. Audit Existing Infrastructure

Inspect all existing GPU validation and benchmarking infrastructure developed during previous phases, including:

- CMake targets
- D3D12 device and command queue management
- HLSL compilation
- Texture upload and readback
- GPU timestamp queries
- PIX integration
- CPU/GPU output validation
- PowerShell execution scripts

Reuse existing working components wherever possible. Do not introduce redundant D3D12 infrastructure.

## 2. Implement the GPU Benchmark

Create a buildable benchmark executable or extend an existing executable to support:

- J10-R1
- G1-J9-D1
- G1-J3-D1
- J3-R1
- Bilinear
- Bicubic
- Lanczos2
- Official FSR1 EASU
- Official FSR1 EASU + RCAS

Measure actual GPU execution time using D3D12 timestamp queries.

Support the following resolution pairs:

- 960×540 → 1920×1080
- 1280×720 → 2560×1440
- 1920×1080 → 3840×2160

Follow the existing Phase 10.6 measurement protocol.

Validate CPU/GPU output consistency before accepting performance measurements.

## 3. Implement FSR1 GPU Reference Validation

Integrate the official AMD FidelityFX FSR 1 HLSL implementation from a pinned Git commit.

Reuse the same D3D12 infrastructure for:

- EASU-only validation
- RCAS-only validation
- EASU+RCAS validation
- FP32 texture readback
- CPU/GPU numerical comparison

Do not require manual interaction with the AMD sample application.

## 4. Provide a Single Execution Entry Point

Implement and verify:

`.\scripts\Run-Phase10_6-GpuValidation.ps1`

The script must automatically:

1. Check prerequisites.
2. Configure and build the required CMake targets.
3. Validate GPU outputs.
4. Execute FSR1 reference validation.
5. Execute GPU benchmarks.
6. Export results using the existing result schemas.
7. Run Python analysis through uv.
8. Generate Pareto analysis and update the Phase 10.6 report.

The script must propagate failures correctly and support resuming completed stages.

## 5. Acceptance Criteria

- All documented CMake targets actually exist.
- All required executables can be built in Release mode.
- All documented PowerShell commands correspond to implemented scripts.
- No manual source-code modification is required from the user.
- Existing trained coefficients and human preference responses are preserved.
- GPU execution is performed directly when the available environment permits.
- If GPU execution is unavailable, provide a verified build and a complete executable user-side package.

Do not mark infrastructure as complete merely because documentation, manifests, or result schemas exist.

Do not begin Phase 11 until the remaining GPU validation results have been collected and evaluated.
