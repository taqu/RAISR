# Phase 10.6 GPU Benchmark Instructions

## Status
BLOCKED: D3D12 GPU execution unavailable in agent environment.

## Target hardware
NVIDIA GeForce RTX 4070 Ti SUPER (16 GB)

## Steps

1. Ensure the D3D12 benchmark tool is built in Release mode:
   ```powershell
   cmake --build build --config Release --target RaisrBenchmark
   ```

2. Run the benchmark:
   ```powershell
   .\scripts\Run-Phase10_6-GpuBenchmark.ps1
   ```

3. Import results back:
   ```powershell
   python tools/phase10_6_gpu_benchmark_package.py --import-results artifacts/phase10_6/gpu/raw_timings.json
   ```

## Measurement protocol

- Resolutions: 960×540→1920×1080 (FHD), 1280×720→2560×1440 (QHD), 1920×1080→3840×2160 (4K)
- Warmup: 30 dispatches (discarded)
- Timed: 200 dispatches × 3 repetitions per method/resolution
- Timing scope: GPU timestamp (not CPU wall clock)
- Method order: randomized across repetitions to reduce thermal bias
- Monitor GPU clock throttling; flag if clocks drop >5% during test

## What to record

For each method × resolution:
- Median GPU time (ms), p95 GPU time (ms), std across repetitions
- Upscaling-only time and full pipeline time (hash/lookup + filter + conversions)
- GPU memory allocation (MB)
- Shader configuration: taps, buckets, dispatch count

## Expected output schema
See: artifacts/phase10_6/gpu/result_schema.json

## Notes
- J10-R1 (1 bucket) may eliminate dynamic hash/classification — verify shader dispatches
- FSR1 must be measured as the validated GPU reference, not the CPU Python port
- Label all results with hardware, driver, OS, build settings
