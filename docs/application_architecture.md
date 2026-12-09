# RAISR Studio architecture (current build: headless front end)

```
RAISRStudio.exe (samples/D3D12: main.cpp CLI, ImageIO, Metrics, Benchmark)
        |
raisr_upscaler  runtime/include/raisr/Upscaler.h  (no GUI dependency)
        |
raisr_d3d12     tests/gpu/{D3D12Context,GpuResources,GpuReadback,NpyIO}  (Phase 3 infrastructure, shared)
        |
HLSL compute    shaders/RAISR.hlsl (Phase 3, unmodified)   shaders/baseline/Baseline.hlsl (new)
```
* `raisr::Upscaler` (method = nearest | bilinear | bicubic | raisr) owns one pipeline + weights + image resources. `SetInput`, `Run` (dispatch + readback), `Benchmark` (timestamp pairs, no readback in the loop). It never touches a GUI.
* RAISR: loads/validates the model with the Phase 3 loader and refuses any model whose specialization differs from the compiled `shader_config.json` (exit code 12). The model fingerprint (trained model) and the specialization fingerprint (shader-affecting values) are kept separate and recorded.
* Baselines use the same root signature, thread mapping (one LR pixel per thread writing its 2×2 block), RGBA32F formats and dispatch grid as RAISR, so timings are comparable. A single zero `float4` is bound as the unused t1 buffer.
* Command queue: **compute** (Phase 3 continuity). A direct queue is required for presentation and is not implemented. Reports state the queue.
* Resource lifetime: every operation waits for the fence (inherited from Phase 3). This is acceptable for headless use and is **not** the deferred-destruction scheme the brief requires for an interactive application.
* Shader cache: one specialization per `--shader-dir` (what CMake built). Multi-specialization selection, runtime DXC compilation and hot reload are not implemented.

## Baseline definitions (`shaders/baseline/Baseline.hlsl`, mirrors `src/raisr/interpolation.py`)
Pixel-centre convention `src = (dst+0.5)/2 − 0.5`, clamp-to-edge, interpolation on gamma-encoded RGB, output clipped to [0,1] (the CPU reference does not clip; the comparison clips it). Bilinear: 2 taps/axis, manual lerp (no hardware sampler; the hardware-sampler baseline E2 is not implemented). Bicubic: Keys kernel a = −0.5 (Catmull-Rom), 4 taps/axis, weights sum to 1. Nearest: `floor(dst/2)`.
