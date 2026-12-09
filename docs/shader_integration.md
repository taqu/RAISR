# Integration and harness

Build (Windows, VS2022, CMake ≥3.24, Windows SDK DXC with `dxil.dll`):
```
cmake --preset <preset> ; cmake --build build --config Release ; ctest --test-dir build -C Release
```
Shaders compile to `build/shaders/*.dxil` (default model: `tests/fixtures/phase3_golden/model`, override `-DRAISR_MODEL_DIR=`).
Harness `build/tests/gpu/Release/raisr_gpu_test.exe`: D3D12 compute queue, root signature `[0] CBV b0, [1] SRV table t0..t2, [2] UAV table u0..u2`, debug layer, timestamp queries.
Exit codes: 0 pass, 1 fail, 2 usage, 10 no GPU, 11 unsupported SM, 12 missing/incompatible model. A skip is never a pass.
Python: `tools/compare_gpu_reference.py`, `tools/evaluate_gpu_quality.py`, `tools/inspect_shader.py`, `tools/make_diagnostic_models.py`, `benchmarks/benchmark_gpu_reference.py`.
Tests: `pytest tests/unit/phase3` (CPU/compile), `pytest -m gpu tests/integration/test_phase3_gpu.py` (needs build + adapter; skips otherwise).
