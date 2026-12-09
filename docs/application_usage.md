# RAISR Studio usage (headless build)

Build (Windows 10/11, VS2022, CMake ≥ 3.24, Windows SDK with DXC + `dxil.dll`, `uv`):
```
uv sync
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release
```
Output: `build/samples/D3D12/Release/RAISRStudio.exe` with `shaders/` staged beside it. **The interactive Win32/Dear ImGui viewer is not part of this build**; without `--headless` the program says so and exits 2.

```
RAISRStudio.exe --list-adapters
RAISRStudio.exe --headless --input lr.png --method bicubic --output out.png
RAISRStudio.exe --headless --input lr.png --method raisr --model tests/fixtures/phase3_golden/model --output out.npy
RAISRStudio.exe --headless --evaluate --input lr.png --reference hr.png --model <dir> --all-baselines --border 4 --output-dir outputs/phase4/evaluation
RAISRStudio.exe --headless --benchmark --config configs/phase4/benchmarks/reference_4k.toml --output-dir outputs/phase4/benchmarks
```
Options: `--adapter-index N | --adapter-name S | --warp`, `--debug-layer`, `--shader-dir`, `--warmup/--iterations` (override config). Exit codes: 0 ok, 1 failure, 2 usage/config, 10 no GPU, 11 unsupported SM, 12 model/shader missing or incompatible.

* Image formats: PNG, JPEG, BMP, TIFF (WIC, 8-bit codes/255, **no colour management**, alpha dropped) and `.npy` float32 (lossless). Saving `.png` etc. quantises to 8 bit (visual inspection only); use `.npy` for numerical work.
* A pair is accepted only when HR = 2×LR in both dimensions (exit 2 otherwise).
* Metrics (`--evaluate`): RGB and BT.601-luma PSNR/MAE/RMSE/max error, per-phase luma MAE, border excluded; infinite PSNR is written as the string `"inf"`. SSIM is not native: `tools/compare_application_results.py` (authoritative Python backend, also verifies native-vs-Python parity).
* Any model shown is **experimental**: trained and evaluated on synthetic data only; production approval is blocked on natural-image validation.
