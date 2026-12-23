# Phase 10.6.1 Windows runbook

## Requirements
Windows x64, Direct3D 12 GPU (SM 6.2+), Visual Studio C++ tools, CMake, Windows SDK `dxc.exe`, `uv`, the four exports under
`outputs/phase10/runtime_models/`, the three GameIR frames under `datasets/gameir/` (absent ones are reported BLOCKED),
PIX for Windows for the capture cross-check, and the FSR1 headers in `build/third_party/fsr1` (fetched by any configure
at the pinned commit `a21ffb8f6c13233ba336352bdff293894c706575`).

**Before timing: close every other GPU workload** (including WSL / CUDA training; check `nvidia-smi`). The runner records
the idle load before and after each protocol and marks rows `COMPETING_GPU_LOAD` when it exceeds 10 %.

## Commands (repository root)
```powershell
.\scripts\Run-Phase10_6_1.ps1 -Mode All -Seed 1061                       # everything, new run directory
.\scripts\Run-Phase10_6_1.ps1 -Mode Preflight -Probe j3_d1               # short single-model probe
.\scripts\Run-Phase10_6_1.ps1 -Mode Validate    -RunDir artifacts\phase10_6_1\<id> -SkipBuild
.\scripts\Run-Phase10_6_1.ps1 -Mode Benchmark   -RunDir artifacts\phase10_6_1\<id> -SkipBuild -Seed 1061
.\scripts\Run-Phase10_6_1.ps1 -Mode Investigate -RunDir artifacts\phase10_6_1\<id> -SkipBuild -Seed 1061
.\scripts\Run-Phase10_6_1.ps1 -CpuOnly -RunDir artifacts\phase10_6_1\<id>   # tests + tables from evidence, no GPU
```
`-AdapterIndex N` selects the adapter. `Validate` exits 1 while recorded comparisons fail. Nothing is appended: a protocol
or validation directory that already exists is refused; use a new `-RunDir` to rerun.

Rebuilding the narrative: `timing_notes.md` and `shader_notes.md` in the run directory are copied into the generated
`timing_audit.md` / `shader_audit.md`.

## PIX
`Investigate` captures 4K Bilinear, J3-D1, J9-D1, EASU and EASU+RCAS with `pixtool` programmatic capture and exports the
event list. Manual alternative: open `pix/capture.wpix` in PIX, start analysis, inspect PSO, resources, barriers and
dispatch size per event. Timing capture (queue gaps; PIX may require elevation):
```powershell
pixtool launch <RaisrBenchmark.exe> --timing --working-directory=<run>\pix --command-line="--jobs jobs.tsv --out native-timing" `
  take-new-timing-capture <run>\pix\timing.wpix --duration=10
```
