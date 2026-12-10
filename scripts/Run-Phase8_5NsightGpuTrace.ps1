<#
.SYNOPSIS
    Phase 8.5 NVIDIA Nsight Graphics GPU Trace for the RAISR compute benchmark.

.DESCRIPTION
    Uses ngfx.exe (Nsight Graphics 2026.4.1, discovered in PATH) with the GPU Trace Profiler
    activity to collect hardware performance counters for the RAISR dispatch workload.

    Activity: GPU Trace Profiler (NOT Graphics Capture -- no swapchain is present).
    Trigger: --start-after-submits 0 (trace the first GPU submission, which is the entire
             benchmark: warmup + measured iterations in one command list).
    Event markers (RAISR_Warmup, RAISR_Measured, RAISR_Dispatch) are embedded via D3D12
    BeginEvent/EndEvent and visible in the Nsight Graphics timeline view.

    Reports unsupported hardware metrics explicitly rather than estimating values.
    Keeps command lines, stdout, stderr, and exit codes.

.PARAMETER BuildDir      CMake build directory (default: build).
.PARAMETER ModelDir      Model directory (default: tests\fixtures\phase3_golden\model).
.PARAMETER ShaderDir     Shader directory with *.dxil + shader_config.json (default: build\shaders).
.PARAMETER Input         Input .npy file for the benchmark.
.PARAMETER AdapterIndex  D3D12 adapter index (default: 0).
.PARAMETER Warmup        Warmup iterations (default: 10).
.PARAMETER Iterations    Measured iterations (default: 50).
.PARAMETER OutputDir     Trace output directory (default: outputs\phase8_5\profiling\nsight).
.NOTES
    Exit codes: 0 trace artifact produced and validated | 1 failure | 2 dependency missing
    GPU Trace Profiler is distinct from Graphics Capture (ngfx-capture.exe); this script uses ngfx.exe.
#>
[CmdletBinding()]
param(
    [string]$BuildDir      = "build",
    [string]$ModelDir      = "tests\fixtures\phase3_golden\model",
    [string]$ShaderDir     = "",
    [string]$Input         = "",
    [int]$AdapterIndex     = 0,
    [int]$Warmup           = 10,
    [int]$Iterations       = 50,
    [string]$OutputDir     = "outputs\phase8_5\profiling\nsight"
)
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$log = Join-Path $OutputDir "nsight_trace_log.txt"
function Log([string]$m) { $l = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $m; Write-Host $l; Add-Content $log $l }
function Fail([string]$m) { Log "FAIL: $m"; exit 1 }

# --- 1. Discover ngfx.exe ---
$ngfx = Get-Command "ngfx.exe" -ErrorAction SilentlyContinue
if (-not $ngfx) { Fail "ngfx.exe not found in PATH. Install NVIDIA Nsight Graphics and ensure its directory is in PATH." }
# Capture version string
$ngfxVersion = & $ngfx.Source --version 2>&1 | Select-Object -First 2
Log "ngfx.exe: $($ngfx.Source)"
Log "version:  $($ngfxVersion -join ' | ')"

# --- 2. Resolve paths ---
$exe = Join-Path $BuildDir "tests\gpu\Release\raisr_gpu_test.exe"
if (-not (Test-Path $exe)) { Fail "raisr_gpu_test.exe not found at $exe -- run cmake --build $BuildDir --config Release first" }
if (-not $ShaderDir) { $ShaderDir = Join-Path $BuildDir "shaders" }
if (-not (Test-Path (Join-Path $ShaderDir "shader_config.json"))) { Fail "shader_config.json not found in $ShaderDir" }
if (-not (Test-Path $ModelDir)) { Fail "Model directory not found: $ModelDir" }
if (-not $Input) {
    $Input = "outputs\phase8_5\workstation\adapter$AdapterIndex\tmp\bench_input_smooth_noise_1920x1080.npy"
}
if (-not (Test-Path $Input)) {
    Fail "Input .npy not found: $Input`nRun Run-Phase8_5GpuValidation.ps1 first to generate benchmark inputs, or supply --Input."
}

Log "exe:        $exe"
Log "model:      $ModelDir"
Log "shader-dir: $ShaderDir"
Log "input:      $Input"
Log "adapter:    $AdapterIndex"
Log "warmup:     $Warmup   iterations: $Iterations"

# --- 3. Build benchmark arguments as a response file ---
# ngfx.exe --args has the same quoting issue as pixtool --command-line.
# Use @response-file: raisr_gpu_test.exe reads arguments line-by-line from the file.
$rspFile = Join-Path $OutputDir "benchmark.rsp"
$benchArgLines = @(
    "--model", $ModelDir,
    "--shader-dir", $ShaderDir,
    "--mode", "raw",
    "--weights", "fp32",
    "--benchmark",
    "--warmup", "$Warmup",
    "--iterations", "$Iterations",
    "--input", $Input,
    "--output-format", "rgba32f",
    "--adapter-index", "$AdapterIndex"
)
Set-Content $rspFile ($benchArgLines -join "`n") -Encoding UTF8
$rspAbsolute = (Resolve-Path $rspFile).Path
Log "response file: $rspAbsolute"

$cmdLog = Join-Path $OutputDir "ngfx_command.txt"
Log "output dir: $OutputDir"
$outDirAbsolute = (Resolve-Path $OutputDir).Path

# --- 4. Save command for reproducibility ---
# ngfx.exe GPU Trace Profiler:
#   --activity "GPU Trace Profiler"   selects hardware counter collection (not frame replay)
#   --start-after-submits 0           trace the first GPU submission (warmup+measured in one cmd list)
#   --output-dir                      directory where the .ngtrace report is written
# Note: the benchmark has no Present calls; use submission-based trigger, not frame-based.
$ngfxArgs = @(
    "--activity", "GPU Trace Profiler",
    "--exe", $exe,
    "--dir", (Get-Location).Path,
    "--args", "@$rspAbsolute",
    "--start-after-submits", "0",
    "--output-dir", $outDirAbsolute
)
$fullCmd = "ngfx.exe " + ($ngfxArgs | ForEach-Object { if ($_ -match '\s') { "`"$_`"" } else { $_ } }) -join " "
Set-Content $cmdLog $fullCmd -Encoding UTF8
Log "command: $fullCmd"

# --- 5. Run ngfx.exe ---
$stdoutFile = Join-Path $OutputDir "ngfx_stdout.txt"
$stderrFile = Join-Path $OutputDir "ngfx_stderr.txt"
Log "launching Nsight Graphics GPU Trace Profiler..."
# Use & operator: Start-Process does not properly quote multi-word arguments like "GPU Trace Profiler".
$stdoutContent = & $ngfx.Source --activity "GPU Trace Profiler" --exe $exe --dir (Get-Location).Path --args "@$rspAbsolute" --start-after-submits 0 --output-dir $outDirAbsolute 2>&1
$rc = $LASTEXITCODE
$stdout = $stdoutContent -join "`n"
Set-Content $stdoutFile $stdout -Encoding UTF8
Set-Content (Join-Path $OutputDir "ngfx_exit_code.txt") "$rc" -Encoding UTF8
Log "ngfx exit code: $rc"
if ($stdout) { Log "stdout: $($stdout.Substring(0, [Math]::Min(2000, $stdout.Length)))" }

# --- 6. Validate trace artifact ---
# Nsight 2026.x saves traces as *.ngfx-gputrace; older versions used *.ngtrace or *.ngfx.
$traceFiles = Get-ChildItem $OutputDir -Filter "*.ngfx-gputrace" -ErrorAction SilentlyContinue
if (-not $traceFiles) { $traceFiles = Get-ChildItem $OutputDir -Filter "*.ngtrace" -ErrorAction SilentlyContinue }
if (-not $traceFiles) { $traceFiles = Get-ChildItem $OutputDir -Filter "*.ngfx" -ErrorAction SilentlyContinue }
if (-not $traceFiles) {
    Log "WARNING: no .ngtrace artifact found in $OutputDir (ngfx exit $rc)"
    Log "Possible causes:"
    Log "  - GPU Trace Profiler requires NVIDIA GPU; on non-NVIDIA hardware use PIX instead"
    Log "  - Submission-based trigger (--start-after-submits 0) may not fire if no GPU work is detected"
    Log "  - Try opening Nsight Graphics manually: Activity=GPU Trace Profiler, exe=$exe, args=@$rspAbsolute"
    if ($rc -ne 0) { Fail "ngfx.exe exited with code $rc and no trace artifact produced." }
    Log "ngfx.exe exited 0 but no trace found -- check $OutputDir for any output files."
    exit 1
}
$primary = $traceFiles | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$sz = $primary.Length
Log "PASS: trace artifact validated ($([math]::Round($sz/1024))KB): $($primary.FullName)"
Log "Open in Nsight Graphics to view: SM occupancy, L2 hit rate, DRAM bandwidth, shader pipeline analysis."
Log "Use event markers (RAISR_Warmup / RAISR_Measured / RAISR_Dispatch) to focus on the measured region."
Log "UNSUPPORTED METRICS: hardware counter availability depends on GPU architecture."
Log "  SM occupancy, Warp efficiency, L1/L2 cache statistics -- check Nsight range availability panel."
exit 0
