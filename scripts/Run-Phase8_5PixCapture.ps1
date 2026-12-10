<#
.SYNOPSIS
    Phase 8.5 PIX GPU capture for the RAISR compute benchmark.

.DESCRIPTION
    Uses pixtool 2612.02 (discovered in PATH) to launch raisr_gpu_test with a GPU capture.
    Command flow: pixtool launch <exe> take-capture save-capture <output>

    The capture will contain RAISR_Dispatch, RAISR_Warmup, and RAISR_Measured GPU event
    markers (D3D12 BeginEvent/EndEvent) added in GpuResources.cpp.

    Validation: confirms the .wpix artifact is produced and is non-empty.
    Keeps command lines, stdout, stderr, and exit codes in the output directory.

    Does not substitute warmup dispatches for measured results; event markers separate the two.

.PARAMETER BuildDir      CMake build directory (default: build).
.PARAMETER ModelDir      Model directory (default: tests\fixtures\phase3_golden\model).
.PARAMETER ShaderDir     Shader directory with *.dxil + shader_config.json (default: build\shaders).
.PARAMETER Input         Input .npy file for the benchmark.
.PARAMETER AdapterIndex  D3D12 adapter index (default: 0).
.PARAMETER Warmup        Warmup iterations (default: 10).
.PARAMETER Iterations    Measured iterations (default: 50).
.PARAMETER OutputDir     Capture output directory (default: outputs\phase8_5\profiling\pix).
.NOTES
    Exit codes: 0 capture produced and validated | 1 failure | 2 dependency missing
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
    [string]$OutputDir     = "outputs\phase8_5\profiling\pix"
)
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$log = Join-Path $OutputDir "pix_capture_log.txt"
function Log([string]$m) { $l = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $m; Write-Host $l; Add-Content $log $l }
function Fail([string]$m) { Log "FAIL: $m"; exit 1 }

# --- 1. Discover pixtool ---
$pixTool = Get-Command "pixtool.exe" -ErrorAction SilentlyContinue
if (-not $pixTool) { Fail "pixtool.exe not found in PATH. Install Microsoft PIX and ensure its directory is in PATH." }
$pixVersion = & $pixTool.Source --help 2>&1 | Select-String "^Usage:" | Select-Object -First 1
Log "pixtool: $($pixTool.Source)"
$pixDir = Split-Path $pixTool.Source
$pixGpuCapturerDll = Join-Path $pixDir "WinPixGpuCapturer.dll"
if (-not (Test-Path $pixGpuCapturerDll)) { Fail "WinPixGpuCapturer.dll not found at $pixGpuCapturerDll" }
Log "WinPixGpuCapturer.dll: $pixGpuCapturerDll"

# --- 2. Resolve paths ---
$exe = Join-Path $BuildDir "tests\gpu\Release\raisr_gpu_test.exe"
if (-not (Test-Path $exe)) { Fail "raisr_gpu_test.exe not found at $exe -- run cmake --build $BuildDir --config Release first" }
if (-not $ShaderDir) { $ShaderDir = Join-Path $BuildDir "shaders" }
if (-not (Test-Path (Join-Path $ShaderDir "shader_config.json"))) { Fail "shader_config.json not found in $ShaderDir" }
if (-not (Test-Path $ModelDir)) { Fail "Model directory not found: $ModelDir" }
if (-not $Input) {
    # Try the standard benchmark input produced by run_phase8_5_diagnostics.py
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

# --- 3. Build the benchmark arguments as a response file ---
# pixtool --command-line=<value> does not support values with spaces.
# raisr_gpu_test.exe supports @response-file: arguments are read line-by-line from a file.
# pixtool passes --command-line=@<rsp-path> (no spaces → parses correctly).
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

$captureFile = Join-Path $OutputDir "raisr_pix_capture.wpix"
$cmdLog = Join-Path $OutputDir "pixtool_command.txt"
Log "output capture: $captureFile"

# --- 4. Save the exact command for reproducibility ---
$fullCmd = "pixtool launch `"$exe`" --working-directory=. --command-line=@`"$rspAbsolute`" --captureFromStart take-capture save-capture `"$captureFile`""
Set-Content $cmdLog $fullCmd -Encoding UTF8
Log "command: $fullCmd"

# --- 5. Run pixtool via & operator with @response-file command-line ---
$stdoutFile = Join-Path $OutputDir "pixtool_stdout.txt"
$stderrFile = Join-Path $OutputDir "pixtool_stderr.txt"
Log "launching pixtool GPU capture..."
$stdoutContent = & $pixTool.Source launch "$exe" --working-directory=. "--command-line=@$rspAbsolute" --captureFromStart take-capture save-capture "$captureFile" 2>&1
$rc = $LASTEXITCODE
# Save captured output to files
Set-Content $stdoutFile ($stdoutContent -join "`n") -Encoding UTF8
$stdout = $stdoutContent -join "`n"
$stderr = ""
Set-Content (Join-Path $OutputDir "pixtool_exit_code.txt") "$rc" -Encoding UTF8
Log "pixtool exit code: $rc"
if ($stdout) { Log "stdout: $stdout" }

# --- 6. Validate capture artifact ---
if (-not (Test-Path $captureFile)) {
    Fail "Capture artifact not produced: $captureFile (pixtool exit $rc)`nNote: for compute-only workloads without Present, PIX may not detect a frame boundary. If capture fails, open PIX manually, launch $exe with the benchmark arguments above, and save the capture to $captureFile."
}
$sz = (Get-Item $captureFile).Length
if ($sz -lt 1024) { Fail "Capture file too small ($sz bytes): $captureFile -- likely an empty capture." }
Log "PASS: capture artifact validated ($([math]::Round($sz/1024))KB): $captureFile"
Log "Open in PIX for Windows to inspect: GPU timeline, event markers (RAISR_Warmup / RAISR_Measured / RAISR_Dispatch), shader occupancy, memory bandwidth."
exit 0
