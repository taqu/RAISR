<#
.SYNOPSIS
    Phase 7 coefficient-representation validation and benchmark on a Windows workstation with Direct3D 12 hardware.

.DESCRIPTION
    Uses existing model packages and validation fixtures; it never retrains, normalises or edits a model.
    Required execution order (a failing numerical stage stops performance ranking for that representation):
      1  verify dependencies and model fingerprints
      2  verify D3D12 hardware availability
      3  verify the applicable Phase 6 FP32 baseline (reported UNAVAILABLE if the Phase 6 selected-architecture run does not exist)
      4  compile the required shader variants (DXC)
      5  build the runtime (CMake)
      6  coefficient decoding tests (exhaustive binary16 f16tof32 on the device + the model payload)
      7  fixed-hash numerical validation (fp32 / packed FP16 / FP32 CBV vs model-specific CPU references)
      8  complete reconstruction validation (GPU features) and bit-identity between representations
      9  per-pixel hash equality (GPU vs CPU reference hash)
      10 matched hardware benchmarks (only representations that passed 7-8)
      11 aggregate the actual results

    Two model sources are handled separately and reported separately:
      * the dense export the Phase 3 harness can execute (default tests\fixtures\phase3_golden\model, an 8x3x2 5x5 model with J0's shape);
      * the frozen Phase 5 models J0 J3 J7 J9 J10 (<FrozenRoot>\<id>\weights.npy). If absent they are reported BLOCKED_MODELS_MISSING.
        The sparse-kernel J models also need a sparse-capable harness model loader; until that exists their GPU rows stay BLOCKED
        (their shaders compile in step 4, which is compile-only evidence).

    No placeholder measurements are written: anything not executed is recorded as SKIPPED / BLOCKED with the reason.

.PARAMETER BuildDir      CMake build directory (default: build).
.PARAMETER ModelDir      Dense export directory for GPU execution (default: tests\fixtures\phase3_golden\model).
.PARAMETER FrozenRoot    Frozen Phase 5 models root (default: outputs\phase5\joint_search).
.PARAMETER OutputDir     Result directory (default: outputs\phase7\gpu_validation).
.PARAMETER AdapterIndex  DXGI adapter index (default: first hardware adapter chosen by the harness).
.PARAMETER AdapterName   Adapter name substring (e.g. 4060).
.PARAMETER SkipBuild     Do not run CMake configure/build (the executables and DXIL must already exist).
.PARAMETER SkipBenchmark Run steps 1-9 only.
.PARAMETER Repetitions   Benchmark repetitions per configuration (default 5).
.PARAMETER NoDebugLayer  Run without the D3D12 debug layer (benchmarks always run with the layer OFF regardless).

.NOTES
    Exit codes: 0 all executed stages passed | 1 build/compile failure | 2 dependency missing | 3 numerical validation failure
                4 fixture generation failure | 10 no D3D12 adapter (GPU stages skipped; NOT a pass) | 12 frozen models missing
                (dense-export stages still executed; the frozen-model rows are BLOCKED)
#>
[CmdletBinding()]
param(
    [string]$BuildDir = "build",
    [string]$ModelDir = "tests\fixtures\phase3_golden\model",
    [string]$FrozenRoot = "outputs\phase5\joint_search",
    [string]$OutputDir = "outputs\phase7\gpu_validation",
    [Nullable[int]]$AdapterIndex = $null,
    [string]$AdapterName = "",
    [switch]$SkipBuild,
    [switch]$SkipBenchmark,
    [int]$Repetitions = 5,
    [switch]$NoDebugLayer
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$log = Join-Path $OutputDir "run_log.txt"
$cmdLog = Join-Path $OutputDir "script_commands.jsonl"
$summary = [ordered]@{ started = (Get-Date).ToString("o"); host = $env:COMPUTERNAME; steps = [ordered]@{}; blocked = @() }

function Write-Log([string]$m, [string]$lvl = "INFO") {
    $l = "[{0}] [{1}] {2}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $lvl, $m
    Write-Host $l
    Add-Content -Path $log -Value $l
}

# Runs an executable, records the exact command line and exit code. Returns the exit code (never throws on non-zero).
function Invoke-Logged([string]$Exe, [string[]]$CmdArgs) {
    $t0 = Get-Date
    & $Exe @CmdArgs 2>&1 | Tee-Object -FilePath $log -Append | Out-Host
    $ec = $LASTEXITCODE
    $rec = [ordered]@{ cmd = @($Exe) + $CmdArgs; exit_code = $ec; seconds = [math]::Round(((Get-Date) - $t0).TotalSeconds, 2) }
    Add-Content -Path $cmdLog -Value ($rec | ConvertTo-Json -Compress)
    return $ec
}

function Save-Summary { $summary | ConvertTo-Json -Depth 12 | Set-Content (Join-Path $OutputDir "script_summary.json") -Encoding UTF8 }
function Finish([int]$code, [string]$status) {
    $summary["status"] = $status; $summary["exit_code"] = $code; $summary["finished"] = (Get-Date).ToString("o")
    Save-Summary; Write-Log "RESULT: $status (exit $code)"; exit $code
}

# ---- 1. dependencies and model fingerprints --------------------------------------------------------------------------------
Write-Log "=== Step 1: dependencies and model fingerprints ==="
$deps = [ordered]@{}
foreach ($tool in @("uv", "cmake", "dxc", "git")) {
    $c = Get-Command $tool -ErrorAction SilentlyContinue
    $deps[$tool] = if ($c) { $c.Source } else { "NOT_FOUND" }
    Write-Log ("  {0}: {1}" -f $tool, $deps[$tool])
}
$summary["steps"]["1_dependencies"] = $deps
$missing = @($deps.GetEnumerator() | Where-Object { $_.Value -eq "NOT_FOUND" -and $_.Key -in @("uv", "cmake", "dxc") })
if ($missing.Count -gt 0) { Finish 2 "DEPENDENCY_MISSING" }
$dxcVersion = (& dxc --version 2>&1 | Select-Object -First 1)
$summary["dxc_version"] = "$dxcVersion"
$summary["git_rev"] = (& git rev-parse HEAD 2>$null)

$fixturesRoot = Join-Path $OutputDir "fixtures"
Write-Log "  generating fixtures (no hardware needed) -> $fixturesRoot"
$fxArgs = @("run", "python", "tools\generate_phase7_fixtures.py", "--export-dir", $ModelDir, "--frozen-root", $FrozenRoot, "--output", $fixturesRoot)
$fxEc = Invoke-Logged "uv" $fxArgs
if ($fxEc -ne 0 -and $fxEc -ne 12) { Finish 4 "FIXTURE_GENERATION_FAILED" }
$frozenMissing = ($fxEc -eq 12)
$summary["steps"]["1_fixtures"] = @{ exit_code = $fxEc; frozen_models_missing = $frozenMissing }
if ($frozenMissing) { $summary["blocked"] += "frozen models J0/J3/J7/J9/J10 not found under $FrozenRoot (BLOCKED_MODELS_MISSING)" }

# model fingerprint check: fixture manifest vs the actual export file
$manifestPath = Join-Path $fixturesRoot "golden_8x3x2\manifest.json"
$man = Get-Content $manifestPath -Raw | ConvertFrom-Json
$weightsFile = (Get-Content (Join-Path $ModelDir "metadata.json") -Raw | ConvertFrom-Json).weights_file
$actual = (Get-FileHash -Algorithm SHA256 (Join-Path $ModelDir $weightsFile)).Hash.ToLower()
$fpOk = ($actual -eq $man.identities.source_coefficients_sha256)
Write-Log ("  source coefficients sha256 {0} (manifest {1}) -> {2}" -f $actual, $man.identities.source_coefficients_sha256, $(if ($fpOk) { "MATCH" } else { "MISMATCH" }))
$summary["steps"]["1_fingerprint"] = @{ actual = $actual; manifest = $man.identities.source_coefficients_sha256; match = $fpOk }
if (-not $fpOk) { Finish 4 "MODEL_FINGERPRINT_MISMATCH" }

# ---- 4/5 (before 2 so that the executable exists for the adapter probe): build -------------------------------------------------
$exe = Join-Path $BuildDir "tests\gpu\Release\raisr_gpu_test.exe"
$shaderDir = Join-Path $BuildDir "shaders"
Write-Log "=== Steps 4-5: compile shader variants and build the runtime ==="
if ($SkipBuild) {
    Write-Log "  build skipped by request"
    $summary["steps"]["5_build"] = "SKIPPED"
} else {
    $ec = Invoke-Logged "cmake" @("-S", ".", "-B", $BuildDir, "-DRAISR_BUILD_GPU_TESTS=ON", "-DRAISR_BUILD_SHADERS=ON")
    if ($ec -eq 0) { $ec = Invoke-Logged "cmake" @("--build", $BuildDir, "--config", "Release", "--target", "raisr_shaders", "raisr_gpu_test", "--parallel") }
    $summary["steps"]["5_build"] = @{ exit_code = $ec }
    if ($ec -ne 0) { Finish 1 "BUILD_FAILED" }
}
$compileOut = Join-Path $OutputDir "compile"
$cc = @("run", "python", "tools\compile_phase7_variants.py", "--out", $compileOut)
if (Test-Path $FrozenRoot) { $cc += @("--frozen-root", $FrozenRoot) }
$ec = Invoke-Logged "uv" $cc
$summary["steps"]["4_compile_all_shapes"] = @{ exit_code = $ec; summary = (Join-Path $compileOut "compile_summary.json"); scope = "compile-only" }
if ($ec -ne 0) { Write-Log "  one or more compile variants FAILED (see compile_summary.json)" "WARN"; $summary["blocked"] += "some shader variants failed to compile (see compile_summary.json)" }
if (-not (Test-Path $exe)) { Finish 1 "RUNTIME_NOT_BUILT" }

# ---- 2. hardware ---------------------------------------------------------------------------------------------------------------
Write-Log "=== Step 2: D3D12 hardware availability ==="
$adapterLines = & $exe --list-adapters 2>&1
$adapters = @($adapterLines | Where-Object { $_ -like "{*" } | ForEach-Object { $_ | ConvertFrom-Json })
$hw = @($adapters | Where-Object { -not $_.software })
$summary["steps"]["2_adapters"] = $adapters
foreach ($a in $adapters) { Write-Log ("  adapter {0}: {1} driver {2} software={3}" -f $a.index, $a.name, $a.driver_version, $a.software) }
if ($hw.Count -eq 0) {
    Write-Log "No hardware D3D12 adapter: GPU stages SKIPPED. This is not a validation pass." "WARN"
    $summary["blocked"] += "no hardware D3D12 adapter; all hardware stages not executed"
    Finish 10 "SKIPPED_NO_HARDWARE"
}

# ---- 3. Phase 6 baseline -----------------------------------------------------------------------------------------------------------
Write-Log "=== Step 3: applicable Phase 6 FP32 baseline ==="
$p6 = "outputs\phase6\gpu_run\run_summary.json"
if (Test-Path $p6) {
    $summary["steps"]["3_phase6_baseline"] = @{ status = "PRESENT"; file = $p6 }
    Write-Log "  Phase 6 run summary present: $p6 (inspect it for the selected architecture; this script benchmarks the G0 direct-load 8x8 kernel)"
} else {
    $summary["steps"]["3_phase6_baseline"] = @{ status = "UNAVAILABLE"; reason = "no outputs\phase6\gpu_run\run_summary.json: Phase 6 selected architecture was never measured on hardware" }
    $summary["blocked"] += "Phase 6 selected-architecture hardware baseline unavailable: Phase 7 compares representations against the FP32 structured buffer measured in the SAME run (G0 direct-load, 8x8). No Phase 6 speedup is claimed."
    Write-Log "  Phase 6 baseline UNAVAILABLE: comparisons below are against FP32 structured measured in this run (G0, 8x8)" "WARN"
}

# ---- 6-10. device stages -----------------------------------------------------------------------------------------------------------
Write-Log "=== Steps 6-10: decode, fixed-hash, complete reconstruction, hash equality, benchmarks ==="
$gpuOut = Join-Path $OutputDir "golden_8x3x2"
$stages = if ($SkipBenchmark) { "env,decode,fixed,raw,hash" } else { "env,decode,fixed,raw,hash,bench" }
$ga = @("run", "python", "tools\run_phase7_gpu.py", "--exe", $exe, "--shader-dir", $shaderDir, "--model-dir", $ModelDir,
        "--fixtures", (Join-Path $fixturesRoot "golden_8x3x2"), "--out", $gpuOut, "--stages", $stages, "--repetitions", "$Repetitions")
if ($AdapterIndex -ne $null) { $ga += @("--adapter-index", "$AdapterIndex") } elseif ($hw.Count -gt 0) { $ga += @("--adapter-index", "$($hw[0].index)") }
if ($AdapterName -ne "") { $ga += @("--adapter-name", $AdapterName) }
if ($NoDebugLayer) { $ga += "--no-debug-layer" }
$ec = Invoke-Logged "uv" $ga
$summary["steps"]["6_to_10_device"] = @{ exit_code = $ec; summary = (Join-Path $gpuOut "summary.json"); model = "dense golden export (J0-shaped 8x3x2 5x5), NOT a frozen J model" }
$summary["blocked"] += "frozen J0/J3/J7/J9/J10 GPU rows: not executed (models absent and/or sparse-model loader not implemented in the harness)"

# ---- 11. aggregate -------------------------------------------------------------------------------------------------------------
Write-Log "=== Step 11: aggregate ==="
if ($ec -eq 10) { Finish 10 "SKIPPED_NO_HARDWARE" }
if ($ec -ne 0) { Finish 3 "NUMERICAL_VALIDATION_FAILED" }
if ($frozenMissing) { Finish 12 "PASS_DENSE_EXPORT_FROZEN_MODELS_BLOCKED" }
Finish 0 "PASS"
