<#
.SYNOPSIS
    Phase 8 hash-classification validation and benchmark on a Windows workstation with Direct3D 12 hardware.

.DESCRIPTION
    Ordered steps (a failing numerical stage stops the ranking of that variant; nothing is faked when a step cannot run):
      1  verify dependencies (uv, cmake, dxc)
      2  verify frozen model packages            (J0 J3 J7 J9 J10 under -FrozenRoot; absent => BLOCKED_MISSING_MODEL)
      3  verify model SHA-256 identities         (golden stand-in: recomputed against its metadata; frozen: written to the audit)
      4  verify exact feature thresholds         (model metadata; count == bins-1; absent => BLOCKED_MISSING_THRESHOLDS)
      5  verify sparse-model support             (NOT implemented in the harness => D13 GPU rows stay BLOCKED; reported, not hidden)
      6  verify previous-phase baselines         (Phase 6 hardware baseline; absent => BLOCKED_MISSING_GPU_BASELINE)
      7  generate shader configurations          (tools/generate_phase8_hash_config.py: transformed coherence thresholds)
      8  compile shaders                         (tools/compile_phase8_variants.py, DXIL inspection)
      9  build the runtime                       (CMake)
      10 CPU regression tests                    (pytest: tests/unit/phase8 + tests/unit/phase7)
      11 GPU tensor-classification tests         (tools/run_phase8_gpu.py)
      12 full-image hash comparison              (tools/run_phase8_pipeline.py --stages hash)
      13 reconstruction validation               (tools/run_phase8_pipeline.py --stages recon)
      14 matched hardware benchmarks             (tools/run_phase8_pipeline.py --stages bench; debug layer is always OFF for timing)
      15 aggregate
      16 report                                  (the report is written by hand from these artefacts; this script never fabricates one)

    The executable model is the dense golden export (a J0-shaped STAND-IN).  Frozen J-model rows need the frozen files AND a sparse-capable
    harness; until then they are reported BLOCKED, never substituted.

.PARAMETER BuildDir       CMake build directory (default: build).
.PARAMETER ModelDir       Dense export the harness can execute (default tests\fixtures\phase3_golden\model).
.PARAMETER FrozenRoot     Frozen Phase 5 models (default outputs\phase5\joint_search).
.PARAMETER OutputDir      Result directory (default outputs\phase8\workstation).
.PARAMETER AdapterIndex   DXGI adapter index.
.PARAMETER SkipBuild      Do not run CMake configure/build.
.PARAMETER SkipBenchmark  Run steps 1-13 only.
.PARAMETER Repetitions    Benchmark repetitions (default 5).

.NOTES
    Exit codes: 0 all executed stages passed | 1 build/compile/test/validation failure | 2 dependency missing | 10 no D3D12 hardware adapter
                12 frozen models or thresholds missing (stand-in stages still executed; frozen rows BLOCKED)
#>
[CmdletBinding()]
param(
    [string]$BuildDir = "build",
    [string]$ModelDir = "tests\fixtures\phase3_golden\model",
    [string]$FrozenRoot = "outputs\phase5\joint_search",
    [string]$OutputDir = "outputs\phase8\workstation",
    [Nullable[int]]$AdapterIndex = $null,
    [switch]$SkipBuild,
    [switch]$SkipBenchmark,
    [int]$Repetitions = 5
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
function Invoke-Logged([string]$Exe, [string[]]$CmdArgs) {
    $t0 = Get-Date
    & $Exe @CmdArgs 2>&1 | Tee-Object -FilePath $log -Append | Out-Host
    $ec = $LASTEXITCODE
    Add-Content -Path $cmdLog -Value ([ordered]@{ cmd = @($Exe) + $CmdArgs; exit_code = $ec; seconds = [math]::Round(((Get-Date) - $t0).TotalSeconds, 2) } | ConvertTo-Json -Compress)
    return $ec
}
function Finish([int]$code, [string]$status) {
    $summary["status"] = $status; $summary["exit_code"] = $code; $summary["finished"] = (Get-Date).ToString("o")
    $summary | ConvertTo-Json -Depth 12 | Set-Content (Join-Path $OutputDir "script_summary.json") -Encoding UTF8
    Write-Log "RESULT: $status (exit $code)"; exit $code
}

# 1 dependencies
Write-Log "=== 1: dependencies ==="
$deps = [ordered]@{}
foreach ($t in @("uv", "cmake", "dxc", "git")) { $c = Get-Command $t -ErrorAction SilentlyContinue; $deps[$t] = if ($c) { $c.Source } else { "NOT_FOUND" } }
$summary["steps"]["1_dependencies"] = $deps
if (@($deps.GetEnumerator() | Where-Object { $_.Value -eq "NOT_FOUND" -and $_.Key -in @("uv", "cmake", "dxc") }).Count -gt 0) { Finish 2 "DEPENDENCY_MISSING" }
$summary["dxc_version"] = "$((& dxc --version 2>&1 | Select-Object -First 1))"
$summary["git_rev"] = (& git rev-parse HEAD 2>$null)

# 2-6 readiness audit (frozen models, identities, thresholds, sparse support, baselines)
Write-Log "=== 2-6: readiness audit ==="
$audit = Join-Path $OutputDir "readiness.json"
$ec = Invoke-Logged "uv" @("run", "python", "experiments\phase8\run_readiness_audit.py", "--out", $audit, "--frozen-root", $FrozenRoot, "--exe", (Join-Path $BuildDir "tests\gpu\Release\raisr_gpu_test.exe"))
$ra = Get-Content $audit -Raw | ConvertFrom-Json
$frozenMissing = ($ra.frozen_model_packages.status -ne "available")
$thrMissing = ($ra.frozen_thresholds_r1.status -ne "available")
$summary["steps"]["2_to_6_audit"] = @{ exit_code = $ec; file = $audit; frozen_models_missing = $frozenMissing; frozen_thresholds_missing = $thrMissing }
if ($frozenMissing) { $summary["blocked"] += "BLOCKED_MISSING_MODEL: frozen J0/J3/J7/J9/J10 not found under $FrozenRoot" }
if ($thrMissing) { $summary["blocked"] += "BLOCKED_MISSING_THRESHOLDS: outputs\phase5\reference\r1\thresholds.json not found" }
$summary["blocked"] += "sparse (d13/s9) GPU execution is not implemented in the harness: J3/J7 GPU rows remain BLOCKED"
if ($ra.phase6_hardware_baseline.status -ne "available") { $summary["blocked"] += "BLOCKED_MISSING_GPU_BASELINE: no Phase 6 hardware baseline; comparisons are against H0 measured in the same run" }
if (-not $ra.golden_stand_in_model.sha_matches) { Write-Log "golden model SHA-256 does not match its metadata" "ERROR"; Finish 1 "MODEL_IDENTITY_MISMATCH" }

# 7-8 shader configuration and compilation
Write-Log "=== 7-8: shader configuration + compile ==="
$cfgOut = Join-Path $OutputDir "shader_config"
$ec = Invoke-Logged "uv" @("run", "python", "tools\generate_phase8_hash_config.py", "--model", $ModelDir, "--out", $cfgOut)
if ($ec -ne 0) { Finish 1 "HASH_CONFIG_FAILED" }
$ec = Invoke-Logged "uv" @("run", "python", "tools\compile_phase8_variants.py", "--out", (Join-Path $OutputDir "shader_compilation"))
$summary["steps"]["8_compile"] = @{ exit_code = $ec; scope = "compile-only" }
if ($ec -ne 0) { Finish 1 "SHADER_COMPILE_FAILED" }

# 9 build
if ($SkipBuild) { $summary["steps"]["9_build"] = "SKIPPED" } else {
    $ec = Invoke-Logged "cmake" @("-S", ".", "-B", $BuildDir, "-DRAISR_BUILD_GPU_TESTS=ON", "-DRAISR_BUILD_SHADERS=ON")
    if ($ec -eq 0) { $ec = Invoke-Logged "cmake" @("--build", $BuildDir, "--config", "Release", "--target", "raisr_shaders", "raisr_gpu_test", "--parallel") }
    $summary["steps"]["9_build"] = @{ exit_code = $ec }
    if ($ec -ne 0) { Finish 1 "BUILD_FAILED" }
}
$exe = Join-Path $BuildDir "tests\gpu\Release\raisr_gpu_test.exe"
if (-not (Test-Path $exe)) { Finish 1 "RUNTIME_NOT_BUILT" }

# 10 CPU regression
Write-Log "=== 10: CPU regression tests ==="
$ec = Invoke-Logged "uv" @("run", "pytest", "tests\unit\phase8", "tests\unit\phase7", "-q", "-rs")
$summary["steps"]["10_cpu_tests"] = @{ exit_code = $ec }
if ($ec -ne 0) { Finish 1 "CPU_TESTS_FAILED" }
$ec = Invoke-Logged "uv" @("run", "python", "experiments\phase8\run_tensor_validation.py", "--scale", "development", "--output", (Join-Path $OutputDir "tensor_validation"))
$summary["steps"]["10_tensor_validation"] = @{ exit_code = $ec }
if ($ec -ne 0) { Finish 1 "TENSOR_VALIDATION_FAILED" }

# hardware
$adapters = @((& $exe --list-adapters 2>&1) | Where-Object { $_ -like "{*" } | ForEach-Object { $_ | ConvertFrom-Json })
$hw = @($adapters | Where-Object { -not $_.software })
$summary["steps"]["adapters"] = $adapters
if ($hw.Count -eq 0) { $summary["blocked"] += "BLOCKED_NO_GPU: hardware stages 11-14 not executed"; Finish 10 "SKIPPED_NO_HARDWARE" }
$idx = if ($AdapterIndex -ne $null) { "$AdapterIndex" } else { "$($hw[0].index)" }

Write-Log "=== 11: GPU tensor classification ==="
$ec = Invoke-Logged "uv" @("run", "python", "tools\run_phase8_gpu.py", "--exe", $exe, "--shader-dir", (Join-Path $BuildDir "shaders"), "--model-dir", $ModelDir, "--out", (Join-Path $OutputDir "gpu_tensor"), "--adapter-index", $idx)
$summary["steps"]["11_gpu_tensor"] = @{ exit_code = $ec }
if ($ec -ne 0) { Finish 1 "GPU_TENSOR_VALIDATION_FAILED" }

Write-Log "=== 12-14: hash comparison, reconstruction, benchmark ==="
$stages = if ($SkipBenchmark) { "build,hash,recon" } else { "build,hash,recon,bench" }
$ec = Invoke-Logged "uv" @("run", "python", "tools\run_phase8_pipeline.py", "--exe", $exe, "--shader-dir", (Join-Path $BuildDir "shaders"), "--model-dir", $ModelDir,
    "--out", (Join-Path $OutputDir "pipeline"), "--adapter-index", $idx, "--debug-layer", "--stages", $stages, "--repetitions", "$Repetitions")
$summary["steps"]["12_to_14_pipeline"] = @{ exit_code = $ec; model = "dense golden export (J0-shaped stand-in), NOT a frozen J model" }
if ($ec -ne 0) { Finish 1 "PIPELINE_VALIDATION_FAILED" }

Write-Log "=== 15-16: aggregate ==="
Write-Log "Artefacts are under $OutputDir; docs\phase8_report.md must be updated by hand from them."
if ($frozenMissing -or $thrMissing) { Finish 12 "PASS_STAND_IN_ONLY_FROZEN_MODELS_BLOCKED" }
Finish 0 "PASS"
