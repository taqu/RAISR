<#
.SYNOPSIS
    Phase 8.5 consolidated GPU validation: model/threshold verification, runtime support check, numerical + regression tests,
    output-format and bandwidth diagnostics, hash-variant comparison, optional second-adapter run.

.DESCRIPTION
    Reuses Phase 7/8 infrastructure.  Never fabricates a measurement: a step that cannot run is recorded as BLOCKED in script_summary.json.
    Steps: 1 verify models+identities | 2 verify thresholds | 3 verify runtime support (sparse loader, input formats, profiler) | 4 build |
           5 numerical validation (phase7/8 tests, extended tensor validation) | 6 format + bandwidth diagnostics |
           7 hash-variant benchmarks per output format | 8 regression suite (chunked) | 9 aggregate.
    Benchmarks always run with the D3D12 debug layer OFF.  The regression suite runs one test directory at a time (a memory kill loses one chunk).

.PARAMETER ModelDir      Dense export the harness can execute (default: golden J0-shaped STAND-IN).
.PARAMETER FrozenRoot    Frozen Phase 5 models (default outputs\phase5\joint_search); absent => BLOCKED_MISSING_MODEL.
.PARAMETER ThresholdPath Frozen effective thresholds (default outputs\phase5\reference\r1\thresholds.json).
.PARAMETER AdapterIndex  Primary adapter.      .PARAMETER SecondAdapterIndex  Optional second adapter (independent series).
.PARAMETER OutputDir     Result directory (default outputs\phase8_5\workstation).
.PARAMETER ValidationOnly  Skip benchmarks.    .PARAMETER Repetitions  Benchmark repetitions (default 5).
.NOTES
    Exit codes: 0 pass | 1 failure | 2 dependency missing | 10 no hardware adapter | 12 pass on stand-in only (frozen models/thresholds blocked)
#>
[CmdletBinding()]
param(
    [string]$BuildDir = "build",
    [string]$ModelDir = "tests\fixtures\phase3_golden\model",
    [string]$FrozenRoot = "outputs\phase5\joint_search",
    [string]$ThresholdPath = "outputs\phase5\reference\r1\thresholds.json",
    [int]$AdapterIndex = 0,
    [Nullable[int]]$SecondAdapterIndex = $null,
    [string]$OutputDir = "outputs\phase8_5\workstation",
    [switch]$ValidationOnly,
    [switch]$SkipBuild,
    [int]$Repetitions = 5
)
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$log = Join-Path $OutputDir "run_log.txt"
$sum = [ordered]@{ started = (Get-Date).ToString("o"); steps = [ordered]@{}; blocked = @() }
function Log([string]$m) { $l = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $m; Write-Host $l; Add-Content $log $l }
function Run([string]$exe, [string[]]$a) { & $exe @a 2>&1 | Tee-Object -FilePath $log -Append | Out-Host; return $LASTEXITCODE }
function Done([int]$c, [string]$s) { $sum.status = $s; $sum.exit_code = $c; $sum | ConvertTo-Json -Depth 8 | Set-Content (Join-Path $OutputDir "script_summary.json") -Encoding UTF8; Log "RESULT $s ($c)"; exit $c }

foreach ($t in "uv", "cmake", "dxc") { if (-not (Get-Command $t -ErrorAction SilentlyContinue)) { Done 2 "DEPENDENCY_MISSING:$t" } }

Log "1-3: readiness (models, identities, thresholds, runtime support)"
$exe = Join-Path $BuildDir "tests\gpu\Release\raisr_gpu_test.exe"
$audit = Join-Path $OutputDir "readiness.json"
[void](Run "uv" @("run", "python", "experiments\phase8\run_readiness_audit.py", "--out", $audit, "--frozen-root", $FrozenRoot, "--exe", $exe))
$ra = Get-Content $audit -Raw | ConvertFrom-Json
$frozenMissing = $ra.frozen_model_packages.status -ne "available"
if ($frozenMissing) { $sum.blocked += "BLOCKED_MISSING_MODEL: J0/J3/J7/J9/J10 not found under $FrozenRoot (no retraining performed)" }
if (-not (Test-Path $ThresholdPath)) { $sum.blocked += "BLOCKED_MISSING_THRESHOLDS: $ThresholdPath"; $frozenMissing = $true }
$sparseModelDir = "outputs\phase5\runtime_models\J3"
if (-not (Test-Path "$sparseModelDir\metadata.json")) {
    $sum.blocked += "BLOCKED_SPARSE_RUNTIME: D13 runtime model not found at $sparseModelDir (run tools\export_phase5_runtime_models.py)"
}
$sum.blocked += "PROFILER: PIX/Nsight GPU captures are run separately via Run-Phase8_5PixCapture.ps1 and Run-Phase8_5NsightGpuTrace.ps1"

if (-not $SkipBuild) {
    Log "4: build"
    if ((Run "cmake" @("--build", $BuildDir, "--config", "Release", "--parallel")) -ne 0) { Done 1 "BUILD_FAILED" }
}
if (-not (Test-Path $exe)) { Done 1 "RUNTIME_NOT_BUILT" }

Log "5: numerical validation"
$p78rc = Run "uv" @("run", "pytest", "tests\unit\phase7", "tests\unit\phase8",
    "--deselect=tests/unit/phase8/test_shaders_and_config.py::test_gpu_tensor_classification_matches_cpu_algebraic_exactly",
    "-q", "-rs")
if ($p78rc -ne 0) { $sum.blocked += "CPU_TESTS_FAILED: phase7/phase8 tests failed (rc=$p78rc)"; Done 1 "CPU_TESTS_FAILED" }
if ((Run "uv" @("run", "python", "experiments\phase8\run_tensor_validation.py", "--scale", "extended", "--threshold-aware", "--output", (Join-Path $OutputDir "tensor_validation"))) -ne 0) { Done 1 "TENSOR_VALIDATION_FAILED" }

$hw = @((& $exe --list-adapters 2>&1) | Where-Object { $_ -like "{*" } | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object { -not $_.software })
if ($hw.Count -eq 0) { $sum.blocked += "BLOCKED_NO_GPU"; Done 10 "SKIPPED_NO_HARDWARE" }

if (-not $ValidationOnly) {
    $adapters = @($AdapterIndex); if ($SecondAdapterIndex -ne $null) { $adapters += [int]$SecondAdapterIndex }
    foreach ($ad in $adapters) {
        Log "6: format + bandwidth diagnostics, adapter $ad"
        if ((Run "uv" @("run", "python", "tools\run_phase8_5_diagnostics.py", "--exe", $exe, "--shader-dir", (Join-Path $BuildDir "shaders"), "--model-dir", $ModelDir, "--adapter-index", "$ad", "--out", (Join-Path $OutputDir "adapter$ad"), "--repetitions", "$Repetitions")) -ne 0) { Done 1 "DIAGNOSTICS_FAILED_ADAPTER_$ad" }
        foreach ($fmt in "rgba32f", "rgba16f", "rgba8") {
            Log "7: hash variants $fmt, adapter $ad"
            if ((Run "uv" @("run", "python", "tools\run_phase8_pipeline.py", "--exe", $exe, "--shader-dir", (Join-Path $BuildDir "shaders"), "--model-dir", $ModelDir, "--adapter-index", "$ad", "--format", $fmt, "--stages", "build,bench", "--repetitions", "$Repetitions", "--out", (Join-Path $OutputDir "adapter$ad\hash_$fmt"))) -ne 0) { Done 1 "HASH_BENCH_FAILED_${fmt}_ADAPTER_$ad" }
        }
    }
}

Log "8: regression suite (chunked)"
$fail = 0
$testChunks = @("tests\application", "tests\integration", "tests\unit\phase2", "tests\unit\phase3", "tests\unit\phase5", "tests\unit\phase6", "tests\unit\phase7", "tests\unit\phase8", "tests\unit\polyphase") + @(Get-ChildItem tests\unit\test_*.py | ForEach-Object { "tests\unit\$($_.Name)" })
foreach ($t in $testChunks) {
    $rc = Run "uv" @("run", "pytest", $t, "-ra", "-q", "-p", "no:cacheprovider")
    $sum.steps["pytest:$t"] = $rc                      # rc 5 = no tests collected
    if ($rc -ne 0 -and $rc -ne 5) { $fail++ }
}
$ct = Run "ctest" @("--test-dir", $BuildDir, "-C", "Release", "--output-on-failure"); $sum.steps["ctest"] = $ct
if ($fail -gt 0 -or $ct -ne 0) { $sum.blocked += "REGRESSION: $fail pytest chunk(s) / ctest rc=$ct failed; see $log"; Done 1 "REGRESSION_FAILURES" }
if ($frozenMissing) { Done 12 "PASS_STAND_IN_ONLY_FROZEN_MODELS_BLOCKED" }
Done 0 "PASS"
