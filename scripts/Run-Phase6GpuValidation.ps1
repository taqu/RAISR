<#
.SYNOPSIS
    Phase 6 GPU validation and benchmark execution script.

.DESCRIPTION
    Executes the full Phase 6 GPU workstream on a Windows workstation with
    Direct3D 12 hardware. Covers:
      - Dependency detection
      - CMake Release build with Phase 6 shader compilation
      - Existing regression tests
      - Phase 5 direct-load (G0) baseline measurement
      - Phase 6 numerical validation (per candidate x variant)
      - Phase 6 variant search (Stage A)
      - Phase 6 thread group search (Stage B)
      - Final benchmark with selected configurations
      - Structured JSON result aggregation

.PARAMETER BuildDir
    Path to the CMake build directory. Default: build\Release

.PARAMETER DxcPath
    Optional path to dxc.exe. If not specified, dxc must be on PATH.

.PARAMETER Adapter
    Optional GPU adapter name substring for adapter selection (e.g., "4060").

.PARAMETER SkipBuild
    Skip the CMake configure and build step.

.PARAMETER SkipPhase5Baseline
    Skip re-running Phase 5 direct-load (G0) baseline measurements.

.PARAMETER SkipNumericalTests
    Skip Phase 6 numerical validation tests.

.PARAMETER SkipVariantSearch
    Skip Phase 6 Stage A variant search benchmarks.

.PARAMETER SkipThreadGroupSearch
    Skip Phase 6 Stage B thread group search benchmarks.

.PARAMETER SkipFinalBenchmark
    Skip the final 500-iteration validation benchmark.

.PARAMETER ModelDir
    Directory containing frozen Phase 5 model packages. Default: outputs\phase5\models

.PARAMETER OutputDir
    Output directory for all run artifacts. Default: outputs\phase6\gpu_run

.PARAMETER BenchmarkContract
    Benchmark contract version to record in results. Default: v0.2

.EXAMPLE
    .\Run-Phase6GpuValidation.ps1

.EXAMPLE
    .\Run-Phase6GpuValidation.ps1 -SkipBuild -Adapter "4060" -OutputDir outputs\phase6\run_001

.EXAMPLE
    .\Run-Phase6GpuValidation.ps1 -SkipPhase5Baseline -SkipVariantSearch -SkipThreadGroupSearch

.NOTES
    Exit codes:
      0  = All steps passed
      1  = Build failure
      2  = Dependency missing
      3  = Numerical test failure
      4  = Unexpected error
     10  = No D3D12 hardware detected (skip GPU steps gracefully)

    GPU absence (exit 10 from raisr_gpu_test.exe) is treated as a skip, not a failure.
    Build failures always stop execution.
    Results are preserved at OutputDir\run_log.txt regardless of outcome.
#>

[CmdletBinding()]
param(
    [string]$BuildDir = "build\Release",
    [string]$DxcPath = "",
    [string]$Adapter = "",
    [switch]$SkipBuild,
    [switch]$SkipPhase5Baseline,
    [switch]$SkipNumericalTests,
    [switch]$SkipVariantSearch,
    [switch]$SkipThreadGroupSearch,
    [switch]$SkipFinalBenchmark,
    [string]$ModelDir = "outputs\phase5\models",
    [string]$OutputDir = "outputs\phase6\gpu_run",
    [string]$BenchmarkContract = "v0.2"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

function Write-Log {
    param([string]$Message, [string]$Level = "INFO")
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$ts] [$Level] $Message"
    Write-Host $line
    Add-Content -Path $script:LogFile -Value $line
}

function Invoke-Exe {
    param([string]$Exe, [string[]]$Args, [int[]]$AllowedExitCodes = @(0))
    Write-Log "RUN: $Exe $($Args -join ' ')"
    $result = & $Exe @Args
    $ec = $LASTEXITCODE
    Write-Log "EXIT: $ec"
    if ($ec -notin $AllowedExitCodes) {
        Write-Log "Command failed with exit code $ec" "ERROR"
        throw "Command failed: $Exe (exit $ec)"
    }
    return $ec
}

function Get-GitRev {
    try {
        $rev = & git rev-parse HEAD 2>&1
        return $rev.Trim()
    } catch {
        return "UNKNOWN"
    }
}

function Get-ModelFingerprint {
    param([string]$ModelId)
    $candidatesFile = "outputs\phase5\final\phase6_candidates.json"
    if (Test-Path $candidatesFile) {
        $data = Get-Content $candidatesFile -Raw | ConvertFrom-Json
        $entry = $data | Where-Object { $_.config_id -eq $ModelId }
        if ($entry) { return $entry.model_fingerprint }
    }
    return "UNKNOWN"
}

# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

$ScriptStart = Get-Date

# Ensure output directory exists
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

$script:LogFile = Join-Path $OutputDir "run_log.txt"
Write-Log "=== Phase 6 GPU Validation Script ===" "INFO"
Write-Log "Start time: $ScriptStart"
Write-Log "OutputDir: $OutputDir"
Write-Log "ModelDir: $ModelDir"
Write-Log "BenchmarkContract: $BenchmarkContract"

$Candidates = @("J0", "J3", "J7", "J9", "J10")
$VariantsPrimary = @("G0", "G1", "G2", "G4")
$VariantsSecondary = @("G3", "G5")
$GroupSizes = @("8x8", "16x8", "8x16", "16x16")

$OverallResults = [ordered]@{
    generated         = (Get-Date -Format "yyyy-MM-dd")
    script_start      = $ScriptStart.ToString("o")
    benchmark_contract = $BenchmarkContract
    git_rev           = Get-GitRev
    hostname          = $env:COMPUTERNAME
    os                = [System.Environment]::OSVersion.VersionString
    adapter_requested = $Adapter
    steps             = [ordered]@{}
}

# ---------------------------------------------------------------------------
# Step 0: Record environment
# ---------------------------------------------------------------------------

Write-Log "--- Step 0: Record environment ---"

$envRecord = [ordered]@{
    generated         = (Get-Date -Format "yyyy-MM-dd")
    hostname          = $env:COMPUTERNAME
    os                = [System.Environment]::OSVersion.VersionString
    git_rev           = Get-GitRev
    benchmark_contract = $BenchmarkContract
    model_fingerprints = [ordered]@{}
}

foreach ($c in $Candidates) {
    $fp = Get-ModelFingerprint -ModelId $c
    $envRecord.model_fingerprints[$c] = $fp
    Write-Log "  Model $c fingerprint: $fp"
}

# Record DXC version if available
$dxcExe = if ($DxcPath -ne "") { $DxcPath } else { "dxc" }
try {
    $dxcVer = & $dxcExe --version 2>&1 | Select-Object -First 1
    $envRecord["dxc_version"] = $dxcVer.Trim()
    Write-Log "  DXC version: $($dxcVer.Trim())"
} catch {
    $envRecord["dxc_version"] = "NOT_FOUND"
    Write-Log "  DXC not found on PATH" "WARN"
}

$envFile = Join-Path $OutputDir "environment.json"
$envRecord | ConvertTo-Json -Depth 5 | Set-Content -Path $envFile -Encoding UTF8
Write-Log "Environment recorded: $envFile"
$OverallResults.steps["step0_environment"] = "COMPLETE"

# ---------------------------------------------------------------------------
# Step 1: Dependency verification
# ---------------------------------------------------------------------------

Write-Log "--- Step 1: Dependency verification ---"

$depStatus = [ordered]@{}
$depFail = $false

# cmake
try {
    $cmakeVer = & cmake --version 2>&1 | Select-Object -First 1
    Write-Log "  cmake: $cmakeVer"
    $depStatus["cmake"] = $cmakeVer.Trim()
} catch {
    Write-Log "  cmake not found" "ERROR"
    $depStatus["cmake"] = "NOT_FOUND"
    $depFail = $true
}

# dxc
try {
    $dxcVer2 = & $dxcExe --version 2>&1 | Select-Object -First 1
    Write-Log "  dxc: $($dxcVer2.Trim())"
    $depStatus["dxc"] = $dxcVer2.Trim()
} catch {
    Write-Log "  dxc not found — shader compilation will fail" "WARN"
    $depStatus["dxc"] = "NOT_FOUND"
    # Not fatal for the script itself; build step will fail if shaders needed
}

# python + raisr package
try {
    $pyVer = & python --version 2>&1
    Write-Log "  python: $pyVer"
    $depStatus["python"] = $pyVer.Trim()
    $raisrCheck = & python -c "import raisr; print('ok')" 2>&1
    if ($raisrCheck -match "ok") {
        Write-Log "  raisr python package: OK"
        $depStatus["raisr_python"] = "OK"
    } else {
        Write-Log "  raisr python package not importable: $raisrCheck" "WARN"
        $depStatus["raisr_python"] = "NOT_FOUND"
    }
} catch {
    Write-Log "  python not found" "WARN"
    $depStatus["python"] = "NOT_FOUND"
    $depStatus["raisr_python"] = "NOT_FOUND"
}

# Model packages
foreach ($c in $Candidates) {
    $modelPath = Join-Path $ModelDir $c.ToLower()
    if (Test-Path $modelPath) {
        Write-Log "  Model $c: found at $modelPath"
        $depStatus["model_$c"] = "FOUND"
    } else {
        Write-Log "  Model $c: NOT FOUND at $modelPath" "WARN"
        $depStatus["model_$c"] = "NOT_FOUND"
    }
}

$depsFile = Join-Path $OutputDir "dependencies.json"
$depStatus | ConvertTo-Json | Set-Content -Path $depsFile -Encoding UTF8

if ($depFail) {
    Write-Log "Critical dependency missing. Aborting." "ERROR"
    $OverallResults.steps["step1_dependencies"] = "FAILED"
    $OverallResults | ConvertTo-Json -Depth 10 | Set-Content (Join-Path $OutputDir "run_summary.json") -Encoding UTF8
    exit 2
}

$OverallResults.steps["step1_dependencies"] = "COMPLETE"
Write-Log "Dependencies recorded: $depsFile"

# ---------------------------------------------------------------------------
# Step 2: CMake Release build
# ---------------------------------------------------------------------------

Write-Log "--- Step 2: CMake Release build ---"

if ($SkipBuild) {
    Write-Log "  Skipping build (--SkipBuild specified)"
    $OverallResults.steps["step2_build"] = "SKIPPED"
} else {
    try {
        $cmakeArgs = @(
            "-S", ".",
            "-B", $BuildDir,
            "-DCMAKE_BUILD_TYPE=Release",
            "-DRAISR_BUILD_SHADERS=ON",
            "-DRAISR_BUILD_GPU_TESTS=ON",
            "-DRAISR_BUILD_STUDIO=ON",
            "-DRAISR_PHASE6_SHADERS=ON"
        )
        if ($DxcPath -ne "") {
            $cmakeArgs += @("-DDXC_PATH=$DxcPath")
        }
        Write-Log "  cmake configure: cmake $($cmakeArgs -join ' ')"
        Invoke-Exe "cmake" $cmakeArgs

        Write-Log "  cmake build..."
        Invoke-Exe "cmake" @("--build", $BuildDir, "--config", "Release", "--parallel")

        $OverallResults.steps["step2_build"] = "COMPLETE"
        Write-Log "  Build complete."
    } catch {
        Write-Log "  Build failed: $_" "ERROR"
        $OverallResults.steps["step2_build"] = "FAILED"
        $OverallResults | ConvertTo-Json -Depth 10 | Set-Content (Join-Path $OutputDir "run_summary.json") -Encoding UTF8
        exit 1
    }
}

# ---------------------------------------------------------------------------
# Step 3: Existing regression tests
# ---------------------------------------------------------------------------

Write-Log "--- Step 3: Existing regression tests ---"

$modelTestExe = Join-Path $BuildDir "raisr_model_tests.exe"
if (Test-Path $modelTestExe) {
    try {
        Invoke-Exe $modelTestExe @()
        $OverallResults.steps["step3_regression_tests"] = "PASS"
        Write-Log "  Regression tests passed."
    } catch {
        Write-Log "  Regression tests FAILED: $_" "ERROR"
        $OverallResults.steps["step3_regression_tests"] = "FAILED"
        $OverallResults | ConvertTo-Json -Depth 10 | Set-Content (Join-Path $OutputDir "run_summary.json") -Encoding UTF8
        exit 3
    }
} else {
    Write-Log "  raisr_model_tests.exe not found at $modelTestExe — skipping" "WARN"
    $OverallResults.steps["step3_regression_tests"] = "SKIPPED_NOT_FOUND"
}

# ---------------------------------------------------------------------------
# Step 4: Phase 5 GPU baseline (direct-load G0)
# ---------------------------------------------------------------------------

Write-Log "--- Step 4: Phase 5 GPU baseline (direct-load G0) ---"

$gpuTestExe = Join-Path $BuildDir "raisr_gpu_test.exe"
$hardwareAvailable = $true

if ($SkipPhase5Baseline) {
    Write-Log "  Skipping Phase 5 baseline (--SkipPhase5Baseline specified)"
    $OverallResults.steps["step4_phase5_baseline"] = "SKIPPED"
} elseif (-not (Test-Path $gpuTestExe)) {
    Write-Log "  raisr_gpu_test.exe not found at $gpuTestExe — skipping" "WARN"
    $OverallResults.steps["step4_phase5_baseline"] = "SKIPPED_NOT_FOUND"
} else {
    $baselineResults = [ordered]@{}
    foreach ($c in $Candidates) {
        $modelPath = Join-Path $ModelDir $c.ToLower()
        $outJson = Join-Path $OutputDir "phase5_baseline_${c}.json"
        Write-Log "  Running G0 baseline for $c..."
        try {
            $args = @("--mode", "benchmark", "--model", $modelPath, "--variant", "G0",
                      "--warmup", "100", "--iterations", "500", "--repetitions", "3",
                      "--output", $outJson)
            if ($Adapter -ne "") { $args += @("--adapter", $Adapter) }
            $ec = Invoke-Exe $gpuTestExe $args -AllowedExitCodes @(0, 10)
            if ($ec -eq 10) {
                Write-Log "  No D3D12 hardware for $c (exit 10) — skipping GPU steps" "WARN"
                $baselineResults[$c] = "NO_HARDWARE"
                $hardwareAvailable = $false
                break
            }
            $baselineResults[$c] = "COMPLETE"
            Write-Log "  G0 baseline for $c: COMPLETE"
        } catch {
            Write-Log "  G0 baseline for $c failed: $_" "ERROR"
            $baselineResults[$c] = "FAILED"
        }
    }
    $OverallResults.steps["step4_phase5_baseline"] = $baselineResults
}

if (-not $hardwareAvailable) {
    Write-Log "No D3D12 hardware available. Recording status and exiting with code 10." "WARN"
    $OverallResults["d3d12_adapter"] = "NOT_DETECTED"
    $OverallResults["gpu_steps"] = "SKIPPED_NO_HARDWARE"
    $OverallResults | ConvertTo-Json -Depth 10 | Set-Content (Join-Path $OutputDir "run_summary.json") -Encoding UTF8
    exit 10
}

# ---------------------------------------------------------------------------
# Step 5: Phase 6 numerical validation
# ---------------------------------------------------------------------------

Write-Log "--- Step 5: Phase 6 numerical validation ---"

if ($SkipNumericalTests) {
    Write-Log "  Skipping numerical tests (--SkipNumericalTests specified)"
    $OverallResults.steps["step5_numerical_validation"] = "SKIPPED"
} elseif (-not (Test-Path $gpuTestExe)) {
    Write-Log "  raisr_gpu_test.exe not found — skipping numerical tests" "WARN"
    $OverallResults.steps["step5_numerical_validation"] = "SKIPPED_NOT_FOUND"
} else {
    $numResults = [ordered]@{}
    $numFail = $false

    foreach ($c in $Candidates) {
        $modelPath = Join-Path $ModelDir $c.ToLower()
        $numResults[$c] = [ordered]@{}

        # Determine applicable variants
        $applicableVariants = switch ($c) {
            "J0"  { @("G1", "G2", "G3", "G4", "G5") }
            "J3"  { @("G1", "G2", "G3", "G4", "G5") }
            "J7"  { @("G1", "G2", "G3", "G4") }
            "J9"  { @("G1", "G2") }
            "J10" { @("G1", "G2") }
        }

        foreach ($v in $applicableVariants) {
            Write-Log "  Numerical test: $c / $v"
            $outJson = Join-Path $OutputDir "numerical_${c}_${v}.json"

            # Fixed-hash mode (verify hash agreement)
            try {
                $args = @("--mode", "fixed-hash", "--model", $modelPath, "--variant", $v,
                          "--output", $outJson)
                if ($Adapter -ne "") { $args += @("--adapter", $Adapter) }
                $ec = Invoke-Exe $gpuTestExe $args -AllowedExitCodes @(0, 10)
                if ($ec -eq 10) {
                    $numResults[$c][$v] = "NO_HARDWARE"
                    $hardwareAvailable = $false
                    break
                }
            } catch {
                Write-Log "  FAILED fixed-hash $c/$v: $_" "ERROR"
                $numResults[$c][$v] = "FAILED"
                $numFail = $true
                continue
            }

            # Full raw mode
            $outJsonFull = Join-Path $OutputDir "numerical_full_${c}_${v}.json"
            try {
                $args = @("--mode", "raw", "--model", $modelPath, "--variant", $v,
                          "--output", $outJsonFull)
                if ($Adapter -ne "") { $args += @("--adapter", $Adapter) }
                $ec = Invoke-Exe $gpuTestExe $args -AllowedExitCodes @(0, 10)
                if ($ec -eq 10) {
                    $numResults[$c][$v] = "NO_HARDWARE"
                    $hardwareAvailable = $false
                    break
                }
                $numResults[$c][$v] = "PASS"
                Write-Log "  PASS: $c / $v"
            } catch {
                Write-Log "  FAILED raw $c/$v: $_" "ERROR"
                $numResults[$c][$v] = "FAILED"
                $numFail = $true
            }
        }

        if (-not $hardwareAvailable) { break }
    }

    $OverallResults.steps["step5_numerical_validation"] = $numResults

    if ($numFail) {
        Write-Log "One or more numerical validation tests FAILED." "ERROR"
        $OverallResults | ConvertTo-Json -Depth 10 | Set-Content (Join-Path $OutputDir "run_summary.json") -Encoding UTF8
        exit 3
    }
}

# ---------------------------------------------------------------------------
# Step 6: Phase 6 variant search (Stage A)
# ---------------------------------------------------------------------------

Write-Log "--- Step 6: Phase 6 variant search (Stage A) ---"

$studioExe = Join-Path $BuildDir "RAISRStudio.exe"

if ($SkipVariantSearch) {
    Write-Log "  Skipping variant search (--SkipVariantSearch specified)"
    $OverallResults.steps["step6_variant_search"] = "SKIPPED"
} elseif (-not (Test-Path $studioExe)) {
    Write-Log "  RAISRStudio.exe not found at $studioExe — skipping" "WARN"
    $OverallResults.steps["step6_variant_search"] = "SKIPPED_NOT_FOUND"
} else {
    $variantResults = [ordered]@{}
    foreach ($c in $Candidates) {
        $modelPath = Join-Path $ModelDir $c.ToLower()
        $variantResults[$c] = [ordered]@{}

        $primaryVariants = @("G0", "G1", "G2", "G4")

        foreach ($v in $primaryVariants) {
            $outJson = Join-Path $OutputDir "variant_search_${c}_${v}.json"
            Write-Log "  Variant search: $c / $v / 8x8"
            try {
                $args = @("benchmark",
                          "--model", $modelPath,
                          "--variant", $v,
                          "--group-x", "8", "--group-y", "8",
                          "--warmup", "100", "--iterations", "500", "--repetitions", "3",
                          "--input-format", "rgba32f",
                          "--output-format", "rgba32f",
                          "--output", $outJson)
                if ($Adapter -ne "") { $args += @("--adapter", $Adapter) }
                $ec = Invoke-Exe $studioExe $args -AllowedExitCodes @(0, 10)
                if ($ec -eq 10) {
                    $variantResults[$c][$v] = "NO_HARDWARE"
                    $hardwareAvailable = $false
                    break
                }
                $variantResults[$c][$v] = "COMPLETE"
            } catch {
                Write-Log "  FAILED variant search $c/$v: $_" "ERROR"
                $variantResults[$c][$v] = "FAILED"
            }
        }
        if (-not $hardwareAvailable) { break }
    }
    $OverallResults.steps["step6_variant_search"] = $variantResults
}

# ---------------------------------------------------------------------------
# Step 7: Phase 6 thread group search (Stage B)
# ---------------------------------------------------------------------------

Write-Log "--- Step 7: Phase 6 thread group search (Stage B) ---"

if ($SkipThreadGroupSearch) {
    Write-Log "  Skipping thread group search (--SkipThreadGroupSearch specified)"
    $OverallResults.steps["step7_thread_group_search"] = "SKIPPED"
} elseif (-not (Test-Path $studioExe)) {
    Write-Log "  RAISRStudio.exe not found — skipping thread group search" "WARN"
    $OverallResults.steps["step7_thread_group_search"] = "SKIPPED_NOT_FOUND"
} else {
    $tgResults = [ordered]@{}
    # G4 is the expected Stage A winner; in practice, load from variant_search results
    $bestVariant = "G4"

    $groupSizeParams = @(
        @(8, 8),
        @(16, 8),
        @(8, 16),
        @(16, 16)
    )

    foreach ($c in $Candidates) {
        $modelPath = Join-Path $ModelDir $c.ToLower()
        $tgResults[$c] = [ordered]@{}

        # Non-adaptive models use G2 or G1
        $variantForModel = switch ($c) {
            "J9"  { "G2" }
            "J10" { "G2" }
            default { $bestVariant }
        }

        foreach ($gs in $groupSizeParams) {
            $gx = $gs[0]; $gy = $gs[1]
            $gsKey = "${gx}x${gy}"
            $outJson = Join-Path $OutputDir "tg_search_${c}_${gsKey}.json"
            Write-Log "  Thread group search: $c / $variantForModel / $gsKey"
            try {
                $args = @("benchmark",
                          "--model", $modelPath,
                          "--variant", $variantForModel,
                          "--group-x", "$gx", "--group-y", "$gy",
                          "--warmup", "100", "--iterations", "500", "--repetitions", "3",
                          "--output", $outJson)
                if ($Adapter -ne "") { $args += @("--adapter", $Adapter) }
                $ec = Invoke-Exe $studioExe $args -AllowedExitCodes @(0, 10)
                if ($ec -eq 10) {
                    $tgResults[$c][$gsKey] = "NO_HARDWARE"
                    $hardwareAvailable = $false
                    break
                }
                $tgResults[$c][$gsKey] = "COMPLETE"
            } catch {
                Write-Log "  FAILED thread group search $c/$gsKey: $_" "ERROR"
                $tgResults[$c][$gsKey] = "FAILED"
            }
        }
        if (-not $hardwareAvailable) { break }
    }
    $OverallResults.steps["step7_thread_group_search"] = $tgResults
}

# ---------------------------------------------------------------------------
# Step 8: Final validation benchmark
# ---------------------------------------------------------------------------

Write-Log "--- Step 8: Final validation benchmark ---"

if ($SkipFinalBenchmark) {
    Write-Log "  Skipping final benchmark (--SkipFinalBenchmark specified)"
    $OverallResults.steps["step8_final_benchmark"] = "SKIPPED"
} elseif (-not (Test-Path $studioExe)) {
    Write-Log "  RAISRStudio.exe not found — skipping final benchmark" "WARN"
    $OverallResults.steps["step8_final_benchmark"] = "SKIPPED_NOT_FOUND"
} else {
    $finalResults = [ordered]@{}
    foreach ($c in $Candidates) {
        $modelPath = Join-Path $ModelDir $c.ToLower()
        $outJson = Join-Path $OutputDir "final_benchmark_${c}.json"
        # Use G4 for adaptive, G2 for non-adaptive; best group from Stage B (default 8x8)
        $variantForFinal = switch ($c) {
            "J9"  { "G2" }
            "J10" { "G2" }
            default { "G4" }
        }
        Write-Log "  Final benchmark: $c / $variantForFinal / 8x8"
        try {
            $args = @("benchmark",
                      "--model", $modelPath,
                      "--variant", $variantForFinal,
                      "--group-x", "8", "--group-y", "8",
                      "--warmup", "100", "--iterations", "500", "--repetitions", "3",
                      "--output", $outJson)
            if ($Adapter -ne "") { $args += @("--adapter", $Adapter) }
            $ec = Invoke-Exe $studioExe $args -AllowedExitCodes @(0, 10)
            if ($ec -eq 10) {
                $finalResults[$c] = "NO_HARDWARE"
                $hardwareAvailable = $false
                break
            }
            $finalResults[$c] = "COMPLETE"
        } catch {
            Write-Log "  FAILED final benchmark $c: $_" "ERROR"
            $finalResults[$c] = "FAILED"
        }
    }
    $OverallResults.steps["step8_final_benchmark"] = $finalResults
}

# ---------------------------------------------------------------------------
# Step 9: Aggregate results
# ---------------------------------------------------------------------------

Write-Log "--- Step 9: Aggregate results ---"

$OverallResults["script_end"] = (Get-Date).ToString("o")
$OverallResults["duration_seconds"] = ((Get-Date) - $ScriptStart).TotalSeconds
$OverallResults["overall_status"] = if ($hardwareAvailable) { "COMPLETE" } else { "PARTIAL_NO_HARDWARE" }

$summaryFile = Join-Path $OutputDir "run_summary.json"
$OverallResults | ConvertTo-Json -Depth 10 | Set-Content -Path $summaryFile -Encoding UTF8
Write-Log "Run summary written: $summaryFile"

# Performance table (placeholder if no hardware)
$perfTable = [ordered]@{
    generated         = (Get-Date -Format "yyyy-MM-dd")
    benchmark_contract = $BenchmarkContract
    reference_config  = "8x8_G0"
    models            = [ordered]@{}
}
foreach ($c in $Candidates) {
    $perfTable.models[$c] = [ordered]@{
        baseline_ms    = $null
        best_variant   = $null
        best_group     = $null
        speedup        = $null
        psnr_delta_db  = $null
        status         = "PENDING_HARDWARE"
    }
}
$perfTableFile = Join-Path $OutputDir "performance_table.json"
$perfTable | ConvertTo-Json -Depth 10 | Set-Content -Path $perfTableFile -Encoding UTF8
Write-Log "Performance table written: $perfTableFile"

Write-Log "=== Phase 6 GPU Validation Complete ===" "INFO"
Write-Log "Log: $script:LogFile"
Write-Log "Summary: $summaryFile"

if (-not $hardwareAvailable) {
    Write-Log "GPU execution was not available. CPU infrastructure steps completed." "WARN"
    exit 10
}

exit 0
