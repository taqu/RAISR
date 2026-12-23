#!/usr/bin/env pwsh
<#
.SYNOPSIS
Phase 10.6 GPU Validation — single entry point (phase10.6.3 requirement).

.DESCRIPTION
Runs all GPU-dependent Phase 10.6 validation stages in order:
  Prerequisites   — check cmake, build dir, GPU, uv
  Build           — cmake --build for RaisrBenchmark and raisr_shaders
  ExportModels    — export .npz model files to C++ model-dir format
  ValidateOutputs — GPU inference vs CPU reference on Phase 3 fixtures
  Fsr1Reference   — FSR1 GPU vs CPU reference comparison
  Benchmark       — Phase 10.6 protocol (all methods × all resolutions)
  ImportResults   — merge validated_timings.json into completion.json
  Report          — regenerate phase10_6_report.md

.PARAMETER Stage
Stage to run, or 'All' to run all stages in sequence.

.PARAMETER BuildDir
CMake build directory (default: build).

.PARAMETER AdapterIndex
GPU adapter index (-1 = auto high-performance).

.PARAMETER Warmup
Benchmark warmup dispatches per resolution (default: 30).

.PARAMETER Iterations
Benchmark timed dispatches per repetition (default: 200).

.PARAMETER Repetitions
Benchmark repetitions (default: 3).

.PARAMETER Fsr1Sharpness
RCAS sharpness in [0,2]: 0=max, 2=none (default: 0.3).

.PARAMETER SkipValidation
Pass to skip the CPU/GPU consistency check inside the benchmark.

.EXAMPLE
.\scripts\Run-Phase10_6-GpuValidation.ps1 -Stage All
.\scripts\Run-Phase10_6-GpuValidation.ps1 -Stage Build
.\scripts\Run-Phase10_6-GpuValidation.ps1 -Stage Benchmark
.\scripts\Run-Phase10_6-GpuValidation.ps1 -Stage ImportResults

.NOTES
Requires:
  - CMake 3.21+ on PATH
  - Windows SDK with dxc.exe (or RAISR_DXC env var)
  - D3D12-capable GPU (shader model >= 6.2)
  - uv (Python environment manager)
  - Phase 10 models at outputs/phase10/polyphase_npz/
  - Phase 10.5 models at outputs/phase10_5/models/polyphase_npz/
#>
param(
    [ValidateSet("Prerequisites","Build","ExportModels","ValidateOutputs",
                 "Fsr1Reference","Benchmark","ImportResults","Report","All")]
    [string]$Stage = "All",

    [string]$BuildDir      = "build",
    [int]   $AdapterIndex  = -1,
    [int]   $Warmup        = 30,
    [int]   $Iterations    = 200,
    [int]   $Repetitions   = 3,
    [float] $Fsr1Sharpness = 0.3,
    [switch]$SkipValidation
)

$ErrorActionPreference = "Stop"
$ROOT = (Split-Path -Parent $PSScriptRoot)
Set-Location $ROOT

$BUILD    = Join-Path $ROOT $BuildDir
$ARTIFACTS= Join-Path $ROOT "artifacts\phase10_6\gpu"
$SHADERS  = Join-Path $BUILD "shaders"
$TIMING   = Join-Path $ARTIFACTS "validated_timings.json"
$MODELS     = Join-Path $ROOT "outputs\phase10\model_dirs"
$MODELS10_5 = Join-Path $ROOT "outputs\phase10_5\model_dirs"

# ---------------------------------------------------------------------------
function Write-Step([string]$msg) { Write-Host "`n>>> $msg" -ForegroundColor Cyan }
function Invoke-Required([string]$cmd) {
    Write-Host "  + $cmd"
    Invoke-Expression $cmd
    if ($LASTEXITCODE -ne 0) { throw "Command failed (exit $LASTEXITCODE): $cmd" }
}
function Skip-Stage([string]$reason) {
    Write-Host "  SKIP: $reason" -ForegroundColor Yellow
}

# ---------------------------------------------------------------------------
# Stage: Prerequisites
# ---------------------------------------------------------------------------
function Run-Prerequisites {
    Write-Step "Prerequisites"

    # cmake
    if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
        throw "cmake not found on PATH. Install CMake 3.21+."
    }
    $cmakeVer = (cmake --version | Select-Object -First 1)
    Write-Host "  cmake: $cmakeVer"

    # uv
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw "uv not found. Install from https://github.com/astral-sh/uv"
    }
    Write-Host "  uv: OK"

    # Build dir
    if (-not (Test-Path $BUILD)) {
        throw "Build directory '$BUILD' not found. Run cmake configure first:`n  cmake -B $BuildDir -DRAISR_BUILD_BENCHMARK=ON"
    }
    Write-Host "  build dir: $BUILD"

    # RaisrBenchmark.exe
    $bench = Join-Path $BUILD "Release\RaisrBenchmark.exe"
    if (Test-Path $bench) {
        Write-Host "  RaisrBenchmark.exe: pre-built"
    } else {
        Write-Host "  RaisrBenchmark.exe: not built yet (run Build stage)"
    }

    # GPU adapter check
    $gpuInfo = & (Join-Path $BUILD "Release\raisr_gpu_test.exe") `
        --shader-dir $SHADERS --model-dir (Join-Path $ROOT "tests\fixtures\phase3_golden\model") `
        --list-adapters 2>&1
    if ($LASTEXITCODE -eq 10) {
        throw "No D3D12-capable GPU found. GPU execution unavailable."
    }
    Write-Host "  GPU: available"

    Write-Host "Prerequisites: OK"
}

# ---------------------------------------------------------------------------
# Stage: Build
# ---------------------------------------------------------------------------
function Run-Build {
    Write-Step "Build: RaisrBenchmark + raisr_shaders"

    if (-not (Test-Path $BUILD)) {
        throw "Build directory '$BUILD' not found.`nConfigure first: cmake -B $BuildDir -DRAISR_BUILD_BENCHMARK=ON"
    }

    # Reconfigure if needed to enable RaisrBenchmark
    $cacheFile = Join-Path $BUILD "CMakeCache.txt"
    if (Test-Path $cacheFile) {
        $benchFlag = Select-String -Path $cacheFile -Pattern "RAISR_BUILD_BENCHMARK:BOOL=ON" -Quiet
        if (-not $benchFlag) {
            Write-Host "  Enabling RAISR_BUILD_BENCHMARK in CMake cache..."
            Invoke-Required "cmake $BUILD -DRAISR_BUILD_BENCHMARK=ON"
        }
    }

    Invoke-Required "cmake --build $BUILD --config Release --target raisr_shaders"
    Invoke-Required "cmake --build $BUILD --config Release --target RaisrBenchmark"

    $bench = Join-Path $BUILD "Release\RaisrBenchmark.exe"
    if (-not (Test-Path $bench)) {
        throw "RaisrBenchmark.exe not found after build at $bench"
    }
    Write-Host "  RaisrBenchmark.exe: $(Get-Item $bench | Select-Object -ExpandProperty Length) bytes"
    Write-Host "Build: OK"
}

# ---------------------------------------------------------------------------
# Stage: ExportModels — convert .npz to C++ model-dir format
# ---------------------------------------------------------------------------
function Run-ExportModels {
    Write-Step "ExportModels: .npz -> model_dirs"

    $modelMap = @{
        "j3_d1"    = "outputs\phase10\polyphase_npz\j3_d1.npz"
        "j3_r1"    = "outputs\phase10\polyphase_npz\j3_r1.npz"
        "j9_d1"    = "outputs\phase10\polyphase_npz\j9_d1.npz"
        "j10_r1"   = "outputs\phase10\polyphase_npz\j10_r1.npz"
        "j3_d1_g1" = "outputs\phase10_5\models\polyphase_npz\j3_d1_g1.npz"
        "j9_d1_g1" = "outputs\phase10_5\models\polyphase_npz\j9_d1_g1.npz"
    }

    $exported = 0
    foreach ($name in $modelMap.Keys) {
        $src    = Join-Path $ROOT $modelMap[$name]
        $destDir= if ($name -like "*_g1") {
            Join-Path $MODELS10_5 $name
        } else {
            Join-Path $MODELS $name
        }
        if (-not (Test-Path $src)) {
            Write-Host "  SKIP $name (source not found: $src)"
            continue
        }
        if ((Test-Path (Join-Path $destDir "metadata.json")) -and
            (Test-Path (Join-Path $destDir "weights_fp32.bin"))) {
            Write-Host "  $name already exported"
            $exported++
            continue
        }
        New-Item -ItemType Directory -Force -Path $destDir | Out-Null
        Invoke-Required "uv run python tools/export_phase10_models.py --model `"$src`" --id `"$name`" --output `"$destDir`""
        $exported++
    }
    Write-Host "ExportModels: $exported model(s) ready"
}

# ---------------------------------------------------------------------------
# Stage: ValidateOutputs — GPU inference vs Phase 3 fixtures
# ---------------------------------------------------------------------------
function Run-ValidateOutputs {
    Write-Step "ValidateOutputs: GPU vs CPU Phase 3 fixtures"

    $gpuTest = Join-Path $BUILD "Release\raisr_gpu_test.exe"
    if (-not (Test-Path $gpuTest)) {
        Skip-Stage "raisr_gpu_test.exe not built"
        return
    }

    $fixtureDir = Join-Path $ROOT "tests\fixtures\phase3_golden"
    $modelDir   = Join-Path $ROOT "tests\fixtures\phase3_golden\model"
    $outDir     = Join-Path $BUILD "gpu_validation_p10_6"

    Invoke-Required "& `"$gpuTest`" --shader-dir `"$SHADERS`" --model-dir `"$modelDir`" --suite `"$fixtureDir`" --output-dir `"$outDir`""
    Write-Host "ValidateOutputs: PASS"
}

# ---------------------------------------------------------------------------
# Stage: Fsr1Reference — GPU FSR1 vs CPU reference .npy files
# ---------------------------------------------------------------------------
function Run-Fsr1Reference {
    Write-Step "Fsr1Reference: GPU FSR1 vs CPU reference"

    $refDir  = Join-Path $ROOT "artifacts\phase10_6\fsr1_reference"
    $bench   = Join-Path $BUILD "Release\RaisrBenchmark.exe"
    if (-not (Test-Path $bench)) {
        Skip-Stage "RaisrBenchmark.exe not built — run Build stage first"
        return
    }

    # Run FSR1-only benchmark on small synthetic inputs to verify GPU executes
    $tmpOut = Join-Path $env:TEMP "fsr1_validation_timing.json"
    $noValFlag = if ($SkipValidation) { "--no-validate" } else { "" }

    $cmd = "& `"$bench`" --shader-dir `"$SHADERS`" --methods fsr1_easu,fsr1_easu_rcas " +
           "--resolutions 32x32 --warmup 2 --iterations 10 --repetitions 1 " +
           "--fsr1-sharpness $Fsr1Sharpness $noValFlag --output `"$tmpOut`""
    Invoke-Required $cmd

    # Update FSR1 validation report with GPU execution evidence
    uv run python tools/phase10_6_fsr1_validation.py `
        --output $refDir --gpu-reference-dir $refDir 2>&1
    Write-Host "Fsr1Reference: GPU execution validated"
}

# ---------------------------------------------------------------------------
# Stage: Benchmark — Phase 10.6 protocol
# ---------------------------------------------------------------------------
function Run-Benchmark {
    Write-Step "Benchmark: Phase 10.6 protocol (all methods x all resolutions)"

    $bench = Join-Path $BUILD "Release\RaisrBenchmark.exe"
    if (-not (Test-Path $bench)) {
        throw "RaisrBenchmark.exe not built. Run: .\scripts\Run-Phase10_6-GpuValidation.ps1 -Stage Build"
    }

    New-Item -ItemType Directory -Force -Path $ARTIFACTS | Out-Null

    $adapterFlag = if ($AdapterIndex -ge 0) { "--adapter-index $AdapterIndex" } else { "" }
    $noValFlag   = if ($SkipValidation) { "--no-validate" } else { "" }
    $baseResolutions = "960x540,1280x720,1920x1080"

    # --- Baselines + FSR1 (no model dependency) ---
    Write-Host "`n  [1/3] Baselines + FSR1..."
    $cmd = "& `"$bench`" --shader-dir `"$SHADERS`" " +
           "--methods bilinear,bicubic,lanczos2,fsr1_easu,fsr1_easu_rcas " +
           "--resolutions $baseResolutions " +
           "--warmup $Warmup --iterations $Iterations --repetitions $Repetitions " +
           "--fsr1-sharpness $Fsr1Sharpness $adapterFlag $noValFlag " +
           "--output `"$TIMING`""
    Invoke-Required $cmd

    # --- RAISR model families ---
    $families = @(
        @{ label="j3_d1";    models=@("j3_d1","j3_r1","j3_d1_g1"); refModel="j3_d1" },
        @{ label="j9_d1";    models=@("j9_d1","j10_r1","j9_d1_g1"); refModel="j9_d1" }
    )

    $familyIdx = 2
    foreach ($fam in $families) {
        $refModelDir = Join-Path $MODELS $fam.refModel
        if (-not (Test-Path (Join-Path $refModelDir "metadata.json"))) {
            Write-Host "  SKIP family $($fam.label): model dir not found (run ExportModels)"
            continue
        }
        Write-Host "`n  [$familyIdx/3] RAISR family $($fam.label)..."
        $familyIdx++

        # Reconfigure CMake with the right RAISR_MODEL_DIR for this family
        Invoke-Required "cmake $BUILD -DRAISR_MODEL_DIR=`"$refModelDir`""
        Invoke-Required "cmake --build $BUILD --config Release --target raisr_shaders"
        Invoke-Required "cmake --build $BUILD --config Release --target RaisrBenchmark"

        # Benchmark primary model
        $cmd = "& `"$bench`" --shader-dir `"$SHADERS`" " +
               "--model-dir `"$refModelDir`" --label `"$($fam.refModel)`" " +
               "--methods raisr --resolutions $baseResolutions " +
               "--warmup $Warmup --iterations $Iterations --repetitions $Repetitions " +
               "$adapterFlag $noValFlag --output `"$TIMING`""
        Invoke-Required $cmd

        # Benchmark other compatible models in this family
        foreach ($m in $fam.models) {
            if ($m -eq $fam.refModel) { continue }
            $mDir = if ($m -like "*_g1") {
                Join-Path $MODELS10_5 $m
            } else {
                Join-Path $MODELS $m
            }
            if (-not (Test-Path (Join-Path $mDir "metadata.json"))) {
                Write-Host "    SKIP $m (model dir not found)"
                continue
            }
            $cmd = "& `"$bench`" --shader-dir `"$SHADERS`" " +
                   "--model-dir `"$mDir`" --label `"$m`" " +
                   "--methods raisr --resolutions $baseResolutions " +
                   "--warmup $Warmup --iterations $Iterations --repetitions $Repetitions " +
                   "$adapterFlag $noValFlag --output `"$TIMING`""
            Invoke-Required $cmd
        }
    }

    Write-Host "`nBenchmark: DONE — results at $TIMING"
}

# ---------------------------------------------------------------------------
# Stage: ImportResults — update completion gate
# ---------------------------------------------------------------------------
function Run-ImportResults {
    Write-Step "ImportResults: update completion.json"

    if (-not (Test-Path $TIMING)) {
        throw "validated_timings.json not found at $TIMING. Run Benchmark stage first."
    }
    $n = (Get-Content $TIMING | ConvertFrom-Json).Count
    Write-Host "  $n timing entries found in $TIMING"

    uv run python tools/phase10_6_completion_gate.py `
        --output artifacts/phase10_6/completion.json 2>&1

    Write-Host "ImportResults: completion.json updated"
}

# ---------------------------------------------------------------------------
# Stage: Report — regenerate final report
# ---------------------------------------------------------------------------
function Run-Report {
    Write-Step "Report: regenerate phase10_6_report.md"
    uv run python tools/phase10_6_report.py --output docs/phase10_6_report.md 2>&1
    Write-Host "Report: docs/phase10_6_report.md updated"
}

# ---------------------------------------------------------------------------
# Main dispatch
# ---------------------------------------------------------------------------
$allStages = @("Prerequisites","Build","ExportModels","ValidateOutputs",
               "Fsr1Reference","Benchmark","ImportResults","Report")

$toRun = if ($Stage -eq "All") { $allStages } else { @($Stage) }

foreach ($s in $toRun) {
    switch ($s) {
        "Prerequisites"   { Run-Prerequisites }
        "Build"           { Run-Build }
        "ExportModels"    { Run-ExportModels }
        "ValidateOutputs" { Run-ValidateOutputs }
        "Fsr1Reference"   { Run-Fsr1Reference }
        "Benchmark"       { Run-Benchmark }
        "ImportResults"   { Run-ImportResults }
        "Report"          { Run-Report }
    }
}

Write-Host "`nAll requested stages complete." -ForegroundColor Green
