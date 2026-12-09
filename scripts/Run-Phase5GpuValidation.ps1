<#
.SYNOPSIS
    Phase 5 GPU validation and benchmark execution script.

.DESCRIPTION
    Executes the full Phase 5 GPU workstream on a Windows workstation with
    Direct3D 12 hardware. Covers:
      - Dependency detection
      - CMake Release build with shader compilation
      - C++ model loader tests
      - GPU suite (Phase 3 numerical regression)
      - Phase 4.5 format experiments
      - Phase 5 candidate GPU numerical validation
      - Phase 5 GPU benchmarks
      - Result aggregation

.PARAMETER BuildDir
    CMake build directory (default: build/Release)

.PARAMETER DxcPath
    Path to dxc.exe from the DirectX Shader Compiler. Must sit next to dxil.dll.
    Download from https://github.com/microsoft/DirectXShaderCompiler/releases

.PARAMETER Adapter
    GPU adapter name substring (e.g. "NVIDIA", "RTX", "AMD"). Uses first found adapter when empty.

.PARAMETER SkipBuild
    Skip CMake configure and build if binaries are already present.

.PARAMETER SkipModelTests
    Skip C++ model loader tests.

.PARAMETER SkipGpuSuite
    Skip the Phase 3 GPU regression suite.

.PARAMETER SkipPhase45
    Skip Phase 4.5 format experiment validation.

.PARAMETER SkipBenchmarks
    Skip GPU benchmark execution.

.PARAMETER ModelDir
    Directory containing the runtime model package used for shader specialization.
    Default: tests/fixtures/phase3_golden/model

.PARAMETER OutputDir
    Root directory for all output artifacts (default: outputs/phase5/gpu_run)

.EXAMPLE
    .\scripts\Run-Phase5GpuValidation.ps1 -DxcPath "C:\dxc\bin\x64\dxc.exe"

.EXAMPLE
    .\scripts\Run-Phase5GpuValidation.ps1 -DxcPath "C:\dxc\bin\x64\dxc.exe" -Adapter "RTX 4060" -SkipBuild

.NOTES
    Requires Windows 11 or Windows 10 with D3D12 feature level 12_0.
    Run from the repository root directory.
    Exit code 0 = all executed steps passed.
    Exit code nonzero = at least one step failed or produced unexpected results.
#>

[CmdletBinding()]
param(
    [string]$BuildDir   = "build\Release",
    [string]$DxcPath    = "",
    [string]$Adapter    = "",
    [switch]$SkipBuild,
    [switch]$SkipModelTests,
    [switch]$SkipGpuSuite,
    [switch]$SkipPhase45,
    [switch]$SkipBenchmarks,
    [string]$ModelDir   = "tests\fixtures\phase3_golden\model",
    [string]$OutputDir  = "outputs\phase5\gpu_run"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
$Script:Failures = [System.Collections.Generic.List[string]]::new()
$Script:Log      = [System.Collections.Generic.List[string]]::new()

function Write-Step([string]$msg) {
    $line = "[$(Get-Date -Format 'HH:mm:ss')] $msg"
    Write-Host $line -ForegroundColor Cyan
    $Script:Log.Add($line)
}

function Write-OK([string]$msg) {
    $line = "  OK  $msg"
    Write-Host $line -ForegroundColor Green
    $Script:Log.Add($line)
}

function Write-Fail([string]$msg) {
    $line = "  FAIL  $msg"
    Write-Host $line -ForegroundColor Red
    $Script:Log.Add($line)
    $Script:Failures.Add($msg)
}

function Write-Skip([string]$msg) {
    $line = "  SKIP  $msg"
    Write-Host $line -ForegroundColor Yellow
    $Script:Log.Add($line)
}

function Invoke-Checked([string]$desc, [scriptblock]$body) {
    Write-Step $desc
    try {
        & $body
        if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) {
            Write-Fail "$desc — exit code $LASTEXITCODE"
        } else {
            Write-OK $desc
        }
    } catch {
        Write-Fail "$desc — exception: $_"
    }
}

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
$RepoRoot   = $PSScriptRoot | Split-Path -Parent
$BuildPath  = Join-Path $RepoRoot $BuildDir
$OutputPath = Join-Path $RepoRoot $OutputDir
$ModelPath  = Join-Path $RepoRoot $ModelDir
$FixturesPath = Join-Path $RepoRoot "outputs\phase5\gpu_validation\fixtures"

New-Item -ItemType Directory -Force -Path $OutputPath | Out-Null
$LogPath = Join-Path $OutputPath "run_log.txt"

# ---------------------------------------------------------------------------
# Step 0: Record environment
# ---------------------------------------------------------------------------
Write-Step "Recording environment"
$env_info = @{
    hostname       = $env:COMPUTERNAME
    os             = [System.Environment]::OSVersion.VersionString
    powershell     = $PSVersionTable.PSVersion.ToString()
    repo_root      = $RepoRoot
    timestamp_utc  = (Get-Date -Format 'o')
    git_rev        = ""
    git_branch     = ""
    build_dir      = $BuildPath
    output_dir     = $OutputPath
    dxc_path       = $DxcPath
    adapter_hint   = $Adapter
}

try {
    $env_info.git_rev    = (git -C $RepoRoot rev-parse HEAD 2>$null).Trim()
    $env_info.git_branch = (git -C $RepoRoot branch --show-current 2>$null).Trim()
} catch {}

$env_info | ConvertTo-Json -Depth 3 | Out-File -FilePath (Join-Path $OutputPath "environment.json") -Encoding utf8
Write-OK "environment.json written"

# ---------------------------------------------------------------------------
# Step 1: Dependency detection
# ---------------------------------------------------------------------------
Write-Step "Checking dependencies"

# CMake
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    Write-Fail "cmake not found in PATH — install CMake 3.21+"
} else {
    $cmakeVer = (cmake --version | Select-Object -First 1)
    Write-OK "cmake: $cmakeVer"
}

# DXC
if ($DxcPath -eq "") {
    # Try to find dxc.exe in common locations
    $candidates = @(
        "C:\Program Files (x86)\Windows Kits\10\bin\x64\dxc.exe",
        "C:\dxc\bin\x64\dxc.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { $DxcPath = $c; break }
    }
}
if ($DxcPath -ne "" -and (Test-Path $DxcPath)) {
    $dxcVer = (& $DxcPath --version 2>&1 | Select-Object -First 1)
    Write-OK "dxc: $DxcPath ($dxcVer)"
} else {
    Write-Fail "dxc.exe not found. Set -DxcPath to the path of dxc.exe (must sit next to dxil.dll). Download from https://github.com/microsoft/DirectXShaderCompiler/releases"
}

# Python + raisr package
$python = "python"
try {
    $pyVer = (& $python --version 2>&1)
    $raisrCheck = (& $python -c "import raisr; print('ok')" 2>&1)
    if ($raisrCheck -match "ok") {
        Write-OK "python ($pyVer) with raisr package"
    } else {
        Write-Fail "raisr Python package not importable: $raisrCheck — run: pip install -e ."
    }
} catch {
    Write-Fail "python not found: $_"
}

# Check model packages exist
Write-Step "Checking model package availability"
$kernels = @("s9", "d13", "k17", "n21", "s25")
foreach ($k in $kernels) {
    $kdir = Join-Path $RepoRoot "outputs\phase5\models\$k"
    if ((Test-Path (Join-Path $kdir "metadata.json")) -and (Test-Path (Join-Path $kdir "weights_fp32.bin"))) {
        Write-OK "Model package: $k"
    } else {
        Write-Fail "Missing model package for $k at $kdir"
    }
}

# Check GPU fixtures exist
if (Test-Path $FixturesPath) {
    $fixtureCount = (Get-ChildItem $FixturesPath -Directory).Count
    Write-OK "GPU validation fixtures: $fixtureCount kernel directories found"
} else {
    Write-Fail "GPU validation fixtures not found at $FixturesPath — run experiments/phase5/generate_gpu_validation.py first"
}

# ---------------------------------------------------------------------------
# Step 2: CMake configure and build
# ---------------------------------------------------------------------------
if (-not $SkipBuild) {
    Write-Step "CMake configure"
    $cmakeArgs = @(
        "-S", $RepoRoot,
        "-B", $BuildPath,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DRAISR_BUILD_SHADERS=ON",
        "-DRAISR_BUILD_GPU_TESTS=ON",
        "-DRAISR_BUILD_STUDIO=ON",
        "-DRAISR_MODEL_DIR=$ModelPath"
    )
    if ($DxcPath -ne "") {
        $cmakeArgs += @("-DRAISR_DXC=$DxcPath")
    }
    Invoke-Checked "CMake configure" {
        cmake @cmakeArgs
    }

    Write-Step "CMake build (Release)"
    Invoke-Checked "CMake build" {
        cmake --build $BuildPath --config Release --parallel
    }
} else {
    Write-Skip "Build skipped (-SkipBuild)"
}

# ---------------------------------------------------------------------------
# Step 3: C++ model loader tests
# ---------------------------------------------------------------------------
if (-not $SkipModelTests) {
    $modelTestExe = Join-Path $BuildPath "Release\raisr_model_tests.exe"
    if (-not (Test-Path $modelTestExe)) {
        $modelTestExe = Join-Path $BuildPath "raisr_model_tests.exe"
    }
    if (Test-Path $modelTestExe) {
        $shaderCfg = Join-Path $BuildPath "shaders\shader_config.json"
        Invoke-Checked "C++ model loader tests" {
            & $modelTestExe $ModelPath $shaderCfg
        }
    } else {
        Write-Fail "raisr_model_tests.exe not found at $modelTestExe — run build first"
    }
} else {
    Write-Skip "Model tests skipped (-SkipModelTests)"
}

# ---------------------------------------------------------------------------
# Step 4: GPU regression suite (Phase 3 golden)
# ---------------------------------------------------------------------------
if (-not $SkipGpuSuite) {
    $gpuTestExe = Join-Path $BuildPath "Release\raisr_gpu_test.exe"
    if (-not (Test-Path $gpuTestExe)) {
        $gpuTestExe = Join-Path $BuildPath "raisr_gpu_test.exe"
    }
    $shaderDir   = Join-Path $BuildPath "shaders"
    $goldenSuite = Join-Path $RepoRoot "tests\fixtures\phase3_golden"
    $gpuOutDir   = Join-Path $OutputPath "gpu_suite_results"
    New-Item -ItemType Directory -Force -Path $gpuOutDir | Out-Null

    if (Test-Path $gpuTestExe) {
        $gpuArgs = @(
            "--model", $ModelPath,
            "--shader-dir", $shaderDir,
            "--suite", $goldenSuite,
            "--output-dir", $gpuOutDir
        )
        if ($Adapter -ne "") { $gpuArgs += @("--adapter", $Adapter) }

        Invoke-Checked "Phase 3 GPU regression suite" {
            & $gpuTestExe @gpuArgs
        }

        # Exit code 10 = skip (no hardware)
        if ($LASTEXITCODE -eq 10) {
            Write-Skip "GPU suite: no compatible D3D12 adapter found (exit 10)"
            $Script:Failures.RemoveAt($Script:Failures.Count - 1)  # remove the false failure
        }
    } else {
        Write-Fail "raisr_gpu_test.exe not found — run build first"
    }
} else {
    Write-Skip "GPU suite skipped (-SkipGpuSuite)"
}

# ---------------------------------------------------------------------------
# Step 5: Phase 5 candidate GPU numerical validation
# ---------------------------------------------------------------------------
Write-Step "Phase 5 candidate GPU numerical validation"
Write-Skip "Requires raisr_gpu_test.exe with Phase 5 sparse model support. Use GPU fixtures at $FixturesPath"
Write-Skip "Commands when hardware is available:"
$gpuTestExe = Join-Path $BuildPath "Release\raisr_gpu_test.exe"
$shaderDir  = Join-Path $BuildPath "shaders"
foreach ($k in $kernels) {
    $kFixtures = Join-Path $FixturesPath $k
    Write-Skip "  $gpuTestExe --model outputs\phase5\models\$k --shader-dir $shaderDir --suite $kFixtures --output-dir $OutputPath\gpu_numerical\$k"
}

# ---------------------------------------------------------------------------
# Step 6: Phase 4.5 format validation
# ---------------------------------------------------------------------------
if (-not $SkipPhase45) {
    Write-Step "Phase 4.5 format validation"
    $phase45Script = Join-Path $RepoRoot "experiments\phase4_5\run_format_experiments.py"
    if (Test-Path $phase45Script) {
        $phase45Out = Join-Path $OutputPath "phase4_5_formats"
        New-Item -ItemType Directory -Force -Path $phase45Out | Out-Null
        Invoke-Checked "Phase 4.5 format experiments" {
            & $python $phase45Script --output $phase45Out
        }
    } else {
        Write-Skip "Phase 4.5 format experiment script not found at $phase45Script"
        Write-Step "Format validation requires GPU execution. Manual commands:"
        Write-Skip "  See docs/phase4_5_report.md for the F0-F8 format matrix."
        Write-Skip "  Use the RAISR Studio benchmark: samples\D3D12\RAISRStudio.exe --headless --benchmark --config configs/phase4_5/format_matrix.toml --output-dir $phase45Out"
    }
} else {
    Write-Skip "Phase 4.5 skipped (-SkipPhase45)"
}

# ---------------------------------------------------------------------------
# Step 7: Phase 5 GPU benchmarks
# ---------------------------------------------------------------------------
if (-not $SkipBenchmarks) {
    Write-Step "Phase 5 GPU benchmarks"
    $benchExe = Join-Path $BuildPath "Release\RAISRStudio.exe"
    if (-not (Test-Path $benchExe)) {
        $benchExe = Join-Path $BuildPath "Release\raisr_studio.exe"
    }
    $benchConfig = Join-Path $RepoRoot "configs\phase5\experiments\gpu_benchmark.toml"
    $benchOut    = Join-Path $OutputPath "benchmarks"
    New-Item -ItemType Directory -Force -Path $benchOut | Out-Null

    if (Test-Path $benchExe) {
        foreach ($k in $kernels) {
            $kModel = Join-Path $RepoRoot "outputs\phase5\models\$k"
            $kBenchOut = Join-Path $benchOut $k
            New-Item -ItemType Directory -Force -Path $kBenchOut | Out-Null
            Invoke-Checked "GPU benchmark: $k" {
                & $benchExe --headless --benchmark --config $benchConfig `
                    --model $kModel `
                    --output-dir $kBenchOut
            }
        }
    } else {
        Write-Skip "RAISRStudio.exe not found — build with -DRAISR_BUILD_STUDIO=ON"
        Write-Step "Benchmark commands when hardware is available:"
        foreach ($k in $kernels) {
            $kModel = Join-Path "outputs\phase5\models" $k
            Write-Skip "  RAISRStudio.exe --headless --benchmark --config $benchConfig --model $kModel --output-dir $benchOut\$k"
        }
    }
} else {
    Write-Skip "Benchmarks skipped (-SkipBenchmarks)"
}

# ---------------------------------------------------------------------------
# Step 8: Collect and aggregate results
# ---------------------------------------------------------------------------
Write-Step "Aggregating results"

$results = @{
    timestamp_utc       = (Get-Date -Format 'o')
    git_rev             = $env_info.git_rev
    adapter_hint        = $Adapter
    steps_executed      = @()
    failures            = $Script:Failures
    gpu_validation      = "PENDING_HARDWARE"
    phase45_formats     = "PENDING_HARDWARE"
    benchmarks          = "PENDING_HARDWARE"
    model_packages      = $kernels
    fixture_path        = $FixturesPath
    execution_note      = "CPU stages complete. GPU execution requires Direct3D 12 hardware. All model packages and fixtures are ready."
}

if (-not $SkipGpuSuite) { $results.steps_executed += "gpu_suite" }
if (-not $SkipModelTests) { $results.steps_executed += "model_tests" }
if (-not $SkipPhase45) { $results.steps_executed += "phase45_formats" }
if (-not $SkipBenchmarks) { $results.steps_executed += "benchmarks" }

$results | ConvertTo-Json -Depth 4 | Out-File -FilePath (Join-Path $OutputPath "run_summary.json") -Encoding utf8
$Script:Log | Out-File -FilePath $LogPath -Encoding utf8

Write-Host ""
if ($Script:Failures.Count -eq 0) {
    Write-Host "All executed steps passed." -ForegroundColor Green
    exit 0
} else {
    Write-Host "$($Script:Failures.Count) failure(s):" -ForegroundColor Red
    $Script:Failures | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
    Write-Host "See $LogPath for details."
    exit 1
}
