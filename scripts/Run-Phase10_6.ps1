#!/usr/bin/env pwsh
<#
.SYNOPSIS
Phase 10.6 — Perceptual Validation and Final Candidate Selection

.DESCRIPTION
Orchestrates all Phase 10.6 stages:
  Audit        — Evidence audit and protocol freeze (10.6.1)
  TrainG1      — G1 town-disjoint model training (10.6.2)
  EvalTrackB   — Track B evaluation on held-out town08 (10.6.2)
  VerifyFsr1   — FSR1 implementation validation (10.6.3)
  Evaluate     — Full metric evaluation with bootstrap CIs (10.6.4)
  PrepareHumanReview — Human preference trial manifest and viewer (10.6.5)
  Temporal     — Motion-aware temporal and artifact analysis (10.6.6)
  BenchmarkGpu — D3D12 GPU benchmark package (10.6.7)
  ImportGpu    — Import externally-collected GPU timing results
  Report       — Generate final report and completion gate

.PARAMETER Stage
Stage to run. Use 'All' to run all feasible stages in order.

.PARAMETER MaxImages
Limit evaluation to N images (smoke test). 0 = all.

.PARAMETER Workers
Number of parallel accumulation workers for training.

.EXAMPLE
.\scripts\Run-Phase10_6.ps1 -Stage Audit
.\scripts\Run-Phase10_6.ps1 -Stage TrainG1 -Workers 4
.\scripts\Run-Phase10_6.ps1 -Stage EvalTrackB
.\scripts\Run-Phase10_6.ps1 -Stage VerifyFsr1
.\scripts\Run-Phase10_6.ps1 -Stage Evaluate
.\scripts\Run-Phase10_6.ps1 -Stage PrepareHumanReview
.\scripts\Run-Phase10_6.ps1 -Stage Temporal
.\scripts\Run-Phase10_6.ps1 -Stage BenchmarkGpu
.\scripts\Run-Phase10_6.ps1 -Stage Report
.\scripts\Run-Phase10_6.ps1 -Stage All
.\scripts\Run-Phase10_6.ps1 -Stage SmokeTest

.NOTES
Requires:
  - GameIR dataset at datasets/gameir/hr/ and datasets/gameir/lr/
  - Phase 10 models at outputs/phase10/polyphase_npz/
  - Phase 10.5 manifests at outputs/phase10_5/dataset/
  - Python venv at .venv/Scripts/python.exe
  - flip-evaluator (pip install flip-evaluator) for FLIP metric
  - GPU: D3D12 environment required for Stage BenchmarkGpu (BLOCKED without it)
#>
param(
    [ValidateSet("Audit", "TrainG1", "EvalTrackB", "VerifyFsr1", "Evaluate",
                 "PrepareHumanReview", "Temporal", "BenchmarkGpu", "ImportGpu",
                 "Report", "All", "SmokeTest")]
    [string]$Stage = "All",

    [int]$MaxImages = 0,
    [int]$Workers   = 2,
    [string]$ImportGpuResults = "",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$PY   = "D:\Projects\Cpp\RAISR\.venv\Scripts\python.exe"
$ROOT = "D:\Projects\Cpp\RAISR"
Set-Location $ROOT

$ARTIFACTS  = "$ROOT\artifacts\phase10_6"
$OUTPUTS    = "$ROOT\outputs\phase10_6"
$MODELS_P10 = "$ROOT\outputs\phase10\polyphase_npz"
$MODELS_G1  = "$ROOT\outputs\phase10_5\models\polyphase_npz"
$MANIFEST_B = "$ROOT\outputs\phase10_5\dataset\d1_g1_test_manifest.jsonl"

function Step([string]$msg) { Write-Host "`n--- $msg ---" -ForegroundColor Cyan }
function OK([string]$msg)   { Write-Host "  OK: $msg"   -ForegroundColor Green }
function WARN([string]$msg) { Write-Host "  WARN: $msg" -ForegroundColor Yellow }
function BLOCKED([string]$msg) { Write-Host "  BLOCKED: $msg" -ForegroundColor Magenta }

function Py([string[]]$argv) {
    & $PY @argv
    if ($LASTEXITCODE -ne 0) { throw "Python failed (exit $LASTEXITCODE): $($argv[0])" }
}

New-Item -ItemType Directory -Force $ARTIFACTS | Out-Null
New-Item -ItemType Directory -Force $OUTPUTS   | Out-Null

# ============================================================
# Audit (10.6.1)
# ============================================================
function Stage-Audit {
    Step "10.6.1 — Evidence audit and protocol freeze"
    if (Test-Path "$ARTIFACTS\audit.csv") {
        OK "audit.csv already exists"
    } else {
        WARN "audit.csv missing — run tools/phase10_6_build_g1_train_manifest.py and audit manually"
    }
    if (Test-Path "$ARTIFACTS\protocol.json") {
        OK "protocol.json frozen"
    } else {
        WARN "protocol.json missing"
    }
}

# ============================================================
# G1 Training (10.6.2a)
# ============================================================
function Stage-TrainG1 {
    Step "10.6.2 — G1 town-disjoint model training"

    # Build v2 manifest if needed
    if (-not (Test-Path "$ROOT\outputs\phase10_5\dataset\d1_g1_train_v2.jsonl")) {
        Step "Building v2 G1 manifest..."
        Py @("tools/phase10_6_build_g1_train_manifest.py")
    }

    if ((Test-Path "$MODELS_G1\j3_d1_g1.npz") -and (Test-Path "$MODELS_G1\j9_d1_g1.npz") -and -not $Force) {
        OK "G1 models already exist (j3_d1_g1.npz + j9_d1_g1.npz). Use -Force to retrain."
        return
    }

    Write-Host "Launching G1 training (this may take 30-120 min)..." -ForegroundColor Yellow
    & "$ROOT\scripts\Run-Phase10_5-G1Training.ps1"
    if ($LASTEXITCODE -ne 0) { throw "G1 training failed" }

    if (Test-Path "$MODELS_G1\j3_d1_g1.npz") { OK "j3_d1_g1.npz written" } else { WARN "j3_d1_g1.npz missing" }
    if (Test-Path "$MODELS_G1\j9_d1_g1.npz") { OK "j9_d1_g1.npz written" } else { WARN "j9_d1_g1.npz missing" }
}

# ============================================================
# Track B Evaluation (10.6.2b)
# ============================================================
function Stage-EvalTrackB {
    Step "10.6.2 — Track B evaluation (town08 held-out)"
    New-Item -ItemType Directory -Force "$OUTPUTS\metrics\track_b" | Out-Null

    $models = @(
        "j10_r1:$MODELS_P10\j10_r1.npz",
        "j3_r1:$MODELS_P10\j3_r1.npz",
        "j3_d1:$MODELS_P10\j3_d1.npz",
        "j9_d1:$MODELS_P10\j9_d1.npz"
    )
    # Add G1 models if they exist
    if (Test-Path "$MODELS_G1\j3_d1_g1.npz") { $models += "g1_j3_d1:$MODELS_G1\j3_d1_g1.npz" }
    if (Test-Path "$MODELS_G1\j9_d1_g1.npz") { $models += "g1_j9_d1:$MODELS_G1\j9_d1_g1.npz" }

    $argv = @(
        "tools/phase10_6_track_b_eval.py",
        "--manifest", $MANIFEST_B,
        "--models"
    ) + $models + @(
        "--output-dir", "$OUTPUTS\metrics\track_b"
    )
    if ($MaxImages -gt 0) { $argv += @("--max-images", "$MaxImages") }

    Py $argv
    OK "Track B evaluation complete"
}

# ============================================================
# FSR1 Validation (10.6.3)
# ============================================================
function Stage-VerifyFsr1 {
    Step "10.6.3 — FSR1 implementation validation"
    Py @(
        "tools/phase10_6_fsr1_validation.py",
        "--output", "$ARTIFACTS\fsr1_reference"
    )
    BLOCKED "GPU reference not available — results remain PROVISIONAL"
    OK "Synthetic fixture validation complete; see artifacts/phase10_6/fsr1_reference/"
}

# ============================================================
# Full Evaluation with Bootstrap CIs (10.6.4)
# ============================================================
function Stage-Evaluate {
    Step "10.6.4 — Full metrics and paired bootstrap statistics"

    $trackbCsv = "$OUTPUTS\metrics\track_b\per_frame.csv"
    if (-not (Test-Path $trackbCsv)) {
        WARN "Track B per_frame.csv missing — run Stage EvalTrackB first"
        return
    }

    New-Item -ItemType Directory -Force "$OUTPUTS\metrics\bootstrap" | Out-Null
    Py @(
        "tools/phase10_6_bootstrap_stats.py",
        "--per-frame", $trackbCsv,
        "--output-dir", "$OUTPUTS\metrics\bootstrap"
    )
    OK "Bootstrap statistics written to outputs/phase10_6/metrics/bootstrap/"
}

# ============================================================
# Human Review Package (10.6.5)
# ============================================================
function Stage-PrepareHumanReview {
    Step "10.6.5 — Human preference evaluation package"
    Py @(
        "tools/phase10_6_human_review_package.py",
        "--output", "$ARTIFACTS\human_review"
    )
    BLOCKED "No trials collected. Launch viewer per artifacts/phase10_6/human_review/viewer_instructions.md"
}

# ============================================================
# Temporal Analysis (10.6.6)
# ============================================================
function Stage-Temporal {
    Step "10.6.6 — Motion-aware temporal and artifact analysis"
    New-Item -ItemType Directory -Force "$ARTIFACTS\temporal" | Out-Null

    $models = @(
        "j10_r1:$MODELS_P10\j10_r1.npz",
        "j3_r1:$MODELS_P10\j3_r1.npz",
        "j3_d1:$MODELS_P10\j3_d1.npz",
        "j9_d1:$MODELS_P10\j9_d1.npz"
    )
    if (Test-Path "$MODELS_G1\j3_d1_g1.npz") { $models += "g1_j3_d1:$MODELS_G1\j3_d1_g1.npz" }

    $argv = @(
        "tools/phase10_6_temporal_eval.py",
        "--manifest", $MANIFEST_B,
        "--models"
    ) + $models + @(
        "--output-dir", "$ARTIFACTS\temporal"
    )
    if ($MaxImages -gt 0) { $argv += @("--max-sequences", "$MaxImages") }

    Py $argv
    OK "Temporal analysis written to artifacts/phase10_6/temporal/"
}

# ============================================================
# GPU Benchmark Package (10.6.7)
# ============================================================
function Stage-BenchmarkGpu {
    Step "10.6.7 — D3D12 GPU benchmark package"
    Py @(
        "tools/phase10_6_gpu_benchmark_package.py",
        "--output", "$ARTIFACTS\gpu"
    )
    BLOCKED "GPU benchmark requires D3D12 environment. See artifacts/phase10_6/gpu/run_instructions.md"
}

function Stage-ImportGpu {
    Step "10.6.7 — Import GPU benchmark results"
    if (-not $ImportGpuResults) {
        Write-Error "Specify -ImportGpuResults <path_to_results.json>"
        return
    }
    Py @(
        "tools/phase10_6_gpu_benchmark_package.py",
        "--import-results", $ImportGpuResults,
        "--output", "$ARTIFACTS\gpu"
    )
    OK "GPU results imported"
}

# ============================================================
# Report and Completion Gate (10.6.8)
# ============================================================
function Stage-Report {
    Step "10.6.8 — Final report and completion gate"
    Py @(
        "tools/phase10_6_completion_gate.py",
        "--output", "$ARTIFACTS\completion.json"
    )
    Py @(
        "tools/phase10_6_report.py",
        "--output", "docs/phase10_6_report.md"
    )
    OK "Report written to docs/phase10_6_report.md"
}

# ============================================================
# Smoke test
# ============================================================
function Stage-SmokeTest {
    Step "Smoke test (n=2 images)"
    $MaxImages = 2
    Stage-VerifyFsr1
    Stage-EvalTrackB
    OK "Smoke test complete"
}

# ============================================================
# Dispatch
# ============================================================
switch ($Stage) {
    "Audit"              { Stage-Audit }
    "TrainG1"            { Stage-TrainG1 }
    "EvalTrackB"         { Stage-EvalTrackB }
    "VerifyFsr1"         { Stage-VerifyFsr1 }
    "Evaluate"           { Stage-Evaluate }
    "PrepareHumanReview" { Stage-PrepareHumanReview }
    "Temporal"           { Stage-Temporal }
    "BenchmarkGpu"       { Stage-BenchmarkGpu }
    "ImportGpu"          { Stage-ImportGpu }
    "Report"             { Stage-Report }
    "SmokeTest"          { Stage-SmokeTest }
    "All" {
        Stage-Audit
        Stage-TrainG1
        Stage-EvalTrackB
        Stage-VerifyFsr1
        Stage-Evaluate
        Stage-PrepareHumanReview
        Stage-Temporal
        Stage-BenchmarkGpu
        Stage-Report
    }
}
Write-Host ""
Write-Host "Phase 10.6 stage '$Stage' complete." -ForegroundColor Green
