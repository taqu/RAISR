#!/usr/bin/env pwsh
<#
.SYNOPSIS
Phase 10 evaluation pipeline: compare R1 models against frozen Phase 5 baselines.

.DESCRIPTION
Runs after Run-Phase10Training.ps1 completes all five R1 models.

Steps:
  1. Wrap Phase 5 frozen models as polyphase .npz (if not already done)
  2. Wrap Phase 10 R1 runtime models as polyphase .npz
  3. compare-models on D0 validation split
  4. compare-models on D0 test split
  5. compare-models on D1 validation split (GameIR native pairs)
  6. compare-models on D1 test split
#>
$ErrorActionPreference = "Stop"
$PY   = "D:\Projects\Cpp\RAISR\.venv\Scripts\python.exe"
$ROOT = "D:\Projects\Cpp\RAISR"
Set-Location $ROOT

function Run-Raisr([string[]]$argv) {
    & $PY -c "from raisr.cli import main; import sys; sys.exit(main(sys.argv[1:]))" @argv
    if ($LASTEXITCODE -ne 0) { throw "raisr failed (exit $LASTEXITCODE): $($argv -join ' ')" }
}

# ----------------------------------------------------------------
# 1. Wrap Phase 5 frozen models (idempotent)
# ----------------------------------------------------------------
Write-Host "`n=== Wrapping Phase 5 frozen models ===" -ForegroundColor Cyan
& $PY tools/wrap_runtime_as_polyphase.py --all-phase5
if ($LASTEXITCODE -ne 0) { throw "wrap phase5 failed" }

# ----------------------------------------------------------------
# 2. Wrap Phase 10 R1 runtime models
# ----------------------------------------------------------------
Write-Host "`n=== Wrapping Phase 10 R1 models ===" -ForegroundColor Cyan
& $PY tools/wrap_runtime_as_polyphase.py --all-phase10
if ($LASTEXITCODE -ne 0) { throw "wrap phase10 failed" }

# ----------------------------------------------------------------
# 3+4. D0 evaluation (bicubic_aa synthetic degradation track)
# ----------------------------------------------------------------
$P5Models = @(
    "outputs/phase5/polyphase_npz/j0.npz",
    "outputs/phase5/polyphase_npz/j3.npz",
    "outputs/phase5/polyphase_npz/j7.npz",
    "outputs/phase5/polyphase_npz/j9.npz",
    "outputs/phase5/polyphase_npz/j10.npz"
)
$R1Models = @(
    "outputs/phase10/polyphase_npz/j0_r1.npz",
    "outputs/phase10/polyphase_npz/j3_r1.npz",
    "outputs/phase10/polyphase_npz/j7_r1.npz",
    "outputs/phase10/polyphase_npz/j9_r1.npz",
    "outputs/phase10/polyphase_npz/j10_r1.npz"
)

# Only include Phase 5 baseline models that were actually produced
$AvailableP5Models = $P5Models | Where-Object { Test-Path $_ }
if ($AvailableP5Models.Count -eq 0) {
    Write-Host "Phase 5 baseline models not available; comparison will use Phase 10 R1 models only" -ForegroundColor Yellow
} else {
    Write-Host "  Phase 5 baselines available: $($AvailableP5Models.Count)/$($P5Models.Count)" -ForegroundColor Cyan
}
$AllModels = @($AvailableP5Models) + $R1Models

New-Item -ItemType Directory -Force outputs/phase10/eval | Out-Null

function Run-Eval([string]$dataset, [string]$output, [string]$split) {
    $evalArgs = @("compare-models", "--dataset", $dataset, "--models") + $AllModels + @(
        "--output", $output, "--split", $split, "--bootstrap-iterations", "10000")
    & $PY -c "from raisr.cli import main; import sys; sys.exit(main(sys.argv[1:]))" @evalArgs
    if ($LASTEXITCODE -ne 0) { throw "compare-models failed (exit $LASTEXITCODE) for $output" }
}

Write-Host "`n=== D0 Validation ===" -ForegroundColor Cyan
Run-Eval "outputs/phase10/dataset/validation_manifest.jsonl" "outputs/phase10/eval/d0_validation" "val"

Write-Host "`n=== D0 Test ===" -ForegroundColor Cyan
Run-Eval "outputs/phase10/dataset/test_manifest.jsonl" "outputs/phase10/eval/d0_test" "test"

# ----------------------------------------------------------------
# 5+6. D1 evaluation (native GameIR LR/HR pairs)
# ----------------------------------------------------------------
Write-Host "`n=== D1 Validation ===" -ForegroundColor Cyan
Run-Eval "outputs/phase10/dataset/validation_manifest_d1.jsonl" "outputs/phase10/eval/d1_validation" "val"

Write-Host "`n=== D1 Test ===" -ForegroundColor Cyan
Run-Eval "outputs/phase10/dataset/test_manifest_d1.jsonl" "outputs/phase10/eval/d1_test" "test"

# ----------------------------------------------------------------
Write-Host "`n=== Phase 10 Evaluation Complete ===" -ForegroundColor Green
Write-Host "Results in outputs/phase10/eval/"
Get-ChildItem outputs/phase10/eval/ -Directory | ForEach-Object { Write-Host "  $($_.Name)" }
