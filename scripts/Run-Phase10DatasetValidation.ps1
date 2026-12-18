#!/usr/bin/env pwsh
# Phase 10 Stage 10.1-10.2: Local dataset inventory, validation, and manifest generation.
# Imports already-downloaded images from datasets/ without upstream network access.
param(
    [string]$DatasetRoot = ".",
    [string]$Output = "outputs/phase10/dataset",
    [int]$Seed = 42,
    [int]$MinShortEdge = 256,
    [int]$Workers = 4,
    [string]$Version = "v1.0",
    [switch]$SkipPhash
)

$ErrorActionPreference = "Stop"

Write-Host "Phase 10 Stage 10.1-10.2: Dataset Inventory and Manifest Generation"
Write-Host "Dataset root: $DatasetRoot"
Write-Host "Output: $Output"

$cmd = @(
    "python", "-m", "tools.dataset", "import",
    "--gameir-hr", "$DatasetRoot/datasets/gameir/hr",
    "--gameir-lr", "$DatasetRoot/datasets/gameir/lr",
    "--openimages", "$DatasetRoot/datasets/openimages",
    "--pd12m", "$DatasetRoot/datasets/pd12m",
    "--output", $Output,
    "--dataset-root", $DatasetRoot,
    "--seed", $Seed,
    "--min-short-edge", $MinShortEdge,
    "--workers", $Workers,
    "--version", $Version
)
if ($SkipPhash) { $cmd += "--skip-phash" }

Write-Host "Running: $($cmd -join ' ')"
& $cmd[0] $cmd[1..($cmd.Length-1)]
