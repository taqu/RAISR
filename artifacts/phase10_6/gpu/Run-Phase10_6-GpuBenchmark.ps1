# Phase 10.6 full matrix. Run from the repository root or pass -Root.
[CmdletBinding()]
param(
    [string]$Root = (Get-Location).Path,
    [string]$ShaderDir,
    [string]$ModelRoot,
    [ValidateRange(0,2147483647)][int]$AdapterIndex,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$exe = Join-Path $Root 'build\tools\benchmark\Release\RaisrBenchmark.exe'
if (!$ShaderDir) { $ShaderDir = Join-Path $Root 'build\shaders' }
if (!$ModelRoot) { $ModelRoot = Join-Path $Root 'outputs\phase10\model_dirs' }
$outDir = Join-Path $Root 'artifacts\phase10_6\gpu'
$runDir = Join-Path $outDir ([guid]::NewGuid().ToString('N'))
$final = Join-Path $outDir 'raw_timings.json'
$models = @('j10_r1','j3_r1','j3_d1','j9_d1')
$baselines = @('bilinear','bicubic','lanczos2','fsr1_easu','fsr1_easu_rcas')
$sizes = [ordered]@{ FHD='960x540'; QHD='1280x720'; '4K'='1920x1080' }
$warmup = 30
$iterations = 200
$repetitions = 3
$common = @('--shader-dir', $ShaderDir, '--resolutions', ($sizes.Values -join ','),
    '--warmup', "$warmup", '--iterations', "$iterations", '--repetitions', "$repetitions",
    '--fsr1-sharpness', '0.3')
if ($PSBoundParameters.ContainsKey('AdapterIndex')) { $common += @('--adapter-index', "$AdapterIndex") }

if (!$DryRun) {
    $files = @($exe)
    foreach ($name in 'raisr_raw','baseline_bilinear','baseline_bicubic','baseline_lanczos2','fsr1_easu','fsr1_rcas') {
        $files += Join-Path $ShaderDir "$name.dxil"
    }
    $missing = @($files | Where-Object { !(Test-Path -LiteralPath $_ -PathType Leaf) })
    foreach ($id in $models) {
        $dir = Join-Path $ModelRoot $id
        if (!(Test-Path -LiteralPath $dir -PathType Container)) { $missing += $dir }
    }
    if ($missing.Count) { throw ("Missing benchmark inputs:`n" + ($missing -join "`n")) }
    New-Item -ItemType Directory -Path $runDir -Force | Out-Null
    Write-Host "Original benchmark files: $runDir"
}

# Never reuse a native output path. The executable attempts to append existing data.
$results = @()
foreach ($id in (@('baselines') + $models)) {
    $part = Join-Path $runDir "$id.json"
    $cli = $common + @('--output', $part)
    $label = ''
    $methods = $baselines
    if ($id -ne 'baselines') {
        $methods = @('raisr')
        $label = $id
        $cli += @('--model-dir', (Join-Path $ModelRoot $id), '--label', $id)
    }
    $cli += @('--methods', ($methods -join ','))
    if ($DryRun) {
        [pscustomobject]@{Executable=$exe; Arguments=$cli} | ConvertTo-Json -Depth 4
        continue
    }
    Write-Host "Running $id"
    & $exe @cli
    if ($LASTEXITCODE -ne 0) { throw "$id failed (exit $LASTEXITCODE)" }
    $rows = Get-Content -LiteralPath $part -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($rows.Count -ne ($methods.Count * $sizes.Count)) { throw "Incomplete result set in $part" }
    foreach ($method in $methods) {
        foreach ($res in $sizes.Keys) {
            $found = @($rows | Where-Object {
                $_.method -ceq $method -and $_.label -ceq $label -and $_.resolution_label -ceq $res
            })
            $key = "$id / $method / $res"
            if ($found.Count -ne 1) { throw "Missing or duplicate result: $key" }
            $row = $found[0]
            if ($row.validated -ne $true -or $row.validation_note -cne 'OK') { throw "Validation failed: $key" }
            if ("$($row.lr_w)x$($row.lr_h)" -ne $sizes[$res] -or
                $row.hr_w -ne (2 * $row.lr_w) -or $row.hr_h -ne (2 * $row.lr_h)) { throw "Wrong size: $key" }
            if ($row.protocol.iterations -ne $iterations -or $row.repetitions.Count -ne $repetitions) {
                throw "Unexpected timing protocol: $key"
            }
            foreach ($rep in $row.repetitions) {
                $ms = [double]$rep.gpu_ms.median
                if (!($ms -gt 0) -or [double]::IsInfinity($ms)) { throw "Invalid GPU median: $key" }
            }
            # ResultJson hardcodes warmup to 0. Record the requested value only in the merged copy.
            $row.protocol.warmup = $warmup
            $results += $row
        }
    }
}
if ($DryRun) { return }
if ($results.Count -ne 27) { throw 'Expected 27 timing entries' }
$tmp = Join-Path $runDir 'merged.tmp'
$json = ConvertTo-Json -InputObject $results -Depth 32
[IO.File]::WriteAllText($tmp, $json, [Text.UTF8Encoding]::new($false))
if ([IO.File]::Exists($final)) { [IO.File]::Replace($tmp, $final, (Join-Path $runDir 'previous.json')) }
else { [IO.File]::Move($tmp, $final) }
Write-Host "27 validated entries: $final"
