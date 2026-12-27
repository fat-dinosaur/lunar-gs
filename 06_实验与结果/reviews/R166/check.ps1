#requires -Version 7.0
[CmdletBinding()]
param([switch] $Render)

$ErrorActionPreference = 'Stop'
$src = 'main.tex', 'scale.tex', 'mesh.tex', 'upper.tex', 'lower.tex', 'crossings.tex'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
$local = Join-Path $root 'local'
if (-not (Test-Path -LiteralPath $local)) {
    New-Item -ItemType Directory -Path $local | Out-Null
}
$localDir = Get-Item -LiteralPath $local
if (-not $localDir.PSIsContainer -or ($localDir.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
    throw 'Expected an ordinary local directory inside this worktree.'
}
$run = Join-Path $local ('r166-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $run | Out-Null
Write-Output "Working directory $run"
foreach ($name in $src) {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $name) -Destination $run
}

Push-Location -LiteralPath $run
try {
    New-Item -ItemType Directory -Path build | Out-Null
    foreach ($pass in 1..2) {
        $result = & pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode -file-line-error '-output-directory=build' main.tex
        if ($LASTEXITCODE -ne 0) {
            $result | Select-Object -Last 30
            throw "pdfLaTeX pass $pass failed."
        }
        $result | Select-String -SimpleMatch 'Output written on'
    }
    $issue = Select-String -LiteralPath build/main.log -Pattern 'Warning:|^!|Overfull|Underfull|Missing character|undefined references|multiply defined|Rerun to get'
    if ($issue) {
        $issue | ForEach-Object { Write-Output $_.Line }
        throw 'Second pass log needs attention.'
    }
    $info = & pdfinfo build/main.pdf
    if ($LASTEXITCODE -ne 0) { throw 'pdfinfo failed.' }
    $line = $info | Select-String '^Pages:\s+(\d+)\s*$'
    if (-not $line) { throw 'Missing page count.' }
    $count = [int]$line.Matches[0].Groups[1].Value
    if ($count -lt 1) { throw 'Empty PDF.' }
    $info | Select-String '^(Pages|Page size|File size):'
    if ($Render) {
        New-Item -ItemType Directory -Path pages | Out-Null
        & pdftoppm -scale-to 980 -png build/main.pdf pages/p
        if ($LASTEXITCODE -ne 0) { throw 'Rendering failed.' }
        $images = @(Get-ChildItem -LiteralPath pages -Filter 'p-*.png' -File)
        if ($images.Count -ne $count -or ($images | Where-Object { $_.Length -eq 0 })) {
            throw 'Incomplete page image set.'
        }
        Write-Output "Rendered $count pages. Inspect each page visually."
    }
} finally {
    Pop-Location
}
