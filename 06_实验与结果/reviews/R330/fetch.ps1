# 可选。仅在另一次经授权的重建时取锁定上游和 CPU 依赖，不安装。
param([switch]$Fetch)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
if (-not $Fetch) {Write-Output 'Offline. Review licence and run with -Fetch only when needed.';return}
$base=[System.IO.Path]::GetFullPath("$PSScriptRoot/../../../local/r330")
$pin=Get-Content -LiteralPath "$PSScriptRoot/upstream.json" -Raw|ConvertFrom-Json -AsHashtable
function Get-Locked330([string]$Uri,[string]$Target,[string]$Digest) {
    if (-not (Test-Path -LiteralPath $Target)) {
        [void][System.IO.Directory]::CreateDirectory((Split-Path -Path $Target -Parent))
        & curl.exe --proto '=https' --fail --silent --show-error --max-time 40 --max-filesize 140000 --output $Target $Uri
        if($LASTEXITCODE){throw 'download'}
    }
    if ((Get-FileHash -LiteralPath $Target).Hash -ne $Digest) {throw "digest $Target"}
}
foreach ($entry in $pin.source.GetEnumerator()){
    $name=$entry.Key
    Get-Locked330 "https://raw.githubusercontent.com/graphdeco-inria/gaussian-splatting/$($pin.pipeline)/$name" "$base/upstream/$name" $entry.Value
}
Get-Locked330 "https://raw.githubusercontent.com/graphdeco-inria/diff-gaussian-rasterization/$($pin.rasterizer)/LICENSE.md" "$base/dgr_LICENSE.md" $pin.dgr_license
Get-Locked330 $pin.conda_url "$base/ply.conda" $pin.conda_sha256
if (-not (Test-Path -LiteralPath "$base/plysrc/site-packages/plyfile.py")) {
    [void][System.IO.Directory]::CreateDirectory("$base/plysrc")
    & tar.exe -xf "$base/ply.conda" -C "$base/plysrc"
    Get-ChildItem -LiteralPath "$base/plysrc" -Filter '*.tar.zst' | ForEach-Object {
        & tar.exe -xf $_.FullName -C "$base/plysrc"
    }
}
if ((Get-FileHash -LiteralPath "$base/plysrc/site-packages/plyfile.py").Hash -ne $pin.plyfile_sha256) {throw 'plyfile'}
