# Offline provenance checks. Run only after obtaining sources and installing into the isolated prefix.
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath "$PSScriptRoot/../../local/official_probe").Path
$lock=Get-Content -LiteralPath "$PSScriptRoot/lock.json" -Raw | ConvertFrom-Json -AsHashtable
function Assert-ProbeDigest($path,$expected) {
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $expected) {throw "SHA256 mismatch: $path"}
}
function Test-ProbeTree($name,$path) {
    $tree=Get-Content -LiteralPath "$root/$name" -Raw | ConvertFrom-Json
    if ($tree.truncated) {throw "Incomplete tree: $name"}
    $count=0
    foreach ($entry in $tree.tree) {
        if ($entry.type -ne 'blob') {continue}
        $file=Join-Path $path $entry.path
        $body=[IO.File]::ReadAllBytes($file)
        $hash=[Security.Cryptography.IncrementalHash]::CreateHash('SHA1')
        try {
            $hash.AppendData([Text.Encoding]::ASCII.GetBytes("blob $($body.Length)$([char]0)"))
            $hash.AppendData($body)
            if ([Convert]::ToHexString($hash.GetHashAndReset()) -ne $entry.sha) { throw "Git blob mismatch: $file" }
        } finally {$hash.Dispose()}
        $count++
    }
    if ($count -ne @(Get-ChildItem -LiteralPath $path -Recurse -File -Force).Count) {throw "Unexpected files: $path"}
    Write-Host "$name matched $count Git blobs"
}
foreach ($f in $lock.archives.Keys) {Assert-ProbeDigest "$root/$f" $lock.archives[$f]}
Assert-ProbeDigest "$root/ordered.py" $lock.ordered_sha256
$main=Get-Content -LiteralPath "$root/parent_tree.json" -Raw | ConvertFrom-Json
$sub=Get-Content -LiteralPath "$root/tree.json" -Raw | ConvertFrom-Json
if (($main.tree | Where-Object path -eq 'submodules/diff-gaussian-rasterization').sha -ne $lock.rasterizer) {throw 'Unexpected rasterizer'}
if (($sub.tree | Where-Object path -eq 'third_party/glm').sha -ne $lock.glm) {throw 'Unexpected GLM'}
Test-ProbeTree 'tree.json' "$root/diff-gaussian-rasterization-$($lock.rasterizer)"
Test-ProbeTree 'glm_tree.json' "$root/glm-$($lock.glm)"
$count=0
foreach ($item in $lock.conda) {
    $name=($item.url -split '/')[-1]
    Assert-ProbeDigest "$root/packages/$name" $item.sha256
    $index=Get-Content -LiteralPath "$root/packages/$([IO.Path]::GetFileNameWithoutExtension($name))/info/paths.json" -Raw | ConvertFrom-Json
    foreach ($entry in $index.paths) {
        if ($entry._path -notlike 'Library/*') {continue}
        Assert-ProbeDigest "$root/tools/$($entry._path)" $entry.sha256
        $count++
    }
}
if ($count -lt 1000) {throw 'Incomplete toolkit'}
Write-Host "Confirmed $count files under tools/Library"
