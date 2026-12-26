# E020 offline second implementation. Treat IMG exclusively as an opaque byte stream.
#Requires -Version 7
$ErrorActionPreference = 'Stop'
$expected = @('M1098408548RC', 'M1098422839RC')
$root = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$local = Join-Path $root 'local'
$store = Join-Path $local 'eimmart_images'
foreach ($p in @($local, $store)) {
    $item = Get-Item -LiteralPath $p -Force
    if (-not $item.PSIsContainer -or $item.LinkType) { throw 'Unexpected directory' }
}
$rows = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'products.json') -Raw | ConvertFrom-Json -AsHashtable
if ($rows.Count -ne 2) { throw 'Unexpected number of products' }
foreach ($i in 0, 1) {
    $record = $rows[$i]
    $name = $expected[$i]
    if ($record.id -cne $name -or (Test-Path -LiteralPath (Join-Path $store "$name.IMG.part"))) {
        throw 'Unexpected product identity or partial transfer'
    }
    foreach ($ext in 'xml', 'lbl', 'IMG') {
        $key = @{xml='label_sha256'; lbl='header_sha256'; IMG='image_sha256'}[$ext]
        $size = @{xml='label_bytes'; lbl='header_bytes'; IMG='bytes'}[$ext]
        $file = Get-Item -LiteralPath (Join-Path $store "$name.$ext") -Force
        if ($file.LinkType -or $file.PSIsContainer -or $file.Length -ne $record[$size]) {
            throw "Unexpected file type or length on $name.$ext"
        }
        $digest = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($digest -cne $record[$key]) { throw "SHA-256 mismatch on $name.$ext" }
        if ($ext -ceq 'IMG') {
            $md5 = (Get-FileHash -LiteralPath $file.FullName -Algorithm MD5).Hash.ToLowerInvariant()
            if ($md5 -cne $record.archive_md5) { throw "MD5 mismatch on $name.$ext" }
        }
        Write-Output "$name.$ext $($file.Length) SHA256 $digest"
    }
}
