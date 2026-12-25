# Optional reconstruction on an empty, ignored prefix. Read the linked upstream licences first.
#Requires -Version 7.4
param([switch]$Fetch)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$repo=(Resolve-Path -LiteralPath "$PSScriptRoot/../..").Path
$pin=Get-Content -LiteralPath "$PSScriptRoot/lock.json" -Raw | ConvertFrom-Json
$root="$repo\local\official_probe"
if (-not $Fetch) {Write-Output "Offline by default. Read README.md before using -Fetch."; return}
if (Test-Path -LiteralPath $root) {throw 'Requires a fresh local/official_probe prefix'}
& git -C $repo check-ignore -q 'local/official_probe/probe'
$null=New-Item -ItemType Directory -Path $root
Set-Location -LiteralPath $root
foreach ($dir in @('tmp','packages','cache','cudacache','torch','extensions','pip')) {
    $null=New-Item -ItemType Directory -Path $dir
}
$env:TEMP=$env:TMP="$root\tmp"
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:CONDA_PKGS_DIRS="$root\packages"
$env:CONDA_ENVS_PATH="$root\envs"
$env:XDG_CACHE_HOME="$root\cache"
$env:CONDA_REGISTER_ENVS='false'
$env:CONDA_NUMBER_CHANNEL_NOTICES_SHOWN='0'
$env:CONDA_NO_PLUGINS='true'
$env:CONDA_REPORT_ERRORS='false'
$env:CONDA_SOLVER='classic'
$env:CONDA_REPODATA_THREADS=$env:CONDA_FETCH_THREADS=$env:CONDA_EXTRACT_THREADS='1'
$env:CONDA_ADD_PIP_AS_PYTHON_DEPENDENCY='false'
$env:CONDA_SHORTCUTS='false'
$env:CONDARC="$root\isolation.yml"
'register_envs: false' | Set-Content -LiteralPath $env:CONDARC -Encoding ascii
& git -C $repo show "$($pin.ordered_commit):05_算法代码/ordered_splats/ordered.py" > ordered.py
if ((Get-FileHash -LiteralPath ordered.py).Hash -ne $pin.ordered_sha256) { throw 'ordered.py mismatch' }
function Get-ProbeTree($repository,$sha,$path) {
    Invoke-WebRequest -Uri "https://api.github.com/repos/$repository/git/trees/$($sha)?recursive=1" -OutFile $path
}
function Get-ProbeSource($repository,$sha,$path,$digest) {
    Invoke-WebRequest -Uri "https://codeload.github.com/$repository/zip/$sha" -OutFile $path
    if ((Get-FileHash -LiteralPath $path).Hash -ne $digest) { throw "Archive mismatch: $path" }
    Expand-Archive -LiteralPath $path -DestinationPath .
}
$gs='graphdeco-inria/diff-gaussian-rasterization'
Get-ProbeTree 'graphdeco-inria/gaussian-splatting' $pin.parent 'parent_tree.json'
Get-ProbeTree $gs $pin.rasterizer 'tree.json'
Get-ProbeTree 'g-truc/glm' $pin.glm 'glm_tree.json'
Get-ProbeSource $gs $pin.rasterizer 'dgr.zip' $pin.archives.'dgr.zip'
Get-ProbeSource 'g-truc/glm' $pin.glm 'glm.zip' $pin.archives.'glm.zip'
$lines=@('@EXPLICIT')
foreach ($item in $pin.conda) {
    if (-not $item.url.StartsWith('https://conda.anaconda.org/nvidia/label/cuda-12.6.3/')) {throw 'Channel mismatch'}
    $lines+=($item.url+'#'+$item.sha256)
}
$lines | Set-Content -LiteralPath packages.txt -Encoding ascii
& 'D:\conda\miniconda3\Scripts\conda.exe' create --yes --prefix "$root\tools" --no-default-packages --no-shortcuts --no-deps --file "$root\packages.txt"
& "$PSScriptRoot/verify.ps1"
