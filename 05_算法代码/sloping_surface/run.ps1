# Use a fresh PowerShell process. All caches and result files stay in the isolated root.
param([Parameter(Mandatory)][ValidatePattern('^[a-z][a-z0-9_]{0,31}$')][string]$Name,[ValidateSet('calibrate','gpu','cpu','continuum','review','cross')][string]$Mode='calibrate')
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$root=(Resolve-Path -LiteralPath "$PSScriptRoot/../../local/official_probe").Path
Set-Location -LiteralPath $root
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:MAX_JOBS='1'
$env:MKL_THREADING_LAYER="SEQUENTIAL"
$env:CONDA_PKGS_DIRS="$root\packages"
$env:XDG_CACHE_HOME="$root\cache"
$env:CUDA_CACHE_PATH="$root\cudacache"
$env:TORCH_HOME="$root\torch"
$env:TEMP=$env:TMP="$root\tmp"
$env:PIP_CACHE_DIR="$root\pip"
$env:TORCH_EXTENSIONS_DIR="$root\extensions"
$env:CUDA_MODULE_LOADING='LAZY'
$env:NVIDIA_TF32_OVERRIDE='0'
$env:PYTHONNOUSERSITE='1'
$conda='D:\conda\miniconda3\Scripts\conda.exe'
if (-not (Test-Path -LiteralPath "$env:PYTHONPATH/torch/include/torch/extension.h")) {throw 'Set PYTHONPATH to verified GPU runtime only'}

. "$PSScriptRoot/../official_probe/bound.ps1"
$program = if ($Mode -eq 'calibrate') {"gpu.py"} else {"$Mode.py"}
try {
    & $conda run --no-capture-output -n py312 python -B -X utf8 "$PSScriptRoot/$program" "$Name" "$Mode"
} finally {
    Write-Host "job peak bytes $([ProbeJob]::Peak())"
}
