# 使用独立 pwsh 进程。仅经总控排期后使用 -Allocated。
param([ValidateSet("CPU","Train","Reload","Export","Project","All")][string]$Stage="CPU",
      [ValidatePattern("^[a-z][a-z0-9_-]{0,20}$")][string]$Name="main",
      [switch]$Allocated)
$ErrorActionPreference="Stop"
$PSNativeCommandUseErrorActionPreference=$true
$dir=[System.IO.Path]::GetFullPath("$PSScriptRoot/../../../local/r330")
$env:OMP_NUM_THREADS=$env:OMP_THREAD_LIMIT=$env:OPENBLAS_NUM_THREADS=$env:MAX_JOBS='1'
$env:BLIS_NUM_THREADS=$env:NUMEXPR_NUM_THREADS=$env:MKL_NUM_THREADS='1'
$env:MKL_THREADING_LAYER='SEQUENTIAL'
$env:CUDA_MODULE_LOADING='LAZY'
$env:NVIDIA_TF32_OVERRIDE='0'
$env:CUDA_CACHE_PATH="$dir/cudacache"
$env:XDG_CACHE_HOME="$dir/cache"
$env:TORCH_HOME="$dir/torch"
$env:TEMP=$env:TMP="$dir/tmp"
foreach($folder in @("tmp","cudacache","cache","torch")) {
    [void][System.IO.Directory]::CreateDirectory("$dir/$folder")
}
if (($Stage -in @('Train','Reload','All')) -and !$Allocated) {throw 'Require explicit GPU allocation'}
function Invoke-Stage330([string]$Script,[string[]]$Options) {
    & 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -I -B -X utf8 -u "$PSScriptRoot/$Script.py" @Options
    if ($LASTEXITCODE) {throw "Failed $Script"}
}
Set-Location -LiteralPath $dir
if ($Stage -in @('CPU','All')) {
    Invoke-Stage330 'prepare'
    Invoke-Stage330 'preflight'
}
if ($Stage -in @('Train','All')) {Invoke-Stage330 'execute' @('train',$Name)}
if ($Stage -in @('Reload','All')) {Invoke-Stage330 'execute' @('reload',$Name)}
if ($Stage -in @('Export','All')) {Invoke-Stage330 'export' @($Name)}
if ($Stage -in @('Project','All')) {Invoke-Stage330 'project' @($Name)}
