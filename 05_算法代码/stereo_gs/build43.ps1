# Local non-commercial research only. Uses the operator's licensed E012 sources.
# No vendor files or binaries are distributed. Run in a fresh pwsh process.
param([Parameter(Mandatory)][string]$Base,[string]$Name='reverse', [string]$VC='D:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.44.35207', [string]$SDK='D:\Windows Kits\10')
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$root=(Resolve-Path -LiteralPath $Base).Path
$lab=(Resolve-Path -LiteralPath "$PSScriptRoot/../..").Path
if ($Name -notmatch '^[a-zA-Z0-9_-]+$') { throw 'Invalid output name' }
$dest=Join-Path $lab "local/e43/$Name"
if (Test-Path -LiteralPath $dest) {throw 'Output exists, use a fresh Name'}
$probe="$PSScriptRoot/../official_probe"
. "$probe/bound.ps1"
Set-Location -LiteralPath $root
$pin=Get-Content -LiteralPath "$probe/lock.json" -Raw | ConvertFrom-Json
$core="diff-gaussian-rasterization-$($pin.rasterizer)/cuda_rasterizer"
$kit='10.0.26100.0'
$cuda="$root\tools\Library"
$env:PATH="$VC\bin\Hostx64\x64;$SDK\bin\$kit\x64;$cuda\bin;$env:SystemRoot\System32;$env:SystemRoot"
$env:INCLUDE="$VC\include;$SDK\Include\$kit\ucrt;$SDK\Include\$kit\shared;$SDK\Include\$kit\um;$cuda\include"
$env:LIB="$VC\lib\x64;$SDK\Lib\$kit\ucrt\x64;$SDK\Lib\$kit\um\x64;$cuda\lib"
$env:CUDA_PATH=$cuda
$env:CL=$env:_CL_=$env:LINK=$env:NVCC_PREPEND_FLAGS=$env:NVCC_APPEND_FLAGS=''
$env:VSLANG='1033'
$env:NUMBER_OF_PROCESSORS='1'
$flags=@('--use-local-env','--std=c++17','--threads','1','-arch=sm_89','-Xcompiler','/MD,/EHsc,/O1','-I',"glm-$($pin.glm)",'-I',$core)
$source="$core/rasterizer_impl.cu"
$digests=@{
    $source='E338380E2D4631CF842904FBF87025DDB46D49B5F1A5A22FD53BF8ADA0EC1109'
    'objects/backward.obj'='64D2DF6E2B348071481B2C793D4B4AC8CF233F9DCE7E507DE408F19EC264E232'
    'objects/ext.obj'='E3BB11E6D8A5F1BD37DB2EE086E08B0BA897603AA42C72C372F10C91022D37ED'
    'objects/forward.obj'='C43607AF477DE11883054E243D19E9B9DAE721CA0DEA51120CA1495B4ECB70F4'
    'objects/rasterize_points.obj'='9E36996E9A47ABEC47747F6D0B0E0A5F68E30D8055F700CEF4EEB0FF8214AA20'
}
foreach ($k in $digests.Keys) {
    if ((Get-FileHash -LiteralPath $k).Hash -ne $digests[$k]) {throw "E012 fingerprint mismatch for $k"}
}
$pkg="$dest/reverse_dgr"
$null=New-Item -ItemType Directory -Path "$dest/tmp",$pkg
$rel=[IO.Path]::GetRelativePath($root,$dest)
$env:TEMP=$env:TMP="$rel\tmp"
$torch="$env:PYTHONPATH\torch"
$env:LIB="$torch\lib;D:\conda\envs\py312\libs;$env:LIB"
$src=[IO.File]::ReadAllText((Resolve-Path $source).Path)
$mark='key |= *((uint32_t*)&depths[idx]);'
if ($src.Split($mark,[StringSplitOptions]::None).Length -ne 2) {throw 'Unexpected upstream key construction'}
# Invert only the low bits of the sort key after encoding positive camera z.
$src=$src.Replace($mark,$mark+' key ^= 0x00000000ffffffffULL;')
[IO.File]::WriteAllText("$dest/rasterizer_impl.cu",$src)
& nvcc.exe @flags -c "$rel/rasterizer_impl.cu" -o "$rel/rasterizer_impl.obj"
Copy-Item -LiteralPath "objects/diff_gaussian_rasterization/__init__.py" -Destination "$pkg/__init__.py"
& link.exe /nologo /DLL /NODEFAULTLIB:LIBCMT /Brepro "/OUT:$pkg/_C.pyd" objects/ext.obj objects/rasterize_points.obj objects/forward.obj objects/backward.obj "$dest/rasterizer_impl.obj" torch.lib torch_python.lib torch_cpu.lib c10.lib c10_cuda.lib torch_cuda.lib python312.lib cudart_static.lib cudadevrt.lib kernel32.lib user32.lib advapi32.lib
Write-Host (Get-FileHash -LiteralPath "$pkg/_C.pyd").Hash
Write-Host (Get-FileHash -LiteralPath "$dest/rasterizer_impl.cu").Hash
Write-Host "peak bytes $([ProbeJob]::Peak())"
