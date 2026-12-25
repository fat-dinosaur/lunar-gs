# Run via pwsh -NoProfile -File, not in an existing interactive process.
param([switch]$CoreOnly, [switch]$LinkOnly, [string]$VC='D:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.44.35207', [string]$SDK='D:\Windows Kits\10')
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$root=(Resolve-Path -LiteralPath "$PSScriptRoot/../../local/official_probe").Path
Set-Location -LiteralPath $root
$null=New-Item -ItemType Directory -Force -Path 'tmp','objects'
$env:TEMP=$env:TMP="$root\tmp"
. "$PSScriptRoot/bound.ps1"
& "$PSScriptRoot/verify.ps1"
$pin=Get-Content -LiteralPath "$PSScriptRoot/lock.json" -Raw | ConvertFrom-Json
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
$env:TEMP=$env:TMP="tmp"
& nvcc.exe --version
try {
    $parts=@('forward','backward','rasterizer_impl')
    if (-not $LinkOnly) {
        foreach ($part in $parts) {
            & nvcc.exe @flags -c "$core/$part.cu" -o "objects/$part.obj"
            Write-Host "$part complete, peak bytes $([ProbeJob]::Peak())"
        }
    }
    if (-not $CoreOnly) {
        $src=Split-Path -Parent $core
        $pkg='objects/diff_gaussian_rasterization'
        $null=New-Item -ItemType Directory -Force -Path $pkg
        $torch="$env:PYTHONPATH\torch"
        $py='D:\conda\envs\py312'
        $env:INCLUDE="$torch\include;$torch\include\torch\csrc\api\include;$py\include;$env:INCLUDE"
        $env:LIB="$torch\lib;$py\libs;$env:LIB"
        $hostFlags=@('/nologo','/c','/bigobj','/std:c++17','/MD','/EHsc','/utf-8','/Od','/Zc:__cplusplus',
            '/DTORCH_API_INCLUDE_EXTENSION_H','/DTORCH_EXTENSION_NAME=_C','/DNOMINMAX','/DNDEBUG','/TP')
        foreach ($file in @('ext.cpp','rasterize_points.cu')) {
            $stem=[IO.Path]::GetFileNameWithoutExtension($file)
            & cl.exe @hostFlags "$src/$file" "/Foobjects/$stem.obj"
            Write-Host "$file complete, peak bytes $([ProbeJob]::Peak())"
        }
        Copy-Item -LiteralPath "$src/diff_gaussian_rasterization/__init__.py" -Destination "$pkg/__init__.py"
        & link.exe /nologo /DLL /NODEFAULTLIB:LIBCMT /Brepro "/OUT:$pkg/_C.pyd" objects/ext.obj objects/rasterize_points.obj objects/forward.obj objects/backward.obj objects/rasterizer_impl.obj torch.lib torch_python.lib torch_cpu.lib c10.lib c10_cuda.lib torch_cuda.lib python312.lib cudart_static.lib cudadevrt.lib kernel32.lib user32.lib advapi32.lib
        Get-FileHash -LiteralPath "$pkg/_C.pyd" | Format-List Algorithm,Hash
    }
} finally {
    Write-Host "job peak bytes $([ProbeJob]::Peak())"
}
