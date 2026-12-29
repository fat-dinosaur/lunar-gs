# Local C++17 library. Use a fresh output directory. No dependency installation.
param([Parameter(Mandatory)][string]$Output,
      [string]$VC='D:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.44.35207',
      [string]$SDK='D:\Windows Kits\10',[string]$KitVersion='10.0.26100.0')
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$source=(Resolve-Path -LiteralPath "$PSScriptRoot/transfer58.cpp").Path
$compiler="$VC\bin\Hostx64\x64\cl.exe"
if (-not (Test-Path -LiteralPath $compiler)) {throw 'Set -VC to an MSVC toolset directory'}
if (Test-Path -LiteralPath $Output) {throw 'Pass a fresh output directory'}
$dest=(New-Item -Path $Output -ItemType Directory).FullName
$env:PATH="$VC\bin\Hostx64\x64;$SDK\bin\$KitVersion\x64;$env:SystemRoot\System32;$env:SystemRoot"
$env:INCLUDE="$VC\include;$SDK\Include\$KitVersion\ucrt;$SDK\Include\$KitVersion\shared;$SDK\Include\$KitVersion\um"
$env:LIB="$VC\lib\x64;$SDK\Lib\$KitVersion\ucrt\x64;$SDK\Lib\$KitVersion\um\x64"
$env:CL=$env:_CL_=$env:LINK=''
$env:VSLANG='1033'
Push-Location -LiteralPath $dest
try {
    & $compiler /nologo /EHsc /std:c++17 /utf-8 /O2 /W4 /fp:precise /MD /LD $source /link /OUT:transfer58.dll
    Get-FileHash -Algorithm SHA256 -LiteralPath 'transfer58.dll' | Select-Object -ExpandProperty Hash
} finally {
    Pop-Location
}
