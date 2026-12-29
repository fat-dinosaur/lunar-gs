# 仅此脚本进程与本树 local 临时编译目录。沿用 E054 已有工具链。
param([string]$VC='D:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.44.35207',
      [string]$SDK='D:\Windows Kits\10',[string]$Kit='10.0.26100.0')
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$src=Join-Path $PSScriptRoot 'profile.cpp'
$dest=[System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../../local/r322/bin'))
[void][System.IO.Directory]::CreateDirectory($dest)
$env:TMP=$env:TEMP=$dest
$env:PATH="$VC\bin\Hostx64\x64;$SDK\bin\$Kit\x64;$env:SystemRoot\System32;$env:SystemRoot"
$env:INCLUDE="$VC\include;$SDK\Include\$Kit\ucrt;$SDK\Include\$Kit\shared;$SDK\Include\$Kit\um"
$env:LIB="$VC\lib\x64;$SDK\Lib\$Kit\ucrt\x64;$SDK\Lib\$Kit\um\x64"
$env:CL=$env:_CL_=$env:LINK=''
Push-Location -LiteralPath $dest
try {
    & "$VC\bin\Hostx64\x64\cl.exe" /nologo /std:c++17 /EHsc /O2 /W4 /utf-8 /fp:precise /MD /LD $src /link /OUT:profile.dll
    if ($LASTEXITCODE) {throw 'compile'}
    (Get-FileHash -LiteralPath $src).Hash | Set-Content -LiteralPath 'built.txt' -Encoding ascii
} finally { Pop-Location }
