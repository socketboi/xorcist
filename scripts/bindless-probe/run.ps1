#Requires -Version 7.0
param(
    [Parameter(Mandatory)][string]$OutputDirectory,
    [string]$DxcDirectory
)

$ErrorActionPreference = 'Stop'
$out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
if ($out -eq $repo -or $out.StartsWith($repo + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Put the standalone bindless build outside the checkout.'
}
New-Item -ItemType Directory -Force -Path $out | Out-Null
if (!$DxcDirectory) {
    $kits = Join-Path ${env:ProgramFiles(x86)} 'Windows Kits/10/bin'
    $DxcDirectory = Get-ChildItem -LiteralPath $kits -Directory | Sort-Object Name -Descending |
        ForEach-Object { Join-Path $_.FullName 'x64' } |
        Where-Object { Test-Path -LiteralPath (Join-Path $_ 'dxc.exe') } | Select-Object -First 1
}
if (!$DxcDirectory) { throw 'Set -DxcDirectory to the Windows SDK x64 directory containing dxc.exe.' }
$dxc = (Resolve-Path -LiteralPath (Join-Path $DxcDirectory 'dxc.exe')).Path
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$install = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$install) { throw 'MSVC x64 build tools are required for the standalone probe.' }
$vcvars = Join-Path $install 'VC/Auxiliary/Build/vcvars64.bat'
$source = Join-Path $PSScriptRoot 'probe.cpp'
$shader = Join-Path $PSScriptRoot 'probe.hlsl'
@(
    "@call `"$vcvars`" >nul"
    '@if errorlevel 1 exit /b 1'
    "@cl /nologo /EHsc /std:c++20 /W4 /WX `"$source`" /Fe:probe.exe /link d3d12.lib dxgi.lib"
) | Set-Content -LiteralPath (Join-Path $out 'build-probe.cmd') -Encoding ascii
Push-Location -LiteralPath $out
try {
    cmd /d /c build-probe.cmd
    if ($LASTEXITCODE) { throw "Compiling bindless probe failed ($LASTEXITCODE)." }
    & $dxc -T cs_6_6 -E main -Fo probe.dxil -Fc probe.ll $shader
    if ($LASTEXITCODE) { throw "Compiling bindless shader failed ($LASTEXITCODE)." }
    & $dxc -T cs_6_6 -E Produce -Fo produce.dxil $shader
    if ($LASTEXITCODE) { throw "Compiling selector producer failed ($LASTEXITCODE)." }
    & .\probe.exe 2>&1 | Tee-Object -FilePath result.log
    if ($LASTEXITCODE) { throw "Bindless probe failed ($LASTEXITCODE)." }
} finally {
    Pop-Location
}
