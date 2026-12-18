param(
    [Parameter(Mandatory)][string]$GdkxDirectory,
    [Parameter(Mandatory)][string]$OutputDirectory,
    [switch]$DetileR32
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$out = [IO.Path]::GetFullPath($OutputDirectory)
if ($out.TrimEnd('\') -eq $repo -or $out.StartsWith($repo + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Put the generated XG oracles outside the checkout.'
}
$sdk = (Resolve-Path (Join-Path $GdkxDirectory 'xbox')).Path
$include = (Resolve-Path (Join-Path $sdk 'include/devpctools/gen9')).Path
$lib = (Resolve-Path (Join-Path $sdk 'lib/devpctools/gen9/xg_xs.lib')).Path
$runtime = (Get-Item (Join-Path $sdk 'bin/devpctools/gen9/xg_xs.dll')).DirectoryName
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$install = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$install) { throw 'MSVC x64 build tools are required for the XG probe.' }
$vcvars = Join-Path $install 'VC/Auxiliary/Build/vcvars64.bat'
$source = Join-Path $PSScriptRoot 'probe.cpp'
$null = New-Item -ItemType Directory -Force -Path $out
@(
    "@call `"$vcvars`" >nul"
    '@if errorlevel 1 exit /b 1'
    "@cl /nologo /EHsc /std:c++20 /O2 /W4 /WX /D_CRT_SECURE_NO_WARNINGS /I`"$include`" `"$source`" /Fe:xg-oracles.exe `"$lib`""
) | Set-Content -LiteralPath (Join-Path $out 'build-xg-oracles.cmd') -Encoding ASCII
$previousPath = $env:PATH
Push-Location -LiteralPath $out
try {
    cmd /d /c build-xg-oracles.cmd
    if ($LASTEXITCODE) { throw "Building the XG probe failed ($LASTEXITCODE)." }
    $env:PATH = "$runtime;$env:PATH"
    if ($DetileR32) {
        cmd /d /c "xg-oracles.exe --detile-r32 2> oracle-errors.log"
    } else {
        cmd /d /c "xg-oracles.exe 2> oracle-errors.log"
    }
    if ($LASTEXITCODE) { Get-Content oracle-errors.log; throw "Running the XG probe failed ($LASTEXITCODE)." }
    if ($DetileR32) {
        Get-ChildItem -File -Path '*.tiled', '*.linear', '*.map' | Get-FileHash
    } else {
        Get-FileHash -LiteralPath @((Join-Path $out 'htile.csv'), (Join-Path $out 'copy.log'))
    }
} finally {
    $env:PATH = $previousPath
    Pop-Location
}
