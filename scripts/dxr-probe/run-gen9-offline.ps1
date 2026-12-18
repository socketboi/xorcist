# CPU-only portion of the AMD Gen9 harness by Sergey Minav (f0ea3cdc).
param(
    [Parameter(Mandatory = $true)][string]$ReportDirectory,
    [string]$GdkDirectory = (Join-Path ${env:ProgramFiles(x86)} 'Microsoft GDK')
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$report = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ReportDirectory)
if ($report -eq $repo -or $report.StartsWith($repo + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Keep SDK artifacts outside the checkout.'
}
if (Test-Path -LiteralPath $report) { throw 'Choose a new report directory to preserve previous runs.' }
$parent = Get-Item -LiteralPath (Split-Path -Parent $report)
while ($parent) {
    if ($parent.Attributes -band [IO.FileAttributes]::ReparsePoint) {
        throw 'Use an external report directory without redirected parents.'
    }
    $parent = $parent.Parent
}

$sdk = (Resolve-Path -LiteralPath (Join-Path $GdkDirectory '261000/xbox')).Path
$include = Join-Path $sdk 'include/gen9'
$tools = Join-Path $sdk 'bin/devpctools/gen9'
$d3d = Join-Path $tools 'd3d12_xs.dll'
$xg = Join-Path $tools 'XG_XS.dll'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$install = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$install) { throw 'MSVC x64 build tools are required for the Gen9 offline BVH probe.' }
$vcvars = Join-Path $install 'VC/Auxiliary/Build/vcvars64.bat'
$source = Join-Path $PSScriptRoot 'gen9-offline.cpp'
$inputs = @($d3d, $xg, (Join-Path $include 'd3d12_xs.h'), (Join-Path $include 'xg_xs.h'), $source)
$inputHashes = Get-FileHash -LiteralPath $inputs -Algorithm SHA256

$null = New-Item -ItemType Directory -Path $report
Push-Location -LiteralPath $report
$saved = @{}
$buildEnv = @{
    PATH = "$tools;$env:PATH"
    XORCIST_OFFLINE_VCVARS = $vcvars
    XORCIST_OFFLINE_INCLUDE = $include
    XORCIST_OFFLINE_SOURCE = $source
}
try {
    foreach ($name in $buildEnv.Keys) {
        $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        [Environment]::SetEnvironmentVariable($name, $buildEnv[$name], 'Process')
    }
    @(
        '@call "%XORCIST_OFFLINE_VCVARS%" >nul'
        '@if errorlevel 1 exit /b 1'
        '@cl /nologo /EHsc /std:c++20 /O2 /W4 /WX /external:I "%XORCIST_OFFLINE_INCLUDE%" /external:W0 "%XORCIST_OFFLINE_SOURCE%" /Fe:gen9-offline.exe'
    ) | Set-Content -LiteralPath 'build-gen9-offline.cmd' -Encoding ASCII
    cmd /d /c build-gen9-offline.cmd | Tee-Object -FilePath 'build.log'
    if ($LASTEXITCODE) { throw "MSVC failed for gen9-offline ($LASTEXITCODE)." }
    & '.\gen9-offline.exe' $d3d (Join-Path $report 'offline-blas.raw') | Tee-Object -FilePath 'offline.log'
    if ($LASTEXITCODE) { throw "Gen9 desktop BLAS build or XG round trip failed ($LASTEXITCODE)." }
    $outputHashes = Get-FileHash -LiteralPath @('offline-blas.raw', 'offline-blas.serialized', 'offline-blas.compressed') -Algorithm SHA256
    $inputHashes + $outputHashes | ForEach-Object { "$($_.Hash)  $($_.Path)" } |
        Set-Content -LiteralPath 'sha256.txt' -Encoding UTF8
} finally {
    foreach ($name in $saved.Keys) { [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process') }
    Pop-Location
}
