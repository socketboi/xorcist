param(
    [Parameter(Mandatory = $true)][string]$ReportDirectory,
    [string]$Gen9IncludeDirectory = (Join-Path ${env:ProgramFiles(x86)} 'Microsoft GDK/261000/xbox/include/gen9'),
    [string]$DesktopXgLibrary = (Join-Path ${env:ProgramFiles(x86)} 'Microsoft GDK/261000/xbox/bin/devpctools/gen9/XG_XS.dll')
)

$ErrorActionPreference = 'Stop'
$report = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ReportDirectory)
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
if ($report -eq $repo -or $report.StartsWith($repo + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Put the CPU traversal report outside the checkout.'
}
if (Test-Path -LiteralPath $report) { throw 'Choose a new report directory to preserve previous runs.' }
$include = (Resolve-Path -LiteralPath $Gen9IncludeDirectory).Path
$xg = (Resolve-Path -LiteralPath $DesktopXgLibrary).Path
$header = Join-Path $include 'XDXRStandaloneTraverseShortStackCPU.hlsli'
if (!(Test-Path -LiteralPath $header)) { throw 'The Gen9 CPU traversal header is required.' }
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$install = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$install) { throw 'MSVC x64 build tools are required for the CPU traversal probe.' }
$vcvars = Join-Path $install 'VC/Auxiliary/Build/vcvars64.bat'
$source = Join-Path $PSScriptRoot 'gdkx-cpu-traversal.cpp'
$null = New-Item -ItemType Directory -Path $report
Push-Location -LiteralPath $report
try {
    foreach ($profile in 'O2', 'Od') {
        $exe = "gdkx-cpu-$profile.exe"
        @(
            "@call `"$vcvars`" >nul"
            '@if errorlevel 1 exit /b 1'
            "@cl /nologo /EHsc /std:c++20 /$profile /I `"$include`" `"$source`" /Fe:$exe"
        ) | Set-Content -LiteralPath "build-$profile.cmd" -Encoding ASCII
        cmd /d /c "build-$profile.cmd"
        if ($LASTEXITCODE) { throw "Compiling the Gen9 CPU traversal with /$profile failed ($LASTEXITCODE)." }
        & ".\$exe" $xg | Tee-Object -FilePath "traversal-$profile.log"
        if ($LASTEXITCODE) { throw "The Gen9 CPU traversal with /$profile failed ($LASTEXITCODE)." }
    }
    $different = Compare-Object (Get-Content -LiteralPath 'traversal-O2.log') (Get-Content -LiteralPath 'traversal-Od.log') -SyncWindow 0
    if ($different) { throw 'The traversal results differ between compiler profiles.' }
} finally {
    Pop-Location
}
