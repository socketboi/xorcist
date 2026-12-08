param(
    [Parameter(Mandatory)][string]$OutputDirectory,
    [string]$DesktopSdkBin
)

$ErrorActionPreference = 'Stop'
$output = (New-Item -ItemType Directory -Path $OutputDirectory -Force).FullName
$memoryOptions = @{ OutputDirectory = (Join-Path $output 'memory') }
if ($env:CARGO_TARGET_DIR) { $memoryOptions.CargoTargetDirectory = $env:CARGO_TARGET_DIR }

& (Join-Path $PSScriptRoot 'memory/run.ps1') @memoryOptions
if ($LASTEXITCODE -ne 0) { throw "Memory conformance failed ($LASTEXITCODE)" }
& (Join-Path $PSScriptRoot 'graphics/run.ps1') -OutputDirectory (Join-Path $output 'graphics')

$shaderOptions = @()
if ($DesktopSdkBin) { $shaderOptions = @('--sdk-bin', $DesktopSdkBin) }
& py -3 (Join-Path $PSScriptRoot 'shader/run.py') @shaderOptions
if ($LASTEXITCODE -ne 0) { throw "Shader conformance failed ($LASTEXITCODE)" }
