param(
    [string]$Executable,
    [string]$Config,
    [string]$Adapter,
    [Parameter(ValueFromRemainingArguments)]
    [string[]]$XorcistArguments
)

$ErrorActionPreference = 'Stop'
if (!$Executable) {
    $target = $env:CARGO_TARGET_DIR
    if (!$target) { $target = Join-Path $PSScriptRoot '../target' }
    $Executable = Join-Path $target 'release/xorcist.exe'
}
$Executable = (Resolve-Path -LiteralPath $Executable).Path
$savedConfig = $env:XORCIST_CONFIG
$savedAdapter = $env:XORCIST_ADAPTER
try {
    if ($Config) { $env:XORCIST_CONFIG = (Resolve-Path -LiteralPath $Config).Path }
    if ($Adapter) { $env:XORCIST_ADAPTER = $Adapter }
    if (!$XorcistArguments) { $XorcistArguments = @('--help') }
    & $Executable @XorcistArguments
    exit $LASTEXITCODE
} finally {
    $env:XORCIST_CONFIG = $savedConfig
    $env:XORCIST_ADAPTER = $savedAdapter
}
