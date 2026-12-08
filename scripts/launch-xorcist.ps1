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
$savedConfig = $env:VICTORY_CONFIG
$savedAdapter = $env:VICTORY_ADAPTER
try {
    if ($Config) { $env:VICTORY_CONFIG = (Resolve-Path -LiteralPath $Config).Path }
    if ($Adapter) { $env:VICTORY_ADAPTER = $Adapter }
    if (!$XorcistArguments) { $XorcistArguments = @('--help') }
    & $Executable @XorcistArguments
    exit $LASTEXITCODE
} finally {
    $env:VICTORY_CONFIG = $savedConfig
    $env:VICTORY_ADAPTER = $savedAdapter
}
