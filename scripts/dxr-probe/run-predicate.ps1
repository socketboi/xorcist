param(
    [Parameter(Mandatory = $true)][string]$ReportDirectory,
    [string]$BuildDirectory = $PSScriptRoot,
    [string]$Adapter = 'Radeon 780M',
    [switch]$DebugLayer,
    [switch]$GpuGenerated,
    [switch]$MappedTexture
)

$ErrorActionPreference = 'Stop'
$report = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ReportDirectory)
if (Test-Path -LiteralPath $report) { throw 'Choose a new report directory.' }
$exe = (Resolve-Path -LiteralPath (Join-Path $BuildDirectory 'dxr-probe.exe')).Path
if ($GpuGenerated -and $MappedTexture) { throw 'Choose one probe mode.' }
$shaderName = if ($MappedTexture) { 'PredicateTexture.dxil' } elseif ($GpuGenerated) {
    'PredicateGpu.dxil'
} else { 'PredicateMatrix.dxil' }
$shader = (Resolve-Path -LiteralPath (Join-Path $BuildDirectory $shaderName)).Path
New-Item -ItemType Directory -Path $report | Out-Null
$case = if ($MappedTexture) { 'predicate-texture' } elseif ($GpuGenerated) {
    'predicate-gpu'
} else { 'predicate-matrix' }
$arguments = @($case, $shader, $Adapter)
if ($DebugLayer) { $arguments += '--debug' }
[ordered]@{
    executable = $exe
    arguments = $arguments
    sha256 = @(Get-FileHash -LiteralPath $exe,$shader)
    windows = (Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, BuildNumber)
    cpu = @(Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors)
} | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $report 'command.json') -Encoding UTF8

$log = Join-Path $report 'predication.jsonl'
$stderr = Join-Path $report 'predication.stderr.log'
$ErrorActionPreference = 'Continue'
$PSNativeCommandUseErrorActionPreference = $false
try {
    & $exe @arguments > $log 2> $stderr
    $code = $LASTEXITCODE
} finally {
    $ErrorActionPreference = 'Stop'
}

function Percentile($Values, [double]$Fraction) {
    $sorted = @($Values | Sort-Object)
    return $sorted[[Math]::Ceiling($sorted.Count * $Fraction) - 1]
}

$rows = @(Get-Content -LiteralPath $log | ForEach-Object { ConvertFrom-Json $_ } | Where-Object case -eq $case)
if ($rows.Count) {
    $groups = if ($GpuGenerated -or $MappedTexture) { $rows | Group-Object variant } else {
        $rows | Group-Object queue, operation, source, fresh, flights
    }
    $summary = foreach ($group in $groups) {
        $config = $group.Group[0]
        # Exclude the first complete predicate sequence from the timing.
        $timed = @($group.Group | Where-Object { $_.sample -ge 5 })
        $entry = [ordered]@{
            rows = $group.Count
            failures = @($group.Group | Where-Object { !$_.match }).Count
            recordP50Us = Percentile $timed.recordUs 0.5
            recordP95Us = Percentile $timed.recordUs 0.95
            submitP50Us = Percentile $timed.submitUs 0.5
            submitP95Us = Percentile $timed.submitUs 0.95
            gpuP50Us = Percentile $timed.gpuUs 0.5
            gpuP95Us = Percentile $timed.gpuUs 0.95
        }
        if ($GpuGenerated -or $MappedTexture) {
            $entry.variant = $config.variant
            $entry.controlFailures = @($group.Group | Where-Object { !$_.controlMatch }).Count
            if ($MappedTexture) {
                $entry.untouchedFailures = @($group.Group | Where-Object { $_.untouchedMismatches -ne 0 }).Count
            }
        } else {
            $entry.queue = $config.queue
            $entry.operation = $config.operation
            $entry.source = $config.source
            $entry.fresh = $config.fresh
            $entry.flights = $config.flights
            $entry.visibilityFailures = @($group.Group | Where-Object { $_.visible -cne $_.input }).Count
        }
        [pscustomobject]$entry
    }
    $summary | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath (Join-Path $report 'ab.json') -Encoding UTF8
    if ($MappedTexture -and (-not (Get-Content -LiteralPath $stderr | Where-Object { $_ -match '^D3D12 (?!1328\b)\d+:' }))) {
        # Eligibility applies only to this typed UAV, remap and replay
        # fixture. A truncated run or modified neighbour disqualifies it.
        $eligible = @($summary | Where-Object {
            $_.rows -eq 40 -and !$_.failures -and !$_.controlFailures -and !$_.untouchedFailures
        } | Select-Object -ExpandProperty variant)
        if ($code -in 0,1 -and $summary.Count -eq 4) {
            @{ qualified = $eligible; scope = 'mapped R8G8B8A8_UINT mip and slice fixture' } |
                ConvertTo-Json | Set-Content -LiteralPath (Join-Path $report 'qualified.json') -Encoding UTF8
        }
    }
}
Write-Host "Probe exit $code. Report in $report"
exit $code
