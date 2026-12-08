param(
    [Parameter(Mandatory = $true)][string]$ReportDirectory,
    [Parameter(Mandatory = $true)][ValidateNotNullOrEmpty()][string]$Adapter,
    [string]$DxcDirectory,
    [switch]$Frontier
)

$ErrorActionPreference = 'Stop'
$report = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ReportDirectory)
if (Test-Path -LiteralPath $report) { throw 'Choose a new report directory to preserve previous runs.' }
$build = Join-Path $report 'build'
& (Join-Path $PSScriptRoot 'build.ps1') -OutputDirectory $build -DxcDirectory $DxcDirectory
$exe = Join-Path $build 'dxr-probe.exe'

$machine = [ordered]@{
    commit = (git -C $PSScriptRoot rev-parse HEAD)
    adapter = $Adapter
    processors = @(Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors)
    videoControllers = @(Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, PNPDeviceID)
    windows = (Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, BuildNumber, TotalVisibleMemorySize)
    dxc = (Get-Content -LiteralPath (Join-Path $build 'DXC.txt') -Raw).Trim()
    sources = @(Get-FileHash -LiteralPath (Join-Path $PSScriptRoot 'probe.cpp'), (Join-Path $PSScriptRoot 'wave.hlsl') |
        Select-Object @{n='file';e={Split-Path $_.Path -Leaf}}, Hash)
}
$machine | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $report 'machine.json') -Encoding UTF8

$baseline = $null
$baselineName = $null
$results = @()
$variant = if ($Frontier) { 'Frontier' } else { 'Wave' }
foreach ($width in 64, 32) {
    foreach ($profile in 'O3', 'Od') {
        $name = "$variant$width-$profile"
        $shader = Join-Path $build "$name.dxil"
        $log = Join-Path $report "$name.jsonl"
        $err = Join-Path $report "$name.stderr.log"
        $arguments = @("$($variant.ToLowerInvariant())$width", $shader, $Adapter)
        Set-Content -LiteralPath (Join-Path $report "$name.command.json") -Value (
            @{ executable = $exe; arguments = $arguments } | ConvertTo-Json) -Encoding UTF8
        $ErrorActionPreference = 'Continue'
        try {
            & $exe @arguments > $log 2> $err
            $status = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = 'Stop'
        }
        $records = @(Get-Content -LiteralPath $log | ForEach-Object { ConvertFrom-Json -InputObject $_ })
        if ($status -eq 3 -and $records.Count -eq 2 -and $records[-1].status -eq 'UNSUPPORTED' -and
            ($width -lt $records[0].waveMin -or $width -gt $records[0].waveMax)) {
            $results += [ordered]@{
                case = $name
                requestedWidth = $width
                sha256 = (Get-FileHash -LiteralPath $shader).Hash
                status = 'UNSUPPORTED'
            }
            Write-Host "$name UNSUPPORTED"
            continue
        }
        if ($status -ne 0) { throw "$name exited $status. See $log and $err." }
        $rows = @($records | Where-Object { $_.case -eq 'wave' })
        if ($rows.Count -ne 512 -or $records[-1].status -ne 'PASS') { throw "$name has incomplete readback." }
        for ($i = 0; $i -lt $rows.Count; ++$i) {
            $row = $rows[$i]
            if (!$row.match -or $row.width -ne $width -or $row.actual.Count -ne 64 -or
                $row.group * 64 + $row.lane -ne $i -or [Convert]::ToUInt32($row.actual[10], 16) -ne $width) {
                throw "$name invalid readback at row $i."
            }
            if ($baseline) {
                for ($word = 0; $word -lt 64; ++$word) {
                    if ($word -ne 10 -and $row.actual[$word] -cne $baseline[$i].actual[$word]) {
                        throw "$name differs from $baselineName at row $i, word $word."
                    }
                }
            }
        }
        if (!$baseline) {
            $baseline = $rows
            $baselineName = $name
        }
        $results += [ordered]@{
            case = $name
            observedWidth = $width
            comparedLanes = $rows.Count
            comparedWordsPerLane = 63
            sha256 = (Get-FileHash -LiteralPath $shader).Hash
            status = 'PASS'
        }
        Write-Host "$name PASS ($($rows.Count) lanes)"
    }
}
$results | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $report 'ab.json') -Encoding UTF8
if (!$baseline) { throw 'The adapter does not support either requested wave width.' }
