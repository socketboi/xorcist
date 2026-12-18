[CmdletBinding(DefaultParameterSetName = 'Preflight')]
param(
    [Parameter(Mandatory)]
    [string]$LegacyDirectory,
    [Parameter(Mandatory)]
    [string]$IronEnvironment,
    [Parameter(Mandatory, ParameterSetName = 'Run')]
    [string]$OutputRoot,
    [Parameter(Mandatory, ParameterSetName = 'Run')]
    [switch]$StandApproved,
    [Parameter(ParameterSetName = 'Preflight')]
    [switch]$Preflight,
    [Parameter(ParameterSetName = 'Run')]
    [switch]$IncludeTransferBaseline,
    [Parameter(ParameterSetName = 'Run')]
    [string]$DetileFixtures,
    [Parameter(ParameterSetName = 'Run')]
    [string]$DetileArtifacts,
    [Parameter(ParameterSetName = 'Run')]
    [string]$PsnrArtifacts,
    [Parameter(ParameterSetName = 'Run')]
    [string]$ReplayBinary,
    [Parameter(ParameterSetName = 'Run')]
    [string]$ReplayCapture,
    [Parameter(ParameterSetName = 'Run')]
    [string]$ReplayExpectedPng,
    [Parameter(ParameterSetName = 'Run')]
    [string]$ReplayCommand,
    [Parameter(ParameterSetName = 'Run')]
    [string]$ResidentNpuArtifact,
    [Parameter(ParameterSetName = 'Run')]
    [string[]]$BulkArtifacts,
    [string[]]$Case,
    [ValidateRange(5, 60)]
    [int]$Iterations = 20,
    [ValidateRange(1, 120)]
    [int]$Draws = 12,
    [string[]]$GameplayProcessName = @('xorcist', 'victory')
)

$ErrorActionPreference = 'Stop'
$legacy = (Resolve-Path -LiteralPath $LegacyDirectory).ProviderPath
$iron = (Resolve-Path -LiteralPath $IronEnvironment).ProviderPath
$scriptPath = Join-Path $PSScriptRoot 'psnr.py'
foreach ($file in @('xorcist_npu_bench_v7.py', 'xorcist_npu_gemm_v8.py', 'xorcist_npu_v9.py')) {
    if (-not (Test-Path -LiteralPath (Join-Path $legacy $file) -PathType Leaf)) {
        throw "Missing local experiment source $file"
    }
}

function Assert-FreeStand {
    $diagnostics = @(Get-CimInstance Win32_Process | Where-Object {
        ($_.Name -replace '\.exe$', '') -in $GameplayProcessName -or
        ($_.Name -match '^(py|python|powershell|pwsh|cmd)\.exe$' -and
         $_.CommandLine -match 'runner-story|run-hardware-diagnostics\.ps1|play-nvidia\.ps1|PLAY_FRAMEGEN\.cmd')
    })
    if ($diagnostics.Count -gt 0) {
        throw "Gameplay or graphics diagnostics detected on the stand (PIDs $($diagnostics.ProcessId -join ', '))."
    }
}

Assert-FreeStand
if ($PSCmdlet.ParameterSetName -eq 'Preflight') {
    Write-Output 'Preflight checked local sources and visible gameplay processes. Hardware execution requires stand approval.'
    return
}
if (-not $StandApproved) {
    throw 'Coordinate the hardware window with the gameplay diagnostics owner before running.'
}

$mutex = [System.Threading.Mutex]::new($false, 'Global\XorcistNpuResearch')
$ownsMutex = $false
try {
    try { $ownsMutex = $mutex.WaitOne(0) }
    catch [System.Threading.AbandonedMutexException] {
        $ownsMutex = $true
        throw 'A previous research launcher exited without releasing the stand. Check that its test process has exited.'
    }
    if (-not $ownsMutex) { throw 'Another Xorcist NPU research launcher holds the stand.' }

    . $iron
    $python = (Get-Command python.exe -CommandType Application -TotalCount 1).Source
    $root = (Resolve-Path -LiteralPath $OutputRoot).ProviderPath
    $probe = if ($ResidentNpuArtifact) { 'resident-replay' } elseif ($BulkArtifacts) { 'bulk' } else { 'psnr' }
    $name = "$probe-" + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ') + '-' + $PID
    $out = Join-Path $root $name
    if ($ResidentNpuArtifact) {
        if ($BulkArtifacts -or $DetileFixtures -or $DetileArtifacts -or $PsnrArtifacts -or $IncludeTransferBaseline -or $Case) {
            throw 'Run the resident replay separately from transport and compute probes.'
        }
        if (-not ($ReplayBinary -and $ReplayCapture -and $ReplayExpectedPng -and $ReplayCommand)) {
            throw 'Specify a replay binary, complete capture, known PNG SHA-256 and submission:list:command.'
        }
        $benchArgs = @((Join-Path $PSScriptRoot 'resident_replay.py'), '--stand-approved', '--legacy', $legacy,
                       '--out', $out, '--iterations', $Iterations, '--artifact', $ResidentNpuArtifact,
                       '--xorcist', $ReplayBinary, '--capture', $ReplayCapture,
                       '--expected-png', $ReplayExpectedPng, '--command', $ReplayCommand)
    } elseif ($BulkArtifacts) {
        if ($DetileFixtures -or $DetileArtifacts -or $PsnrArtifacts -or $ReplayBinary -or
            $ReplayCapture -or $ReplayExpectedPng -or $ReplayCommand -or $IncludeTransferBaseline) {
            throw 'Run the bulk transport probe separately from the detile, PSNR and replay tests.'
        }
        $benchArgs = @((Join-Path $PSScriptRoot 'bulk_stream.py'), '--stand-approved', '--legacy', $legacy,
                       '--out', $out, '--iterations', $Iterations)
        foreach ($artifact in $BulkArtifacts) { $benchArgs += @('--artifacts', $artifact) }
    } elseif ($DetileFixtures -or $DetileArtifacts -or $PsnrArtifacts -or $ReplayBinary -or
        $ReplayCapture -or $ReplayExpectedPng -or $ReplayCommand) {
        if (-not ($DetileFixtures -and $DetileArtifacts -and $PsnrArtifacts)) {
            throw 'The compact experiment requires detile fixtures and both AIE artifact directories.'
        }
        $benchArgs = @((Join-Path $PSScriptRoot 'round2.py'), '--stand-approved', '--legacy', $legacy,
                       '--out', $out, '--iterations', $Iterations, '--fixtures', $DetileFixtures,
                       '--detile-artifacts', $DetileArtifacts, '--psnr-artifacts', $PsnrArtifacts)
        if ($ReplayBinary -or $ReplayCapture -or $ReplayExpectedPng -or $ReplayCommand) {
            if (-not ($ReplayBinary -and $ReplayCapture -and $ReplayExpectedPng -and $ReplayCommand)) {
                throw 'Specify a replay binary, capture, known PNG SHA-256 and submission:list:command.'
            }
            $benchArgs += @('--xorcist', $ReplayBinary, '--capture', $ReplayCapture,
                            '--expected-png', $ReplayExpectedPng, '--command', $ReplayCommand)
        }
    } else {
        $benchArgs = @($scriptPath, '--stand-approved', '--legacy', $legacy, '--out', $out,
                       '--iterations', $Iterations, '--draws', $Draws)
        foreach ($shape in $Case) { $benchArgs += @('--case', $shape) }
    }

    Assert-FreeStand
    & $python -B @benchArgs
    if ($LASTEXITCODE -ne 0) { throw "Research probe exited with code $LASTEXITCODE. Check $out." }
    $result = Get-Content -LiteralPath (Join-Path $out 'results.json') -Raw | ConvertFrom-Json
    if ($result.status -ne 'PASS') { throw "Research probe has no passing result in $out." }

    Get-CimInstance Win32_PnPSignedDriver | Where-Object { $_.DeviceID -match 'VEN_1022&DEV_1502|VEN_1002' } |
        Select-Object DeviceName, DriverVersion, DriverDate |
        ConvertTo-Json -AsArray | Set-Content -LiteralPath (Join-Path $out 'drivers.json') -Encoding utf8

    if ($IncludeTransferBaseline) {
        Assert-FreeStand
        $savedTemp = $env:TEMP
        $savedTmp = $env:TMP
        try {
            # V9 creates its own evidence directory under the process temp directory.
            $env:TEMP = $out
            $env:TMP = $out
            & $python -B (Join-Path $legacy 'xorcist_npu_v9.py') --mode int8 --stage pipeline --iters 20 --pipeline-repeats 5
            if ($LASTEXITCODE -ne 0) { throw "V9 transfer probe exited with code $LASTEXITCODE. Check $out." }
        } finally {
            $env:TEMP = $savedTemp
            $env:TMP = $savedTmp
        }
    }
    Assert-FreeStand
} finally {
    if ($ownsMutex) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
