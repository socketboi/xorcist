#Requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('Radeon780M', 'RTX4080SUPER')][string]$Adapter,
    [Parameter(Mandatory)][string]$Runtime,
    [Parameter(Mandatory)][string]$Title,
    [Parameter(Mandatory)][string]$Seed,
    [Parameter(Mandatory)][string]$EvidenceRoot,
    [Parameter(Mandatory)][string]$CacheRoot,
    [ValidateSet('Baseline', 'Passes', 'Commands')][string]$Mode = 'Baseline',
    [ValidateRange(1, 10)][int]$Replicates = 3,
    [switch]$Run,
    [switch]$StandApproved
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot/../..").Path
$runtimePath = (Resolve-Path -LiteralPath $Runtime).Path
if ((Split-Path -Leaf $runtimePath) -ne 'xorcist.exe') { throw 'Use the diagnostics xorcist.exe' }

function ExternalPath([string]$Path) {
    $resolved = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path).TrimEnd('\', '/')
    if ($resolved -eq $repo -or $resolved.StartsWith("$repo\", [StringComparison]::OrdinalIgnoreCase)) {
        throw "Use an external path for title files and evidence ($resolved)"
    }
    return $resolved
}

$titlePath = ExternalPath (Resolve-Path -LiteralPath $Title).Path
$seedPath = ExternalPath (Resolve-Path -LiteralPath $Seed).Path
$evidence = ExternalPath $EvidenceRoot
$cacheParent = ExternalPath $CacheRoot
if (!(Test-Path -LiteralPath $titlePath -PathType Leaf) -or !(Test-Path -LiteralPath $seedPath -PathType Container)) {
    throw 'Title must be an executable file and Seed must be a saved data directory'
}
if ($evidence -eq $cacheParent -or $evidence.StartsWith("$cacheParent\", [StringComparison]::OrdinalIgnoreCase) -or
    $cacheParent.StartsWith("$evidence\", [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Use separate roots for the disposable cache and the retained evidence'
}

$adapterName = if ($Adapter -eq 'Radeon780M') { 'Radeon 780M' } else { 'RTX 4080 SUPER' }
$route = '18-28:W,28-32:L,32-46:W,46-50:J,50-66:W'
$warmup = 15
$seconds = 60
$binaryHash = (Get-FileHash -LiteralPath $runtimePath).Hash.ToLowerInvariant()
$cache = Join-Path $cacheParent (Join-Path $Adapter $binaryHash)
$switches = @{
    XORCIST_REQUIRE_HW_GPU = '1'
    XORCIST_FRAMEGEN = '0'
    XORCIST_FRAMEGEN_X = '0'
    XORCIST_MENU_FRAMEGEN = '0'
    XORCIST_FSR_FRAMEGEN = '0'
    XORCIST_PC_FSR = '0'
    XORCIST_PRESENT_ASIDE = '0'
    XORCIST_PRESENT_QUEUE = '0'
    XORCIST_CARD_METER_PIPELINES = $(if ($Mode -eq 'Passes') { '1' } else { '0' })
    XORCIST_GPU_TIMES = $(if ($Mode -eq 'Commands') { '1' } else { '0' })
    XORCIST_RESIDENCY_TRACE = $(if ($Mode -ne 'Baseline') { '1' } else { '0' })
}
$seedFiles = @(Get-ChildItem -LiteralPath $seedPath -File -Recurse -Force | ForEach-Object {
    [ordered]@{ path = [IO.Path]::GetRelativePath($seedPath, $_.FullName).Replace('\', '/')
                sha256 = (Get-FileHash -LiteralPath $_.FullName).Hash.ToLowerInvariant() }
} | Sort-Object { $_.path } -CaseSensitive)
if (!$seedFiles.Count) { throw 'Seed directory is empty' }
$manifest = [ordered]@{
    adapter = $adapterName; mode = $Mode; repeats = $Replicates; runtime_sha256 = $binaryHash
    title_sha256 = (Get-FileHash -LiteralPath $titlePath).Hash.ToLowerInvariant(); seed_files = $seedFiles
    checkout = (git -C $repo rev-parse HEAD); route = $route; warmup_s = $warmup; duration_s = $seconds
    console = 'series-x'; picture = '1440'; fps_cap = 1000; dlss = 'off'; frame_generation = 'off'
    switches = $switches; cache = $cache
}
if (!$Run) { $manifest | ConvertTo-Json -Depth 6; return }
if (!$StandApproved) { throw 'Confirm the free hardware window with the diagnostics owner before using -Run' }

function Assert-FreeStand {
    $names = @('victory.exe', 'xorcist.exe', (Split-Path -Leaf $titlePath))
    $busy = @(Get-CimInstance Win32_Process | Where-Object {
        $_.ProcessId -ne $PID -and ($_.Name -in $names -or
        ($_.Name -match '^(py|python|powershell|pwsh|cmd)\.exe$' -and $_.CommandLine -match
            'runner-story|run-hardware-diagnostics\.ps1|story000-residency\.ps1|play-nvidia\.ps1|PLAY_FRAMEGEN\.cmd'))
    })
    if ($busy.Count) { throw "Hardware stand is busy (PIDs $($busy.ProcessId -join ', '))" }
}

$python = (Get-Command py.exe -CommandType Application -ErrorAction Stop).Source
$mutex = [Threading.Mutex]::new($false, 'Global\XorcistNpuResearch')
$ownsMutex = $false
$old = @{}
try {
    try { $ownsMutex = $mutex.WaitOne(0) }
    catch [Threading.AbandonedMutexException] {
        $ownsMutex = $true
        throw 'The previous research launcher exited without releasing the stand. Check its processes.'
    }
    if (!$ownsMutex) { throw 'The shared Xorcist research stand is occupied' }
    Assert-FreeStand
    & $runtimePath replay --help | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'The selected Xorcist executable has no diagnostics replay command' }
    $started = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
    $series = Join-Path $evidence "$started-$Adapter-$Mode-$PID"
    $null = New-Item -ItemType Directory -Path $series
    $null = New-Item -ItemType Directory -Path $cache -Force
    $config = Join-Path $series 'xorcist.toml'
    '# Gameplay benchmark paths supplied via environment' | Set-Content -LiteralPath $config -Encoding utf8
    $settings = @{
        XORCIST_HOME = (Join-Path $series 'home'); XORCIST_ADAPTER = $adapterName
        XORCIST_CONFIG = $config; XORCIST_GAME_DIR = (Split-Path -Parent $titlePath)
        XORCIST_CACHE_DIR = $cache; XORCIST_DATA_DIR = $seedPath; XORCIST_LOG = 'info'
    }
    foreach ($key in $settings.Keys) {
        $old[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
        [Environment]::SetEnvironmentVariable($key, $settings[$key], 'Process')
    }
    $manifest.driver = @(Get-CimInstance Win32_VideoController | Where-Object Name -Like "*$adapterName*" |
        Select-Object Name, DriverVersion, PNPDeviceID)
    $manifest.os_build = [Environment]::OSVersion.Version.ToString()
    $manifest.cpu = @(Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors)
    if (!$manifest.driver.Count) { throw "Requested adapter $adapterName not reported by Windows" }
    $manifest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath "$series/manifest.json" -Encoding utf8
    for ($i = 1; $i -le $Replicates; $i++) {
        Assert-FreeStand
        $out = Join-Path $series ('run-{0:00}' -f $i)
        $capture = if ($Mode -eq 'Baseline') { 0 } else { 20 }
        $runSwitches = $switches.Clone()
        $runSwitches.XORCIST_BENCH_CSV = Join-Path $out 'present.csv'
        & "$repo/scripts/bench.ps1" -Runtime $runtimePath -Exe $titlePath -Seed $seedPath -Out $out `
            -Label "$Adapter-$Mode-$i" -Dlss off -FrameGen off -PipelineBook off -RayTracing default `
            -CaptureEvery $capture -SampleEvery 0 -Route $route -Warmup $warmup -Seconds $seconds -Switches $runSwitches
        $summary = Get-Content -LiteralPath "$out/summary.json" -Raw | ConvertFrom-Json
        $log = Join-Path $out 'xorcist.log'
        $selected = Select-String -LiteralPath $log -Pattern ('(?=.*host device on the card)(?=.*\badapter=.*' +
            [regex]::Escape($adapterName) + ')') -Quiet
        $fsrActive = Select-String -LiteralPath $log -Pattern 'FSR [34] frame generation: [1-9]\d* presents with it on' -Quiet
        $json = & $python -3 -B "$PSScriptRoot/gameplay_profile.py" --present "$out/present.csv" --log $log `
            --world-window $warmup $seconds
        if ($LASTEXITCODE -ne 0) { throw "Could not analyse Present data in $out" }
        $json | Set-Content -LiteralPath "$out/profile.json" -Encoding utf8
        $profile = ($json -join "`n") | ConvertFrom-Json
        $changed = $switches.Keys | Where-Object { $summary.effective.$_ -ne $switches[$_] }
        if (!$selected -or $summary.crashes -or $summary.exit -ne 'stopped by the script' -or
            !$profile.present.eligible -or $fsrActive -or $summary.framegen.presents_on -or $summary.framegen.frames_shown -or
            $changed -or $summary.effective.XORCIST_NATIVE_1440P -ne '1') {
            throw "Run is ineligible for benchmark comparison. Evidence was retained in $out. Differing switches: $($changed -join ', ')"
        }
        Write-Output $out
    }
} finally {
    foreach ($key in $old.Keys) { [Environment]::SetEnvironmentVariable($key, $old[$key], 'Process') }
    if ($ownsMutex) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
