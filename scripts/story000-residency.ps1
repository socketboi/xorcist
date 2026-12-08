#Requires -Version 7.0
<#
.SYNOPSIS
Runs story000 in an isolated profile with full hardware DXR and captures residency.
.PARAMETER ProfileSnapshot
External directory containing profile.json and 7952987A. The manifest contains
titleId and a files array with each path relative to 7952987A and its SHA-256.
Each launch checks the copies and lets the title modify only the run directory.
.PARAMETER Route
World-relative input schedule, either a literal or a file. When omitted, the
launcher uses camera.route from the profile snapshot if present.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Runtime,
    [Parameter(Mandatory)][string]$Title,
    [Parameter(Mandatory)][string]$EvidenceRoot,
    [string]$Adapter = 'Radeon 780M',
    [ValidateSet('series-s', 'series-x')][string]$Console = 'series-s',
    [string]$Revision,
    [string]$SettingsFile,
    [string]$ProfileSnapshot,
    [string]$Route,
    [switch]$Direct,
    [switch]$ProfileKeys,
    [ValidateRange(1, 600)][int]$ProfileKeysDelaySeconds = 60,
    [switch]$NoDebugLayer,
    [ValidateRange(1, 120)][int]$TimeoutMinutes = 15
)
$ErrorActionPreference = 'Stop'
$runtimePath = (Resolve-Path -LiteralPath $Runtime).Path
$titlePath = (Resolve-Path -LiteralPath $Title).Path
$evidence = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($EvidenceRoot)
$repo = [IO.Path]::TrimEndingDirectorySeparator((Resolve-Path -LiteralPath "$PSScriptRoot/..").Path)
if ($evidence -eq $repo -or $evidence.StartsWith("$repo$([IO.Path]::DirectorySeparatorChar)", [StringComparison]::OrdinalIgnoreCase)) {
    throw 'EvidenceRoot must be outside the repository'
}
if ($ProfileSnapshot -and $SettingsFile) {
    throw 'ProfileSnapshot and SettingsFile cannot be used together'
}
$run = Join-Path $evidence ('story000-' + (Get-Date -Format 'yyyyMMdd-HHmmssfff'))
foreach ($folder in 'home', 'data', 'cache', 'frames') {
    New-Item -ItemType Directory -Path (Join-Path $run $folder) | Out-Null
}
if ($SettingsFile) {
    $settings = (Resolve-Path -LiteralPath $SettingsFile).Path
    $folder = Join-Path $run 'data/7952987A/storage/settings'
    New-Item -ItemType Directory -Path $folder | Out-Null
    Copy-Item -LiteralPath $settings -Destination (Join-Path $folder 'settings.xml')
    (Get-FileHash -LiteralPath $settings).Hash | Set-Content -LiteralPath "$run/settings.sha256"
}
$profileManifestHash = $null
if ($ProfileSnapshot) {
    $profileRoot = (Resolve-Path -LiteralPath $ProfileSnapshot).Path
    $manifestPath = Join-Path $profileRoot 'profile.json'
    $profileManifestHash = (Get-FileHash -LiteralPath $manifestPath).Hash
    $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
    if ($manifest.titleId -ne '7952987A' -or !$manifest.files) {
        throw 'Expected a non-empty profile for title 7952987A'
    }
    $paths = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($file in $manifest.files) {
        $relative = ([string]$file.path).Replace('\', '/')
        if ($relative -notmatch '^(saves|storage/settings)/[a-z0-9._~ -]+(/[a-z0-9._~ -]+)*$' -or
            ($relative -split '/' | Where-Object { $_ -match '[ .]$' }) -or
            !$paths.Add($relative) -or $file.sha256 -notmatch '^[a-f0-9]{64}$') {
            throw "Invalid profile entry: $relative"
        }
        $source = Join-Path $profileRoot "7952987A/$relative"
        $destination = Join-Path $run "data/7952987A/$relative"
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $destination) | Out-Null
        Copy-Item -LiteralPath $source -Destination $destination
        if ((Get-FileHash -LiteralPath $destination).Hash -ne $file.sha256) {
            throw "Profile hash mismatch: $relative"
        }
        (Get-Item -LiteralPath $destination).IsReadOnly = $false
    }
    if (!$Route -and (Test-Path -LiteralPath "$profileRoot/camera.route" -PathType Leaf)) {
        $Route = "$profileRoot/camera.route"
    }
}

$routeKeys = $null
if ($Route) {
    $routeText = if (Test-Path -LiteralPath $Route -PathType Leaf) { Get-Content -LiteralPath $Route -Raw } else { $Route }
    $entries = @($routeText -split "`r?`n" | ForEach-Object { ($_ -replace '#.*$', '') -split ',' } |
        ForEach-Object { $_.Trim() } | Where-Object { $_ })
    foreach ($entry in $entries) {
        if ($entry -notmatch '^\d+(\.\d+)?(-\d+(\.\d+)?)?:\w+$') {
            throw "Expected <seconds>:<key> or <from>-<to>:<key>, got '$entry'"
        }
    }
    $routeKeys = $entries -join ','
}
$gameFolder = Split-Path -Parent $titlePath
@(
    '[paths]'
    "game_dir = $(ConvertTo-Json -InputObject $gameFolder -Compress)"
    "cache_dir = $(ConvertTo-Json -InputObject "$run/cache" -Compress)"
    "data_dir = $(ConvertTo-Json -InputObject "$run/data" -Compress)"
) | Set-Content -LiteralPath "$run/xorcist.toml" -Encoding utf8
New-Item -ItemType File -Path "$run/keys.txt" | Out-Null

$environment = [ordered]@{
    VICTORY_ADAPTER = $Adapter
    VICTORY_REQUIRE_HW_GPU = '1'
    VICTORY_WARP = '0'
    VICTORY_HW_RT = '1'
    VICTORY_HW_RT_LIFT = '1'
    VICTORY_BVH_MISS = '0'
    VICTORY_BVH_NO_HIT = '0'
    VICTORY_RT_RESOLVE = '1'
    VICTORY_ACTIVATE_RAYS = '1'
    VICTORY_WATER_LIGHT = '1'
    VICTORY_RT_SKIP_DEAD = '0'
    VICTORY_RT_SKIP_GATHER_COPY = '0'
    VICTORY_DLSS = '0'
    VICTORY_FRAMEGEN = '0'
    VICTORY_FRAMEGEN_X = '0'
    VICTORY_FSR_FRAMEGEN = '0'
    VICTORY_PIPELINE_WAIT_ALL = '1'
    VICTORY_PIPELINE_COMPUTE_WAIT = '1'
    VICTORY_PIPELINE_COMPUTE_WAIT_MS = '20000'
    VICTORY_PIPELINE_WAIT_MS = '20000'
    VICTORY_SCREEN_WAIT_MS = '20000'
    VICTORY_HELD_FRAME_MS = '0'
    VICTORY_LOG = 'info'
    VICTORY_LOG_SYNC = '1'
    VICTORY_CARD_LEDGER = '1'
    VICTORY_MEMORY_REPORT = '1'
    VICTORY_MEMORY_TRACE = '1'
    VICTORY_RESIDENCY_TRACE = '1'
    VICTORY_BENCH_CSV = "$run/present.csv"
    VICTORY_CAPTURE = "$run/frames"
    VICTORY_CAPTURE_ON_REQUEST = '1'
    VICTORY_CAPTURE_REQUEST_ONLY = '1'
    VICTORY_KEYS_FILE = "$run/keys.txt"
    VICTORY_HOME = "$run/home"
    VICTORY_CONFIG = "$run/xorcist.toml"
}
if ($Direct) {
    $environment.VICTORY_THIN = '0'
    $environment.VICTORY_ASYNC_SUBMIT = '0'
} else {
    $environment.VICTORY_THIN = '1'
    $environment.VICTORY_RELAY = '2'
    $environment.VICTORY_ASYNC_SUBMIT = '1'
    $environment.VICTORY_LATE_WAIT = '3'
}
if (!$NoDebugLayer) {
    $environment.VICTORY_D3D12_DEBUG = '1'
}
if ($routeKeys) {
    $environment.VICTORY_KEYS = $routeKeys
    $environment.VICTORY_KEYS_FROM = 'world'
}
$titleArgs = @('run', $titlePath, '--console', $Console, '--execute')
[ordered]@{
    revision = $Revision
    profileManifestSha256 = $profileManifestHash
    executable = $runtimePath
    executableSha256 = (Get-FileHash -LiteralPath $runtimePath).Hash
    arguments = $titleArgs
    environment = $environment
} | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath "$run/inputs.json"

$info = [Diagnostics.ProcessStartInfo]::new($runtimePath)
$info.WorkingDirectory = $run
$info.UseShellExecute = $false
$info.RedirectStandardOutput = $true
$info.RedirectStandardError = $true
foreach ($arg in $titleArgs) {
    $info.ArgumentList.Add($arg)
}
foreach ($key in @($info.Environment.Keys)) {
    if ($key -match '^(VICTORY|XORCIST)_') {
        [void]$info.Environment.Remove($key)
    }
}
foreach ($entry in $environment.GetEnumerator()) {
    $info.Environment[$entry.Key] = $entry.Value
}

Write-Host "Evidence directory $run"
$process = [Diagnostics.Process]::Start($info)
$process.Id | Set-Content -LiteralPath "$run/pid.txt"
$stdout = [IO.FileStream]::new("$run/stdout.log", 'Create', 'Write', 'ReadWrite')
$stderr = [IO.FileStream]::new("$run/stderr.log", 'Create', 'Write', 'ReadWrite')
$copies = @($process.StandardOutput.BaseStream.CopyToAsync($stdout), $process.StandardError.BaseStream.CopyToAsync($stderr))
$timer = [Diagnostics.Stopwatch]::StartNew()
$sentKeys = $false
try {
    while (!$process.WaitForExit(2000)) {
        $stdout.Flush()
        $stderr.Flush()
        if ($ProfileKeys -and !$sentKeys -and $timer.Elapsed.TotalSeconds -ge $ProfileKeysDelaySeconds) {
            @('Y 0.4', 'Enter 0.4 3') | Add-Content -LiteralPath "$run/keys.txt" -Encoding ascii
            $sentKeys = $true
        }
        if ($timer.Elapsed.TotalMinutes -ge $TimeoutMinutes) {
            'Stopped by run timeout' | Set-Content -LiteralPath "$run/outcome.txt"
            if (!$process.HasExited) { $process.Kill() }
            break
        }
    }
    $process.WaitForExit()
    [Threading.Tasks.Task]::WaitAll([Threading.Tasks.Task[]]$copies)
    $process.ExitCode | Set-Content -LiteralPath "$run/exit-code.txt"
} finally {
    $stdout.Dispose()
    $stderr.Dispose()
    $process.Dispose()
}
$ansi = '\x1b\[[0-?]*[ -/]*[@-~]'
Get-Content -LiteralPath "$run/stderr.log" |
    Where-Object { $_ -match 'residency sample|residency API refused|card ledger, frame|card ledger kinds' } |
    ForEach-Object { $_ -replace $ansi, '' } |
    Set-Content -LiteralPath "$run/residency.log"
Write-Host "Runtime exit $((Get-Content -LiteralPath "$run/exit-code.txt"))"
