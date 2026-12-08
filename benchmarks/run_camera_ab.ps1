[CmdletBinding(DefaultParameterSetName = 'Experiment')]
param(
    [Parameter(Mandatory)][string]$Binary,
    [Parameter(Mandatory)][string]$Game,
    [Parameter(Mandatory)][string]$Seed,
    [Parameter(Mandatory)][string]$Cache,
    [Parameter(Mandatory)][string]$Config,
    [Parameter(Mandatory)][string]$Streamline,
    [Parameter(Mandatory)][string]$PresentMon,
    [Parameter(Mandatory)][string]$Output,
    [Parameter(Mandatory, ParameterSetName = 'Experiment')][ValidatePattern('^VICTORY_[A-Z0-9_]+$')][string]$SwitchName,
    [Parameter(Mandatory, ParameterSetName = 'Experiment')][ValidatePattern('^[0-9]+$')][string]$ControlValue,
    [Parameter(Mandatory, ParameterSetName = 'Experiment')][ValidatePattern('^[0-9]+$')][string]$CandidateValue,
    [Parameter(Mandatory, ParameterSetName = 'Profile')][switch]$GpuPassProfile,
    [Parameter(Mandatory, ParameterSetName = 'Capture')][switch]$WorkloadCapture,
    [Parameter(ParameterSetName = 'Capture')][string]$Nsight,
    [Parameter(ParameterSetName = 'Capture')][switch]$WprSystem,
    [switch]$KeyboardInput,
    [string]$Python = 'python',
    [ValidateRange(1,10)][int]$PairCount = 2,
    [int]$TargetFps = 30,
    [int]$PresentMonUtcOffsetMinutes = 360
)

$ErrorActionPreference = 'Stop'
if ($PSCmdlet.ParameterSetName -eq 'Experiment' -and $ControlValue -eq $CandidateValue) { throw 'A and B require distinct values' }
if ($Nsight) { $Nsight = (Resolve-Path -LiteralPath $Nsight).ProviderPath }
if ($Nsight -and $WprSystem) { throw 'Collect Nsight and WPR in separate diagnostic runs' }
foreach ($key in 'Binary','Game','Seed','Cache','Config','Streamline','PresentMon') {
    Set-Variable $key (Resolve-Path -LiteralPath (Get-Variable $key -ValueOnly)).ProviderPath
}
& $Python -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)'
if ($LASTEXITCODE -ne 0) { throw 'Set -Python to an installed Python 3.9 or later interpreter' }
if (Test-Path -LiteralPath $Output) { throw "Output path already exists: $Output" }
$Output = (New-Item -ItemType Directory -Path $Output).FullName
$analyzer = Join-Path $PSScriptRoot 'analyze_presents.py'

function Copy-Tree($source, $destination) {
    if (!(Test-Path -LiteralPath $source -PathType Container)) { throw "Missing input: $source" }
    robocopy.exe $source $destination /E /COPY:DAT /R:1 /W:1 /NP /NFL /NDL /NJH /NJS | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "Copy failed ($LASTEXITCODE): $source" }
}

$common = @{
    VICTORY_WINDOW_MAX='1920x1080'; VICTORY_FULLSCREEN='1'; VICTORY_VIEW_READ_WINDOW='1'
    VICTORY_NO_MIRROR='1'; VICTORY_OFF_LINE='1'; VICTORY_SUBMIT_CORE_ALONE='1'
    VICTORY_WIDE_THREADS='12'; VICTORY_CARD_STEPS='2'; VICTORY_SUBMIT_SPLIT='1'
    VICTORY_FRAMEGEN='0'; VICTORY_FRAMEGEN_X='0'; VICTORY_FSR_FRAMEGEN='0'
    VICTORY_QUERIES='0'; VICTORY_ASK_FIRST='0'; VICTORY_HW_RT='0'; VICTORY_RAYMISS_KEEP='1'
    VICTORY_EXACT64='7168dd781ca7efb9+34992f2b65a789a5+71883e40620a567a'
    VICTORY_CARD_METER='0'; VICTORY_CARD_METER_PIPELINES='0'; VICTORY_CARD_TIMES='0'
    VICTORY_GUARD_MERGE='0'; VICTORY_GUARD_REST='3000'; VICTORY_FRONT_RANGE_SPLIT='0'
    VICTORY_PREPARED_FRONT_STEPS='0'; VICTORY_QUEUE_HEAD_REUSE='0'
    VICTORY_LOG='warn,victory_gpu::host=info,victory_gpu::streamline=info,victory_hle::modules::xmem=info'
    VICTORY_KEYS='40-73:L'; VICTORY_KEYS_FROM='world'; VICTORY_CAPTURE_ON_REQUEST='1'
    VICTORY_CAPTURE_REQUEST_ONLY='1'
}
$captureAt = 73
$managedSwitches = @('VICTORY_CAPTURE','VICTORY_INPUT_REPLAY','VICTORY_KEYS_FILE','VICTORY_BENCH_CSV',
    'VICTORY_HOME','VICTORY_GAME_DIR','VICTORY_DATA_DIR','VICTORY_CACHE_DIR','VICTORY_CONFIG','VICTORY_STREAMLINE_DIR',
    'VICTORY_CONTROLS','VICTORY_MNK','VICTORY_MOUSE_STICK','VICTORY_MOUSE_CAPTURE')
if ($WorkloadCapture) {
    $captureAt = if ($Nsight) { 73 } else { 112 }
    $common['VICTORY_KEYS'] = "40-${captureAt}:L"
    $common['VICTORY_LOG'] += ',victory_gpu::timeline=info,victory_gpu::replay=info'
} elseif ($GpuPassProfile) {
    $captureAt = 170
    $common['VICTORY_KEYS'] = "40-${captureAt}:L"
    $common['VICTORY_CARD_METER'] = '1'
    $common['VICTORY_CARD_TIMES'] = '1'
    $common['VICTORY_LOG'] += ',victory_gpu::cardmeter=info'
} elseif ($SwitchName -in $managedSwitches -or ($common.ContainsKey($SwitchName) -and
        $SwitchName -notin @('VICTORY_SUBMIT_SPLIT','VICTORY_PREPARED_FRONT_STEPS','VICTORY_QUEUE_HEAD_REUSE'))) {
    throw "Cannot override scenario setting: $SwitchName"
}
$stopAt = $captureAt + 7
if (!$KeyboardInput) {
    $common.Remove('VICTORY_KEYS')
    $common.Remove('VICTORY_KEYS_FROM')
    $common['VICTORY_CONTROLS'] = 'gamepad'
    $common['VICTORY_MNK'] = '0'
    $common['VICTORY_MOUSE_STICK'] = '0'
    $common['VICTORY_MOUSE_CAPTURE'] = '0'
}

$settingsPath = 'storage/settings/settings.xml'
$settingsHash = (Get-FileHash -LiteralPath (Join-Path $Seed $settingsPath)).Hash
$binaryHash = (Get-FileHash -LiteralPath $Binary).Hash
$configHash = (Get-FileHash -LiteralPath $Config).Hash
$environmentNames = @('LOCALAPPDATA','TEMP','TMP','VICTORY_HOME','VICTORY_GAME_DIR',
    'VICTORY_DATA_DIR','VICTORY_CACHE_DIR','VICTORY_CONFIG','VICTORY_STREAMLINE_DIR')
$environmentBefore = @{}
foreach ($name in $environmentNames) { $environmentBefore[$name] = [Environment]::GetEnvironmentVariable($name) }

$trials = if ($WorkloadCapture) {
    @{ label = 'workload'; value = $null }
} elseif ($GpuPassProfile) {
    @{ label = 'gpu-profile'; value = $null }
} else {
    $values = @{ A = $ControlValue; B = $CandidateValue }
    for ($pair = 1; $pair -le $PairCount; $pair++) {
        $order = if ($pair % 2 -eq 1) { 'A', 'B' } else { 'B', 'A' }
        foreach ($side in $order) {
            @{ label = "$side$pair"; value = $values[$side] }
        }
    }
}
$failures = @()
foreach ($trial in $trials) {
    if (Get-Process victory,anyxboxx -ErrorAction SilentlyContinue) { throw 'Another game is running' }
    if ((Get-FileHash -LiteralPath $Binary).Hash -ne $binaryHash -or (Get-FileHash -LiteralPath $Config).Hash -ne $configHash) {
        throw 'Binary or config changed between trials'
    }
    $arm = $trial.label
    $run = Join-Path $Output $arm
    foreach ($directory in 'home','data','temp','capture') {
        $null = New-Item -ItemType Directory -Path "$run/$directory" -Force
    }
    $slot = Join-Path "$run/data" (Split-Path -Leaf $Seed)
    Copy-Tree $Seed $slot
    if ((Get-FileHash -LiteralPath (Join-Path $slot $settingsPath)).Hash -ne $settingsHash) {
        throw 'Graphics settings changed between trials'
    }
    foreach ($directory in 'images','pipelines','shaders') { Copy-Tree "$Cache/$directory" "$run/cache/$directory" }
    $env:LOCALAPPDATA = $run
    $env:TEMP = "$run/temp"
    $env:TMP = $env:TEMP
    $env:VICTORY_HOME = "$run/home"
    $env:VICTORY_GAME_DIR = Split-Path -Parent $Game
    $env:VICTORY_DATA_DIR = "$run/data"
    $env:VICTORY_CACHE_DIR = "$run/cache"
    $env:VICTORY_CONFIG = $Config
    $env:VICTORY_STREAMLINE_DIR = $Streamline
    $switches = $common.Clone()
    if ($PSCmdlet.ParameterSetName -eq 'Experiment') { $switches[$SwitchName] = $trial.value }
    $switches['VICTORY_CAPTURE'] = "$run/capture"
    $switches['VICTORY_BENCH_CSV'] = "$run/present.csv"
    if ($WorkloadCapture -and !$Nsight) {
        $null = New-Item -ItemType Directory -Path "$run/recording"
        $switches['VICTORY_RECORD'] = "$run/recording"
        $switches['VICTORY_RECORD_FRAMES'] = '1'
        $switches['VICTORY_TIMELINE'] = "85+97+109,4,$run/timeline.json"
    }
    if ($KeyboardInput) {
        $keys = "$run/keys.txt"
        $null = New-Item -ItemType File -Path $keys
        $switches['VICTORY_KEYS_FILE'] = $keys
    } else {
        $tape = "$run/pad-input.txt"
        $switches['VICTORY_INPUT_REPLAY'] = $tape
        $neutral = '0 0 0 0 0 0 0'
        $accept = '4 0 0 0 0 0 0'
        $lookRight = '0 0 0 0 0 3f800000 0'
        @(
            "0 0 $neutral"
            "4268 0 $accept"  # 17 s, first menu
            "4394 0 $neutral"
            "84d0 0 $accept"  # 34 s, second menu
            "85fc 0 $neutral"
            'wait'             # release only after the world is rendered
            "9c40 0 $lookRight"
            ('{0:x} 0 {1}' -f ($captureAt * 1000), $neutral)
        ) | Set-Content -LiteralPath $tape -Encoding ASCII
    }
    $arguments = @('play', $Game, '--series-s', '--res', '1440', '--dlss', 'performance',
        '--no-framegen-ready', '--fps', [string]$TargetFps)
    foreach ($key in ($switches.Keys | Sort-Object)) { $arguments += @('--set', "$key=$($switches[$key])") }
    $arguments | Set-Content -LiteralPath "$run/arguments.txt" -Encoding UTF8
    $quoted = $arguments | ForEach-Object { '"' + $_ + '"' }
    $gameProcess = $capture = $profiler = $null
    $session = $null
    $wprActive = $false
    $wprName = "VictoryWorkload-$PID"
    try {
        $launch = @{
            WorkingDirectory = Split-Path -Parent $Config; WindowStyle = 'Normal'; PassThru = $true
            RedirectStandardOutput = "$run/stdout.log"; RedirectStandardError = "$run/stderr.log"
        }
        if ($WprSystem) {
            & wpr.exe -start CPU -start GPU -filemode -instancename $wprName > "$run/wpr.log" 2>&1
            if ($LASTEXITCODE -ne 0) { throw "WPR start failed. See $run/wpr.log" }
            $wprActive = $true
        }
        if ($Nsight) {
            $profilerArgs = @('profile','--trace=dx12','--sample=none','--cpuctxsw=none',
                '--show-output=true','--dx12-gpu-workload=batch','--dx12-wait-calls=true','--export=sqlite',
                ('--output="' + (Join-Path $run 'dx12') + '"'), ('"' + $Binary + '"')) + $quoted
            $profilerArgs | Set-Content -LiteralPath "$run/nsight-arguments.txt" -Encoding UTF8
            $profiler = Start-Process -FilePath $Nsight -ArgumentList $profilerArgs @launch
            $deadline = [DateTime]::UtcNow.AddSeconds(25)
            while (!$gameProcess -and !$profiler.HasExited -and [DateTime]::UtcNow -lt $deadline) {
                $gameProcess = Get-Process -Name ([IO.Path]::GetFileNameWithoutExtension($Binary)) -ErrorAction SilentlyContinue |
                    Where-Object { $_.Id -ne $profiler.Id -and $_.Path -eq $Binary -and $_.StartTime -ge $profiler.StartTime } |
                    Select-Object -First 1
                if (!$gameProcess) { Start-Sleep -Milliseconds 200 }
            }
            if (!$gameProcess) { throw 'Nsight did not launch the configured binary' }
        } else {
            $gameProcess = Start-Process -FilePath $Binary -ArgumentList $quoted @launch
        }
        $session = "VictoryCamera-$($gameProcess.Id)"
        $captureArgs = @('--process_id', [string]$gameProcess.Id, '--output_file', "`"$run/display.csv`"",
            '--track_frame_type', '--date_time', '--no_console_stats', '--session_name', $session,
            '--timed', '310', '--terminate_after_timed')
        $capture = Start-Process -FilePath $PresentMon -ArgumentList $captureArgs -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput "$run/display-stdout.log" -RedirectStandardError "$run/display-stderr.log"
        Write-Output "$arm PID $($gameProcess.Id) $SwitchName $($trial.value)"
        $clock = [Diagnostics.Stopwatch]::StartNew()
        $world = $null
        $inputEpoch = $null
        $lastPress = 0
        $presses = 0
        $requested = $false
        $recordRequested = $false
        while ($clock.Elapsed.TotalSeconds -lt 300) {
            $gameProcess.Refresh()
            $capture.Refresh()
            if ($gameProcess.HasExited) { throw "Game exited with $($gameProcess.ExitCode)" }
            if ($capture.HasExited) { throw "PresentMon exited with $($capture.ExitCode)" }
            if (!$world -and $clock.Elapsed.TotalSeconds -ge 120) { throw 'World did not load within 120 seconds' }
            if (!$world -and (Test-Path -LiteralPath "$run/present.csv")) {
                $first = Import-Csv -LiteralPath "$run/present.csv" | Where-Object {
                    $_.draws -match '^\d+$' -and [int]$_.draws -ge 500 -and $_.unix_us -match '^\d+$'
                } | Select-Object -First 1
                if ($first) {
                    $world = [long]$first.unix_us
                    $inputEpoch = if ($KeyboardInput) {
                        $world
                    } else {
                        $marker = New-Item -ItemType File -Path "$tape.go"
                        ([DateTimeOffset]$marker.CreationTimeUtc).ToUnixTimeMilliseconds() * 1000
                    }
                    Write-Output "$arm reached world"
                }
            }
            if ($KeyboardInput -and !$world -and $gameProcess.MainWindowHandle -ne 0 -and $presses -lt 5 -and $clock.Elapsed.TotalSeconds-$lastPress -ge 17) {
                try {
                    [IO.File]::AppendAllText($keys, "Enter 0.3" + [Environment]::NewLine)
                    $presses++
                    $lastPress = $clock.Elapsed.TotalSeconds
                } catch [IO.IOException] {}
            }
            if ($world) {
                $elapsed = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()*1000-$inputEpoch
                if ($WorkloadCapture -and !$Nsight -and !$recordRequested -and $elapsed -ge 84000000) {
                    $null = New-Item -ItemType File -Path "$run/recording/go"
                    $recordRequested = $true
                }
                if (!$requested -and $elapsed -ge ($captureAt + 1) * 1000000) {
                    $null = New-Item -ItemType File -Path "$run/capture/next-frame.request"
                    $requested = $true
                }
                if ($elapsed -ge $stopAt * 1000000) { break }
            }
            Start-Sleep -Seconds 2
        }
        if (!$world -or [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()*1000-$inputEpoch -lt $stopAt * 1000000) {
            throw 'Incomplete world and rotation windows'
        }
        @{
            profile=$arm; exe_hash=$binaryHash; world_unix_us=$world; config_sha256=$configHash
            input_epoch_unix_us=$inputEpoch
            settings_sha256=$settingsHash; switch=$SwitchName; value=$trial.value; pid=$gameProcess.Id
            gpu_pass_profile=[bool]$GpuPassProfile; input_mode=if ($KeyboardInput) { 'keyboard' } else { 'pad-replay' }
            workload_capture=[bool]$WorkloadCapture
        } | ConvertTo-Json | Set-Content -LiteralPath "$run/result.json" -Encoding UTF8
    } catch {
        $_ | Out-String | Set-Content -LiteralPath "$run/failure.txt"
        Write-Warning "$arm failed: $_"
        $failures += $arm
    } finally {
        if ($gameProcess -and !$gameProcess.HasExited) {
            [void]$gameProcess.CloseMainWindow()
            if (!$gameProcess.WaitForExit(14000)) { Stop-Process -InputObject $gameProcess }
            [void]$gameProcess.WaitForExit(8000)
        }
        if ($capture -and !$capture.HasExited) {
            & $PresentMon --session_name $session --terminate_existing_session 2>&1 | Out-Null
            if (!$capture.WaitForExit(12000)) { Stop-Process -InputObject $capture }
            [void]$capture.WaitForExit(5000)
        }
        if ($profiler -and !$profiler.HasExited -and !$profiler.WaitForExit(90000)) {
            Write-Warning 'Nsight export still running'
        }
        if ($wprActive) {
            & wpr.exe -stop "$run/system.etl" -instancename $wprName >> "$run/wpr.log" 2>&1
            if ($LASTEXITCODE -ne 0) {
                Write-Warning "WPR stop failed. See $run/wpr.log"
                $failures += $arm
            }
        }
        foreach ($name in $environmentNames) {
            [Environment]::SetEnvironmentVariable($name, $environmentBefore[$name])
        }
    }
    if (Test-Path -LiteralPath "$run/result.json") {
        try {
            if (Select-String -LiteralPath "$run/stderr.log" -Pattern 'DXGI_ERROR_DEVICE|unhandled exception|panicked at' -Quiet) {
                throw 'Fatal condition recorded in game log'
            }
            if ($WorkloadCapture -and !$Nsight -and !(Get-ChildItem "$run/recording" -Filter frame.bin -Recurse)) {
                throw 'No completed D3D12 frame capture was written'
            }
            if ($Nsight -and !(Get-Item "$run/dx12.sqlite" -ErrorAction SilentlyContinue)) {
                throw 'Nsight SQLite export is missing'
            }
            if ($Nsight) {
                $workloadAnalyzer = Join-Path $PSScriptRoot 'analyze_workload.py'
                $profileReport = & $Python -B $workloadAnalyzer nsight "$run/dx12.sqlite" --manifest "$run/result.json" --log-dir $run
                if ($LASTEXITCODE -ne 0) { throw 'Nsight window analysis failed' }
                $profileReport | Set-Content -LiteralPath "$run/nsight-window.json" -Encoding UTF8
                Write-Output "${arm}: saved diagnostic Nsight and PresentMon captures"
                continue
            }
            if ($WorkloadCapture) {
                Write-Output "${arm}: saved frame recording, internal timeline and PresentMon captures"
                continue
            }
            if (!$KeyboardInput -and !(Select-String -LiteralPath "$run/stdout.log" -Pattern 'input\s+replayed from a file: 8 steps' -Quiet)) {
                throw 'Expected gamepad input tape was not loaded'
            }
            $inputOffset = [decimal]($inputEpoch - $world) / 1000000
            foreach ($window in @(@(26,38,'still'), @((43 + $inputOffset),(72 + $inputOffset),'turning'))) {
                $start = ([decimal]$window[0]).ToString([CultureInfo]::InvariantCulture)
                $end = ([decimal]$window[1]).ToString([CultureInfo]::InvariantCulture)
                $result = & $Python $analyzer $run --start-sec $start --end-sec $end `
                    --target-fps $TargetFps --presentmon-utc-offset-minutes $PresentMonUtcOffsetMinutes --pid $gameProcess.Id
                if ($LASTEXITCODE -ne 0) { throw "Analyzer rejected $($window[2])" }
                $result | Set-Content -LiteralPath "$run/$($window[2]).json" -Encoding UTF8
            }
            Write-Output "$arm captured and analyzed"
        } catch {
            $_ | Out-String | Add-Content -LiteralPath "$run/failure.txt"
            Write-Warning "$arm failed analysis: $_"
            $failures += $arm
        }
    }
}
if ($failures.Count) { throw "Invalid trials: $($failures -join ', ')" }
