param(
    [string]$Adapter,
    [string]$DxcDirectory,
    [string]$ReportDirectory,
    [string[]]$Cases,
    [switch]$CapabilitiesOnly,
    [string]$BundleDirectory = $PSScriptRoot
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$bundle = (Resolve-Path -LiteralPath $BundleDirectory).Path
$build = Get-Content -Raw -LiteralPath (Join-Path $bundle 'BUILD.txt')
$commit = [regex]::Match($build, '\b[0-9a-f]{40}\b').Value
if (!$ReportDirectory) {
    $ReportDirectory = Join-Path $PSScriptRoot ('report-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
}
$report = (New-Item -ItemType Directory -Force -Path $ReportDirectory).FullName
$results = [Collections.Generic.List[object]]::new()
$saved = @{}
$applied = @{}
$preflight = @()
$adapters = @()

function Set-Switch([string]$Name, [string]$Value) {
    if (!$saved.ContainsKey($Name)) { $saved[$Name] = [Environment]::GetEnvironmentVariable($Name) }
    $applied[$Name] = $Value
    [Environment]::SetEnvironmentVariable($Name, $Value, 'Process')
}

function Run-Case([string]$Name, [string]$Binary, [string]$Test, [bool]$Ignored = $true, [string]$Requirement = '', [string]$Evidence = '', [string]$Backend = 'D3D12 hardware', [switch]$OptIn, [hashtable]$Switches = @{}) {
    if ($Cases -and $Name -ne 'capabilities' -and $Name -notin $Cases) { return }
    if ($OptIn -and $Name -notin $Cases) { return }
    $log = Join-Path $report "$Name.log"
    $exe = Join-Path $bundle "bin/$Binary-tests.exe"
    if (!$Requirement) {
        if (!(Test-Path -LiteralPath $exe -PathType Leaf)) {
            $Requirement = "The bundle lacks $Binary-tests.exe."
        } elseif (!(& $exe --exact $Test --list | Select-String -SimpleMatch "${Test}: test")) {
            $Requirement = "The included source revision lacks $Test."
        }
    }
    if ($Requirement) {
        $status = if ($Requirement.StartsWith('UNSUPPORTED ')) { 'UNSUPPORTED' } else { 'NOT_RUN' }
        $Requirement | Set-Content -LiteralPath $log
        $results.Add([pscustomobject]@{ test = $Name; fixture = $Test; backend = $Backend; status = $status; reason = $Requirement; log = "$Name.log" })
        Write-Host "$Name $status"
        return
    }
    $arguments = @('--exact', $Test, '--nocapture', '--test-threads=1')
    if ($Ignored) { $arguments += '--ignored' }
    $begin = [Diagnostics.Stopwatch]::StartNew()
    $stdout = Join-Path $report "$Name.stdout.txt"
    $stderr = Join-Path $report "$Name.stderr.txt"
    $process = [Diagnostics.Process]::new()
    $process.StartInfo.FileName = $exe
    $process.StartInfo.Arguments = $arguments -join ' '
    $process.StartInfo.UseShellExecute = $false
    $process.StartInfo.CreateNoWindow = $true
    $process.StartInfo.RedirectStandardOutput = $true
    $process.StartInfo.RedirectStandardError = $true
    $process.StartInfo.StandardOutputEncoding = [Text.Encoding]::UTF8
    $process.StartInfo.StandardErrorEncoding = [Text.Encoding]::UTF8
    $settings = $applied.Clone()
    foreach ($nameOverride in $Switches.Keys) {
        $process.StartInfo.EnvironmentVariables[$nameOverride] = $Switches[$nameOverride]
        $settings[$nameOverride] = $Switches[$nameOverride]
    }
    try {
        [void]$process.Start()
        $out = $process.StandardOutput.ReadToEndAsync()
        $errors = $process.StandardError.ReadToEndAsync()
        $peakWorkingSet = 0L
        while (!$process.WaitForExit(20)) {
            try {
                $process.Refresh()
                $peakWorkingSet = [Math]::Max($peakWorkingSet, $process.PeakWorkingSet64)
            } catch [InvalidOperationException] {
                if (!$process.HasExited) { throw }
            }
        }
        $code = $process.ExitCode
        $begin.Stop()
        [IO.File]::WriteAllText($stdout, $out.GetAwaiter().GetResult())
        [IO.File]::WriteAllText($stderr, $errors.GetAwaiter().GetResult())
    } finally {
        $process.Dispose()
    }
    $lines = [IO.File]::ReadAllLines($stdout) + [IO.File]::ReadAllLines($stderr)
    $lines | Set-Content -LiteralPath $log -Encoding UTF8
    $matched = @()
    if ($Evidence) { $matched = @($lines | Where-Object { $_ -match $Evidence }) }
    $passed = $code -eq 0 -and ($lines -match '^test result: ok. 1 passed;') -and (!$Evidence -or $matched.Count)
    $reason = if ($code -ne 0) { "Test process exited with $code." }
              elseif (!$passed -and $Evidence -and !$matched.Count) { 'Expected readback evidence is missing.' }
              elseif (!$passed) { 'The harness did not confirm one passing test.' }
    $timings = foreach ($line in $lines) {
        if ($line -match '^(?<variant>.+): (?<samples>\d+) samples, p50/p95/p99 in us: CPU prepare \[(?<prepare>[^\]]+)\], CPU submit \[(?<submit>[^\]]+)\], GPU dispatch \[(?<gpu>[^\]]+)\]$') {
            [pscustomobject]@{
                variant = $Matches.variant
                samples = [int]$Matches.samples
                cpuPrepareUs = @($Matches.prepare -split ', ' | ForEach-Object { [double]$_ })
                cpuSubmitUs = @($Matches.submit -split ', ' | ForEach-Object { [double]$_ })
                gpuDispatchUs = @($Matches.gpu -split ', ' | ForEach-Object { [double]$_ })
            }
        } elseif ($line -match ': DXR oracle (?<outcome>matched|mismatch for) (?<rays>\d+) rays, WaveGetLaneCount=(?<width>\d+), TLAS=(?<tlas>\d+), AS update=(?<update>true|false), GPU dispatch=(?<gpu>\d+) ns$') {
            [pscustomobject]@{
                rays = [int]$Matches.rays
                readbackMatches = $Matches.outcome -eq 'matched'
                waveWidth = [int]$Matches.width
                tlas = [int]$Matches.tlas
                asUpdate = $Matches.update -eq 'true'
                gpuDispatchNs = [long]$Matches.gpu
            }
        }
    }
    $status = if ($passed) { 'PASS' } else { 'FAIL' }
    $results.Add([pscustomobject]@{
        test = $Name; fixture = $Test; backend = $Backend; status = $status; reason = $reason
        exitCode = $code; elapsedMs = $begin.ElapsedMilliseconds; log = "$Name.log"
        peakWorkingSetBytes = $(if ($peakWorkingSet -gt 0) { $peakWorkingSet })
        evidence = $matched; timings = @($timings)
        settings = $settings
    })
    Write-Host "$Name $status"
}

function Run-DxrProbe([string]$Name, [string]$Mode, [string]$DetectedAdapter, [string]$Requirement, [switch]$OptIn) {
    if (($Cases -or $OptIn) -and $Name -notin $Cases) { return }
    $probe = Join-Path $bundle 'dxr-probe'
    $exe = Join-Path $probe 'dxr-probe.exe'
    $entry = if ($Mode -eq 'origin') { 'Origin' } else { 'Triangle' }
    $profiles = if ($Mode -eq 'lifetime') { @('O3') } else { @('O3', 'Od') }
    if (!$Requirement -and (!(Test-Path -LiteralPath $exe -PathType Leaf) -or
        ($profiles | Where-Object { !(Test-Path -LiteralPath (Join-Path $probe "$entry-$_.dxil") -PathType Leaf) }))) {
        $Requirement = 'Standalone DXR executable or shader is absent from the archive.'
    }
    if ($Requirement) {
        $status = if ($Requirement.StartsWith('UNSUPPORTED ')) { 'UNSUPPORTED' } else { 'NOT_RUN' }
        $results.Add([pscustomobject]@{ test = $Name; status = $status; reason = $Requirement; commit = $commit })
        Write-Host "$Name $status"
        return
    }
    $runs = foreach ($profile in $profiles) {
        $file = "$Name-$profile.jsonl"
        $stderr = Join-Path $report "$Name-$profile.stderr.txt"
        $shader = Join-Path $probe "$entry-$profile.dxil"
        $lines = @(& $exe $Mode $shader $DetectedAdapter 2>$stderr)
        $code = $LASTEXITCODE
        $lines | Set-Content -LiteralPath (Join-Path $report $file) -Encoding UTF8
        $records = @($lines | ForEach-Object { $_ | ConvertFrom-Json })
        $summary = $records | Select-Object -Last 1
        $status = switch ($code) {
            0 { if ($summary.status -eq 'PASS') { 'PASS' } else { 'FAIL' } }
            3 { if ($summary.status -eq 'UNSUPPORTED') { 'UNSUPPORTED' } else { 'FAIL' } }
            default { 'FAIL' }
        }
        [pscustomobject]@{
            profile = $profile; status = $status; exitCode = $code; log = $file
            adapter = $records | Where-Object adapter | Select-Object -First 1
            shaderSha256 = (Get-FileHash -LiteralPath $shader).Hash
            matchingRows = @($records | Where-Object { $_.match -eq $true }).Count
            mismatchingRows = @($records | Where-Object { $_.match -eq $false }).Count
        }
    }
    $status = if ($runs.status -contains 'FAIL') { 'FAIL' } elseif ($runs.status -contains 'UNSUPPORTED') { 'UNSUPPORTED' } else { 'PASS' }
    $results.Add([pscustomobject]@{
        test = $Name; fixture = $Mode; backend = 'Standalone system D3D12, cs_6_5'
        status = $status; commit = $commit; runs = @($runs)
    })
    Write-Host "$Name $status"
}

try {
    Set-Switch XORCIST_ADAPTER $Adapter
    Set-Switch XORCIST_WARP '0'
    Set-Switch XORCIST_REQUIRE_HW_GPU '1'
    Set-Switch XORCIST_D3D12_DEBUG '1'
    Set-Switch XORCIST_D3D12_GBV '0'
    Set-Switch XORCIST_TEST_REPLAY_DEBUG '1'
    Set-Switch XORCIST_TEST_PAGE_DIR $report
    Set-Switch XORCIST_XG_HTILE_ORACLE (Join-Path $bundle 'oracle/htile.csv')
    Set-Switch XORCIST_XG_COPY_ORACLE (Join-Path $bundle 'oracle/copy.log')

    Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $report 'cpu.json')
    $adapters = @(Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, PNPDeviceID)
    ConvertTo-Json -InputObject $adapters | Set-Content -LiteralPath (Join-Path $report 'adapters.json')
    Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, BuildNumber, TotalVisibleMemorySize |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $report 'windows.json')
    Copy-Item -LiteralPath (Join-Path $bundle 'BUILD.txt') -Destination $report

    Run-Case capabilities gpu 'host::tests::portable_adapter_capabilities_and_upload_roundtrip' $true '' '^XORCIST_COPY heap=UPLOAD .* parity=pass$' 'Native D3D12 Copy'
    $preflight = @([IO.File]::ReadAllLines((Join-Path $report 'capabilities.log')) | Where-Object { $_ -like 'XORCIST_*' })
    $caps = ($preflight | Where-Object { $_ -like 'XORCIST_CAPS *' }) -join ''
    $hardware = if ($results[0].status -eq 'PASS' -and $caps) { '' } else { 'Physical adapter preflight failed. See capabilities.log.' }

    if (!$CapabilitiesOnly) {
        if (!$DxcDirectory) {
            $kits = Join-Path ([Environment]::GetEnvironmentVariable('ProgramFiles(x86)')) 'Windows Kits/10/bin'
            $DxcDirectory = Get-ChildItem -LiteralPath $kits -Directory -ErrorAction SilentlyContinue |
                Sort-Object Name -Descending | ForEach-Object { Join-Path $_.FullName 'x64' } |
                Where-Object { (Test-Path -LiteralPath (Join-Path $_ 'dxcompiler.dll')) -and (Test-Path -LiteralPath (Join-Path $_ 'dxil.dll')) } |
                Select-Object -First 1
        }
        $dxcMissing = 'Provide a Windows x64 DXC and DXIL directory with -DxcDirectory.'
        if ($DxcDirectory -and (Test-Path -LiteralPath (Join-Path $DxcDirectory 'dxcompiler.dll')) -and
            (Test-Path -LiteralPath (Join-Path $DxcDirectory 'dxil.dll'))) {
            $dxc = (Resolve-Path -LiteralPath $DxcDirectory).Path
            Set-Switch XORCIST_DXC (Join-Path $dxc 'dxcompiler.dll')
            Set-Switch XORCIST_DXIL (Join-Path $dxc 'dxil.dll')
            $dxcMissing = ''
        }
        $mapping = $hardware
        if (!$mapping -and ($caps -notmatch 'TiledTier=[2-9]' -or $caps -notmatch 'EnhancedBarriers=True')) {
            $mapping = 'UNSUPPORTED Native mapping requires tiled resources Tier 2+ and Enhanced Barriers.'
        }
        $dxr = $hardware
        if (!$dxr -and $caps -notmatch 'DXRTier=(1[1-9]|[2-9][0-9])\b') { $dxr = 'UNSUPPORTED DXR Tier 1.1 unavailable.' }
        $standalone = $dxr
        $detectedAdapter = (($preflight | Where-Object { $_ -like 'XORCIST_ADAPTER=*' }) -join '') -replace '^XORCIST_ADAPTER='
        Run-DxrProbe dxr-standalone-triangle triangle $detectedAdapter $standalone -OptIn
        Run-DxrProbe dxr-standalone-origin origin $detectedAdapter $standalone -OptIn
        Run-DxrProbe dxr-standalone-lifetime lifetime $detectedAdapter $standalone
        if (!$dxr) { $dxr = $dxcMissing }
        $wave = $hardware
        if (!$wave -and ($caps -notmatch 'WaveOps=True' -or $caps -notmatch 'ShaderModel=0x6[6-9a-f]')) {
            $wave = 'UNSUPPORTED Wave operations and Shader Model 6.6 or higher are required.'
        }
        if (!$wave) { $wave = $dxcMissing }
        $dxrWave = if ($dxr) { $dxr } else { $wave }
        $htile = if (!(Test-Path -LiteralPath $env:XORCIST_XG_HTILE_ORACLE)) { 'HTile numerical oracle was not packaged.' } else { '' }
        $xcopy = if (!(Test-Path -LiteralPath $env:XORCIST_XG_COPY_ORACLE)) { 'XG copy numerical oracle was not packaged.' } else { '' }
        Run-Case htile hle 'modules::xg::oracle::offline_gen9_htile_differential' $true $htile '' 'CPU comparison with GDKX oracle'
        Run-Case xbox-copy-layout hle 'modules::xg::oracle::offline_gen9_copy_address_differential' $true $xcopy '' 'CPU comparison with GDKX oracle'
        Run-Case xor-compute gpu 'gpudetile::tests::xor_textures_detile_on_native_compute' $true ($hardware + $dxcMissing)
        Set-Switch XORCIST_GPU_DETILE '1'
        Run-Case xor-runtime gpu 'gpudetile::tests::placed_xor_texture_upload_uses_the_runtime_detiler' $true $hardware
        Set-Switch XORCIST_GPU_DETILE '0'
        $waveWidth = if ($caps -match 'WaveLanesMax=64\b') { 64 } else { 32 }
        Run-Case wave-permute shader 'emit::wave64_tests::backward_permute_wraps_within_its_half_and_zeros_inactive_sources' $false $wave "permute GPU readback passed for 128 threads at width $waveWidth\b"
        Run-Case lds-atomics shader 'emit::wave64_tests::lds_lane_private_with_rtn_atomic_executes_wave32_on_hardware' $false $wave 'ran recovered WaveSize\(32\) on hardware'
        $wavePair = if (!$wave -and $caps -notmatch 'WaveLanesMin=32 WaveLanesMax=64\b') { 'UNSUPPORTED This A/B comparison needs both Wave32 and Wave64 on the same adapter.' } else { $wave }
        $wave32 = if (!$wave -and $caps -notmatch 'WaveLanesMin=32\b') { 'UNSUPPORTED Wave32 is unavailable.' } else { $wave }
        Run-Case wave-paired shader 'emit::wave64_tests::benchmark_paired_wave32_on_hardware' $true $wave32 '^paired Wave32: .*GPU dispatch' 'Paired Wave32'
        Run-Case wave-ab shader 'emit::wave64_tests::benchmark_native_wave64_against_paired_wave32' $true $wavePair '^paired Wave32: .*GPU dispatch' 'Native Wave64 and paired Wave32'
        Run-Case dispatchx shader 'emit::wave64_tests::cndmask_saved_exec_respects_dispatch_x_partial_active' $false $wave '^hardware: DispatchX prefix and total matched'
        Run-Case callback-firstlane shader 'emit::wave64_tests::callback_firstlane_requires_a_common_path_for_paired_waves' $false $wave 'paired Wave32 first-lane readback matched the reference' 'Paired Wave32, native Wave64 where supported'
        Run-Case early-depth shader 'emit::waterfall_tests::sampled_marks_restore_early_depth_only_when_safe_in_pixel_shaders' $false $dxcMissing '' 'DXIL validator'

        Set-Switch XORCIST_RELAY '2'
        Set-Switch XORCIST_LATE_WAIT '3'
        Set-Switch XORCIST_ASYNC_SUBMIT '1'
        Set-Switch XORCIST_NATIVE_COMPUTE '1'
        Set-Switch XORCIST_ROOT_SRV_DIRECT '1'
        Set-Switch XORCIST_THIN '0'
        Run-Case native-remap gpu 'queue::tests::gen9_gpu_only_batch_hands_off_to_a_native_copy_queue' $true ($mapping + $dxcMissing)
        Run-Case direct-wait gpu 'queue::tests::gen9_plain_direct_wait_preserves_queue_order' $false '' '' 'Gen9 Wait in synchronous and asynchronous submission modes'
        Run-Case texture-remap gpu 'queue::tests::mapped_texture_payload_detiles_and_samples_on_guest_compute' $true ($mapping + $dxcMissing) '(two distinct 64 KiB images|2 64 KiB image submissions)'
        Run-Case texture-remap-direct gpu 'queue::tests::placed_guest_texture_srv_follows_gpu_only_remaps' $true ($mapping + $dxcMissing)
        Run-Case texture-remap-compute gpu 'queue::tests::placed_guest_texture_srv_samples_on_native_compute' $true ($mapping + $dxcMissing)
        Run-Case texture-remap-xmem gpu 'queue::tests::placed_guest_texture_srv_samples_ordinary_xmem' $true ($mapping + $dxcMissing)
        Run-Case texture-mip-srv gpu 'queue::tests::volatile_mapped_srv_can_select_a_narrower_prepared_mip_range' $true ($mapping + $dxcMissing)
        Run-Case texture-format-srv gpu 'queue::tests::volatile_mapped_srv_uses_the_current_linear_or_srgb_view' $true ($mapping + $dxcMissing)
        Run-Case texture-retile-overlap gpu 'gpudetile::tests::native_retile_preserves_overlapping_guest_bytes' $true ($mapping + $dxcMissing) 'incompatible guest layouts preserve physical bytes across a partial overlap'
        Run-Case texture-array-srv gpu 'queue::tests::volatile_mapped_srv_can_select_a_prepared_array_slice_and_packed_mip' $true ($mapping + $dxcMissing) 'prepared exactly subresources \[5, 6, 9, 10\] in two disjoint mip-tail pages\. Slice 0 and both base mips remained unmapped\.' 'Scoped mip and array-slice detile'
        Run-Case texture-backing-srv gpu 'queue::tests::volatile_mapped_srv_can_switch_guest_texture_backings' $true ($mapping + $dxcMissing) 'switched guest GPU VA and physical XMem page' 'Late texture backing on native Compute'
        Run-Case texture-copy-alias gpu 'queue::tests::mapped_texture_partial_copy_publishes_to_physical_aliases' $true ($mapping + $dxcMissing) 'repeated the same recording after GPU-only remap, with exact Compute sampling and CPU alias bytes' 'Direct texture copy across distinct Gen9 layouts and GPU mappings'
        Run-Case texture-copy-scoped gpu 'queue::tests::mapped_texture_copy_between_subresources_preserves_scope' $true ($mapping + $dxcMissing) 'preserved scoped states and physical bytes in three remaps with dependent subresource copies' 'Partial colour copies between mips and slices in one mapped texture'
        Run-Case depth-copy-scoped gpu 'queue::tests::mapped_texture_copy_between_depth_slices_preserves_scope' $true ($mapping + $dxcMissing) 'preserved scoped states and physical bytes in three remaps with dependent subresource copies' 'Depth and stencil copies between slices in one mapped texture'
        Run-Case whole-texture-copy-alias gpu 'queue::tests::mapped_whole_texture_copy_snapshots_overlapping_physical_slices' $true ($mapping + $dxcMissing) 'preserved physical padding across three partially overlapping remaps, 1 planes' 'CopyResource through overlapping physical colour mappings'
        Run-Case whole-depth-copy-alias gpu 'queue::tests::mapped_whole_depth_copy_preserves_both_planes' $true ($mapping + $dxcMissing) 'preserved physical padding across three partially overlapping remaps, 2 planes' 'CopyResourceX with both D32S8 planes and copy-flag validation'
        Run-Case mapped-d32-partial-clear gpu 'queue::tests::mapped_d32_clear_publishes_to_physical_aliases' $true ($mapping + $dxcMissing) 'Direct partial D32 clear: repeated the same recording after GPU-only remap' 'Partial D32 clear with physical XMem aliases'
        Run-Case mapped-d32-full-clear gpu 'queue::tests::mapped_d32_full_clear_preserves_physical_padding' $true ($mapping + $dxcMissing) 'Direct full D32 clear: repeated the same recording after GPU-only remap' 'Full D32 clear with physical XMem aliases'
        Run-Case mapped-d32-draw-close gpu 'queue::tests::mapped_d32_draws_publish_one_attachment_pass' $true ($mapping + $dxcMissing) 'Direct D32 draw pass: repeated the same recording after GPU-only remap' 'Mapped D32 pass published at Close'
        Run-Case mapped-d32-draw-transition gpu 'queue::tests::mapped_d32_draws_publish_before_guest_transition' $true ($mapping + $dxcMissing) 'Direct D32 draw pass: repeated the same recording after GPU-only remap' 'Mapped D32 pass published at a guest transition'
        Run-Case mapped-d32-uav-compute gpu 'queue::tests::mapped_d32_twin_round_trips_through_native_compute' $true ($mapping + $dxcMissing) 'Guest CopyTextureRegion published exact rows to a remapped GPU-only buffer and preserved all padding' 'Mapped D32 Direct/Compute/Direct and GPU-only texture copy destination'
        Run-Case mapped-d32s8 gpu 'queue::tests::mapped_d32s8_plane_clears_preserve_physical_aliases' $true ($mapping + $dxcMissing) 'Repeated D32S8 plane clears and native Compute SRVs after BatchX' 'Independent mapped D32S8 planes through native Copy/Direct/Compute'
        $mappedStencilUav = $mapping + $dxcMissing
        if (!$mappedStencilUav -and $caps -notmatch 'TypedR8UavLoadStore=True\b') {
            $mappedStencilUav = 'UNSUPPORTED Mapped stencil UAV requires R8_UINT typed UAV load and store.'
        }
        Run-Case mapped-d32s8-uav gpu 'queue::tests::mapped_d32s8_compute_uavs_publish_both_planes_after_remap' $true $mappedStencilUav 'Repeated D32S8 UAV updates finished while Direct was parked' 'D32S8 UAV writeback and DSV rehydration'
        Run-Case mapped-colour-uav gpu 'queue::tests::mapped_colour_uav_clear_and_atomics_publish_to_copy_alias' $true ($mapping + $dxcMissing) 'Direct colour UAV clear and native Compute atomics reached the Copy alias after BatchX' 'Typed colour writeback through physical XMem aliases'
        Run-Case mapped-colour-rtv gpu 'queue::tests::mapped_colour_render_targets_clear_and_draw_after_remap' $true ($mapping + $dxcMissing) '^X1 and component X2 RTV Clear/Draw after BatchX preserved texels and padding on four physical pages, including swapped aliases$' 'Mapped graphics MRT and physical alias reinterpretation'
        Run-Case private-htile gpu 'list::tests::committed_private_htile_supports_logical_depth_and_stencil' $true $mappedStencilUav '' 'Private committed HTile with Windows DSV and typed depth/stencil'
        Run-Case mapped-colour-srv-uav gpu 'queue::tests::mapped_colour_dispatch_reads_disjoint_mip_and_slice_of_its_uav' $true ($mapping + $dxcMissing) 'One texture supplied SRVs from a different mip and a different slice while its selected UAV was written' 'Independent mapped colour SRV/UAV subresource states'
        Run-Case volatile-mapped-colour-uav gpu 'queue::tests::volatile_mapped_colour_uav_captures_backing_at_execute' $true ($mapping + $dxcMissing) 'Volatile texture UAV captured the replacement before descriptor overwrite and Release' 'Execution-time typed colour UAV backing and writeback'
        Run-Case volatile-colour-uav-aliases gpu 'queue::tests::volatile_mapped_colour_uavs_validate_physical_aliases_per_dispatch' $true ($mapping + $dxcMissing) 'Two volatile UAVs wrote disjoint slices of one physical backing; rejected remap with overlapping slices' 'Late physical alias validation per Dispatch'
        Run-Case volatile-colour-srv-uav-aliases gpu 'queue::tests::volatile_mapped_colour_srv_and_uav_check_physical_read_write_aliases' $true ($mapping + $dxcMissing) '^Volatile texture SRV and UAV used distinct bytes of the same physical mip tail; overlapping remap rejected$' 'Late texture SRV and UAV physical alias validation'
        Run-Case volatile-buffer-srv gpu 'queue::tests::volatile_native_raw_srv_reads_a_different_backing_on_each_execute' $true ($mapping + $dxcMissing) 'selected two ordinary XMem backings' 'Execution-time raw SRV backing'
        Run-Case volatile-buffer-uav gpu 'queue::tests::volatile_native_raw_uav_writes_only_the_bound_backing_and_range' $true ($mapping + $dxcMissing) 'selected two ordinary XMem backings' 'Execution-time raw UAV backing and writeback'
        Run-Case volatile-buffer-table gpu 'queue::tests::volatile_native_raw_table_preserves_sparse_srv_and_uav_offsets' $true ($mapping + $dxcMissing) 'preserved SRV offset 1 and UAV offset 4' 'Sparse volatile raw SRV/UAV table'
        Set-Switch XORCIST_TEST_DETILE_PROBE '1'
        Run-Case texture-detile-reuse gpu 'queue::tests::placed_guest_texture_srv_samples_one_packed_mip' $true ($mapping + $dxcMissing) 'unchanged repeats retained the poison and returned cached texels' 'Generation-checked native Compute'
        Set-Switch XORCIST_TEST_DETILE_PROBE '0'
        Run-Case direct-compute-copy-indirect gpu 'queue::tests::gen9_dma_list_executes_and_retires_on_guest_copy_queue' $true ($mapping + $dxcMissing)
        Run-Case direct-compute-depth-srv gpu 'queue::tests::native_compute_samples_a_direct_depth_writer_with_an_independent_direct_wait' $true ($mapping + $dxcMissing) 'two handoffs and a transition-free repeat' 'Depth/stencil SRV handoff with primary Direct gated'
        Run-Case direct-compute-depth-uav gpu 'queue::tests::native_compute_depth_uav_publishes_to_the_dsv_allocation' $true ($mapping + $dxcMissing) 'partial RMW matched on Compute and Direct' 'Native D32 UAV publication to DSV'
        Run-Case depth-partial-uav-clear gpu 'list::tests::depth_uav_clear_preserves_untouched_texels_and_publishes_to_dsv' $true ($mapping + $dxcMissing)
        Run-Case direct-compute-d32s8-uav gpu 'queue::tests::native_compute_depth_stencil_uav_publishes_selected_planes_and_subresources' $true ($mapping + $dxcMissing) 'Compute and Direct verified all subresources' 'Native D32S8 UAV plane and subresource publication'
        Set-Switch XORCIST_ALIAS_TARGETS '2'
        Run-Case direct-compute-depth-physical gpu 'queue::tests::native_compute_depth_survives_a_physical_alias_takeover' $true ($mapping + $dxcMissing) 'reused only the current twin generation' 'Shared physical depth ownership and fence handoff'
        Run-Case direct-compute-depth-inherit-uav gpu 'queue::tests::native_compute_depth_inherits_compatible_alias_without_a_clear' $true ($mapping + $dxcMissing) 'inherited the active alias without clearing' 'Compatible D32 alias inheritance through the UAV twin'
        Run-Case direct-compute-depth-inherit-srv gpu 'queue::tests::native_compute_depth_inherits_compatible_alias_for_sampling' $true ($mapping + $dxcMissing) 'inherited before the first UAV' 'Compatible D32 alias inheritance for native Compute sampling'
        Run-Case direct-compute-depth-array-srv gpu 'queue::tests::native_compute_depth_inherits_array_mips_and_preserves_siblings' $true ($mapping + $dxcMissing) 'preserved both mips and both slices; scoped GPU publications: 4; scoped seeds: 3' 'D32 array alias inheritance after producer Release'
        Run-Case direct-compute-depth-array-uav gpu 'queue::tests::native_compute_depth_inherits_array_mips_on_first_uav' $true ($mapping + $dxcMissing) 'preserved both mips and both slices; scoped GPU publications: 3; scoped seeds: 1' 'D32 array alias inheritance through native Compute UAV'
        Set-Switch XORCIST_ALIAS_TARGETS '0'
        Run-Case native-replay gpu 'replay::native::tests::saved_trace_runs_copy_compute_and_direct_with_exact_readback' $true ($hardware + $dxcMissing) 'Archived Copy -> native Compute Dispatch -> Direct matched 256 transformed bytes' 'Archived shader Dispatch on native D3D12 Direct/Compute/Copy'
        Run-Case native-workload-capture gpu 'replay::snap::tests::closed_native_workload_captures_and_replays_dispatch' $false ($hardware + $dxcMissing) 'Compute-written arguments and count drove native ExecuteIndirect with max count 1' 'Recorder and Player round trip with GPU-authored ExecuteIndirect on Direct/Compute/Copy'
        Run-Case volatile-descriptor-replay gpu 'replay::native::descriptor_fixture::volatile_descriptor_binding_is_recreated_per_execute' $false ($hardware + $dxcMissing) 'volatile indexed SRV table matched both 256-byte flights with different resources and view offsets' 'Distinct native descriptor versions for two Execute flights'
        $tileCapture = $hardware
        if (!$tileCapture -and $caps -notmatch 'TiledTier=[1-9]') { $tileCapture = 'UNSUPPORTED Tile mapping capture requires tiled resources.' }
        Run-Case tile-mapping-capture gpu 'replay::snap::tests::recorder_keeps_tile_remaps_in_native_queue_order' $false $tileCapture '^[^:]+: Recorder and native Player matched 131072 bytes after remaps across Direct, Compute and two Copy queues$' 'Multi-queue replay of physical tile aliases'
        Run-Case xmem-refresh-replay gpu 'replay::snap::tests::recorder_replays_initial_ordinary_xmem_aliases' $false $tileCapture 'actual XMem refresh and mirror replayed through Direct, Compute and Copy after remap' 'Captured ordinary XMem transfers and physical aliases'
        $splitCapture = $mapping
        if (!$splitCapture -and $caps -notmatch 'ExistingHeaps=True\b') {
            $splitCapture = 'UNSUPPORTED Ordinary XMem capture requires Existing Heaps.'
        }
        $guardedDetile = '^Guest texture replayed \d+ batches on 3 queues and matched 390144 bytes across six flights$'
        $guardedCases = @(
            @{ name = 'guarded-texture-capture'; fixture = 'queue::tests::placed_guest_texture_records_real_detile_reuse'; evidence = $guardedDetile; backend = 'GPU detile reuse and per-Execute Shadow readback in Recorder and Player' }
            @{ name = 'guarded-warm-texture-capture'; fixture = 'queue::tests::placed_guest_texture_capture_initializes_a_previously_detiled_footprint'; evidence = $guardedDetile; backend = 'Recorder starts with initialized detile scratch and reproduces all subsequent flights' }
            @{ name = 'guarded-card-all-texture-capture'; fixture = 'queue::tests::placed_guest_texture_records_real_detile_reuse'; evidence = $guardedDetile; backend = 'Recorder and Player preserve submission uploads to device-local Shadow'; cardAll = $true }
            @{ name = 'shadow-device-local-capture'; fixture = 'resource::tests::shadow_copy_records_bytes_selected_after_the_capture_boundary'; evidence = '^pre-closed guest copy replayed all 65536 bytes from post-boundary Shadow refresh$'; backend = 'Repeated Direct Shadow refresh on a two-sided allocation'; cardAll = $true }
        )
        foreach ($guarded in $guardedCases) {
            if ($Cases -and $guarded.name -notin $Cases) { continue }
            $captureSwitches = @{
                XORCIST_RECORD = (New-Item -ItemType Directory -Force -Path (Join-Path $report $guarded.name)).FullName
                XORCIST_RECORD_ALWAYS = '1'
                XORCIST_READ_BACK_POOL = '0'
            }
            if ($guarded.cardAll) { $captureSwitches.XORCIST_CARD_ALL = '1' }
            Run-Case $guarded.name gpu $guarded.fixture $true ($splitCapture + $dxcMissing) $guarded.evidence $guarded.backend -Switches $captureSwitches
        }
        Run-Case compute-xmem-replay gpu 'replay::snap::tests::recorder_replays_ordinary_xmem_native_compute_staging' $false $splitCapture 'ordinary XMem refresh, guest Compute copy and mirror ran on one native Compute queue and replayed exact bytes' 'Captured native Compute staging and CPU alias publication'
        Run-Case volatile-texture-replay gpu 'replay::native::texture_fixture::volatile_texture_sampling_replays_native_copy_compute_and_direct' $false ($splitCapture + $dxcMissing) 'Copy, Compute and Direct replay matched both Texture2D flights and preserved 1024 bytes of physical output and padding' 'Ordinary XMem remap, volatile Texture2D SRV/UAV and physical readback'
        $directHeapReplay = $splitCapture + $dxcMissing
        if (!$directHeapReplay -and $caps -notmatch 'ShaderModel=0x6[6-9a-f]') {
            $directHeapReplay = 'UNSUPPORTED Direct resource heap replay requires Shader Model 6.6 or higher.'
        }
        Run-Case direct-heap-texture-replay gpu 'replay::native::texture_fixture::direct_heap_texture_sampling_replays_native_copy_compute_and_direct' $false $directHeapReplay 'Copy, Compute and Direct replay matched both Texture2D flights and preserved 1024 bytes of physical output and padding' 'Direct descriptor heap indexing across ordinary XMem remaps'
        Run-Case reserved-root-uav-replay gpu 'replay::native::reserved_uav_fixture::ordinary_reserved_root_uav_replays_rmw_across_physical_remaps' $false ($splitCapture + $dxcMissing) 'reserved root UAV replay matched 131072 bytes across two physical generations and retained all padding' 'Root UAV ReadModifyWrite and Copy across two physical XMem mappings'
        Run-Case queue-fence-capture gpu 'replay::snap::tests::copy_and_compute_payloads_survive_a_pending_native_queue_wait' $false ($hardware + $dxcMissing) 'fence baselines 5, 9, 12; CPU released the recorded wait' 'Captured native queue fence baselines and CPU signal order'
        Run-Case resource-barrier gpu 'list::tests::resource_barrier_x_orders_only_its_named_native_uav' $true ($mapping + $dxcMissing)
        Run-Case resource-barrier-colour gpu 'list::tests::resource_barrier_x_orders_its_named_colour_uav' $true ($hardware + $dxcMissing) 'ResourceBarrierX named texture ordered 64 typed UAV read-modify-writes' 'Named colour UAV ordering and retained native texture'
        Run-Case xmem-aliases hle 'modules::d3d12x::tests::ordinary_xmem_batchx_preserves_cpu_aliases_and_refreshes_device_local_tiles' $true ($mapping + $dxcMissing)
        Run-Case depth-twin gpu 'resource::tests::a_depth_texture_and_its_twin_copy_into_each_other' $false ($hardware + $dxcMissing)
        Run-Case depth-twin-refresh gpu 'resource::tests::depth_and_stencil_seed_their_twins_after_dsv_clears' $true ($hardware + $dxcMissing) 'same-list DSV clear -> guest depth UAV RMW: class 129 became 128 without changing the stencil' 'Depth/stencil twin coherence'
        Set-Switch XORCIST_TILES_TEST_CARD '1'
        Run-Case resident-texture-sampling gpu 'tiles::tests::levels_on_demand_on_the_card' $true ($mapping + $dxcMissing) '^all steps passed ON THE CARD'
        $wave64 = if (!$wave -and $caps -notmatch 'WaveLanesMax=64\b') { 'UNSUPPORTED Native Wave64 is unavailable.' } else { $wave }
        Run-Case dxr-build-clone-compact gpu 'hwrt::tests::native_blas_clone_and_compact_execute_in_order_and_publish_distinct_backings' $true $dxr
        Run-Case dxr-geometry-after-remap gpu 'hwrt::tests::ray_query_uses_geometry_from_independent_gpu_va' $true ($dxr + $mapping) 'Static Compute AS descriptor with DATA_VOLATILE kept identical guest words while two flights observed distinct issued TLAS generations' -Switches @{ XORCIST_HW_RT = '1' }
        Run-Case dxr-wave64-callback gpu 'hwrt::tests::native_wave64_ballot_and_readlane_inside_divergent_ray_query_callback' $true ($dxr + $wave64) 'Wave64 RayQuery callback: all 256 lanes matched' 'Native Wave64 DXR'
        Run-Case dxr-procedural-paired gpu 'hwrt::tests::procedural_ray_query_paired_wave32_matches_after_reconvergence' $true ($dxr + $wave32) 'paired Wave32 procedural RayQuery: all 256 lanes matched' 'Reconverged paired Wave32 DXR fixture'
        Run-Case dxr-procedural-ab gpu 'hwrt::tests::procedural_ray_query_native_and_paired_waves_match_after_reconvergence' $true ($dxr + $wavePair) 'paired Wave32 procedural RayQuery: all 256 lanes matched' 'Native Wave64 and reconverged paired Wave32 DXR fixture'
        Run-Case dxr-oracle gpu 'hwrt::differential::cpu_oracle_covers_active_callbacks_and_ray_extents' $false '' '' 'Independent CPU reference'
        Run-Case dxr-differential gpu 'hwrt::differential::differential_rays_survive_cross_queue_blas_and_tlas_updates' $true $dxrWave 'DXR oracle matched 128 rays' 'Native DXR and reconverged paired Wave32 where supported'
        Run-Case dxr-triangle-extents gpu 'hwrt::differential::triangle_ray_extents_are_strict' $true $dxrWave 'DXR oracle matched 128 rays' 'Native DXR triangle extent probe' -OptIn
        Run-Case dxr-procedural-extents gpu 'hwrt::differential::procedural_ray_accepts_inclusive_extent' $true $dxrWave 'DXR oracle matched 128 rays' 'Native DXR procedural extent probe' -OptIn
        Run-Case dxr-procedural-origin gpu 'hwrt::differential::procedural_object_origin_stays_in_object_space_with_nonzero_tmin' $true $dxrWave 'DXR oracle matched 128 rays' 'Native DXR procedural origin probe' -OptIn
        $existingHeaps = if (!$hardware -and $caps -notmatch 'ExistingHeaps=True\b') { 'UNSUPPORTED Existing Heaps unavailable.' } else { $hardware }
        Run-Case existing-heap-aliases gpu 'inplace::tests::native_sec_reserve_aliases_share_an_imported_backing' $true $existingHeaps 'GPU write verified through the other CPU alias'
        $initialXmem = if ($existingHeaps) { $existingHeaps } else { $mapping }
        Run-Case initial-xmem-replay gpu 'replay::snap::tests::recorder_replays_initial_ordinary_xmem_aliases' $false $initialXmem 'restored four initial ordinary XMem mappings from two physical snapshots, 131072 bytes matched' 'Capture and replay of warm ordinary XMem aliases'
        Run-Case descriptor-reuse gpu 'descriptor::host::zero_alloc_tests::stale_eviction_retains_a_descriptor_reused_with_the_same_key' $false '' '' 'CPU descriptor lifetime fixture'
        Run-Case guest-wait gpu 'queue::tests::wait_x_only_enqueues_plain_wait_for_a_full_engine_selection' $false '' '' 'Guest queue contract fixture'
        Run-Case guest-signal gpu 'queue::tests::signal2_x_rejects_bottom_effects_before_publishing_the_fence' $false '' '' 'Guest queue contract fixture'
        Run-Case present-wait gpu 'queue::behind::tests::a_strict_wait_holds_its_present_without_stalling_an_independent_queue' $false '' '' 'Guest queue recovery fixture'
        Run-Case shadow-refresh gpu 'shadow::stale_tests::ranged_refresh_copies_only_newer_pages_and_preserves_partial_ends' $false '' '' 'CPU Shadow fixture'
        Run-Case fenced-flight gpu 'host::card_steps::tests::flight_texture_back_ranges_refuse_stale_shadow_holder' $false '' '' 'CPU resource lifetime fixture'
        Set-Switch XORCIST_NATIVE_COMPUTE '0'
        Set-Switch XORCIST_THIN '1'
        Run-Case open-execute hle 'modules::d3d12x::tests::open_execute_kicks_off_prefix_and_closes_tail' $true $hardware
    }
} finally {
    foreach ($name in $saved.Keys) {
        $previous = $saved[$name]
        if ($null -eq $previous) {
            # .NET can restore $null as an empty variable in PowerShell.
            Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
        } else {
            [Environment]::SetEnvironmentVariable($name, $previous, 'Process')
        }
    }
    ConvertTo-Json -InputObject $results.ToArray() -Depth 6 | Set-Content -LiteralPath (Join-Path $report 'results.json') -Encoding UTF8
    $adapter = (($preflight | Where-Object { $_ -like 'XORCIST_ADAPTER=*' }) -join '') -replace '^XORCIST_ADAPTER='
    $oracle = foreach ($name in 'htile.csv', 'copy.log') {
        $path = Join-Path $bundle "oracle/$name"
        [pscustomobject]@{ fixture = $name; sha256 = $(if (Test-Path -LiteralPath $path) { (Get-FileHash -LiteralPath $path).Hash }) }
    }
    [pscustomobject]@{
        commit = $commit
        requestedAdapter = $Adapter
        adapter = $adapter
        driver = @($adapters | Where-Object { $_.Name -eq $adapter } | Select-Object -ExpandProperty DriverVersion)
        preflight = $preflight
        oracles = @($oracle)
    } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $report 'run.json') -Encoding UTF8
}
if ($Cases) {
    $unknown = @($Cases | Where-Object { $_ -notin $results.test })
    if ($unknown.Count) { throw "Unknown or unavailable case selection: $($unknown -join ', ')" }
}
Write-Host "Report: $report"
if ($results | Where-Object status -eq 'FAIL') { exit 1 }
if ($results | Where-Object status -eq 'NOT_RUN') { exit 2 }
