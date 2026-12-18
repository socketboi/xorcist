param(
    [switch]$Hardware,
    [switch]$ExhaustiveShaderOracle,
    [string]$Adapter
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$saved = @{}
$switches = @('XORCIST_ADAPTER', 'XORCIST_ASYNC_SUBMIT',
    'XORCIST_LATE_WAIT', 'XORCIST_THIN', 'XORCIST_WARP', 'XORCIST_REQUIRE_HW_GPU', 'CARGO_NET_OFFLINE')
foreach ($name in $switches) { $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }

function Confirm-Exit([string]$Step) {
    if ($LASTEXITCODE -ne 0) { throw "$Step failed with exit code $LASTEXITCODE" }
}

Push-Location -LiteralPath $root
try {
    $env:CARGO_NET_OFFLINE = 'true'
    git fsck --full --no-dangling
    Confirm-Exit 'Git integrity'
    cargo build --locked -p xorcist --features diagnostics
    Confirm-Exit 'Xorcist build'
    cargo xtask policy
    Confirm-Exit 'Asset policy'
    foreach ($suite in 'list::tests::','list::thin::tests::','queue::','host::tests::') {
        cargo test --locked -p xorcist-gpu --features diagnostics --lib $suite -- --test-threads=1
        Confirm-Exit $suite
    }
    cargo test --locked -p xorcist -p xorcist-core --features diagnostics -- --test-threads=1
    Confirm-Exit 'CLI and core tests'

    $env:XORCIST_WARP = '1'
    $env:XORCIST_REQUIRE_HW_GPU = $null
    cargo test --locked -p xorcist-shader --lib --features host
    Confirm-Exit 'WARP shader tests'
    $env:XORCIST_WARP = '0'
    if ($ExhaustiveShaderOracle) {
        cargo test --release --locked -p xorcist-shader --lib oracle64::legacy_mul_forms_are_exact -- --exact --ignored
        Confirm-Exit 'Exhaustive optimized float-domain oracle'
    }

    if ($Hardware) {
        $env:XORCIST_REQUIRE_HW_GPU = '1'
        if ($Adapter) { $env:XORCIST_ADAPTER = $Adapter }
        cargo test --locked -p xorcist-shader --lib --features host -- --test-threads=1
        Confirm-Exit 'Native shader tests'
        $env:XORCIST_ASYNC_SUBMIT = '1'
        $env:XORCIST_LATE_WAIT = '3'
        $env:XORCIST_THIN = '0'
        foreach ($test in 'gen9_gpu_only_batch_hands_off_to_a_native_copy_queue',
            'gen9_dma_list_executes_and_retires_on_guest_copy_queue') {
            cargo test --locked -p xorcist-gpu --features diagnostics --lib "queue::tests::$test" -- --exact --ignored --nocapture
            Confirm-Exit $test
        }
        $env:XORCIST_THIN = '1'
        foreach ($test in 'ordinary_xmem_batchx_preserves_cpu_aliases_and_refreshes_device_local_tiles',
            'open_execute_kicks_off_prefix_and_closes_tail') {
            cargo test --locked -p xorcist-hle --features diagnostics --lib "modules::d3d12x::tests::$test" -- --exact --ignored --nocapture
            Confirm-Exit $test
        }
    }
} finally {
    foreach ($name in $switches) { [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process') }
    Pop-Location
}
