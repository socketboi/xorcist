param(
    [Parameter(Mandatory = $true)][string]$ReportDirectory,
    [string]$GdkDirectory = (Join-Path ${env:ProgramFiles(x86)} 'Microsoft GDK'),
    [string]$Adapter,
    [ValidateSet('leaf', 'offline', 'box32', 'box16', 'instances', 'multilevel', 'tie', 'edge', 'origin')][string]$Scene,
    [ValidateSet('short', 'short32', 'long', 'ht', 'nomultibox')][string]$Variant,
    [ValidateRange(1, 200)][int]$Samples = 1,
    [switch]$Iterations,
    [switch]$NodeTrace,
    [switch]$CallbackTrace,
    [switch]$WaterfallTrace,
    [switch]$NestedTrace,
    [switch]$Paired,
    [switch]$Selective,
    [switch]$DxilOnly
)

$ErrorActionPreference = 'Stop'
if ([int]$Iterations.IsPresent + [int]$NodeTrace.IsPresent + [int]$CallbackTrace.IsPresent -gt 1) {
    throw 'Choose one type of traversal instrumentation.'
}
if ($CallbackTrace -and $Variant -ne 'long') { throw 'Callback instrumentation requires -Variant long.' }
if ($WaterfallTrace -and !$CallbackTrace) { throw 'Waterfall instrumentation requires -CallbackTrace.' }
if ($NestedTrace -and (!$WaterfallTrace -or $Scene -ne 'multilevel')) {
    throw 'Nested instrumentation requires -WaterfallTrace -Scene multilevel.'
}
if ($Selective -and !$Paired) { throw 'Selective exchange requires paired Wave32.' }
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ReportDirectory)
if ($out -eq $repo -or $out.StartsWith($repo + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Keep SDK artifacts and readbacks outside the checkout.'
}
if (Test-Path -LiteralPath $out) { throw 'Choose a new report directory.' }
$sdk = (Resolve-Path -LiteralPath (Join-Path $GdkDirectory '261000/xbox')).Path
$include = Join-Path $sdk 'include/gen9'
$tools = Join-Path $sdk 'bin/devpctools/gen9'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'MSVC x64 build tools are required.' }
$vcvars = Join-Path $vs 'VC/Auxiliary/Build/vcvars64.bat'
$null = New-Item -ItemType Directory -Path $out
$saved = @{}
function Set-LocalEnv([string]$Name, [string]$Value) {
    $saved[$Name] = [Environment]::GetEnvironmentVariable($Name, 'Process')
    [Environment]::SetEnvironmentVariable($Name, $Value, 'Process')
}

try {
    Set-LocalEnv PATH ($tools + ';' + $env:PATH)
    Set-LocalEnv XORCIST_BVH_NO_HIT '0'
    Set-LocalEnv XORCIST_BVH_MISS '0'
    Set-LocalEnv XORCIST_HW_RT '0'
    Set-LocalEnv XORCIST_ADAPTER $Adapter
    Set-LocalEnv XORCIST_REQUIRE_HW_GPU '1'
    Set-LocalEnv XORCIST_WARP '0'
    Set-LocalEnv XORCIST_WAVE_PAIR $(if ($Paired) { '1' } else { '0' })
    if ($Paired) { Set-LocalEnv XORCIST_WAVE_WHY '1' }
    Set-LocalEnv XORCIST_GEN9_PAIRED_SELECTIVE $(if ($Selective) { '1' } else { '0' })
    Set-LocalEnv XORCIST_GEN9_HOST_WAVE $(if ($Paired) { '32' } else { '64' })
    Set-LocalEnv XORCIST_GEN9_TRAVERSAL_FIXTURE $out
    Set-LocalEnv XORCIST_GEN9_TRAVERSAL_SCENE $Scene
    Set-LocalEnv XORCIST_GEN9_TRAVERSAL_VARIANT $Variant
    Set-LocalEnv XORCIST_GEN9_SAMPLES $Samples
    Set-LocalEnv XORCIST_GEN9_ITERATIONS $(if ($Iterations) { '1' } else { '0' })
    Set-LocalEnv XORCIST_GEN9_NODE_TRACE $(if ($NodeTrace) { '1' } else { '0' })
    Set-LocalEnv XORCIST_GEN9_CALLBACK_TRACE $(if ($CallbackTrace) { '1' } else { '0' })
    Set-LocalEnv XORCIST_GEN9_WATERFALL_TRACE $(if ($WaterfallTrace) { '1' } else { '0' })
    Set-LocalEnv XORCIST_GEN9_NESTED_TRACE $(if ($NestedTrace) { '1' } else { '0' })
    Set-LocalEnv XORCIST_GEN9_DXIL_ONLY $(if ($DxilOnly) { '1' } else { '0' })
    Push-Location $out
    try {
        foreach ($name in 'gen9-offline', 'gen9-scene') {
            @(
                "@call `"$vcvars`" >nul"
                '@if errorlevel 1 exit /b 1'
                "@cl /nologo /EHsc /std:c++20 /O2 /I `"$include`" `"$PSScriptRoot/$name.cpp`" /Fe:$name.exe"
            ) | Set-Content -LiteralPath "build-$name.cmd" -Encoding ASCII
            cmd /d /c "build-$name.cmd"
            if ($LASTEXITCODE) { throw "MSVC failed for $name ($LASTEXITCODE)." }
        }
        & './gen9-offline.exe' (Join-Path $tools 'd3d12_xs.dll') (Join-Path $out 'offline-blas.raw') |
            Tee-Object -FilePath 'offline.log'
        if ($LASTEXITCODE) { throw "Original desktop BLAS build or XG round trip failed ($LASTEXITCODE)." }
        & './gen9-scene.exe' $out
        if ($LASTEXITCODE) { throw "Synthetic scene or CPU oracle failed ($LASTEXITCODE)." }
        $variants = if ($Variant -eq 'nomultibox') { @('nomultibox') } else { @('short', 'short32', 'long', 'ht') }
        foreach ($variant in $variants) {
            if ($CallbackTrace -and $variant -ne 'long') { continue }
            $defines = @()
            if ($variant -eq 'long') { $defines += '-DTRAVERSAL_LONG=1' }
            if ($variant -eq 'short32') { $defines += '-DTRAVERSAL_SHORT32=1' }
            if ($variant -eq 'nomultibox') { $defines += '-DTRAVERSAL_NO_MULTIBOX=1' }
            if ($variant -eq 'ht') { $defines += '-DTRAVERSAL_HT=1' }
            if ($Scene -eq 'edge') { $defines += '-DTRAVERSAL_EDGE=1' }
            if ($Scene -eq 'origin') { $defines += '-DTRAVERSAL_ORIGIN=1' }
            if ($Iterations) { $defines += '-DTRAVERSAL_ITERATIONS=1' }
            if ($NodeTrace) { $defines += '-DTRAVERSAL_NODE_TRACE=1' }
            if ($CallbackTrace) { $defines += '-DTRAVERSAL_CALLBACK_TRACE=1' }
            if ($WaterfallTrace) { $defines += '-DTRAVERSAL_WATERFALL_TRACE=1' }
            if ($NestedTrace) { $defines += '-DTRAVERSAL_NESTED_TRACE=1' }
            $name = if ($Scene -eq 'edge') { "$variant-edge" } else { $variant }
            $ErrorActionPreference = 'Continue'
            & (Join-Path $tools 'xdxc.exe') -T cs_6_6 -E main -HV 2021 -I $include -O3 -noacoprecompile `
                @defines -Fo "$name.cso" -Fh "$name.lst" (Join-Path $PSScriptRoot 'gen9-traversal.hlsl') `
                *> "$name-compiler.log"
            $ErrorActionPreference = 'Stop'
            if ($LASTEXITCODE) { throw "Xbox compile failed for $name ($LASTEXITCODE)." }
        }
    } finally { Pop-Location }
    Push-Location $repo
    try {
        $ErrorActionPreference = 'Continue'
        cargo test --locked --offline -p xorcist-shader --lib original_gen9_traversal_executes_over_guest_memory -- --ignored --nocapture 2>&1 |
            Tee-Object -FilePath (Join-Path $out 'readback.log')
        $ErrorActionPreference = 'Stop'
        if ($LASTEXITCODE) { throw "Gen9 hardware differential failed ($LASTEXITCODE)." }
    } finally { Pop-Location }
} finally {
    foreach ($name in $saved.Keys) { [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process') }
}
