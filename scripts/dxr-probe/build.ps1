param(
    [Parameter(Mandatory = $true)][string]$OutputDirectory,
    [string]$DxcDirectory
)

$ErrorActionPreference = 'Stop'
$out = (New-Item -ItemType Directory -Force -Path $OutputDirectory).FullName
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
if ($out -eq $repo -or $out.StartsWith($repo + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Put the standalone DXR build outside the checkout.'
}
if (!$DxcDirectory) {
    $kits = Join-Path ${env:ProgramFiles(x86)} 'Windows Kits/10/bin'
    $DxcDirectory = Get-ChildItem -LiteralPath $kits -Directory | Sort-Object Name -Descending |
        ForEach-Object { Join-Path $_.FullName 'x64' } |
        Where-Object { Test-Path -LiteralPath (Join-Path $_ 'dxc.exe') } | Select-Object -First 1
}
if (!$DxcDirectory) { throw 'Set -DxcDirectory to the Windows SDK x64 directory containing dxc.exe.' }
$dxc = (Resolve-Path -LiteralPath (Join-Path $DxcDirectory 'dxc.exe')).Path
$source = Join-Path $PSScriptRoot 'probe.cpp'
$shader = Join-Path $PSScriptRoot 'rayquery.hlsl'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$install = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$install) { throw 'MSVC x64 build tools are required to build the standalone probe.' }
$vcvars = Join-Path $install 'VC/Auxiliary/Build/vcvars64.bat'
$batch = Join-Path $out 'build-probe.cmd'
@(
    "@call `"$vcvars`" >nul"
    '@if errorlevel 1 exit /b 1'
    "@cl /nologo /EHsc /std:c++20 /O2 /W4 /WX /MT `"$source`" /Fe:dxr-probe.exe /link d3d12.lib dxgi.lib"
) | Set-Content -LiteralPath $batch -Encoding ASCII
Push-Location -LiteralPath $out
try {
    cmd /d /c build-probe.cmd
    if ($LASTEXITCODE) { throw "Compiling dxr-probe.exe failed ($LASTEXITCODE)." }
    foreach ($entry in 'Triangle', 'Origin', 'CandidateOverlap', 'CommittedGeometry') {
        foreach ($profile in 'O3', 'Od') {
            # Version, disassembly and binaries are authored build outputs.
            & $dxc -T cs_6_5 -E "${entry}Main" "-$profile" -Fo "$entry-$profile.dxil" -Fc "$entry-$profile.ll" $shader
            if ($LASTEXITCODE) { throw "DXC failed for $entry $profile ($LASTEXITCODE)." }
        }
    }
    foreach ($width in 32, 64) {
        foreach ($profile in 'O3', 'Od') {
            & $dxc -T cs_6_6 -E CallbackRoundsMain "-DCALLBACK_WAVE=$width" "-$profile" -Fo "CallbackRounds$width-$profile.dxil" -Fc "CallbackRounds$width-$profile.ll" $shader
            if ($LASTEXITCODE) { throw "DXC failed for CallbackRounds$width $profile ($LASTEXITCODE)." }
            $waveSource = Join-Path $PSScriptRoot 'wave.hlsl'
            & $dxc -T cs_6_6 -E WaveMain "-DHOST_WAVE=$width" "-$profile" -Fo "Wave$width-$profile.dxil" -Fc "Wave$width-$profile.ll" $waveSource
            if ($LASTEXITCODE) { throw "DXC failed for Wave$width $profile ($LASTEXITCODE)." }
            & $dxc -T cs_6_6 -E WaveMain "-DHOST_WAVE=$width" -DFRONTIER "-$profile" -Fo "Frontier$width-$profile.dxil" -Fc "Frontier$width-$profile.ll" $waveSource
            if ($LASTEXITCODE) { throw "DXC failed for Frontier$width $profile ($LASTEXITCODE)." }
        }
    }
    foreach ($profile in 'O3', 'Od') {
        foreach ($entry in 'CandidateSequence', 'CommittedGetters') {
            & $dxc -T cs_6_5 -E "${entry}Main" "-$profile" -Fo "$entry-$profile.dxil" -Fc "$entry-$profile.ll" $shader
            if ($LASTEXITCODE) { throw "DXC failed for $entry $profile ($LASTEXITCODE)." }
            & $dxc -T cs_6_5 -E "${entry}Main" -DRETAIN_COMMITTED_T "-$profile" -Fo "${entry}Retained-$profile.dxil" -Fc "${entry}Retained-$profile.ll" $shader
            if ($LASTEXITCODE) { throw "DXC failed for ${entry}Retained $profile ($LASTEXITCODE)." }
        }
        & $dxc -T cs_6_5 -E TriangleMain -DOBSERVE_TRIANGLE "-$profile" -Fo "TriangleObserve-$profile.dxil" -Fc "TriangleObserve-$profile.ll" $shader
        if ($LASTEXITCODE) { throw "DXC failed for TriangleObserve $profile ($LASTEXITCODE)." }
        foreach ($entry in 'Triangle', 'TriangleObserve', 'Origin') {
            $sourceEntry = if ($entry -eq 'TriangleObserve') { 'Triangle' } else { $entry }
            $defines = @('-DSEMANTIC_SNAPSHOT')
            if ($entry -eq 'TriangleObserve') { $defines += '-DOBSERVE_TRIANGLE' }
            & $dxc -T cs_6_5 -E "$($sourceEntry)Main" @defines "-$profile" -Fo "Snapshot$entry-$profile.dxil" -Fc "Snapshot$entry-$profile.ll" $shader
            if ($LASTEXITCODE) { throw "DXC failed for Snapshot$entry $profile ($LASTEXITCODE)." }
        }
    }
    & $dxc -T cs_6_5 -E PredicateMain -O3 -Fo Predicate.dxil -Fc Predicate.ll $shader
    if ($LASTEXITCODE) { throw "DXC failed for Predicate ($LASTEXITCODE)." }
    & $dxc -T cs_6_5 -E PredicateMatrixMain -O3 -Fo PredicateMatrix.dxil -Fc PredicateMatrix.ll $shader
    if ($LASTEXITCODE) { throw "DXC failed for PredicateMatrix ($LASTEXITCODE)." }
    & $dxc -T cs_6_5 -E PredicateGpuMain -O3 -Fo PredicateGpu.dxil -Fc PredicateGpu.ll $shader
    if ($LASTEXITCODE) { throw "DXC failed for PredicateGpu ($LASTEXITCODE)." }
    & $dxc -T cs_6_5 -E PredicateTextureMain -O3 -Fo PredicateTexture.dxil -Fc PredicateTexture.ll $shader
    if ($LASTEXITCODE) { throw "DXC failed for PredicateTexture ($LASTEXITCODE)." }
    & $dxc -T cs_6_6 -E Gen9LeafMain -O3 -Fo Gen9Leaf.dxil -Fc Gen9Leaf.ll $shader
    if ($LASTEXITCODE) { throw "DXC failed for Gen9Leaf ($LASTEXITCODE)." }
    foreach ($profile in 'O3', 'Od') {
        & $dxc -T cs_6_6 -E Gen9LeafMain -DGEN9_COMMIT_SNAPSHOT "-$profile" -Fo "Gen9LeafCommit-$profile.dxil" -Fc "Gen9LeafCommit-$profile.ll" $shader
        if ($LASTEXITCODE) { throw "DXC failed for Gen9LeafCommit $profile ($LASTEXITCODE)." }
        foreach ($threads in 1, 64) {
            foreach ($variant in 'Terminal', 'Immediate') {
                $defines = @("-DCOMMITTED_DISTANCE_WIDTH=$threads")
                if ($variant -eq 'Immediate') { $defines += '-DCOMMITTED_DISTANCE_IMMEDIATE' }
                $name = "CommittedDistance$threads$variant-$profile"
                & $dxc -T cs_6_6 -E CommittedDistanceMain @defines "-$profile" -Fo "$name.dxil" -Fc "$name.ll" $shader
                if ($LASTEXITCODE) { throw "DXC failed for $name ($LASTEXITCODE)." }
            }
        }
    }
    foreach ($denorm in 'preserve', 'ftz') {
        & $dxc -T cs_6_5 -E main -O3 -denorm $denorm -Fo "DepthBits-$denorm.dxil" -Fc "DepthBits-$denorm.ll" `
            (Join-Path $PSScriptRoot 'depth-bits.hlsl')
        if ($LASTEXITCODE) { throw "DXC failed for DepthBits $denorm ($LASTEXITCODE)." }
    }
    & $dxc --version | Set-Content -LiteralPath 'DXC.txt'
} finally {
    Pop-Location
}
