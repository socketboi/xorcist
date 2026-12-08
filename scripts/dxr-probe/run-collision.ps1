param(
    [Parameter(Mandatory = $true)][string]$Dxil,
    [Parameter(Mandatory = $true)][string]$ReportDirectory,
    [Parameter(Mandatory = $true)][ValidateNotNullOrEmpty()][string]$Adapter,
    [string]$GuestShader,
    [string]$GdkDirectory = (Join-Path ${env:ProgramFiles(x86)} 'Microsoft GDK'),
    [switch]$PairedOnly,
    [switch]$Timed,
    [switch]$Saturated
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ReportDirectory)
if ($out -eq $repo -or $out.StartsWith($repo + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Keep hardware reports outside the checkout.'
}
if (Test-Path -LiteralPath $out) { throw 'Choose a new report directory.' }
$shader = (Resolve-Path -LiteralPath $Dxil).Path
if ((Get-FileHash -LiteralPath $shader).Hash -ne 'B7BB04A719E6BC38F41939975C63A768CDA52982A02202E1FED732A751C6144C') {
    throw 'Expected the archived Native Wave64 DXIL for CS_CollisionRaytraced.'
}
if ($PairedOnly -and !$GuestShader) { throw 'Paired-only execution needs the original Xbox container.' }
if ($GuestShader) {
    $guest = (Resolve-Path -LiteralPath $GuestShader).Path
    $include = (Resolve-Path -LiteralPath (Join-Path $GdkDirectory '261000/xbox/include/gen9')).Path
}

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$install = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$install) { throw 'MSVC x64 build tools are required.' }
$vcvars = Join-Path $install 'VC/Auxiliary/Build/vcvars64.bat'
$null = New-Item -ItemType Directory -Path $out
Push-Location -LiteralPath $out
try {
    $build = @(
        "@call `"$vcvars`" >nul"
        '@if errorlevel 1 exit /b 1'
        "@cl /nologo /EHsc /std:c++20 /O2 /W4 /WX /MT `"$PSScriptRoot/probe.cpp`" /Fe:dxr-probe.exe /link d3d12.lib dxgi.lib"
    )
    if ($GuestShader) {
        $build += '@if errorlevel 1 exit /b 1'
        $build += "@cl /nologo /EHsc /std:c++20 /O2 /MT /I `"$include`" `"$PSScriptRoot/gen9-scene.cpp`" /Fe:gen9-scene.exe"
    }
    $build | Set-Content -LiteralPath 'build-probe.cmd' -Encoding ASCII
    cmd /d /c build-probe.cmd
    if ($LASTEXITCODE) { throw "MSVC failed ($LASTEXITCODE)." }
    $ErrorActionPreference = 'Continue'
    if (!$PairedOnly) {
        & ./dxr-probe.exe collision-wave64 $shader $Adapter --debug 2>&1 | Tee-Object -FilePath 'collision-validation.log'
        if ($LASTEXITCODE) { throw "Collision regression failed ($LASTEXITCODE)." }
        if ($Timed) {
            & ./dxr-probe.exe collision-wave64 $shader $Adapter --timed 2>&1 | Tee-Object -FilePath 'collision-timing.log'
            if ($LASTEXITCODE) { throw "Collision timing failed ($LASTEXITCODE)." }
        }
        if ($Saturated) {
            & ./dxr-probe.exe collision-wave64 $shader $Adapter --saturated 2>&1 |
                Tee-Object -FilePath 'collision-saturated.log'
            if ($LASTEXITCODE) { throw "Collision saturation sweep failed ($LASTEXITCODE)." }
        }
    }
    if ($GuestShader) {
        & ./gen9-scene.exe $out --collision
        if ($LASTEXITCODE) { throw "Gen9 BVH or CPU oracle failed ($LASTEXITCODE)." }
        Copy-Item -LiteralPath $guest -Destination 'collision.gfx10'
        $saved = @{}
        foreach ($variable in 'VICTORY_HW_RT', 'XORCIST_GEN9_TRAVERSAL_FIXTURE', 'XORCIST_GEN9_ADDRESS_AUDIT') {
            $saved[$variable] = [Environment]::GetEnvironmentVariable($variable, 'Process')
        }
        Push-Location -LiteralPath $repo
        try {
            $env:VICTORY_HW_RT = '0'
            $env:XORCIST_GEN9_TRAVERSAL_FIXTURE = $out
            $env:XORCIST_GEN9_ADDRESS_AUDIT = '0'
            cargo test --locked --offline -p victory-shader --lib export_original_collision_software -- --ignored --nocapture 2>&1 |
                Tee-Object -FilePath (Join-Path $out 'collision-translate.log')
            if ($LASTEXITCODE) { throw "Collision translation failed ($LASTEXITCODE)." }
        } finally {
            Pop-Location
            foreach ($variable in $saved.Keys) { [Environment]::SetEnvironmentVariable($variable, $saved[$variable], 'Process') }
        }
        $modes = if ($PairedOnly) { @('PairedBaseline', 'PairedSelective') } else { @('Native', 'PairedBaseline', 'PairedSelective') }
        foreach ($mode in $modes) {
            $probeMode = if ($mode -eq 'Native') { 'collision-software64' } else { 'collision-software32' }
            & ./dxr-probe.exe $probeMode "$mode.dxil" $Adapter --debug 'collision.bvh' 2>&1 |
                Tee-Object -FilePath "$mode-validation.log"
            if ($LASTEXITCODE) { throw "Collision software regression failed for $mode ($LASTEXITCODE)." }
            if ($Timed) {
                & ./dxr-probe.exe $probeMode "$mode.dxil" $Adapter --timed 'collision.bvh' 2>&1 |
                    Tee-Object -FilePath "$mode-timing.log"
                if ($LASTEXITCODE) { throw "Collision software timing failed for $mode ($LASTEXITCODE)." }
            }
            if ($Saturated) {
                & ./dxr-probe.exe $probeMode "$mode.dxil" $Adapter --saturated 'collision.bvh' 2>&1 |
                    Tee-Object -FilePath "$mode-saturated.log"
                if ($LASTEXITCODE) { throw "Collision software saturation sweep failed for $mode ($LASTEXITCODE)." }
            }
        }
        $scenarios = @('empty', 'terminal', 'mixed', 'alpha-accepted', 'overlap')
        if ($Saturated) { $scenarios += 'mixed-32', 'mixed-128', 'mixed-512', 'mixed-2048' }
        foreach ($scenario in $scenarios) {
            $hashes = @(foreach ($mode in $modes) { (Get-FileHash -LiteralPath "$mode.$scenario.uav").Hash })
            if (@($hashes | Select-Object -Unique).Count -ne 1) { throw "Collision UAVs differ in $scenario." }
            "$scenario $($hashes[0])" | Tee-Object -FilePath 'collision-differential.log' -Append
        }
    }
} finally {
    Pop-Location
}
