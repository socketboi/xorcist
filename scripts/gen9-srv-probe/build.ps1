#Requires -Version 7.0
param(
    [Parameter(Mandatory)][string]$OutputDirectory,
    [string]$GdkDirectory = (Join-Path ${env:ProgramFiles(x86)} 'Microsoft GDK')
)

$ErrorActionPreference = 'Stop'
$out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
if ($out -eq $repo -or $out.StartsWith($repo + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Keep compiled Gen9 artifacts outside the checkout.'
}
if (Test-Path -LiteralPath $out) { throw 'Choose a new output directory.' }
$sdk = (Resolve-Path -LiteralPath (Join-Path $GdkDirectory '261000/xbox')).Path
$dxc = Join-Path $sdk 'bin/gen9/dxc.exe'
$platform = Join-Path $sdk 'lib/x64/xgameplatform.lib'
$console = Join-Path $sdk 'lib/gen9/d3d12_xs.lib'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$install = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$install) { throw 'MSVC x64 build tools are required.' }
$vcvars = Join-Path $install 'VC/Auxiliary/Build/vcvars64.bat'
$shader = Join-Path $PSScriptRoot 'probe.hlsl'
$source = Join-Path $PSScriptRoot 'probe-source.txt'
$null = New-Item -ItemType Directory -Path $out

Push-Location -LiteralPath $out
try {
    foreach ($name in 'cube', '2d', 'cube-attenuation', '2d-attenuation') {
        $cube = [int]$name.StartsWith('cube')
        $attenuation = [int]$name.EndsWith('attenuation')
        & $dxc -T cs_6_6 -E main "-DPROBE_CUBE=$cube" "-DPROBE_ATTENUATION=$attenuation" -Fo "$name.cso" -Fc "$name.isa.txt" $shader
        if ($LASTEXITCODE) { throw "Gen9 shader build failed for $name." }
        $dimension = if ($cube) { 'CUBE' } else { '2D' }
        if (!(Select-String -Quiet -LiteralPath "$name.isa.txt" -Pattern "image_sample_l\s.*SQ_RSRC_IMG_${dimension}(\s|$)")) {
            throw "Gen9 disassembly is missing the required explicit-LOD instruction for $name."
        }
    }
    & $dxc -dumpbin -extractrootsignature -Fo probe.root cube.cso
    if ($LASTEXITCODE) { throw 'Could not extract the Gen9 root signature.' }
    & $dxc -dumpbin -extractrootsignature -Fo attenuation.root cube-attenuation.cso
    if ($LASTEXITCODE) { throw 'Could not extract the Gen9 attenuation root signature.' }

    $compile = "@cl /nologo /EHsc /std:c++20 /O2 /MD /W4 /I`"$sdk/include/gen9`" /I`"$sdk/include`" /Tp`"$source`""
    @(
        "@call `"$vcvars`" >nul"
        '@if errorlevel 1 exit /b 1'
        "$compile /DPROBE_DEVPC=1 /Fe:probe-devpc.exe /Fo:probe-devpc.obj"
        '@if errorlevel 1 exit /b 1'
        "$compile /DPROBE_DEVPC=0 /D_GAMING_XBOX /D_GAMING_XBOX_SCARLETT /DWINAPI_FAMILY=WINAPI_FAMILY_GAMES /Fe:probe.exe /Fo:probe.obj /link /NODEFAULTLIB:kernel32.lib /LIBPATH:`"%VCToolsInstallDir%lib\onecore\x64`" `"$console`" `"$platform`""
        '@if errorlevel 1 exit /b 1'
        '@dumpbin /imports probe.exe > probe-imports.txt'
        '@if errorlevel 1 exit /b 1'
        '@echo %VCToolsRedistDir%>redist-root.txt'
    ) | Set-Content -LiteralPath build.cmd -Encoding ASCII
    cmd /d /c build.cmd
    if ($LASTEXITCODE) { throw 'Building the Gen9 and DevPC harnesses failed.' }
    $redist = Join-Path (Get-Content -Raw -LiteralPath 'redist-root.txt').Trim() 'onecore/x64'
    $crt = Get-ChildItem -LiteralPath $redist -Directory -Filter 'Microsoft.VC14*.CRT' |
        Sort-Object Name -Descending | Select-Object -First 1
    if (!$crt) { throw 'The MSVC x64 OneCore runtime is required for the console layout.' }
    $layout = (New-Item -ItemType Directory -Path 'console').FullName
    Copy-Item -LiteralPath 'probe.exe', 'cube.cso', '2d.cso', 'probe.root',
        'cube-attenuation.cso', '2d-attenuation.cso', 'attenuation.root' -Destination $layout
    Get-ChildItem -LiteralPath $crt.FullName -Filter '*.dll' -File | Copy-Item -Destination $layout

    $devpc = Join-Path $sdk 'bin/devpctools/gen9'
    foreach ($case in 'cube', '2d', 'bc7-2d', 'bc7-raw-2d', 'cube-null', '2d-null',
        'cube-with-2d', 'cube-with-bc7', 'cube-with-raw-bc7',
        'cube-attenuation', 'bc7-attenuation-2d', 'cube-with-raw-bc7-attenuation', 'zero-va', 'zero-va-15') {
        & './probe-devpc.exe' $case $devpc | Tee-Object -FilePath 'devpc.log' -Append
        if ($LASTEXITCODE) { throw "DevPC case $case failed ($LASTEXITCODE)." }
    }
} finally {
    Pop-Location
}
