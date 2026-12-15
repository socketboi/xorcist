# Starts the title with the settings this fork is played with (README.md, "How to run it").
# It runs as the Series S, at 1280x720.
#   scripts\play.ps1 -Exe <path of your own copy's executable>
# -Safe         without the newer, faster ways (the first thing to try when something is wrong)
# -RayTracing   the title's own ray-traced indirect light: lit interiors, about a third slower
# -Build        target\diag (the default, the build all measurements are of) or target\release
# -More         other settings: -More @{XORCIST_PANEL='1'}
# Device-removed data keeps page faults only (XORCIST_D3D12_DRED=faults): the runtime's breadcrumbs
# after every command (=light) cost an RTX 2080 Ti about 37 ms of card time a frame. For a device
# loss: -More @{XORCIST_D3D12_DRED='light'}
# Run it from a normal window, not as administrator: the driver then keeps its shader cache elsewhere.
# These are the settings docs\findings.md was measured with. scripts\play-nvidia.ps1 and xorcist.exe play set
# more since (the heaps' records at the submit and the texture pool): to
# compare with those, pass them with -More.
param(
    [Parameter(Mandatory)][string]$Exe,
    [switch]$Safe,
    [switch]$RayTracing,
    [ValidateSet('diag', 'release')][string]$Build = 'diag',
    [hashtable]$More = @{}
)
$settings = @{
    XORCIST_RELAY = '2'; XORCIST_WIDE_BACK = '1'; XORCIST_CARD_REHASH_RUNS = '1'
    XORCIST_JOIN_COPIES = '1'; XORCIST_INDIRECT_WINDOW = '1'; XORCIST_RELAY_COPY = '1'; XORCIST_CARD_STEPS = '2'
    XORCIST_INDIRECT_BATCH = '2'; XORCIST_MAP_THREADS = '1'; XORCIST_TITLE_PRIORITIES = '0'; XORCIST_CARD_AWAKE = '0'
    XORCIST_SHOW_AFTER = '1'; XORCIST_D3D12_DRED = 'faults'
    XORCIST_DISPLAY_MODE = '1280x720'
}
if ($Safe) {
    $settings.XORCIST_UNDER_WIDE = '0'; $settings.XORCIST_LAND_ECHO = '0'
} else {
    $settings.XORCIST_THIN = '1'; $settings.XORCIST_JOIN_PARTS = '8'; $settings.XORCIST_UPLOAD_AHEAD = '1'
}
if ($RayTracing) { $settings.XORCIST_BVH_BUILDER = '1' }
foreach ($k in $More.Keys) { $settings[$k] = $More[$k] }

$xorcist = Join-Path $PSScriptRoot "..\target\$Build\xorcist.exe"
if (-not (Test-Path $xorcist)) { Write-Host "No $xorcist. Build it first (README.md)."; exit 1 }
if (-not (Test-Path $Exe)) { Write-Host "No $Exe."; exit 1 }
# (Other settings left over in this window go; where your files are, and which card, stay: the launcher's KEPT,
# apps\xorcist\src\play.rs. Without XORCIST_HOME here the files went to %LOCALAPPDATA%, #751.)
$paths = 'XORCIST_MENU_PAD', 'XORCIST_HOME', 'XORCIST_ADAPTER', 'XORCIST_CONFIG', 'XORCIST_GAME_DIR', 'XORCIST_CACHE_DIR', 'XORCIST_DATA_DIR', 'XORCIST_BCPACK_TABLES', 'XORCIST_STREAMLINE_DIR', 'XORCIST_FIDELITYFX_DIR', 'XORCIST_LOG'
Get-ChildItem Env:XORCIST_* | Where-Object { $_.Name -notin $paths } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
foreach ($k in $settings.Keys) { Set-Item "Env:$k" $settings[$k] }
$Exe = (Resolve-Path $Exe).Path
Push-Location (Join-Path $PSScriptRoot '..')   # xorcist.toml is looked for here
try { & $xorcist run $Exe --console series-s --execute } finally { Pop-Location }
exit $LASTEXITCODE
