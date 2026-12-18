param(
    [Parameter(Mandatory = $true)][string]$OutputDirectory,
    [string]$GdkDirectory = 'D:/Projects/Microsoft GDK/261000'
)

$ErrorActionPreference = 'Stop'
$out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
if ($out -eq $repo -or $out.StartsWith($repo + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Put the GDKX fixtures outside the checkout.'
}
$xdxc = (Resolve-Path (Join-Path $GdkDirectory 'xbox/bin/gen9/xdxc.exe')).Path
$source = Join-Path $PSScriptRoot 'gdk-cohorts.hlsl'
New-Item -ItemType Directory -Force -Path $out | Out-Null
Push-Location -LiteralPath $out
try {
    # XDXC writes successful strip summaries to stderr.
    $ErrorActionPreference = 'Continue'
    foreach ($threads in 31, 32, 33, 48, 63, 64, 65, 96, 128) {
        foreach ($width in 32, 64) {
            $waveDefine = if ($width -eq 32) { @('-D', '__XBOX_ENABLE_WAVE32=1') } else { @() }
            $entries = @('cohorts')
            if ($threads -eq 64) { $entries = @('half_exchange', 'local_peer') }
            if ($threads -eq 128) { $entries += 'guarded_lds', 'group_branch' }
            foreach ($entry in $entries) {
                foreach ($opt in 'Od', 'O1', 'O2', 'O3') {
                    $prefix = "$entry-$threads-wave$width-$opt"
                    & $xdxc -T cs_6_6 -E $entry "-$opt" -D "THREADS=$threads" -D "WIDTH=$width" @waveDefine `
                        -requireacoprecompile -Fo "$prefix.cso" --dxil "$prefix.raw.cso" -Fh "$prefix.h" $source
                    if ($LASTEXITCODE) { throw "XDXC failed for $prefix ($LASTEXITCODE)." }
                    & $xdxc --strip DXIL,ILDB,ILDN,STAT "$prefix.cso" -Fo "$prefix.aco-only.cso"
                    if ($LASTEXITCODE) { throw "XDXC strip failed for $prefix ($LASTEXITCODE)." }
                }
            }
        }
    }
} finally {
    Pop-Location
}
