param(
    [Parameter(Mandatory = $true)][string]$ReportDirectory,
    [string]$Adapter = 'Radeon 780M',
    [string]$DxcDirectory,
    [string]$Python = 'python',
    [ValidateRange(1, 25)][int]$Samples = 7
)

$ErrorActionPreference = 'Stop'
$report = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ReportDirectory)
if (Test-Path -LiteralPath $report) { throw 'Choose a new report directory.' }
if (!$DxcDirectory) {
    $kits = Join-Path ([Environment]::GetEnvironmentVariable('ProgramFiles(x86)')) 'Windows Kits/10/bin'
    $DxcDirectory = Get-ChildItem -LiteralPath $kits -Directory | Sort-Object Name -Descending |
        ForEach-Object { Join-Path $_.FullName 'x64' } |
        Where-Object { Test-Path -LiteralPath (Join-Path $_ 'dxc.exe') } | Select-Object -First 1
}
$dxc = (Resolve-Path -LiteralPath (Join-Path $DxcDirectory 'dxc.exe')).Path
$build = Join-Path $report 'build'
& (Join-Path $PSScriptRoot 'build.ps1') -OutputDirectory $build -DxcDirectory $DxcDirectory
$generator = Join-Path $PSScriptRoot 'cfg.py'
$source = Join-Path $PSScriptRoot 'cfg.hlsl'
$exe = Join-Path $build 'dxr-probe.exe'
& $Python $generator --emit (Join-Path $report 'cfg-schedule.hlsli') > (Join-Path $report 'cfg.json')
if ($LASTEXITCODE) { throw 'CFG generation failed.' }

$modes = @(
    @{ name = 'native'; mode = 0; width = 64 },
    @{ name = 'paired'; mode = 1; width = 32 },
    @{ name = 'selective'; mode = 2; width = 32 }
)
$variants = foreach ($profile in 'O3', 'Od') {
    foreach ($mode in $modes) {
        $name = "$($mode.name)-$profile"
        $code = Join-Path $report "$name.dxil"
        $disassembly = Join-Path $report "$name.ll"
        $arguments = @('-T','cs_6_6','-E','CfgMain',"-DCFG_MODE=$($mode.mode)","-DHOST_WAVE=$($mode.width)",
            "-$profile",'-I',$report,'-Fo',$code,'-Fc',$disassembly,$source)
        $arguments | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $report "$name.compile.json")
        & $dxc @arguments
        if ($LASTEXITCODE) { throw "DXC failed for $name." }
        [pscustomobject]@{ name = $name; mode = "cfg$($mode.width)"; shader = $code }
    }
}
$logs = @()
for ($sample = 0; $sample -lt $Samples; ++$sample) {
    foreach ($variant in $variants) {
        $name = "$($variant.name)-$sample"
        $log = Join-Path $report "$name.jsonl"
        $arguments = @($variant.mode, $variant.shader, $Adapter)
        $arguments | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $report "$name.command.json")
        $ErrorActionPreference = 'Continue'
        try {
            & $exe @arguments > $log 2> (Join-Path $report "$name.stderr.log")
            $status = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = 'Stop'
        }
        if ($status) { throw "$name exited $status. See $log." }
        $logs += $log
    }
}
& $Python $generator --verify @logs | Tee-Object -FilePath (Join-Path $report 'ab.jsonl')
if ($LASTEXITCODE) { throw 'CPU oracle or A/B comparison failed.' }
