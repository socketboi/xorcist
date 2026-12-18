param(
    [string]$DataDirectory = $env:XORCIST_DATA_DIR,
    [string]$GdkxDirectory = $env:GDKX_ROOT,
    [string]$GdkxDocumentation = $env:GDKX_DOC_ROOT,
    [string]$BcPackTables = $env:XORCIST_BCPACK_TABLES,
    [switch]$InstallToolchain
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
if (!$DataDirectory) { $DataDirectory = Join-Path (Split-Path -Parent $repo) 'xorcist-data' }
$data = [IO.Path]::GetFullPath($DataDirectory)
if ($data.TrimEnd('\') -eq $repo -or $data.StartsWith($repo + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'The Xorcist data directory must be outside the source checkout.'
}
if ($InstallToolchain) {
    if (!(Get-Command winget -ErrorAction SilentlyContinue)) { throw 'Windows Package Manager (winget) is required for -InstallToolchain.' }
    foreach ($id in 'Git.Git', 'Rustlang.Rustup') {
        winget install --id $id --exact --source winget
        if ($LASTEXITCODE) { throw "Installer exit code $LASTEXITCODE for $id. Open a new terminal if you just installed it." }
    }
    winget install --id Microsoft.VisualStudio.2022.BuildTools --exact --source winget --override '--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended'
    if ($LASTEXITCODE) { throw "Visual Studio Build Tools installer exit code $LASTEXITCODE." }
    Write-Host 'Open a new PowerShell session and run this script without -InstallToolchain.'
    return
}
foreach ($tool in 'git', 'cargo', 'rustup') {
    if (!(Get-Command $tool -ErrorAction SilentlyContinue)) { throw "Missing $tool. Install the toolchain and reopen PowerShell." }
}
$kits = Join-Path ([Environment]::GetEnvironmentVariable('ProgramFiles(x86)')) 'Windows Kits/10/bin'
if (!$env:XORCIST_RC -and !(Get-Command rc.exe -ErrorAction SilentlyContinue)) {
    $rc = Get-ChildItem -LiteralPath $kits -Directory -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending | ForEach-Object { Join-Path $_.FullName 'x64/rc.exe' } |
        Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    if (!$rc) { throw 'Install Windows SDK or set XORCIST_RC to the full path of rc.exe.' }
    $env:XORCIST_RC = $rc
}
if ($BcPackTables) { $env:XORCIST_BCPACK_TABLES = (Resolve-Path -LiteralPath $BcPackTables).Path }
if (!$GdkxDirectory) {
    $installedGdk = Join-Path ([Environment]::GetEnvironmentVariable('ProgramFiles(x86)')) 'Microsoft GDK'
    if (Test-Path -LiteralPath $installedGdk -PathType Container) { $GdkxDirectory = $installedGdk }
}
if ($GdkxDirectory) { $env:GDKX_ROOT = (Resolve-Path -LiteralPath $GdkxDirectory).Path }
if ($GdkxDocumentation) { $env:GDKX_DOC_ROOT = (Resolve-Path -LiteralPath $GdkxDocumentation).Path }
$env:XORCIST_DATA_DIR = $data
if (!$env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR = Join-Path $data 'build' }
if (!$env:XORCIST_CACHE_DIR) { $env:XORCIST_CACHE_DIR = Join-Path $data 'cache' }
if (!$env:XORCIST_DATA_DIR) { $env:XORCIST_DATA_DIR = Join-Path $data 'title-data' }
if (Test-Path -LiteralPath (Join-Path $repo '.git')) {
    $gitSettings = [ordered]@{
        'core.hooksPath' = '.githooks'
        'push.default' = 'simple'
        'push.followTags' = 'false'
        'pull.ff' = 'only'
        'fetch.prune' = 'true'
        'user.useConfigOnly' = 'true'
    }
    foreach ($setting in $gitSettings.GetEnumerator()) {
        git -C $repo config --local $setting.Key $setting.Value
        if ($LASTEXITCODE) { throw "Git setup failed for $($setting.Key)." }
    }
}
Write-Host "Data: $data"
Write-Host "Build: $env:CARGO_TARGET_DIR"
Write-Host "Cache: $env:XORCIST_CACHE_DIR"
