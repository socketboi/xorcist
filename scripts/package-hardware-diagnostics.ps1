param(
    [Parameter(Mandatory = $true)][string]$OutputDirectory,
    [string]$HtileOracle,
    [string]$CopyOracle,
    [string]$TargetDirectory = $env:CARGO_TARGET_DIR,
    [string]$DxcDirectory
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$htile = if ($HtileOracle) { (Resolve-Path -LiteralPath $HtileOracle).Path }
$copy = if ($CopyOracle) { (Resolve-Path -LiteralPath $CopyOracle).Path }
$out = [IO.Path]::GetFullPath($OutputDirectory)
if ($out.TrimEnd('\') -eq $root -or $out.StartsWith($root + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Put the diagnostic bundle outside the checkout.'
}
New-Item -ItemType Directory -Force -Path $out | Out-Null
$name = 'xorcist-hardware-win-x64-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$stage = Join-Path $out $name
$bin = Join-Path $stage bin
$oracle = Join-Path $stage oracle
New-Item -ItemType Directory -Path $stage, $bin, $oracle | Out-Null

$offline = $env:CARGO_NET_OFFLINE
$target = $env:CARGO_TARGET_DIR
Push-Location -LiteralPath $root
try {
    $env:CARGO_NET_OFFLINE = 'true'
    if ($TargetDirectory) { $env:CARGO_TARGET_DIR = [IO.Path]::GetFullPath($TargetDirectory) }
    if (!(rustc -vV | Select-String '^host: x86_64-pc-windows-msvc$') -or
        ($env:CARGO_BUILD_TARGET -and $env:CARGO_BUILD_TARGET -ne 'x86_64-pc-windows-msvc')) {
        throw 'Use an x64 Windows MSVC Rust toolchain for this bundle.'
    }
    $messages = cargo test --locked --lib --no-run --message-format=json `
        -p xorcist-gpu -p xorcist-hle -p xorcist-shader `
        --features xorcist-gpu/diagnostics,xorcist-hle/diagnostics,xorcist-shader/host
    $buildStatus = $LASTEXITCODE
    $exe = @{}
    foreach ($line in $messages) {
        $message = $line | ConvertFrom-Json
        if ($message.reason -eq 'compiler-message' -and $message.message.rendered) {
            Write-Host $message.message.rendered
        }
        if ($message.reason -eq 'compiler-artifact' -and $message.profile.test -and $message.executable) {
            $exe[$message.target.name] = $message.executable
        }
    }
    if ($buildStatus) { throw "Cargo failed ($buildStatus)." }
    foreach ($id in 'gpu', 'hle', 'shader') {
        if (!$exe["xorcist_$id"]) { throw "Cargo did not report the $id test executable." }
        Copy-Item -LiteralPath $exe["xorcist_$id"] -Destination (Join-Path $bin "$id-tests.exe")
    }
    $probeBuild = Join-Path $out "$name-dxr-build"
    $probe = New-Item -ItemType Directory -Path (Join-Path $stage 'dxr-probe')
    & (Join-Path $PSScriptRoot 'dxr-probe/build.ps1') -OutputDirectory $probeBuild -DxcDirectory $DxcDirectory
    Get-ChildItem -LiteralPath $probeBuild -File | Where-Object { $_.Extension -in '.exe', '.dxil', '.ll', '.txt' } |
        Copy-Item -Destination $probe.FullName
    if ($htile) { Copy-Item -LiteralPath $htile -Destination (Join-Path $oracle 'htile.csv') }
    if ($copy) { Copy-Item -LiteralPath $copy -Destination (Join-Path $oracle 'copy.log') }
    Copy-Item -LiteralPath (Join-Path $root 'LICENSE') -Destination $stage
    Copy-Item -LiteralPath (Join-Path $root 'docs/hardware-diagnostics.md') -Destination (Join-Path $stage 'README.md')
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'run-hardware-diagnostics.ps1') -Destination (Join-Path $stage 'Run-Diagnostics.ps1')
    @(
        "Local HEAD $(git rev-parse HEAD)"
        'Test executables built from the working tree with its local changes.'
        (rustc --version)
        if ($htile) { "HTile oracle SHA256 $((Get-FileHash -LiteralPath $htile).Hash)" }
        if ($copy) { "Copy oracle SHA256 $((Get-FileHash -LiteralPath $copy).Hash)" }
    ) | Set-Content -LiteralPath (Join-Path $stage 'BUILD.txt') -Encoding UTF8
    Get-ChildItem -LiteralPath $stage -File -Recurse | Sort-Object FullName | ForEach-Object {
        '{0}  {1}' -f (Get-FileHash -LiteralPath $_.FullName).Hash, $_.FullName.Substring($stage.Length + 1)
    } | Set-Content -LiteralPath (Join-Path $stage 'SHA256SUMS.txt') -Encoding ASCII
    $zip = Join-Path $out "$name.zip"
    Compress-Archive -Path (Join-Path $stage '*') -DestinationPath $zip -CompressionLevel Optimal
    Get-Item -LiteralPath $zip | Select-Object FullName, Length
    Get-FileHash -LiteralPath $zip
} finally {
    $env:CARGO_NET_OFFLINE = $offline
    $env:CARGO_TARGET_DIR = $target
    Pop-Location
}
