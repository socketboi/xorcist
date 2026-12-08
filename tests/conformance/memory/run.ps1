param(
    [string]$OutputDirectory = (Join-Path ([System.IO.Path]::GetTempPath()) ('victory-memory-' + [guid]::NewGuid().ToString('N'))),
    [string]$CargoTargetDirectory = ''
)

$ErrorActionPreference = 'Stop'
if ($env:OS -ne 'Windows_NT') { throw 'The Win32 memory reference requires Windows.' }

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
if (!(Test-Path -LiteralPath $vswhere -PathType Leaf)) { throw 'Visual Studio Installer and x64 C++ Build Tools are required.' }
$vcvars = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -find 'VC/Auxiliary/Build/vcvars64.bat' | Select-Object -First 1
if (!$vcvars -or !(Test-Path -LiteralPath $vcvars -PathType Leaf)) { throw 'Could not find vcvars64.bat for the x64 C++ Build Tools.' }

$output = (New-Item -ItemType Directory -Path $OutputDirectory -Force).FullName
if (!$CargoTargetDirectory) { $CargoTargetDirectory = Join-Path $output 'cargo-target' }
$cargoTarget = (New-Item -ItemType Directory -Path $CargoTargetDirectory -Force).FullName
$log = Join-Path $output 'memory-conformance.log'

& (Join-Path $PSScriptRoot 'run-native.cmd') $vcvars $output $cargoTarget 2>&1 | Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) { throw "Memory conformance failed. Log at $log" }
$lines = Get-Content -LiteralPath $log

$expected = @(
    'PASS aliasing_and_remap',
    'PASS view_protection',
    'PASS concurrent_remap',
    'PASS failed_install_leaves_placeholder',
    'PASS rollback_restores_distinct_protections',
    'test modules::xmem::tests::physical_pages_map_alias_and_unmap ... ok',
    'test modules::xmem::tests::pages_mapped_again_hold_what_they_held ... ok',
    'test modules::xmem::tests::a_mapping_of_the_same_pages_is_left_alone ... ok',
    'test modules::xmem::tests::a_read_in_place_never_meets_the_gap_of_a_remapping ... ok',
    'test modules::xmem::tests::a_remap_with_an_unknown_page_leaves_the_pages_it_showed ... ok'
)
foreach ($line in $expected) {
    if ($lines -notcontains $line) { throw "Missing expected result '$line'. Log at $log" }
}
Write-Output "Verified memory reference and VIctory test outcomes. Log at $log"
