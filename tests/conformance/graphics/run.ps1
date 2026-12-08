param([Parameter(Mandatory)][string]$OutputDirectory)

$ErrorActionPreference = 'Stop'
if ($env:OS -ne 'Windows_NT') { throw 'The D3D12 reference requires Windows.' }
Get-Command cl.exe -ErrorAction Stop | Out-Null
$destination = New-Item -ItemType Directory -Path $OutputDirectory -Force
$source = Join-Path $PSScriptRoot 'reference.cpp'
$object = Join-Path $destination.FullName 'graphics-reference.obj'
$binary = Join-Path $destination.FullName 'graphics-reference.exe'

& cl.exe /nologo /EHsc /std:c++17 /W4 /WX "/Fo$object" "/Fe$binary" $source d3d12.lib dxgi.lib
if ($LASTEXITCODE -ne 0) { throw "Reference build failed ($LASTEXITCODE)" }
& $binary
if ($LASTEXITCODE -ne 0) { throw "D3D12 WARP reference failed ($LASTEXITCODE)" }
