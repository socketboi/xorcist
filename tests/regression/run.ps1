param([switch]$List)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$suites = @(
    @{ Name = 'XMem mappings, aliases, protection and concurrency'; Package = 'victory-hle'; Filter = 'modules::xmem::tests::' }
    @{ Name = 'Range lock exclusion and concurrent readers'; Package = 'victory-gpu'; Filter = 'watch::rangelock::tests::' }
    @{ Name = 'Readback coherency and texture allocation tickets'; Package = 'victory-gpu'; Filter = 'texback::tests::' }
    @{ Name = 'Graphics resource alias barriers'; Package = 'victory-gpu'; Filter = 'alias_rt::tests::' }
    @{ Name = 'Aliased resource lifetime'; Package = 'victory-gpu'; Filter = 'an_alias_source_is_held_after_the_title_releases_it' }
    @{ Name = 'DXR address remap for pending builds'; Package = 'victory-gpu'; Filter = 'instances_of_a_blas_not_built_yet_are_masked_never_given_its_old_structure' }
)

if ($List) {
    $suites | ForEach-Object { "{0} [{1} {2}]" -f $_.Name, $_.Package, $_.Filter }
    return
}

if ($env:OS -ne 'Windows_NT') {
    throw 'The Windows regression suite requires a Windows host.'
}

Push-Location -LiteralPath $repo
try {
    foreach ($suite in $suites) {
        Write-Output "Running $($suite.Name)"
        $ran = $false
        & cargo test --locked -p $suite.Package --lib $suite.Filter -- --test-threads=1 | ForEach-Object {
            if ($_ -match '^running [1-9]\d* tests?$') { $ran = $true }
            Write-Output $_
        }
        if ($LASTEXITCODE -ne 0) {
            throw "Regression suite failed ($LASTEXITCODE): $($suite.Name)"
        }
        if (!$ran) {
            throw "Regression suite matched no tests: $($suite.Name)"
        }
    }
} finally {
    Pop-Location
}
