# Radeon 780M — inline DXR `CommittedRayT()` changes between reads

## Standalone reproduction for NVIDIA and AMD

`scripts/dxr-probe` builds a Windows executable using D3D12 and DXGI. `committed-repro` builds two separate scenes with one primitive and one instance each. Both scenes use identity transforms and a ray from `(0,0,0)` in direction `(0,0,1)` with `TMax=8`. The two `TMin` values are `0` and `0.5`. The nonopaque triangle intersects at `t=4`. The procedural candidate is an AABB, and its shader callback commits an authored plane at `t=3` after checking the interval. `committed-geometry` runs the full 54-row matrix with translation, non-uniform scaling, exact bounds and adjacent floats.

A single query first calls `Proceed()`. The shader checks the candidate type, records candidate identity and commits the hit using the matching API. It checks `CommittedStatus()`, then calls `CommittedRayT()` twice with no intervening query mutation. The third read follows a `Proceed()` that returns false. The query stays committed, and the instance, geometry and primitive IDs are all zero in both adapters' minimal cases. The observed difference appears on the first read for triangles and the second read for procedural hits. With one primitive, candidate reordering cannot account for either discrepancy. [DXR inline ray-query contract](https://microsoft.github.io/DirectX-Specs/d3d/Raytracing.html#inline-raytracing)

| Primitive | `TMin` | Candidate T or explicit procedural input | Radeon 780M committed reads | WARP committed reads |
|---|---:|---:|---|---|
| Triangle | 0 | 4 | 4, 4, 4 | 4, 4, 4 |
| Triangle | 0.5 | 4 | 4.5, 5, 5.5 | 4, 4, 4 |
| Procedural | 0 | 3 | 3, 3, 3 | 3, 3, 3 |
| Procedural | 0.5 | 3 | 3, 3.5, 4 | 3, 3, 3 |

O3 and Od produce identical result rows for each adapter. Each Radeon profile passes two of the four minimal rows, and each WARP profile passes all four. The debug layer emitted warning 1328 about buffers created in `COMMON` and emitted zero errors. DXC validation was enabled and both binaries were accepted as D3D12 compute pipelines on both adapters. The DXIL disassembly shows three calls to opcode 200 with the same query handle. Root cause below the DXIL interface remains open. The matrix's separate triangle endpoint failures also occur on WARP and are kept distinct from the stable-identity, in-range failures above.

Windows 11 Pro build `26300` with system `d3d12.dll`, `D3D12Core.dll` and `dxgi.dll` version `10.0.26100.10068`. Radeon 780M package `26.11.2`, display driver `32.0.32029.2010`, DXR tier 1.1. WARP `10.0.26100.10068`, DXR tier 1.1. Windows SDK DXC and validator `1.8.2502.11` (DXC commit `239921522`), Shader Model 6.5, DXIL 1.5, validator metadata 1.8.

| Binary | SHA-256 |
|---|---|
| `CommittedGeometry-O3.dxil` | `794032b88b46f56a9e37a53ef2a62c7418a8ab287bdc5395011f1cdc29f9dce0` |
| `CommittedGeometry-Od.dxil` | `47eabebc0ce64bab6120a00e8fc56c7b0f0a608b398bc1e2d2a8d5ad13056705` |

```powershell
$out = 'D:/xorcist-stage13-20261204/committed-t'
$dxc = 'C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64'
& scripts/dxr-probe/build.ps1 -OutputDirectory $out -DxcDirectory $dxc
$env:XORCIST_GPU_OWNED = '0'
foreach ($adapter in 'Radeon 780M', 'WARP') {
    foreach ($profile in 'O3', 'Od') {
        $shader = "$out/CommittedGeometry-$profile.dxil"
        Get-FileHash $shader
        & "$out/dxr-probe.exe" committed-repro $shader $adapter --debug
        & "$out/dxr-probe.exe" committed-geometry $shader $adapter --debug
    }
}
```

For RTX, use the same commands with the adapter substring `NVIDIA` and verify the binary hashes. RTX was unavailable on this rig. The local report directory retains the DXIL, disassembly, versions, debug output and all readback rows. This report is prepared for external submission after review.
