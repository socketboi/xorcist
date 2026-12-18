# DXR extents and ray origin on Radeon 780M and WARP

The Stage 4 DXIL and the same CPU expectations were run on Radeon 780M
driver `32.0.32029.2010` and Microsoft Basic Render Driver WARP
`10.0.26100.10068`. The latter advertised DXR 1.1 on this Windows
installation. Each backend gave identical readback for `-O3` and `-Od`.

| Case | CPU mismatches on Radeon | CPU mismatches on WARP |
|---|---:|---:|
| Triangle explicit commit | 32/86 | 34/86 |
| Triangle candidate observation | 26/86 | 34/86 |
| Procedural ray origin | 28/36 | 0/36 |

The Windows DXR specification gives an open interval for triangle
intersections and a closed interval for procedural hits. It defines
the ray point using the origin, direction and parametric distance.
The [Stage 4 probe](amd-stage4-dxr-extents.md) uses these geometric
expectations and records raw float words and ULP deltas.
[DXR extents](https://microsoft.github.io/DirectX-Specs/d3d/Raytracing.html#ray-extents)

WARP matched the inclusive triangle interpretation on all 86 inputs,
including ties at the upper extent. The 34 differences are extra hits or
candidates, with the same 17 per opacity group. WARP returned candidate T
unchanged in all 32 explicit-commit hits. The Radeon accepted fewer
boundary cases, and in all 19 successful nonopaque positive-`TMin`
commits returned candidate T plus `TMin`. The no-commit shader still
observes the discrepant boundary candidates. Boundary acceptance and
the commit distance shift are separate behaviours.

WARP matched the expected origin for all four procedural transforms.
Its 162 bit differences in that test were signed zeros at zero ULP.
Radeon instead returned the shifted origin for all 28 nonzero-`TMin`
cases. Candidate, committed and world-space origin reads all exhibited
the shift. The WARP comparison rules out a result shared by both
tested D3D12 paths and leaves the Radeon hardware-backed component
responsible for this difference unresolved.

| Contract or implementation | Evidence |
|---|---|
| Windows DXR specification | Open triangle extents, closed procedural extents and origin-based ray parameterisation. |
| Windows WARP | Inclusive triangle outcomes in this fixture, original procedural origin and unchanged explicit-commit T. |
| Radeon 780M | Boundary differences plus positive-`TMin` commit and origin shifts. |
| Xbox GDKX | Original oracle results were unavailable at the checked NVIDIA revision. Xbox behaviour remains unverified. |
| NVIDIA RTX | No matching RTX readback was available for these inputs. |

```powershell
$out = 'D:\stage5-dxr'
& .\scripts\dxr-probe\build.ps1 -OutputDirectory $out
foreach ($adapter in 'Radeon 780M', 'WARP') {
    foreach ($profile in 'O3', 'Od') {
        & "$out\dxr-probe.exe" triangle "$out\Triangle-$profile.dxil" $adapter `
            > "$out\$adapter-Triangle-$profile.jsonl"
        & "$out\dxr-probe.exe" triangle-observe "$out\TriangleObserve-$profile.dxil" $adapter `
            > "$out\$adapter-TriangleObserve-$profile.jsonl"
        & "$out\dxr-probe.exe" origin "$out\Origin-$profile.dxil" $adapter `
            > "$out\$adapter-Origin-$profile.jsonl"
    }
}
```
