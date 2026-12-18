# Radeon 780M DXR extents and ray attributes

The standalone Windows D3D12 probe used the [Stage 4 Wave64 test
stand](amd-stage4-wave64.md). DXC `-O3` and `-Od` produced identical
readback words for each of the cases below. The probe preserves the strict
geometric verdict and reports raw float words plus signed ULP distances.
Signed zero differences remain visible in the raw words and have distance
zero. The profile comparison includes signed zero bits.

```powershell
$out = 'D:\xorcist-stage4-dxr-extents'
& .\scripts\dxr-probe\build.ps1 -OutputDirectory $out
$cases = @{ Triangle = 'triangle'; TriangleObserve = 'triangle-observe'; Origin = 'origin' }
foreach ($shader in 'Triangle', 'TriangleObserve', 'Origin') {
    foreach ($profile in 'O3', 'Od') {
        & "$out\dxr-probe.exe" $cases[$shader] "$out\$shader-$profile.dxil" 'Radeon 780M' `
            > "$out\$shader-$profile.jsonl" 2> "$out\$shader-$profile.stderr.log"
    }
}
```

| Probe | Rows | Rows differing from CPU per profile |
|---|---:|---:|
| Triangle, explicit commit | 86 | 32 |
| Triangle, candidate observation | 86 | 26 |
| Procedural ray origin | 36 | 28 |

With the same triangle represented as opaque or nonopaque, both paths
reported 10 hits or candidates at extents where the strict CPU model rejected
the geometric intersection. Nine rows have `TMin` equal to the exact
geometric hit distance. One has geometric `t = TMax = 2` and a candidate
distance of `0x3fffffff`, one ULP below 2. That row straddles the boundary
because the observed distance differs from the geometric distance. In three
interior rows the candidate or opaque hit was also one ULP below 2. Candidate
and committed barycentrics were exactly `(0.25, 0.5)` where defined. In all
19 nonopaque hits with positive `TMin`, explicit commit returned
`float(CandidateTriangleRayT + TMin)`. As an example, a ray with
`TMin = 2` and geometric `t = 3` reported candidate `3` and committed
`5`. The no-commit variant still saw the same candidate and left the
nonopaque committed status empty. Opaque traversal did not add `TMin`.

For identity, translation, a 90-degree rotation and non-uniform scaling, the
28 positive-`TMin` rows returned the same shifted object-space origin for
candidate and committed hits. The world-space origin also shifted.
Both shifts matched `Origin + TMin * Direction` in the respective space.
Directions and committed distances matched bitwise. World-to-object
matrices had 198 signed-zero differences across candidate and committed
records, each at zero ULP distance. The object-to-world matrices matched
bitwise. The positive-`TMin` origin differences reached 2,131,755,008
ordered float steps in object space and 2,165,309,440 in world space,
including values crossing zero.

The standalone path contains no Xorcist translator or runtime. The two
DXC profiles isolate the observations from an optimisation-level change.
The exact-boundary triangle row returning one ULP below the geometric hit
and the positive-`TMin) explicit-commit shift are distinct observations.
The evidence does not distinguish the Windows DXR runtime from the vendor
shader compiler or driver. This run used Windows SDK 10.0.26100.0.
An authorised local Xbox GDKX 261000 oracle was unavailable, so Xbox
contract parity remains unverified.
