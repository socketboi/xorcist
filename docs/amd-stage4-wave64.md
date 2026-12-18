# AMD Stage 4 Wave64 and inline RayQuery

The standalone Windows D3D12 probe ran on a Ryzen 7 8845HS with Radeon 780M
Graphics (PCI 1002:1900), Windows 11 build 26300 and driver 32.0.32029.2010.
The adapter reported DXR 1.1, SM 6.7 and wave widths 32–64. The Windows SDK
10.0.26100.0 supplied DXC 1.8.2502.11 (239921522) and DXIL 1.8.2502.11.

```powershell
& .\scripts\dxr-probe\run-wave.ps1 -ReportDirectory D:\xorcist-stage4-wave64
```

Use a new report directory outside the checkout. The runner saves adapter and
compiler details, source hashes, commands, disassembly, DXIL, full raw readback
with expected words, and the A/B summary. Pass `-Adapter` to select another
physical adapter or `-DxcDirectory` to choose another Windows SDK compiler.

| Shader | Lanes compared with CPU | Readback |
|---|---:|---|
| Wave64 `-O3` | 512 | PASS |
| Wave64 `-Od` | 512 | PASS |
| Paired Wave32 `-O3` | 512 | PASS |
| Paired Wave32 `-Od` | 512 | PASS |

The CPU constructs the per-lane partitions directly from seven disjoint AABBs
and known ray extents. Eight groups include an all-miss group, groups with one
inactive half, a sparse pair on lanes 31 and 32, and groups with up to seven
callbacks per lane. A second query commits a single known primitive for each
nonempty ray. The oracle checks candidate coverage, callback selection,
returning UAV atomics, LDS completion and exchange, the two halves of the EXEC
mask, nested waterfall selection, and committed status, primitive and float
distance bits. All 63 width-independent words per lane matched across the four
builds. The remaining word independently confirmed `WaveGetLaneCount()`.

The callback tests wave intrinsics on the hardware cohort that reaches it.
After reconvergence, the Wave32 variant exchanges logical Wave64 masks and
shuffle values via group barriers and LDS. This is a Windows HLSL reference for
the paired-wave contract. Xorcist's translator was checked separately with
`callback_firstlane_requires_a_common_path_for_paired_waves` (nine native and
nine paired cases), and its DXR fixtures passed native divergent triangle
callbacks, native and paired procedural callbacks, and all eight Stage 3
differential dispatches.

## Optimised callback timeout

In the initial probe, the inner waterfall used
`WaveActiveBallot(in_outer && key == inner_key)` and kept iterating while the
pending mask was nonempty. Both `-O3` widths timed out at the fence. Both
`-Od` widths passed. The AMD Bug Report Tool appeared during the experiment.
In the captured `-O3` DXIL the compiler placed one ballot in the `in_outer`
branch and another ballot with constant false in its sibling. A lane on the
false path receives an empty ballot and can retain the old pending mask.
That is a progress failure in the emitted control flow, before the driver
consumes DXIL. The probe now issues the ballot on the common path and
intersects its result with the pending mask. Each loop has a bound equal to
its four possible keys and reports an error if any work remains at that bound.
The optimised DXIL no longer contains the split ballot and the four builds
above complete with matching results. These observations apply to the tested
compiler, driver and adapter.
