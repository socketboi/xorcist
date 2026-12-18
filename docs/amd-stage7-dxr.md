# RayQuery semantic snapshots

The standalone `Snapshot*` DXIL variants keep the first candidate
value in SSA through the callback. In the single-candidate nonopaque
triangle fixture, the snapshot supplies the guest-visible committed T
after Windows reports a successful native commit. The no-commit variant
keeps the original upper extent. Opaque traversal still reads native T.

The procedural fixture preserves the original world-space origin as a
shader input and computes the object-space origin using the candidate
or committed world-to-object matrix. It retains the submitted T only
after observing the procedural commit. The probe still executes all
queries, commits and callbacks. It leaves native hit acceptance
unchanged.

| CPU mismatches on Radeon 780M | Original | Snapshot |
|---|---:|---:|
| Explicit triangle commit | 32/86 | 26/86 |
| Triangle without commit | 32/86 | 26/86 |
| Procedural origin | 28/36 | 0/36 |

The original no-commit output differed across DXC profiles in 19
rows. All three snapshot readbacks matched bitwise across O3 and Od.
WARP still reported the same 34 triangle boundary mismatches and no
procedural origin mismatches for either implementation. Retaining
SSA values leaves unresolved boundary hits visible. The exact
transforms cover identity, translation, rotation and non-uniform
scaling with the Stage 6 dyadic inputs.

NVIDIA's original Gen9 CPU ShortStack result provides a stronger
reference than the Stage 6 source inspection. It ran synthetic Gen9
BLAS and TLAS inputs. Candidate and committed procedural origin used
the original ray origin in the transformed instance. Commit returned
the submitted procedural T. On the separate triangle grid, Gen9 CPU
accepted `t == TMin` in 18 rows where RTX's Windows path rejected it.
Both excluded the exact upper endpoint for those inputs. The findings
do not establish physical Xbox GPU parity. [NVIDIA Gen9 CPU oracle](https://gitlab.com/sminav/xorcist/-/blob/93db232cc259f116478c3245ebfe739441d5388c/docs/research/PHASE6-AMD-STAGE5-RTX.md)

The Windows interval contract and the Gen9 CPU boundary behavior remain
separate inputs to a semantic adapter. To integrate the snapshot idea,
the existing ray lifter would need SSA values tied to query state epochs
and proof that an opaque or later closer hit cannot replace the tracked
candidate. A single-candidate fixture does not establish that proof
for an arbitrary query. No origin or T correction was applied in the
translator. [Windows DXR extents](https://microsoft.github.io/DirectX-Specs/d3d/Raytracing.html#ray-extents)

Build with `scripts/dxr-probe/build.ps1`. The usual `triangle`,
`triangle-observe` and `origin` modes accept the corresponding
`SnapshotTriangle-*`, `SnapshotTriangleObserve-*` and
`SnapshotOrigin-*` DXIL.
