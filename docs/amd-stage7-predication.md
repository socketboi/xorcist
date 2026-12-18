# GPU-only conditional publication to a mapped typed texture

The Stage 7 probe uses a reserved input buffer at a stable GPU virtual
address. Each of two independent slots has two physically distinct
tiles, initially populated with different payloads. Direct remaps the
input and writes the predicate and indirect count on GPU. Compute
can have both consumers waiting at their gate while the producer
retires. Each slot retains its allocations, mapping heap, recorded
list, and its own views and readback until the fence.

The consumer updates six texels in one mip of one array slice through
an R8G8B8A8_UINT UAV. All four subresources are inspected after every
submission. A false condition preserves the last published value and
neighbouring texels. Input tiles and initial texture data are uploaded
once before the loop. There is no CPU predicate readback or payload
upload between executions. The diagnostic reads the GPU controls and
texture only after both flights retire.

| Radeon path | Wrong payloads | CPU recording median | GPU operation median |
|---|---:|---:|---:|
| Mutable Compute replay | 29/40 | 0 µs | 4.34 µs |
| Fresh Compute | 0/40 | 785.75 µs | 5.26 µs |
| GPU-generated ExecuteIndirect | 0/40 | 0 µs | 12.92 µs |
| Shader-guarded copy | 0/40 | 0 µs | 2.60 µs |

WARP passed all 160 cases using the same DXIL. The GPU timings bracket
the conditional consumer operation. They omit the common producer,
remap and verification copies. The failed replay time is diagnostic.
The debug layer reported buffer initial state normalisation.

```powershell
& .\scripts\dxr-probe\build.ps1 -OutputDirectory D:\stage7-build
& .\scripts\dxr-probe\run-predicate.ps1 -MappedTexture -DebugLayer `
    -BuildDirectory D:\stage7-build -ReportDirectory D:\stage7-texture -Adapter 'Radeon 780M'
```

The report lists paths that passed all cases in this capability probe.
For runtime selection, also require a compatible typed UAV format and
creation flags for the destination, exact layout coverage, and the same
resource-ordering and lifetime guarantees. Scope a cached decision to
the adapter and driver plus the tested operation. Keep fresh Compute
as a correctness reference when the representation cannot take a
shader UAV write.

The NVIDIA runtime currently records native `CopyTextureRegion`
from a placed footprint into the mapped representation. A DISPATCH
command signature cannot conditionally encode that native copy.
The typed shader path is a potential replacement for some eligible
representations. It does not cover arbitrary compressed, sRGB, MSAA,
or depth/stencil copies. The Stage 7 probe checks a real remap and
preservation of adjacent texels and subresources. It does not qualify
the changes to runtime representation placement, tracking of physical
alias ranges, volatile view binding, and typed UAV lifetime required
to wire that path into NVIDIA. The three runtime texture fixtures
still fail on Radeon. No predication behavior in the runtime is
changed by this experiment.
