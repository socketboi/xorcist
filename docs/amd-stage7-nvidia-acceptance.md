# Stage 7 Radeon acceptance of dev/nvidia

The tested NVIDIA revision was `93db232cc259f116478c3245ebfe739441d5388c`
in a detached checkout. The later fetched HEAD
`ad36475f78655cc4f2d7433cabeeb123d321471e` adds documentation only.
The portable runner selected the physical Radeon 780M and disabled
`GPU_OWNED`. The selection recorded 20 passes and three failures.

| Contract | Observed result |
|---|---|
| Depth/Stencil Twin | D32S8 Compute writes reached Direct on the correct plane and slice. A single stencil clear refreshed exactly one plane, mip and slice. |
| Physical overlap | The A → B → A depth ownership case retained current data. The named ResourceBarrierX fixture distinguished a matching physical backing from a disjoint range. This covers the fixture ranges. |
| Subresource generations | DSV refresh and Direct-to-Compute handoff passed. Array slice SRV preparation reached the same stale texture publication as the earlier runs. |
| GPU-only remap | Native remap and the basic mapped texture path passed. |
| Volatile descriptors | Raw SRV, raw UAV and sparse mixed tables passed. Volatile texture array and backing selection still failed after the GPU producer. |
| Multi-queue replay | Direct, Compute and Copy readback matched. Transformed ExecuteIndirect with concurrent flights passed. |
| Writable mapped textures | General coverage is still pending in this NVIDIA revision. The isolated [typed UAV experiment](amd-stage7-predication.md) covers a narrower contract. |

`texture-array-srv`, `texture-backing-srv` and `texture-detile-reuse`
returned the same stale bytes as Stage 6. The updated NVIDIA code did
not alter their failing Compute predicate replay behavior. No BLAS/TLAS
stress expansion was needed for these changes. The test selection
used the Stage 6 portable cases, with the three DXR lifecycle cases
omitted. [Stage 6 acceptance and commands](amd-stage6-nvidia-acceptance.md)
