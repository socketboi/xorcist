# Stage 5 Radeon acceptance of dev/nvidia

The separate NVIDIA checkout stayed at
`744bed273a2951f95d4123cb8aeec7638b013236`. The unmodified diagnostic
binary ran on Radeon 780M driver `32.0.32029.2010`. The runner selected
the physical adapter and disabled `GPU_OWNED`. The Stage 5 selection
recorded 21 passes and three failures.

| Contract | Stage 5 result |
|---|---|
| Depth/Stencil Twin | D32 UAV publication, D32S8 separate depth and stencil writes, DSV-to-Compute reads, and DSV refresh passed. |
| Physical aliases | A → B → A depth ownership passed. ResourceBarrierX waited for the matching backing and did not impose transfers on the disjoint case. |
| Writable mapped textures | A general writable mapped texture fixture is still pending in this revision. Native raw UAV coverage is present. |
| Volatile descriptors | Raw SRV, UAV and sparse mixed tables passed. Mapped texture array and backing switches failed after the GPU producer. |
| Transformed ExecuteIndirect | Four remaps, GPU-written counts, paired flights and exact output passed. |
| BLAS/TLAS lifecycle | Clone, compact and geometry remap passed. The differential checked eight Wave32/Wave64 dispatches across two TLASes before and after updates. |
| Multi-queue replay | Direct, Compute and Copy replay matched all 256 output bytes. |

`texture-array-srv`, `texture-backing-srv` and `texture-detile-reuse`
returned the same stale prefix as in Stage 4. The [standalone Stage 5
predication matrix](amd-stage5-predication.md) reproduces the relevant
Compute replay failure independently of the NVIDIA runtime.

Run the portable runner from the separate NVIDIA checkout with its
matching diagnostic bundle.

```powershell
& .\scripts\run-hardware-diagnostics.ps1 -BundleDirectory D:\nvidia-bundle `
    -ReportDirectory D:\stage5-nvidia-amd -Adapter 'Radeon 780M' -Cases `
    native-remap,texture-remap,texture-array-srv,texture-backing-srv,volatile-buffer-srv, `
    volatile-buffer-uav,volatile-buffer-table,texture-detile-reuse,direct-compute-copy-indirect, `
    direct-compute-depth-srv,direct-compute-depth-uav,direct-compute-d32s8-uav,direct-compute-depth-physical, `
    native-replay,resource-barrier,depth-twin,depth-twin-refresh,existing-heap-aliases,descriptor-reuse, `
    fenced-flight,dxr-build-clone-compact,dxr-geometry-after-remap,dxr-differential
```
