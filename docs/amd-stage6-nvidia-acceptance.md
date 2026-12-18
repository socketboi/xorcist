# Stage 6 Radeon acceptance of dev/nvidia

The separate checkout of `d63e62fa9e0ae2d07fcf249f3c2829a9b5ee9cd8`
ran on Radeon 780M driver `32.0.32029.2010`. The unmodified portable
diagnostic runner selected the physical adapter and disabled
`GPU_OWNED`. Across 26 cases, 23 passed and three failed.

| Contract | Result |
|---|---|
| Depth Twin inheritance with no receiving DSV clear | Native Compute inherited the active physical D32 alias for both UAV and SRV. The partial RMW texels matched and the sampling fixture verified the inherited bytes before the first UAV. |
| Partial Compute UAV publication | D32 partial RMW matched on Compute and Direct. D32S8 separately wrote depth and stencil on different array slices, with all subresources verified. |
| Physical aliases | A → B → A depth ownership and current twin generation passed. Named ResourceBarrierX waited for the matching backing and did not impose transfers on the disjoint case. |
| Multi-queue replay | Direct, Compute and Copy returned all 256 expected bytes. Transformed ExecuteIndirect with GPU-generated counts and simultaneous flights also passed. |
| BLAS/TLAS | Clone and compact passed. Geometry remap reused the same guest VA with different backing. The two-TLAS differential matched at both wave widths before and after updates. |
| Writable mapped textures | General coverage remains pending in this revision. Native raw UAV and depth UAV publication have specific passing fixtures. |

The three failures remain `texture-array-srv`, `texture-backing-srv`
and `texture-detile-reuse`. They report the same stale prefix after
the GPU write as in Stage 5. The [GPU-only predication study](amd-stage6-predication.md)
provides a separate route for evaluating remedies. No NVIDIA runtime
changes were applied during this acceptance.

The [Stage 5 case selection](amd-stage5-nvidia-acceptance.md) reproduces
the common checks. Add the two cases
`direct-compute-depth-inherit-uav` and `direct-compute-depth-inherit-srv`
when using the `d63e62fa` diagnostic bundle.
