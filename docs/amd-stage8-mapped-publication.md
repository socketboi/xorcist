# Stage 8 mapped texture publication

The [source patch](amd-stage8-mapped-publication.patch.txt) applies in a
separate NVIDIA runtime checkout. It was built and run at `ad36475f`.
The change uses the existing mapped detiler, submission-time generation
checks, selected subresource footprints, alias snapshot and lifetime
tracking. It leaves the original command route available and adds a
diagnostic opt-in for mapped 2D and 2D-array `R8G8B8A8_UINT` textures that
can be allocated with the UAV flag and report typed UAV store support.

The existing version check produces the upload metadata consumed by the
patched GPU detiler. On a hit, the guarded detiler leaves scratch untouched.
The publication compute shader either checks that metadata before writing
texels or runs through `ExecuteIndirect` with dispatch dimensions generated
on the GPU from the same metadata. A zero X dimension launches no
publication threads. There is no CPU readback, extra texture staging upload,
queue migration, or additional queue-wide wait. The generation bookkeeping
still runs at submission and feeds both GPU alternatives.

The recording retains its immutable descriptor heap, scratch, and argument
buffer through retirement. It restores the destination and buffer states,
and the draw binder restores the original descriptor heaps. Two repeats in
the packed-mip fixture must leave the deliberate scratch poison unchanged.
The same fixture verifies six submissions and releasing the guest binding
behind a Compute wait. Array and backing tests use their original selected
mips, slices, remaps, and physical pages.

| Unchanged runtime fixture | Original route | Shader-guarded copy | GPU-generated ExecuteIndirect |
|---|---|---|---|
| texture-array-srv | FAIL | PASS | PASS |
| texture-backing-srv | FAIL | PASS | PASS |
| texture-detile-reuse | FAIL | PASS | PASS |
| All selected diagnostics, including capabilities | 11/14 | 14/14 | 14/14 |

These are Radeon 780M results for Windows driver 32.0.32029.2010.
The script records test-process duration, which includes device setup and
verification. Those numbers do not isolate publication cost. The Stage 7
standalone probe provides GPU timestamps for the same conditional routes
and for fresh Compute. Compressed, multisampled, depth/stencil and other
formats are outside the new typed route. Adapter qualification beyond this
rig and general writable mapped textures remain open.
[Stage 7 timestamp comparison](amd-stage7-predication.md)

## Reproduction

```powershell
# Run from a clean AMD checkout. Put the NVIDIA checkout and outputs outside it.
git worktree add --detach D:\stage8-runtime ad36475f
git -C D:\stage8-runtime apply (Resolve-Path .\docs\amd-stage8-mapped-publication.patch.txt)
Push-Location D:\stage8-runtime
try {
    $env:XORCIST_GPU_OWNED = '0'
    # XORCIST_BCPACK_TABLES must refer to the authorised local BCPack tables.
    cargo test --locked -p xorcist-gpu --features diagnostics --lib --no-run
    # Copy the executable printed by Cargo to D:\stage8-bundle\bin\gpu-tests.exe.
    # Set BUILD.txt in the bundle to the base revision and overlay identity.
    $env:XORCIST_EXPERIMENTAL_MAPPED_TEXTURE_COPY = '1'
    foreach ($mode in 'guarded', 'indirect') {
        $env:XORCIST_EXPERIMENTAL_MAPPED_TEXTURE_INDIRECT = if ($mode -eq 'indirect') { '1' } else { '0' }
        & .\scripts\run-hardware-diagnostics.ps1 -Adapter 'Radeon 780M' `
            -BundleDirectory D:\stage8-bundle -ReportDirectory "D:\stage8-$mode" `
            -Cases native-remap,texture-remap,texture-array-srv,texture-backing-srv,texture-detile-reuse,volatile-buffer-srv,volatile-buffer-uav,volatile-buffer-table,direct-compute-d32s8-uav,direct-compute-depth-physical,direct-compute-depth-inherit-uav,direct-compute-depth-inherit-srv,native-replay
    }
} finally {
    Pop-Location
}
```

The built fixtures and raw A/B logs are in `D:\xorcist-stage8-20261204`
under `nvidia-bundle`, `nvidia-final-bundle`, `nvidia-amd`,
`nvidia-final-guarded-amd` and `nvidia-final-indirect-amd`.
