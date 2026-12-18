# AMD Stage 13 — shader-guarded handoff

The [Stage 12 shader-guarded patch](amd-stage12-shader-guarded.patch.txt) applies unchanged to NVIDIA `5eef193e` and `fcb5b27e`. The patch and the A/B results below are the handoff for NVIDIA. The checkout for `dev/amd` had no production runtime edits. Both NVIDIA revisions were tested with a detached checkout, one patched diagnostics binary per revision, and fresh processes with the route toggled by `XORCIST_EXPERIMENTAL_MAPPED_TEXTURE_COPY`. `XORCIST_GPU_OWNED=0` throughout. The adapter was Radeon 780M with driver `32.0.32029.2010`.

| NVIDIA revision | Baseline | Shader-guarded | HTile |
|---|---:|---:|---|
| `5eef193e` | 17 PASS, 9 FAIL | 26 PASS | Oracle unavailable |
| `fcb5b27e` | 17 PASS, 9 FAIL | 26 PASS | Oracle unavailable |
| `fcb5b27e` additional tests | 2 PASS | 2 PASS | — |

Both revisions reproduced the same nine baseline failures. All nine pass with shader-guarded enabled.

- `texture-array-srv`, `texture-backing-srv`, `texture-copy-alias`, `texture-detile-reuse`
- `mapped-d32-partial-clear`, `mapped-d32-full-clear`, `mapped-d32-draw-close`, `mapped-d32-draw-transition`, `mapped-d32-uav-compute`

The latest `mapped-d32-uav-compute` fixture includes `CopyTextureRegion` from the writable remapped backing into a buffer and a texture and checks each result byte-for-byte. The volatile mixed SRV/UAV and UAV/UAV alias tests pass with either route. They exercise disjoint subresources and rejection of an overlapping remap. Additional tests cover disjoint mip and slice SRVs alongside a writable mapped UAV and execution-time capture of a volatile mapped UAV across descriptor overwrite and Release. Native replay and the parked Direct queue checks passed where included in the original fixtures. HTile remains pending an independent numerical oracle.

Separately, the archived `0dc14425` binary that produced the Stage 11 `texture-copy-alias` outlier passed 16/16 GPU-indirect processes and 16/16 alternating shader-guarded controls. Each process replayed the same recording six times. The known outlier remains unexplained. The raw logs and binary hash are in `D:/xorcist-stage13-20261204/indirect-0dc`. To repeat, use the `texture-copy-alias` settings from `D:/xorcist-stage11-20261204/final-indirect/results.json` with the binary from `final-overlay-bundle/bin/gpu-tests.exe`, `XORCIST_EXPERIMENTAL_MAPPED_TEXTURE_COPY=1`, and alternate `XORCIST_EXPERIMENTAL_MAPPED_TEXTURE_INDIRECT=1` and `0` in separate processes.

The diagnostics bundle's `BUILD.txt` records the base revision. Its `bin/gpu-tests.exe` includes the experimental overlay in both A/B settings.

```powershell
$stage = 'D:/xorcist-stage13-20261204'
$dxc = 'C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64'
$cases = @(
    'capabilities', 'htile', 'native-remap', 'texture-remap', 'texture-array-srv',
    'texture-backing-srv', 'texture-copy-alias', 'texture-detile-reuse',
    'volatile-buffer-srv', 'volatile-buffer-uav', 'volatile-buffer-table',
    'direct-compute-d32s8-uav', 'direct-compute-depth-physical',
    'direct-compute-depth-array-srv', 'direct-compute-depth-array-uav',
    'mapped-d32-partial-clear', 'mapped-d32-full-clear', 'mapped-d32-draw-close',
    'mapped-d32-draw-transition', 'mapped-d32-uav-compute', 'native-replay',
    'depth-twin-refresh', 'mapped-d32s8', 'mapped-d32s8-uav', 'mapped-colour-uav',
    'volatile-colour-uav-aliases', 'volatile-colour-srv-uav-aliases',
    'mapped-colour-srv-uav', 'volatile-mapped-colour-uav'
)
Push-Location "$stage/nvidia"
try {
    foreach ($route in 'baseline', 'shader') {
        $env:XORCIST_GPU_OWNED = '0'
        $env:XORCIST_EXPERIMENTAL_MAPPED_TEXTURE_COPY = if ($route -eq 'shader') { '1' } else { '0' }
        & scripts/run-hardware-diagnostics.ps1 -Adapter 'Radeon 780M' -DxcDirectory $dxc `
            -BundleDirectory "$stage/nvidia-fcb5-bundle" -Cases $cases `
            -ReportDirectory "$stage/fcb5-repeat-$route"
    }
} finally {
    Pop-Location
}
```

The original raw logs and per-fixture JSON are under `nvidia-{baseline,shader}`, `fcb5-{baseline,shader}` and `fcb5-additional-{baseline,shader}` in the local stage directory.
