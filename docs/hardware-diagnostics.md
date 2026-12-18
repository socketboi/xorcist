# Xorcist Hardware Diagnostics

The archive contains x64 Windows test executables and can include numerical
Gen9 layout reference data. It runs without a checkout, game, Rust toolchain,
Visual Studio, or Xbox SDK. Use Windows PowerShell or PowerShell 7 from the
extracted directory.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Run-Diagnostics.ps1
```

By default the runner selects a physical adapter whose DXGI name contains
`Radeon 780M`. Pass `-Adapter 'another DXGI name'` for a different GPU.
The physical-adapter check rejects a device that does not match the request.
Use `-CapabilitiesOnly` to report the actual adapter, architecture,
memory budgets and a byte-checked native Copy roundtrip. Use `-Cases` with
PowerShell array syntax to select cases, for example
`& .\Run-Diagnostics.ps1 -Cases capabilities,wave-permute,texture-remap`.
Use `-BundleDirectory` to run the same case selection and checks against an
extracted bundle built from another revision. Use the same bundle on both
machines when comparing hardware.

The runner finds DXC and DXIL in an installed Windows SDK. If they live
elsewhere, pass `-DxcDirectory 'C:\path\to\x64'` with both
`dxcompiler.dll` and `dxil.dll`. The archive contains no SDK DLLs.
Cases requiring those files are reported as `NOT_RUN` if the files are
unavailable. The Wave64 check prints each wave width that actually ran.
DXR cases require tier 1.1 and the native mapping cases check the
capabilities they need before invoking the fixtures.

The reported `UMA`, `CacheCoherentUMA` and `GPUUploadHeapSupported` values
are separate. The runner always validates a standard upload on native
Copy and validates GPU Upload too when the device advertises support.
The runner requires a hardware adapter. The suite
contains HTile, XOR detile, Wave32/Wave64, native queue handoff, GPU-only
remap, GPU-written ExecuteIndirect, DXR geometry, XMem aliases, LDS atomics,
Depth Twin, resident texture sampling, and Open Execute. Cases absent from
the included source revision are `NOT_RUN`. Check `BUILD.txt` for revision
and test-data provenance. Enable Windows' Graphics Tools optional feature
for cases that require the D3D12 debug layer.

The report contains separate logs, JSON outcomes and settings, CPU, driver,
and Windows information. Use `-ReportDirectory` to choose another output
location. Outcomes are `PASS`, `FAIL`, `UNSUPPORTED` for explicit capability
limits, and `NOT_RUN` for prerequisites or missing cases. The process returns
1 on `FAIL`, 2 on `NOT_RUN`, and 0 otherwise.
`run.json` records the bundled commit, selected adapter, driver, native Copy
and capability evidence, and SHA-256 of any packaged GDKX oracles.
`results.json` records the fixture and execution path for each case. Per-case
wall time and sampled peak working set include test overhead. Where both
wave widths are available, `wave-ab` reports CPU preparation, CPU submission
and GPU dispatch p50/p95/p99 in microseconds on the same fixtures.
On adapters limited to Wave32, `wave-paired` measures paired lowering without
requiring native Wave64, and `dxr-procedural-paired` checks the reconverged
procedural fixture independently. `texture-detile-reuse` checks two GPU remaps,
a CPU-alias write, a Direct GPU write, and both unchanged repeats through a
native Compute SRV. Its readback checks the sampled bytes and whether the GPU
wrote the detiler's scratch.
`depth-twin-refresh` checks D16/S8 and D32/S8 clears, both twin planes,
a same-list guest UAV read-modify-write, and unchanged repeats.
Keep the report directory together when transferring the results.

Generate the two optional numerical oracles with the installed GDKX desktop
XG provider, and pass their paths to the existing packager.

```powershell
& .\scripts\xg-oracles\build.ps1 -GdkxDirectory $gdkx -OutputDirectory $oracles
& .\scripts\package-hardware-diagnostics.ps1 -OutputDirectory $output `
    -HtileOracle "$oracles/htile.csv" -CopyOracle "$oracles/copy.log"
```

The probe samples Series S and Series X layouts around HTile block boundaries
and records actual byte offsets written by `CopyIntoSubresource`. The XG inverse
and `CopyFromSubresource` are separate observations. `oracle-errors.log` records
the SDK round trips that returned success with different bytes. The Xorcist copy
test compares its own writes and inverse coordinates against the measured byte
offsets. The GDKX binaries stay in the local SDK installation.

Run the Stage 3 CPU reference and native differential checks on each adapter.

```powershell
& .\Run-Diagnostics.ps1 -Adapter 'Radeon 780M' -Cases dxr-oracle,dxr-differential
& .\Run-Diagnostics.ps1 -Adapter 'GeForce RTX' -Cases dxr-oracle,dxr-differential
```

`dxr-oracle` exercises the deterministic CPU reference. `dxr-differential`
dispatches 128 rays per configuration and checks hit attributes, candidate
effects, returned atomics, and the nested waterfall at reconvergence. It
checks both TLASes before and after refitting the shared triangle BLAS and
updating transforms and masks. One TLAS uses an AABB BLAS serialized and
restored on the same D3D12 device. AS builds run on Compute and Direct waits
for them. Each record in `results.json` gives the actual wave width, TLAS
index, AS update phase, and GPU dispatch time. Wave32 uses two waves per
64-thread group; the fixture compares their reconverged result with the CPU
reference and reports Wave64 when the adapter supports it.

Use `-Cases dxr-triangle-extents,dxr-procedural-extents,dxr-procedural-origin`
to probe exact triangle and procedural ray extents and the procedural
object-space origin with nonzero `TMin`. Select these cases explicitly. A
failure records the observed readback against the CPU reference.
See the [DXR ray extents contract](https://microsoft.github.io/DirectX-Specs/d3d/Raytracing.html#ray-extents).

Second test stand reported by the operator

- Ryzen 7 8845HS, Radeon 780M (RDNA3 gfx1103, 12 CU), 16 GiB LPDDR5X-6400
  and Windows 11 build 26300.
- DXR 1.1, SM 6.7, waves 32–64, resource binding tier 3, tiled resources
  tier 3, Enhanced Barriers, existing heaps and sampler feedback tier 1.0.
- UMA with `CacheCoherentUMA=false`, GPU Upload supported, standard 64 KiB
  swizzle unsupported and depth/stencil UAV unsupported.
- DSV descriptor increment 240 and a reported GPU budget of 7.41 GiB.
  The probe reads the current budget on each machine.
