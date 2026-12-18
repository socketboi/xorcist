# AMD Stage 15 — mapped depth and replay acceptance

## Runtime experiment

The depth relay is a diagnostics-only overlay for NVIDIA's existing mapped copy routes. It reuses `twin_record`, the platform-reported linear footprint and the existing per-list scratch pool. It is explicitly enabled by `XORCIST_EXPERIMENTAL_DEPTH_COPY_THROUGH_BUFFER=1` for matching single-sample depth surfaces. For a whole-resource copy it records every subresource before the existing publication step, preserving snapshot order when guest physical pages overlap. For a scoped copy it handles a complete plane subresource and leaves the existing state restoration and publication in place. The scratch buffer stays device-local and is retained through the existing list lifetime. The shader-guarded overlay is an independently selected path. [Depth relay patch](amd-stage15-mapped-depth-relay.patch.txt) · [Shader-guarded overlay](amd-stage12-shader-guarded.patch.txt)

On detached NVIDIA revision `457c05ad`, the baseline passed 22 of 33 runnable cases. The shader-guarded-only run passed 30 of 33. Its two direct depth copies failed and `volatile-colour-uav-aliases` reported an in-flight cross-queue `UpdateTileMappings` validation error. The volatile test passed in four separate follow-up processes. The combined run passed all 33 original cases and both new capture/replay cases. HTile remains pending the independent numerical oracle. The runtime depth tests use the fixtures' unchanged physical byte model.

| Fixture | Result with both overlays on `457c05ad` |
|---|---|
| `depth-copy-scoped` | Three remaps passed with dependent subresource copies, exact physical bytes and restored states |
| `whole-depth-copy-alias` | Both planes and padding passed across three overlapping remaps, 1,376,256 bytes per snapshot |
| `native-workload-capture` | 34,603,008 transformed bytes matched across native Direct, Compute and Copy |
| `tile-mapping-capture` | 131,072 bytes matched after four remaps across three queues |

The relay experiment makes neither transfer a shader arithmetic operation and leaves the Compute and Copy queue topology in the existing runtime. The depth tests exercise the real mapped detile, physical aliases, stencil plane and retile paths. The standalone probe identifies the behavior of the original texture-to-texture API calls and verifies the scratch bytes independently of Xorcist. [Standalone depth-copy evidence](amd-stage15-depth-copy.md)

On detached NVIDIA revision `f4e77f09`, both original depth fixtures still failed with the overlays disabled and passed with both enabled. The combined run passed all 35 prior cases. The new `initial-xmem-replay` fixture failed in both settings on Radeon. Its first 64 KiB agrees. After `CopyTileMappings`, the next 64 KiB still comes from the original mapping. At readback byte `0x10000` the test observed `0x52` and expected `0x79`. The assertion is in the recorded source workload before reading its archive or running the Player. The logs are in `nvidia-current-control` and `nvidia-current-relay`.

Revision `7bd6c142` adds an explicit completion point and a Compute read after the Direct queue's mapping change. The same source readback mismatch remains. The targeted control failed both depth tests and the initial XMem test. With both overlays, 35 cases passed, `initial-xmem-replay` failed and HTile remained unrun. The two depth fixtures and the existing queue-ordered replay regressions all passed. The logs are in `nvidia-7bd6-control` and `nvidia-7bd6-relay`.

Revision `d9ac9491`, the final acceptance snapshot, has the same 35 prior passes and the same unresolved initial XMem fixture. Its new `volatile-descriptor-replay` passed independently with the overlays enabled. Both 256-byte flights matched despite using different resources and SRV offsets. The logs are in `nvidia-d9ac-relay` and `nvidia-d9ac-descriptor`.

## NVIDIA handoff

Apply the overlays in a detached checkout. Build `cargo test --locked -p xorcist-gpu --lib --features diagnostics --no-run` with `XORCIST_BCPACK_TABLES` pointing to the authorised local tables. The hardware bundle needs that build's `xorcist_gpu` test binary as `bin/gpu-tests.exe` and its full Git revision in `BUILD.txt`. Use the same binary and set both overlay switches to `0` for the direct-copy control. [Hardware runner](../scripts/run-hardware-diagnostics.ps1)

```powershell
$stage = 'D:/Projects/xorcist-data/xorcist-stage15-20261204'
$repo = 'D:/Projects/xorcist'
$checkout = "$stage/nvidia-independent"
git -C $repo worktree add --detach $checkout d9ac9491
git -C $checkout apply "$repo/docs/amd-stage12-shader-guarded.patch.txt" "$repo/docs/amd-stage15-mapped-depth-relay.patch.txt"
$env:XORCIST_GPU_OWNED = '0'
$env:XORCIST_EXPERIMENTAL_MAPPED_TEXTURE_COPY = '1'
$env:XORCIST_EXPERIMENTAL_DEPTH_COPY_THROUGH_BUFFER = '1'
$cases = 'depth-copy-scoped', 'whole-depth-copy-alias', 'native-workload-capture', 'tile-mapping-capture', `
    'initial-xmem-replay', 'volatile-descriptor-replay'
& "$checkout/scripts/run-hardware-diagnostics.ps1" -Adapter 'GeForce RTX' `
    -DxcDirectory 'C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64' `
    -Cases $cases -BundleDirectory "$stage/nvidia-independent-bundle" -ReportDirectory "$stage/rtx-runtime"
```

The Gen9 builder, authored scene sources, original CPU oracle and paired compiler refusal are reproducible through the local GDKX harness. The CommittedRayT reproduction is a standalone Windows test using the same DXIL between adapters. [Gen9 traversal](amd-stage15-traversal.md) · [CommittedRayT fixture](amd-stage13-committed-t.md)

## Regression

The full Radeon `xorcist-shader` suite passed 561 tests with 17 ignored. Six ignored tests were run independently and passed. They cover division, the nested EXEC CFG, half-LDS batching, Wave32 pixel tiling, the synthetic water tile generator and strict joins. The other ignored entries comprise five title-derived fixtures, four benchmarks or cost reports, one user-supplied probe and one superseded flush-to-zero expectation for F64 conversion. Four fresh folded-barrier processes each passed on hardware. The underlying intermittent hang remains under observation.

Native Wave64 software LongStack over the original desktop-builder BLAS took 20.60 / 21.32 / 21.32 µs at GPU p50/p95/p99 in 32 dispatches, each with the same exact readback. The one-group median corresponds to 3.11 million rays/s. The DXIL declares 8 KiB of LDS and contains zero group-barrier calls. GPU LDS traffic, occupancy, spills and register pressure were unavailable. Results are in `native-timing`. Equivalent paired, native DXR and hybrid timings for this workload are pending.

Strict Clippy passed for `xorcist-shader`. Workspace-wide strict Clippy reproduced 24 pre-existing `xorcist-gpu` library diagnostics and 38 pre-existing test-build diagnostics. The asset policy checked the tracked and staged files. The logs and ignored-test inventory are stored under the local stage directory. No title assets or SDK binaries are part of the handoff.
