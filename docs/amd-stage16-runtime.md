# AMD Stage 16 — reserved buffer remapping

## First divergence in the source workload

The standalone Windows D3D12 probe reproduces `initial-xmem-replay` on Radeon 780M `32.0.32029.2010`. It fills two default-heap tiles through GPU copies and verifies the intended source tile and initial destination mapping before remapping. The original tile starts with sixteen bytes of `0x52`, followed by `0x31`. The replacement tile is `0x79` throughout. The first stale result appears at the destination read after `CopyTileMappings`, after the mapping queue's fence completes.

The probe uses reserved buffers, aliasing barriers and `CopyBufferRegion` readback. It has no descriptors, shaders, imported XMem, refresh operations or recorder hooks. It checks all 64 KiB in each observation and checks the untouched tile in the two-tile destination. The same results reproduce with the D3D12 debug layer disabled. The enabled layer reported no diagnostics. The API specifies source and destination starting coordinates in their respective reserved resources. [Microsoft CopyTileMappings contract](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12commandqueue-copytilemappings)

| Remap operation and coordinates | Radeon 780M | WARP |
|---|---:|---:|
| `CopyTileMappings`, source X=1 to one-tile destination X=0 | 0/4 | 4/4 |
| `CopyTileMappings`, source X=1 to two-tile destination X=0 | 4/4 | 4/4 |
| `CopyTileMappings`, other tested coordinate and extent combinations | 16/16 | 16/16 |
| `UpdateTileMappings`, explicit physical heap and tile | 24/24 | 24/24 |

Each coordinate and extent combination uses one shared heap or two separate heaps, and either a Direct consumer or a Compute consumer waiting for the Direct fence. In the four failures, all 65,536 destination bytes remain identical to the old mapping. Every source, prior destination and untouched destination check passed. A two-tile destination detects the expected mapping at the same X=0 coordinate. The experiment cannot observe an internal mapping update or distinguish a missed update from stale visibility inside the platform copy path.

The verified alternative is explicit `UpdateTileMappings` when the caller can resolve the source tile to its physical heap and tile index. A replay implementation would need a source-mapping snapshot taken at the recorded operation and the original queue order, including for overlapping copies and aliases. The standalone probe verifies the alternative for one tile. It does not establish a general replacement for recorded tile-mapping copies.

## Reproduction and handoff

```powershell
$stage = 'D:/Projects/xorcist-data/xorcist-stage16-20261204'
$out = "$stage/tile-probe"
& scripts/dxr-probe/build.ps1 -OutputDirectory $out
$env:XORCIST_GPU_OWNED = '0'
& "$out/dxr-probe.exe" tile-mapping - 'Radeon 780M' --debug
& "$out/dxr-probe.exe" tile-mapping - warp --debug
& "$out/dxr-probe.exe" tile-mapping - 'GeForce RTX' --debug
```

The tile mode receives `-` in the shader argument slot and needs tiled resources tier 2. A mismatch offset of `65536` means that the entire comparison matched. The test returns failure when any demanded copy or control differs. Raw logs are in `tile-Radeon.log`, `tile-warp.log` and the corresponding `-no-debug.log` files under the stage directory. RTX execution is pending. [Probe source](../scripts/dxr-probe/probe.cpp)

GitLab `dev/nvidia` was `d9ac9491` during this reproduction. Stage 15 already verified the depth and shader-guarded overlays and isolated the `initial-xmem-replay` failure on that revision. No integrated successor for these paths was published at this checkpoint. The existing handoff includes the standalone CommittedRayT reproduction and the original Gen9 builder harness. [Runtime acceptance and patches](amd-stage15-runtime.md) · [CommittedRayT fixture](amd-stage13-committed-t.md) · [Gen9 builder harness](amd-stage15-traversal.md)

In a detached `d9ac9491` checkout, a test-only switch ran both remap APIs through the original initial XMem fixture on Radeon 780M. The original source workload failed with `CopyTileMappings`. Explicit `UpdateTileMappings` of the same physical tile passed the existing source readback and replay hash over 131,072 bytes, the two-queue topology checks and the validation tests that remove the queue wait, shrink an enhanced barrier or remove required physical bytes. The switch leaves the original baseline available. The logs are `nvidia-xmem-copy.log` and `nvidia-xmem-update.log`. [Test-only A/B patch](amd-stage16-xmem-ab.patch.txt)

```powershell
$stage = 'D:/Projects/xorcist-data/xorcist-stage16-20261204'
$checkout = "$stage/nvidia-xmem-repro"
$repo = 'D:/Projects/xorcist'
git -C $repo worktree add --detach $checkout d9ac9491
git -C $checkout apply "$repo/docs/amd-stage16-xmem-ab.patch.txt"
$env:XORCIST_BCPACK_TABLES = "$repo/bcpack-tables.bin"
$env:XORCIST_ADAPTER = 'Radeon 780M'
$env:XORCIST_GPU_OWNED = '0'
$env:XORCIST_REQUIRE_TEST_COPY_COMPUTE_CAPTURE = '1'
$case = 'replay::snap::tests::recorder_replays_initial_ordinary_xmem_aliases'
Push-Location $checkout
try {
    Remove-Item Env:XORCIST_TEST_INITIAL_XMEM_EXPLICIT_BINDING -ErrorAction SilentlyContinue
    cargo test --locked -p xorcist-gpu --lib --features diagnostics $case -- --exact --nocapture
    $env:XORCIST_TEST_INITIAL_XMEM_EXPLICIT_BINDING = '1'
    cargo test --locked -p xorcist-gpu --lib --features diagnostics $case -- --exact --nocapture
} finally {
    Remove-Item Env:XORCIST_TEST_INITIAL_XMEM_EXPLICIT_BINDING -ErrorAction SilentlyContinue
    Pop-Location
}
```
