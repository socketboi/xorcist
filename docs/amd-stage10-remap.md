# AMD Stage 10 mapped texture acceptance

The RGBA8_UINT incompatible-layout fixture in NVIDIA commit `6ebcc5b5` first disagrees on Compute iteration 4, after the Direct writer updates a partial rectangle. The fixture labels this iteration "mapping 4". The remapped pages are already bound when that write executes. The writer and reader use different Gen9 swizzles and overlap in one physical slice.

| Observation | Bytes compared | Different bytes |
|---|---:|---:|
| Writer input before retile | 32,768 | 0 |
| Physical bytes immediately after retile | 524,288 | 0 |
| CPU alias after publication | 524,288 | 0 |
| Reader GPU input, overlapping slice | 262,144 | 0 |
| Reader's linear detile scratch | 32,768 | 160 |
| Final sample versus scratch, accounting for BGRA view | 32,768 | 0 |

The first different scratch byte is 2128 at pixel (20, 4), where the oracle expects 7 and the scratch contains 197. The sampled texture repeats the wrong scratch bytes exactly. The GPU source capture is after the dispatch and its copies. It proves the expected physical bytes are present by the time of the capture. Visibility to the earlier Dispatch still depends on queue ordering and barriers. This measurement localises the divergence to production of the reader scratch. It cannot alone distinguish predicate replay, shader access, or visibility at Dispatch.

The two Stage 8 alternatives were applied as diagnostic overlays to the same `6ebcc5b5` checkout. The retile change had already added two root constants, so the detile guard was appended after `range_end` and the guard root signature uses 25 constants. Both alternatives keep native Compute, GPU-side decisions and the existing repeated-Execute and remap checks.

| Fixture | Native predication | Guarded detile and shader copy | Guarded detile and GPU-generated indirect copy dispatch |
|---|---|---|---|
| Scoped array-slice SRV | FAIL | PASS | PASS |
| Volatile backing switch | FAIL | PASS | PASS |
| Incompatible-layout partial physical alias | FAIL | PASS | PASS |
| Reused detile scratch with poison probe | FAIL | PASS | PASS |

With typed allocation held fixed, keeping native predication only on the detile Dispatch reproduced both the partial-alias and poisoned-scratch failures. The poisoned word reached the final sample as four bytes of 0xff, directly showing that the current Dispatch failed to overwrite that scratch word. Keeping native predication only on CopyTextureRegion also reproduced both failures. With both sites using shader decisions, both tests passed. These controls localise the failure to native command-list predication replay in this runtime path. A stale predicate read at either site is sufficient to explain the observed texture. The measurements do not identify which layer supplies the stale value.

## Independent NVIDIA acceptance

Unmodified `b9595e6a` (includes `9d02b433`) was tested in a separate detached checkout on Radeon 780M, driver 32.0.32029.2010, Windows 11 build 26300. The selected fixtures reported 12 PASS and 9 FAIL, counting capabilities once. GPU-only remap, the basic mapped texture, volatile raw SRV/UAV and the sparse descriptor table, physical depth ownership, both depth-array handoffs, D32S8 UAV, Depth/Stencil Twin refresh and native Direct/Compute/Copy replay passed.

The four colour cases above still failed. Mapped D32 partial and full clear, draw publication at Close and at a guest transition, and mapped D32 UAV publication also failed the sampling check at iteration 4. Both draw cases logged a depth comparison of 0.03125 and 0.96875 at index 2564. The typed RGBA8 experiments cover the colour cases. The D32 paths require separate evidence and have no fix here.

## Reproduction on a detached worktree

Apply the diagnostic capture source to `6ebcc5b5`. Use a local Windows SDK DXC and the existing authorised local BCPack tables when needed. The capture patch records readback bytes after the consumer fence and preserves the original failing assertions. It targets this named revision and should be applied only to the detached fixture checkout.

```powershell
$repo = 'D:/Projects/xorcist'
$root = 'D:/xorcist-stage10-20261204'
git -C $repo worktree add --detach "$root/repro" 6ebcc5b5
Set-Location "$root/repro"
git apply "$repo/docs/amd-stage10-remap-capture.patch.txt"
$env:PATH = "C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64;$env:PATH"
$env:XORCIST_TEXTURE_STAGES = (New-Item -ItemType Directory -Force "$root/remap-capture").FullName
$env:XORCIST_ADAPTER = 'Radeon 780M'
$env:XORCIST_REQUIRE_HW_GPU = '1'
$env:XORCIST_WARP = '0'
$env:XORCIST_GPU_OWNED = '0'
$env:XORCIST_D3D12_DEBUG = '1'
$env:XORCIST_D3D12_GBV = '0'
$env:XORCIST_LAZY_BACK = '0'
$env:XORCIST_RELAY = '2'
$env:XORCIST_LATE_WAIT = '3'
$env:XORCIST_WAIT_FORCE = '1'
$env:XORCIST_NATIVE_COMPUTE = '1'
$env:XORCIST_ROOT_SRV_DIRECT = '1'
$env:XORCIST_THIN = '0'
$env:XORCIST_ASYNC_SUBMIT = '1'
cargo test --locked -p xorcist-gpu --features diagnostics --lib mapped_texture_partial_copy_publishes_to_physical_aliases -- --ignored --nocapture
python "$repo/scripts/dxr-probe/compare-remap.py" $env:XORCIST_TEXTURE_STAGES
```

For the predication A/B, use the same environment in a fresh detached checkout at `6ebcc5b5`. Apply [the Stage 10 A/B overlay](amd-stage10-remap-ab.patch.txt) in place of the capture patch. Set `XORCIST_TEST_DETILE_PROBE=1` for `placed_guest_texture_srv_samples_one_packed_mip`. Each mode runs in a new process.

| Mode | `XORCIST_EXPERIMENTAL_MAPPED_TEXTURE_COPY` | `XORCIST_EXPERIMENTAL_MAPPED_TEXTURE_INDIRECT` | `XORCIST_DIAGNOSTIC_PREDICATE_DETILE_DISPATCH` | `XORCIST_DIAGNOSTIC_PREDICATE_DETILE_COPY` |
|---|---:|---:|---:|---:|
| Original | 0 | 0 | 0 | 0 |
| Shader guarded | 1 | 0 | 0 | 0 |
| GPU indirect | 1 | 1 | 0 | 0 |
| Predicated Dispatch only | 1 | 0 | 1 | 0 |
| Predicated CopyTextureRegion only | 1 | 0 | 0 | 1 |

The raw GPU and CPU captures are in `D:/xorcist-stage10-20261204/reader2-stages`. The external run directory also holds the command script, build logs, test binaries and individual diagnostic logs. The `nvidia-b959-amd` and `nvidia-b959-uav-amd` reports preserve the selected upstream cases.
