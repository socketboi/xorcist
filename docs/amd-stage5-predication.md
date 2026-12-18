# Radeon 780M mutable predication replay

The Stage 4 texture failures reduce to resubmitting a Compute command list
whose predicate changes from nonzero back to zero. This uses public D3D12
with synthetic resources. The AMD run used Radeon 780M driver
`32.0.32029.2010`, Windows build 26300, system D3D12 and D3D12Core
`10.0.26100.10068`, and DXC `1.8.2502.11`.

## Contract and controls

D3D12 snapshots the 64-bit resource value when the GPU executes
`SetPredication`. Dispatch and CopyBufferRegion both honour that value.
`NOT_EQUAL_ZERO` suppresses the operation on any nonzero value. The fixture
checks both low and high dwords and binds at offset zero. [Predication](https://learn.microsoft.com/en-us/windows/win32/direct3d12/predication)

The CPU writes before submission and retires each slot before changing it
again. DEFAULT predicates are produced either by a GPU copy or by a compute
shader through a UAV. Explicit transitions take those buffers through
`COMMON`, the producer's write state, and
`PREDICATION | COPY_SOURCE`. The unpredicated copy of the exact 64-bit
predicate is checked independently of the effect. UPLOAD uses GENERIC_READ,
which includes the indirect argument state aliased by PREDICATION.
Two-flight cases submit independent lists and resources while a gate holds
the queue. [Map](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12resource-map), [Resource states](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_resource_states)

| Probe on Radeon 780M | Result |
|---|---|
| Replayed Compute with mutable UPLOAD, GPU_UPLOAD, DEFAULT via copy or DEFAULT via UAV | Both isolated operations fail identically. 23 wrong rows out of 40 with one slot and 47 out of 80 with two slots, per operation and source. |
| Replayed Direct with those same sources | All match. |
| Fresh Direct and Compute recordings | All match. |
| Replayed lists with immutable per-value UPLOAD words | All match. |
| WARP, same system runtime and DXIL | All 4320 rows match. |

With and without the Radeon debug layer, 560 of 4320 rows differ and all
4320 unpredicated predicate reads equal the inputs. The layer reports
warning 1328 about buffer initial state normalisation. It reports no
validation errors. The affected replays continue to suppress work after
the predicate returns to zero. This explains the Stage 4 detile result
remaining stale after the cache logic recorded a miss. The evidence
isolates the issue to the hardware-backed Compute replay path. The probe
does not identify the responsible runtime or driver component.

## Correctness options for the detile path

For a CPU-known reuse decision, choose immutable command variants or
encode the required detile work into a fresh Compute recording. A
cache miss must always issue the dispatch and its dependent copies, with
the original resource states and ordering. The immutable control proves
that stable predicate storage works for this fixture. A runtime can also
select a plain recorded variant containing the required work and omit that
variant on a proven cache hit. That integration remains to be tested.
For GPU-generated predicates, fresh recording retains the GPU decision.
Use behavioural capability checks for the exact queue and replay contract
before enabling the mutable optimisation.

Radeon single-flight UPLOAD Dispatch, p50/p95 in microseconds, after
discarding the first five samples. GPU time brackets the predicated
region. CPU recording time includes allocator/list creation and close on
the fresh path. Replay excludes its one-time recording cost.

| Variant | Wrong rows | Record | Submit | GPU |
|---|---:|---:|---:|---:|
| Mutable Compute replay | 23/40 | 0 / 0 | 9.7 / 33.9 | 3.56 / 4.08 |
| Fresh Compute | 0/40 | 444.6 / 911.2 | 24.8 / 120.0 | 5.24 / 13.52 |
| Immutable Compute replay | 0/40 | 0 / 0 | 10.7 / 28.4 | 3.96 / 8.52 |
| Mutable Direct replay | 0/40 | 0 / 0 | 18.6 / 33.7 | 0.20 / 0.44 |

The failing replay suppresses mandatory work, so its GPU time is a
diagnostic and cannot rank the correctness options. These timings describe
small command lists on this machine.

## Reproduce on Radeon, RTX or WARP

```powershell
& .\scripts\dxr-probe\build.ps1 -OutputDirectory D:\stage5-build
& .\scripts\dxr-probe\run-predicate.ps1 -BuildDirectory D:\stage5-build `
    -ReportDirectory D:\stage5-report -Adapter 'GeForce RTX'
```

In the portable kit run the included PowerShell script without
`-BuildDirectory`. It only needs the executable, the authored DXIL and the
system D3D12 runtime. Use `-Adapter 'Radeon 780M'` or `-Adapter WARP` as
appropriate. The script captures commands, hashes, raw readback and p50/p95.
Exit 1 indicates at least one reported mismatch or validation error.
