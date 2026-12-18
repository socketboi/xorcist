# GPU-only alternatives to mutable Compute predication

A GPU producer writes a 64-bit condition and a DISPATCH argument with
a count of zero or one. A consumer on the other native queue either
uses D3D12 predication, executes the GPU-generated indirect dispatch,
or runs a shader that conditionally copies 128 bytes. All paths check
the same complete destination payload and GPU-written controls.

Two independent slots own the control buffer, destination, producer
inputs, output, and consumer recording until retirement. The test gates
both consumer flights and checks that the producer queue can finish
before the gate is opened. Across queues the producer signals a GPU
fence, and the consumer waits on it before its explicit transitions
to indirect argument, predication or shader-read state. The CPU never
reads the condition to select work. It only reads results after the
consumer retires. [ExecuteIndirect](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12graphicscommandlist-executeindirect)

The Radeon 780M and WARP used the same `PredicateGpu.dxil`. WARP passed
all 400 checks. On Radeon, all 400 reads of GPU-generated control matched
and only the mutable Compute replay had incorrect output. Both debug
layer runs produced no validation messages.

| Radeon path | Wrong payloads | CPU record p50/p95, µs | GPU work p50/p95, µs |
|---|---:|---:|---:|
| Mutable Compute replay, two independent slots | 47/80 | 0 / 0 | 4.96 / 6.20 |
| Fresh Compute | 0/80 | 707.8 / 1252.4 | 5.96 / 14.64 |
| Mutable Direct replay | 0/80 | 0 / 0 | 2.32 / 3.24 |
| Compute replay with GPU-generated indirect count | 0/80 | 0 / 0 | 16.32 / 19.08 |
| Compute replay with shader guard | 0/80 | 0 / 0 | 3.24 / 8.44 |

GPU timestamps bracket the consumer operation. CPU record time
excludes the shared producer and includes fresh consumer allocation
and close. The report also includes submission costs. The failing
variant omits some required work, so its time cannot rank correct
alternatives.

Indirect dispatch provides a GPU-only route for dispatchable work. A
shader guard provides a GPU-only route for the tested byte copy. For a
texture path it would need the original format, subresource, barrier and
visibility rules. Fresh predicated lists preserve native predication
and are the tested reference for native copy operations. A Direct
control retained independent Compute progress in this fixture. Runtime
integration needs a capability check and a workload test of whichever
route is selected.

The NVIDIA Stage 4 RTX 4080 SUPER report passes mutable Compute
predication in its minimal probe, with a different DXC build.
RTX measurements using this exact Stage 6 DXIL are still pending.
[NVIDIA Stage 4 report](https://gitlab.com/sminav/xorcist/-/blob/d63e62fa9e0ae2d07fcf249f3c2829a9b5ee9cd8/docs/research/PHASE6-AMD-STAGE4-RTX.md)

```powershell
& .\scripts\dxr-probe\build.ps1 -OutputDirectory D:\stage6-build
& .\scripts\dxr-probe\run-predicate.ps1 -GpuGenerated -DebugLayer `
    -BuildDirectory D:\stage6-build -ReportDirectory D:\stage6-predicate -Adapter 'GeForce RTX'
```

In the portable kit, omit `-BuildDirectory`. The report captures a DXIL
hash, raw control and destination bytes, and per-variant p50/p95. The
mutable Compute replay is a negative control and makes the Radeon
command exit 1 when the failure reproduces.
