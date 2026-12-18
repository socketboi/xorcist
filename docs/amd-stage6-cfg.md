# Prototype CFG scheduling for paired Wave32

`scripts/dxr-probe/cfg.py` walks an authored single-entry, single-exit
control-flow graph, computes postdominators to a fixed point, and emits
the HLSL schedule in reverse postorder. The graph includes a diamond,
parent and child RayQuery loops, and an early-exit path that aborts the
parent. A lane advances one block per logical step. The schedule snapshots
each lane's program counter before any lane advances. A cross-lane
operation uses the mask of lanes ready at that block in the same step.

The graph supplies the scope of each operation. The emitter places the
inter-wave rendezvous at `child_effect` and `join`, plus the group-wide
progress check. The selective variant omits the six per-step barriers
at lane-local blocks. It reduces logical mask bits within each hardware
wave before merging two partial masks via LDS. A physical wave elects
its LDS slot at entry, without assuming that DXGI assigns contiguous
group indices to that wave. Both halves remain present until all lanes
reach exit. The algorithm checks a progress bound and reports unfinished
lanes as failures.

The CPU simulates the graph one step at a time using geometric candidate
counts. It independently constructs the mask of each ready partition and
checks the first/last payloads, nested waterfall digest, cross-half
readback, and all old values of lane-private UAV atomics. The six modes
matched the CPU and each other on all 512 lanes, except for the expected
physical-width field. Seven runs per build gave 21,504 verified lanes.

| Mode on Radeon 780M | O3 median GPU time | Od median GPU time | Declared LDS | Static DXIL barrier sites |
|---|---:|---:|---:|---:|
| Native Wave64 | 259.0 µs | 280.5 µs | 512 B | 2 |
| Paired Wave32, rendezvous at every block | 754.5 µs | 763.4 µs | 768 B | 22 |
| Paired Wave32, selective rendezvous and wave reduction | 498.8 µs | 504.0 µs | 532 B | 16 |

GPU timestamps bracket the dispatch of eight 64-thread groups. These
measurements use driver `32.0.32029.2010` and Windows SDK DXC
`1.8.2502.11`. A separate control kept the full per-lane LDS ballot
while dropping the six barriers. On its own this changed the O3 median
from about 754 to 752 µs. Most of the improvement above accompanies the
wave reduction replacing the LDS scan.

The DXIL has no local `alloca` at O3 and three per build at Od. The O3 SSA
definition counts are 346, 440 and 466 respectively. These compiler IR
counts cannot identify allocated hardware registers or spills. Hardware
register pressure and measured occupancy remain open because no Radeon
ISA or occupancy profiler was available on the test stand.

```powershell
& .\\scripts\\dxr-probe\\run-cfg.ps1 -ReportDirectory D:\\stage6-cfg
```

The report includes the generated CFG schedule, analysis, compile and
execute arguments, all DXIL disassemblies, raw readback and GPU timings.
For integration, the translator would supply the source EXEC masks and
operation scopes and preserve effect order across a split. The prototype
defines collectives on explicit ready cohorts and preserves each lane's
effect order. Native callbacks with implicit hardware cohorts, cross-lane
memory dependencies, and arbitrary barriers need additional lowering
rules. The results are specific to this graph and adapter.
