# Stage 8 on Radeon 780M

## Lifted traversal

The diagnostic Wave64 entry point now admits a single guaranteed visit to a
lifted query. The lowerer collapses recognised traversal regions for its
participation proof. It requires the projected continuation to be acyclic and
every thread to reach the query exactly once. The existing per-lane
`TraceRayInline` and `Proceed` loop remains intact. A lane can finish and
retain its live-outs while other lanes keep traversing. The paired modes meet
after the active and skipped paths join, before code following the query
computes a ballot. No barrier executes inside `Proceed` or the supported
candidate callbacks.

The first lane-read A/B exposed a translator error. Both paired modes used
the first lane of the physical half for the opaque result when the guest
placeholder was marked uniform. At cutoffs 17 and 32 this affected every
lane in the upper half. The diagnostic lowerer now excludes the substituted
SSA definitions from its guest uniformity analysis, so copies and phis
cannot inherit that assumption. The fixed probe compares the ballot,
`readfirstlane` and an explicit `readlane` from logical lane 40 after each
query. The paired experiment also refuses a fence-only configuration.
Counted workgroups are rejected because the dispatch prologue may let
inactive threads return before a group rendezvous.

The candidate test visits zero or three nonopaque triangles per ray, with
independently chosen lane masks spanning both halves. Its inline callback
increments a lane-private SSA accumulator and leaves every candidate
uncommitted. The current proof accepts unguarded inline `v_mov_b32` and
`v_add_nc_u32`, with unconditional commit or no commit. The candidate-count
case covers no commit. The negative control rejects a guest barrier in the
callback. Multi-block and nested callbacks, waterfall loops, conditional
commit, and callback atomics and cross-half operations still require a
separate participation and effects proof.

The fixture starts with synthetic GFX10 instructions and supplies the
recogniser's traversal plan to the existing translator. This exercises the
CFG, SSA, native lift and DXIL assembly, including the callback accumulator
phis. The guest BVH-pattern recogniser and replay of real guest traversal
formats remain outside this fixture.

| Scene | Native Wave64 | Paired Wave32 | Selective paired Wave32 |
|---|---:|---:|---:|
| Opaque triangle | 320/320 lanes, 9.28 μs | 320/320, 9.80 μs | 320/320, 9.76 μs |
| Nonopaque candidate count | 320/320 lanes, 11.64 μs | 320/320, 11.80 μs | 320/320, 11.88 μs |

Five independent dispatches per cell, with CPU comparison of four output
words per lane and a poison check for the unwritten buffer tail. GPU
timestamps bracket each dispatch. This small, cold sample does not establish
a performance difference. Both paired variants declare 32 bytes of group
shared storage in DXIL and retain the same exchange fences. Native declares
none. Radeon 780M reported driver 32.0.32029.2010, SM 6.7 and DXR tier 1.1.
The installed tools did not expose actual register allocation or occupancy.
The translator assembles its own DXIL, so DXC `-O3` and `-Od` do not apply to
these six binaries. The stand-alone HLSL semantics probes retain those builds.

## Semantic snapshots

The diagnostic lowerer now reuses an unguarded attribute snapshot from the
same query, candidate/committed phase and DXIL block. Trace, Proceed, Commit
and Abort end their generated blocks. A use following one of those operations
therefore creates a new snapshot. The matrix test checks that each row is
read once per phase and is materialised again after Commit or Proceed.
Existing coordinate transforms, hit acceptance and native getter opcodes
stay intact.

The updated NVIDIA Gen9 CPU fixture skips primitive 37 at `t=2` and commits
primitive 38 at `t=4`. Preserving the first candidate would give a stale
result. The earlier CPU/RTX grid differs in 18 exact `TMin` ties per mode,
and both exclude the exact upper endpoint for that grid. Snapshots cannot
recover a missing candidate. The earlier Radeon standalone origin comparison
reproduced at `-O3` and `-Od`. The standalone origin probe had 28/36
mismatches, with 0/36 after its snapshot. The standalone triangle probes
still had 26/86 mismatches with snapshots in each profile. The integrated snapshot does not
reconstruct `ObjectRayOrigin` or adjust T, ray extents or barycentrics.
No new physical Xbox result or serialized Gen9 BVH evidence was obtained.
[NVIDIA Gen9 CPU fixture and RTX results](https://gitlab.com/sminav/xorcist/-/blob/a7012804/docs/research/PHASE6-AMD-STAGE7-RTX.md)

## Reproduction

```powershell
$env:XORCIST_GPU_OWNED = '0'
$env:XORCIST_LIFTED_QUERY_OUTPUT = (New-Item -ItemType Directory -Force D:\stage8-compiler).FullName
cargo test --locked -p xorcist-shader --lib experimental_cfg_lifts_queries -- --nocapture
& .\scripts\dxr-probe\build.ps1 -OutputDirectory D:\stage8-dxr
Push-Location D:\stage8-compiler
try {
    & D:\stage8-dxr\dxr-probe.exe lifted64 lifted-opaque-native.dxil 'Radeon 780M' --debug
    & D:\stage8-dxr\dxr-probe.exe lifted32 lifted-opaque-paired.dxil 'Radeon 780M' --debug
    & D:\stage8-dxr\dxr-probe.exe lifted32 lifted-opaque-selective.dxil 'Radeon 780M' --debug
    & D:\stage8-dxr\dxr-probe.exe lifted-candidates64 lifted-candidates-native.dxil 'Radeon 780M' --debug
    & D:\stage8-dxr\dxr-probe.exe lifted-candidates32 lifted-candidates-paired.dxil 'Radeon 780M' --debug
    & D:\stage8-dxr\dxr-probe.exe lifted-candidates32 lifted-candidates-selective.dxil 'Radeon 780M' --debug
} finally {
    Pop-Location
}
```

The fixed run kept validated DXIL, DXC disassembly, commands, timing, raw
readback and debug-layer messages in `D:\xorcist-stage8-20261204\compiler-lane-reads-fixed`.
The earlier failing comparison is in the sibling `compiler-lane-reads`.
The separate HLSL semantics runs are under `D:\xorcist-stage8-20261204\semantics`.
