# Stage 9 automatic RayQuery recognition

The existing BVH64 recogniser now has a positive fixture that starts
from synthetic GFX10 ISA and produces executable Windows DXIL. The
fixture describes a stackless walk over one identity instance and one
opaque triangle. The recogniser discovers the loop, descriptor table
entry for the TLAS, ray inputs, instance mask and the exiting T value
in SSA. The fixture supplies machine instructions and ordinary resource
metadata. It does not construct a `RayQuery` plan.

The diagnostic recogniser checks the node-pointer addition, traces both
words of the TLAS base to the same descriptor load, and checks its
256-byte address conversion. It rejects alternate entries to the
discarded loop and observable instructions that are outside a preserved
callback. The negative fixtures independently replace the addition
with subtraction, change the address units, overwrite the high word
and add a buffer store. All four fail native translation. The
observable-effects check also conservatively rejects unproved LDS
stack writes. These checks are isolated to the experimental CFG entry
point.

| Radeon 780M mode | CPU oracle matches | GPU p50 | GPU p95 | GPU p99 | LDS declared in DXIL |
|---|---:|---:|---:|---:|---:|
| Native Wave64 | 320/320 | 7.40 μs | 7.48 μs | 7.48 μs | 0 B |
| Paired Wave32 | 320/320 | 7.84 μs | 7.88 μs | 7.88 μs | 32 B |
| Selective paired Wave32 | 320/320 | 7.84 μs | 8.36 μs | 8.36 μs | 32 B |

Five independent dispatches per mode compare final ray T, the ballot
count, `readfirstlane`, and `readlane` from logical lane 40. Miss
lanes retain TMax and the unwritten buffer tail keeps its poison.
Percentiles use nearest ranks on these five dispatches. They do
not establish a performance difference. Register pressure and occupancy
were unavailable. The measurements use driver 32.0.32029.2010 and the
D3D12 debug layer.

The candidate describes a single known synthetic topology. A general
matcher still needs a proof of traversal equivalence for arbitrary
box and stack protocols, callback order, and serialized Gen9 nodes.

```powershell
$env:XORCIST_GPU_OWNED = '0'
$env:XORCIST_HW_RT_WHY = '1'
$env:XORCIST_LIFTED_QUERY_OUTPUT = (New-Item -ItemType Directory -Force D:\stage9-compiler).FullName
cargo test --locked -p xorcist-shader --lib emit::rayquery_tests -- --nocapture
& .\scripts\dxr-probe\build.ps1 -OutputDirectory D:\stage9-dxr
Push-Location D:\stage9-compiler
try {
    & D:\stage9-dxr\dxr-probe.exe recognised64 recognised-native.dxil 'Radeon 780M' --debug
    & D:\stage9-dxr\dxr-probe.exe recognised32 recognised-paired.dxil 'Radeon 780M' --debug
    & D:\stage9-dxr\dxr-probe.exe recognised32 recognised-selective.dxil 'Radeon 780M' --debug
} finally {
    Pop-Location
}
```

## Nonopaque callback and candidate order

The second automatically recognised ISA fixture visits two triangle
kinds in the same BLAS node. Each accepted candidate adds its T bits
to a lane-private accumulator modulo 2³². A ray visits both
candidates or misses both. The callback keeps TMax invariant and
never commits a hit. It returns the accumulator through the same
ballot and cross-half reads as the opaque fixture.

The recogniser distinguishes a comparison against invariant TMax
from a lower-bound test. It gives the previous committed T an SSA
binding only when a loop-carried extent exists. The previous fallback
could bind that getter over the current candidate's T.

The paired CFG pass leaves branches inside the recognised traversal
to the lifter. The native and paired experiments accept the callback's
single straight-line block when its operations are lane-local. A
callback that observes candidate T through an accumulator must use
commutative addition and must leave all candidates uncommitted.
The negative fixture replaces the reduction with a value that depends
on the last candidate and fails translation in the experimental native
mode. There is still no proof for nested queries, waterfall loops,
callback LDS, returning atomics or cross-half operations inside the
callback.

| Nonopaque callback | CPU oracle matches | GPU p50 | GPU p95/p99 |
|---|---:|---:|---:|
| Native Wave64 | 320/320 | 8.44 μs | 8.76 μs |
| Paired Wave32 | 320/320 | 9.08 μs | 9.56 μs |
| Selective paired Wave32 | 320/320 | 8.96 μs | 9.32 μs |

Use the same commands with `observed64 observed-native.dxil`,
`observed32 observed-paired.dxil` or `observed32 observed-selective.dxil`.

The separate HLSL `candidate-sequence` probe rejects the near
primitive at T=2 and commits the distant primitive at T=4 by ID.
It records candidate and committed states by ID and checks them in
either visit order. Radeon visited near then far. WARP visited far then
near. Both returned the expected primitive ID and barycentrics.
For TMin=0.5, Radeon returned the candidate snapshot T=4, committed
T=4.5 immediately after commit, and committed T=5 after traversal.
The other three Radeon inputs and all four WARP inputs matched.
Readbacks were identical across DXC `-O3` and `-Od` per device.
This isolates the observation to the Windows DXR path used by the
standalone probe. It does not isolate a particular driver component.

NVIDIA's original Gen9 CPU fixture observed T=2 and T=4, skipped the
near primitive and committed the far primitive. The independent AMD
probe uses the same decision by identity on its own synthetic input.
An order-sensitive callback still needs a Gen9 ordering contract.
No coordinate or T correction was applied. Exact TMin ties and
procedural origin remain open beyond the earlier standalone evidence.
[Gen9 CPU candidate sequence](https://gitlab.com/sminav/xorcist/-/blob/f045c55c/docs/research/PHASE6-AMD-STAGE7-RTX.md)

DXIL, disassembly, exact commands and raw readbacks are stored in
`D:\xorcist-stage9-20261204\compiler` and
`D:\xorcist-stage9-20261204\sequence`.
