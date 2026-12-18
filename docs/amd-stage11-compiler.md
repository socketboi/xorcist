# AMD Stage 11 nested RayQuery and committed T

## Automatic nested traversal

The input is synthetic GFX10 ISA with a nonopaque outer walk and an opaque child walk. The child has its own loop operands and a separately allocated DXIL RayQuery handle. The outer callback adds the saved candidate T and the child's committed T to a wrapping integer accumulator. The child is given a miss ray in odd lanes and a hit ray in even lanes. The cutoff rejects an initial range of outer rays. Five cutoffs exercise empty, partial, asymmetric and full callback participation. The one- and two-triangle scenes exercise zero, one and two outer callbacks. The accumulator, ballot population, readfirstlane, and logical lane 40 are checked against the CPU oracle. All three wave modes returned 640/640 matching lanes on Radeon 780M.

The recogniser associates the child's BVH site and leaf fetch with its innermost natural loop. It verifies that the entire child is inside the outer callback and requires an independently accepted child in the live-out fixed point. The callback proof projects the child header directly to its exit and checks that every remaining path proceeds forward. It checks dependency on invariant or candidate-local SSA for child ray inputs. Admission currently requires a callback-free, force-opaque, root-table child with constant mask, zero TMin, a single entry and committed T as the sole observable result. The ordinary lifter emits each handle and its Proceed control flow. Only the outer query gets the paired-wave rendezvous. The two paired shaders have the same 32 B of declared shared storage and eight static barrier sites outside the child query.

The negative ISA fixtures also contain real buffer-descriptor waterfall operations, callback-local ballot and indexed reads/shuffle, and shared LDS read/write, CAS and returning atomic operations. They fail translation with those instructions present. The descriptor waterfall exposes a cyclic retry region whose per-lane descriptor access can be recognised separately. Removing its retry requires a proof for the complete callback including PHI, EXEC and waiting lanes. Cross-wave operations require a common callback event and logical participant mask. A callback ordinal from native Proceed does not supply that information because it can enumerate different candidates in different orders. LDS/CAS return values require preservation of shared dependencies and observable interleavings. A divergent group barrier would not establish any of these contracts. The combined fixture remains unsupported.

```powershell
$env:XORCIST_GPU_OWNED = '0'
$root = 'D:/xorcist-stage11-20261204'
$env:XORCIST_LIFTED_QUERY_OUTPUT = (New-Item -ItemType Directory -Force "$root/compiler").FullName
cargo test --locked -p xorcist-shader --lib emit::rayquery_tests -- --nocapture
scripts/dxr-probe/build.ps1 -OutputDirectory "$root/dxr-build"
$probe = "$root/dxr-build/dxr-probe.exe"
foreach ($case in 'nested-query', 'nested-query-multi') {
    & $probe "${case}64" "$root/compiler/nested-query-native.dxil" 'Radeon 780M' --debug
    & $probe "${case}32" "$root/compiler/nested-query-paired.dxil" 'Radeon 780M' --debug
    & $probe "${case}32" "$root/compiler/nested-query-selective.dxil" 'Radeon 780M' --debug
}
```

## Single-candidate and independent query getter test

Each query can see exactly one nonopaque triangle. The fixture checks Proceed and candidate type before reading candidate identity or T. It commits that triangle, observes committed status and identity, repeats the getter in the same committed epoch and then performs a terminal Proceed. In the two-query lanes the first query stays live while a second ray, with a different origin and TMin, goes through the same sequence. There is no candidate-order ambiguity in these inputs. The specification allows committed identity after a triangle commit and defines committed T as the current ending point, which changes when a new intersection is committed. [Windows DXR query states and getters](https://microsoft.github.io/DirectX-Specs/d3d/Raytracing.html#rayquery-intrinsics)

| Query, nonzero TMin | Candidate T | First getter | Repeated getter | After terminal Proceed |
|---|---:|---:|---:|---:|
| Radeon A, TMin 0.5, O3 and Od | 4 | 4.5 | 5 | 5.5 |
| Radeon B, TMin 0.25, Od | 3 | 3.25 | 3.5 | 3.75 |
| Radeon B, TMin 0.25, O3 | 3 | 3.25 | 3.25 | 3.5 |
| Radeon A, retained SSA, O3 and Od | 4 | 4.5 | 4.5 | 5 |
| Radeon B, retained SSA, O3 and Od | 3 | 3.25 | 3.25 | 3.5 |
| WARP A, same binaries | 4 | 4 | 4 | 4 |
| WARP B, same binaries | 3 | 3 | 3 | 3 |

The A sequence is the same when B is absent. Status and primitive identity stayed stable. The disassembly has six, five and four static CommittedRayT calls respectively in the direct Od, direct O3 and retained variants. O3 merges the consecutive B reads. The fixture thus isolates an observable per-handle dependence on getter execution even without a new hit or traversal ordering choice. Reusing the first committed value does not repair that first value. The experiment leaves the source of the backend behavior undetermined.

The native path is only usable when its complete hit and callback behavior is equivalent. For a known nonopaque commit, candidate SSA can supply the observed geometric parameter in this fixture because the candidate had already been captured and its identity survives commit. A general hybrid requires proving that candidate visibility, pruning and order have no guest-visible effects, or traversing the original guest BVH with its generation and reproducing callbacks. A native hit plus postprocessing cannot recover a candidate clipped before Proceed. No hybrid path or numeric correction is enabled. The original Stage 10 Gen9 CPU fixtures remain the comparison for guest behavior. Physical Gen9 and RTX results for this fixture are unavailable.

```powershell
foreach ($variant in 'CommittedGetters', 'CommittedGettersRetained') {
    foreach ($profile in 'O3', 'Od') {
        $dxil = "$root/dxr-build/$variant-$profile.dxil"
        Get-FileHash $dxil
        & $probe committed-getters $dxil 'NVIDIA' --debug
    }
}
```

The same DXIL hashes were used on Radeon and WARP. The ISA, DXIL, disassembly, exact readback and debug logs are in `D:/xorcist-stage11-20261204`. Radeon drivers and device configuration match Stage 10.

| Getter fixture | SHA-256 |
|---|---|
| O3 | `9905328289664765be2c6f80e8fffa40cefe0eff05db6483d9741e3697d09c6a` |
| Od | `1171fe366a369994252c4d7a65f0db1ccf89bbcb81b85fcab4e71ab8049dadb5` |
| Retained O3 | `8c886526df0b24058b0445bc6141ddbc286d51841419714b15eb976b4e334ab2` |
| Retained Od | `f2d33b6b5899603bddc695c6b91beae943beefdcfc7f543ed50e2ca78d0bd27e` |

## Timing control

The original Stage 10 paired and selective binaries are byte-identical. Their SHA-256 is `0a29c51cad7ec9b2b48650c7ce373113cb807e8deaf4690aa33e0e7380cb95f3`. The two Stage 11 paired binaries are also byte-identical, with SHA-256 `5731e156989ee8f423e305d6b5dd0cda6990bda730d71095490d8aa99fbd9547`. The strategy disables the single-use exchange optimisation when traversal can rewrite the guest CFG. The Stage 10 paired timing difference therefore had no shader-code cause.

Each cell contains 60 GPU dispatch timestamps from 12 independently started probe processes after an in-process warm-up of all five cutoffs. Execution order rotated through all six permutations twice. Use `--warmup` in place of `--debug` in the reproduction above. The exact launcher and raw timings are in `alternating.ps1` and `alternating` in the evidence directory. Percentiles use nearest rank.

| Fixture | Native Wave64 p50/p95/p99 | Paired Wave32 p50/p95/p99 | Selective paired Wave32 p50/p95/p99 |
|---|---:|---:|---:|
| Stage 10 nested EXEC | 10.68 / 11.00 / 11.20 탎 | 11.08 / 11.32 / 11.52 탎 | 11.08 / 11.32 / 11.44 탎 |
| Stage 11 two-candidate nested query | 15.64 / 17.52 / 17.68 탎 | 14.56 / 16.48 / 16.68 탎 | 14.52 / 16.48 / 16.72 탎 |

Dynamic instruction and barrier counts, LDS traffic, register use, spills and occupancy were unavailable. No optimiser changes were made for the timing result.

Full optimised `xorcist-shader` regression passed 558 tests with 17 ignored. The folded-barrier fixture passed in that run. Strict Clippy passed for all targets and features.
