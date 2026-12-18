# AMD Stage 10 compiler and DXR observations

## Automatically lifted callback

The synthetic GFX10 ISA fixture has one automatically recognised nonopaque RayQuery. It accumulates a different contribution for odd lanes, even lanes, and the distant triangle. Two nested EXEC save/restore pairs exercise lane-local branching inside the candidate callback. The guest IR contains the walk, the callback, and its consumer. The emitter derives its RayQuery plan from that IR. The consumer checks the reduction, ballot population, readfirstlane, and a read from logical lane 40.

The proof admits an acyclic, single-entry callback with forward edges to its merge. It checks definitions and PHI inputs, verifies the predicates depend only on candidate or invariant lane data, and requires every path through the callback to reach the accumulator update. The tested reduction uses wrapping integer addition and never commits, so visiting the two candidates in either order gives the same observable result. A callback that observes the last candidate is rejected. Paired execution uses the existing common rendezvous after the query. There are no group barriers inside the callback.

| Mode | CPU oracle | p50 | p95 | p99 | DXIL shared storage | DXIL barrier sites |
|---|---:|---:|---:|---:|---:|---:|
| Native Wave64 | 320/320 | 10.52 µs | 10.64 µs | 10.64 µs | 0 B | 0 |
| Baseline paired Wave32 | 320/320 | 10.88 µs | 11.08 µs | 11.08 µs | 32 B | 8 |
| Selective paired Wave32 | 320/320 | 8.96 µs | 9.16 µs | 9.16 µs | 32 B | 8 |

Each run used one dispatch per cutoff on a Radeon 780M, driver 32.0.32029.2010, Wave32–64, DXR 1.1. The five timestamps describe this fixture. Equal storage and barrier counts and the small sample leave the performance difference unconfirmed. Register counts, spills and occupancy were unavailable. The compiler-generated DXIL has no DXC optimization setting. DXC O3/Od below apply to the standalone HLSL fixtures.

Nested RayQuery, callbacks with waterfall cycles, LDS accesses, returning atomics and cross-half operations inside the callback require additional proofs. In particular, reordering candidates can change shared atomic return values or data seen by later callbacks even when the final sum agrees. The current proof fails closed when it detects these operations. The test visits zero or two candidates per lane. It gives no coverage of general traversal progress or more than one live query.

```powershell
$env:XORCIST_GPU_OWNED = '0'
$root = 'D:/xorcist-stage10-20261204'
$env:XORCIST_LIFTED_QUERY_OUTPUT = (New-Item -ItemType Directory -Force "$root/compiler").FullName
cargo test --locked -p xorcist-shader --lib recognises_candidate_callback_with_nested_exec_branches -- --nocapture
scripts/dxr-probe/build.ps1 -OutputDirectory "$root/dxr-build"
$probe = "$root/dxr-build/dxr-probe.exe"
& $probe nested-callback64 "$root/compiler/nested-callback-native.dxil" 'Radeon 780M' --debug
& $probe nested-callback32 "$root/compiler/nested-callback-paired.dxil" 'Radeon 780M' --debug
& $probe nested-callback32 "$root/compiler/nested-callback-selective.dxil" 'Radeon 780M' --debug
```

## Candidate and committed query state

The standalone HLSL records each successful and terminal Proceed, the candidate and committed primitive, geometry and instance indices, barycentrics, and exact float bits. The two triangles are at T=2 and T=4. The shader rejects primitive 0 and commits primitive 1. TMin controls whether the near triangle is present. The CPU check treats candidate order as unspecified and records exact endpoint disagreements separately in `windowsBoundsMatch`.

| Fixture | Radeon 780M | WARP |
|---|---|---|
| TMin=0.5, both candidates, O3 | Candidate T=4, after commit 4.5, after terminal Proceed 5, final read 5.5 | Committed reads all 4 |
| TMin=0.5, both candidates, Od | After commit 4.5 then 5, after terminal Proceed 5.5, final read 6 | Committed reads all 4 |
| TMin=3, one candidate, Od | Candidate T=4, committed reads 7, 10, 13, 16 | Committed reads all 4 |
| TMin=3, one candidate, Od with SSA snapshot | Committed reads 7, 7, 10, 13 | Committed reads all 4 |
| State verification across ten inputs | 4/10, each profile | 10/10, each profile |
| Strict Windows interval observation | 8/10, each profile | 7/10, each profile |

The two immediate getter calls in the one-candidate Od case use the same live query handle with no intervening Proceed or commit. The difference between 4 and 4.5 is 1,048,576 ULP. The snapshot variant changes only whether the second observation uses a second getter or the first SSA value. DXC O3 produces identical DXIL for the two variants. Od preserves the additional getter. In the affected inputs, reusing the SSA value under Od reproduces the O3 sequence exactly. The standalone DXIL bypasses Xorcist. Stable candidate identity, the one-candidate case, and the same DXIL on WARP narrow the difference to the backend execution of the query getter. These checks do not distinguish runtime, backend shader compilation and GPU execution inside that path.

The Windows spec defines a strict triangle interval and an inclusive procedural interval. The Gen9 CPU fixture reported by NVIDIA accepts certain exact TMin hits and recorded the near candidate followed by the far candidate in its two-triangle input. The original CPU oracle is evidence for that implementation and input. Xbox GPU traversal order and equal-distance tie handling remain unverified. In Stage 10, Radeon visited near first and WARP visited far first when both were present. The native origin fixture still differed on Radeon. The previously authored value snapshot variant passed on Radeon and WARP with O3 and Od through its identity, translation, rotation and non-uniform scale inputs. These observations do not justify rewriting T or origin in the production path. [Windows DXR ray extents](https://microsoft.github.io/DirectX-Specs/d3d/Raytracing.html#ray-extents) · [Windows committed T contract](https://microsoft.github.io/DirectX-Specs/d3d/Raytracing.html#rayquery-committedrayt) · [NVIDIA Gen9 CPU fixture results](https://gitlab.com/sminav/xorcist/-/blob/f045c55c/docs/research/PHASE6-AMD-STAGE7-RTX.md)

Native traversal needs a proof that order and endpoint differences cannot affect any observable result. A guest-order fallback would need access to the guest BVH and its generation, dependable guest intersection semantics and replay of all relevant callbacks. A post-traversal adapter cannot reconstruct a candidate pruned by native traversal. No fallback or numeric correction is enabled by this fixture.

## Overlapping BLAS and equal-distance candidates

`candidate-overlap` builds two separate BLAS allocations and instances. The second instance scales the object non-uniformly while keeping T=4 and T=5 unchanged. Translating that instance out of the ray gives a two-candidate control. The fixture records primitive, geometry and instance indices and every observed commit on both configurations.

Radeon and WARP passed all four cases under both DXC profiles with identical O3/Od readback on each adapter. With no commits, both adapters reported all four candidates in the overlapping scene. When committing every returned candidate, Radeon committed once at T=4. WARP committed at T=5 then twice at T=4, with distinct instances for the ties. Both finished at T=4 on instance 1 in this run. The matching final hit therefore coexisted with a different number and sequence of observable commits. The CPU check accepts either tied instance and verifies the observed commits. This strengthens the requirement for an order-independence proof when lifting a guest traversal.

## RTX reproduction

Build the probe with the command above. Run both candidate binaries at O3 and Od on the same adapters. Use the same binary per profile on all devices. Compare the SHA-256 and the JSON rows. A nonzero exit preserves the exact mismatching rows.

```powershell
foreach ($variant in 'CandidateSequence', 'CandidateSequenceRetained') {
    foreach ($profile in 'O3', 'Od') {
        $dxil = "$root/dxr-build/$variant-$profile.dxil"
        Get-FileHash $dxil
        & $probe candidate-sequence $dxil 'NVIDIA' --debug
    }
}
foreach ($profile in 'O3', 'Od') {
    $dxil = "$root/dxr-build/CandidateOverlap-$profile.dxil"
    Get-FileHash $dxil
    & $probe candidate-overlap $dxil 'NVIDIA' --debug
}
```

The recorded O3 hash for both variants is 5983514b1d693efead0433710e5c9cef7e8b4692563d141e95d385555d6636f1.
The Od hash is 439001bca90045ffeafa5eeb8cf10290c24329a68a558133481a466d2a43f275 for the getter pair and 49dc39629cc8eb526806c74ca31a52e864954ff82cb627ace31291902f80986b for the SSA snapshot. The build directory and sibling JSONL files under `D:/xorcist-stage10-20261204` contain the DXIL, disassembly, readback and debug logs. No RTX run was available on this rig.
The overlap DXIL and disassembly are in `dxr-overlap`, with SHA-256 34311934a99f39a1c7cc2efbd38d99c11758d3d47a4d2d579c8a3f7dee3a9a90 for O3 and 276542e5caab194b51a908284ca7c71c0db0cf258ff05fe5d245e1d18af56da3 for Od.

The optimized full `xorcist-shader` suite finished with 556 passed and 17 ignored. Strict Clippy passed for all targets and features. The folded-barrier test passed during that run. Intermittent hangs remain under observation.
