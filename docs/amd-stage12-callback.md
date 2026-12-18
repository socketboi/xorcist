# AMD Stage 12 Wave64 callback execution

## Automatic descriptor waterfall lowering

The Stage 11 nested-query fixture now executes its descriptor waterfall inside the outer callback. Each active lane selects one of two different read-only buffer inputs, with independently authored contents. The same ISA exercises two nonopaque outer candidates, a child query per callback, and five asymmetric cutoff masks. The oracle checks the contributions from the selected resource and both query handles, ballot population, readfirstlane, and logical lane 40. Native Wave64 and both paired Wave32 modes matched **320/320** lanes each on a Radeon 780M.

The resource tracker proves that the guests selected by a descriptor comparison are exactly the lanes served by that pass and that the retry keeps exactly the unserved lanes. The diagnostic compiler additionally verifies the complete retry body, a single forward predecessor, restoration of the saved parent EXEC, and absence of an observable scalar recurrence through PHIs. The body admits a descriptor lookup and a read-only buffer access. The existing per-lane descriptor lowering makes the proven comparison true for each participating lane. Every lane is then served in one pass, the retry mask is empty, and there is no retry edge to contribute to the PHIs. The compiler removes that edge and its PHI arguments, preserves all SSA value identities and resource sites, then rebuilds EXEC with the revised CFG. Resource tracking is rechecked against the original CFG if the compiler widens another branch. No barrier is needed inside the projected waterfall.

The negative ISA variants preserve two actual queries and an observable scalar after retry, or shared atomic side effects inside retry. Neither qualifies for edge projection. Cross-lane operations inside the callback continue to fail closed under the native and paired experimental modes.

```powershell
$env:XORCIST_GPU_OWNED = '0'
$root = 'D:/xorcist-stage12-20261204'
$env:XORCIST_LIFTED_QUERY_OUTPUT = (New-Item -ItemType Directory -Force "$root/compiler").FullName
cargo test --locked -p xorcist-shader --lib emit::rayquery_tests -- --nocapture
scripts/dxr-probe/build.ps1 -OutputDirectory "$root/dxr-build"
$probe = "$root/dxr-build/dxr-probe.exe"
& $probe nested-waterfall64 "$root/compiler/nested-waterfall-native.dxil" 'Radeon 780M' --debug
& $probe nested-waterfall32 "$root/compiler/nested-waterfall-paired.dxil" 'Radeon 780M' --debug
& $probe nested-waterfall32 "$root/compiler/nested-waterfall-selective.dxil" 'Radeon 780M' --debug
```

## Group rounds and actual atomic histories

The standalone HLSL protocol experiment uses 128 threads and two logical Wave64 masks. Each lane advances one ready query state, publishes a callback event when its child finishes, or publishes an empty slot. The whole group reaches every publication, consumption and recycling barrier. The group-wide stop bit is read by all threads before it can be reset. A retired lane no longer calls Proceed or runs effects, while still reaching each group barrier.

The test reads the exact masks, the first participating lane, logical lane 40, and a shuffle to the opposite half. Shared LDS publishes the data read in those exchanges. Within one round, participating lanes perform Add, Exchange and CAS on three shared words per logical wave. The CPU oracle verifies an exact sequence of distinct Add returns, reconstructs the Exchange predecessor chain, and checks the sole successful CAS and the values observed by the losing CAS operations. It checks memory at the end of the last round. These checks accept different hardware interleavings if they admit a schedule respecting each event's Add → Exchange → CAS order and all round boundaries. There is no prescribed lane order for conflicting atomics.

Radeon passed physical Wave32 and Wave64 at both DXC profiles, with 40 and 92 events in the two logical waves and five group rounds. WARP on this rig did not expose the requested forced wave widths for this experiment. The prototype establishes workgroup progress and legal histories for **Windows candidate events**. A compiler transformation also needs a proof of which lanes share a guest callback event. A native Proceed ordinal or a child completing on a particular round supplies no such proof.

The same standalone overlap DXIL again committed once on Radeon and three times on WARP at equal final T. A guest atomic increment per committed callback would distinguish the executions even if every return sequence were locally legal. An event grouping based on native Proceed progression cannot repair an omitted or reordered observation. The combined GFX10 ISA with nested queries, descriptor retry, cross-half operations and shared returning CAS/Exchange/Add remains explicitly rejected. The standalone protocol has no production translator entry.

```powershell
foreach ($width in 32, 64) {
    foreach ($profile in 'O3', 'Od') {
        & $probe "callback-rounds$width" "$root/dxr-build/CallbackRounds$width-$profile.dxil" 'Radeon 780M' --debug
    }
}
```

## Committed T on identical DXIL

The geometry probe uses one triangle or one procedural AABB and an authored procedural plane. Candidate getters run only after successful Proceed with the appropriate candidate type. Committed identity is read only after a hit. It records two committed T reads with no intervening query operation and a third after terminal Proceed. There are nine ray intervals for each of identity, translation and non-uniform scaling. Each adapter consumes the same profile binary.

| Geometry | Radeon legal-state T and IDs | Radeon interval check | WARP legal-state T and IDs | WARP interval check |
|---|---:|---:|---:|---:|
| Triangle, 27 inputs | 12 | 24 | 27 | 21 |
| Procedural, 27 inputs | 12 | 27 | 27 | 27 |

At TMin=0.5 the triangle candidate is at 4 and the three Radeon reads are 4.5, 5 and 5.5. For the procedural hit explicitly committed at 3 the first read is 3, followed by 3.5 and 4. WARP returns the original hit parameter on all three reads. O3 and Od produce identical result rows per adapter in this matrix. Candidate and committed identities stayed stable in the hit cases. The effects persist across all three transforms. For triangles both implementations sometimes accepted an exact endpoint that the strict Windows interval excludes. The Windows procedural interval includes both ends. NVIDIA's original CPU ShortStack fixture accepts exact TMin in cases where RTX excluded it and reported a near candidate followed by a far one in the two-triangle input with a fixed reject/commit policy. These are separate platform observations. [Windows ray extents and query contract](https://microsoft.github.io/DirectX-Specs/d3d/Raytracing.html#ray-extents) · [NVIDIA Gen9 CPU and RTX observations](https://gitlab.com/sminav/xorcist/-/blob/f045c55c/docs/research/PHASE6-AMD-STAGE7-RTX.md)

A hybrid fallback has to preserve guest traversal state and candidate ordering. The existing software lowering can only continue with a valid Gen9 node representation. Native-only snapshots do not provide that input, so switching after an unrepresentable callback would lose observations. Retaining the versioned guest BVH and executing its original CFG before any effect is an exact route to investigate when its representation is available. The package makes no numerical correction, candidate replacement, or late fallback. The component that causes the Radeon getter change is still undetermined.

```powershell
foreach ($profile in 'O3', 'Od') {
    $shader = "$root/dxr-build/CommittedGeometry-$profile.dxil"
    Get-FileHash $shader
    & $probe committed-geometry $shader 'Radeon 780M' --debug
    & $probe committed-geometry $shader 'WARP' --debug
    & $probe committed-geometry $shader 'NVIDIA' --debug
}
```

The last command is the RTX reproduction. No RTX measurement was available on this rig. The O3 SHA-256 is `794032b88b46f56a9e37a53ef2a62c7418a8ab287bdc5395011f1cdc29f9dce0`. The Od SHA-256 is `47eabebc0ce64bab6120a00e8fc56c7b0f0a608b398bc1e2d2a8d5ad13056705`.


## Timing and regression

Baseline and selective paired lowering produced identical DXIL. Their common SHA-256 is `f23981252f89055300b00c902abeb47e3d871a93346bea6937b30ff9cb8bf425`. Only one paired configuration is timed. There are 12 warmed independent processes per binary, alternating native and paired, and 60 dispatch samples per binary. Use `--warmup` in place of `--debug` with the waterfall command above. The exact launcher, timestamps, DXIL and complete readbacks are stored in `D:/xorcist-stage12-20261204`.

| Executable variant | GPU p50/p95/p99 | Declared LDS | Static group barriers |
|---|---:|---:|---:|
| Native Wave64 | 15.20 / 16.00 / 16.08 µs | 0 B | 0 |
| Paired Wave32 | 14.80 / 15.08 / 15.16 µs | 32 B | 8 |

The descriptor selection is a non-uniform resource lookup and introduces no cross-wave exchange. The paired exchanges are outside the callback. The separate group-round experiment declares 1,052 bytes of shared memory and executes four group barriers per round, with 20 barrier instances over five observed rounds. Hardware LDS traffic, register use, spills and occupancy were unavailable.

The full optimized `xorcist-shader` regression ran on Radeon with 559 PASS, zero failures and 17 ignored. The folded-barrier fixture passed in the full suite and four isolated processes. Strict Clippy passed for all shader targets and features. Asset policy passed.
