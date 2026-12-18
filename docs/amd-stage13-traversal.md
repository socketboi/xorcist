# AMD Stage 13 — Gen9 traversal evidence and route selection

## Original contract and proof boundary

The local GDKX 261000 installation under `D:/Projects/Microsoft GDK/261000` provides Xbox documentation, the Gen9 HLSL and XG headers under `xbox/include/gen9` and the desktop Gen9 tools. The local documentation sources were **XDXR Standalone Traversal**, **Raytracing hardware design**, **XDXR BVH builders** and **BVH Compression**. The SDK contents, compiler listings, binaries and traces stay outside Git.

| Source | Established | Open |
|---|---|---|
| GDKX Standalone Traversal documentation | ShortStack follows the default divergent traversal algorithm. LongStack has a 32-node limit and can miss hits. The coherent `HT` variant requires uniform TLAS and flags and a candidate-type check in a `Proceed` handler. Standalone iteration reporting and its optional limit are guest-visible. The documented `XboxRayQuery` has shared state and requires finishing one object, including its final getters, before creating or using another. | Per-iteration EXEC, actual stack and tie order, the implementation of `HybridTraversal` and how its callback epochs match the guest ISA. The Stage 12 synthetic nested GFX10 workload exercises independent lifted handles. Its success cannot certify nested usage of the SDK `XboxRayQuery` interface. |
| GDKX hardware and builder documentation | BVH32/BVH64 differ in node pointer width. The pointer encodes node kind and a 64-byte-scaled offset. Descriptor flags control box growth, child sorting, bounds and triangle return mode. FP16/FP32 boxes and triangles can be tested by different active lanes in the same instruction. The documented input extent caps the node test. Builders can change the topology, including quad grouping and TLAS pull-up. | The order across TLAS/BLAS and callback boundaries, equal-distance ties, rounding and exact boundary results, inactive-lane effects and original compiled ISA. The instruction's extent alone does not establish API-level `TMin` and `TMax` behaviour. |
| GDKX BVH Compression documentation and XG declarations | The offline build and serialize/compress path yields versioned Gen9 BLAS data. `XGBVHComputer` checks version and alignment during in-place deserialization and exposes CPU decompression. GPU decompression is unavailable in the desktop XG DLL. | Both exported device creation functions in the local Gen9 desktop `d3d12_xs.dll` returned `0x80004002` with the SDK's `ID3D12Device` interface. A working configuration for builder-generated data and the OfflineRT sample were unavailable. |
| NVIDIA's CPU fixture with the original ShortStack header and XG DLL | Locally reproduced with `/O2` and `/Od`, with identical logs. The original implementation reported primitive 37 at `t=2`, then primitive 38 at `t=4` when 37 was rejected. Primitive 38 was committed. The ray exactly at `TMin=2` hit, and the ray at `TMax=2` missed. Both 86-row grids differed from a strict interval in 18 rows. `ValidateDecompressedBVH` returned `S_OK` for identical authored BLAS data and `S_FALSE` after a vertex change. | These are SDK-typed, manually authored synthetic data. Original builder topology, Gen9 GPU EXEC, callback participation and side-effect histories still need evidence. [NVIDIA fixture and RTX results](https://gitlab.com/sminav/xorcist/-/blob/f045c55c/docs/research/PHASE6-AMD-STAGE7-RTX.md) |
| Windows DXR contract | Triangle hits use an open interval. Procedural hits use a closed interval and the shader supplies the hit parameter. A commit can reduce the active traversal extent. | The DXR API exposes neither the Gen9 stack nor a portable sequence of guest callback events. [DXR ray extents and inline traversal](https://microsoft.github.io/DirectX-Specs/d3d/Raytracing.html#ray-extents) |

## Source and generated ISA

- **ShortStack.** `StackPop` uses a per-lane LDS short stack with 16 slots and a TLAS depth marker. When an entry is absent but pending work remains, it finds a parent and resumes. `HandleBoxTests` processes the first selected child and records the remaining children. Each step uses the current traversal extent and updates the pending instance, leaf, T and attributes before yielding a nonopaque or procedural candidate. Exact child ties still need hardware evidence. See local `XDXRStandaloneTraverseShortStack.hlsli` around lines 2675, 3443, 3583, 3667 and 3831–4100.
- **LongStack.** The per-lane LDS stack visits the first hit and pushes siblings in reverse order. A marker distinguishes a return from BLAS into TLAS. Pushes at capacity are dropped, so ShortStack recovery cannot be used to replace LongStack's semantics. See `XDXRStandaloneTraverseLongStack.hlsli` around lines 3443–3537.
- **Coherent hybrid (`HT`).** `TraversalState_Hybrid` combines a uniform TLAS stack with a divergent stack, with explicit live-lane and hit-lane masks. It can return from `Proceed` while lanes remain live even when a particular lane has no pending hit. The inspected ballot consumers use the low dword. The fixture therefore uses the documented default Wave32 for HT. A Wave64 equivalent needs an independent proof for both halves. See `XDXRStandaloneTraverseHT.hlsli` around lines 3451, 3533, 3807–3915 and 4406–4440.
- **Attributes and termination.** The divergent triangle path accepts `TMin <= t < current T` after culling and derives the triangle T and barycentrics from the returned numerators and reciprocal denominator. Candidate and committed getters use separate instance/leaf state. The object-space origin uses the world origin transformed as a point and direction as a vector. `CommitProceduralPrimitiveHit` stores the supplied T and commits, and accept-first can end traversal. See `XDXRStandaloneTraverseShortStack.hlsli` around lines 2182, 3093–3120, 3237–3270 and 4039–4058.

The original Xbox `xdxc.exe` compiled [the authored fixture](../scripts/dxr-probe/gen9-traversal.hlsl) through the three SDK implementations. The descriptor-table listings show `image_bvh64_intersect_ray` and `s_and_saveexec_b64` in the divergent Wave64 variants and `image_bvh_intersect_ray` and `s_and_saveexec_b32` in HT Wave32. These observations establish code generation. Dynamic EXEC and callback membership require a console trace.

Xorcist's existing ISA → CFG/SSA → software DXIL path produced three validator-clean shaders and three Radeon compute PSOs from these same inputs. That confirms the compiler path through pipeline creation. A dispatch with builder-generated Gen9 nodes remains pending, so these results establish neither committed output parity nor intermediate stack and node parity. The native recognizer rejected ShortStack at `0x398` and LongStack at `0x240` because their TLAS low base had no SSA definition in the shape it expects. It classified HT's three BVH32 sites as unpaired and rejected the first at `0x1ac`. These are recognizer limitations, independently of the need to prove which callbacks are observable.

```powershell
$stage = 'D:/xorcist-stage13-20261204'
$sdk = 'D:/Projects/Microsoft GDK/261000/xbox'
$out = "$stage/gen9-isa"
New-Item -ItemType Directory -Force $out | Out-Null
$env:XORCIST_GPU_OWNED = '0'
foreach ($variant in 'short', 'long', 'ht') {
    $defines = switch ($variant) {
        'long' { '-DTRAVERSAL_LONG=1' }
        'ht' { '-DTRAVERSAL_HT=1' }
    }
    & "$sdk/bin/devpctools/gen9/xdxc.exe" -T cs_6_6 -E main -HV 2021 `
        -I "$sdk/include/gen9" -O3 -noacoprecompile @defines `
        -Fo "$out/$variant-table.cso" -Fh "$out/$variant-table.lst" `
        scripts/dxr-probe/gen9-traversal.hlsl
    if ($LASTEXITCODE) { throw "Gen9 compile failed for $variant" }
}
$inputs = @('short', 'long', 'ht') | ForEach-Object { "$out/$_-table.cso" }
$env:XORCIST_ADAPTER = 'Radeon 780M'
$env:XORCIST_REQUIRE_HW_GPU = '1'
$env:XORCIST_BVH_NO_HIT = '0'
$env:XORCIST_BVH_MISS = '0'
$env:XORCIST_HW_RT = '0'
$env:XORCIST_EMIT_DUMP = "$out/software-dxil"
& ./target/debug/xorcist.exe translate @inputs --list --jobs 1 --validate --pipelines
$env:XORCIST_HW_RT = '1'
$env:XORCIST_HW_RT_WHY = '1'
& ./target/debug/xorcist.exe translate @inputs --list --jobs 1 --validate
& "$stage/nvidia/scripts/dxr-probe/run-gdkx-cpu.ps1" `
    -ReportDirectory "$stage/gdkx-cpu" -Gen9IncludeDirectory "$sdk/include/gen9" `
    -DesktopXgLibrary "$sdk/bin/devpctools/gen9/XG_XS.dll"
```

## Software node lowering audit

`emit/intersect.rs` lowers an individual BVH node instruction. The guest CFG provides TLAS and BLAS transitions, the stack, callbacks, commit and termination. Software node output is four dwords and must match the instruction exactly wherever the guest observes it. The tests in `emit/intersect_tests.rs` lower ISA to DXIL and compare node results with Xorcist's own CPU reference. Both implementations share assumptions about intersection, ties and special values. These tests cover the compiler and execution of that reference.

The title-memory path keeps address carries for BVH32 and BVH64 and handles an FP32 box crossing a 64 KiB page boundary. An unavailable page can record a fault and produce placeholder data. A dispatch with observable callbacks cannot be recovered by blindly replaying it after that fault. The resource-backed path forms a 32-bit raw-buffer offset and assumes sorted boxes and barycentric output. It does not certify the full Gen9 address range or arbitrary descriptor flags. Known nonzero box growth is now rejected during software lowering for both instruction forms because dropping it can change which children the guest visits. Descriptor bounds, triangle-ID mode, half-width operands and Gen9 intersection parity remain unverified for a general exact route.

`xorcist-gpu::hwrt` builds Windows D3D12 acceleration structures. Its guest-VA map binds those objects. It does not produce the original Gen9 node contents at that VA. `Lower::run` rejects surviving guest BVH instructions when native RT owns the structures. That rejection prevents an unsupported shader from falling through to a node reader with the wrong data. Successful execution of the host-buffer and title-memory unit tests does not establish a working original-BVH producer for this runtime.

## Route admission

| Route | Required evidence before the dispatch |
|---|---|
| Native hardware RayQuery | The existing recognizer must prove that eliminating traversal preserves SSA, PHIs, live-outs, EXEC and effects. The route also needs a proof that relevant hit attributes, boundary results and termination agree. For observable callbacks, it must preserve the observable set of candidates and their dependencies. An associative update alone cannot justify reordering when earlier commits can prune later candidates. |
| Hybrid | Keep authoritative traversal state and guest callback execution in CFG/SSA. A hardware filter must conservatively include every guest event that could matter, including endpoint and tie cases. Validate candidate identity and intersect with the guest rules before applying effects. DXR can prune candidates as it traverses and sorts no guest event stream. Reordering the candidates it does return cannot restore the missing events. A production filter still needs its own proof and matching native and guest resource generations. |
| Exact software on GPU | Pin original Gen9 TLAS/BLAS bytes, descriptor modes, physical mappings, residency and producer dependencies for the dispatch and its flight. Prove ISA and per-lane node output parity, then keep the guest stack, candidate/commit versions and callback effects in the existing CFG. A missing page or unsupported mode must prevent admission before any callback effects. |

These are admission criteria. The current patch rejects one unsupported instruction mode. The next original-data differential requires a builder-generated synthetic scene with recorded node identities and generations. Compare each node's input, four output dwords and stack transitions with original CPU traversal where applicable. A Gen9 GPU trace is required to close EXEC and callback semantics. It should include mixed node kinds, overlapping and equal-distance children, instances with non-uniform transforms and lanes which finish in different iterations.

For paired Wave32, Stage 12 establishes the group-wide round protocol and admissible atomic histories for its Windows candidate stream. The compiler-lifted nested waterfall passed separately. The combined GFX10 workload still needs authoritative guest event boundaries. Exchange must group only lanes at the same guest callback event. Every lane in the barrier's scope must reach the rendezvous, including retired lanes, while callback side effects run exactly once for each participating lane. A waterfall retry can be projected away only when its proof identifies a pure descriptor selection with equivalent scalar live-outs. None of the Stage 12 results establish those properties for arbitrary traversal.

The Stage 13 Radeon control reproduced all three automatically translated nested-waterfall passes and all four group-round/atomic passes across Wave32, Wave64, O3 and Od. Baseline and selective paired lowering again emitted identical binaries. The combined negative case stays rejected in all three modes. The full Radeon shader regression passed 560 tests with 17 ignored. Four independent hardware processes passed the folded-barrier fixture. Strict Clippy passed for `xorcist-shader` across all targets and features. Workspace-wide strict Clippy reports 24 existing `xorcist-gpu` library diagnostics and 38 for its test build, including the precedence warning in `shadow/onepass.rs` and `Arc` ownership warnings. Comparative p50/p95/p99, LDS traffic, register use, occupancy and spills require three executable, semantically equivalent routes on the same input. That dataset is still unavailable.
