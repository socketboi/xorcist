# AMD Stage 14 — executing Gen9 traversal on Radeon

## Original builder and independent oracle

The Gen9 desktop toolchain under `D:/Projects/Microsoft GDK/261000/xbox` can build a BLAS on the PC. The previous `E_NOINTERFACE` was reproduced with the same executable, DLL, feature level and Gen9 `ID3D12Device` interface. Moving the working directory to `bin/devpctools/gen9` alone made both creation functions succeed. Adding only that directory to process `PATH` also succeeded with the original working directory. This isolates the failure to the desktop loader's dependency search context. The exact DLL lookup that causes the HRESULT was not traced. The SDK's desktop import libraries are present. Gen9 interfaces use `IGraphicsUnknown`, so the probe passes `__uuidof` and the typed output address without the Windows COM `IID_PPV_ARGS` helper.

The probe uses documented desktop commands to build a single nonopaque triangle, query serialization size, and serialize. `XGBVHComputer::DeserializeBVH` and `ValidateDecompressedBVH` checked the uncompressed result. An independent `SERIALIZE_AND_COMPRESS` call produced a CPU-compressed payload. `DecompressBVH` with the original geometry and its source immediately after the serialized header succeeded, and `ValidateDecompressedBVH` returned `S_OK` against the original BLAS. The 1,024-byte result allocation, 4,096-byte scratch allocation, 512-byte serialized output and 140-byte compressed output are measurements for this fixture. The `OfflineRT` and `BVHIntrinsic` samples were absent locally. The `xdxrofflinebvh.dll` exports include `rtcBuildBVH`, but the shipped Gen9 device and XG interfaces already provide the documented route.

The Radeon fixture uses the unchanged bytes from that generated BLAS in one scene, with an authored TLAS pointing at its root. Other scenes use independently authored SDK-typed nodes. The original CPU ShortStack implementation emits the expected rows from the same resident bytes. Its results are a per-ray oracle for this matrix. Gen9 GPU execution, cross-lane scheduling and untested edge ownership still need separate evidence.

## GPU execution

The fixture compiles through original Xbox `xdxc.exe` and the SDK headers, then runs the real containers through Xorcist's GFX10 → CFG/SSA → `intersect.rs` → DXIL path. The Windows test harness binds an actual guest-address directory and a raw scene page in D3D12. It validates DXIL, dispatches on Radeon 780M with driver `32.0.32029.2010`, and checks all 16 dwords per lane, including callback count, the first two primitive IDs and T values in order, first candidate barycentrics and instance ID, and committed T, identity, barycentrics and object-space X. Each valid scene requires an empty fault buffer. The fixture varies TMin and TMax, includes nonzero TMin, zero X/Y ray direction components, candidates rejected before a later commit, an FP16 or FP32 box and two translated instances sharing the same BLAS.

| Original SDK variant | Leaf | Builder BLAS | FP32 box | FP16 box | Two instances |
|---|---:|---:|---:|---:|---:|
| ShortStack Wave64 | 32/64 | 32/64 | 32/64 | 32/64 | 57/64 |
| ShortStack Wave32 control | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 |
| LongStack Wave64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 |
| Coherent HT Wave32 | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 |

ShortStack Wave64 is a reproducible negative case. In the original `StackInit`, the stack pointer is the lane index multiplied by four. `StackPop` starts extracting the push count at bit 7 of the same word. A fresh stack therefore has a nonzero decoded count for lanes 32–63. Both operations are present in the original Wave64 machine listing. An invalid stack entry with that count takes the parent-revisit route instead of terminating. The translated DXIL preserves the bit extraction and has an early exit when the existing traversal loop guard exhausts its 4,096 iterations. The Radeon readback is untouched for the upper half in the leaf case, and the box cases report guest page faults. The original Wave32 compilation, in which the initial lane offset never reaches bit 7, passes. This local source and ISA conflict blocks accepting the original Wave64 ShortStack output. It does not establish how a console GPU behaves in every parent-revisit case.

The exact shared-edge scene remains a strict differential. At lane 24 the normalized intersection lies on the triangle edge. CPU ShortStack reports a miss, while the Radeon software node path reports a committed hit with barycentrics `(0.5, 0.5)`. LongStack Wave64 and HT Wave32 both reproduce this same discrepancy. There is no Gen9 GPU edge result here. The fixture archives all outputs and faults before reporting the mismatch.

Two additional LongStack Wave64 controls passed all 64 lanes with zero page faults. One gives two intersected FP16 children equal distances and checks the reject/commit policy against the CPU sequence. The other traverses a FP32 TLAS containing two instances that share a BLAS with a FP16 internal node, using an inverse non-uniform X scale for the second instance. With the original iteration-counter instrumentation, this multilevel scene still matches all 16 result words. The 64 SDK iteration counts are 5 for 5 lanes, 6 for 35, 8 for 3 and 10 for 21.

Paired Wave32 uses the strict `wave_cfg` compiler entry. It rejects the original ShortStack and LongStack Wave64 control flows because it cannot prove uniform loop exits and back edges. An initial run through the generic Wave32 fallback removed the Radeon device during the ShortStack dispatch. That folded shader had a 32-thread group in DXIL and was never accepted as a paired Wave64 execution. The reproducer now uses the strict route only for requested pairing. Native LongStack demonstrates per-lane divergent traversal and correct final callback rows for these scenes. It leaves nested queries, waterfall retry, collective callback events and cross-half memory/atomic histories open. The SDK headers' shared query state also precludes treating two live `XboxRayQuery` objects as a valid nested-query fixture.

```powershell
$stage = 'D:/xorcist-stage14-20261204'
& scripts/dxr-probe/run-gen9.ps1 -ReportDirectory "$stage/repeat-native"
& scripts/dxr-probe/run-gen9.ps1 -ReportDirectory "$stage/repeat-paired" -Paired
& scripts/dxr-probe/run-gen9.ps1 -ReportDirectory "$stage/repeat-edge" -Scene edge
& scripts/dxr-probe/run-gen9.ps1 -ReportDirectory "$stage/repeat-iterations" -Variant long -Scene multilevel -Iterations
& scripts/dxr-probe/run-gen9.ps1 -ReportDirectory "$stage/repeat-nodes" -Variant long -Scene multilevel -NodeTrace
& scripts/dxr-probe/run-gen9.ps1 -ReportDirectory "$stage/repeat-timing" -Variant long -Scene offline -Samples 32
```

The first three invocations keep failing differentials visible in their exit status. The last measures one verified software route. Xbox listings and generated BVHs remain outside Git. Existing instruction-level tests also cover the first page fault for unmapped nodes and a box read spanning a page boundary. The instrumented multilevel scene passes its final CPU differential and an independent analytic check of all 405 recorded BVH calls. The check compares exact pointers, node kinds, extents and four output dwords, including FP32 root order, sibling instance transitions, FP16 child ordering, exact-TMax pruning and raw triangle numerators. Stack overflow and full parent-revisit parity remain open.

For LongStack Wave64 over the original builder BLAS, 32 timestamped dispatches used one 64-ray group each and reproduced the untimed readback. GPU p50/p95/p99 were **21.84 / 29.56 / 29.84 µs**. Dividing 64 rays by the median gives **2.93 million rays/s** for this one-group test. DXIL declares 8 KiB of LDS and contains zero group-barrier calls. Register pressure, spills and occupancy were unavailable. There is no equivalent native or hybrid measurement on this workload yet.

## Hybrid constraints

Windows inline DXR operates on a native AS and provides no interface for intersecting a specified original Gen9 node. A final closest-hit query can be substituted only after proving observable attributes, extent, termination and order independence for the guest shader. Order-dependent callbacks require preserving the original traversal even if the native final hit is identical. A native filter would additionally need to prove that it never removes a guest-visible event, including boundary and tie cases. A viable dual representation would keep original pages and a native AS linked to the same physical backing and generation, with both retained through the flight. Extra residency and synchronization would follow from those peak simultaneously live versions. The current harness holds one 64 KiB guest data page and a separate zero sink per dispatch. It does not measure a native AS retained alongside it.

## Handoff for NVIDIA and AMD

The standalone `CommittedRayT` source, exact command, DXIL hashes and AMD report are ready for NVIDIA's RTX run. Stage 14 checked the archived DXIL disassembly and state ordering. It contains two opcode-200 calls after a hit commit with no intervening query mutation and a third after terminal `Proceed()`. A Radeon machine-ISA capture tool was unavailable locally. Radeon-side output from Stage 13 remains the evidence and the failing component beneath validated DXIL remains open. [Standalone reproduction](amd-stage13-committed-t.md)

NVIDIA revisions `4e4087bc`, `2d307f51` and `854f1dd8` were tested in a detached worktree. Their production source did not contain the shader-guarded patch. On `854f1dd8` the production path has **22 PASS / 11 FAIL**. The unchanged experimental overlay passes **31 / 33** runnable checks and clears all original nine failures. Both new colour copy cases pass in both settings. Queue-fence capture passes with baselines 5, 9 and 12. The latest archived Copy → native Compute Dispatch → Direct replay also passes with 256 exact transformed bytes. The two new depth copy cases fail at the same first differing physical byte on flight 0 with either guard setting.

| Fixture | First different physical backing byte | Destination in the fixture's layout |
|---|---:|---|
| `depth-copy-scoped` | 65,924 (`0x10184`) | Depth plane, mip 1, slice 0, `(17, 20)` |
| `whole-depth-copy-alias` | 464,296 (`0x715a8`) | Depth plane, mip 2, slice 0, `(16, 23)` |

The coordinates use Xorcist's layout model. The instrumented `854f1dd8` diagnostics build retains the original byte assertions and prints the first incorrect dword plus the next three. Both fixtures read `0x00000000` where the model expects the FP32 subnormal `0x00010203`. The next three dwords agree in each sample. This holds with the guard enabled and disabled. The evidence localizes a physical depth round-trip divergence. It does not yet distinguish the first conversion or copy that flushes the value. The optional instrumentation diff and all four byte logs stay in the local report.

HTile remains pending an independent oracle. The patch applies unchanged to all three revisions. Integration into NVIDIA's production route and acceptance after integration remain open. The raw reports are under `nvidia-*`, `2d30-*` and `854f-*` in the local stage directory. [Shader-guarded patch](amd-stage13-shader-guarded.patch.txt) · [Stage 13 acceptance](amd-stage13-runtime.md)

## Regression and ignored tests

The Radeon run of the full `xorcist-shader` suite passed 561 tests with 17 ignored. Four isolated folded-barrier processes each passed, and each recorded 20 hardware runs. Strict Clippy passed for `xorcist-shader`. Workspace-wide strict Clippy reproduced 24 `xorcist-gpu` library diagnostics and 38 from its test build. They include precedence, dead code, documentation, overlapping patterns and `Arc` type ownership. The shader changes are confined to the opt-in test harness and synthetic sources.

Asset policy admits the two new authored C++ sources by exact path. They still go through the size, text, file signature and encoded data checks. The SDK and generated artifacts stay in the local stage directory.

| Count | Audit of ignored tests |
|---:|---|
| 6 | GPU division fixup, experimental nested EXEC CFG, half-LDS batching, Wave32 pixel tiling, the synthetic water tile generator, and strict joins were explicitly executed and passed. Strict joins used `XORCIST_STRICT_JOINS=1`. |
| 5 | The title shader cache, the hot-program census and the three archived guard/half-LDS/paired checks require title-derived files. |
| 4 | DXIL optimization, bitcode writing, the generic paired Wave64 benchmark and the cost-report command are measurement or inspection tools. |
| 1 | `probe` is a fixture-driven inspection tool, enabled through `XORCIST_PROBE`. |
| 1 | The F64 conversion fixture assumes flushing a subnormal result. The enabled regression uses the current IEEE contract pending Gen9 GPU evidence. |
