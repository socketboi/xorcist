# Phase 6 P0.4 — Offline shader compiler gate

## Runtime-context baseline

The shader translator baseline is `a8e26f92`. The audit covered 25,985 byte-distinct original Xbox shader containers and 26,180 native program records. All records joined to the original ISA audit by container and ISA content, native part, and program index. An Xbox container can carry more than one hardware program. The graphics stage in the DXIL header and the native hardware stage are counted separately.

The independent original GDKX 261000 sample check matched ISA byte lengths for all 1,463 control records through `IDxcXboxHwShader::GetCode`. `GetStageName` reported PS, CS, PRS and VS. PRS corresponds to the mesh records in that sample. `GetShaderStats` returned `E_NOTIMPL` on the sample inputs. Wave width and compute group sizes therefore come from Xorcist’s parsing of the original native metadata. Reference `xbox/include/gen9/dxcapi_xs.h` at `IDxcXboxContainer`, `IDxcXboxHwShader` and `DxcXboxShaderStaticsV1` in the installed SDK.

Original compiler references in the unpacked CHM are `getting-the-most-from-xbox-shader-compiler.html`, sections “Shader compiler stages”, “Precompilation and recompilation”, and “Shader Model 6.6”, plus `d3d12_mesh_shader_tier_xs.html`, section “Constants”. The former distinguishes portable intermediate code from Xbox ISA precompilation and documents `WaveSize`. The Gen9 `aco_compute_pso.h` parser identifies the `ACCC` compute part and its metadata. Local smoke inputs from the Scarlett PIX DXC and Gen9 XDxc/ACO validate the native-container distinction. The NB `-noprecompile` smoke preserves DXIL without an Xbox ISA program, and the dual-backend smoke contains an `ACCC` alternative alongside the primary part. The GDKX tools remain offline oracles outside Xorcist’s dependency graph.

The offline runner selects the runtime’s RTX 4080 SUPER shader profile with maximum wave size 32, no RDNA lowering, view index clamping at slot 999,999 and no raw twin heap. It enables native RT lifting and disables the diagnostic forced-miss and no-hit paths. The original guest `DXIL` or `ACCC` part and the first supported VS, PS, CS or MS program follow the [production translator](../../crates/xorcist-shader/src/emit/mod.rs). The container’s program scope follows [shader cache compilation](../../crates/xorcist-gpu/src/shader_cache.rs). This scope matters for the existing default Wave64 route and LDS policy. Windows SDK 10.0.26100 x64 `dxil.dll` validates the emitted container. The runner also records the emitted shader model and PSV wave bounds.

| Guest logical / native stage | Guest wave | Program records | Emitted and DXIL validated | Needs material link | Other outcomes |
| --- | ---: | ---: | ---: | ---: | --- |
| Compute / CS | 32 | 1,597 | 1,590 | 0 | 7 native traversal failures |
| Compute / CS | 64 | 1,166 | 1,150 | 0 | 15 without a Wave32 lowering, 1 native traversal lowering failure |
| Pixel / PS | 32 | 1,123 | 1,123 | 0 | |
| Pixel / PS | 64 | 10,946 | 10,946 | 0 | |
| Vertex / VS | 64 | 2,193 | 2,193 | 0 | |
| Mesh / MS | 64 | 8,765 | 8,694 | 71 | |
| Geometry / GS | 64 | 195 | 0 | 0 | Runtime entry point does not select a runnable GS |
| Vertex / ES | 64 | 195 | 0 | 0 | Companion stages in the same 195 merged containers |
| **Total** | | **26,180** | **25,696** | **71** | **23 primary failures plus 390 merged-stage records** |

This gives 25,790 runtime-primary inputs. The 71 unlinked mesh modules hit the validator’s 32 KiB combined vertex and primitive output limit. They require the actual material pixel stage through [mesh linking](../../crates/xorcist-shader/src/emit/mesh_link.rs) and [PSO creation](../../crates/xorcist-gpu/src/pipeline/host.rs). A surrogate shader was never substituted. The 195 merged containers contribute two records apiece. Their ES stage has an unresolved indirect handover in the static graph.

The first bulk pass called the translator directly and omitted the per-program scope from the normal cache entry point. The audit repeated every input named by the three defaults that read this scope in the baseline. All 46 were present. Applying the runtime scope changed 38 emitted modules or outcomes, including 13 additional Wave64 refusals. The corrected report replaces those 46 rows by exact identity. The unscoped report is retained as historical evidence.

## Ray traversal coverage

BVH32 and BVH64 refer to the hardware image intersection opcodes. They are independent of guest wave width. The counts below are programs containing the instruction, without conflating them with dynamic invocation counts or successful native queries.

| Guest wave | BVH32 programs | BVH64 programs | Emitted and validated | Blocked |
| --- | ---: | ---: | ---: | --- |
| 32 | 40 | 15 | 48 | 6 with required native traversal unrecognised and 1 with unsupported divergent lane-mask data |
| 64 | 0 | 9 | 6 | 2 without a Wave32 route and 1 with a first-lane read under divergent activation |

The Wave64 failure diagnostics show two distinct problems. Wave-wide retries reject a mask exchange under divergent execution in two programs. Their folded forms still fail to translate required traversal, with one form duplicating node tests in a loop that expects one node test. Another program reaches the native callback lowering and rejects a first-lane read where other lanes may be inactive. These results identify where translation stops. They leave the source callback’s lane values, reconvergence, and effects on geometry results to differential and hardware verification.

## Wave64 evidence by stage

The original ISA census covers 23,460 Wave64 program records. These counts describe overlapping static evidence. Lane operations include first-lane reads, lane-indexed reads and writes, and DS permutation. Wave-control markers include explicit EXEC/VCC control, plus mask-dependent branches and SCC values found in SSA. Shared storage covers LDS, GDS or a group barrier. A marker identifies code to examine for dependence between the two 32-lane halves. Proving dependence also requires the possible active lanes, the selected lane or address, and the value’s consumers.

| Logical / native stage | Records | Lane operations | Wave control | Mask used as data | Shared storage or barrier | No selected marker observed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compute / CS | 1,166 | 565 | 950 | 200 | 375 | 169 |
| Geometry / GS | 195 | 0 | 0 | 195 | 195 | 0 |
| Mesh / MS | 8,765 | 8,765 | 8,765 | 8,765 | 8,765 | 0 |
| Pixel / PS | 10,946 | 4,242 | 9,987 | 582 | 0 | 955 |
| Vertex / ES | 195 | 0 | 0 | 195 | 195 | 0 |
| Vertex / VS | 2,193 | 537 | 1,082 | 0 | 0 | 1,029 |

For MS, the Gen9 compiler oracle and the corpus’s ISA/SSA agree on one full-EXEC entry `MeshGroup` read per program. The original decode has 67,555 reachable `v_readfirstlane` sites across MS, including 58,790 other sites. Seventy-three MS programs have additional lane-indexed operations and 17 have fixed reads from the upper half. A fixed upper-half source still leaves its consumers and their active lanes to prove. The ES records have an unresolved indirect handover. The absence of selected markers in CS, PS or VS leaves other dependencies and their reachable control paths unproved. See [Wave64 graphics lowering](PHASE6-GRAPHICS-WAVE64.md) for the isolated MeshGroup proof and its tests.

## Historical RT rankability

An exact join against the preserved frequency and GPU timestamp reports found none of the ten RT compiler blockers. The frequency input contains 92 distinct historical command listings. It counts labelled dispatch and indirect API records, with no count of executed indirect arguments. A missing label is an unobserved sample, so all ten blockers remain unranked by frequency and duration.

The incomplete legacy replay has compute timestamps for other programs. The retained Nsight trace correlates GPU work to queue submissions without an exact shader key, and the RT-requested session has only aggregate timings. Combining those time intervals with unrelated frequency records would give a misleading rank. A comparable capture needs the same measured workload, the guest program identity and emitted host DXIL linked to each active PSO and command, and GPU timestamps keyed to that command. Native RT build and traversal must be distinguishable in that timeline.

## Reproduce the offline gate

The manifests, audit runner, original capsules and result rows stay in the local evidence directory. `rtx-wave32-baseline-scoped.tsv` is the corrected baseline and `offline-summary-scoped.json` contains stage and RayQuery totals. The original unscoped `results.tsv` and `offline-summary.json` are historical.

```powershell
# Set these paths to local evidence and build directories. Supply the audited manifest.
$Runner = Join-Path $Evidence 'offline-runner'
$Manifest = Join-Path $ShaderAudit 'bulk-frozen-manifest.txt'
$IsaRows = Join-Path $ShaderAudit 'bulk-native-programs-fast.tsv'
$Dxil = Join-Path $WindowsSdkBin 'x64/dxil.dll'
$Report = Join-Path $Evidence 'rtx-wave32-scoped-reproduction'

cargo build --offline --locked --release --manifest-path "$Runner/Cargo.toml" --target-dir $BuildOut
node "$Runner/bulk.cjs" "$BuildOut/release/xorcist-compiler-gate.exe" $Dxil $Manifest $Report 12
node "$Runner/summarize.cjs" "$Report/results.tsv" $IsaRows > "$Report/summary.json"
```

Confirm `run.json` lists zero unobserved inputs and the compiler summary has zero unmatched program identities. Use the same validated Windows SDK DLL and baseline checkout when comparing results. The 12-worker historical audit took 240.6 seconds for its bulk pass. The measured CPU translation and validator latencies are offline processing costs.

## Mesh group input change

Revision `035f34b2` was checked independently against all 8,765 mesh programs from the scoped baseline. Every result joined to the same original container and ISA. All 8,765 emitted modules changed and became smaller, from 198,371,705 to 198,277,925 bytes across the corpus. Both revisions pass standalone DXIL validation for 8,694 modules and require the material link for the same 71. No result changed category. The per-program comparison is in the local `mesh-035f34b2` evidence directory. See [Wave64 graphics lowering](PHASE6-GRAPHICS-WAVE64.md) for the group-input contract and targeted tests. Module sizes do not establish an execution-time improvement.

## Recorded Mesh and Pixel material pairs

For 50 of the 71 oversized Mesh templates, the preserved pipeline book identifies the original material Pixel companion by content hash. There are 241 matching saved pipeline keys with an ordered Mesh and Pixel stage, giving 85 distinct material pairs and 69 distinct Pixel companions. The runner verified every input against its full recorded content hash. It used the linked Pixel output from the production `link_pixel` path as the input to `link_mesh`, with the normal per-program scope, the unmasked base-pipeline variant and revision `035f34b2`. Both emitted modules passed the Windows DXIL validator for all 85 pairs, with zero link or validation errors. The evidence is in `mesh-material-links-035f34b2/recorded-pairs.tsv` and `results.tsv`. [Pipeline book format](../../crates/xorcist-gpu/src/pipeline/known.rs) · [Production linker context](../../crates/xorcist-gpu/src/shader_cache.rs) · [Mesh PSO path](../../crates/xorcist-gpu/src/pipeline/host.rs)

The other 21 templates remain without a matching recorded material pair in the available books. The 85 paired results apply to the observed base stage combinations.

## Windows PSO creation on RTX 4080 SUPER

The pipeline book preserved graphics state for all 241 matched keys. One exact recorded state per distinct material pair was staged in an isolated cache with its original shader inputs. The standard `xorcist warm --these` path created 85 of 85 host mesh PSOs on the physical RTX 4080 SUPER with the D3D12 debug layer and confirmed Wave32. The set contained single-sample, unmasked base pipelines. The verifier compared individual creation results and expected mesh-pipeline records, checked the input book hashes, and found no signature-link fallback or PSO refusal. The initial checker misclassified the informational message about an empty pipeline library. The corrected matcher accepted the repeated run, which also reported 85 of 85 creates. The runtime and inputs were identical between those runs. [Driver gate summary](../../../xorcist-data/evidence/runs/phase6-p04-compiler-gate/mesh-windows-pso/warm-20261204T155350357Z/summary.json)

The other 156 recorded graphics-state variants, masked per-draw variants and GPU draw outputs remain separate checks. The archived render-state and shader input books stay outside Git.

## Relationship to launcher settings

The offline profile clears inherited shader flags and evaluates the unmasked primary program. Standard `xorcist play` defaults enable `XORCIST_NAN_SCRUB` and `XORCIST_EARLY_DEPTH` and disable `XORCIST_SAMPLED_MARKS`. The NVIDIA PowerShell launcher defaults sampled marks on if no override is given. Pixel sample masks can select another shader variant. Both launchers default `XORCIST_BVH_MISS` on and set nonempty `XORCIST_LEAVE_OUT`. The future full diagnostic run needs effective `XORCIST_HW_RT=1`, `XORCIST_HW_RT_LIFT=1`, `XORCIST_BVH_MISS=0`, `XORCIST_BVH_NO_HIT=0`, `XORCIST_GPU_OWNED=0`, `XORCIST_LAZY_BACK=0`, empty `XORCIST_LEAVE_OUT`, and no pipeline exclusions, DLSS or frame generation. The Ultra preset applies after ordinary overrides and can reintroduce workload exclusions. Record the final shader settings and variant keys to check parity with the offline report. [Launcher settings](../../apps/xorcist/src/play.rs) · [NVIDIA launcher](../../scripts/play-nvidia.ps1) · [Hardware RT selection](../../crates/xorcist-gpu/src/hwrt.rs) · [Skip controls](../../crates/xorcist-gpu/src/pipeline/make.rs)

The gate covers translation, emitted DXIL validation, the recorded material pairs above and static tracking of native RT lifts. It leaves complete pipeline creation, GPU resource contents, hardware execution, and the integrated Capture/Replay contracts to their respective checks.
