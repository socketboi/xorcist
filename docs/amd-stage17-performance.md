# AMD Stage 17 — Paired Wave32 timing and resource use

## Radeon 780M measurements

The recorded Stage 17 experiments use the original GDKX 261000 LongStack on the synthetic `leaf` BVH, Radeon 780M `gfx1103`, and `XORCIST_GPU_OWNED=0`. Each process timestamps 40 dispatches and checks the 64 result rows against the CPU oracle. The table pools the raw timestamps by route and uses nearest-rank percentiles. The guarded experiment alternates ordinary and two-leader paired processes and brackets them with native processes. The artifact directory is `D:/Projects/xorcist-data/xorcist-stage17-20261204/perf`.

| Route | Dispatches | p50 µs | p95 µs | p99 µs |
|---|---:|---:|---:|---:|
| Native Wave64 | 80 | 20.84 | 21.16 | 21.80 |
| Paired Wave32, group atomic vote | 160 | 42.08 | 43.00 | 43.20 |
| Paired Wave32, guarded two-leader vote | 160 | 44.16 | 44.84 | 45.20 |

The guarded two-leader route verifies at group entry that it has two complete physical Wave32s. It then uses a physical-wave vote and one LDS publication per wave. Two group barriers order publication and retire reads before reuse of the vote slots. The fallback runs the group atomic vote for other wave packing. Each route matched the ordinary five scenes and the multilevel node trace, and the synthetic remaining-mask loop matched Native Wave64 in both paired modes. The guarded route's higher latency on `leaf` leaves no basis to enable it by default. The earlier unguarded experiment recorded 39.48 µs p50 versus its 45.40 µs atomic baseline. Its packing assumption prevented general use. [Stage 16 results](amd-stage16-dxr.md) · [Vote lowering](../crates/xorcist-shader/src/emit/lower.rs)

The separately instrumented vote-count experiment compared the original atomic route with the earlier two-leader route. The counters record dynamic group operations in one dispatch. All rows matched the CPU oracle with zero guest page faults. The SDK's separate iteration instrumentation recorded three `leaf` iterations in every lane with the guarded two-leader route.

| Scene | Group votes in each route | Group barriers, atomic / two leaders | Other half exchanges in each route |
|---|---:|---:|---:|
| leaf, offline | 41 | 124 / 84 | 0 |
| box32, box16 | 75 | 229 / 155 | 0 |
| instances | 65 | 198 / 134 | 0 |

Zero other half exchanges means that the separately counted half-exchange helper did not run. The group votes themselves still communicate across the host waves. Each original vote emits an LDS initialization, a contended OR and a read. The two-leader fast arm emits two independent LDS stores for the group and two LDS reads per thread at the IR level. These are source traffic counts. AMD machine instructions can coalesce or scalarize accesses, so byte traffic and occupancy require runtime profiling.

## RGA 2.15

RGA compiled the emitted DXIL with its root signature for `gfx1103` and saved ISA, control-flow graphs, live registers, CSV statistics and PAL ELF objects in `rga-results`. `--offline` was used for all rows, with an additional live AMD driver compilation for both nested paired binaries. In those two live builds the CSV resource counts and instruction totals agreed with the respective offline builds. PAL gives a 64-thread group and physical Wave32 for both live objects. The current Radeon driver reports Windows driver version `32.0.32029.2010`.

| Shader | SGPR | VGPR | LDS bytes | Scratch bytes | Static ISA barriers | Static LDS read / write / OR sites |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary Native Wave64 | 60 | 97 | 8,192 | 0 | 0 | 1 / 3 / 0 |
| Ordinary Paired Wave32 | 40 | 122 | 8,704 | 0 | 59 | 28 / 31 / 27 |
| Ordinary guarded two-leader Paired Wave32 | 41 | 124 | 8,704 | 0 | | |
| Nested Native Wave64 | 80 | 210 | 16,896 | 0 | 0 | 4 / 9 / 0 |
| Nested Paired Wave32 | 63 | 256 | 17,408 | 5,520 | 122 | 59 / 65 / 52 |
| Nested Paired Wave32 with address audit | 64 | 256 | 17,408 | 5,536 | 122 | 59 / 65 / 52 |

The nested paired ISA contains 1,108 static scratch load/store sites and the audit build contains 1,116. Scratch allocation and static instructions establish register and memory pressure in these builds. Their contribution to runtime and the faulting instruction require separate evidence. AMD lists Radeon 780M as RDNA 3 `gfx1103`. RGD's Ryzen GPU list begins at RDNA 3.5. RGP lists RDNA APUs and D3D12 as supported. This checkout's local artifacts contain RGA analyses and D3D12 timestamps. There is no RGP occupancy, instruction latency, or LDS hardware-counter capture in the archive. [AMD GPU architecture](https://rocmdocs.amd.com/en/docs-7.2.4/reference/gpu-arch-specs.html) · [RGA](https://gpuopen.com/rga/) · [RGD requirements](https://gpuopen.com/radeon-gpu-detective/#requirements) · [RGP requirements](https://gpuopen.com/rgp/#requirements)

## Conditions for independent halves

The branch vote carries a logical Wave64 dependence even when the underlying buffers are lane-private. Eliminating it requires equality of each half's observable behaviour with the full-mask decision. A conservative static proof can accept a region when its control predicates are uniform across the group for the same dynamic iteration, or when each half can finish independently because every skipped iteration has zero effects in that half. The latter case also needs a proof for scalar loop-carried values and exit PHIs, restoration of parent EXEC, absence of cross-half collectives or values selected by full-wave first-lane, and disjoint or read-only memory on both sides. A full-group synchronization point after either half loops independently requires both halves to reach that point once per parent invocation. The original LongStack uses full-wave remaining masks plus scalar and callback state. The evidence here supports retaining its common schedule. [LLVM convergence and temporal divergence](https://llvm.org/docs/ConvergenceAndUniformity.html) · [LLVM convergent operations](https://llvm.org/docs/ConvergentOperations.html)

## Original Nested LongStack after the fixture fixes

The original Gen9 Nested LongStack on the synthetic `multilevel` scene was rerun on Radeon 780M with GPU-based validation, address audit and DRED enabled. All three routes used the same Xbox binary as the archived experiment. Native Wave64 matched all 64 CPU oracle rows, reported zero page faults and produced 105 callback events. Its two outer callback EXEC masks were `ffffffff00ffffff` (56 lanes) and `fbfbfbfb00fbfbfb` (49 lanes). The inner query reported two candidates, committed primitive 38 and returned `T=4` in every callback.

Paired Baseline and Paired Selective emitted byte-identical DXIL. Both dispatches returned `DXGI_ERROR_DEVICE_HUNG` before readback, with DRED reporting VA `0x100390000` outside the fixture's recorded buffer ranges. DRED did not identify an instruction in the submitted dispatch, and the failed dispatches produced no address-audit record to inspect.

Separate checkpoint shaders ran with GPU-based validation and address audit disabled. In the first outer loop iteration, the observed callback EXEC, stack pointers, primitive, first lane, resource word and nested results agreed through the return into the outer loop. Each route returned the same set of atomic tickets. Direct LDS snapshots at save, nested traversal and restore checkpoints showed `0x20` in the saved outer stack for all 49 lanes with a live outer entry. The traversal stack also held `0x20` in those slots after saving and restoring, and in all 56 callback lanes after the inner traversal. The comparisons used initialized slots.

On the second outer iteration, all three routes reached the checkpoint immediately before the callback waterfall's `buffer_load_dword` at guest offset `0x0810`. All 49 published second-callback records agreed in EXEC, outer stack pointer, primitive and first lane, and the atomic tickets each formed the same set. Native also reached the next checkpoint immediately before `s_andn2_wrexec_b64` at `0x0818`, while both Paired routes hung before that checkpoint. The two offsets bracket the first reproduced loss of progress in the second callback, before the next nested traversal starts. The checkpoints identify a guest instruction interval. The corresponding faulting host instruction remains unknown.

The source for the three normal runs is `scripts/dxr-probe/run-gen9.ps1 -Variant long -Scene multilevel -CallbackTrace -WaterfallTrace -NestedTrace`. Use a separate report directory for each run, adding `-Paired` for Baseline and `-Paired -Selective` for Selective. Set `XORCIST_D3D12_GPU_VALIDATION=1`, `XORCIST_GEN9_ADDRESS_AUDIT=1` and `XORCIST_D3D12_DRED=1` in the process environment. The local reports and diagnostic snapshots are outside Git at `D:/Projects/xorcist-data/xorcist-stage17-nested-recheck-20261204-185135`.

## Nested LongStack follow-up

The callback waterfall lowers to a per-lane descriptor selection. On the common Paired Wave32 schedule an inactive lane can still hold offset zero or a previous callback's offset. Guarding only the destination leaves the host free to create a handle and load from that offset. The lowerer now guards the handle and raw load with EXEC, then merges the fetched dword with the old VGPR on the two incoming edges. The guard and the raw load result both die before the join. The strict software path also removes the proved single-block retry. The descriptor proof is rechecked after widening, and a live scalar result prevents retry removal.

The synthetic compute regression places a UAV at slot zero and two SRVs at offsets 32 and 64. Its two callbacks use 49 and 17 lanes. It checks the per-lane descriptor selection, preservation of a nonzero old destination and both EXEC restores. With retry projection retained and only the load guard reverted, GPU-based validation reported an SRV access to UAV slot zero in Paired Baseline. The guarded version passed in all three modes. The separate nested remaining-mask shader checks the restored parent EXEC, scalar loop counts and exactly-once atomics as the two Wave32 halves retire at different iterations. The emitted group schedule requires each lane-local load branch to reach the same next common block, without a local cycle or an intervening collective. Remaining-mask votes still use the full group. [Synthetic ISA](../crates/xorcist-shader/src/emit/wave64_tests.rs) · [Group schedule proof](../crates/xorcist-shader/src/emit/bitcode/group.rs)

RGA 2.15 analysed the audited Nested LongStack DXIL on `gfx1103`. The updated paired shader produced the same resource counts and instruction totals in offline and live driver compilation. Peak liveness here counts registers live at an ISA instruction. Scratch sites are static load/store instructions.

| Route | SGPR used / peak live | VGPR used / peak live | LDS bytes | Scratch bytes | Scratch sites | Group barriers |
|---|---:|---:|---:|---:|---:|---:|
| Stage 17 paired, address audit | 64 / 60 | 256 / 255 | 17,408 | 5,536 | 1,116 | 122 |
| Paired, guarded load and retry projection | 64 / 60 | 256 / 255 | 17,408 | 5,536 | 1,077 | 120 |
| Native Wave64, same audit | 84 / 83 | 212 / 204 | 16,896 | 0 | 0 | 0 |

The paired peak still reaches 255 live VGPRs, including around scratch reloads and the audit atomics. Shortening the waterfall's live ranges reduced static scratch instructions while leaving the peak and scratch allocation unchanged. These measurements do not identify the faulting host instruction from the Stage 17 run.

On Radeon 780M with GPU-based validation, DRED and address audit enabled, the original Gen9 Nested LongStack completed in Native Wave64 and in both paired modes. All 64 final traversal rows and the fault buffers were byte-identical across the three runs. All 105 callback records agreed in their deterministic fields, including outer EXEC and stack pointers, waterfall values, and the inner hit and distance. Each route exercised 49 live outer stacks. Atomic tickets formed the required permutation in each callback cohort. Ticket values can move between lanes as the halves arbitrate and were the only differing bytes in the captured readbacks. The five ordinary LongStack scenes and the non-nested waterfall also passed on Radeon.

To repeat the nested comparison, run the three `-NestedTrace` variants above using fresh report directories. Compare the first 4,096 bytes of each `long-multilevel.readback` and the complete fault buffers. Each remaining callback row has 39 dwords. Its first dword counts events and each nine-dword event begins at row dword `3 + 9 * ordinal`. The sixth dword of an event is its atomic ticket. Validate the ticket permutations before comparing the other fields. The final reports and RGA CFGs and liveness listings are outside Git under `D:/Projects/xorcist-data/xorcist-stage18-nested-verify/final`.

```powershell
$env:XORCIST_ADAPTER = 'Radeon 780M'
$env:XORCIST_REQUIRE_HW_GPU = '1'
$env:XORCIST_D3D12_GPU_VALIDATION = '1'
cargo test --locked -p xorcist-shader --lib paired_callback_waterfall_leaves_inactive_descriptors_untouched -- --nocapture
```

## Reproduction

```powershell
$stage = 'D:/Projects/xorcist-data/xorcist-stage17-20261204'
& scripts/dxr-probe/run-gen9.ps1 -ReportDirectory "$stage/repeat-native" -Variant long -Scene leaf -Samples 40
& scripts/dxr-probe/run-gen9.ps1 -ReportDirectory "$stage/repeat-paired" -Variant long -Scene leaf -Samples 40 -Paired
& scripts/dxr-probe/run-gen9.ps1 -ReportDirectory "$stage/repeat-iterations" -Variant long -Scene leaf -Iterations -Paired
```

The archived `perf/guarded-bench.ps1` records the timing process order and the switch for the experimental route. `long-leaf.times` records nanoseconds while `long-leaf.readback` and `long-leaf.faults` cover the validation. The separate `perf/counter-experiment.patch` and `perf/counter-{atomic,leaders}` contain the diagnostic instrumentation and results. The archived `rga-analyze.ps1` records the exact RGA CLI invocation.

For the standalone DXR boundary comparison, generate the CPU oracle with `run-gen9.ps1` as above and build the probe with `scripts/dxr-probe/build.ps1 -OutputDirectory <probe-directory>`. Copy the generated `leaf-bounds.oracle` beside `Gen9Leaf.dxil` and run `dxr-probe.exe gen9-leaf-bounds Gen9Leaf.dxil <adapter>`. The ordinary `gen9-leaf` mode uses `leaf.oracle`.

## Ignored regression inventory

The `xorcist-shader` harness has 17 ignored entries. The standalone synthetic hardware coverage is `div_fixup_corner_program_executes_on_gpu`, `experimental_cfg_lowers_nested_exec_from_guest_isa`, `one_half_lds_batch_preserves_gpu_output`, `tile_pixels_match_the_console_wave` and `water_tiles_split_puts_each_tile_in_one_list`. The synthetic strict-join case is `a_missing_value_stays_missing_through_two_live_joins` with `XORCIST_STRICT_JOINS=1`. All six passed in the Stage 16 logs. The folded-barrier regression is a normal test named `a_barrier_inside_a_branch_on_exec_still_waits_for_the_group`. It checks 20 dispatches per process.

The four measurements are `bench_dxil_opt_hw_gpu`, `bench_write`, `benchmark_native_wave64_against_paired_wave32` and `cost_report`. Five tests require title-derived files and are outside the synthetic run: `translate_hot_programs`, `free_guards_are_exact`, `one_half_lds_runs_hold`, `pair_first_takes_the_shadow_programs` and `the_local_shader_cache_lifts_its_ray_queries`. `probe` needs a separately supplied inspection folder. `v_cvt_f32_f64_rounds_to_nearest_even` expects flush-to-zero while the active regression verifies IEEE conversion. [Stage 16 regression](amd-stage16-traversal.md#regression)
