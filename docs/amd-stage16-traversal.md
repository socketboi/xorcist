# AMD Stage 16 — divergent LongStack loop reconstruction

## Control and memory contracts

The original LongStack `B28` ends in `s_cbranch_scc0` at `0x694`. Entry initializes the remaining mask from parent EXEC. The loop-carried PHI merges it with the result of removing the retired lanes at `0x690`. The fallthrough restores the intersection of saved EXEC and the remaining mask. The loop exits at `0x9b8` only when the full remaining mask is empty. The retiring half can have no further guest work while it still has to execute the same sequence of host synchronization instructions as the other half. Static reconvergence at the end of the loop gives no guarantee about synchronization within each iteration.

The strict experimental `wave_cfg` entry retains the existing proof for the old schedule. If that path rejects cyclic mask control, the alternative keeps the guest mask branches collective and leaves individual instructions under their reconstructed EXEC guards. In a 64-thread group, the new branch vote initializes a group-shared word from one physical thread and reduces the per-lane contributions with LDS atomic OR. Group barriers order initialization, publication and consumption. Logical Wave64 decisions therefore use the entire group. Existing half exchanges use atomic writes and ordered volatile reads under this schedule. Every lane remains present across epochs, including after its guest work retires.

The final DXIL control graph has a separate check. All lanes must reach the same next synchronization point after any lane-dependent branch. A local path that can return early, meet another synchronization point or remain in a cycle is rejected. Counter PHIs are certified only for the generated counters on this common guest control flow. A value from a locally divergent PHI is generally unproved. The experimental entry refuses a group containing several logical Wave64s. Separately, the synthetic group-epoch CPU model under the artifacts directory tested 1,000 cases each for one, two and four logical waves. It is an architecture probe for multiple waves and nested retries. [Group-control checker](../crates/xorcist-shader/src/emit/bitcode/group.rs)

The minimal GFX10 fixture reproduces the separate `s_andn2_b64` exit and latch. Lanes 0–31 perform one guest vector iteration and lanes 32–63 perform two. The scalar counts both guest epochs in all lanes. Native Wave64 and both Paired Wave32 variants matched every value on Radeon 780M. The control-graph unit test also exercises an early return and a local cycle. [Synthetic ISA fixture](../crates/xorcist-shader/src/emit/wave64_tests.rs)

## Device removal A/B

The archived Stage 15 DXIL had 59 group barriers. Of the 17 branches whose arms can reach different first barriers, 15 use LDS votes and two use loop counters. The audit found overlapping ordinary stores from lanes of the same half. Stage 15 saved no DRED output, so its original removal has no attributable GPU address.

The Stage 16 bounded LongStack `leaf` run reproduced removal with `0x887a0006`. DRED returned page-fault VA `0x20107c000` and no breadcrumbs for the submitted list. The shader clamps directory lookups to the full runtime range of 2,097,152 two-dword entries. The old fixture bound a raw root SRV containing only 514 entries, without a descriptor range that bounds a root read. Replacing the backing with the full zero-initialized directory changed the bounded run to **64/64** with zero guest page faults. The failing and successful bounded runs used byte-identical DXIL. The comparison establishes the fixture's directory size as causal in this reproduction. It does not identify the faulting shader instruction or retroactively classify the Stage 15 removal. The normal acceptance runs use the existing unmodified loop limit. [DRED harness](../crates/xorcist-shader/src/emit/host.rs)

## Original ISA acceptance on Radeon 780M

Both Paired Wave32 variants passed all 64 rays in `leaf`, `offline`, `box32`, `box16` and `instances` against the GDKX CPU oracle. The multilevel fixture checked all 405 node operations against the independent analytic trace and all 64 final rows against the CPU oracle. It recorded zero guest page faults. Baseline and selective produced byte-identical DXIL for the original LongStack. Native Wave64 also matched the candidate masks, stack pointers and terminal pointers in the callback trace.

The combined callback fixture uses original LongStack, two descriptor resources selected by per-lane indices, ballot, `readfirstlane` and returned LDS `AtomicAdd`. The original listing has a compare and retry back edge around descriptor load and fetch. All three hardware modes checked 105 callback events in two cohorts of 56 and 49 lanes. Every EXEC mask included its lane, every returned first lane matched the mask, every descriptor value matched its index, and the returned atomics formed an exact permutation within each cohort. The deterministic trace fields were byte-identical across all three modes. Their SHA-256 with only returned atomic order words zeroed was `74e7cd3fc75aa693b4e447ff6cc3bf9ac1fd577e8ab957e9ea9d7e06b31f1d6f`.

The SDK's LongStack uses one LDS stack array per group and `TraceRayInline` overwrites thread-local query state shared by query objects. The nested fixture snapshots the live outer stack slots and the SDK context, runs a second original LongStack for the ray at oracle lane 4, then restores the outer context and stack. Native Wave64 passed the inner candidate count, committed primitive and T checks, plus all 64 outer result rows. It exercised 49 callbacks with live outer stack entries.

The nested Paired Wave32 DXIL passed the control proof and DXIL validation. On Radeon 780M the submission failed with `0x887a0006` and DRED reported VA `0x100140000`, outside the tracked dispatch buffer ranges. Disabling DXIL optimizations and setting a diagnostic loop limit of 32 reproduced the fault at the same VA. Moving the live stack snapshot to a UAV lowered the paired shader's declared LDS from 17,140 to 8,948 bytes. That variant passed on Native Wave64 and reproduced the same Paired Wave32 fault. DRED could not identify a faulting instruction. This remains a separate hardware execution blocker for nested pairing. The artifact directories `nested-native`, `nested-baseline`, `nested-unoptimised` and `nested-uav-*` contain the DXIL and evidence.

The tested ShortStack Wave64 configuration still aliases lane offsets with the packed stack counter from lane 32 onward. The SDK's accepted compile-time wave size by itself does not establish a safe configuration. The CPU oracle verifies traversal results per ray. Physical callback behavior is verified here on Radeon and remains unmeasured on a Gen9 console GPU.

```powershell
$stage = 'D:/Projects/xorcist-data/xorcist-stage16-20261204'
& scripts/dxr-probe/run-gen9.ps1 -ReportDirectory "$stage/repeat-paired" -Variant long -Paired
& scripts/dxr-probe/run-gen9.ps1 -ReportDirectory "$stage/repeat-nodes" -Variant long -Scene multilevel -NodeTrace -Paired
& scripts/dxr-probe/run-gen9.ps1 -ReportDirectory "$stage/repeat-callback" -Variant long -Scene multilevel `
    -CallbackTrace -WaterfallTrace -Paired -Selective
& scripts/dxr-probe/run-gen9.ps1 -ReportDirectory "$stage/repeat-nested-native" -Variant long -Scene multilevel `
    -CallbackTrace -WaterfallTrace -NestedTrace
& scripts/dxr-probe/run-gen9.ps1 -ReportDirectory "$stage/repeat-nested-dxil" -Variant long -Scene multilevel `
    -CallbackTrace -WaterfallTrace -NestedTrace -Paired -DxilOnly
```

For RTX select `-Adapter 'GeForce RTX'`. The local GDKX toolchain generates the synthetic original ISA and the original CPU reference from the same resident BVHs. All generated SDK artifacts and raw outputs remain in the stage directory, including `original-bounded`, `original-full-directory`, `original-baseline`, `original-selective`, `nodes-*`, `waterfall-*` and `audit-stage15-dxil.*`. [Gen9 builder](../scripts/dxr-probe/run-gen9.ps1) · [CommittedRayT fixture](amd-stage13-committed-t.md)

## Regression

The full Radeon `xorcist-shader` suite passed 563 tests with 17 ignored. Six ignored tests were re-run successfully for GPU divide, the nested EXEC CFG, half-LDS batching, Wave32 pixel tiling, the synthetic water tile generator and strict joins. The remaining ignored tests include five requiring title-derived data, four benchmarks or cost reports, one external inspection input and one obsolete F64 flush-to-zero expectation. Four isolated folded-barrier processes passed on hardware. The previously intermittent hang remains under observation. Strict Clippy passed for `xorcist-shader`. Workspace Clippy reproduced 24 existing `xorcist-gpu` library diagnostics and 38 test-build diagnostics.
