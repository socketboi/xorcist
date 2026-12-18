# AMD Stage 11 mapped publication on Radeon 780M

The unchanged fixture assertions were checked with the Stage 10 colour overlay extended to the sampled D32 representation. That representation is a non-DSV `R32_TYPELESS` resource with an `R32_FLOAT` SRV. Its compatible `R32_UINT` UAV stores the exact scratch bits. The capability check requires typed UAV store. The existing DSV, depth twin, queues, remap, producer and physical ledger retain their responsibilities. The optional indirect mode builds Dispatch arguments on the GPU. Neither mode changes unrelated predication.

| NVIDIA revision and mode | Selected acceptance | Original nine failures |
|---|---:|---:|
| `b9595e6a`, original | 12 PASS, 9 FAIL | 0 PASS |
| `b9595e6a`, guarded / indirect | 21 PASS each | 9 PASS each |
| `840485aa`, original | 13 PASS, 9 FAIL | 0 PASS |
| `840485aa`, guarded / indirect | 22 PASS each | 9 PASS each |
| `0dc14425`, original | 14 PASS, 9 FAIL | 0 PASS |
| `0dc14425`, guarded | 23 PASS | 9 PASS |
| `0dc14425`, indirect first matrix | 22 PASS, 1 FAIL | 8 PASS |
| `0dc14425`, indirect repeated matrix | 23 PASS | 9 PASS |

The indirect failure on `0dc14425` was in `texture-copy-alias` at iteration **1**. The first sampled bytes belonged to the previous image. That differs from the original iteration-4 failure after the writer's update. Twelve isolated repeats passed in each mode with alternating order. A second full indirect matrix also passed. The isolated first failure remains unresolved and prevents unconditional acceptance of indirect publication on that revision.

The matrix includes scoped mip and array uploads, descriptor backing switches and Release behind a waiting Compute queue, repeated Execute and BatchX, physical aliases, Depth/Stencil Twin generations, native Direct/Compute/Copy replay and a poison word in cached detile scratch. The mapped D32 fixtures compare all physical bytes, including padding and untouched slices. Both new mapped D32S8 fixtures passed on `0dc14425`. The two-plane UAV test checked 1,835,008 physical bytes and independent Compute progress while Direct was parked. The RTX results and a separate mapped RTV contract were unavailable.

## First divergent bytes

Separate baseline captures on `b9595e6a` (RGBA incompatible-layout capture from Stage 10 on `6ebcc5b5`) cover all nine failures. Every reader-input range checked matched its CPU tiled oracle at the time of capture. In the five D32 cases the writer input, retile output and all bytes in the captured CPU alias also matched. The capture after the consumer does not establish visibility at an earlier shader instruction.

| Base failure at iteration 4 | First operation with a wrong result | First byte / total differing |
|---|---|---:|
| Array-slice volatile SRV | Detile Dispatch output | 0 / 1,024 |
| Switched volatile backing SRV | Detile Dispatch output | 0 / 1,024 |
| Incompatible-layout partial colour alias | Detile Dispatch output | 2,128 / 160 |
| Reused detile scratch | Detile Dispatch output, poison survives | 0 / 1,024 |
| Mapped D32 partial clear | Detile Dispatch output | 10,258 / 69 |
| Mapped D32 full clear | Detile Dispatch output | 2 / 5,946 |
| Mapped D32 draw, Close | Detile Dispatch output | 10,258 / 69 |
| Mapped D32 draw, transition | Detile Dispatch output | 10,258 / 69 |
| Mapped D32 Compute UAV | Detile Dispatch output | 10,258 / 93 |

For the poison fixture the first scratch word contained 0xffffffff while the texture still contained old data, evidence that the texture copy also did not publish the current scratch. The split controls on `0dc14425` reproduced every D32 failure with native predication retained at Dispatch only and again at CopyTextureRegion only. Removing native predication at both sites made the original cases pass on the guarded path. These byte and control results implicate mutable predication replay for the original failures. They do not determine the responsible layer or explain the new indirect-only observation.

The full backing check uses the repository CPU tiling oracle. The authorised external Gen9 XG D32 binary fixtures were not available on this rig.

## Reproduction

The [mapped publication overlay](amd-stage11-mapped-publication.patch.txt) applies in a detached worktree at `0dc14425`. The [byte capture overlay](amd-stage11-reader-capture.patch.txt) applies to a separate worktree at `b9595e6a`. Use the same environment and build commands as the [Stage 10 repro](amd-stage10-remap.md#reproduction-on-a-detached-worktree). The Stage 10 document lists the guarded, indirect and split-predication switches. For D32 use `compare-remap.py --native-order`. The small colour captures also include the GPU job layout so that each mip's padded row pitch can be stripped. Set `XORCIST_TEST_DETILE_PROBE=1` for the scratch poison test.

The external evidence root is `D:/xorcist-stage11-20261204`. The `final-*` reports preserve the selected upstream cases, `trace-*` directories contain boundary readbacks, and `repeat-summary.tsv` and `split-d32-results.txt` record the follow-up controls. No production runtime changes were committed in `dev/amd`.
