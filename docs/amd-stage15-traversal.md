# AMD Stage 15 — paired Gen9 traversal

## Original LongStack control

The original Xbox `xdxc.exe` container, geometry and rays from Stage 14 were reused for Native Wave64 and the two strict Paired Wave32 modes. The runner now accepts an adapter substring and selects baseline or selective lowering explicitly. The paired compiler still requires proof of a common loop schedule before emitting a shader. It reports the guest branch, successors and reduction needed by an unproved exit under `XORCIST_WAVE_WHY`.

Native software LongStack matched all 64 CPU oracle rows and recorded zero guest page faults in each of `leaf`, `offline`, `box32`, `box16` and `instances` on Radeon 780M. A separate native multilevel test rebuilt the BVH with GDKX 261000 tooling, matched 64 result rows and passed the independent check of 405 node operations. These two comparisons cover per-ray results and traced node operations. They do not measure cross-half execution on Gen9.

For the original LongStack Wave64 fixture, byte offsets start at `4 * lane` and each push or pop moves by 256 bytes. The SDK limits a push to the 8 KiB stack and prevents a pop from reading a negative offset. The resulting dword indices are `lane + 64 * depth` for depths 0 through 31, so valid stack addresses are lane-private. The upper halfword of the pointer tracks the saved TLAS boundary independently of that address. This explains why preserving guest lane indices is necessary even when stack storage itself requires no cross-half exchange. Loop termination still observes the whole logical wave.

Baseline and selective Paired Wave32 both refused the original LongStack at `B28`, a `s_cbranch_scc0` at ISA offset `0x694` with successors `B43` and `B29` in the loop headed by `B2` with latch `B1`. The preceding `s_andn2_b64` clears the current EXEC lanes from the remaining mask. The branch takes the exit when the updated mask is empty across the logical wave. A local experiment widened every wave-mask branch, including back edges, when a reachability check classified every guest block as all-lane. It produced DXIL with 64 threads, WaveSize 32 and 59 group barriers. Radeon reported device removal on `leaf` before readback. The experiment is excluded from the compiler. A safe transform still needs a proof that every thread visits every dynamic group barrier in the same order. The exact cause of the device loss is unresolved.

The original paired traversal, intermediate paired EXEC and stack values, complex callbacks, and exact-versus-hybrid A/B remain open. The source and ISA observations on ShortStack Wave64 from Stage 14 already show overlap between the initial lane offset and the push counter in the tested GDKX configuration. Its direct hardware semantics remain unverified. The exact-edge discrepancy from Stage 14 has no Gen9 GPU oracle. [Stage 14 evidence and limits](amd-stage14-gen9.md)

## Independent reproduction

Run the same fixture on Radeon with the default adapter, or set `$adapter` to the RTX adapter substring. The native control specifically requires hardware Wave64. The paired invocations accept Wave32 hardware and currently end with an explicit compiler refusal. The desktop Gen9 builder and the original CPU headers are local build dependencies. The script adds `261000/xbox/bin/devpctools/gen9` to the process `PATH` when using the desktop toolchain. Generated BVHs, Xbox containers, listings, readbacks and logs stay outside the checkout. [Builder and differential harness](../scripts/dxr-probe/run-gen9.ps1)

```powershell
$stage = 'D:/Projects/xorcist-data/xorcist-stage15-20261204'
$adapter = 'GeForce RTX'
& scripts/dxr-probe/run-gen9.ps1 -ReportDirectory "$stage/rtx-baseline" -Adapter $adapter -Variant long -Paired
& scripts/dxr-probe/run-gen9.ps1 -ReportDirectory "$stage/rtx-selective" -Adapter $adapter -Variant long -Paired -Selective
& scripts/dxr-probe/run-gen9.ps1 -ReportDirectory "$stage/rtx-paired-nodes" -Adapter $adapter -Variant long -Paired -Scene multilevel -NodeTrace
```

The Radeon evidence is under the stage directory in `long-native.log`, `native-nodes`, `long-paired-baseline.log`, `long-paired-selective.log` and the rejected experiment's `paired-first.log` and `paired-first.ll`. The `-NodeTrace` run uses the same strict lane and node assertions in either paired mode when one becomes executable. The existing nested-EXEC fixture ran successfully on Radeon in three modes, but it does not exercise the original LongStack. Its results are in `ignored-wave-cfg.log`. There is no paired or hybrid performance comparison for the original traversal.
