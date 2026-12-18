# AMD Stage 16 — native DXR and software leaf differential

The native Windows DXR probe uses the same triangle, instance ID and 64 rays as the authored Gen9 `leaf` BVH. Both routes expose the 16 result words used in the original oracle. The native fixture maps the single DXR primitive index to the authored Gen9 primitive base. The native timing option first requires full bitwise equivalence.

| Route | Exact rows against the original GDKX CPU oracle | First difference |
|---|---:|---|
| Software Native Wave64 and Paired Wave32 on Radeon 780M | 64/64 | None |
| Native DXR on Radeon 780M | 52/64 | 12 committed T words at nonzero TMin |
| Native DXR on WARP | 61/64 | Three hits exactly at TMax, which the oracle rejects |

On Radeon the candidate T remains 4 in every mismatching row. A single `CommittedRayT` call after traversal returns 4.5 at TMin 0.5 and 6 at TMin 2. Those rows agree in every other result word. WARP returns T=4 on those otherwise identical rays and reports a candidate and committed hit on lanes 2, 10 and 18 at TMax=4. The independent probe supplies a single known triangle, so the discrepancies do not involve choosing an order among several candidates. There is no native DXR performance comparison for this workload until its result is equivalent. No Hybrid RT equivalence is established.

For verified software execution of the same `leaf` scene, GPU p50/p95/p99 in 32 dispatches were **20.88 / 21.12 / 21.48 µs** in Native Wave64 and **42.04 / 42.56 / 42.68 µs** in Paired Wave32. Both modes repeated the exact result for every timestamped dispatch. Native DXIL declares 8,192 bytes of LDS with zero group barriers. The paired DXIL declares 8,312 bytes with 59 static group barriers. Baseline and selective have identical DXIL. `timing-native` and `timing-paired` hold the raw nanoseconds and readbacks. Hardware register usage, spills and occupancy were unavailable.

```powershell
$stage = 'D:/Projects/xorcist-data/xorcist-stage16-20261204'
$out = "$stage/native-dxr"
& scripts/dxr-probe/build.ps1 -OutputDirectory $out
Copy-Item "$stage/original-baseline/leaf.oracle" $out
& "$out/dxr-probe.exe" gen9-leaf "$out/Gen9Leaf.dxil" 'Radeon 780M' --debug
& "$out/dxr-probe.exe" gen9-leaf "$out/Gen9Leaf.dxil" warp --debug
& "$out/dxr-probe.exe" gen9-leaf "$out/Gen9Leaf.dxil" 'GeForce RTX' --debug
```

The same Windows DXIL ran on Radeon and WARP. Their raw results and disassembly are in `native-dxr`. The RTX run is pending. [Original Gen9 traversal harness](amd-stage16-traversal.md) · [Standalone CommittedRayT reproduction](amd-stage13-committed-t.md)
