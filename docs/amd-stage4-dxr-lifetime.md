# Radeon 780M BLAS and TLAS lifetime

The standalone Windows D3D12 lifetime probe ran on the [Stage 4 Wave64 test
stand](amd-stage4-wave64.md). Both DXC profiles passed ten traversals across
five phases. Each phase performs two independent dispatches and compares all
48 bytes written by each traversal with the CPU reference.

```powershell
$out = 'D:\xorcist-stage4-dxr-lifetime'
& .\scripts\dxr-probe\build.ps1 -OutputDirectory $out
foreach ($profile in 'O3', 'Od') {
    & "$out\dxr-probe.exe" lifetime "$out\Triangle-$profile.dxil" 'Radeon 780M' `
        > "$out\Lifetime-$profile.jsonl" 2> "$out\Lifetime-$profile.stderr.log"
}
```

| Phase | Traversal | Instance ID | Committed distance |
|---|---|---:|---:|
| 0 | First queued old TLAS | 17 | 3 |
| 1 | Second queued old TLAS | 29 | 3 |
| 2 | Replacement TLAS after out-of-place BLAS refit | 41 | 4 |
| 3 | Replacement BLAS and TLAS after Evict and MakeResident | 41 | 4 |
| 4 | Same BLAS and TLAS backing after in-place refit and update | 41 | 5 |

Compute completed the out-of-place update while a fence held the old Direct
submissions. The retained references to the original BLAS and both old TLAS
resources were released after those submissions retired. The probe verifies
distinct old and replacement addresses and observes the two original instance
IDs at the original distance. On this UMA adapter the test covers the
residency API and restored traversal bytes. It does not measure physical
migration or memory pressure.

On the same Radeon 780M, the Xorcist diagnostics
`native_blas_clone_and_compact_execute_in_order_and_publish_distinct_backings`
and `ray_query_uses_geometry_from_independent_gpu_va` passed. The second fixture
reuses the same native GPU VA while remapping its ordinary XMem geometry to a
different backing. After rebuild the source missed, while the clone and both
compact copies retained their original hit. The Stage 3 differential also
passed both widths on both TLASes before and after refitting the shared
triangle BLAS and updating TLAS transforms and masks.
