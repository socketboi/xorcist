# Radeon 780M acceleration structure stress

The standalone test maintains two banks of eight BLAS/TLAS pairs.
Every epoch queues two traversals of each current TLAS and hands the
bank from its live owner to the flight. Its resources remain retained
through Direct retirement. Compute rebuilds or refits the alternate
bank at the same native BLAS/TLAS addresses. Each generation changes the
authored geometry distance while preserving its instance identifiers.

In 12 update epochs Direct stays gated while Compute retires, and in
12 the Direct gate opens before the Compute build is submitted so
both queues can execute. No profiler verified physical kernel overlap.
Six of the new banks are evicted and made resident before they become
the current bank. A 512 MiB set of GPU-written buffers stays live
throughout to add memory load. The test exercises explicit eviction
and restoration under that load. It does not demonstrate OS-forced
eviction near the adapter budget.

| Triangle shader | Byte-exact traversals | Rebuild batch GPU median | Update batch GPU median | Traversal GPU median |
|---|---:|---:|---:|---:|
| O3 | 400/400 | 590.62 µs | 194.44 µs | 5.23 µs |
| Od | 400/400 | 600.38 µs | 200.68 µs | 5.20 µs |

Build and update timings each cover eight BLAS/TLAS pairs and their
barriers. Traversal timing is the median of epoch means, with timestamp
pairs around each dispatch. All 68 bytes written by the shader matched
the expected output and the other profile, including triangle distance,
instance ID and barycentrics. The DXGI local utilisation was 4,624,384
bytes before the test, 541,982,720 bytes with pressure and AS resources
live after their fences, and 4,653,056 bytes after release. The measured
budget was 7,957,061,325 bytes. The debug layer reported buffer initial
state normalisation and no validation errors.

This test reuses the native VA of already allocated backing. The
separate NVIDIA acceptance run also checks a guest geometry remap
with the same guest VA and different backing.

```powershell
$out = 'D:\stage6-as-stress'
& .\scripts\dxr-probe\build.ps1 -OutputDirectory $out
foreach ($profile in 'O3', 'Od') {
    & "$out\dxr-probe.exe" as-stress "$out\Triangle-$profile.dxil" 'Radeon 780M' --debug `
        > "$out\$profile.jsonl" 2> "$out\$profile.stderr.log"
}
```
