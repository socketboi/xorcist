# Radeon 780M checks of dev/nvidia

The [Stage 4 Wave64 test stand](amd-stage4-wave64.md) ran the unmodified
`dev/nvidia` revision `d6e86d9cdf3f9e9147959bde1cdff7e7c46695b2` in a
detached worktree. The portable runner verified that DXGI selected the
physical Radeon 780M and checked both upload heap types with native Copy.
The branch was built with
`cargo test --locked -p xorcist-gpu --features diagnostics --lib --no-run`.
The runner disabled `GPU_OWNED` and enabled the D3D12 debug layer.

| Contract | Result |
|---|---|
| Native Direct, Compute and Copy | PASS. Independent Copy and Compute work retired while Direct was blocked. |
| ResourceBarrierX and physical aliases | PASS. The named barrier waited for the matching physical range, and the disjoint split XMem barrier retired without transfers. |
| Depth/Stencil Twin | PASS. Both tested formats preserved depth and stencil across new DSV generations and replays. Direct-to-Compute SRVs matched with primary Direct gated. |
| Volatile raw descriptors | PASS. Raw SRV and UAV rebound across Execute, including a sparse table with SRV offset 1 and UAV offset 4. |
| Transformed ExecuteIndirect | PASS. Four remaps, GPU-written counts 0–3 with maximum count 2, and two simultaneous flights. Each output matched all 1,048,576 bytes. |
| Per-flight resource lifetime | Two distinct submissions behind a closed gate passed. The stale shadow holder and reused descriptor checks passed. The mapped texture fixtures failed before reaching their final gated Release case. |
| Volatile mapped texture sampling | Array slice and backing switch failed after the Direct GPU write. Packed-mip detile reuse failed at the same phase. |

Across the 18 selected results, including capability preflight, 15 passed
and 3 failed. The remaining coverage is specific to this revision, adapter
and driver.

The repeat at `744bed273a2951f95d4123cb8aeec7638b013236` ran the same
selection plus three new depth fixtures. All three passed on the Radeon 780M.
`direct-compute-depth-uav` verified partial D32 read-modify-write on Compute
and Direct. `direct-compute-d32s8-uav` verified independent depth and stencil
writes on different slices. `direct-compute-depth-physical` verified A → B → A
ownership of shared physical pages and reuse of only the current twin
generation. The same three texture fixtures failed with identical readback
prefixes. The repeat recorded 18 passes and 3 failures.

## Reproduce the stale texture read

The smallest existing fixture uses one packed mip. Run case
`texture-detile-reuse` with the portable diagnostics runner at
`d6e86d9c` or `744bed27`. It reads seed 197 after a Direct copy publishes seed 231,
while the alternating SRV swizzle still applies correctly. An instrumented
run showed mapping and backing IDs unchanged, content generation advancing
from 5 to 6, and the detile cache reporting a miss on the failing
submission. Forcing the predicate to zero on every submission made all six
texture comparisons match, including the final gated Release. The fixture
then failed its separate assertion requiring two cache reuses, as expected
for this diagnostic control.

The standalone reproduction uses one upload word, a native Compute list,
one dispatch and one buffer copy. Each submission sets the predicate between
completed fences and checks both outputs against CPU-known words.

```powershell
$out = 'D:\xorcist-stage4-predication'
& .\scripts\dxr-probe\build.ps1 -OutputDirectory $out
& "$out\dxr-probe.exe" predicate "$out\Predicate.dxil" 'Radeon 780M' `
    > "$out\predicate.jsonl" 2> "$out\predicate.stderr.log"
```

Fresh command lists read the same upload word correctly for every
submission. With one recorded list resubmitted, both predicated commands
remained suppressed on the third and fifth submissions, after the upload
word returned to zero. The probe reproduced the replay failure through
public Windows D3D12 without Xorcist's remap, descriptor or detile code.
Together with the cache miss and force-zero control, this localises the
mapped-texture failure to replay with a mutable upload-backed predicate.
The traces do not distinguish runtime and driver responsibility. A replay
capability check would need to exercise the zero-to-one-to-zero sequence.
