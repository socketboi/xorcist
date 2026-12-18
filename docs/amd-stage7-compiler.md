# Experimental Wave64 compiler integration

The diagnostics API in `xorcist_shader::emit::wave_cfg` takes the normal
decoded program and ISA-derived SSA. It shares the production analysis
of per-lane control regions and calculates immediate postdominators
with that analysis. The selective mode queries the existing lowerer
for exchange blocks requiring a common path. It widens only those
regions and regions with an escaping scalar definition. A scalar
defined in a nonempty guest EXEC region is wave-wide. A native
per-lane lowering gave stale scalar values to lanes which skipped the
region in this fixture. The explicit scalar live-out check keeps
these uses on the wave-wide path in all three modes.

The pass preserves the original SSA and reuses the structured EXEC
guards and DXIL emission. It rejects a widening without a real join,
an unknown wave-wide vote, and potentially unmatched exits or
back edges around paired exchanges. A separate refusal fixture
uses a reachable cycle without an exit. The selective lowering removes
the trailing fence after a broadcast or ballot only where the lowerer
allocated private LDS and the guest CFG is acyclic. The publication
fence remains. The optimisation is disabled for source graphs whose
BVH traversal the ray lifter might rewrite.

The hardware fixture is GFX10 machine code. It covers nested EXEC
regions, a saved scalar at reconvergence, asymmetric masks, and a
separate lane-local branch that publishes a UAV atomic and its returned
old value. Each of 65 dispatches per mode checks all 192 dwords against
an independent CPU calculation. The selective path left the lane-local
branch alone and retired three exchange fences. DXIL validation passed.

| Mode on Radeon 780M | Widened branches | GPU p50 / p95 |
|---|---:|---:|
| Native Wave64 | 1 | 3.80 / 4.04 µs |
| Baseline paired Wave32 | 3 | 4.84 / 5.08 µs |
| Selective paired Wave32 | 2 | 4.80 / 5.04 µs |

Five warmup dispatches are excluded from the timings. The fewer static
fences produced no consistent timing improvement across repeats. Stage 6 used an
independently authored HLSL parent/child traversal with eight groups.
These numbers describe a different single-group ISA fixture and cannot
be compared as a speedup over the Stage 6 kernel.

```powershell
$env:XORCIST_WAVE_CFG_OUTPUT = 'D:\stage7-wave'
New-Item -ItemType Directory -Force $env:XORCIST_WAVE_CFG_OUTPUT
$env:XORCIST_ADAPTER = 'Radeon 780M'
$env:XORCIST_GPU_OWNED = '0'
cargo test --locked -p xorcist-shader --lib experimental_cfg -- --include-ignored --nocapture
```

The production pipeline and cache do not call the diagnostics API.
Integration can pass the native program, SSA and intended width to
that API and use its explicit refusal. General divergent RayQuery and
nested callback/waterfall lowering remain open. The conservative loop
proof deliberately rejects lane-divergent loop exits in the paired
experiment. Paired emission also rejects lifted queries because the
native lifter inserts Proceed and callback blocks after the guest CFG
proof. The hardware result covers the tested control flow and
effects on Radeon 780M driver `32.0.32029.2010`.
