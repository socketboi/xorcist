# Stage 9 compiler stability

The folded-barrier test ran in separate processes on the Radeon 780M
against Stage 7 `ad912c13` and Stage 8 `35253d3a`. Both ran the
hardware readback assertions and passed, in 3.02 s and 2.73 s
respectively. Stage 8 also passed in a separate debug-layer run. The
test then completed during the full Stage 8 and Stage 9 suites.

The repeated full-run logs show other tests exceeding the harness's
60-second reporting threshold and then passing. Hardware conformance
tests share a lock. The normalized-format test alone has 3,104
input cases per backend and records a dispatch for each. The final
debug test, `oracle64::legacy_mul_forms_are_exact`, is an exhaustive
CPU oracle over billions of float bit patterns. The observed stalls
do not establish a divergent barrier or GPU deadlock. No barrier
schedule or timeout was changed.

The Clippy fixes use `is_multiple_of` for alignment and explicit
unordered comparisons for `lg`, `nlg` and the negated ordered
predicates. The latter preserves the NaN cases that replacing the
source expressions with Rust `!=` or the opposite ordered predicate
would change. Strict Clippy passed for all `xorcist-shader` targets
with diagnostics.

The first full optimized run finished with 554 passes, 17 ignored
tests and one error from DXIL validation. The Early-Z fixture declared
`SV_Depth` in its fifth case but reused a shader that wrote colour
only. The same defect reproduces in isolation at `ad912c13`.
The fixture now emits a real `exp mrtz` before its final colour export.
The DXIL validator and the original assertion that Early-Z must
remain disabled both pass in isolation.

The corrected full optimized suite passed with 555 tests, zero
failures and 17 ignored tests in 275.15 seconds. The exhaustive
CPU oracle ran to completion with its original input set.

```powershell
$env:XORCIST_ADAPTER = 'Radeon 780M'
$env:XORCIST_REQUIRE_HW_GPU = '1'
$env:XORCIST_WARP = '0'
$env:XORCIST_GPU_OWNED = '0'
cargo test --locked -p xorcist-shader --lib a_barrier_inside_a_branch_on_exec_still_waits_for_the_group -- --nocapture
cargo clippy --locked -p xorcist-shader --all-targets --features diagnostics -- -D warnings
$env:CARGO_PROFILE_RELEASE_LTO = 'false'
$env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = '16'
$env:RUSTFLAGS = '-C target-cpu=native'
cargo test --locked --release -p xorcist-shader --lib
```

Compiler and regression logs are in `D:\xorcist-stage9-20261204`.
The passing run is `shader-stage9-release-fixed.log`.
