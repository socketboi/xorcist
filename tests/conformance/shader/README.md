# Desktop shader reference smoke tests

Run from the repository root with Windows x64 Python 3.9 or later and the
public Windows SDK's desktop DXC installed.

```powershell
py -3 tests/conformance/shader/run.py
```

The runner selects the newest Windows SDK x64 binary directory containing
`dxc.exe`, `dxcompiler.dll` and `dxil.dll`. Use `--sdk-bin` to select an
installed public SDK directory explicitly. The test compiles our HLSL with
warnings treated as errors, checks the resulting DXIL instructions via
`dxc -dumpbin`, and calls the desktop SDK's `IDxcValidator` on each output.
The validator must also reject a deliberately malformed container derived
from the synthetic compute output. Temporary containers live outside the
checkout and are removed after the run. [Public DXC interface](https://github.com/microsoft/DirectXShaderCompiler/blob/main/include/dxc/dxcapi.h)

| Fixture | Observed desktop output | Related VIctory test |
|---|---|---|
| `compute.hlsl`, `cs_6_0` | Wave reduction, group-shared atomic add and group barriers | [`translated_compute_matches_pc`](../../../crates/victory-shader/src/emit/diff_tests.rs) compares GPU output for its own compute fixtures. [`a_sum_of_halves_over_the_wave_is_the_consoles_tree_bit_for_bit` and `lds_shared_returning_atomic_stays_wave64`](../../../crates/victory-shader/src/emit/wave64_tests.rs) exercise translator wave and shared-memory behavior with their own inputs. |
| `raster.hlsl`, `vs_6_0` | Vertex output stores | [`translated_shaders_draw_as_pc_ones`](../../../crates/victory-shader/src/emit/diff_tests.rs) compares rendered pixels for its own paired vertex/pixel fixtures. |
| `raster.hlsl`, `ps_6_2` | Explicit-LOD texture sample and native half-precision multiplication | [`translated_compute_matches_pc`](../../../crates/victory-shader/src/emit/diff_tests.rs) includes separate texture sampling and native-half compute cases. |

This smoke test verifies the desktop compiler and validator. Translator
execution and output comparison are separate checks. The named
`diff_tests.rs` tests require a console compiler configured through
`VICTORY_CONSOLE_DXC` and a compatible D3D12 device. Those tests can return
early when either is unavailable. The smoke runner uses no console tooling component,
console shader, game data or GPU, and does not establish hardware coverage.
