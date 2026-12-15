# Xorcist

<img src="apps/xorcist/assets/xorcist.png" width="144" height="144" alt="Xorcist logo">

Xorcist is an experimental Windows compatibility layer for Xbox Series X|S applications. It runs guest x86-64 code and translates graphics calls and shaders to Windows D3D12. Compatibility varies by title and GPU. Xorcist builds on [VIctory](https://github.com/Marvisak/VIctory) and is distributed under GPL-3.0-or-later. See [Credits](#credits).

## Donations

**Toncoin (TON)**

```text
UQC2XrNE9q0FMa-zsCFok4HxwoYLY1CR36G4d2euQCKQFtqK
```

See [Supporting Xorcist](docs/SUPPORT.md) for the transfer network.

## Build on Windows

Install Git, Rust through rustup, and Visual Studio Build Tools with **Desktop development with C++** and a Windows SDK. The repository pins Rust and the `x86_64-pc-windows-msvc` target in [rust-toolchain.toml](rust-toolchain.toml). A clean offline build also needs the crates recorded in `Cargo.lock` cached locally.

```powershell
cargo build --locked --release -p xorcist
.\target\release\xorcist.exe --help
```

Set `CARGO_TARGET_DIR` to keep build outputs outside the checkout. The Windows build embeds an application icon and version metadata. Set `XORCIST_ICON` to the absolute path of a local `.ico` file to select a custom icon at build time.

For intermediate hardware testing, `cargo build --locked --profile hwdev -p xorcist` uses an incremental, release-like profile. Use the production `release` build for final acceptance.

## Configure

Copy [the example configuration](configs/xorcist.example.toml) to `xorcist.toml` or point `XORCIST_CONFIG` at a configuration outside the checkout. Runtime environment switches use the `XORCIST_*` prefix. Windows stores local data under `%LOCALAPPDATA%\xorcist` by default. Keep title files, saves, captures and caches outside Git. The [launcher](apps/launcher/README.md) defaults to help.

Applications that use BCPack require a local `bcpack-tables.bin`. Set `XORCIST_BCPACK_TABLES` to its absolute path before running Xorcist.

## Documentation and tests

- [Architecture](docs/architecture.md)
- [Research notes](docs/research/README.md)
- [Windows setup](docs/WINDOWS-PORTABILITY.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Contributing](CONTRIBUTING.md)

Run `cargo test --workspace --locked` and `cargo xtask policy` from the repository root.

Xorcist and its dependencies are covered by their respective licenses. See [LICENSE](LICENSE) and [asset policy](docs/asset-policy.md).

## In-game controls

F1 opens settings for graphics, frame generation, display, controls and saved-game tools. F2 toggles the performance panel. F3 toggles detailed statistics. The game window uses the Xorcist caption and the icon embedded in the executable.

## Credits

Xorcist builds on VIctory by Marvisak and its contributors. The inherited work includes the loader, runtime services, Direct3D 12 back end and shader recompiler. Xorcist also inherits work from trustno1-coder's VIctory-NVIDIA and readmet3xt-lab's foxhound. Xorcist is distributed under GPL-3.0-or-later. See [LICENSE](LICENSE) and [third-party BCPack notices](docs/bcpack-third-party.md).

- fxceless and the contributors whose changes were integrated in victory-fork.
- avatarmanz for the submission line, write guards, relay and performance work in VIctory-7900XTX, and codec-d for the cool_fox base.
- DexNom for native 1440p output, the Series X FidelityFX path and ray-tracing fixes. Belobug for light estimation, renderer ports, texture upload ordering and frame-rate control.
- FQY55kai, myokex, Spexivus, joroyt, tightfall, Joshua Odom, Geckomacabre and cxy0072019-sketch. The mapped-page guard is from myokex's `c6dc4d8`, with earlier work by Spexivus, joroyt and tightfall. The read-beside fix for kernel reads into title memory is from Joshua Odom's `10ea38e`.
- DueTonight and mikan123pro for testing save export and import, and the contributors who sent fixes to the earlier forks.

XCL by ivall and its contributors served as a behavioural reference. NVIDIA Streamline, DLSS and Reflex are NVIDIA components loaded from a local SDK installation.

[Upstream GPU rounding investigation](https://github.com/Marvisak/VIctory/pull/605#issuecomment-7123302580).
