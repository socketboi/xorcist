# Xorcist

Xorcist is an experimental Windows compatibility layer for Xbox Series X|S applications. It runs guest x86-64 code and translates graphics calls and shaders to Windows D3D12. Compatibility varies by title and GPU. Xorcist builds on [VIctory](https://github.com/Marvisak/VIctory) and is distributed under GPL-3.0-or-later. See [Credits](docs/credits.md).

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

## Configure

Copy [the example configuration](configs/xorcist.example.toml) to `xorcist.toml` or point `VICTORY_CONFIG` at a configuration outside the checkout. Existing `victory.toml` files and `VICTORY_*` environment variables are accepted. Keep title files, saves, captures and caches outside Git. The [launcher](apps/launcher/README.md) defaults to help.

Applications that use BCPack require a local `bcpack-tables.bin`. Set `XORCIST_BCPACK_TABLES` to its absolute path before running Xorcist.

## Documentation and tests

- [Architecture](docs/architecture.md)
- [Research notes](docs/research/README.md)
- [Windows setup](docs/WINDOWS-PORTABILITY.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Contributing](CONTRIBUTING.md)

Run `cargo test --workspace --locked` and `cargo xtask policy` from the repository root.

Xorcist and its dependencies are covered by their respective licenses. See [LICENSE](LICENSE) and [asset policy](docs/asset-policy.md).
