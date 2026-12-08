# Windows setup

Install Git, Rust through rustup, and Visual Studio Build Tools with **Desktop development with C++** and a Windows SDK. The repository pins the Windows x64 MSVC toolchain.

```powershell
git clone https://github.com/socketboi/xorcist.git
Set-Location xorcist
.\scripts\setup-windows.ps1
cargo build --locked --release -p xorcist
```

The setup script sets `CARGO_TARGET_DIR` to a build directory outside the checkout unless it is already set. The executable is then at `$env:CARGO_TARGET_DIR\release\xorcist.exe`. Without the script or a custom target directory, Cargo writes it to `target\release\xorcist.exe`.

Copy [the example configuration](../configs/xorcist.example.toml) to `xorcist.toml`, or point `VICTORY_CONFIG` at an external configuration file. Supply any required BCPack tables through `XORCIST_BCPACK_TABLES` when running the executable. Keep title files, saved data and caches outside the checkout.

Xorcist selects a D3D12 adapter automatically. Set `VICTORY_ADAPTER` to an adapter name substring to override the selection. Feature-dependent paths query the selected device. Shader translation data can be shared across adapters. Pipeline libraries are checked against the adapter and driver that use them.

NVIDIA and AMD upscaling integrations are optional. Set `VICTORY_STREAMLINE_DIR` or `VICTORY_FIDELITYFX_DIR` to use a local installation. For D3D12 runtime errors, see [Troubleshooting](troubleshooting.md).
