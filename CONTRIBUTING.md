# Contributing to Xorcist

Search existing issues before opening one. Include the Xorcist version or commit, exact steps, expected and actual results, your Windows build and GPU driver. See [Troubleshooting](docs/troubleshooting.md) for what to include with a crash report.

Follow the [asset policy](docs/asset-policy.md) for commits and issue attachments. Keep title files, extracted assets, captures, SDK binaries and local configuration out of Git.

Keep each proposed change focused and describe how you verified it. For performance changes, give before and after results from the same scene, settings and hardware.

```powershell
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test --workspace --locked
cargo xtask policy
```
