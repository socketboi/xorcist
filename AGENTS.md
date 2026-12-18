# Xorcist repository guidelines

Use the local checkout and the SDK documentation available on this machine. Keep guest assets, SDK binaries, logs, traces and caches outside Git. Use the `XORCIST_*` namespace for runtime settings. Preserve guest ABI signatures and the encoding of persisted title data.

For every Xorcist contract, use the installed GDKX 261000 as a source of reference implementations as well as documentation. Before implementing, verify the Gen9 ABI and remarks, then look for SDK inline code, source, libraries, devpctools, compilers, HLSL, ATG samples and kits. Compare the Xbox contract with Windows D3D12 or the corresponding Windows API. Check whether a compatible official library can be used directly, with verified rights for the intended use and distribution, and whether an official tool can serve as an independent local oracle. Record the exact source, how it was verified, differential coverage, remaining gaps and the library decision in [GDKX-TRANSLATION-MATRIX.md](docs/research/GDKX-TRANSLATION-MATRIX.md). Keep closed SDK components out of distributed Xorcist builds unless redistribution rights for those specific components have been established. Keep local oracle tooling outside the runtime dependency graph unless that contract explicitly adopts a verified compatible library.

Run the relevant regression and asset-policy checks before committing. Local development does not require network operations.

## Trunk-based development

Develop directly on `main` in the primary checkout. Fetch `origin` and fast-forward to `origin/main` before starting. GitLab allows Maintainers to push to the protected branch. Use ordinary fast-forward pushes. Merge requests and separate worktrees are optional.

Keep one runtime implementation across GPU architectures. Reuse shared resource, submission and shader paths. Where hardware capabilities require different behaviour, check the relevant D3D12 capability and contain the difference at that operation. Keep the guest-visible contract and shared tests consistent across adapters. Record the adapters tested and any coverage gaps in the commit or the relevant verification notes.

Run the relevant regression and asset-policy checks before each atomic commit. Push the verified commit to `main` and verify that `origin/main` contains it. Preserve any uncommitted changes and ignored files before removing a temporary branch or worktree.

## Architecture & Data Flow

```
game executable ─► xorcist-loader ──► title code runs natively (x86-64)
                   prepare/map/bind        │ imports
                                           ▼
                                      xorcist-hle ──► host Windows DLLs (HostPolicy)
                                           │ D3D12.X
                                           ▼
                                      xorcist-gpu ──► host D3D12 (+ Streamline/DLSS, FSR 3)
                                           │ shader bytes at pipeline creation
                                           ▼
                                      xorcist-shader ◄─► cache_dir (content-addressed)
```

- `xorcist run --execute` (`apps/xorcist/src/run.rs:106`): CPU check → `Config::load` → `streamline::Asked::from_env` → `xorcist_loader::prepare` (rewrites the PE: clears `FORCE_INTEGRITY`, zeroes the checksum, neuters the TLS callback and import directory) → `load` (map via `LoadLibraryExW`) → `bind_imports` → `write_sites::apply_asked` → crash reporter → `spawn_main`.
- **Import resolution order** (`docs/architecture.md`, "Import resolution"): our `xorcist-hle` registry wins → host DLL if `HostPolicy` allows it → a DLL the title ships → generated stub (`--unimplemented trap` breaks and aborts, `zero` logs once and returns 0).
- **Console objects are not COM objects.** A "pointer" the title holds is a Rust struct whose first field is a `Table<N>` of raw `extern "system"` fn pointers; `QueryInterface` goes through `object::answer` (`crates/xorcist-gpu/src/object.rs`). Layouts are `repr(C)` with `const _: () = assert!(size_of::<T>() == N)` checks, and fields the title's inlined code reads stay zero on purpose (`List::put`, `List::reserved`: "all zero, so every inline check fails").
- **Shaders are translated when the title creates a pipeline**, from the bytes it passes, not from files (`docs/architecture.md:24-26`). `pipeline.rs` hashes the container (blake3) → `shader_cache` → `xorcist_shader::emit::translate`. Offline `xorcist translate`/`warm` only pre-fill the same cache.
- Shader stages: `Container::parse` → `native_programs` (XDAT/XBCH/FSSM, zlib) → `gfx10::decode` → `ir::build` (SSA) → `structure` (removes EXEC: lane masks become per-lane booleans) → `resource::track` (descriptor → root parameter) → `io::raise` → `emit::lower` → DXIL container + optional `dxil.dll` validation.
- Present path (`crates/xorcist-gpu/src/host.rs:10219`): `present_planes` → swap chain (FSR-3 / Streamline proxy / plain) → Series-S two-plane compose → `streamline::present_*` → F3 panel and F1 menu drawn onto the back buffer.

## Key Directories

| Path | Purpose |
|---|---|
| `apps/xorcist` | the `xorcist` CLI: `run`, `play`, `census`, `inspect`, `translate`, `warm`, `preload`, `replay`, `get-*` |
| `crates/xorcist-core` | `Config`, `logging::init`, `ensure_outside_repo` |
| `crates/xorcist-pe` | read-only PE32+/COFF import-library parsing (patching lives in the loader) |
| `crates/xorcist-loader` | prepare/map/bind/start the title; TLS redirect, threads, crash reporter, Zen 2-only instruction emulation |
| `crates/xorcist-hle` | console API surface, one module per DLL under `src/modules/` |
| `crates/xorcist-gpu` | 117K lines, the bulk: object model + command path, and `host*`/`streamline*`/`replay*` runtime |
| `crates/xorcist-shader` | 51K lines: GFX10 → PC DXIL translator |
| `crates/xorcist-formats` | texture layouts, BCPack, XMA — **zero dependencies**, platform-level |
| `crates/xorcist-pipeline` | `Converter` trait + content-addressed `Cache` |
| `crates/xorcist-game` | the only title-specific crate (build identities, SGD5) |
| `xtask`, `.githooks` | asset policy, git hooks |
| `scripts/`, `*.cmd` | PowerShell/cmd launchers and vendor-SDK fetchers |

## Development Commands

```bash
cargo clippy --workspace --all-targets --locked -- -D warnings      # CI gate 1
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings   # CI gate 2
cargo test --workspace --locked                                     # CI gate 3 (no game data needed)

cargo build --release --locked -p xorcist                           # target\release\xorcist.exe
cargo build --locked --profile diag -p xorcist --features diagnostics   # target\diag\xorcist.exe

cargo xtask policy            # asset policy over the tree
cargo xtask policy --staged   # what the pre-commit hook runs
cargo xtask install-hooks     # git config core.hooksPath .githooks
```

Narrower checks while iterating: `cargo test -p xorcist-shader --lib`, `cargo test -p xorcist-gpu`, `cargo clippy -p xorcist-gpu --all-targets -- -D warnings`. There is **no `cargo fmt` gate** anywhere (CI, hook, docs), and the tree is far from rustfmt-clean: `cargo fmt --all -- --check` reports 3777 diff hunks, starting in `apps/xorcist/src/main.rs:73`. Never run `cargo fmt` here, and do not reformat lines you did not otherwise change.

Running a title: `xorcist run <exe> --console series-s|series-x --execute`, or the launchers `scripts\play-nvidia.ps1 -Exe <exe>` and `PLAY_FRAMEGEN.cmd`.

## Code Conventions & Common Patterns

- **Module docs explain *why*, with evidence.** 231 of 238 tracked `.rs` files open with a `//!` essay citing measured runs, dates, hardware, issue numbers and upstream commits (`(upstream 0b35b7f)`, `(From fxceless's fork c36971b2.)`). Keep that voice; `shortcut:` tags (170 in-tree) mark deliberate simplifications. Spelling leans British in prose (`colour` 186 vs `color` 132 occurrences, the latter mostly in API identifiers like `Target::Color`).
- **Errors by layer.** Binaries and the pipeline use `anyhow::Result` with `.with_context(|| format!("reading {}", path.display()))`; leaf crates define `thiserror` enums (`PeError`, `PolicyError`, `ShaderError::{NotDxbc, Malformed, Isa, Unsupported}`); HLE and GPU code facing the title return **`HRESULT` `i32`** (`S_OK`, `E_NOTIMPL`) and otherwise `tracing::warn!` and degrade. A fatal GPU loss goes through `host::fail` → `tracing::error!` → `abort()` or the hook given to `on_failure`. Do not `unwrap()` on a title thread; poisoned mutexes are recovered with `.unwrap_or_else(|e| e.into_inner())` (620 uses in `xorcist-gpu`).
- **Logging** is `tracing` only (`info!`/`warn!`/`debug!` with structured fields such as `hr = format_args!("{:#010x}", hr)`); title output goes to `target: "title"`. `xorcist_core::logging::init` reads `XORCIST_LOG`, falling back to `RUST_LOG`; the level is capped at INFO unless the `diagnostics` feature is on (`crates/xorcist-core/src/logging.rs:16-28`).
- **Env switches are the configuration system.** 482 distinct `XORCIST_*` names exist (`grep -rhoE 'XORCIST_[A-Z0-9_]+' crates apps --include='*.rs' | sort -u | wc -l`), 389 in `xorcist-gpu` alone; there is no central registry, only the F1 menu's curated `ITEMS` (`crates/xorcist-gpu/src/host/menu.rs`) and the table in `docs/dlss.md`. Read them through the established helpers, never ad hoc: `toggled!("XORCIST_X")` = on unless the value is exactly `"0"`; `asked_for!("XORCIST_X")` = on only when `"1"` (`crates/xorcist-gpu/src/switch.rs:5-69`). Values are cached in a `OnceLock` and read **once**, so a knob cannot change mid-run except via `XORCIST_AB` or the two `live: true` menu items.
- **No async runtime anywhere.** `std::thread::Builder` with named threads (`xorcist-relay`, `xorcist-window`, `xorcist-heap-sync`, `xorcist-pipelines-{i}`, `xorcist-list-{i}`), `Mutex`/`Condvar`/`mpsc`/`OnceLock`/atomics. Async-shaped console APIs are implemented on top of threads: `xasync::pending_with` spawns a thread and completes the `XOVERLAPPED` call it began.
- **No dependency injection**: crates call each other directly (`crates/xorcist-hle/src/modules/d3d12x.rs` does `use xorcist_gpu::device;` and calls `device::create`), and process-wide state lives in `static` `OnceLock`/`Mutex`/`RwLock` (`DEVICE`, `RETIRED`, `SHADER_HEAPS`).
- **Unsafe is pervasive and documented**: 2444 `// SAFETY:` comments for ~2461 `unsafe` blocks. `unsafe_op_in_unsafe_fn` and `unused_must_use` are **denied** workspace-wide; `undocumented_unsafe_blocks` is allowed because, as `Cargo.toml` records, eleven blocks in the fork's newer GPU code still lack a comment — do not add a twelfth.
- **Naming**: crates `xorcist-*`, files single-word snake_case (`descriptor.rs`, `copystat.rs`); a module with children is either `foo.rs` + `foo/` (`host`, `pipeline`, `streamline`) or `foo/mod.rs` (`replay`, `emit`, `gfx10`, `hle`'s `modules`) — follow the directory you are in; `extern "system"` for Win32-shaped functions and `extern "C"` for CRT ones (`__p___argc`); `SCREAMING_CASE` consts; test functions as snake_case sentences without a `test_` prefix (`loads_binds_and_calls_probe`, `rejects_paths_inside_this_repo`).
- **Adding a console import** (`crates/xorcist-hle/src/modules/mod.rs:3-5`): write a `pub extern "system" fn` named exactly like the import, then list it with `hle_export!(Name)` in that module's `exports` in its `module()` function; `HleModule::serves` matches DLL names, with a trailing `*` as a prefix (API sets), and ordinals resolve as `"#42"`. A new module also needs its `pub mod` line and a place in `all()`. `xorcist census` lists what is still missing; registering nothing is what makes an import fall through to the host, a title DLL, or a stub.

## Important Files

| File | Why it matters |
|---|---|
| `docs/architecture.md` | the authoritative 99-line overview; read it before any cross-crate change |
| `docs/asset-policy.md`, `xtask/src/policy.rs` | what may exist in the repo — the policy source is the authority |
| `apps/xorcist/src/main.rs` | the clap `Command` enum (`:198`); doc comments are the `--help` text |
| `crates/xorcist-core/src/config.rs` | `Config::load`: env > `xorcist.toml` (`XORCIST_CONFIG`) > defaults |
| `crates/xorcist-gpu/src/switch.rs` | `toggled!`/`asked_for!`, the only correct way to read a switch |
| `crates/xorcist-gpu/src/host.rs` | the one host device, queue, window, submission and present path |
| `crates/xorcist-shader/src/emit/mod.rs` | `translate`, `emit`, `translation_fingerprint` |
| `configs/xorcist.example.toml` | copy to `xorcist.toml` (git-ignored); every path must be outside the repo |
| `.github/workflows/ci.yml` | the full definition of "green" |

## Runtime/Tooling Preferences

- **Rust, pinned.** `rust-toolchain.toml` pins `1.98.1` with target `x86_64-pc-windows-msvc` and components rustfmt + clippy; `rust-version = 1.88` is the declared MSRV. Workspace `resolver = "3"`, `edition = "2024"` — 2024 syntax is in use (`#[unsafe(no_mangle)]`, `unsafe extern`, let-chains).
- **Windows-only in practice.** Nothing fails to compile elsewhere (there is no `compile_error!`), but `cfg(not(windows))` paths are stubs and CI only runs `windows-latest`. Never claim Linux support from green CI; `docs/linux-proton.md` covers cross-building with `cargo xwin` plus Proton.
- **Cargo only; `--locked` everywhere.** Commit `Cargo.lock` with any dependency change. Note that the lockfile is hashed into `XORCIST_TRANSLATOR` (`crates/xorcist-gpu/build.rs:24-28`), so churning it invalidates every user's shader cache.
- **`cargo xtask` is the repo tool** (`.cargo/config.toml` aliases it to `run --quiet --package xtask --`).
- **Vendor SDKs are never in the tree.** `Get-NVIDIA-DLSS.cmd` (Streamline, `nvngx_dlss.dll`, `sl.interposer.dll` → `nvidia-sdk\`), `Get-AMD-FSR.cmd` (FidelityFX → `amd-sdk\`) and `xorcist get-d3d12` (Agility SDK → `D3D12\` beside the exe) fetch them at run time. They are not needed to build.
- **Line endings**: `*.ps1` and `*.cmd` are CRLF, everything else LF (`.gitattributes`).

## Testing & QA

- Plain `cargo test` with the built-in harness: **1233 `#[test]` functions**, no tokio, criterion, proptest or snapshot tooling; mostly inline `#[cfg(test)] mod tests` beside the code, plus ten sibling `*_tests.rs` files in `crates/xorcist-shader/src/emit/` included as `#[cfg(all(test, windows))] mod valu_tests;`.
- Integration tests: `crates/xorcist-loader/tests/{load_probe,title_dlls}.rs`, `crates/xorcist-hle/tests/no_dll_planting.rs`, `crates/xorcist-gpu/tests/replay{,_big}.rs`, `apps/xorcist/tests/census.rs`. `load_probe` builds `tests/fixtures/hle-probe` (a `cdylib` standalone crate, excluded from the workspace) by shelling out to `$CARGO` with its own `--target-dir`, because the outer cargo holds the lock on the main one.
- **The suite must pass on a bare runner**: no game data, no GPU, no fixtures. Tests that need real files take paths from env vars and return early when unset; tests needing the adapter return early when `host()` is `None`, WARP ones when `WarpHarness::new()` is `None`. Never add a test that needs a title, and never commit reference data: a golden-style test pins its `(len, hash)` pairs in source (`crates/xorcist-shader/src/emit/bitcode.rs:1248-1257`).
- `#[ignore]` means "needs a rig", and the reason is the runbook: `#[ignore = "benchmark"]`, `#[ignore = "a measurement, not a check"]`, `#[ignore = "wants XORCIST_RELAY=2 XORCIST_RELAY_COPY=1 and a process of its own"]`. Run them as `cargo test --release -p <crate> <name> -- --ignored --nocapture`. The only `[[bench]]` target is `cargo bench -p xorcist-shader` (`guard_runs`, `harness = false`, not run by CI).
- **Coverage trap**: `cargo test --workspace` never compiles `crates/xorcist-gpu/tests/replay*.rs` — they are `#![cfg(all(windows, feature = "diagnostics"))]`, and CI only type-checks them in the `--all-features` clippy step. Use `cargo test -p xorcist-gpu --features diagnostics` when touching replay.
- Before committing, assume `cargo xtask policy --staged` will run: a new `.bin`, `.png`, `.log` or any file over 640 KiB is refused, as is any long hex/base64 run. Allowed extensions are listed in `xtask/src/policy.rs:17-19`; the single exception in the tree is `crates/xorcist-formats/src/bcpack-tables.bin`, and `docs/asset-policy.md` says nothing else of that kind is accepted. A violation that lands needs a history rewrite, not a follow-up commit.

## Agent code search

Use `grepai_search` to locate behavior by description and `codegraph_explore` for Rust symbols and their call sites. Run CLI searches from this worktree and verify hits in the source.
