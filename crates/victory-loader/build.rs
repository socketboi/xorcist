//! Builds the host lifecycle DLL with the same pinned Rust toolchain as the
//! loader. Its only link inputs are Rust code and the target's core library.

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let source = "src/lifecycle_dll.rs";
    println!("cargo:rerun-if-changed={source}");
    let target_os = env::var("CARGO_CFG_TARGET_OS").expect("Cargo target OS");
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").expect("Cargo target architecture");
    if target_os != "windows" || target_arch != "x86_64" {
        return;
    }

    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo output directory"));
    let status = Command::new(env::var_os("RUSTC").expect("Cargo Rust compiler"))
        .args([
            // A standalone AMD64 PE is ABI-compatible with x64 Windows
            // callers linked by either MSVC or GNU.
            "--target", "x86_64-pc-windows-msvc",
            "--edition=2024",
            "--crate-name=victory_lifecycle",
            "--crate-type=cdylib",
            "-Cpanic=abort",
            "-Copt-level=s",
            "-Clinker=rust-lld",
            "-Clink-arg=/NODEFAULTLIB",
            "-Clink-arg=/ENTRY:victory_lifecycle_entry",
            "-Clink-arg=/Brepro",
            "-Dwarnings",
            "-o",
        ])
        .arg(out.join("victory_lifecycle.dll"))
        .arg(source)
        .status()
        .expect("running rustc for the lifecycle DLL");
    assert!(status.success(), "building the lifecycle DLL failed: {status}");
}
