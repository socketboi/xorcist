//! xorcist.exe exports `D3D12SDKVersion` and `D3D12SDKPath` (main.rs): Windows'
//! Direct3D 12 reads them from the process's executable to load Microsoft's
//! newer runtime from `D3D12\` beside it. An executable exports nothing by
//! itself, so the linker is told to.
//!
//! Direct3D 12 reads `D3D12SDKVersion` when `d3d12.dll` is loaded. Imported the
//! usual way, it is loaded before `main` runs, so the version `main` sets from
//! the `D3D12` folder (or Windows' own, without one) came too late and every
//! start asked for 614. Loaded on its first use instead, it reads that version.
//!
//! `/EXPORT:` and `/DELAYLOAD:` are MSVC's. A GNU linker takes the same two
//! names from a module definition file, and exporting them there also keeps
//! them from `--gc-sections`; without it the executable's export directory is
//! empty, Windows never sees a version, and every start asks its own Direct3D
//! 12 for shader model 6.6 — which Windows 10's stops at 6.5, so the game is
//! refused before a frame is drawn. `d3d12.dll` is imported the usual way
//! there: loaded before `main`, it reads the 614 the static starts with, which
//! is the version the `D3D12` folder holds.
use std::{env, fs, path::{Path, PathBuf}, process::Command};

fn resource_compiler() -> Option<PathBuf> {
    if let Some(path) = env::var_os("XORCIST_RC") {
        return Some(path.into());
    }
    if let Some(path) = env::var_os("PATH").and_then(|path| {
        env::split_paths(&path).map(|p| p.join("rc.exe")).find(|p| p.is_file())
    }) {
        return Some(path);
    }
    let sdk = env::var_os("WindowsSdkDir").map(PathBuf::from).or_else(|| {
        env::var_os("ProgramFiles(x86)").map(|root| PathBuf::from(root).join("Windows Kits/10"))
    })?;
    fs::read_dir(sdk.join("bin")).ok()?.filter_map(Result::ok)
        .map(|entry| entry.path().join("x64/rc.exe"))
        .filter(|path| path.is_file()).max()
}

fn embed_windows_resources() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows")
        || env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("msvc") {
        return;
    }
    for key in ["XORCIST_ICON", "XORCIST_RC", "WindowsSdkDir", "ProgramFiles(x86)", "PATH"] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    println!("cargo:rerun-if-changed=build.rs");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    let icon = windows_icon(&out);
    let version = env!("CARGO_PKG_VERSION");
    let numeric = concat!(env!("CARGO_PKG_VERSION_MAJOR"), ",", env!("CARGO_PKG_VERSION_MINOR"),
        ",", env!("CARGO_PKG_VERSION_PATCH"), ",0");
    let mut script = format!(r#"
1 VERSIONINFO
 FILEVERSION {numeric}
 PRODUCTVERSION {numeric}
 FILEFLAGSMASK 0x3fL
 FILEFLAGS 0
 FILEOS 0x40004L
 FILETYPE 0x1L
BEGIN
    BLOCK "StringFileInfo"
    BEGIN
        BLOCK "040904b0"
        BEGIN
            VALUE "ProductName", "xorcist\0"
            VALUE "FileDescription", "xorcist command-line application\0"
            VALUE "FileVersion", "{version}\0"
            VALUE "ProductVersion", "{version}\0"
            VALUE "InternalName", "xorcist\0"
            VALUE "OriginalFilename", "xorcist.exe\0"
            VALUE "LegalCopyright", "Xorcist contributors and upstream authors (see README and Git history)\0"
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x409, 1200
    END
END
"#);
    let path = icon.to_str().expect("UTF-8 icon path").replace('\\', "\\\\");
    script.push_str(&format!("101 ICON \"{path}\"\n102 ICON \"{path}\"\n"));
    let source = out.join("xorcist.rc");
    let compiled = out.join("xorcist.res");
    fs::write(&source, script).expect("write Xorcist resource script");
    let compiler = resource_compiler().expect("Windows SDK rc.exe not found. Set XORCIST_RC to its path.");
    let status = Command::new(compiler).arg("/nologo").arg("/c").arg("65001").arg("/fo").arg(&compiled).arg(&source)
        .status().expect("start Windows SDK resource compiler");
    assert!(status.success(), "Windows SDK resource compiler failed: {status}");
    println!("cargo:rustc-link-arg-bin=xorcist={}", compiled.display());
}

fn windows_icon(out: &Path) -> PathBuf {
    let source = env::var_os("XORCIST_ICON").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/xorcist.ico"),
        PathBuf::from,
    );
    println!("cargo:rerun-if-changed={}", source.display());
    let path = out.join("xorcist.ico");
    fs::copy(&source, &path).unwrap_or_else(|error| panic!("read icon {}: {error}", source.display()));
    path
}

fn main() {
    match std::env::var("CARGO_CFG_TARGET_ENV").as_deref() {
        Ok("msvc") => {
            // The unoptimized Clap command tree exceeds the default PE stack.
            println!("cargo:rustc-link-arg-bins=/STACK:4194304");
            println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
            println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
            println!("cargo:rustc-link-arg-bins=/DELAYLOAD:d3d12.dll");
            println!("cargo:rustc-link-arg-bins=delayimp.lib");
            embed_windows_resources();
        }
        _ => {
            let out = std::env::var("OUT_DIR").expect("cargo sets OUT_DIR");
            let def = std::path::Path::new(&out).join("xorcist-exports.def");
            std::fs::write(&def, "EXPORTS\nD3D12SDKVersion DATA\nD3D12SDKPath DATA\n")
                .expect("the .def is written into OUT_DIR");
            println!("cargo:rustc-link-arg-bins={}", def.display());
        }
    }
}
