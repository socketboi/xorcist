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
            VALUE "ProductName", "Xorcist\0"
            VALUE "FileDescription", "Xorcist command-line application\0"
            VALUE "FileVersion", "{version}\0"
            VALUE "ProductVersion", "{version}\0"
            VALUE "InternalName", "xorcist\0"
            VALUE "OriginalFilename", "xorcist.exe\0"
            VALUE "LegalCopyright", "Xorcist and VIctory contributors (see Git history)\0"
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x409, 1200
    END
END
"#);
    let path = icon.to_str().expect("UTF-8 icon path").replace('\\', "\\\\");
    script.push_str(&format!("101 ICON \"{path}\"\n"));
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
    let local_icon = PathBuf::from("../../assets/xorcist.ico");
    let custom = env::var_os("XORCIST_ICON").map(PathBuf::from);
    let source = custom.as_deref().unwrap_or(&local_icon);
    println!("cargo:rerun-if-changed={}", source.display());
    let path = out.join("xorcist.ico");
    if custom.is_some() || source.is_file() {
        fs::copy(source, &path).unwrap_or_else(|error| panic!("read icon {}: {error}", source.display()));
    } else {
        fs::write(&path, default_icon()).expect("write generated Xorcist icon");
    }
    path
}

// Generate the project's X monogram as 32-bit ICO frames. Explorer can select
// a frame for the display scale, while a clean build needs only source files.
fn default_icon() -> Vec<u8> {
    let sizes = [16u32, 24, 32, 48, 64, 128, 256];
    let mut icon = vec![0, 0, 1, 0, sizes.len() as u8, 0];
    let mut offset = 6 + sizes.len() as u32 * 16;
    for size in sizes {
        let mask_stride = size.div_ceil(32) * 4;
        let length = 40 + size * (size * 4 + mask_stride);
        icon.extend([size as u8, size as u8, 0, 0, 1, 0, 32, 0]);
        icon.extend(length.to_le_bytes());
        icon.extend(offset.to_le_bytes());
        offset += length;
    }
    for size in sizes {
        let mask_stride = size.div_ceil(32) * 4;
        for field in [40, size, size * 2, 1 | (32 << 16), 0, size * size * 4, 0, 0, 0, 0] {
            icon.extend(field.to_le_bytes());
        }
        let mask_start = icon.len() + (size * size * 4) as usize;
        let mut mask = vec![0; (mask_stride * size) as usize];
        for y in 0..size {
            for x in 0..size {
                let px = (x as f32 + 0.5) / size as f32;
                let py = (y as f32 + 0.5) / size as f32;
                let u = (px - 0.5).abs();
                let v = (py - 0.5).abs();
                let corner = (u - 0.33).max(0.0).hypot((v - 0.33).max(0.0));
                let pixel = if corner > 0.14 {
                    mask[(y * mask_stride + x / 8) as usize] |= 0x80 >> (x % 8);
                    [0, 0, 0, 0]
                } else if u.max(v) <= 0.30 && (px - py).abs() <= 0.10 {
                    [164, 244, 79, 255]
                } else if u.max(v) <= 0.30 && (px + py - 1.0).abs() <= 0.10 {
                    [113, 204, 48, 255]
                } else {
                    [36, 24, 16, 255]
                };
                icon.extend(pixel);
            }
        }
        debug_assert_eq!(icon.len(), mask_start);
        icon.extend(mask);
    }
    icon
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
