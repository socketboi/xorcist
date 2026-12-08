//! Loads the build-owned DLL as the last native module involved in starting
//! normal process shutdown. Its entry point forwards the Windows notification.

use std::ffi::{OsString, c_void};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::ptr::null_mut;
use std::sync::OnceLock;

use anyhow::{Context, Result, bail, ensure};
use windows_sys::Win32::Foundation::FreeLibrary;
use windows_sys::Win32::Storage::FileSystem::{FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_READ};
use windows_sys::Win32::System::LibraryLoader::{
    GetModuleHandleW, GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
};

type Notify = unsafe extern "system" fn(*mut c_void);
type Arm = unsafe extern "system" fn(Option<Notify>) -> i32;

fn image() -> Result<&'static [u8]> {
    #[cfg(target_arch = "x86_64")]
    { Ok(include_bytes!(concat!(env!("OUT_DIR"), "/victory_lifecycle.dll"))) }
    #[cfg(not(target_arch = "x86_64"))]
    bail!("guest execution requires an x86-64 Windows host");
}

struct Staged {
    path: PathBuf,
    // Keep the verified bytes protected from writes and deletion until exit.
    _file: File,
}

static STAGED: OnceLock<Staged> = OnceLock::new();

pub(crate) fn stage(dir: &Path) -> Result<()> {
    if STAGED.get().is_some() {
        return Ok(());
    }
    let image = image()?;
    let dir = if dir.as_os_str().is_empty() { Path::new(".") } else { dir };
    let dir = dir.canonicalize().with_context(|| format!("resolving {}", dir.display()))?;
    victory_core::ensure_outside_repo(&dir)?;
    let name = format!("victory-lifecycle-{}.dll", blake3::hash(image).to_hex());
    let path = dir.join(name);
    reject_redirection(&path)?;
    crate::publish::write_if_changed(&path, image)
        .with_context(|| format!("staging Windows lifecycle DLL {}", path.display()))?;
    let file = OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(&path)
        .with_context(|| format!("pinning Windows lifecycle DLL {}", path.display()))?;
    // The full image is small. Reading a byte beyond the expected size also
    // rejects appended data without allocating according to the file size.
    let mut bytes = Vec::with_capacity(image.len() + 1);
    (&file).take(image.len() as u64 + 1).read_to_end(&mut bytes)?;
    ensure!(bytes == image, "the pinned Windows lifecycle DLL differs from its build bytes");
    let _ = STAGED.set(Staged { path, _file: file });
    Ok(())
}

fn reject_redirection(path: &Path) -> Result<()> {
    let exe = std::env::current_exe().context("getting the Xorcist executable path")?;
    let name = path.file_name().context("lifecycle DLL has no file name")?;
    let mut local = OsString::from(exe.as_os_str());
    local.push(".local");
    let local = PathBuf::from(local);
    // A DotLocal override may select either an executable sibling or a DLL
    // inside the .local directory even with a fully qualified LoadLibrary path.
    let local_dir = match local.metadata() {
        Ok(metadata) => metadata.is_dir(),
        Err(error) if error.kind() == ErrorKind::NotFound => false,
        Err(error) => return Err(error).with_context(|| format!("checking {}", local.display())),
    };
    let sibling = exe.with_file_name(name);
    let nested = local.join(name);
    for candidate in std::iter::once(sibling).chain(local_dir.then_some(nested)) {
        match candidate.symlink_metadata() {
            Ok(_) => bail!("Windows lifecycle DLL redirection would use {}", candidate.display()),
            Err(error) if error.kind() == ErrorKind::NotFound => (),
            Err(error) => return Err(error).with_context(|| format!("checking {}", candidate.display())),
        }
    }
    Ok(())
}

pub(crate) fn arm(callback: Notify) -> Result<()> {
    let staged = STAGED.get().context("Windows lifecycle DLL was not staged")?;
    reject_redirection(&staged.path)?;
    let path: Vec<u16> = staged.path.as_os_str().encode_wide().chain(Some(0)).collect();
    // SAFETY: the path is absolute and NUL-terminated. No earlier load may
    // precede the dependencies which guest callbacks need during detach.
    ensure!(unsafe { GetModuleHandleW(path.as_ptr()) }.is_null(), "Windows lifecycle DLL was loaded early");
    // SAFETY: the exact build image was verified and pinned before title code
    // ran. The image imports nothing and its entry point only acts on detach.
    let module = unsafe { LoadLibraryExW(path.as_ptr(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
    if module.is_null() {
        return Err(std::io::Error::last_os_error()).context("loading the Windows lifecycle DLL");
    }
    // SAFETY: this export and its ABI belong to the build-owned image above.
    let armed = unsafe {
        GetProcAddress(module, c"victory_arm_exit_notification".as_ptr().cast()).is_some_and(|entry| {
            let install: Arm = std::mem::transmute(entry);
            install(Some(callback)) != 0
        })
    };
    if !armed {
        // SAFETY: this load is its only reference and no callback was installed.
        unsafe { FreeLibrary(module) };
        bail!("arming the Windows lifecycle DLL failed");
    }
    Ok(())
}
