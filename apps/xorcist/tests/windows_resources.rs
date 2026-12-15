//! Verify the resources of the shipped executable rather than the test harness.
#![cfg(all(windows, target_env = "msvc"))]

use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use windows_sys::Win32::Foundation::FreeLibrary;
use windows_sys::Win32::System::LibraryLoader::{
    FindResourceW, LOAD_LIBRARY_AS_DATAFILE, LOAD_LIBRARY_AS_IMAGE_RESOURCE, LoadLibraryExW,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{DestroyIcon, IMAGE_ICON, LoadImageW, RT_GROUP_ICON};

#[test]
fn executable_has_large_and_small_window_icons() {
    let path = Path::new(env!("CARGO_BIN_EXE_xorcist"));
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: map the executable as a resource file. No code is run.
    unsafe {
        let module = LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(),
            LOAD_LIBRARY_AS_DATAFILE | LOAD_LIBRARY_AS_IMAGE_RESOURCE);
        assert!(!module.is_null(), "cannot map {}", path.display());
        let present = [(101usize, 32), (102, 16)].map(|(id, size)| {
            let resource = id as *const u16;
            let group = FindResourceW(module, resource, RT_GROUP_ICON);
            let image = LoadImageW(module, resource, IMAGE_ICON, size, size, 0);
            let loaded = !image.is_null();
            if loaded {
                DestroyIcon(image);
            }
            !group.is_null() && loaded
        });
        FreeLibrary(module);
        assert_eq!(present, [true, true], "missing large or small icon in {}", path.display());
    }
}
