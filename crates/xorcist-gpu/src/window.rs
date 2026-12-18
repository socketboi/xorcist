//! Branding for the HWND that presents the title. Its owner thread applies
//! the caption and icon without holding up the presentation queue.

use std::sync::OnceLock;
use windows_sys::Win32::Foundation::{HWND, LPARAM, WPARAM};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::WindowsAndMessaging as wm;
use windows_sys::core::{PCWSTR, w};

pub const CAPTION: PCWSTR = w!("xorcist");
pub const TITLE_PROC: PCWSTR = w!("xorcist.wndproc");

/// Shared large and small icons from separate group resources. Windows
/// caches a shared image by resource, so each size needs its own group.
pub fn icon(small: bool) -> wm::HICON {
    static ICONS: OnceLock<[usize; 2]> = OnceLock::new();
    let icons = ICONS.get_or_init(|| {
        // SAFETY: the executable stays mapped. The resource numbers are
        // encoded as MAKEINTRESOURCEW, and Windows owns the shared handles.
        unsafe {
            let instance = GetModuleHandleW(std::ptr::null());
            [(101usize, wm::SM_CXICON, wm::SM_CYICON), (102, wm::SM_CXSMICON, wm::SM_CYSMICON)]
                .map(|(id, x, y)| {
                    wm::LoadImageW(instance, id as PCWSTR, wm::IMAGE_ICON,
                        wm::GetSystemMetrics(x), wm::GetSystemMetrics(y), wm::LR_SHARED) as usize
                })
        }
    });
    icons[usize::from(small)] as wm::HICON
}

pub fn brand_message() -> u32 {
    static MESSAGE: OnceLock<u32> = OnceLock::new();
    // SAFETY: a static NUL-terminated name shared with the lifecycle hook.
    *MESSAGE.get_or_init(|| unsafe { wm::RegisterWindowMessageW(w!("Xorcist.Presenter.Brand")) })
}

pub(crate) fn brand_title_window(hwnd: HWND) {
    // SAFETY: this is a window of this process. The posted message has no payload.
    if unsafe { !wm::GetPropW(hwnd, TITLE_PROC).is_null() } {
        let message = brand_message();
        if message != 0 && unsafe { wm::PostMessageW(hwnd, message, 0, 0) } != 0 {
            return;
        }
    }
    // Windows created without the lifecycle hook still receive the branding.
    // Send from our own thread so an unresponsive title cannot block Present.
    let window = hwnd as usize;
    let _ = std::thread::Builder::new().name("window branding".into()).spawn(move || {
        let hwnd = window as HWND;
        // SAFETY: check the owning process before sending. The caption and
        // shared icons outlive the messages, including a timed-out send.
        unsafe {
            let mut process = 0;
            wm::GetWindowThreadProcessId(hwnd, &mut process);
            if process != std::process::id() {
                return;
            }
            let flags = wm::SMTO_ABORTIFHUNG | wm::SMTO_ERRORONEXIT;
            wm::SendMessageTimeoutW(hwnd, wm::WM_SETTEXT, 0, CAPTION as LPARAM, flags, 250, std::ptr::null_mut());
            for (small, kind) in [(false, wm::ICON_BIG), (true, wm::ICON_SMALL)] {
                let icon = icon(small);
                if !icon.is_null() {
                    wm::SendMessageTimeoutW(hwnd, wm::WM_SETICON, kind as WPARAM, icon as LPARAM, flags, 250, std::ptr::null_mut());
                }
            }
        }
    });
}
