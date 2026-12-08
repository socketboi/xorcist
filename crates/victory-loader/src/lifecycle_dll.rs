//! Windows calls this DLL on normal process shutdown, after it ends the other
//! threads. The launcher can supply a callback before it enters `ExitProcess`.
//! This image has no imports and does no work of its own under the loader lock.

#![no_std]

use core::ffi::c_void;
use core::ptr::null_mut;
use core::sync::atomic::{AtomicPtr, Ordering};

type Notify = unsafe extern "system" fn(*mut c_void);

const DLL_PROCESS_DETACH: u32 = 0;
static CALLBACK: AtomicPtr<c_void> = AtomicPtr::new(null_mut());

/// Registers the callback once.
///
/// # Safety
/// The callback must remain valid until process shutdown and may only call
/// code that is safe under the Windows loader lock.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn victory_arm_exit_notification(callback: Option<Notify>) -> i32 {
    let Some(callback) = callback else {
        return 0;
    };
    let installed = CALLBACK.compare_exchange(
        null_mut(),
        callback as *mut c_void,
        Ordering::Release,
        Ordering::Relaxed,
    );
    i32::from(installed.is_ok())
}

/// DLL entry point called by the Windows loader. A non-null `reserved`
/// distinguishes process termination from ordinary DLL unload.
#[unsafe(no_mangle)]
pub extern "system" fn victory_lifecycle_entry(_: *mut c_void, reason: u32, reserved: *mut c_void) -> i32 {
    if reason == DLL_PROCESS_DETACH && !reserved.is_null() {
        let callback = CALLBACK.swap(null_mut(), Ordering::Acquire);
        if !callback.is_null() {
            // SAFETY: the registration function only publishes a Notify function pointer.
            let notify: Notify = unsafe { core::mem::transmute(callback) };
            // SAFETY: registration requires this callback to be valid at process detach.
            unsafe { notify(reserved) };
        }
    }
    1
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // Both entry points use only primitive operations. Any panic is a fatal error.
    // SAFETY: raises an illegal instruction to end execution.
    unsafe { core::arch::asm!("ud2", options(noreturn, nomem, nostack)) }
}
