//! Stand-in Xbox executable for the loader's normal process exit paths.
#![no_main]

use std::ffi::c_void;

#[link(name = "victory-probe-missing", kind = "raw-dylib")]
unsafe extern "system" {
    fn VIctoryProbeExitEvent(event: u32) -> u32;
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn ExitProcess(code: u32) -> !;
}

unsafe extern "C" {
    fn atexit(callback: extern "C" fn()) -> i32;
    fn exit(code: i32) -> !;
}

extern "C" fn on_exit() {
    // SAFETY: this fixture import is bound by the loader test.
    unsafe { VIctoryProbeExitEvent(1) };
}

unsafe extern "system" fn tls(_: *mut c_void, reason: u32, reserved: *mut c_void) {
    if reason == 0 && !reserved.is_null() {
        // SAFETY: this fixture import is bound by the loader test.
        unsafe { VIctoryProbeExitEvent(4) };
    }
}

#[used]
#[unsafe(link_section = ".CRT$XLB")]
static CALLBACK: unsafe extern "system" fn(*mut c_void, u32, *mut c_void) = tls;

#[unsafe(no_mangle)]
extern "C" fn main() -> i32 {
    // SAFETY: keeps the TLS callback section and registers our CRT callback.
    unsafe { std::ptr::from_ref(&CALLBACK).read_volatile() };
    if unsafe { atexit(on_exit) } != 0 {
        return 42;
    }
    // SAFETY: the fixture import selects the requested process exit route.
    if unsafe { VIctoryProbeExitEvent(0) } == 1 {
        unsafe { ExitProcess(23) }
    } else {
        unsafe { exit(17) }
    }
}
