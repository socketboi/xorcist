//! Thread notices for title images. The prepared copies have no entry point
//! and no TLS callbacks, so the Windows loader tells them nothing when a
//! thread starts or ends. Our own TLS callback, which Windows calls on every
//! thread of the process whoever created it (title, host CRT or our
//! runtime), passes each notice on to every attached image: its TLS
//! callbacks, then a DLL's `DllMain`.

use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::{DLL_PROCESS_DETACH, LoadedImage};

const DLL_THREAD_ATTACH: u32 = 2;
const DLL_THREAD_DETACH: u32 = 3;

struct Mapped {
    image: Arc<LoadedImage>,
    /// Non-zero after `DLL_PROCESS_ATTACH`, in order of successful attachment.
    attach_order: Arc<AtomicU32>,
    /// `DisableThreadLibraryCalls`: no more `DllMain` thread notices.
    quiet: bool,
}

/// Every title image we mapped, in load order.
static IMAGES: Mutex<Vec<Mapped>> = Mutex::new(Vec::new());
static NEXT_ATTACHMENT: AtomicU32 = AtomicU32::new(1);

fn images() -> std::sync::MutexGuard<'static, Vec<Mapped>> {
    IMAGES.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn mapped(image: &LoadedImage) {
    // SAFETY: reads our own static, so the linker keeps it (and its section).
    unsafe { std::ptr::from_ref(&ON_THREAD).read_volatile() };
    let image = Arc::new(image.clone());
    let mut images = images();
    images.retain(|m| m.image.base() != image.base());
    images.push(Mapped {
        image,
        attach_order: Arc::new(AtomicU32::new(0)),
        quiet: false,
    });
}

/// Its `DLL_PROCESS_ATTACH` is done. The list keeps attach order, which is
/// the Windows loader's initialisation order.
pub(crate) fn attached(base: usize) {
    let mut images = images();
    if let Some(i) = images.iter().position(|m| m.image.base() == base) {
        let m = images.remove(i);
        m.attach_order.store(NEXT_ATTACHMENT.fetch_add(1, Ordering::Relaxed), Ordering::Release);
        images.push(m);
    }
}

/// Stage the exact build image before executing any guest code. The actual
/// Windows load is late, so guest detach still sees earlier native DLLs.
pub(crate) fn prepare_exit(dir: &Path) -> anyhow::Result<()> {
    crate::lifecycle::stage(dir)?;
    static AT_EXIT: OnceLock<i32> = OnceLock::new();
    // SAFETY: registers a function with the host CRT's exit table, before the
    // guest can register its own handlers. CRT exit runs them first.
    let status = AT_EXIT.get_or_init(|| unsafe { atexit(arm_process_detach) });
    anyhow::ensure!(*status == 0, "registering the process exit callback failed");
    Ok(())
}

pub(crate) fn ensure_attaching() -> anyhow::Result<()> {
    anyhow::ensure!(!EXITING.load(Ordering::Acquire), "attaching a title image during process shutdown");
    Ok(())
}

/// The base of the title image `address` lies in, if it lies in one: the
/// sampling profiler's title threads, and its title frames, which have no
/// symbols.
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) fn title_image_at(address: usize) -> Option<usize> {
    images()
        .iter()
        .map(|m| (m.image.base(), m.image.info().size_of_image as usize))
        .find(|&(base, size)| address >= base && address - base < size)
        .map(|(base, _)| base)
}

pub(crate) fn detached(base: usize) {
    if let Some(m) = images().iter().find(|m| m.image.base() == base) {
        m.attach_order.store(0, Ordering::Release);
    }
}

unsafe extern "C" {
    fn atexit(f: extern "C" fn()) -> i32;
}

/// Set once the process is ending: no more thread notices.
static EXITING: AtomicBool = AtomicBool::new(false);

struct ExitImage {
    image: Arc<LoadedImage>,
    attach_order: Arc<AtomicU32>,
}

static DETACH_IMAGES: OnceLock<Vec<ExitImage>> = OnceLock::new();

/// Prepare the guest notifications while host threads and their locks are
/// still usable. Native ExitProcess will end the other threads itself.
extern "C" fn arm_process_detach() {
    static ARM: OnceLock<()> = OnceLock::new();
    ARM.get_or_init(|| {
        EXITING.store(true, Ordering::Release);
        #[cfg(feature = "diagnostics")]
        crate::sampler::finish();
        let detach = DETACH_IMAGES.get_or_init(|| {
            images().iter().map(|m| ExitImage {
                image: m.image.clone(),
                attach_order: m.attach_order.clone(),
            }).collect()
        });
        if !detach.is_empty() && let Err(error) = crate::lifecycle::arm(process_detach) {
            tracing::error!(%error, "could not arm guest process detach");
            std::process::abort();
        }
    });
}

/// Called by the native loader after it ends the other threads. This code
/// must neither allocate nor take locks, which an ended thread may still hold.
unsafe extern "system" fn process_detach(reserved: *mut c_void) {
    let Some(images) = DETACH_IMAGES.get() else { return };
    for dll in [true, false] {
        while let Some((_, entry)) = images.iter()
            .filter(|entry| entry.image.info().is_dll() == dll)
            .map(|entry| (entry.attach_order.load(Ordering::Acquire), entry))
            .filter(|(order, _)| *order != 0)
            .max_by_key(|(order, _)| *order)
        {
            entry.attach_order.store(0, Ordering::Release);
            // SAFETY: this attach order is published only after the guest's
            // imports were bound and its process attach returned successfully.
            unsafe { entry.image.notify(DLL_PROCESS_DETACH, true, reserved) };
        }
    }
}

/// Arm the same guest notification on the HLE ExitProcess path, which skips
/// the CRT atexit table. The caller still passes the guest code to Windows.
pub fn exit_notices() {
    arm_process_detach();
}

pub(crate) fn unmapped(base: usize) {
    let mut images = images();
    if let Some(index) = images.iter().position(|m| m.image.base() == base) {
        images.remove(index).attach_order.store(0, Ordering::Release);
    }
}

/// `DisableThreadLibraryCalls` for a title image; `None` if `base` is not
/// one. Fails, as on Windows, for an image with static TLS.
pub fn disable_thread_calls(base: usize) -> Option<bool> {
    let mut images = images();
    let m = images.iter_mut().find(|m| m.image.base() == base)?;
    if m.image.info().tls.is_some() {
        return Some(false);
    }
    m.quiet = true;
    Some(true)
}

/// Windows calls every pointer between the CRT's markers `.CRT$XLA` and
/// `.CRT$XLZ`; `XLAV` sorts ahead of the usual `XLB`, so ours runs before
/// any other callback linked into the exe.
#[used]
#[unsafe(link_section = ".CRT$XLAV")]
static ON_THREAD: unsafe extern "system" fn(*mut c_void, u32, *mut c_void) = on_thread;

unsafe extern "system" fn on_thread(_: *mut c_void, reason: u32, _: *mut c_void) {
    if reason != DLL_THREAD_ATTACH && reason != DLL_THREAD_DETACH {
        return;
    }
    if EXITING.load(Ordering::SeqCst) {
        return; // our exit watchdog, or threads ending with the process
    }
    // A snapshot: title code may map and attach another DLL from here.
    let notify: Vec<_> = images()
        .iter()
        .filter(|m| m.attach_order.load(Ordering::Acquire) != 0)
        .map(|m| (m.image.clone(), !m.quiet))
        .collect();
    if notify.is_empty() {
        return;
    }
    // Rust's std sets its threads up after this callback and aborts the
    // process if their per-thread state was touched first (the current
    // thread's id, which our logging asks for when title code calls us).
    // That state is put back as the thread started.
    let saved = (reason == DLL_THREAD_ATTACH && started_by_rust()).then(OwnTls::save);
    // Starts in load order, ends in reverse, as the Windows loader does.
    let notify_one = |(image, dll_main): &(Arc<LoadedImage>, bool)| {
        // SAFETY: attached images have their imports bound.
        unsafe { image.notify(reason, *dll_main, std::ptr::null_mut()) };
    };
    if reason == DLL_THREAD_ATTACH {
        notify.iter().for_each(notify_one);
    } else {
        notify.iter().rev().for_each(notify_one);
    }
    if let Some(saved) = saved {
        saved.restore();
    }
}

/// Our own image's static TLS block on this thread (Rust's std keeps its
/// per-thread state there), as copied before title code ran.
struct OwnTls {
    block: *mut u8,
    saved: Vec<u8>,
}

/// The TLS directory the linker emits for our image (the CRT's symbol).
#[repr(C)]
struct TlsDirectory {
    start: usize,
    end: usize,
    index: *const u32,
    callbacks: usize,
    zero_fill: u32,
    characteristics: u32,
}

unsafe extern "C" {
    static _tls_used: TlsDirectory;
}

impl OwnTls {
    fn save() -> OwnTls {
        let array: *const *mut u8;
        // SAFETY: reads TEB.ThreadLocalStoragePointer; the directory is our
        // image's, and Windows set up its block on this thread before
        // calling TLS callbacks.
        let (block, len) = unsafe {
            std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly));
            let dir = &raw const _tls_used;
            let block = *array.add((*dir).index.read() as usize);
            (block, (*dir).end - (*dir).start + (*dir).zero_fill as usize)
        };
        // SAFETY: the block is `len` bytes, live for the thread's life.
        let saved = unsafe { std::slice::from_raw_parts(block, len) }.to_vec();
        OwnTls { block, saved }
    }

    fn restore(self) {
        // SAFETY: the same block on the same thread, no reference to it held.
        unsafe { std::ptr::copy_nonoverlapping(self.saved.as_ptr(), self.block, self.saved.len()) };
    }
}

/// Whether Rust's std started this thread (its start routine is in our
/// exe): the title's main thread and our runtime's workers, which run
/// title callbacks.
fn started_by_rust() -> bool {
    // SAFETY: the calling thread's pseudo handle.
    starts_in(unsafe { windows_sys::Win32::System::Threading::GetCurrentThread() }, c"")
}

/// Whether `thread`'s start routine lies in the module named `module`
/// (empty: our exe).
fn starts_in(thread: windows_sys::Win32::Foundation::HANDLE, module: &std::ffi::CStr) -> bool {
    use windows_sys::Wdk::System::Threading::{
        NtQueryInformationThread, ThreadQuerySetWin32StartAddress,
    };
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleHandleA, GetModuleHandleExW,
    };

    let mut start = 0usize;
    // SAFETY: writes one pointer-sized start address.
    let status = unsafe {
        NtQueryInformationThread(
            thread,
            ThreadQuerySetWin32StartAddress,
            (&raw mut start).cast(),
            size_of::<usize>() as u32,
            std::ptr::null_mut(),
        )
    };
    let mut found = std::ptr::null_mut();
    let name = if module.is_empty() {
        std::ptr::null()
    } else {
        module.as_ptr().cast()
    };
    // SAFETY: looks up the module containing an address, taking no reference.
    status == 0
        && unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                start as *const u16,
                &mut found,
            )
        } != 0
        // SAFETY: a module handle by name (or our exe's); no reference taken.
        && found == unsafe { GetModuleHandleA(name) }
}
