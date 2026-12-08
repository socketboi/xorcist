//! End-to-end: prepare, load, bind and call into a stand-in title
//! (tests/fixtures/hle-probe), without any game data.
#![cfg(windows)]

use std::ffi::{CString, c_void};
use std::os::windows::io::AsRawHandle;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use victory_loader::{
    ImportResolver, Provenance, Resolution, UnimplementedPolicy, WithTitleDlls, prepare,
    unimplemented_call_count,
};
use victory_pe::ImportSymbol;
use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
use windows_sys::Win32::System::Threading::{CreateThread, INFINITE, WaitForSingleObject};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

/// Builds the fixture into its own target dir (the outer cargo holds the
/// lock on the main one while tests run), in the outer one's scratch folder
/// for tests, so that it follows `CARGO_TARGET_DIR` like the rest of the
/// build.
fn build_probe() -> PathBuf {
    let manifest = workspace_root().join("tests/fixtures/hle-probe/Cargo.toml");
    let target = Path::new(env!("CARGO_TARGET_TMPDIR")).join("hle-probe");
    let status = Command::new(env!("CARGO"))
        .args(["build", "--locked", "--quiet", "--manifest-path"])
        .arg(&manifest)
        .arg("--target-dir")
        .arg(&target)
        .status()
        .expect("running cargo");
    assert!(status.success(), "building hle-probe failed");
    target.join("debug").join("hle_probe.dll")
}

extern "system" fn fake_xgameruntime_initialize() -> i32 {
    0x1234
}
/// Asks for the current thread, as our logging does: on a thread std is
/// still starting, that must not abort the process.
extern "system" fn fake_get_tick_count() -> u32 {
    let _ = std::thread::current().id();
    777
}
extern "system" fn fake_delayed() -> u32 {
    4242
}

struct TestResolver;

impl ImportResolver for TestResolver {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let dll = dll.to_ascii_lowercase();
        let ImportSymbol::Name { name, .. } = symbol else {
            return Resolution::Missing;
        };
        let hle = match (dll.as_str(), name.as_str()) {
            ("xgameruntime.dll", "XGameRuntimeInitialize") => {
                Some(fake_xgameruntime_initialize as *const () as usize)
            }
            ("kernel32.dll", "GetTickCount") => Some(fake_get_tick_count as *const () as usize),
            ("victory-probe-delayed.dll", "VIctoryProbeDelayed") => {
                Some(fake_delayed as *const () as usize)
            }
            ("victory-probe-missing.dll", "VIctoryProbeExitEvent") => {
                Some(exit_event as *const () as usize)
            }
            ("kernel32.dll", "ExitProcess") => Some(exit_process as *const () as usize),
            _ => None,
        };
        if let Some(address) = hle {
            return Resolution::Found {
                address,
                provenance: Provenance::Hle,
            };
        }
        host(&dll, name)
            .map(|address| Resolution::Found {
                address,
                provenance: Provenance::Host,
            })
            .unwrap_or(Resolution::Missing)
    }
}

fn host(dll: &str, name: &str) -> Option<usize> {
    let dll = CString::new(dll).ok()?;
    let name = CString::new(name).ok()?;
    // SAFETY: NUL-terminated strings; loading system DLLs into the test process.
    unsafe {
        let module = LoadLibraryA(dll.as_ptr().cast());
        if module.is_null() {
            return None;
        }
        GetProcAddress(module, name.as_ptr().cast()).map(|f| f as *const () as usize)
    }
}

#[test]
fn loads_binds_and_calls_probe() {
    let dll = build_probe();
    let original = std::fs::read(&dll).unwrap();
    let prepared = prepare(&original).unwrap();

    let imports: Vec<_> = prepared
        .info
        .imports
        .iter()
        .map(|m| m.dll.to_ascii_lowercase())
        .collect();
    assert!(
        imports.contains(&"xgameruntime.dll".to_owned()),
        "{imports:?}"
    );
    assert!(
        imports.contains(&"victory-probe-missing.dll".to_owned()),
        "{imports:?}"
    );
    assert!(
        prepared
            .info
            .delay_imports
            .iter()
            .any(|m| m.dll.eq_ignore_ascii_case("victory-probe-delayed.dll")),
        "fixture must delay-load victory-probe-delayed.dll"
    );

    let dir = tempfile::tempdir().unwrap();
    let image = victory_loader::load(&prepared, dir.path()).unwrap();

    // The "title" ships victory-probe-title.dll: any real DLL will do.
    let title_dir = tempfile::tempdir().unwrap();
    std::fs::copy(
        r"C:\Windows\System32\version.dll",
        title_dir.path().join("victory-probe-title.dll"),
    )
    .unwrap();
    let dlls =
        victory_loader::load_title_dlls(image.info(), title_dir.path(), dir.path(), &|_| true)
            .unwrap();
    let names: Vec<_> = dlls.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["victory-probe-title.dll"]);
    let resolver = WithTitleDlls {
        inner: &TestResolver,
        dlls: &dlls,
    };
    for (_, dll) in &dlls {
        dll.bind_imports(&resolver, UnimplementedPolicy::ReturnZero)
            .unwrap();
        // SAFETY: its imports are bound, and it depends on no other title DLL.
        unsafe { dll.attach() }.unwrap();
    }
    let report = image
        .bind_imports(&resolver, UnimplementedPolicy::ReturnZero)
        .unwrap();
    assert_eq!(report.title, 1);

    assert_eq!(report.hle, 4);
    assert!(report.host > 0);
    assert_eq!(report.missing.len(), 1);
    assert_eq!(report.missing[0].symbol, "VIctoryProbeNotImplemented");

    let call = |name: &str| -> usize { image.export(name).unwrap_or_else(|| panic!("{name}")) };
    // SAFETY: the exports have the signatures declared in the fixture and
    // every import they use has been bound.
    unsafe {
        let f: extern "system" fn() -> i32 = std::mem::transmute(call("probe_xgameruntime_init"));
        assert_eq!(f(), 0x1234, "console API must reach our implementation");

        let f: extern "system" fn() -> u32 = std::mem::transmute(call("probe_tick"));
        assert_eq!(f(), 777, "host API must be overridable");

        let f: extern "system" fn() -> u32 = std::mem::transmute(call("probe_pid"));
        assert_eq!(f(), std::process::id(), "host API must pass through");

        let f: extern "system" fn() -> u32 = std::mem::transmute(call("probe_title"));
        assert_ne!(f(), 0, "title DLL export must be bound");

        let f: extern "system" fn() -> u32 = std::mem::transmute(call("probe_delayed"));
        assert_eq!(f(), 4242, "delay-loaded API must be bound");

        let before = unimplemented_call_count();
        let f: extern "system" fn() -> u64 = std::mem::transmute(call("probe_missing"));
        assert_eq!(f(), 0);
        assert_eq!(unimplemented_call_count(), before + 1);

        // Once attached, every thread start reaches its TLS callback and
        // DllMain (other tests may start threads too, hence at least one).
        assert!(
            image
                .info()
                .tls
                .as_ref()
                .is_some_and(|t| !t.callback_rvas.is_empty())
        );
        image.attach().unwrap();
        let f: extern "system" fn() -> u64 = std::mem::transmute(call("probe_thread_starts"));
        let before = f();
        // A thread std starts, as our runtime's workers are: notified
        // before std sets it up, which must still find its state pristine.
        let worker = std::thread::Builder::new()
            .name("probe-worker".into())
            .spawn(|| std::thread::current().name().map(str::to_owned))
            .unwrap();
        assert_eq!(worker.join().unwrap().as_deref(), Some("probe-worker"));
        let mid = f();
        assert!(mid >> 32 > before >> 32 && mid as u32 > before as u32);
        let before = mid;
        // Starting in title code, as a title's threads do; the extra
        // argument is ignored.
        let start: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32 =
            std::mem::transmute(call("probe_pid"));
        let thread = CreateThread(
            std::ptr::null(),
            0,
            Some(start),
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
        );
        assert!(!thread.is_null());
        WaitForSingleObject(thread, INFINITE);
        CloseHandle(thread);
        let after = f();
        assert!(
            after >> 32 > before >> 32,
            "TLS callback: {before:#x} → {after:#x}"
        );
        assert!(
            after as u32 > before as u32,
            "DllMain: {before:#x} → {after:#x}"
        );
        // It has static TLS, so Windows would refuse too.
        assert_eq!(
            victory_loader::disable_thread_calls(image.base()),
            Some(false)
        );
        assert_eq!(victory_loader::disable_thread_calls(1), None);

        // `FreeLibrary`'s notice, as a failed late load sends it.
        let f: extern "system" fn() -> u32 = std::mem::transmute(call("probe_detaches"));
        assert_eq!(f(), 0);
        image.detach();
        assert_eq!(f(), 1);
        image.unload();
    }
}

#[test]
fn maps_a_title_dll_the_title_loads_itself() {
    let title_dir = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    // Any real DLL will do; it imports only host DLLs, which are not in the folder.
    std::fs::copy(
        r"C:\Windows\System32\version.dll",
        title_dir.path().join("Late.dll"),
    )
    .unwrap();
    let load = |name: &str, wanted: &dyn Fn(&str) -> bool| {
        victory_loader::load_title_dll(name, title_dir.path(), cache.path(), wanted).unwrap()
    };
    let dlls = load("LATE.DLL", &|_| true);
    let names: Vec<_> = dlls.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["late.dll"]);
    assert!(dlls[0].1.export("GetFileVersionInfoW").is_some());
    assert!(load("absent.dll", &|_| true).is_empty());
    assert!(load("late.dll", &|_| false).is_empty());
}

static EXIT_MODE: AtomicU32 = AtomicU32::new(0);
static NATIVE_CONTROL: AtomicBool = AtomicBool::new(false);
static WAITER: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
static BUSY: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
static BUSY_TICKS: AtomicU32 = AtomicU32::new(0);

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetStdHandle(which: u32) -> *mut c_void;
    fn WriteFile(file: *mut c_void, buf: *const u8, len: u32, written: *mut u32, overlapped: *mut c_void) -> i32;
}

unsafe extern "C" {
    fn atexit(callback: extern "C" fn()) -> i32;
    fn exit(code: i32) -> !;
}

extern "system" fn exit_event(event: u32) -> u32 {
    if event == 0 {
        return EXIT_MODE.load(Ordering::Relaxed);
    }
    let message: &[u8] = match (event, NATIVE_CONTROL.load(Ordering::Relaxed)) {
        (1, _) => b"CRT atexit\n",
        (2, true) => b"native detach sample 1\n",
        (3, true) => b"native detach sample 2\n",
        (4, true) => b"native detach sample 3\n",
        (2, false) => b"guest DLL TLS detach\n",
        (3, false) => b"guest DllMain detach\n",
        (4, false) => b"guest EXE TLS detach\n",
        _ => return u32::MAX,
    };
    // SAFETY: the child owns the worker handles until process exit. This is
    // a non-blocking check, including when a guest callback holds loader lock.
    let wait = [WAITER.load(Ordering::Acquire), BUSY.load(Ordering::Acquire)]
        .map(|thread| unsafe { WaitForSingleObject(thread, 0) });
    let stopped = wait == [WAIT_OBJECT_0; 2];
    write_exit_marker(if on_native_detach_stack() { b"native detach stack\n" } else { b"no native detach stack\n" });
    if event > 1 {
        use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
        let (mut start, mut now, mut frequency) = (0, 0, 0);
        // SAFETY: all counters point to live stack variables.
        unsafe {
            QueryPerformanceFrequency(&mut frequency);
            QueryPerformanceCounter(&mut start);
            let before = BUSY_TICKS.load(Ordering::Relaxed);
            while now - start < frequency / 100 {
                QueryPerformanceCounter(&mut now);
            }
            let after = BUSY_TICKS.load(Ordering::Relaxed);
            write_exit_marker(if before == after { b"busy stable\n" } else { b"busy progressed\n" });
        }
        for result in wait {
            write_exit_marker(match result {
                0 => b"handle signaled\n",
                258 => b"handle pending\n",
                u32::MAX => b"handle failed\n",
                _ => b"handle unexpected\n",
            });
        }
    }
    let state: &[u8] = if stopped { b"handles signaled: " } else { b"handles pending: " };
    for data in [state, message] {
        write_exit_marker(data);
    }
    0
}

fn on_native_detach_stack() -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    use windows_sys::Win32::System::LibraryLoader::GetModuleFileNameW;
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut frames = [std::ptr::null_mut(); 32];
    // SAFETY: the backtrace buffer has room for every requested frame.
    let count = unsafe { RtlCaptureStackBackTrace(0, frames.len() as u32, frames.as_mut_ptr(), std::ptr::null_mut()) } as usize;
    let names = [b"victory-lifecycle-".as_slice(), b"victory_lifecycle.dll".as_slice()];
    frames[..count].iter().any(|frame| {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: this queries the mapping for a return address without dereferencing it.
        if unsafe { VirtualQuery(*frame, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            return false;
        }
        let mut path = [0u16; 1024];
        // SAFETY: GetModuleFileNameW validates the handle and bounds its write to path.
        let len = unsafe { GetModuleFileNameW(info.AllocationBase, path.as_mut_ptr(), path.len() as u32) } as usize;
        names.iter().any(|name| path[..len].windows(name.len())
            .any(|part| part.iter().zip(*name).all(|(&wide, &byte)| wide == u16::from(byte))))
    })
}

fn write_exit_marker(data: &[u8]) {
    let mut written = 0;
    // SAFETY: valid stdout and message bytes. No Rust I/O lock is taken.
    unsafe { WriteFile(GetStdHandle(-11i32 as u32), data.as_ptr(), data.len() as u32, &mut written, std::ptr::null_mut()) };
}

extern "system" fn exit_process(code: u32) -> ! {
    victory_loader::exit_notices();
    // SAFETY: asks Windows to terminate this child process with the guest code.
    unsafe { windows_sys::Win32::System::Threading::ExitProcess(code) }
}

unsafe extern "system" fn native_detach(_: *mut c_void) {
    exit_event(2);
    exit_event(3);
    exit_event(4);
}

extern "C" fn arm_native_control() {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW};
    let dll = Path::new(env!("OUT_DIR")).join("victory_lifecycle.dll");
    let wide: Vec<_> = dll.as_os_str().encode_wide().chain(Some(0)).collect();
    // SAFETY: this is the build-produced DLL, late-loaded at an absolute path.
    let module = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
    assert!(!module.is_null());
    type Arm = unsafe extern "system" fn(Option<unsafe extern "system" fn(*mut c_void)>) -> i32;
    // SAFETY: the build-owned DLL exports this function with the declared ABI.
    let arm: Arm = unsafe { std::mem::transmute(GetProcAddress(module, c"victory_arm_exit_notification".as_ptr().cast()).unwrap()) };
    // SAFETY: native_detach stays valid and only makes bounded observations.
    assert_eq!(unsafe { arm(Some(native_detach)) }, 1);
}

extern "C" fn native_crt_exit() {
    exit_event(1);
}

#[test]
fn process_exit_child() {
    let Some(fixture) = std::env::var_os("VICTORY_PROBE_EXIT_EXE") else { return };
    EXIT_MODE.store(u32::from(std::env::var_os("VICTORY_PROBE_EXPLICIT_EXIT").is_some()), Ordering::Relaxed);
    let path = PathBuf::from(fixture);
    let cache = PathBuf::from(std::env::var_os("VICTORY_PROBE_EXIT_CACHE").unwrap());
    let native = std::env::var_os("VICTORY_PROBE_NATIVE_CONTROL").is_some();
    NATIVE_CONTROL.store(native, Ordering::Relaxed);
    let load = |path: &Path| {
        let prepared = prepare(&std::fs::read(path).unwrap()).unwrap();
        let image = victory_loader::load(&prepared, &cache).unwrap();
        image.bind_imports(&TestResolver, UnimplementedPolicy::Trap).unwrap();
        image
    };
    let guest = (!native).then(|| {
        let exe = load(&path);
        let dll = load(&path.with_file_name("hle_probe.dll"));
        assert!(!exe.info().is_dll() && dll.info().is_dll());
        assert!(exe.info().tls.as_ref().is_some_and(|tls| !tls.callback_rvas.is_empty()));
        (exe, dll)
    });
    let (ready, waiting) = std::sync::mpsc::channel();
    let waiter = std::thread::spawn(move || {
        ready.send(()).unwrap();
        loop { std::thread::park(); }
    });
    let (ready, running) = std::sync::mpsc::channel();
    let busy = std::thread::spawn(move || {
        ready.send(()).unwrap();
        loop { BUSY_TICKS.fetch_add(1, Ordering::Relaxed); }
    });
    waiting.recv().unwrap();
    running.recv().unwrap();
    WAITER.store(waiter.as_raw_handle(), Ordering::Release);
    BUSY.store(busy.as_raw_handle(), Ordering::Release);
    // SAFETY: the JoinHandles own these native thread handles until exit.
    assert_eq!(unsafe { WaitForSingleObject(waiter.as_raw_handle(), 0) }, 258);
    assert_eq!(unsafe { WaitForSingleObject(busy.as_raw_handle(), 0) }, 258);
    if let Some((exe, dll)) = guest {
        // SAFETY: imports of both prepared images were bound above.
        let title = unsafe { Arc::new(exe).spawn_main(vec![("hle_probe.dll".into(), dll)]) }.unwrap();
        panic!("the guest returned without completing process shutdown: {:?}", title.join());
    }
    let trigger = std::thread::spawn(|| {
        if EXIT_MODE.load(Ordering::Relaxed) == 1 {
            arm_native_control();
            // SAFETY: exit the native control process, bypassing guest code.
            unsafe { windows_sys::Win32::System::Threading::ExitProcess(23) }
        }
        // SAFETY: this fixture callback stays valid for the CRT exit table.
        assert_eq!(unsafe { atexit(arm_native_control) }, 0);
        assert_eq!(unsafe { atexit(native_crt_exit) }, 0);
        // SAFETY: exit the native control process through the same host CRT.
        unsafe { exit(17) }
    });
    panic!("native control returned without process shutdown: {:?}", trigger.join());
}

#[test]
fn prepared_guest_detaches_after_native_thread_rundown() {
    let fixture = build_probe().with_file_name("exit_probe.exe");
    let cache = tempfile::tempdir().unwrap();
    for (explicit, status) in [(false, 17), (true, 23)] {
        for native in [true, false] {
            let mut child = Command::new(std::env::current_exe().unwrap());
            child.args(["--exact", "process_exit_child", "--nocapture"])
                .env("VICTORY_PROBE_EXIT_EXE", &fixture)
                .env("VICTORY_PROBE_EXIT_CACHE", ".")
                .current_dir(cache.path())
                .env_remove("VICTORY_PROBE_EXPLICIT_EXIT")
                .env_remove("VICTORY_PROBE_NATIVE_CONTROL");
            if explicit {
                child.env("VICTORY_PROBE_EXPLICIT_EXIT", "1");
            }
            if native {
                child.env("VICTORY_PROBE_NATIVE_CONTROL", "1");
            }
            let mut child = child.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
            let deadline = Instant::now() + Duration::from_secs(15);
            while child.try_wait().unwrap().is_none() {
                if Instant::now() >= deadline {
                    child.kill().unwrap();
                    let output = child.wait_with_output().unwrap();
                    panic!("process shutdown timed out: {}", String::from_utf8_lossy(&output.stdout));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            let output = child.wait_with_output().unwrap();
            let text = String::from_utf8_lossy(&output.stdout);
            assert_eq!(output.status.code(), Some(status), "{text}\n{}", String::from_utf8_lossy(&output.stderr));
            let mut expected = Vec::new();
            if !explicit {
                expected.push("CRT atexit");
            }
            if native {
                expected.extend(["native detach sample 1", "native detach sample 2", "native detach sample 3"]);
            } else {
                expected.extend(["guest DLL TLS detach", "guest DllMain detach", "guest EXE TLS detach"]);
            }
            let events = text.lines().filter_map(|line| line.strip_prefix("handles signaled: ")
                .or_else(|| line.strip_prefix("handles pending: "))).collect::<Vec<_>>();
            assert_eq!(events, expected, "{text}");
            assert_eq!(text.lines().filter(|&line| line == "native detach stack").count(), 3, "{text}");
            assert_eq!(text.lines().filter(|&line| line == "busy stable").count(), 3, "{text}");
            assert_eq!(text.lines().filter(|&line| matches!(line, "handle pending" | "handle signaled")).count(), 6, "{text}");
            // Windows can still report WAIT_TIMEOUT for a stopped worker in
            // the first callback of the native-only control, then signal it.
            assert!(text.contains(&format!("handles signaled: {}", expected.last().unwrap())), "{text}");
        }
    }
}
