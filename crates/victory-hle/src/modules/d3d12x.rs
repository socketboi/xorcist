//! `d3d12_xs.dll`: virtual memory setup, device creation, root signature
//! serialization, the interface ids titles import as data, and the debug
//! and cache entry points. The device and everything it creates live in
//! `victory-gpu`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

use victory_gpu::device;
use victory_gpu::object::{HRESULT, Iid, Object, guid};

use crate::{HleExport, HleModule};

/// Hands the device the title's general allocator (`XMemAlloc`, which
/// honours the title's hooks) for resource memory, before it is made.
fn prepare_device() {
    victory_gpu::resource::use_allocator(super::xmem::XMemAlloc, super::xmem::XMemFree, super::xmem::observes_allocations);
    victory_gpu::resource::use_page_mapper(super::xmem::map_page_batch);
    #[cfg(windows)]
    victory_gpu::on_failure(host_gpu_failed);
}

/// `D3D12XboxCreateDevice(adapter, parameters, iid, out)`.
extern "system" fn create_device(
    adapter: *const c_void,
    parameters: *const u32,
    iid: *const Iid,
    out: *mut *const Object,
) -> HRESULT {
    prepare_device();
    device::create(adapter, parameters, iid, out)
}

/// `D3D12CreateDevice(adapter, minimum feature level, iid, out)`: the same
/// device, without creation parameters.
extern "system" fn create_device_with_level(
    adapter: *const c_void,
    minimum: u32,
    iid: *const Iid,
    out: *mut *const Object,
) -> HRESULT {
    prepare_device();
    device::create_with_level(adapter, minimum, iid, out)
}

const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const S_OK: HRESULT = 0;

/// `D3D12GetDebugInterface(iid, out)`: there is no debug layer (no
/// `ID3D12Debug` or other debug object), so no interface is handed out.
extern "system" fn get_debug_interface(iid: *const Iid, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        // SAFETY: the title passes room for a pointer.
        unsafe { out.write(std::ptr::null_mut()) };
    }
    // SAFETY: the title passes an id (null tolerated).
    let iid = unsafe { iid.as_ref() }.map(victory_gpu::object::guid_text);
    tracing::info!(?iid, "D3D12GetDebugInterface: no debug layer");
    E_NOINTERFACE
}

/// What `D3D12XboxSetProcessDebugFlags` was last given.
static DEBUG_FLAGS: AtomicU32 = AtomicU32::new(0);

/// `D3D12XboxSetProcessDebugFlags(flags)`: kept for
/// `D3D12XboxGetProcessDebugFlags`. None of them changes what we do: there
/// is no validation layer, instrumentation or null GPU here (logged).
extern "system" fn set_process_debug_flags(flags: u32) -> HRESULT {
    DEBUG_FLAGS.store(flags, Ordering::Relaxed);
    if flags != 0 {
        tracing::warn!(
            flags = format_args!("{flags:#x}"),
            "D3D12 process debug flags kept but not acted on (no debug layer)"
        );
    }
    S_OK
}

/// `D3D12XboxGetProcessDebugFlags()`.
extern "system" fn get_process_debug_flags() -> u32 {
    DEBUG_FLAGS.load(Ordering::Relaxed)
}

/// `D3D12XboxUnloadDriverModule()`: the device's code is ours and stays
/// loaded with the process; there is no driver module to unload.
extern "system" fn unload_driver_module() {}

/// `D3DFlushEntireCpuCache()` writes back the CPU caches so the GPU sees
/// what the CPU wrote (`wbinvd`). Host memory is coherent and
/// our GPU work reads title memory through the CPU, so what is left is to
/// order the caller's stores before anything after the call: a full fence.
extern "system" fn flush_entire_cpu_cache() {
    std::sync::atomic::fence(Ordering::SeqCst);
}

/// The interface ids `d3d12_xs.dll` exports as data (and the debug object
/// name key), with their values. A title that imports one reads the id at the bound
/// address. `IID_ID3D12Device` is the device's own ([`device::IID`]).
static DATA_IDS: [(&str, Iid); 31] = [
    ("IID_ID3D12CommandAllocator", guid(0x6102dee4, 0xaf59, 0x4b09, [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24])),
    ("IID_ID3D12CommandList", guid(0x7116d91c, 0xe7e4, 0x47ce, [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5])),
    ("IID_ID3D12CommandQueue", guid(0x0ec870a6, 0x5d7e, 0x4c22, [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed])),
    ("IID_ID3D12Debug", guid(0x344488b7, 0x6846, 0x474b, [0xb9, 0x89, 0xf0, 0x27, 0x44, 0x82, 0x45, 0xe0])),
    ("IID_ID3D12DescriptorHeap", guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51])),
    ("IID_ID3D12DeviceChild", guid(0x905db94b, 0xa00c, 0x4140, [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57])),
    ("IID_ID3D12Fence", guid(0x0a753dcf, 0xc4d8, 0x4b91, [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76])),
    ("IID_ID3D12GraphicsCommandList", guid(0x5b160d0f, 0xac1b, 0x4185, [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55])),
    ("IID_ID3D12Heap", guid(0x6b3b2502, 0x6e51, 0x45b3, [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3])),
    ("IID_ID3D12Object", guid(0xc4fec28f, 0x7966, 0x4e95, [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8])),
    ("IID_ID3D12Pageable", guid(0x63ee58fb, 0x1268, 0x4835, [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6])),
    ("IID_ID3D12PipelineState", guid(0x765a30f3, 0xf624, 0x4c6f, [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45])),
    ("IID_ID3D12Resource", guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad])),
    ("IID_ID3D12RootSignature", guid(0xc54a6b66, 0x72df, 0x4ee8, [0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14])),
    ("IID_ID3D12RootSignatureDeserializer", guid(0x34ab647b, 0x3cc8, 0x46ac, [0x84, 0x1b, 0xc0, 0x96, 0x56, 0x45, 0xc0, 0x46])),
    ("IID_ID3D12XboxDmaCommandList", guid(0x30bc77b9, 0x8379, 0x4b25, [0x95, 0xde, 0xb8, 0x58, 0x8c, 0x42, 0x27, 0x5d])),
    ("IID_IDXGIAdapter", guid(0x2411e7e1, 0x12ac, 0x4ccf, [0xbd, 0x14, 0x97, 0x98, 0xe8, 0x53, 0x4d, 0xc0])),
    ("IID_IDXGIAdapter1", guid(0x29038f61, 0x3839, 0x4626, [0x91, 0xfd, 0x08, 0x68, 0x79, 0x01, 0x1a, 0x05])),
    ("IID_IDXGIAdapter2", guid(0x0aa1ae0a, 0xfa0e, 0x4b84, [0x86, 0x44, 0xe0, 0x5f, 0xf8, 0xe5, 0xac, 0xb5])),
    ("IID_IDXGIDevice", guid(0x54ec77fa, 0x1377, 0x44e6, [0x8c, 0x32, 0x88, 0xfd, 0x5f, 0x44, 0xc8, 0x4c])),
    ("IID_IDXGIDevice1", guid(0x77db970f, 0x6276, 0x48ba, [0xba, 0x28, 0x07, 0x01, 0x43, 0xb4, 0x39, 0x2c])),
    ("IID_IDXGIDevice2", guid(0x05008617, 0xfbfd, 0x4051, [0xa7, 0x90, 0x14, 0x48, 0x84, 0xb4, 0xf6, 0xa9])),
    ("IID_IDXGIDeviceSubObject", guid(0x3d3e0379, 0xf9de, 0x4d58, [0xbb, 0x6c, 0x18, 0xd6, 0x29, 0x92, 0xf1, 0xa6])),
    ("IID_IDXGIFactory", guid(0x7b7166ec, 0x21c7, 0x44ae, [0xb2, 0x1a, 0xc9, 0xae, 0x32, 0x1a, 0xe3, 0x69])),
    ("IID_IDXGIFactory1", guid(0x770aae78, 0xf26f, 0x4dba, [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87])),
    ("IID_IDXGIFactory2", guid(0x50c83a1c, 0xe072, 0x4c48, [0x87, 0xb0, 0x36, 0x30, 0xfa, 0x36, 0xa6, 0xd0])),
    ("IID_IDXGIObject", guid(0xaec22fb8, 0x76f3, 0x4639, [0x9b, 0xe0, 0x28, 0xeb, 0x43, 0xa6, 0x7a, 0x2e])),
    ("IID_IDXGISwapChain", guid(0x310d36a0, 0xd2e7, 0x4c0a, [0xaa, 0x04, 0x6a, 0x9d, 0x23, 0xb8, 0x88, 0x6a])),
    ("IID_IDXGISwapChain1", guid(0x790a45f7, 0x0d42, 0x4876, [0x98, 0x3a, 0x0a, 0x55, 0xcf, 0xe6, 0xf4, 0xaa])),
    ("IID_IGraphicsUnknown", guid(0xaceeea63, 0xe0a9, 0x4a1c, [0xbb, 0xec, 0x71, 0xb2, 0xf4, 0x85, 0xf7, 0x58])),
    ("WKPDID_D3DDebugObjectNameW", guid(0x4cca5fd8, 0x921f, 0x42c8, [0x85, 0x66, 0x70, 0xca, 0xf2, 0xa9, 0xb7, 0x41])),
];

/// A host GPU failure ends the run like a crash: reported to the crash log,
/// then the process ends as the console ends a title.
#[cfg(windows)]
fn host_gpu_failed(what: &str) -> ! {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
    victory_loader::log_crash(&format!("VIctory: host GPU failure: {what}"));
    // The log's last lines (this failure, the removal reason, the
    // device-removed data) are still queued for the log's thread, which ends
    // with the process: written first.
    victory_core::logging::flush(std::time::Duration::from_secs(2));
    const DXGI_ERROR_DEVICE_REMOVED: u32 = 0x887A_0005;
    // SAFETY: ends our own process.
    unsafe { TerminateProcess(GetCurrentProcess(), DXGI_ERROR_DEVICE_REMOVED) };
    unreachable!("the process has ended")
}

/// Translates `container` into the cache ([`use_shader_cache`]) ahead of
/// any run: whether it was there already, or why it does not translate.
pub fn precompile(container: &[u8]) -> Result<bool, String> {
    #[cfg(windows)]
    {
        victory_gpu::shader_cache::precompile(container)
    }
    #[cfg(not(windows))]
    {
        let _ = container;
        Err("no host".into())
    }
}

/// The fork's offline warm-up (`xorcist translate --warm`), by
/// [`precompile`]: whether it was translated now.
pub fn warm_shader(container: &[u8]) -> Result<bool, String> {
    #[cfg(windows)]
    {
        victory_gpu::shader_cache::precompile(container).map(|was_there| !was_there)
    }
    #[cfg(not(windows))]
    {
        let _ = container;
        Err("no shader cache on this host".into())
    }
}

/// Keeps the host's translations of the title's shaders in `dir` (a
/// folder of the cache) across runs, and its compiled pipelines beside it
/// (`pipelines`).
pub fn shader_translator_id() -> Option<String> {
    #[cfg(windows)]
    {
        Some(victory_gpu::shader_cache::translator_id())
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Keeps the host's translations of the title's shaders in `dir` (see above).
pub fn use_shader_cache(dir: std::path::PathBuf) {
    #[cfg(windows)]
    {
        victory_gpu::pipeline::use_pipeline_cache(dir.with_file_name("pipelines"));
        victory_gpu::shader_cache::use_shader_cache(dir);
    }
    #[cfg(not(windows))]
    let _ = dir;
}

pub(crate) fn module() -> HleModule {
    let function = |name, address: *const ()| HleExport {
        name,
        address: address as usize,
    };
    let mut exports = vec![
        function("D3D12ConfigureVirtualMemoryX", device::configure_virtual_memory as *const ()),
        function("D3D12XboxCreateDevice", create_device as *const ()),
        function("D3D12CreateDevice", create_device_with_level as *const ()),
        function("D3D12SerializeRootSignature", victory_gpu::root::serialize as *const ()),
        function(
            "D3D12SerializeVersionedRootSignature",
            victory_gpu::root::serialize_versioned as *const (),
        ),
        // The AMD upscaler's (Series S).
        function(
            "D3D12CreateRootSignatureDeserializer",
            victory_gpu::root::create_deserializer as *const (),
        ),
        function(
            "D3D12CreateVersionedRootSignatureDeserializer",
            victory_gpu::root::create_versioned_deserializer as *const (),
        ),
        function("D3D10CreateBlob", victory_gpu::root::create_blob as *const ()),
        function("D3D12GetDebugInterface", get_debug_interface as *const ()),
        function("D3D12XboxSetProcessDebugFlags", set_process_debug_flags as *const ()),
        function("D3D12XboxGetProcessDebugFlags", get_process_debug_flags as *const ()),
        function("D3D12XboxUnloadDriverModule", unload_driver_module as *const ()),
        function("D3DFlushEntireCpuCache", flush_entire_cpu_cache as *const ()),
        // Data imports: the title reads the id at these addresses.
        HleExport {
            name: "IID_ID3D12Device",
            address: (&raw const device::IID) as usize,
        },
    ];
    exports.extend(DATA_IDS.iter().map(|(name, id)| HleExport {
        name,
        address: (id as *const Iid) as usize,
    }));
    HleModule {
        name: "d3d12x",
        dlls: &["d3d12_xs.dll"],
        exports,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HleResolver, HostPolicy};
    use victory_loader::ImportResolver;
    use victory_loader::Resolution;
    use victory_pe::ImportSymbol;

    type ObjectPtr = *const Object;

    unsafe fn method<F: Copy>(object: ObjectPtr, offset: usize) -> F {
        // SAFETY: the constructed runtime object leads with its vtable.
        unsafe {
            let table = object.cast::<*const *const ()>().read();
            std::mem::transmute_copy(&table.byte_add(offset).read())
        }
    }

    #[test]
    fn the_interface_id_import_is_bound_to_data() {
        let symbol = ImportSymbol::Name {
            hint: 0,
            name: "IID_ID3D12Device".into(),
        };
        let r = HleResolver::new(HostPolicy::none());
        let Resolution::Found { address, .. } = r.resolve("d3d12_xs.dll", &symbol) else {
            panic!("not bound");
        };
        // SAFETY: the address is our static id.
        assert_eq!(unsafe { *(address as *const [u8; 16]) }, device::IID);
    }

    #[test]
    fn gen9_copy_page_mappings_batch_uses_the_registered_runtime_backend() {
        use super::super::xmem::{PAGES_64K, XMemAllocatePhysicalPages, XMemFreePhysicalPages, XMemMapPhysicalPages, XMemVirtualAlloc};
        use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_READWRITE};
        const CHILD: &str = "VICTORY_TEST_GEN9_PAGE_BATCH_ABI";
        const TEST: &str = "modules::d3d12x::tests::gen9_copy_page_mappings_batch_uses_the_registered_runtime_backend";
        if std::env::var_os(CHILD).is_none() {
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", TEST]).env(CHILD, "1").output().unwrap();
            assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stdout));
            return;
        }
        #[repr(C)]
        struct Range { kind: u32, first: u32, pages: u32 }
        #[repr(C)]
        struct Batch { destination: u64, count: u32, ranges: *const Range }
        type CopyBatch = extern "system" fn(ObjectPtr, u32, *const Batch, u64, u32, u32) -> HRESULT;

        device::note_runtime_build(device::NEWER_LAYOUT_BUILD);
        let mut dev = std::ptr::null();
        assert_eq!(create_device(std::ptr::null(), &device::CHECKED_VERSION, &device::IID, &mut dev), S_OK);
        let mut queue = std::ptr::null();
        let iid = DATA_IDS.iter().find(|(name, _)| *name == "IID_ID3D12CommandQueue").unwrap().1;
        // SAFETY: the documented device and queue ABI slots and live console-layout descriptions.
        let (copy, release) = unsafe {
            let make: extern "system" fn(ObjectPtr, *const u32, *const Iid, *mut ObjectPtr) -> HRESULT = method(dev, 0x40);
            assert_eq!(make(dev, [0; 4].as_ptr(), &iid, &mut queue), S_OK);
            (method::<CopyBatch>(queue, 0xf8), method::<extern "system" fn(ObjectPtr) -> u32>(queue, 0x10))
        };
        const PAGE: usize = 64 << 10;
        let reserve = || XMemVirtualAlloc(std::ptr::null_mut(), PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let (source, dest) = (reserve(), reserve());
        assert!(!source.is_null() && !dest.is_null());
        let (mut count, mut page) = (1, 0);
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, &mut page), 1);
        assert_eq!(XMemMapPhysicalPages(source, 1, &page), source);
        // SAFETY: this test owns a committed source view.
        unsafe { source.cast::<u32>().write(0x5a123456) };
        let range = Range { kind: 0, first: 0, pages: 1 };
        let mut batch = Batch { destination: dest as u64, count: 1, ranges: &range };
        assert_eq!(copy(queue, 1, &batch, source as u64, 1, 0), S_OK);
        assert_eq!(unsafe { dest.cast::<u32>().read() }, 0x5a123456);
        let clear = Range { kind: 2, first: 0, pages: 1 };
        batch.ranges = &clear;
        assert_eq!(copy(queue, 1, &batch, 0, 0, 0), S_OK);
        batch.destination = source as u64;
        assert_eq!(copy(queue, 1, &batch, 0, 0, 0), S_OK);
        assert_eq!(XMemFreePhysicalPages(1, &page), 1);
        assert_eq!(release(queue), 0);
    }

    #[test]
    #[ignore = "requires a native RTX D3D12 device"]
    fn ordinary_xmem_batchx_preserves_cpu_aliases_and_refreshes_device_local_tiles() {
        ordinary_xmem_gpu_contract(false, 3, None);
    }

    #[test]
    #[ignore = "requires a native RTX D3D12 device"]
    fn open_execute_kicks_off_prefix_and_closes_tail() {
        ordinary_xmem_gpu_contract(true, 0, None);
    }

    #[test]
    #[ignore = "requires a native RTX D3D12 device"]
    fn warm_open_and_closed_execution() {
        ordinary_xmem_gpu_contract(false, 0, Some(GpuBenchmark::Open));
    }

    #[test]
    #[ignore = "requires a native RTX D3D12 device"]
    fn warm_xmem_gpu_mapping_routes() {
        ordinary_xmem_gpu_contract(false, 0, Some(GpuBenchmark::Remap));
    }

    #[test]
    #[ignore = "requires a native RTX D3D12 device"]
    fn warm_xmem_split_dma_routes() {
        ordinary_xmem_gpu_contract(false, 3, Some(GpuBenchmark::SplitDma));
    }

    #[derive(PartialEq, Eq)]
    enum GpuBenchmark { Open, Remap, SplitDma }

    fn ordinary_xmem_gpu_contract(open_execute: bool, mapping_queue_kind: u32, benchmark: Option<GpuBenchmark>) {
        use super::super::xmem::{PAGES_64K, XMemAllocatePhysicalPages, XMemFreePhysicalPages, XMemMapPhysicalPages, XMemVirtualAlloc};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, PAGE_READWRITE, VirtualFree, VirtualQuery};

        const PAGE: usize = 64 << 10;
        const GRAPHICS_MAPPABLE: u64 = 0x23;
        const PAGE_GRAPHICS_NOACCESS: u32 = 0x800;
        let free_export = super::super::xmem::module().exports.into_iter()
            .find(|entry| entry.name == "VirtualFree").unwrap();
        // SAFETY: this is the HLE VirtualFree export with the Win32 ABI.
        let guest_free: extern "system" fn(*mut std::ffi::c_void, usize, u32) -> windows_sys::core::BOOL =
            unsafe { std::mem::transmute(free_export.address) };
        let destination = XMemVirtualAlloc(std::ptr::null_mut(), PAGE, MEM_RESERVE | PAGES_64K,
            GRAPHICS_MAPPABLE, PAGE_NOACCESS | PAGE_GRAPHICS_NOACCESS);
        assert!(!destination.is_null());
        let reserve = || XMemVirtualAlloc(std::ptr::null_mut(), PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let (source, source_alias, output, alias) = (reserve(), reserve(), reserve(), reserve());
        assert!([source, source_alias, output, alias].into_iter().all(|at| !at.is_null()));
        let (mut count, mut pages) = (2, [0; 2]);
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
        assert_eq!(XMemMapPhysicalPages(source, 1, &pages[0]), source);
        assert_eq!(XMemMapPhysicalPages(source_alias, 1, &pages[0]), source_alias);
        assert_eq!(XMemMapPhysicalPages(output, 1, &pages[1]), output);
        assert_eq!(XMemMapPhysicalPages(alias, 1, &pages[1]), alias);
        let mut data = (0..PAGE).map(|i| (i ^ (i >> 7)) as u8).collect::<Vec<_>>();
        let iid = |name| DATA_IDS.iter().find(|(entry, _)| *entry == name).unwrap().1;
        #[repr(C)]
        struct Range { kind: u32, first: u32, pages: u32 }
        #[repr(C)]
        struct Batch { destination: u64, count: u32, ranges: *const Range }
        // SAFETY: page views and guest objects are owned by this test. ABI
        // offsets are for the Gen9 interface selected by the runtime build.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), source.cast::<u8>(), PAGE);
            device::note_runtime_build(device::NEWER_LAYOUT_BUILD);
            let mut dev = std::ptr::null();
            assert_eq!(create_device(std::ptr::null(), &device::CHECKED_VERSION, &device::IID, &mut dev), S_OK);
            let mut queue = std::ptr::null();
            let mut reader = std::ptr::null();
            let make_queue: extern "system" fn(ObjectPtr, *const u32, *const Iid, *mut ObjectPtr) -> HRESULT = method(dev, 0x40);
            assert_eq!(make_queue(dev, [mapping_queue_kind, 0, 0, 0].as_ptr(), &iid("IID_ID3D12CommandQueue"), &mut queue), S_OK);
            assert_eq!(make_queue(dev, [0; 4].as_ptr(), &iid("IID_ID3D12CommandQueue"), &mut reader), S_OK);
            let copy_batch: extern "system" fn(ObjectPtr, u32, *const Batch, u64, u32, u32) -> HRESULT = method(queue, 0xf8);
            let range = Range { kind: 0, first: 0, pages: 1 };
            let remap = Batch { destination: destination as u64, count: 1, ranges: &range };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: PAGE as u64,
                Height: 1, DepthOrArraySize: 1, MipLevels: 1, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let place: extern "system" fn(ObjectPtr, u64, *const D3D12_RESOURCE_DESC, u32, *const c_void, *const Iid, *mut ObjectPtr) -> HRESULT = method(dev, 0x428);
            let resource = |address, flags| {
                let mut out = std::ptr::null();
                let desc = D3D12_RESOURCE_DESC { Flags: flags, ..desc };
                assert_eq!(place(dev, address, &desc, u32::MAX, std::ptr::null(), &iid("IID_ID3D12Resource"), &mut out), S_OK);
                out
            };
            let (native, dst) = (resource(destination as u64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                resource(output as u64, D3D12_RESOURCE_FLAG_NONE));
            assert_eq!(copy_batch(queue, 1, &remap, source as u64, 1, 0), S_OK);
            let assert_cpu_reserved = || {
                let mut info = MEMORY_BASIC_INFORMATION::default();
                assert_ne!(VirtualQuery(destination, &mut info, std::mem::size_of_val(&info)), 0);
                assert_eq!(info.State, MEM_RESERVE);
            };
            let mut fence = std::ptr::null();
            let make_fence: extern "system" fn(ObjectPtr, u64, u32, *const Iid, *mut ObjectPtr) -> HRESULT = method(dev, 0x120);
            assert_eq!(make_fence(dev, 0, 0, &iid("IID_ID3D12Fence"), &mut fence), S_OK);
            let execute: extern "system" fn(ObjectPtr, u32, *const ObjectPtr) = method(queue, 0x50);
            let signal: extern "system" fn(ObjectPtr, ObjectPtr, u64) -> HRESULT = method(queue, 0x80);
            let wait: extern "system" fn(ObjectPtr, ObjectPtr, u64) -> HRESULT = method(reader, 0x88);
            let finished: extern "system" fn(ObjectPtr) -> u64 = method(fence, 0x40);
            let wait_for = |value| {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                while finished(fence) < value {
                    assert!(std::time::Instant::now() < deadline, "guest GPU fence timed out");
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            };
            let transfer = |target, patch: bool| {
                assert_eq!(signal(queue, fence, target - 1), S_OK);
                assert_eq!(wait(reader, fence, target - 1), S_OK);
                let mut allocator = std::ptr::null();
                let make_allocator: extern "system" fn(ObjectPtr, u32, *const Iid, *mut ObjectPtr) -> HRESULT = method(dev, 0x48);
                assert_eq!(make_allocator(dev, 0, &iid("IID_ID3D12CommandAllocator"), &mut allocator), S_OK);
                let mut list = std::ptr::null();
                let make_list: extern "system" fn(ObjectPtr, u32, u32, ObjectPtr, ObjectPtr, *const Iid, *mut ObjectPtr) -> HRESULT = method(dev, 0x60);
                assert_eq!(make_list(dev, 0, 0, allocator, std::ptr::null(), &iid("IID_ID3D12GraphicsCommandList"), &mut list), S_OK);
                let copy = method::<extern "system" fn(ObjectPtr, ObjectPtr, u64, ObjectPtr, u64, u64)>(list, 0x78);
                if patch {
                    copy(list, native, 64, dst, 16, 4);
                } else {
                    copy(list, dst, 0, native, 0, PAGE as u64);
                }
                assert_eq!(method::<extern "system" fn(ObjectPtr) -> HRESULT>(list, 0x48)(list), S_OK);
                execute(reader, 1, &list);
                assert_eq!(signal(reader, fence, target), S_OK);
                wait_for(target);
                if patch {
                    // Same closed guest list, with different bytes in its
                    // CPU source. A consumed or stale recording retains 0x71.
                    assert_eq!(source_alias.cast::<u8>().add(64).read(), 0x71);
                    output.cast::<u8>().add(16).write(91);
                    let mut gate = std::ptr::null();
                    assert_eq!(make_fence(dev, 0, 0, &iid("IID_ID3D12Fence"), &mut gate), S_OK);
                    assert_eq!(wait(reader, gate, 1), S_OK);
                    execute(reader, 1, &list);
                    assert_eq!(signal(reader, fence, target + 1), S_OK);
                    let reset: extern "system" fn(ObjectPtr, ObjectPtr, ObjectPtr) -> HRESULT = method(list, 0x50);
                    assert_eq!(reset(list, allocator, std::ptr::null()), S_OK);
                    let release_gate: extern "system" fn(ObjectPtr, u64) -> HRESULT = method(gate, 0x50);
                    assert_eq!(release_gate(gate, 1), S_OK);
                    wait_for(target + 1);
                    method::<extern "system" fn(ObjectPtr) -> u32>(gate, 0x10)(gate);
                }
                for object in [list, allocator] {
                    method::<extern "system" fn(ObjectPtr) -> u32>(object, 0x10)(object);
                }
            };
            // A rejected release must leave the registered GPU VA usable by
            // a new BatchX after a subsequent read of the original backing.
            assert_eq!(guest_free(destination, PAGE, MEM_RELEASE), 0);
            transfer(2, false);
            assert_cpu_reserved();
            assert_eq!(std::slice::from_raw_parts(alias.cast::<u8>(), PAGE), data);
            source_alias.cast::<u8>().add(67).write(0x9b);
            data[67] = 0x9b;
            transfer(4, false);
            assert_eq!(std::slice::from_raw_parts(alias.cast::<u8>(), PAGE), data);
            assert_eq!(std::slice::from_raw_parts(source.cast::<u8>(), PAGE), data);
            let first_patch: [u8; 4] = [0x71, 82, 73, 64];
            std::ptr::copy_nonoverlapping(first_patch.as_ptr(), output.cast::<u8>().add(16), first_patch.len());
            transfer(6, true);
            data[64..68].copy_from_slice(&[91, 82, 73, 64]);
            for pointer in [source, source_alias] {
                assert_eq!(std::slice::from_raw_parts(pointer.cast::<u8>(), PAGE), data);
            }
            if open_execute {
                let make_allocator: extern "system" fn(ObjectPtr, u32, *const Iid, *mut ObjectPtr) -> HRESULT =
                    method(dev, 0x48);
                let make_list: extern "system" fn(ObjectPtr, *const u32, ObjectPtr, ObjectPtr, *const Iid, *mut ObjectPtr) -> HRESULT =
                    method(dev, 0x248);
                for (i, flags) in [0u32, 2, 2 | 4].into_iter().enumerate() {
                    let mut allocator = std::ptr::null();
                    let mut list = std::ptr::null();
                    let mut progress = std::ptr::null();
                    let mut tail_done = std::ptr::null();
                    let mut other_done = std::ptr::null();
                    assert_eq!(make_allocator(dev, 0, &iid("IID_ID3D12CommandAllocator"), &mut allocator), S_OK);
                    assert_eq!(make_list(dev, [0, flags, 0, 0].as_ptr(), allocator, std::ptr::null(),
                        &iid("IID_ID3D12GraphicsCommandList"), &mut list), S_OK);
                    for target in [&mut progress, &mut tail_done, &mut other_done] {
                        assert_eq!(make_fence(dev, 0, 0, &iid("IID_ID3D12Fence"), target), S_OK);
                    }
                    let address = method::<extern "system" fn(ObjectPtr) -> u64>(progress, 0x60)(progress);
                    let copy = method::<extern "system" fn(ObjectPtr, ObjectPtr, u64, ObjectPtr, u64, u64)>(list, 0x78);
                    let write_bop = method::<extern "system" fn(ObjectPtr, u64, u64, u32, u32)>(list, 0x240);
                    let offset = 256 + i * 8;
                    let prefix = [0x19 + i as u8; 4];
                    let tail = [0x28 + i as u8; 4];
                    std::ptr::copy_nonoverlapping(prefix.as_ptr(), output.cast::<u8>().add(48), 4);
                    std::ptr::copy_nonoverlapping(tail.as_ptr(), output.cast::<u8>().add(52), 4);
                    copy(list, native, offset as u64, dst, 48, 4);
                    write_bop(list, address, 1, 0, 0);
                    if i == 2 {
                        let tagged: extern "system" fn(ObjectPtr, u32, *const ObjectPtr, u64, u32) = method(reader, 0x118);
                        tagged(reader, 1, &list, 0x7ab5, 2);
                    } else {
                        execute(reader, 1, &list);
                    }
                    if flags & 2 != 0 {
                        assert_eq!(finished(progress), 0);
                        if i == 1 {
                            method::<extern "system" fn(ObjectPtr)>(list, 0x2f8)(list);
                        } else {
                            let queue_ptr = reader as usize;
                            std::thread::spawn(move || {
                                let queue = queue_ptr as ObjectPtr;
                                method::<extern "system" fn(ObjectPtr)>(queue, 0xd8)(queue);
                            }).join().unwrap();
                        }
                    }
                    let wait_for = |fence, value| {
                        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
                        while finished(fence) < value {
                            assert!(std::time::Instant::now() < deadline, "open list segment {value} did not run");
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                    };
                    wait_for(progress, 1);
                    assert_eq!(std::slice::from_raw_parts(source_alias.cast::<u8>().add(offset), 4), prefix);
                    assert_eq!(std::slice::from_raw_parts(source_alias.cast::<u8>().add(offset + 4), 4), &data[offset + 4..offset + 8]);
                    let values = [reader, queue, tail_done, other_done].map(|pointer| pointer as usize);
                    std::thread::spawn(move || {
                        let [reader, other, tail, bypass] = values.map(|pointer| pointer as ObjectPtr);
                        assert_eq!(signal(reader, tail, 1), S_OK);
                        assert_eq!(signal(other, bypass, 1), S_OK);
                    }).join().unwrap();
                    wait_for(other_done, 1);
                    assert_eq!(finished(tail_done), 0);
                    copy(list, native, (offset + 4) as u64, dst, 52, 4);
                    write_bop(list, address, 2, 0, 0);
                    assert_eq!(method::<extern "system" fn(ObjectPtr) -> HRESULT>(list, 0x48)(list), S_OK);
                    wait_for(progress, 2);
                    wait_for(tail_done, 1);
                    assert_eq!(std::slice::from_raw_parts(source_alias.cast::<u8>().add(offset + 4), 4), tail);
                    let mut gate = std::ptr::null();
                    assert_eq!(make_fence(dev, 0, 0, &iid("IID_ID3D12Fence"), &mut gate), S_OK);
                    let replacement = [i as u8 + 0x40; 8];
                    std::ptr::copy_nonoverlapping(replacement.as_ptr(), output.cast::<u8>().add(48), 8);
                    assert_eq!(wait(reader, gate, 1), S_OK);
                    execute(reader, 1, &list);
                    assert_eq!(signal(reader, tail_done, 2), S_OK);
                    let reset = method::<extern "system" fn(ObjectPtr, ObjectPtr, ObjectPtr) -> HRESULT>(list, 0x50);
                    assert_eq!(reset(list, allocator, std::ptr::null()), S_OK);
                    assert_eq!(finished(tail_done), 1);
                    let release_fence = method::<extern "system" fn(ObjectPtr, u64) -> HRESULT>(gate, 0x50);
                    assert_eq!(release_fence(gate, 1), S_OK);
                    wait_for(tail_done, 2);
                    assert_eq!(std::slice::from_raw_parts(source_alias.cast::<u8>().add(offset), 8), replacement);
                    data[offset..offset + 8].copy_from_slice(&replacement);
                    for object in [list, allocator, progress, tail_done, other_done, gate] {
                        method::<extern "system" fn(ObjectPtr) -> u32>(object, 0x10)(object);
                    }
                }
                eprintln!("RTX Open Execute: automatic and manual prefixes before Close, FIFO tail, and full replay after Reset");
            }
            if benchmark == Some(GpuBenchmark::Open) {
                let make_allocator: extern "system" fn(ObjectPtr, u32, *const Iid, *mut ObjectPtr) -> HRESULT =
                    method(dev, 0x48);
                let make_list: extern "system" fn(ObjectPtr, *const u32, ObjectPtr, ObjectPtr, *const Iid, *mut ObjectPtr) -> HRESULT =
                    method(dev, 0x248);
                let (mut allocator, mut list, mut done) = (std::ptr::null(), std::ptr::null(), std::ptr::null());
                assert_eq!(make_allocator(dev, 0, &iid("IID_ID3D12CommandAllocator"), &mut allocator), S_OK);
                assert_eq!(make_list(dev, [0; 4].as_ptr(), allocator, std::ptr::null(),
                    &iid("IID_ID3D12GraphicsCommandList"), &mut list), S_OK);
                assert_eq!(make_fence(dev, 0, 0, &iid("IID_ID3D12Fence"), &mut done), S_OK);
                let close = method::<extern "system" fn(ObjectPtr) -> HRESULT>(list, 0x48);
                let reset = method::<extern "system" fn(ObjectPtr, ObjectPtr, ObjectPtr) -> HRESULT>(list, 0x50);
                let reset_allocator = method::<extern "system" fn(ObjectPtr) -> HRESULT>(allocator, 0x40);
                let copy = method::<extern "system" fn(ObjectPtr, ObjectPtr, u64, ObjectPtr, u64, u64)>(list, 0x78);
                assert_eq!(close(list), S_OK);
                const WARMUP_PAIRS: u64 = 12;
                const MEASURED_PAIRS: u64 = 60;
                const FIRST: usize = 4096;
                const END: usize = 12288;
                let mut samples = [Vec::new(), Vec::new()];
                for pair in 0..WARMUP_PAIRS + MEASURED_PAIRS {
                    for turn in 0..2 {
                        let open = (pair + turn) % 2 == 1;
                        let value = pair * 2 + turn + 1;
                        assert_eq!(reset_allocator(allocator), S_OK);
                        assert_eq!(reset(list, allocator, std::ptr::null()), S_OK);
                        let expected = 0x50 + (value % 29) as u8;
                        std::ptr::write_bytes(output.cast::<u8>().add(FIRST), expected, END - FIRST);
                        let start = std::time::Instant::now();
                        copy(list, native, FIRST as u64, dst, FIRST as u64, 4096);
                        if open { execute(reader, 1, &list); }
                        copy(list, native, 8192, dst, 8192, 4096);
                        assert_eq!(close(list), S_OK);
                        if !open { execute(reader, 1, &list); }
                        assert_eq!(signal(reader, done, value), S_OK);
                        let issue = start.elapsed();
                        while finished(done) < value {
                            assert!(start.elapsed() < std::time::Duration::from_secs(5), "benchmark fence timed out");
                            std::thread::yield_now();
                        }
                        let complete = start.elapsed();
                        assert!(std::slice::from_raw_parts(source_alias.cast::<u8>().add(FIRST), END - FIRST)
                            .iter().all(|&byte| byte == expected));
                        data[FIRST..END].fill(expected);
                        if pair >= WARMUP_PAIRS {
                            samples[usize::from(open)].push((issue.as_nanos(), complete.as_nanos()));
                        }
                    }
                }
                for (mode, samples) in ["closed", "open"].into_iter().zip(samples) {
                    let percentile = |column: fn(&(u128, u128)) -> u128, pct: usize| {
                        let mut sorted: Vec<_> = samples.iter().map(column).collect();
                        sorted.sort_unstable();
                        sorted[(sorted.len() * pct).div_ceil(100) - 1]
                    };
                    eprintln!("RTX warm {mode}: n={} API issue ns median={} p95={} fence completion ns median={} p95={}",
                        samples.len(), percentile(|t| t.0, 50), percentile(|t| t.0, 95),
                        percentile(|t| t.1, 50), percentile(|t| t.1, 95));
                }
                std::ptr::copy_nonoverlapping(data.as_ptr(), output.cast::<u8>(), PAGE);
                for object in [list, allocator, done] {
                    method::<extern "system" fn(ObjectPtr) -> u32>(object, 0x10)(object);
                }
            }
            if mapping_queue_kind == 3 {
                let receiver_va = XMemVirtualAlloc(std::ptr::null_mut(), PAGE, MEM_RESERVE | PAGES_64K,
                    GRAPHICS_MAPPABLE, PAGE_NOACCESS | PAGE_GRAPHICS_NOACCESS);
                assert!(!receiver_va.is_null());
                let receiver = resource(receiver_va as u64, D3D12_RESOURCE_FLAG_NONE);
                let mapping = Batch { destination: receiver_va as u64, count: 1, ranges: &range };
                assert_eq!(copy_batch(queue, 1, &mapping, output as u64, 1, 0), S_OK);
                let make_allocator: extern "system" fn(ObjectPtr, u32, *const Iid, *mut ObjectPtr) -> HRESULT = method(dev, 0x48);
                let make_list: extern "system" fn(ObjectPtr, u32, u32, ObjectPtr, ObjectPtr, *const Iid, *mut ObjectPtr) -> HRESULT =
                    method(dev, 0x60);
                let (mut allocator, mut list) = (std::ptr::null(), std::ptr::null());
                assert_eq!(make_allocator(dev, 3, &iid("IID_ID3D12CommandAllocator"), &mut allocator), S_OK);
                assert_eq!(make_list(dev, 0, 3, allocator, std::ptr::null(),
                    &iid("IID_ID3D12XboxDmaCommandList"), &mut list), S_OK);
                let copy = method::<extern "system" fn(ObjectPtr, ObjectPtr, u64, ObjectPtr, u64, u64)>(list, 0x58);
                let mut expected = std::slice::from_raw_parts(alias.cast::<u8>(), PAGE).to_vec();
                expected[2048..5120].copy_from_slice(&data[1024..4096]);
                data[8192..11264].copy_from_slice(&expected[2048..5120]);
                copy(list, receiver, 2048, native, 1024, 3072);
                copy(list, native, 8192, receiver, 2048, 3072);
                assert_eq!(method::<extern "system" fn(ObjectPtr) -> HRESULT>(list, 0x48)(list), S_OK);
                execute(queue, 1, &list);
                execute(queue, 1, &list);
                assert_eq!(signal(queue, fence, 8), S_OK);
                wait_for(8);
                // The guest Copy fence must include both split writebacks.
                for pointer in [output, alias] {
                    assert_eq!(std::slice::from_raw_parts(pointer.cast::<u8>(), PAGE), expected);
                }
                for pointer in [source, source_alias] {
                    assert_eq!(std::slice::from_raw_parts(pointer.cast::<u8>(), PAGE), data);
                }
                assert_eq!(wait(reader, fence, 8), S_OK);
                if benchmark == Some(GpuBenchmark::SplitDma) {
                    let (mut reference_allocator, mut reference, mut done) =
                        (std::ptr::null(), std::ptr::null(), std::ptr::null());
                    assert_eq!(make_allocator(dev, 0, &iid("IID_ID3D12CommandAllocator"), &mut reference_allocator), S_OK);
                    assert_eq!(make_list(dev, 0, 0, reference_allocator, std::ptr::null(),
                        &iid("IID_ID3D12GraphicsCommandList"), &mut reference), S_OK);
                    assert_eq!(make_fence(dev, 0, 0, &iid("IID_ID3D12Fence"), &mut done), S_OK);
                    let copy = method::<extern "system" fn(ObjectPtr, ObjectPtr, u64, ObjectPtr, u64, u64)>(reference, 0x78);
                    copy(reference, receiver, 2048, native, 1024, 3072);
                    copy(reference, native, 8192, receiver, 2048, 3072);
                    assert_eq!(method::<extern "system" fn(ObjectPtr) -> HRESULT>(reference, 0x48)(reference), S_OK);
                    const WARMUP: u64 = 10;
                    const PAIRS: u64 = 40;
                    let mut samples = [Vec::new(), Vec::new()];
                    for pair in 0..WARMUP + PAIRS {
                        for turn in 0..2 {
                            let route = ((pair + turn) % 2) as usize;
                            let (consumer, commands) = [(reader, reference), (queue, list)][route];
                            // Both routes get the same dirty byte each pair.
                            // Make the CPU write observable on either order.
                            let value = pair * 2 + turn + 1;
                            source_alias.cast::<u8>().add(1024).write_volatile(0xff);
                            source_alias.cast::<u8>().add(1024).write_volatile(pair as u8);
                            data[1024] = pair as u8;
                            expected[2048] = pair as u8;
                            data[8192] = pair as u8;
                            let start = std::time::Instant::now();
                            execute(consumer, 1, &commands);
                            assert_eq!(signal(consumer, done, value), S_OK);
                            let issue = start.elapsed().as_nanos();
                            while finished(done) < value {
                                assert!(start.elapsed() < std::time::Duration::from_secs(5), "split DMA benchmark fence timed out");
                                std::thread::yield_now();
                            }
                            let complete = start.elapsed().as_nanos();
                            assert_eq!(std::slice::from_raw_parts(alias.cast::<u8>(), PAGE), expected);
                            assert_eq!(std::slice::from_raw_parts(source_alias.cast::<u8>(), PAGE), data);
                            if pair >= WARMUP {
                                samples[route].push((issue, complete));
                            }
                        }
                    }
                    for (route, samples) in ["Direct", "Copy"].into_iter().zip(samples) {
                        let quantile = |column: fn(&(u128, u128)) -> u128, pct: usize| {
                            let mut sorted: Vec<_> = samples.iter().map(column).collect();
                            sorted.sort_unstable();
                            sorted[(sorted.len() * pct).div_ceil(100) - 1]
                        };
                        eprintln!("RTX warm split DMA {route}: n={} API issue ns median={} p95={} fence ns median={} p95={}",
                            samples.len(), quantile(|t| t.0, 50), quantile(|t| t.0, 95),
                            quantile(|t| t.1, 50), quantile(|t| t.1, 95));
                    }
                    for object in [done, reference, reference_allocator] {
                        method::<extern "system" fn(ObjectPtr) -> u32>(object, 0x10)(object);
                    }
                }
                for object in [list, allocator, receiver] {
                    method::<extern "system" fn(ObjectPtr) -> u32>(object, 0x10)(object);
                }
                assert_ne!(VirtualFree(receiver_va, 0, MEM_RELEASE), 0);
                victory_gpu::title_memory_freed(receiver_va as usize, PAGE);
                eprintln!("Ordinary XMem DMA: partial RAW copies mirrored through CPU aliases before the guest Copy fence");
            }
            let (mut another_count, mut replacement) = (1, 0);
            assert_eq!(XMemAllocatePhysicalPages(0, &mut another_count, &mut replacement), 1);
            assert_eq!(XMemMapPhysicalPages(source, 1, &replacement), source);
            std::ptr::write_bytes(source.cast::<u8>(), 0x4e, PAGE);
            transfer(9, false);
            assert_eq!(std::slice::from_raw_parts(alias.cast::<u8>(), PAGE), data);
            assert_eq!(copy_batch(queue, 1, &remap, source as u64, 1, 0), S_OK);
            transfer(11, false);
            assert_cpu_reserved();
            assert!(std::slice::from_raw_parts(alias.cast::<u8>(), PAGE).iter().all(|&b| b == 0x4e));
            assert_eq!(std::slice::from_raw_parts(source_alias.cast::<u8>(), PAGE), data);
            if benchmark == Some(GpuBenchmark::Remap) {
                let (mut copy_queue, mut allocator, mut list, mut done) =
                    (std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null());
                assert_eq!(make_queue(dev, [3, 0, 0, 0].as_ptr(), &iid("IID_ID3D12CommandQueue"), &mut copy_queue), S_OK);
                let make_allocator: extern "system" fn(ObjectPtr, u32, *const Iid, *mut ObjectPtr) -> HRESULT = method(dev, 0x48);
                let make_list: extern "system" fn(ObjectPtr, u32, u32, ObjectPtr, ObjectPtr, *const Iid, *mut ObjectPtr) -> HRESULT =
                    method(dev, 0x60);
                assert_eq!(make_allocator(dev, 0, &iid("IID_ID3D12CommandAllocator"), &mut allocator), S_OK);
                assert_eq!(make_list(dev, 0, 0, allocator, std::ptr::null(), &iid("IID_ID3D12GraphicsCommandList"), &mut list), S_OK);
                assert_eq!(make_fence(dev, 0, 0, &iid("IID_ID3D12Fence"), &mut done), S_OK);
                let copy = method::<extern "system" fn(ObjectPtr, ObjectPtr, u64, ObjectPtr, u64, u64)>(list, 0x78);
                const CHUNK: u64 = 2048;
                for offset in (0..PAGE as u64).step_by(CHUNK as usize) {
                    copy(list, dst, offset, native, offset, CHUNK);
                }
                assert_eq!(method::<extern "system" fn(ObjectPtr) -> HRESULT>(list, 0x48)(list), S_OK);
                let poll = |value| {
                    let start = std::time::Instant::now();
                    while finished(done) < value {
                        assert!(start.elapsed() < std::time::Duration::from_secs(5), "benchmark fence timed out");
                        std::thread::yield_now();
                    }
                };
                const WARMUP: u64 = 10;
                const PAIRS: u64 = 48;
                let mut samples = [Vec::new(), Vec::new()];
                for pair in 0..WARMUP + PAIRS {
                    for turn in 0..2 {
                        let route = ((pair + turn) % 2) as usize;
                        let mapping_queue = [queue, copy_queue][route];
                        let value = (pair * 2 + turn) * 3 + 1;
                        // Identical old mapping, dirty CPU bytes and closed
                        // reader at the start of each sample.
                        assert_eq!(copy_batch(mapping_queue, 1, &remap, source as u64, 1, 0), S_OK);
                        assert_eq!(signal(mapping_queue, done, value), S_OK);
                        poll(value);
                        let sentinel = (pair % 29) as u8;
                        data[PAGE - 1] = sentinel;
                        source_alias.cast::<u8>().add(PAGE - 1).write(sentinel);
                        let start = std::time::Instant::now();
                        assert_eq!(copy_batch(mapping_queue, 1, &remap, source_alias as u64, 1, 0), S_OK);
                        assert_eq!(signal(mapping_queue, done, value + 1), S_OK);
                        assert_eq!(wait(reader, done, value + 1), S_OK);
                        execute(reader, 1, &list);
                        assert_eq!(signal(reader, done, value + 2), S_OK);
                        let issue = start.elapsed().as_nanos();
                        poll(value + 2);
                        let complete = start.elapsed().as_nanos();
                        assert_eq!(std::slice::from_raw_parts(alias.cast::<u8>(), PAGE), data);
                        if pair >= WARMUP {
                            samples[route].push((issue, complete));
                        }
                    }
                }
                for (route, samples) in ["Direct", "Copy"].into_iter().zip(samples) {
                    let quantile = |column: fn(&(u128, u128)) -> u128, pct: usize| {
                        let mut sorted: Vec<_> = samples.iter().map(column).collect();
                        sorted.sort_unstable();
                        sorted[(sorted.len() * pct).div_ceil(100) - 1]
                    };
                    eprintln!("RTX warm XMem {route}: n={} API issue ns median={} p95={} fence ns median={} p95={}",
                        samples.len(), quantile(|t| t.0, 50), quantile(|t| t.0, 95),
                        quantile(|t| t.1, 50), quantile(|t| t.1, 95));
                }
                assert_eq!(copy_batch(queue, 1, &remap, source as u64, 1, 0), S_OK);
                assert_eq!(signal(queue, done, 1000), S_OK);
                poll(1000);
                for object in [done, list, allocator, copy_queue] {
                    method::<extern "system" fn(ObjectPtr) -> u32>(object, 0x10)(object);
                }
            }
            assert_eq!(XMemMapPhysicalPages(source, 1, std::ptr::null()), source);
            assert_eq!(XMemFreePhysicalPages(1, &replacement), 1);
            transfer(13, false);
            assert!(std::slice::from_raw_parts(alias.cast::<u8>(), PAGE).iter().all(|&b| b == 0x4e));
            for object in [fence, dst, native, reader, queue, dev] {
                method::<extern "system" fn(ObjectPtr) -> u32>(object, 0x10)(object);
            }
            for at in [source_alias, output, alias] {
                assert_eq!(XMemMapPhysicalPages(at, 1, std::ptr::null()), at);
                assert_ne!(VirtualFree(at, 0, MEM_RELEASE), 0);
            }
            assert_ne!(VirtualFree(source, 0, MEM_RELEASE), 0);
            assert_ne!(guest_free(destination, 0, MEM_RELEASE), 0);
            assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
        }
            eprintln!("ordinary XMem BatchX: queue type {mapping_queue_kind}, {PAGE} bytes via second guest queue; repeat used current CPU data after Reset of the queued recording");
    }

    fn bound(name: &str) -> Option<usize> {
        let symbol = ImportSymbol::Name {
            hint: 0,
            name: name.into(),
        };
        match HleResolver::new(HostPolicy::none()).resolve("d3d12_xs.dll", &symbol) {
            Resolution::Found { address, .. } => Some(address),
            _ => None,
        }
    }

    /// Every id is bound to its value.
    #[test]
    fn interface_id_imports_hold_their_values() {
        let text = |name: &str| {
            let address = bound(name).unwrap_or_else(|| panic!("{name} not bound"));
            // SAFETY: the address is one of our static ids.
            victory_gpu::object::guid_text(unsafe { &*(address as *const Iid) })
        };
        assert_eq!(text("IID_ID3D12Fence"), "0a753dcf-c4d8-4b91-adf6-be5a60d95a76");
        assert_eq!(text("IID_ID3D12Resource"), "696442be-a72e-4059-bc79-5b5c98040fad");
        assert_eq!(text("IID_IGraphicsUnknown"), "aceeea63-e0a9-4a1c-bbec-71b2f485f758");
        assert_eq!(text("IID_IDXGIAdapter2"), "0aa1ae0a-fa0e-4b84-8644-e05ff8e5acb5");
        assert_eq!(text("WKPDID_D3DDebugObjectNameW"), "4cca5fd8-921f-42c8-8566-70caf2a9b741");
        let mut ids: Vec<Iid> = DATA_IDS.iter().map(|(_, id)| *id).collect();
        ids.push(device::IID);
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), DATA_IDS.len() + 1, "ids are distinct");
    }

    /// Every name the module serves is bound through the resolver to the
    /// address the module gives it, each name once; a name it does not
    /// serve is not bound and is left to the loader's reporting stub.
    #[test]
    fn every_served_name_is_bound_once() {
        let exports = module().exports;
        let mut names: Vec<&str> = exports.iter().map(|e| e.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), exports.len(), "names are distinct");
        for export in &exports {
            assert_ne!(export.address, 0, "{}", export.name);
            assert_eq!(bound(export.name), Some(export.address), "{}", export.name);
        }
        assert_eq!(bound("VIctoryNoSuchExport"), None);
    }

    #[test]
    fn no_debug_layer_and_debug_flags_are_kept() {
        let mut out = std::ptr::dangling_mut::<c_void>();
        assert_eq!(get_debug_interface(&DATA_IDS[3].1, &mut out), E_NOINTERFACE);
        assert!(out.is_null());
        assert_eq!(set_process_debug_flags(0x0100_0000), S_OK);
        assert_eq!(get_process_debug_flags(), 0x0100_0000);
        assert_eq!(set_process_debug_flags(0), S_OK);
        assert_eq!(get_process_debug_flags(), 0);
        flush_entire_cpu_cache();
    }
}
