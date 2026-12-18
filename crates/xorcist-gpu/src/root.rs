//! Root signatures.
//!
//! Serializing goes to the host's `D3D12SerializeRootSignature` (or its
//! versioned form): the description is laid out as on PC, and the blob it
//! returns works as the console's, whose two methods sit in the same slots.
//! The console's own flags (bit 24 and up) are dropped first.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, c_void};
use std::sync::OnceLock;

use crate::object::{
    self, E_INVALIDARG, E_NOTIMPL, HRESULT, Iid, Object, ROOT_SIGNATURE, Table, This, guid,
};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const ROOT_SIGNATURE_IIDS: [Iid; 3] = [
    guid(
        0xc54a6b66,
        0x72df,
        0x4ee8,
        [0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const CONSOLE_FLAGS: u32 = 0xff00_0000;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Desc {
    parameter_count: u32,
    parameters: *const c_void,
    sampler_count: u32,
    samplers: *const c_void,
    flags: u32,
}

/// Every version's description starts with the fields of [`Desc`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VersionedDesc {
    version: u32,
    desc: Desc,
}

type Serialize =
    unsafe extern "system" fn(*const Desc, u32, *mut *mut c_void, *mut *mut c_void) -> HRESULT;
type SerializeVersioned =
    unsafe extern "system" fn(*const VersionedDesc, *mut *mut c_void, *mut *mut c_void) -> HRESULT;

/// An export of the host's `d3d12.dll` in System32, looked up once.
fn host_export(cache: &OnceLock<Option<usize>>, name: &CStr) -> Option<usize> {
    system_export(cache, "d3d12.dll", name)
}

/// An export of the System32 DLL `dll`, looked up once.
fn system_export(cache: &OnceLock<Option<usize>>, dll: &str, name: &CStr) -> Option<usize> {
    *cache.get_or_init(|| {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::LibraryLoader::{
                GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
            };
            let dll: Vec<u16> = dll.encode_utf16().chain([0]).collect();
            // SAFETY: a NUL-terminated name; System32 only.
            let module = unsafe {
                LoadLibraryExW(
                    dll.as_ptr(),
                    std::ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_SYSTEM32,
                )
            };
            if module.is_null() {
                return None;
            }
            // SAFETY: a loaded module and a NUL-terminated name.
            unsafe { GetProcAddress(module, name.as_ptr().cast()) }.map(|f| f as usize)
        }
        #[cfg(not(windows))]
        None
    })
}

fn without_console_flags(desc: Desc) -> Desc {
    if desc.flags & CONSOLE_FLAGS != 0 {
        tracing::debug!(
            flags = format_args!("{:#x}", desc.flags),
            "console root signature flags dropped"
        );
    }
    Desc {
        flags: desc.flags & !CONSOLE_FLAGS,
        ..desc
    }
}

/// `d3d12_xs!D3D12SerializeRootSignature`.
pub extern "system" fn serialize(
    desc: *const Desc,
    version: u32,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
    let Some(address) = host_export(&FUNCTION, c"D3D12SerializeRootSignature") else {
        tracing::warn!("no host d3d12.dll to serialize root signatures");
        return E_NOTIMPL;
    };
    // SAFETY: the export has this signature; it takes what the title passed.
    unsafe {
        std::mem::transmute::<usize, Serialize>(address)(
            &without_console_flags(desc),
            version,
            blob,
            error,
        )
    }
}

/// `d3d12_xs!D3D12SerializeVersionedRootSignature`.
pub extern "system" fn serialize_versioned(
    desc: *const VersionedDesc,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
    let Some(address) = host_export(&FUNCTION, c"D3D12SerializeVersionedRootSignature") else {
        tracing::warn!("no host d3d12.dll to serialize root signatures");
        return E_NOTIMPL;
    };
    let desc = VersionedDesc {
        desc: without_console_flags(desc.desc),
        ..desc
    };
    // SAFETY: the export has this signature; it takes what the title passed.
    unsafe { std::mem::transmute::<usize, SerializeVersioned>(address)(&desc, blob, error) }
}

type Deserialize =
    unsafe extern "system" fn(*const u8, usize, *const Iid, *mut *mut c_void) -> HRESULT;

/// `d3d12_xs!D3D12CreateRootSignatureDeserializer`: our blobs are the
/// host's serialization, so the host's deserializer reads them, and its
/// object (IUnknown, then the description getter) is laid out as the
/// console's. The title's upscaler asks with the PC interface id.
pub extern "system" fn create_deserializer(
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut *mut c_void,
) -> HRESULT {
    static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
    deserializer(&FUNCTION, c"D3D12CreateRootSignatureDeserializer", blob, size, iid, out)
}

/// `d3d12_xs!D3D12CreateVersionedRootSignatureDeserializer` (the
/// same arguments as the unversioned one): the host's, for the same reason.
/// Its object's table (IUnknown, `GetRootSignatureDescAtVersion`,
/// `GetUnconvertedRootSignatureDesc`) and interface id (7f91ce67-...) are
/// the console's `ID3D12VersionedRootSignatureDeserializer`.
pub extern "system" fn create_versioned_deserializer(
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut *mut c_void,
) -> HRESULT {
    static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
    deserializer(&FUNCTION, c"D3D12CreateVersionedRootSignatureDeserializer", blob, size, iid, out)
}

fn deserializer(
    cache: &OnceLock<Option<usize>>,
    name: &CStr,
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut *mut c_void,
) -> HRESULT {
    // The host dereferences the interface id without checking it, so a null
    // one is answered here instead of crashing there; an empty blob is
    // malformed and rejected the same way.
    if blob.is_null() || size == 0 || iid.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let Some(address) = host_export(cache, name) else {
        tracing::warn!(?name, "no host d3d12.dll to deserialize root signatures");
        return E_NOTIMPL;
    };
    // SAFETY: the export has this signature; it takes what the title passed.
    unsafe { std::mem::transmute::<usize, Deserialize>(address)(blob, size, iid, out) }
}

/// `d3d12_xs!D3D10CreateBlob(size, out)`: a blob of `size` bytes, made by
/// the host's `D3DCreateBlob` (`d3dcompiler_47.dll`). Its object is the one
/// the host's serializers above hand out as the console's blob (IUnknown,
/// `GetBufferPointer`, `GetBufferSize`).
pub extern "system" fn create_blob(size: usize, out: *mut *mut c_void) -> HRESULT {
    type Create = unsafe extern "system" fn(usize, *mut *mut c_void) -> HRESULT;
    if out.is_null() {
        return E_INVALIDARG;
    }
    static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
    let Some(address) = system_export(&FUNCTION, "d3dcompiler_47.dll", c"D3DCreateBlob") else {
        tracing::warn!("no host d3dcompiler_47.dll to make blobs");
        // SAFETY: checked non-null.
        unsafe { out.write(std::ptr::null_mut()) };
        return E_NOTIMPL;
    };
    // SAFETY: the export has this signature; it takes what the title passed.
    unsafe { std::mem::transmute::<usize, Create>(address)(size, out) }
}

/// The guest ABI's table ranges, independently of the reconstructed host root.
#[cfg(windows)]
pub(crate) struct DescriptorTables(Vec<Vec<DescriptorRange>>);

#[cfg(windows)]
struct DescriptorRange {
    start: u64,
    end: Option<u64>,
    kind: u32,
    flags: u32,
}

#[cfg(windows)]
impl DescriptorTables {
    #[cfg(test)]
    pub(crate) fn volatile_srv(&self, slot: u8, offset: u32) -> bool {
        self.volatile_range(slot, offset, windows::Win32::Graphics::Direct3D12::D3D12_DESCRIPTOR_RANGE_TYPE_SRV)
    }

    pub(crate) fn volatile_range(&self, slot: u8, offset: u32, kind: windows::Win32::Graphics::Direct3D12::D3D12_DESCRIPTOR_RANGE_TYPE) -> bool {
        use windows::Win32::Graphics::Direct3D12::*;
        self.range_flags(slot, offset, kind, |flags|
            flags & D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE.0 as u32 != 0)
    }

    pub(crate) fn static_srv_volatile_data(&self, slot: u8, offset: u32) -> bool {
        use windows::Win32::Graphics::Direct3D12::*;
        self.range_flags(slot, offset, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, |flags|
            flags == D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE.0 as u32)
    }

    fn range_flags(&self, slot: u8, offset: u32, kind: windows::Win32::Graphics::Direct3D12::D3D12_DESCRIPTOR_RANGE_TYPE, matches: impl Fn(u32) -> bool) -> bool {
        let offset = u64::from(offset);
        self.0.get(usize::from(slot)).is_some_and(|ranges| ranges.iter().any(|range| {
            range.kind == kind.0 as u32
                && range.start <= offset && range.end.is_none_or(|end| offset < end)
                && matches(range.flags)
        }))
    }


    fn ranges(words: impl Iterator<Item = (u32, u32, u32, u32)>) -> Option<Vec<DescriptorRange>> {
        let mut next = Some(0);
        words.map(|(offset, slots, kind, flags)| {
            let start = if offset == u32::MAX { next? } else { u64::from(offset) };
            let end = (slots != u32::MAX).then(|| start + u64::from(slots));
            next = end;
            Some(DescriptorRange { start, end, kind, flags })
        }).collect()
    }
}

#[cfg(windows)]
struct Layout {
    tables: std::sync::Arc<DescriptorTables>,
    parameters: Vec<(windows::Win32::Graphics::Direct3D12::D3D12_ROOT_PARAMETER_TYPE, u32)>,
    identity: blake3::Hash,
}

#[cfg(windows)]
impl Layout {
    fn from_blob(blob: &[u8]) -> Option<Self> {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::Interface;
        let mut raw = std::ptr::null_mut();
        // SAFETY: the official deserializer copies data from this live blob.
        let root = unsafe {
            D3D12CreateVersionedRootSignatureDeserializer(blob.as_ptr().cast(), blob.len(),
                &ID3D12VersionedRootSignatureDeserializer::IID, &mut raw).ok()?;
            ID3D12VersionedRootSignatureDeserializer::from_raw(raw)
        };
        let mut parameters = Vec::new();
        // SAFETY: the decoded structures and their children live as long as
        // the deserializer. We copy parameter kinds, constant counts and table ranges.
        let tables = unsafe {
            let desc = root.GetUnconvertedRootSignatureDesc().as_ref()?;
            if desc.Version == D3D_ROOT_SIGNATURE_VERSION_1_0 {
                let v = desc.Anonymous.Desc_1_0;
                let flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE.0 as u32;
                array(v.pParameters, v.NumParameters).iter().map(|p| {
                    parameters.push((p.ParameterType, if p.ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS {
                        p.Anonymous.Constants.Num32BitValues
                    } else { 0 }));
                    if p.ParameterType != D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE { return Some(Vec::new()) }
                    let table = p.Anonymous.DescriptorTable;
                    DescriptorTables::ranges(array(table.pDescriptorRanges, table.NumDescriptorRanges).iter().map(|r| {
                        (r.OffsetInDescriptorsFromTableStart, r.NumDescriptors, r.RangeType.0 as u32, flags)
                    }))
                }).collect::<Option<_>>()?
            } else {
                let (params, count) = if desc.Version == D3D_ROOT_SIGNATURE_VERSION_1_1 {
                    let v = desc.Anonymous.Desc_1_1;
                    (v.pParameters, v.NumParameters)
                } else if desc.Version == D3D_ROOT_SIGNATURE_VERSION_1_2 {
                    let v = desc.Anonymous.Desc_1_2;
                    (v.pParameters, v.NumParameters)
                } else {
                    return None;
                };
                array(params, count).iter().map(|p| {
                    parameters.push((p.ParameterType, if p.ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS {
                        p.Anonymous.Constants.Num32BitValues
                    } else { 0 }));
                    if p.ParameterType != D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE { return Some(Vec::new()) }
                    let table = p.Anonymous.DescriptorTable;
                    DescriptorTables::ranges(array(table.pDescriptorRanges, table.NumDescriptorRanges).iter().map(|r| {
                        (r.OffsetInDescriptorsFromTableStart, r.NumDescriptors, r.RangeType.0 as u32, r.Flags.0 as u32)
                    }))
                }).collect::<Option<_>>()?
            }
        };
        Some(Self { tables: std::sync::Arc::new(DescriptorTables(tables)), parameters, identity: blake3::hash(blob) })
    }
}

#[cfg(windows)]
unsafe fn array<'a, T>(ptr: *const T, count: u32) -> &'a [T] {
    if count == 0 { &[] } else {
        // SAFETY: the deserializer owns count contiguous objects.
        unsafe { std::slice::from_raw_parts(ptr, count as usize) }
    }
}

#[cfg(windows)]
fn owns(this: This) -> bool {
    // SAFETY: any present root signature has a readable vtable pointer.
    !this.is_null() && std::ptr::eq(unsafe { this.cast::<*const *const ()>().read() }, FUNCTIONS.0.as_ptr())
}

#[cfg(windows)]
fn layout<'a>(this: This) -> Option<&'a Layout> {
    if !owns(this) { return None }
    // SAFETY: the guest root signature came from CreateRootSignature and is live for this call.
    let root = unsafe { &*this.cast::<RootSignature>() };
    root.layout.get_or_init(|| Layout::from_blob(&root.blob)).as_ref()
}

#[cfg(windows)]
pub(crate) fn descriptor_tables(this: This) -> Option<std::sync::Arc<DescriptorTables>> {
    Some(layout(this)?.tables.clone())
}

#[cfg(windows)]
pub(crate) fn indirect_root(
    this: This,
    ranges: &[crate::signature::Constants],
    views: &[crate::signature::View],
) -> Option<blake3::Hash> {
    let layout = layout(this)?;
    let constants_valid = ranges.iter().all(|range| layout.parameters.get(range.param as usize)
        .is_some_and(|&(_, words)| range.offset.checked_add(range.words).is_some_and(|end| end <= words)));
    let views_valid = views.iter().all(|view| layout.parameters.get(view.param as usize)
        .is_some_and(|&(kind, _)| kind == view.kind));
    (constants_valid && views_valid).then_some(layout.identity)
}

#[cfg(windows)]
#[derive(PartialEq, Eq)]
pub(crate) struct Reference(usize);

#[cfg(windows)]
impl Clone for Reference {
    fn clone(&self) -> Self {
        object::add_ref(self.0 as This);
        Self(self.0)
    }
}

#[cfg(windows)]
impl Reference {
    pub(crate) fn new(this: This) -> Option<Self> {
        if !owns(this) { return None }
        object::add_ref(this);
        Some(Self(this as usize))
    }

    pub(crate) fn is_same_object(&self, this: This) -> bool {
        self.0 == this as usize
    }

    pub(crate) fn checksum(&self) -> Option<String> {
        checksum(self.0 as This)
    }
}

#[cfg(windows)]
pub(crate) fn checksum(this: This) -> Option<String> {
    let mut vtable = [0; size_of::<usize>()];
    if this.is_null() || !crate::host::read_into(this.cast(), &mut vtable)
        || usize::from_ne_bytes(vtable) != FUNCTIONS.0.as_ptr() as usize
    {
        return None;
    }
    // SAFETY: the live object uses the root signature vtable.
    let root = unsafe { &*this.cast::<RootSignature>() };
    let blob = xorcist_shader::Container::parse(&root.blob).ok()?;
    Some(blob.digest.iter().map(|byte| format!("{byte:02x}")).collect())
}

#[cfg(windows)]
impl Drop for Reference {
    fn drop(&mut self) {
        release(self.0 as This);
    }
}

#[repr(C)]
struct RootSignature {
    object: Object,
    /// The serialized form, kept for translating pipelines later.
    blob: Vec<u8>,
    #[cfg(windows)]
    layout: OnceLock<Option<Layout>>,
}

/// Device method.
pub(crate) extern "system" fn create(
    _: This,
    _nodes: u32,
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if blob.is_null() || size == 0 {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes `size` bytes.
    let blob = unsafe { std::slice::from_raw_parts(blob, size) }.to_vec();
    tracing::debug!(size, "root signature");
    let root = Box::new(RootSignature {
        object: Object::new(&FUNCTIONS),
        blob,
        #[cfg(windows)]
        layout: OnceLock::new(),
    });
    object::hand_out(ROOT_SIGNATURE, root, iid, &ROOT_SIGNATURE_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ROOT_SIGNATURE_IIDS).then_some(this);
    object::answer(ROOT_SIGNATURE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<RootSignature>(this)
}

/// IUnknown 3, object 4, device child 1.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ROOT_SIGNATURE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};
const _: () = assert!(object::slots(&FUNCTIONS) >= object::console_slots::ROOT_SIGNATURE);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{E_NOINTERFACE, E_POINTER, S_FALSE, S_OK, slot};

    /// An interface we do not implement.
    const OTHER_IID: Iid = guid(0x5a5a_5a5a, 0x5a5a, 0x5a5a, [0x5a; 8]);

    /// The shim hands the blob to the host unchanged; `create` keeps it, so
    /// any bytes serve.
    const BLOB: [u8; 4] = [0x01, 0x02, 0x03, 0x04];

    fn created(iid: &Iid) -> This {
        let mut out = std::ptr::null();
        let hr = create(
            std::ptr::null(),
            0,
            BLOB.as_ptr(),
            BLOB.len(),
            iid,
            &mut out,
        );
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        out
    }

    /// The host's structures, field for field (64-bit layout).
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn descriptions_keep_the_pc_layout() {
        assert_eq!(std::mem::size_of::<Desc>(), 40);
        assert_eq!(std::mem::offset_of!(Desc, parameter_count), 0);
        assert_eq!(std::mem::offset_of!(Desc, parameters), 8);
        assert_eq!(std::mem::offset_of!(Desc, sampler_count), 16);
        assert_eq!(std::mem::offset_of!(Desc, samplers), 24);
        assert_eq!(std::mem::offset_of!(Desc, flags), 32);
        assert_eq!(std::mem::size_of::<VersionedDesc>(), 48);
        assert_eq!(std::mem::offset_of!(VersionedDesc, version), 0);
        assert_eq!(std::mem::offset_of!(VersionedDesc, desc), 8);
    }

    #[test]
    fn console_flags_are_dropped_and_the_rest_kept() {
        assert_eq!(CONSOLE_FLAGS, 0xff00_0000);
        let desc = Desc {
            parameter_count: 2,
            parameters: BLOB.as_ptr().cast(),
            sampler_count: 1,
            samplers: BLOB.as_ptr().cast(),
            flags: 0xffff_ffff,
        };
        let plain = without_console_flags(desc);
        assert_eq!(plain.flags, 0x00ff_ffff);
        assert_eq!((plain.parameter_count, plain.sampler_count), (2, 1));
        assert!(std::ptr::eq(plain.parameters, desc.parameters));
        assert!(std::ptr::eq(plain.samplers, desc.samplers));

        let low = Desc {
            flags: 0x00ab_cdef,
            ..desc
        };
        assert_eq!(without_console_flags(low).flags, 0x00ab_cdef);
        let none = Desc { flags: 0, ..desc };
        assert_eq!(without_console_flags(none).flags, 0);
    }

    #[test]
    fn serializers_reject_a_null_description() {
        let mut blob = std::ptr::null_mut();
        let mut error = std::ptr::null_mut();
        assert_eq!(
            serialize(std::ptr::null(), 1, &mut blob, &mut error),
            E_INVALIDARG
        );
        assert_eq!(
            serialize_versioned(std::ptr::null(), &mut blob, &mut error),
            E_INVALIDARG
        );
        assert!(blob.is_null() && error.is_null());
    }

    #[cfg(windows)]
    #[test]
    fn descriptor_volatility_uses_the_range_kind_and_table_offset() {
        use windows::Win32::Graphics::Direct3D12::*;
        let srv = D3D12_DESCRIPTOR_RANGE_TYPE_SRV.0 as u32;
        let uav = D3D12_DESCRIPTOR_RANGE_TYPE_UAV.0 as u32;
        let descriptor = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE.0 as u32;
        let data = D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE.0 as u32;
        let tables = DescriptorTables(vec![
            DescriptorTables::ranges([(0, 2, srv, data), (u32::MAX, 3, srv, descriptor), (7, 1, uav, descriptor)].into_iter()).unwrap(),
            DescriptorTables::ranges([(3, u32::MAX, srv, descriptor)].into_iter()).unwrap(),
        ]);
        assert!(!tables.volatile_srv(0, 1));
        assert!(tables.volatile_srv(0, 2));
        assert!(tables.volatile_srv(0, 4));
        assert!(!tables.volatile_srv(0, 5));
        assert!(!tables.volatile_srv(0, 7));
        assert!(!tables.volatile_srv(1, 2));
        assert!(tables.volatile_srv(1, u32::MAX));
        assert!(!tables.volatile_srv(2, 0));
    }

    /// A null `riid` used to be forwarded to the host, which dereferences it
    /// (an access violation in `d3d12.dll`); an empty blob is malformed.
    #[test]
    fn deserializer_creation_rejects_missing_arguments() {
        let iid = ROOT_SIGNATURE_IIDS[0];
        let mut out = std::ptr::null_mut();
        assert_eq!(
            create_deserializer(std::ptr::null(), BLOB.len(), &iid, &mut out),
            E_INVALIDARG
        );
        assert_eq!(
            create_deserializer(BLOB.as_ptr(), BLOB.len(), std::ptr::null(), &mut out),
            E_INVALIDARG
        );
        assert_eq!(
            create_deserializer(BLOB.as_ptr(), 0, &iid, &mut out),
            E_INVALIDARG
        );
        assert_eq!(
            create_deserializer(BLOB.as_ptr(), BLOB.len(), &iid, std::ptr::null_mut()),
            E_INVALIDARG
        );
        assert!(out.is_null());
    }

    #[test]
    fn versioned_deserializer_creation_rejects_missing_arguments() {
        let iid = ROOT_SIGNATURE_IIDS[0];
        let mut out = std::ptr::null_mut();
        let create = create_versioned_deserializer;
        assert_eq!(create(std::ptr::null(), BLOB.len(), &iid, &mut out), E_INVALIDARG);
        assert_eq!(create(BLOB.as_ptr(), BLOB.len(), std::ptr::null(), &mut out), E_INVALIDARG);
        assert_eq!(create(BLOB.as_ptr(), 0, &iid, &mut out), E_INVALIDARG);
        assert!(out.is_null());
    }

    /// A blob holds the bytes asked for, read back through its own table
    /// (GetBufferPointer 0x18, GetBufferSize 0x20).
    #[cfg(windows)]
    #[test]
    fn blobs_have_the_size_asked_for() {
        use crate::object::slot;
        assert_eq!(create_blob(16, std::ptr::null_mut()), E_INVALIDARG);
        let mut blob = std::ptr::null_mut();
        assert_eq!(create_blob(48, &mut blob), crate::object::S_OK);
        let blob = blob.cast_const().cast::<Object>();
        let data = slot::<extern "system" fn(This) -> *mut u8>(blob, 0x18)(blob);
        let size = slot::<extern "system" fn(This) -> usize>(blob, 0x20)(blob);
        assert!(!data.is_null());
        assert_eq!(size, 48);
        // SAFETY: the blob's 48 bytes.
        unsafe { data.write_bytes(0xab, 48) };
        assert_eq!(slot::<extern "system" fn(This) -> u32>(blob, 0x10)(blob), 0);
    }

    #[test]
    fn creating_a_root_signature_checks_its_arguments() {
        let iid = ROOT_SIGNATURE_IIDS[0];
        let mut out = std::ptr::null();
        assert_eq!(
            create(
                std::ptr::null(),
                0,
                std::ptr::null(),
                BLOB.len(),
                &iid,
                &mut out
            ),
            E_INVALIDARG
        );
        assert_eq!(
            create(std::ptr::null(), 0, BLOB.as_ptr(), 0, &iid, &mut out),
            E_INVALIDARG
        );
        assert!(out.is_null());

        // An unknown interface is dropped, and the answer is null.
        assert_eq!(
            create(
                std::ptr::null(),
                0,
                BLOB.as_ptr(),
                BLOB.len(),
                &OTHER_IID,
                &mut out
            ),
            E_NOINTERFACE
        );
        assert!(out.is_null());
        assert_eq!(
            create(
                std::ptr::null(),
                0,
                BLOB.as_ptr(),
                BLOB.len(),
                std::ptr::null(),
                &mut out
            ),
            E_NOINTERFACE
        );
        assert!(out.is_null());

        // Nowhere to write means the title only asked whether creation works.
        assert_eq!(
            create(
                std::ptr::null(),
                0,
                BLOB.as_ptr(),
                BLOB.len(),
                &iid,
                std::ptr::null_mut()
            ),
            S_FALSE
        );
    }

    #[test]
    fn every_known_interface_creates_a_working_object() {
        let root = created(&ROOT_SIGNATURE_IIDS[0]);
        let query = slot::<extern "system" fn(This, *const Iid, *mut This) -> HRESULT>(root, 0);
        for iid in &ROOT_SIGNATURE_IIDS {
            let mut out = std::ptr::null();
            assert_eq!(query(root, iid, &mut out), S_OK);
            assert!(std::ptr::eq(out, root));
            assert_eq!(object::release(out), 1, "the original reference remains");
        }
        let mut out = std::ptr::null();
        assert_eq!(query(root, &OTHER_IID, &mut out), E_NOINTERFACE);
        assert!(out.is_null());
        assert_eq!(query(root, std::ptr::null(), &mut out), E_NOINTERFACE);
        assert_eq!(
            query(root, &ROOT_SIGNATURE_IIDS[0], std::ptr::null_mut()),
            E_POINTER
        );
        assert_eq!(object::release(root), 0);
    }

    #[test]
    fn the_table_has_the_object_and_device_child_slots() {
        let root = created(&ROOT_SIGNATURE_IIDS[1]);
        // SetPrivateDataInterface is the one object method left out.
        assert_eq!(
            slot::<extern "system" fn() -> HRESULT>(root, 0x28)(),
            E_NOTIMPL
        );
        assert_eq!(
            slot::<extern "system" fn(This, *const u16) -> HRESULT>(root, 0x30)(
                root,
                std::ptr::null()
            ),
            S_OK
        );
        // GetDevice: an unknown interface is answered, not dereferenced.
        let mut device = std::ptr::null();
        let get_device =
            slot::<extern "system" fn(This, *const Iid, *mut This) -> HRESULT>(root, 0x38);
        assert_eq!(
            get_device(root, std::ptr::null(), &mut device),
            E_NOINTERFACE
        );
        assert!(device.is_null());
        assert_eq!(object::release(root), 0);
    }

    /// One 32-bit constant at b0, serialized by the host, then created.
    #[cfg(windows)]
    #[test]
    fn host_serialized_blobs_create_root_signatures() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_ROOT_CONSTANTS, D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_0,
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, D3D12_SHADER_VISIBILITY_ALL,
        };
        let parameter = D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 1,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let desc = Desc {
            parameter_count: 1,
            parameters: (&raw const parameter).cast(),
            sampler_count: 0,
            samplers: std::ptr::null(),
            flags: 0x0100_0001,
        };
        let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(serialize(&desc, 1, &mut blob, &mut error), S_OK);
        let blob = blob.cast_const().cast::<Object>();
        let data = slot::<extern "system" fn(This) -> *const u8>(blob, 0x18)(blob);
        let size = slot::<extern "system" fn(This) -> usize>(blob, 0x20)(blob);
        assert!(size > 0);
        let null = std::ptr::null();
        let mut root = null;
        assert_eq!(
            create(null, 0, data, size, &ROOT_SIGNATURE_IIDS[0], &mut root),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u32>(root, 0x10)(root), 0);
        slot::<extern "system" fn(This) -> u32>(blob, 0x10)(blob);
    }

    /// The host's deserializer reads our blobs back (the upscaler's call).
    #[cfg(windows)]
    #[test]
    fn our_blobs_deserialize_on_the_host() {
        use windows::Win32::Graphics::Direct3D12::ID3D12RootSignatureDeserializer;
        use windows::core::Interface;
        let desc = VersionedDesc {
            version: 1,
            desc: Desc {
                parameter_count: 0,
                parameters: std::ptr::null(),
                sampler_count: 0,
                samplers: std::ptr::null(),
                flags: 1,
            },
        };
        let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(serialize_versioned(&desc, &mut blob, &mut error), S_OK);
        let blob = blob.cast_const().cast::<Object>();
        let data = slot::<extern "system" fn(This) -> *const u8>(blob, 0x18)(blob);
        let size = slot::<extern "system" fn(This) -> usize>(blob, 0x20)(blob);
        let iid: Iid = ID3D12RootSignatureDeserializer::IID.to_u128().to_be_bytes();
        let iid = guid(
            u32::from_be_bytes(iid[0..4].try_into().unwrap()),
            u16::from_be_bytes(iid[4..6].try_into().unwrap()),
            u16::from_be_bytes(iid[6..8].try_into().unwrap()),
            iid[8..16].try_into().unwrap(),
        );
        let mut out = std::ptr::null_mut();
        assert_eq!(create_deserializer(data, size, &iid, &mut out), S_OK);
        // SAFETY: the host handed out this interface.
        let deserializer = unsafe { ID3D12RootSignatureDeserializer::from_raw(out) };
        // SAFETY: valid while the deserializer lives.
        let read = unsafe { &*deserializer.GetRootSignatureDesc() };
        assert_eq!((read.NumParameters, read.Flags.0), (0, 1));
        slot::<extern "system" fn(This) -> u32>(blob, 0x10)(blob);
    }

    /// Version 1.0 through the versioned entry point, with a console flag.
    #[cfg(windows)]
    #[test]
    fn versioned_descriptions_serialize_on_the_host() {
        let desc = VersionedDesc {
            version: 1,
            desc: Desc {
                parameter_count: 0,
                parameters: std::ptr::null(),
                sampler_count: 0,
                samplers: std::ptr::null(),
                flags: 0x0200_0001,
            },
        };
        let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(serialize_versioned(&desc, &mut blob, &mut error), S_OK);
        let blob = blob.cast_const().cast::<Object>();
        assert!(slot::<extern "system" fn(This) -> usize>(blob, 0x20)(blob) > 0);
        slot::<extern "system" fn(This) -> u32>(blob, 0x10)(blob);
        assert_eq!(
            serialize_versioned(std::ptr::null(), &mut blob.cast_mut().cast(), &mut error),
            E_INVALIDARG
        );
    }

    /// Truncated and nonsense blobs reach the host, which rejects them
    /// without writing an object.
    #[cfg(windows)]
    #[test]
    fn malformed_blobs_are_rejected_by_the_host() {
        use windows::Win32::Graphics::Direct3D12::ID3D12RootSignatureDeserializer;
        use windows::core::Interface;
        let desc = VersionedDesc {
            version: 1,
            desc: Desc {
                parameter_count: 0,
                parameters: std::ptr::null(),
                sampler_count: 0,
                samplers: std::ptr::null(),
                flags: 1,
            },
        };
        let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(serialize_versioned(&desc, &mut blob, &mut error), S_OK);
        let blob = blob.cast_const().cast::<Object>();
        let data = slot::<extern "system" fn(This) -> *const u8>(blob, 0x18)(blob);
        let size = slot::<extern "system" fn(This) -> usize>(blob, 0x20)(blob);
        let iid: Iid = ID3D12RootSignatureDeserializer::IID.to_u128().to_be_bytes();
        let iid = guid(
            u32::from_be_bytes(iid[0..4].try_into().unwrap()),
            u16::from_be_bytes(iid[4..6].try_into().unwrap()),
            u16::from_be_bytes(iid[6..8].try_into().unwrap()),
            iid[8..16].try_into().unwrap(),
        );
        let mut out = std::ptr::null_mut();
        assert_eq!(
            create_deserializer(data, size - 1, &iid, &mut out),
            E_INVALIDARG
        );
        assert!(out.is_null());
        let garbage = [0xffu8; 64];
        assert_eq!(
            create_deserializer(garbage.as_ptr(), garbage.len(), &iid, &mut out),
            E_INVALIDARG
        );
        assert!(out.is_null());
        slot::<extern "system" fn(This) -> u32>(blob, 0x10)(blob);
    }
}
