//! Gen9 command signatures own their indirect record schema. The address-free
//! dispatch subset can use the current GPU argument/count buffers verbatim
//! when the translated root signature represents each DWORD in record order.
//! With zero commands, typed root views can be reset without resolving any GPU addresses.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{
    self, COMMAND_SIGNATURE, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid,
};
use crate::resource::PAGEABLE_IIDS;

const SIGNATURE_IIDS: [Iid; 4] = [
    guid(
        0xc36a797c,
        0xec80,
        0x4f0a,
        [0x89, 0x85, 0xa7, 0xb2, 0x47, 0x50, 0x82, 0xd1],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Desc {
    stride: u32,
    count: u32,
    /// Each a type and up to three 32-bit fields.
    arguments: *const [u32; 4],
    nodes: u32,
}

#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;
#[cfg(windows)]
use windows::core::Interface;

#[cfg(windows)]
const DISPATCH: u32 = 2;
#[cfg(windows)]
const CONSTANT: u32 = 5;
#[cfg(windows)]
const CBV: u32 = 6;
#[cfg(windows)]
const SRV: u32 = 7;
#[cfg(windows)]
const UAV: u32 = 8;
#[cfg(windows)]
const DISPATCH_SINGLE: u32 = 105;

/// The Gen9 ABI's CONSTANT argument contains these three UINTs in this order.
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Constants {
    pub param: u32,
    pub offset: u32,
    pub words: u32,
}

#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct View {
    pub param: u32,
    pub kind: D3D12_ROOT_PARAMETER_TYPE,
}

#[cfg(windows)]
struct NativeDispatch {
    constants: Vec<Constants>,
    views: Vec<View>,
    root: Option<blake3::Hash>,
    host: std::sync::Mutex<Vec<HostDispatch>>,
}

#[cfg(windows)]
struct HostDispatch {
    root: ID3D12RootSignature,
    ranges: Vec<Constants>,
    object: ID3D12CommandSignature,
}

#[repr(C)]
struct Signature {
    object: Object,
    stride: u32,
    arguments: Vec<[u32; 4]>,
    #[cfg(windows)]
    dispatch: Option<std::sync::Arc<NativeDispatch>>,
}

/// Device method.
pub(crate) extern "system" fn create(
    _: This,
    desc: *const Desc,
    root: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.arguments.is_null() && desc.count > 0 {
        return E_INVALIDARG;
    }
    let arguments = if desc.count == 0 {
        Vec::new()
    } else {
        // SAFETY: the title passes `count` argument descriptions.
        unsafe { std::slice::from_raw_parts(desc.arguments, desc.count as usize) }.to_vec()
    };
    #[cfg(windows)]
    let dispatch = native_layout(desc.stride, desc.nodes, &arguments, root);
    #[cfg(not(windows))]
    let _ = root;
    tracing::debug!(stride = desc.stride, ?arguments, "command signature");
    let signature = Box::new(Signature {
        object: Object::new(&FUNCTIONS),
        stride: desc.stride,
        arguments,
        #[cfg(windows)]
        dispatch: dispatch.map(std::sync::Arc::new),
    });
    object::hand_out(COMMAND_SIGNATURE, signature, iid, &SIGNATURE_IIDS, out)
}

/// A signature's record stride and arguments (type, then up to three
/// fields each).
pub(crate) fn layout<'a>(this: This) -> Option<(u32, &'a [[u32; 4]])> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our signatures.
    let s = unsafe { &*this.cast::<Signature>() };
    Some((s.stride, &s.arguments))
}

#[cfg(windows)]
fn native_layout(stride: u32, nodes: u32, arguments: &[[u32; 4]], root: This) -> Option<NativeDispatch> {
    let (terminal, prefix) = arguments.split_last()?;
    match terminal {
        [DISPATCH, ..] => {}
        // Gen9 places the launch flags in the command signature. With none
        // set, a single argument consumes the same three DWORDs as DISPATCH.
        [DISPATCH_SINGLE, 0, ..] if prefix.is_empty() => {}
        _ => return None,
    }
    let mut constants = Vec::<Constants>::new();
    let mut views = Vec::<View>::new();
    let mut minimum = size_of::<D3D12_DISPATCH_ARGUMENTS>() as u32;
    let mut previous = None;
    for &[kind, param, offset, words] in prefix {
        let start = if kind == CONSTANT { offset } else { 0 };
        if previous.is_some_and(|end| (param, start) < end) { return None; }
        let bytes = if kind == CONSTANT {
            let end = offset.checked_add(words)?;
            if words == 0 || end > 64 { return None; }
            constants.push(Constants { param, offset, words });
            previous = Some((param, end));
            words * 4
        } else {
            let kind = match kind {
                CBV => D3D12_ROOT_PARAMETER_TYPE_CBV,
                SRV => D3D12_ROOT_PARAMETER_TYPE_SRV,
                UAV => D3D12_ROOT_PARAMETER_TYPE_UAV,
                _ => return None,
            };
            views.push(View { param, kind });
            previous = Some((param, u32::MAX));
            size_of::<u64>() as u32
        };
        minimum = minimum.checked_add(bytes)?;
    }
    if nodes > 1 || stride < minimum || !stride.is_multiple_of(4) { return None; }
    let root = if prefix.is_empty() { None } else {
        Some(crate::root::indirect_root(root, &constants, &views)?)
    };
    Some(NativeDispatch { constants, views, root, host: Default::default() })
}

#[cfg(windows)]
pub(crate) struct Dispatch {
    pub stride: u32,
    spec: std::sync::Arc<NativeDispatch>,
}

#[cfg(windows)]
pub(crate) fn dispatch(this: This) -> Option<Dispatch> {
    if this.is_null() { return None; }
    // SAFETY: this is a live guest command signature for the recording call.
    let signature = unsafe { &*this.cast::<Signature>() };
    Some(Dispatch { stride: signature.stride, spec: signature.dispatch.as_ref()?.clone() })
}

#[cfg(windows)]
impl Dispatch {
    pub fn constants(&self) -> &[Constants] { &self.spec.constants }
    pub fn views(&self) -> &[View] { &self.spec.views }

    pub fn matches_root(&self, root: Option<blake3::Hash>) -> bool {
        self.spec.root.is_none() || self.spec.root == root
    }

    pub fn host(
        &self, device: &ID3D12Device, root: &ID3D12RootSignature, ranges: Vec<Constants>,
    ) -> windows::core::Result<ID3D12CommandSignature> {
        let mut cache = self.spec.host.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = cache.iter().find(|entry| entry.root.as_raw() == root.as_raw() && entry.ranges == ranges) {
            return Ok(entry.object.clone());
        }
        let mut args: Vec<_> = ranges.iter().map(|&Constants { param, offset, words }| D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                    RootParameterIndex: param, DestOffsetIn32BitValues: offset, Num32BitValuesToSet: words,
                },
            },
        }).collect();
        args.push(D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, ..Default::default() });
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: self.stride, NumArgumentDescs: args.len() as u32, pArgumentDescs: args.as_ptr(), NodeMask: 0,
        };
        let mut object = None::<ID3D12CommandSignature>;
        // SAFETY: the translated descriptors consume all source DWORDs in
        // their original order and target valid ranges of the live host root.
        unsafe { device.CreateCommandSignature(&desc, Some(root), &mut object)?; }
        let object = object.ok_or_else(windows::core::Error::empty)?;
        cache.push(HostDispatch { root: root.clone(), ranges, object: object.clone() });
        Ok(object)
    }
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &SIGNATURE_IIDS).then_some(this);
    object::answer(COMMAND_SIGNATURE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Signature>(this)
}

/// IUnknown 3, object 4, device child 1.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<COMMAND_SIGNATURE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};
const _: () = assert!(object::slots(&FUNCTIONS) >= object::console_slots::COMMAND_SIGNATURE);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{E_NOINTERFACE, E_POINTER, S_FALSE, S_OK, slot};

    #[cfg(windows)]
    #[test]
    fn flagless_single_dispatch_uses_standard_gpu_records() {
        let root = std::ptr::null();
        let single = [DISPATCH_SINGLE, 0, 0, 0];
        for stride in [12, 16] {
            let dispatch = native_layout(stride, 0, &[single], root).expect("standard dispatch record");
            assert!(dispatch.constants.is_empty());
            assert!(dispatch.root.is_none());
        }
        assert!(native_layout(8, 0, &[single], root).is_none());
        assert!(native_layout(14, 0, &[single], root).is_none());
        // USE_THREAD_DIMENSIONS changes the meaning of the three DWORDs.
        assert!(native_layout(12, 0, &[[DISPATCH_SINGLE, 0x20, 0, 0]], root).is_none());
    }

    #[cfg(windows)]
    #[test]
    fn root_view_dispatch_uses_packed_addresses_and_exact_root_kinds() {
        let mut root = std::ptr::null();
        let descriptor = |kind, register| D3D12_ROOT_PARAMETER {
            ParameterType: kind,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: register, RegisterSpace: 0 },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS { Num32BitValues: 3, ..Default::default() },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            descriptor(D3D12_ROOT_PARAMETER_TYPE_CBV, 1),
            descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32, pParameters: params.as_ptr(), ..Default::default()
        };
        let mut blob = None;
        // SAFETY: serialization copies the parameter array while it is live.
        unsafe { D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1_0, &mut blob, None) }.unwrap();
        let blob = blob.unwrap();
        // SAFETY: the blob owns the bytes passed to the guest implementation.
        let (data, size) = unsafe { (blob.GetBufferPointer().cast(), blob.GetBufferSize()) };
        assert_eq!(crate::root::create(std::ptr::null(), 0, data, size,
            &crate::root::ROOT_SIGNATURE_IIDS[0], &mut root), S_OK);
        let mut args = [[CONSTANT, 0, 1, 1], [CBV, 1, 0, 0], [SRV, 2, 0, 0], [UAV, 3, 0, 0],
            [DISPATCH, 0, 0, 0]];
        let layout = native_layout(40, 0, &args, root).expect("constant and three UINT64 views before dispatch");
        assert_eq!(layout.views, [
            View { param: 1, kind: D3D12_ROOT_PARAMETER_TYPE_CBV },
            View { param: 2, kind: D3D12_ROOT_PARAMETER_TYPE_SRV },
            View { param: 3, kind: D3D12_ROOT_PARAMETER_TYPE_UAV },
        ]);
        assert!(native_layout(36, 0, &args, root).is_none());
        assert!(native_layout(40, 0, &args, std::ptr::null()).is_none());
        args[2][0] = UAV;
        assert!(native_layout(40, 0, &args, root).is_none());
        args[2] = args[1];
        assert!(native_layout(40, 0, &args, root).is_none());
        assert_eq!(slot::<extern "system" fn(This) -> u32>(root, 0x10)(root), 0);
    }

    #[test]
    fn null_or_argument_free_descriptions_are_rejected() {
        let null = std::ptr::null();
        let mut signature = null;
        // No description at all.
        assert_eq!(
            create(
                null,
                std::ptr::null(),
                null,
                &SIGNATURE_IIDS[0],
                &mut signature
            ),
            E_INVALIDARG
        );
        assert!(signature.is_null());
        // A count of arguments with nothing behind the pointer.
        let argumentless = Desc {
            stride: 16,
            count: 3,
            arguments: std::ptr::null(),
            nodes: 0,
        };
        assert_eq!(
            create(
                null,
                &argumentless,
                null,
                &SIGNATURE_IIDS[0],
                &mut signature
            ),
            E_INVALIDARG
        );
        assert!(signature.is_null());
    }

    #[test]
    fn signatures_without_arguments_stay_empty() {
        let null = std::ptr::null();
        // Zero arguments and no pointer is a valid, if useless, signature.
        let empty = Desc {
            stride: 16,
            count: 0,
            arguments: std::ptr::null(),
            nodes: 0,
        };
        let mut signature = null;
        assert_eq!(
            create(null, &empty, null, &SIGNATURE_IIDS[0], &mut signature),
            S_OK
        );
        let (stride, arguments) = layout(signature).expect("one of our signatures");
        assert_eq!(stride, 16);
        assert!(arguments.is_empty());
        assert_eq!(
            slot::<extern "system" fn(This) -> u32>(signature, 0x10)(signature),
            0
        );
        // The argument pointer is not read when the count is zero.
        let none: [[u32; 4]; 0] = [];
        let unread = Desc {
            stride: 16,
            count: 0,
            arguments: none.as_ptr(),
            nodes: 0,
        };
        let mut signature = null;
        assert_eq!(
            create(null, &unread, null, &SIGNATURE_IIDS[1], &mut signature),
            S_OK
        );
        let (_, arguments) = layout(signature).expect("one of our signatures");
        assert!(arguments.is_empty());
        assert_eq!(
            slot::<extern "system" fn(This) -> u32>(signature, 0x10)(signature),
            0
        );
    }

    #[test]
    fn arguments_are_copied_out_of_title_memory() {
        // A title reuses the memory its description lived in, while
        // ExecuteIndirect reads the layout long after creation.
        assert!(
            layout(std::ptr::null()).is_none(),
            "no signature, no layout"
        );
        let draw = [0u32, 3, 1, 0]; // three vertices, one instance
        let dispatch = [2u32, 4, 1, 1]; // dispatch 4x1x1 groups
        let expected = [draw, dispatch];
        let mut title_memory = expected;
        let desc = Desc {
            stride: 20,
            count: 2,
            arguments: title_memory.as_ptr(),
            nodes: 0,
        };
        let null = std::ptr::null();
        let mut signature = null;
        assert_eq!(
            create(null, &desc, null, &SIGNATURE_IIDS[0], &mut signature),
            S_OK
        );
        title_memory.fill([9, 9, 9, 9]);
        let (stride, arguments) = layout(signature).expect("one of our signatures");
        assert_eq!(stride, 20);
        assert_eq!(arguments, &expected[..]);
        assert_eq!(
            slot::<extern "system" fn(This) -> u32>(signature, 0x10)(signature),
            0
        );
    }

    #[test]
    fn signatures_answer_their_interfaces_and_count_references() {
        let arguments = [[2u32, 4, 1, 1]]; // dispatch 4x1x1 groups
        let desc = Desc {
            stride: 12,
            count: 1,
            arguments: arguments.as_ptr(),
            nodes: 0,
        };
        let null = std::ptr::null();
        let mut signature = null;
        assert_eq!(
            create(null, &desc, null, &SIGNATURE_IIDS[0], &mut signature),
            S_OK
        );
        assert!(!signature.is_null());
        let query =
            slot::<extern "system" fn(This, *const Iid, *mut This) -> HRESULT>(signature, 0x0);
        // Every interface the signature answers to hands out the same object.
        for iid in &SIGNATURE_IIDS {
            let mut out = null;
            assert_eq!(query(signature, iid, &mut out), S_OK);
            assert_eq!(out as usize, signature as usize);
        }
        // An unknown interface writes null behind and reports it missing.
        let unknown = [0u8; 16];
        let mut out = signature;
        assert_eq!(query(signature, &unknown, &mut out), E_NOINTERFACE);
        assert!(out.is_null());
        // A null interface id is tolerated rather than matched.
        let mut out = signature;
        assert_eq!(query(signature, std::ptr::null(), &mut out), E_NOINTERFACE);
        assert!(out.is_null());
        // No room for the answer is a pointer error.
        assert_eq!(query(signature, &unknown, std::ptr::null_mut()), E_POINTER);
        // References: one from creation, four from the queries, one added;
        // each release hands back what is left, the last frees the signature.
        assert_eq!(
            slot::<extern "system" fn(This) -> u32>(signature, 0x8)(signature),
            6
        );
        let release = slot::<extern "system" fn(This) -> u32>(signature, 0x10);
        for left in [5, 4, 3, 2, 1, 0] {
            assert_eq!(release(signature), left);
        }
    }

    #[test]
    fn creation_without_an_out_pointer_only_probes() {
        let arguments = [[2u32, 4, 1, 1]]; // dispatch 4x1x1 groups
        let desc = Desc {
            stride: 12,
            count: 1,
            arguments: arguments.as_ptr(),
            nodes: 0,
        };
        // A known interface with no out pointer asks whether creation would
        // succeed; the signature is dropped instead of handed out.
        assert_eq!(
            create(
                std::ptr::null(),
                &desc,
                std::ptr::null(),
                &SIGNATURE_IIDS[0],
                std::ptr::null_mut()
            ),
            S_FALSE
        );
        // A null interface id is tolerated: no interface, no signature.
        let mut signature = std::ptr::null();
        assert_eq!(
            create(
                std::ptr::null(),
                &desc,
                std::ptr::null(),
                std::ptr::null(),
                &mut signature
            ),
            E_NOINTERFACE
        );
        assert!(signature.is_null());
    }
}
