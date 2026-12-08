//! Gen9 DMA command-list ABI and immutable buffer-copy recordings.
use std::sync::{Arc, Mutex};

use crate::gpu_va::{DmaCopy, DmaRecording};
use crate::object::{self, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid};

const IID: Iid = guid(0x30bc77b9, 0x8379, 0x4b25, [0x95, 0xde, 0xb8, 0x58, 0x8c, 0x42, 0x27, 0x5d]);
const IIDS: [Iid; 4] = [IID, super::LIST_IIDS[0], super::LIST_IIDS[8], super::LIST_IIDS[9]];
const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;

#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    // Keep inline console packet emission disabled, as for graphics lists.
    console_words: [u64; 256],
    recording: Mutex<Recording>,
}

#[derive(Default)]
struct Recording {
    copies: Vec<DmaCopy>,
    sealed: Option<DmaRecording>,
}

pub(super) fn create(iid: *const Iid, out: *mut This) -> HRESULT {
    object::hand_out(LIST, Box::new(List {
        object: Object::new(&FUNCTIONS), kind: 3, console_words: [0; 256], recording: Mutex::default(),
    }), iid, &IIDS, out)
}

pub(crate) fn is_dma(this: This) -> bool {
    unsafe { this.as_ref() }.is_some_and(|object| object.has_table(&FUNCTIONS))
}

fn recording(this: This) -> std::sync::MutexGuard<'static, Recording> {
    // SAFETY: all callers have a live object using this interface's table.
    unsafe { &*this.cast::<List>() }.recording.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn sealed(this: This) -> Option<DmaRecording> {
    recording(this).sealed.clone()
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &IIDS).then_some(this), out)
}

extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}

extern "system" fn kind(_: This) -> u32 {
    3
}

extern "system" fn close(this: This) -> HRESULT {
    let mut list = recording(this);
    if list.sealed.is_some() {
        return E_FAIL;
    }
    list.sealed = Some(Arc::from(std::mem::take(&mut list.copies)));
    S_OK
}

extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() || !pipeline.is_null() {
        return E_INVALIDARG;
    }
    let mut list = recording(this);
    if list.sealed.take().is_none() {
        return E_FAIL;
    }
    S_OK
}

extern "system" fn copy_buffer(
    this: This, destination: This, dst: u64, source: This, src: u64, bytes: u64,
) {
    if bytes == 0 {
        return;
    }
    let get_buffer = |object, at: u64| {
        crate::resource::native_gpu_buffer(object)
            .filter(|(_, size)| at.checked_add(bytes).is_some_and(|end| end <= *size))
            .map(|(region, _)| region.clone())
            .unwrap_or_else(|| crate::host::fail(format_args!("DMA requires a registered linear GPU VA range")))
    };
    let source = get_buffer(source, src);
    let destination = get_buffer(destination, dst);
    push(this, DmaCopy { source, destination, source_offset: src, destination_offset: dst, bytes });
}

fn push(this: This, copy: DmaCopy) {
    if Arc::ptr_eq(&copy.source, &copy.destination) {
        crate::host::fail(format_args!("DMA copy within a single native buffer requires a different lowering"));
    }
    let mut list = recording(this);
    if list.sealed.is_some() {
        crate::host::fail(format_args!("recording a DMA copy after Close"));
    }
    list.copies.push(copy);
}

extern "system" fn copy_memory(this: This, destination: u64, source: u64, bytes: u64, flags: u32) {
    if flags != 0 {
        crate::host::fail(format_args!("unsupported Gen9 DMA CopyMemoryToMemoryX flags {flags:#x}"));
    }
    if bytes == 0 {
        return;
    }
    let (source, source_offset) = crate::gpu_va::resolve(source, bytes)
        .unwrap_or_else(|| crate::host::fail(format_args!("DMA source escapes the registered GPU VA range")));
    let (destination, destination_offset) = crate::gpu_va::resolve(destination, bytes)
        .unwrap_or_else(|| crate::host::fail(format_args!("DMA destination escapes the registered GPU VA range")));
    push(this, DmaCopy { source, destination, source_offset, destination_offset, bytes });
}

extern "system" fn copy_resource(this: This, destination: This, source: This) {
    let size = |object| crate::resource::native_gpu_buffer(object).map(|(_, size)| size)
        .unwrap_or_else(|| crate::host::fail(format_args!("DMA CopyResource requires linear GPU buffers")));
    let bytes = size(source);
    if size(destination) != bytes {
        crate::host::fail(format_args!("DMA CopyResource buffer sizes differ"));
    }
    copy_buffer(this, destination, 0, source, 0, bytes);
}

extern "system" fn unsupported(_: This) {
    crate::host::fail(format_args!("unimplemented Gen9 DMA list operation"));
}

// d3d12_xs.h: D3D12DmaCommandList_Function_Table.
static FUNCTIONS: Table<34> = Table({
    let mut methods = [unsupported as *const (); 34];
    methods = object::d3d12_object(methods);
    methods[0] = query as *const ();
    methods[1] = object::add_ref as *const ();
    methods[2] = release as *const ();
    methods[7] = object::parent_device as *const ();
    methods[8] = kind as *const ();
    methods[9] = close as *const ();
    methods[10] = reset as *const ();
    methods[11] = copy_buffer as *const ();
    methods[13] = copy_resource as *const ();
    methods[24] = copy_memory as *const ();
    methods
});
