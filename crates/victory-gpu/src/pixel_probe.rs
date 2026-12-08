//! Terminal diagnostic replay of one pixel draw on its guest queue. The
//! capture request lives with the other local capture inputs, outside Git.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicUsize, Ordering};
use victory_shader::emit::PixelTextureProbe;
use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host, transition};

pub(crate) struct Request {
    pub(crate) pixel: String,
    pub(crate) root: u8,
    pub(crate) table_offset: u32,
    pub(crate) shader: PixelTextureProbe,
}

pub(crate) fn request() -> Option<&'static Request> {
    static REQUEST: OnceLock<Option<Request>> = OnceLock::new();
    REQUEST.get_or_init(|| {
        // pixel hash, root slot, byte offset in table, followed by three
        // original instruction byte PCs (all numeric fields in hex).
        let file = std::fs::read_to_string(crate::capture::folder()?.join("pixel-probe.txt")).ok()?;
        let mut words = file.split_whitespace();
        let pixel = words.next()?.to_owned();
        let mut number = || u32::from_str_radix(words.next()?.trim_start_matches("0x"), 16).ok();
        let root = u8::try_from(number()?).ok()?;
        let bytes = number()?;
        if !bytes.is_multiple_of(4) {
            return None;
        }
        let shader = PixelTextureProbe {
            observed_load: number()? as usize, blocked_load: number()? as usize,
            blocked_root: root, blocked_table_offset: bytes / 4,
            constants_load: number()? as usize, record_capacity: 1 << 20,
        };
        Some(Request { pixel, root, table_offset: bytes / 4, shader })
    }).as_ref()
}

thread_local! {
    static UAV_ADDRESS: Cell<Option<u64>> = const { Cell::new(None) };
    static RECORDED: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    static GUEST_DRAW: Cell<bool> = const { Cell::new(false) };
}

pub(crate) fn uav_address() -> Option<u64> {
    UAV_ADDRESS.get()
}

pub(crate) fn in_guest_draw() -> bool {
    GUEST_DRAW.get()
}

pub(crate) fn with_guest_draw<T>(draw: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            GUEST_DRAW.set(self.0);
        }
    }
    let _reset = Reset(GUEST_DRAW.replace(true));
    draw()
}

pub(crate) struct Readback {
    gpu: ID3D12Resource,
    read: ID3D12Resource,
    bytes: u64,
    file: PathBuf,
}

impl Readback {
    pub(crate) fn new(list: &HostList, request: &Request) -> Option<Self> {
        let host = host()?;
        let bytes = request.shader.readback_bytes();
        let gpu = host.uav_buffer_now(bytes)?;
        let read = host.read_back_buffer(bytes)?;
        let header_size = PixelTextureProbe::DATA_OFFSET;
        let (upload, data) = host.upload_buffer_own(u64::from(header_size))?;
        let file = crate::capture::folder()?.join("pixel-probe-results.bin");
        let mut header = [0u8; PixelTextureProbe::DATA_OFFSET as usize];
        header[40..72].fill(u8::MAX);
        list.keep(&upload);
        list.keep(&gpu);
        list.keep(&read);
        // SAFETY: the upload is a dedicated mapped buffer of header_size
        // bytes. The local buffers have no guest aliases or previous use.
        unsafe {
            std::ptr::copy_nonoverlapping(header.as_ptr(), data, header.len());
            list.list.ResourceBarrier(&[transition(&gpu, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
            list.list.CopyBufferRegion(&gpu, 0, &upload, 0, u64::from(header_size));
            list.list.ResourceBarrier(&[transition(&gpu, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        }
        Some(Self { gpu, read, bytes, file })
    }

    pub(crate) fn bind<T>(&self, prepare: impl FnOnce() -> T) -> T {
        // SAFETY: the diagnostic owns the live unmapped UAV buffer.
        let gpu = unsafe { self.gpu.GetGPUVirtualAddress() };
        struct Reset(Option<u64>);
        impl Drop for Reset {
            fn drop(&mut self) {
                UAV_ADDRESS.set(self.0);
            }
        }
        let _reset = Reset(UAV_ADDRESS.replace(Some(gpu)));
        prepare()
    }

    pub(crate) fn record_end(self, list: &HostList) {
        // SAFETY: the terminal probe wrote gpu in UAV state, and read is
        // a READBACK buffer in COPY_DEST for the whole interval.
        unsafe {
            list.list.ResourceBarrier(&[transition(&self.gpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.list.CopyBufferRegion(&self.read, 0, &self.gpu, 0, self.bytes);
        }
        let token = NEXT.fetch_add(1, Ordering::Relaxed);
        CAPTURES.lock().unwrap_or_else(|e| e.into_inner()).insert(token, self);
        RECORDED.set(Some((std::ptr::from_ref(list) as usize, token)));
    }
}

static NEXT: AtomicUsize = AtomicUsize::new(1);
static CAPTURES: Mutex<BTreeMap<usize, Readback>> = Mutex::new(BTreeMap::new());

pub(crate) fn take_terminal(list: &HostList) -> Option<usize> {
    let (native, token) = RECORDED.get()?;
    if native != std::ptr::from_ref(list) as usize {
        return None;
    }
    RECORDED.set(None);
    Some(token)
}

pub(crate) fn finish_terminal(token: usize) -> ! {
    let capture = CAPTURES.lock().unwrap_or_else(|e| e.into_inner()).remove(&token)
        .unwrap_or_else(|| crate::host::fail(format_args!("pixel probe readback token {token} is absent")));
    let host = crate::host::made_host().unwrap_or_else(||
        crate::host::fail(format_args!("terminal pixel probe lost its device")));
    // SAFETY: this is a query on the live D3D12 device. Removal can also
    // wake a waiting fence, so check before trusting the completed copy.
    if let Err(error) = unsafe { host.device.GetDeviceRemovedReason() } {
        crate::host::fail(format_args!("terminal pixel probe device removal: {error}"));
    }
    if let Some(error) = host.log_messages() {
        crate::host::fail(format_args!("terminal pixel probe debug layer: {error}"));
    }
    let mut mapped = std::ptr::null_mut();
    let read = D3D12_RANGE { Begin: 0, End: capture.bytes as usize };
    // SAFETY: invoked by the retiring queue point, after the recorded copy.
    // The mapping stays live through the synchronous file write.
    let result = unsafe {
        capture.read.Map(0, Some(&read), Some(&mut mapped))
            .map_err(anyhow::Error::from)
            .and_then(|()| {
                if mapped.is_null() {
                    capture.read.Unmap(0, None);
                    anyhow::bail!("successful readback mapping returned no address");
                }
                let bytes = std::slice::from_raw_parts(mapped.cast::<u8>(), read.End);
                let observed = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                let blocked = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
                let records = (observed as usize).min((read.End - PixelTextureProbe::DATA_OFFSET as usize) / 8);
                let bytes = &bytes[..PixelTextureProbe::DATA_OFFSET as usize + records * 8];
                let result = std::fs::write(&capture.file, bytes).map_err(anyhow::Error::from);
                capture.read.Unmap(0, None);
                result.map(|()| (observed, blocked))
            })
    };
    match result {
        Ok((observed, blocked)) => {
            tracing::info!(observed, blocked, file = %capture.file.display(), "terminal pixel probe completed");
            std::process::exit(0);
        }
        Err(error) => crate::host::fail(format_args!("terminal pixel probe readback: {error:#}")),
    }
}
