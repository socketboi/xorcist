//! Small, ordered snapshots of texture table bindings around a dispatch.
//! An end-of-frame dump can contain a later alias or another writer's output.

use super::*;
use crate::{host::HostList, object::This};
use std::sync::atomic::AtomicBool;

pub(crate) struct Request {
    shader: String,
    pub(crate) root: u8,
    pub(crate) dwords: u32,
    claimed: AtomicBool,
    reported: AtomicBool,
}

impl Request {
    fn parse(entry: &str) -> Option<Self> {
        let (shader, slot) = entry.trim().split_once(':')?;
        let (root, dwords) = slot.split_once(':')?;
        if shader.len() != 16 || !shader.bytes().all(|b| b.is_ascii_hexdigit()) { return None }
        Some(Self { shader: shader.to_ascii_lowercase(), root: root.parse().ok()?, dwords: dwords.parse().ok()?,
            claimed: AtomicBool::new(false), reported: AtomicBool::new(false) })
    }

    pub(crate) fn unavailable(&self, reason: &str) {
        if !self.reported.swap(true, Ordering::Relaxed) {
            tracing::warn!(shader = %self.shader, root = self.root, dwords = self.dwords, reason,
                "dispatch texture sample unavailable");
        }
    }
}

/// `XORCIST_DUMP_PASSES=shader:root:dwords,...` captures at most eight
/// binding pairs on their first recorded use. This can observe work that
/// runs before the next frame number is known at Present.
pub(crate) fn for_shader(shader: &str) -> impl Iterator<Item = &'static Request> {
    static REQUESTS: OnceLock<Vec<Request>> = OnceLock::new();
    REQUESTS.get_or_init(|| {
        std::env::var("XORCIST_DUMP_PASSES").ok().map_or_else(Vec::new, |value| {
            value.split(',').filter_map(Request::parse).take(8).collect()
        })
    }).iter().filter(move |r| r.shader == shader && !r.claimed.load(Ordering::Relaxed) && folder().is_some())
}

pub(crate) struct Sample {
    name: String,
    request: &'static Request,
    read: crate::texback::ReadBack,
    texture: ID3D12Resource,
    desc: D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    saved: AtomicBool,
}

impl Sample {
    /// `state` belongs to the recording's already-bound copy. Leave it as
    /// found so later title barriers still use the same before-state.
    pub(crate) fn record(list: &HostList, request: &'static Request, resource: This,
        texture: &ID3D12Resource, state: u32,
    ) -> Option<Self> {
        let frame = crate::queue::presented() + 1;
        // SAFETY: the command list's recorded state retains this copy.
        let desc = unsafe { texture.GetDesc() };
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.DepthOrArraySize != 1
            || desc.MipLevels != 1 || desc.SampleDesc.Count != 1
            || desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
            || !matches!(desc.Format.0, 1..=4 | 9..=14 | 15..=18 | 24..=32 | 33..=38 | 39..=43 | 53..=59 | 60..=65 | 87 | 90..=91)
        {
            request.unavailable("requires a single-level, single-slice colour texture with a supported texel format");
            return None;
        }
        if request.claimed.swap(true, Ordering::Relaxed) { return None }
        let Some(read) = list.native_direct_read_back(2 * PROBE_BYTES) else {
            request.claimed.store(false, Ordering::Relaxed);
            request.unavailable("readback memory unavailable");
            return None;
        };
        let state = D3D12_RESOURCE_STATES(crate::host::legal_state(texture, state) as i32);
        let name = format!("frame-{frame}-{}-s{}+{}-{resource:?}-{}x{}-f{}-grid{GRID}-stride{SLOT}",
            request.shader, request.root, request.dwords, desc.Width, desc.Height, desc.Format.0);
        let sample = Self { name, request, read, texture: texture.clone(), desc, state, saved: AtomicBool::new(false) };
        sample.copy(list, 0);
        Some(sample)
    }

    pub(crate) fn record_after(&self, list: &HostList) {
        self.copy(list, PROBE_BYTES);
    }

    fn copy(&self, list: &HostList, offset: u64) {
        let copy = D3D12_RESOURCE_STATE_COPY_SOURCE;
        // SAFETY: the source is retained by its recorded state, and the
        // Direct readback lease is aligned and held through the fence.
        unsafe {
            if self.state != copy { crate::barstat::rb(&list.list, &[crate::host::transition(&self.texture, self.state, copy)]); }
            record_probe(&list.list, &self.texture, self.read.resource(), self.read.offset() + offset, &self.desc);
            if self.state != copy { crate::barstat::rb(&list.list, &[crate::host::transition(&self.texture, copy, self.state)]); }
        }
    }

    pub(crate) fn save(&self) {
        if self.saved.swap(true, Ordering::Relaxed) { return }
        if let Some(folder) = folder() {
            // SAFETY: this recording's fence completed, and the readback
            // holds the mapped bytes for both grids, before then after.
            let rows = unsafe { std::slice::from_raw_parts(self.read.data(), (2 * PROBE_BYTES) as usize) };
            if let Err(error) = std::fs::write(folder.join(format!("{}.raw", self.name)), rows) {
                tracing::warn!(name = %self.name, %error, "could not save dispatch texture sample");
            }
        }
    }
}

impl Drop for Sample {
    fn drop(&mut self) {
        if !self.saved.load(Ordering::Relaxed) {
            self.request.claimed.store(false, Ordering::Relaxed);
        }
    }
}
