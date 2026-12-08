//! Flicker, black flashes and frozen frames on the screen
//! (`VICTORY_FLICKER_DETECT=1`, diagnostics builds): a `flicker:` line about
//! once a second, and the frames of the first events kept as small PGMs.
//!
//! Why: the player sees the game flicker (2026-11-30), and nothing measured
//! it. Frame times cannot: a frame that shows the wrong thing for one
//! present is on time. So every presented frame, after the planes are
//! composed and before our own panel, notice, advisor and menu are drawn
//! over it, is shrunk on the card to 192x108 pixels of luminance (a compute
//! pass of some 20,000 threads, each averaging up to 5x5 samples of its box
//! of the back buffer: a few microseconds of the card's time) and copied to
//! one of [`RING`] read-back buffers. Nothing waits for it: the bytes are
//! taken a few presents later, once the present's submission has finished,
//! and a ring with no free buffer skips the frame (`skipped`). A worker
//! thread (`victory-flicker`) does the rest, off the present path.
//!
//! What counts, over 16x9 tiles of 12x12 pixels (mean luminance, 0-255), for
//! consecutive presents N-1, N, N+1:
//! - FLICKER: at least `VICTORY_FLICKER_TILES` (3) tiles change by more than
//!   `VICTORY_FLICKER_DELTA` (24) at N and come back at N+1 to within
//!   `VICTORY_FLICKER_REVERT` (8) of N-1: A-B-A, which motion does not do
//!   (a moving edge goes on; a camera cut does not come back).
//! - BLACK: at least `VICTORY_FLICKER_BLACK_TILES` (2) tiles at or under
//!   `VICTORY_FLICKER_BLACK` (10) for one or two presents, with the presents
//!   on either side at least DELTA brighter than that. Such tiles are not
//!   also counted as flicker.
//! - FROZEN: a present identical to the one before, byte for byte, though
//!   the title's frame number advanced, between presents that moved (a mean
//!   change over `VICTORY_FLICKER_STILL`, 0.25 levels, on either side): a
//!   stutter the frame times cannot see. A still menu, identical for
//!   seconds, is not counted, since nothing on either side moves.
//!
//! The frames of the first 40 events, then of every 25th, are written as
//! one 576x108 PGM each (N-1, N, N+1 side by side; 8-bit grey, no
//! dependency) to `VICTORY_FLICKER_DIR`, else to `flicker` beside
//! `VICTORY_LOG_FILE`: `t<seconds>-f<title frame>-<kind>-<tile mask>.pgm`,
//! the mask 144 bits in hex, tile 0 the top left, row by row. These are the
//! game's pixels: a folder in the source tree is refused (the same rule as
//! `victory_core::ensure_outside_repo`, which this crate does not depend on:
//! adding it would change Cargo.lock and so every shader cache).
//!
//! Limits: the shrunk frame averages away flicker smaller than a tile
//! (some 1/16 of the screen's width), and a luminance-only picture misses a
//! change of colour at the same brightness. Generated frames (frame
//! generation) are made after this point and are not seen.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// The shrunk frame: pixels across and down, one byte each.
pub(crate) const WIDTH: usize = 192;
pub(crate) const HEIGHT: usize = 108;
const BYTES: usize = WIDTH * HEIGHT;
/// Tiles across and down, and their side in pixels.
const ACROSS: usize = 16;
const DOWN: usize = 9;
const TILE: usize = 12;
pub(crate) const TILES: usize = ACROSS * DOWN;
/// Read-back buffers: presents in the air (two or three sent ahead) and
/// some slack for the worker.
const RING: usize = 6;
/// Events named on a line at most.
const EVENTS: usize = 10;

/// Frames not read back because every buffer of the ring was still in the
/// air, or the worker was behind.
static SKIPPED: AtomicU64 = AtomicU64::new(0);

/// The thresholds (see the module's notes), in luminance levels of 0-255.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Limits {
    pub delta: f32,
    pub revert: f32,
    pub tiles: u32,
    pub black: f32,
    pub black_tiles: u32,
    pub still: f32,
}

impl Limits {
    pub(crate) const DEFAULT: Limits = Limits { delta: 24.0, revert: 8.0, tiles: 3, black: 10.0, black_tiles: 2, still: 0.25 };

    fn from_env() -> Self {
        fn read<T: std::str::FromStr>(name: &str, default: T) -> T {
            std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
        }
        let d = Self::DEFAULT;
        Self {
            delta: read("VICTORY_FLICKER_DELTA", d.delta),
            revert: read("VICTORY_FLICKER_REVERT", d.revert),
            tiles: read("VICTORY_FLICKER_TILES", d.tiles).max(1),
            black: read("VICTORY_FLICKER_BLACK", d.black),
            black_tiles: read("VICTORY_FLICKER_BLACK_TILES", d.black_tiles).max(1),
            still: read("VICTORY_FLICKER_STILL", d.still),
        }
    }
}

/// A shrunk presented frame.
pub(crate) struct Frame {
    y: Vec<u8>,
    tiles: [f32; TILES],
    /// The title's frame number, and the present's number among those read.
    frame: u64,
    seq: u64,
    /// Seconds since the first frame read.
    at: f64,
    /// Mean |difference| from the frame before (levels), when it is the
    /// present right before.
    change: Option<f32>,
}

impl Frame {
    pub(crate) fn new(y: Vec<u8>, frame: u64, seq: u64, at: f64) -> Self {
        debug_assert_eq!(y.len(), BYTES);
        let mut sums = [0u32; TILES];
        for (row, line) in y.chunks_exact(WIDTH).enumerate() {
            let down = row / TILE;
            for (across, piece) in line.chunks_exact(TILE).enumerate() {
                sums[down * ACROSS + across] += piece.iter().map(|&v| u32::from(v)).sum::<u32>();
            }
        }
        let tiles = sums.map(|s| s as f32 / (TILE * TILE) as f32);
        Self { y, tiles, frame, seq, at, change: None }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Flicker,
    Black,
    Frozen,
}

impl Kind {
    fn letter(self) -> char {
        match self {
            Kind::Flicker => 'f',
            Kind::Black => 'b',
            Kind::Frozen => 'z',
        }
    }
    fn name(self) -> &'static str {
        match self {
            Kind::Flicker => "flicker",
            Kind::Black => "black",
            Kind::Frozen => "frozen",
        }
    }
}

/// Which tiles took part.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Mask([u64; 3]);

impl Mask {
    fn set(&mut self, tile: usize) {
        self.0[tile / 64] |= 1 << (tile % 64);
    }
    pub(crate) fn count(&self) -> u32 {
        self.0.iter().map(|w| w.count_ones()).sum()
    }
    fn hex(&self) -> String {
        format!("{:04x}{:016x}{:016x}", self.0[2], self.0[1], self.0[0])
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Event {
    pub kind: Kind,
    /// The title frame and the time of the present it is about.
    pub frame: u64,
    pub at: f64,
    pub mask: Mask,
    /// Where that present is among the classifier's recent frames.
    index: usize,
}

/// The A-B-A, black flash and frozen frame tests over the last four
/// consecutive presents.
pub(crate) struct Classifier {
    limits: Limits,
    recent: VecDeque<Frame>,
}

impl Classifier {
    pub(crate) fn new(limits: Limits) -> Self {
        Self { limits, recent: VecDeque::with_capacity(5) }
    }

    /// Adds the next frame read; the events it settles (each about a
    /// present one or two before it).
    pub(crate) fn push(&mut self, mut f: Frame) -> Vec<Event> {
        match self.recent.back() {
            Some(prev) if f.seq == prev.seq + 1 => {
                let sum: u64 = prev.y.iter().zip(&f.y).map(|(&a, &b)| u64::from(a.abs_diff(b))).sum();
                f.change = Some(sum as f32 / BYTES as f32);
            }
            // A present not read (the ring was full): no neighbours to judge by.
            Some(_) => self.recent.clear(),
            None => {}
        }
        self.recent.push_back(f);
        if self.recent.len() > 4 {
            self.recent.pop_front();
        }
        let l = self.limits;
        let bright = l.black + l.delta;
        let n = self.recent.len();
        let mut events = Vec::new();
        let event = |kind, index: usize, mask, recent: &VecDeque<Frame>| Event {
            kind,
            frame: recent[index].frame,
            at: recent[index].at,
            mask,
            index,
        };
        if n >= 3 {
            let (a, b, c) = (&self.recent[n - 3], &self.recent[n - 2], &self.recent[n - 1]);
            let (mut black, mut flicker) = (Mask::default(), Mask::default());
            for t in 0..TILES {
                let (ya, yb, yc) = (a.tiles[t], b.tiles[t], c.tiles[t]);
                if yb <= l.black && ya >= bright && yc >= bright {
                    black.set(t);
                } else if (yb - ya).abs() > l.delta && (yc - ya).abs() <= l.revert && (yc - yb).abs() > l.delta {
                    flicker.set(t);
                }
            }
            if black.count() >= l.black_tiles {
                events.push(event(Kind::Black, n - 2, black, &self.recent));
            }
            if flicker.count() >= l.tiles {
                events.push(event(Kind::Flicker, n - 2, flicker, &self.recent));
            }
        }
        if n >= 4 {
            let r = &self.recent;
            let (a, b, c, d) = (&r[0], &r[1], &r[2], &r[3]);
            let mut black = Mask::default();
            for t in 0..TILES {
                if b.tiles[t] <= l.black && c.tiles[t] <= l.black && a.tiles[t] >= bright && d.tiles[t] >= bright {
                    black.set(t);
                }
            }
            let moved = |f: &Frame| f.change.is_some_and(|c| c > l.still);
            if black.count() >= l.black_tiles {
                // (Two black presents alike are that flash, not a frozen frame too.)
                events.push(event(Kind::Black, 1, black, r));
            } else if c.change == Some(0.0) && c.frame != b.frame && moved(b) && moved(d) {
                let mut all = Mask::default();
                (0..TILES).for_each(|t| all.set(t));
                events.push(event(Kind::Frozen, 2, all, r));
            }
        }
        events
    }

    /// The pixels of the presents before, at and after `e`'s.
    fn around(&self, e: &Event) -> [&[u8]; 3] {
        [-1isize, 0, 1].map(|d| self.recent[(e.index as isize + d) as usize].y.as_slice())
    }
}

/// Whether the `n`th event (from 0) has its frames kept: the first 40,
/// then every 25th.
fn kept(n: u64) -> bool {
    n < 40 || (n + 1 - 40).is_multiple_of(25)
}

/// A second's counts, and the line they make.
#[derive(Default)]
struct Tally {
    since: Option<f64>,
    frames: u64,
    judged: u64,
    counts: [u64; 3],
    most_tiles: u32,
    events: Vec<String>,
}

impl Tally {
    fn add(&mut self, at: f64, judged: bool, events: &[Event]) {
        self.since.get_or_insert(at);
        self.frames += 1;
        self.judged += u64::from(judged);
        for e in events {
            self.counts[e.kind as usize] += 1;
            if e.kind != Kind::Frozen {
                self.most_tiles = self.most_tiles.max(e.mask.count());
            }
            if self.events.len() < EVENTS {
                let tiles = if e.kind == Kind::Frozen { 0 } else { e.mask.count() };
                self.events.push(format!("{:.3}:{}:{tiles}", e.at, e.kind.letter()));
            }
        }
    }

    /// The line, once a second has passed since the first frame counted.
    fn line(&mut self, at: f64, skipped: u64) -> Option<String> {
        if at - self.since? < 1.0 {
            return None;
        }
        let t = std::mem::take(self);
        Some(format!(
            "flicker: t={at:.3} frames={} judged={} flicker={} black={} frozen={} skipped={skipped} most_tiles={} events={}",
            t.frames,
            t.judged,
            t.counts[Kind::Flicker as usize],
            t.counts[Kind::Black as usize],
            t.counts[Kind::Frozen as usize],
            t.most_tiles,
            if t.events.is_empty() { "-".to_owned() } else { t.events.join(",") }
        ))
    }
}

/// The worker: classifies what comes, says it once a second, keeps frames.
fn work(frames: mpsc::Receiver<Frame>) {
    let limits = Limits::from_env();
    tracing::info!(?limits, "flicker detection: on (VICTORY_FLICKER_DETECT=1); presents shrunk to {WIDTH}x{HEIGHT}, {ACROSS}x{DOWN} tiles");
    let folder = folder();
    let mut classifier = Classifier::new(limits);
    let mut tally = Tally::default();
    let mut seen = 0u64;
    while let Ok(f) = frames.recv() {
        let at = f.at;
        let events = classifier.push(f);
        let judged = classifier.recent.len() >= 3;
        tally.add(at, judged, &events);
        for e in &events {
            if kept(seen)
                && let Some(folder) = &folder
            {
                let name = format!("t{:09.3}-f{}-{}-{}.pgm", e.at, e.frame, e.kind.name(), e.mask.hex());
                if let Err(error) = write_pgm(&folder.join(&name), &classifier.around(e)) {
                    tracing::warn!(%error, name, "flicker: frames not kept");
                }
            }
            seen += 1;
        }
        if let Some(line) = tally.line(at, SKIPPED.swap(0, Ordering::Relaxed)) {
            tracing::info!("{line}");
        }
    }
}

/// Frames side by side as one binary PGM.
fn write_pgm(path: &Path, frames: &[&[u8]; 3]) -> std::io::Result<()> {
    use std::io::Write;
    let mut out = Vec::with_capacity(BYTES * 3 + 32);
    write!(out, "P5\n{} {HEIGHT}\n255\n", WIDTH * 3)?;
    for row in 0..HEIGHT {
        for f in frames {
            out.extend_from_slice(&f[row * WIDTH..(row + 1) * WIDTH]);
        }
    }
    std::fs::write(path, out)
}

/// Where kept frames go: `VICTORY_FLICKER_DIR`, else `flicker` beside the
/// log file; `None` (said once) if neither, or if it is in a source tree.
fn folder() -> Option<PathBuf> {
    let dir = std::env::var_os("VICTORY_FLICKER_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            let log = PathBuf::from(std::env::var_os("VICTORY_LOG_FILE").filter(|v| !v.is_empty())?);
            Some(log.parent()?.join("flicker"))
        });
    let Some(dir) = dir else {
        tracing::info!("flicker: no VICTORY_FLICKER_DIR or VICTORY_LOG_FILE: events are counted, their frames not kept");
        return None;
    };
    if in_source_tree(&dir) {
        tracing::warn!(dir = %dir.display(), "flicker: refusing to keep the game's frames inside the VIctory source tree (docs/asset-policy.md)");
        return None;
    }
    match std::fs::create_dir_all(&dir) {
        Ok(()) => Some(dir),
        Err(error) => {
            tracing::warn!(%error, dir = %dir.display(), "flicker: no folder for kept frames");
            None
        }
    }
}

/// Whether `path` (which need not exist) is in this source tree or in any
/// folder holding the tree's marker, `.victory-root`: the rule of
/// `victory_core::ensure_outside_repo`.
fn in_source_tree(path: &Path) -> bool {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        match std::env::current_dir() {
            Ok(here) => here.join(path),
            // Cannot tell: refuse.
            Err(_) => return true,
        }
    };
    // The longest part of it that exists, resolved, and the rest after it.
    let mut existing = absolute.as_path();
    let mut rest = Vec::new();
    let resolved = loop {
        if let Ok(r) = std::fs::canonicalize(existing) {
            break rest.iter().rev().fold(r, |p: PathBuf, part| p.join(part));
        }
        match (existing.parent(), existing.file_name()) {
            (Some(parent), Some(name)) => {
                rest.push(name.to_owned());
                existing = parent;
            }
            _ => break absolute.clone(),
        }
    };
    let compiled = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    if let Ok(root) = std::fs::canonicalize(compiled)
        && root.join(".victory-root").is_file()
        && resolved.starts_with(&root)
    {
        return true;
    }
    resolved.ancestors().any(|a| a.join(".victory-root").is_file())
}

/// The compute pass that shrinks a back buffer: [`WIDTH`] x [`HEIGHT`]
/// bytes of luminance, four to a word, into a buffer.
const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0)), UAV(u0)"
cbuffer Size : register(b0) { uint width; uint height; uint linear_light; uint unused; };
Texture2D<float4> src : register(t0);
RWByteAddressBuffer dst : register(u0);

float luma(float3 c) {
    c = saturate(c);
    // A float back buffer holds linear light; the others, the display's encoding.
    if (linear_light != 0) c = pow(c, 1.0 / 2.2);
    return dot(c, float3(0.299, 0.587, 0.114));
}

[RootSignature(RS)]
[numthreads(8, 4, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= 48 || id.y >= 108) return;
    uint y0 = id.y * height / 108;
    uint y1 = max(y0 + 1, (id.y + 1) * height / 108);
    uint sy = max(1, (y1 - y0) / 5);
    uint packed = 0;
    for (uint k = 0; k < 4; k++) {
        uint ox = id.x * 4 + k;
        uint x0 = ox * width / 192;
        uint x1 = max(x0 + 1, (ox + 1) * width / 192);
        uint sx = max(1, (x1 - x0) / 5);
        float sum = 0;
        float n = 0;
        for (uint y = y0; y < y1; y += sy) {
            for (uint x = x0; x < x1; x += sx) {
                sum += luma(src.Load(int3(x, y, 0)).rgb);
                n += 1;
            }
        }
        packed |= (uint)round(saturate(sum / n) * 255.0) << (8 * k);
    }
    dst.Store((id.y * 48 + id.x) * 4, packed);
}
"#;

pub(crate) struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    step: u32,
}

// SAFETY: free-threaded D3D12 objects.
unsafe impl Send for Pass {}

impl Pass {
    pub(crate) fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let code = crate::hlsl::compile_compute("flicker", SOURCE)?;
        // SAFETY: the code's own bytes, with the root signature inside;
        // plain object creation.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })?;
            let views = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: RING as u32,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            Ok(Self { root, pso, views, step })
        }
    }

    /// Records into `list` the shrinking of `source` (`format`, `size`,
    /// in `COPY_DEST`, where it is left) into `out` (in `COMMON`, where it
    /// is left) and the copy of that into `readback`, through view `slot`,
    /// which no list in the air may still be reading.
    ///
    /// # Safety
    /// `list` is open; the resources are live; `out` is [`out_buffer`]'s
    /// and `readback` [`readback_buffer`]'s.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn record(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        slot: usize,
        source: &ID3D12Resource,
        format: DXGI_FORMAT,
        size: (u32, u32),
        out: &ID3D12Resource,
        readback: &ID3D12Resource,
    ) {
        use super::transition;
        let offset = (slot % RING) * self.step as usize;
        // SAFETY: as the caller promises; the view's slot is ours and idle.
        unsafe {
            let mut cpu = self.views.GetCPUDescriptorHandleForHeapStart();
            cpu.ptr += offset;
            let mut gpu = self.views.GetGPUDescriptorHandleForHeapStart();
            gpu.ptr += offset as u64;
            device.CreateShaderResourceView(
                source,
                Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, PlaneSlice: 0, ResourceMinLODClamp: 0.0 },
                    },
                }),
                cpu,
            );
            crate::barstat::rb(list, &[
                transition(source, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                transition(out, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            ]);
            list.SetDescriptorHeaps(&[Some(self.views.clone())]);
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            let linear = u32::from(format == DXGI_FORMAT_R16G16B16A16_FLOAT);
            let constants = [size.0, size.1, linear, 0];
            list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, gpu);
            list.SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
            list.Dispatch(6, 27, 1);
            crate::barstat::rb(list, &[
                transition(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(source, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
            list.CopyBufferRegion(readback, 0, out, 0, BYTES as u64);
            crate::barstat::rb(list, &[transition(out, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
        }
    }
}

fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: BYTES as u64,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: flags,
                    ..Default::default()
                },
                state,
                None,
                &mut made,
            )
            .ok()?;
    }
    if let Some(made) = &made {
        crate::cardledger::made(device, made, crate::cardledger::Kind::OtherLocal);
    }
    made
}

/// The pass's output, on the card (`COMMON`).
pub(crate) fn out_buffer(device: &ID3D12Device) -> Option<ID3D12Resource> {
    buffer(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)
}

/// Where it is copied for the PC to read (`COPY_DEST`).
pub(crate) fn readback_buffer(device: &ID3D12Device) -> Option<ID3D12Resource> {
    buffer(device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST)
}

/// The bytes a finished copy left in `readback`.
pub(crate) fn read(readback: &ID3D12Resource) -> Option<Vec<u8>> {
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy into it has finished; the mapping spans BYTES.
    unsafe {
        readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: BYTES }), Some(&mut data)).ok()?;
        let bytes = std::slice::from_raw_parts(data.cast::<u8>(), BYTES).to_vec();
        readback.Unmap(0, Some(&D3D12_RANGE::default()));
        Some(bytes)
    }
}

struct Slot {
    out: ID3D12Resource,
    readback: ID3D12Resource,
    /// The present it holds: its submission (`u64::MAX` until sent), title
    /// frame, number and time.
    pending: Option<(u64, u64, u64, f64)>,
}

/// The present path's side: the pass, the ring, the way to the worker.
pub(crate) struct Detector {
    pass: Option<Pass>,
    /// The pass was asked for (made or not: it is not tried again).
    tried: bool,
    ring: Vec<Slot>,
    seq: u64,
    start: Instant,
    worker: mpsc::SyncSender<Frame>,
}

// SAFETY: free-threaded D3D12 objects; used under the presenter's lock.
unsafe impl Send for Detector {}

impl Detector {
    /// With `VICTORY_FLICKER_DETECT=1`: the detector, its worker started.
    pub(crate) fn asked() -> Option<Self> {
        if !crate::asked_for!("VICTORY_FLICKER_DETECT") {
            return None;
        }
        let (worker, frames) = mpsc::sync_channel(64);
        std::thread::Builder::new()
            .name("victory-flicker".into())
            .spawn(move || work(frames))
            .inspect_err(|error| tracing::warn!(%error, "flicker: no worker thread"))
            .ok()?;
        Some(Self { pass: None, tried: false, ring: Vec::new(), seq: 0, start: Instant::now(), worker })
    }

    /// Hands the worker what has come back, in order.
    fn harvest(&mut self, host: &super::Host) {
        loop {
            let Some(i) = (0..self.ring.len())
                .filter(|&i| self.ring[i].pending.is_some())
                .min_by_key(|&i| self.ring[i].pending.map(|p| p.2))
            else {
                return;
            };
            let Some((flown, frame, seq, at)) = self.ring[i].pending else { return };
            if flown == u64::MAX || !host.fence_reached(flown) {
                return;
            }
            self.ring[i].pending = None;
            let sent = read(&self.ring[i].readback).is_some_and(|y| self.worker.try_send(Frame::new(y, frame, seq, at)).is_ok());
            if !sent {
                SKIPPED.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Records the shrinking of `back` (in `COPY_DEST`) for title frame
    /// `frame`; the ring slot used, for [`Detector::sent`].
    pub(crate) fn record(
        &mut self,
        host: &super::Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        format: DXGI_FORMAT,
        size: (u32, u32),
        frame: u64,
    ) -> Option<usize> {
        self.harvest(host);
        if !self.tried {
            self.tried = true;
            match Pass::new(&host.device) {
                Ok(pass) => self.pass = Some(pass),
                Err(error) => {
                    tracing::warn!(%error, "flicker: the shrinking pass was not made; detection off");
                    return None;
                }
            }
            for _ in 0..RING {
                let (Some(out), Some(readback)) = (out_buffer(&host.device), readback_buffer(&host.device)) else { break };
                self.ring.push(Slot { out, readback, pending: None });
            }
        }
        self.pass.as_ref()?;
        let seq = self.seq;
        self.seq += 1;
        let Some(i) = self.ring.iter().position(|s| s.pending.is_none()) else {
            SKIPPED.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let pass = self.pass.as_ref()?;
        let slot = &mut self.ring[i];
        // SAFETY: the present's open list; a slot with nothing in the air.
        unsafe { pass.record(&host.device, list, i, back, format, size, &slot.out, &slot.readback) };
        slot.pending = Some((u64::MAX, frame, seq, self.start.elapsed().as_secs_f64()));
        Some(i)
    }

    /// The present's list went as submission `flown` (0: run and waited for).
    pub(crate) fn sent(&mut self, slot: usize, flown: u64) {
        if let Some(p) = self.ring.get_mut(slot).and_then(|s| s.pending.as_mut()) {
            p.0 = flown;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame whose tiles are all `tiles`' values, flat.
    fn flat(tiles: &[u8; TILES], seq: u64) -> Frame {
        let mut y = vec![0u8; BYTES];
        for (row, line) in y.chunks_exact_mut(WIDTH).enumerate() {
            for (x, v) in line.iter_mut().enumerate() {
                *v = tiles[(row / TILE) * ACROSS + x / TILE];
            }
        }
        Frame::new(y, seq, seq, seq as f64 / 60.0)
    }

    fn all(v: u8) -> [u8; TILES] {
        [v; TILES]
    }

    fn with(base: u8, tiles: &[usize], v: u8) -> [u8; TILES] {
        let mut t = all(base);
        tiles.iter().for_each(|&i| t[i] = v);
        t
    }

    fn kinds(seq: &[[u8; TILES]]) -> Vec<(Kind, u64)> {
        let mut c = Classifier::new(Limits::DEFAULT);
        seq.iter().enumerate().flat_map(|(i, t)| c.push(flat(t, i as u64))).map(|e| (e.kind, e.frame)).collect()
    }

    #[test]
    fn tiles_are_the_means_of_their_pixels() {
        let f = flat(&with(10, &[0, 143], 200), 0);
        assert_eq!(f.tiles[0], 200.0);
        assert_eq!(f.tiles[1], 10.0);
        assert_eq!(f.tiles[143], 200.0);
    }

    #[test]
    fn a_b_a_in_three_tiles_is_flicker() {
        let a = with(100, &[], 0);
        let b = with(100, &[5, 6, 7], 160);
        assert_eq!(kinds(&[a, b, a]), vec![(Kind::Flicker, 1)]);
    }

    #[test]
    fn a_b_a_in_two_tiles_is_not() {
        let a = all(100);
        let b = with(100, &[5, 6], 160);
        assert!(kinds(&[a, b, a]).is_empty());
    }

    #[test]
    fn a_change_that_stays_is_motion() {
        let a = all(100);
        let b = with(100, &[5, 6, 7, 8], 160);
        assert!(kinds(&[a, b, b, b]).is_empty());
        // ...and one that goes on further is too.
        let c = with(100, &[5, 6, 7, 8], 220);
        assert!(kinds(&[a, b, c]).is_empty());
    }

    #[test]
    fn a_small_change_back_and_forth_is_not_flicker() {
        let a = all(100);
        let b = with(100, &[1, 2, 3, 4], 120);
        assert!(kinds(&[a, b, a]).is_empty());
    }

    #[test]
    fn one_black_frame_is_a_black_flash_not_flicker() {
        let a = all(120);
        let b = all(0);
        assert_eq!(kinds(&[a, b, a]), vec![(Kind::Black, 1)]);
    }

    #[test]
    fn two_black_frames_are_one_black_flash() {
        let a = all(120);
        let b = with(120, &[20, 21, 22], 4);
        assert_eq!(kinds(&[a, b, b, a]), vec![(Kind::Black, 1)]);
    }

    #[test]
    fn three_black_frames_are_a_fade_not_a_flash() {
        let a = all(120);
        let b = all(0);
        assert!(kinds(&[a, b, b, b, a]).is_empty());
    }

    #[test]
    fn a_dark_scene_is_not_a_black_flash() {
        let a = all(15);
        let b = all(3);
        assert!(kinds(&[a, b, a]).is_empty());
    }

    #[test]
    fn a_repeated_image_between_moving_ones_is_frozen() {
        let f = |v: u8| with(100, &[0, 1], v);
        let mut c = Classifier::new(Limits::DEFAULT);
        let mut events = Vec::new();
        for (i, t) in [f(10), f(60), f(110), f(110), f(160)].iter().enumerate() {
            events.extend(c.push(flat(t, i as u64)));
        }
        assert_eq!(events.iter().map(|e| (e.kind, e.frame)).collect::<Vec<_>>(), vec![(Kind::Frozen, 3)]);
        assert_eq!(c.around(&events[0]).map(|y| y[0]), [110, 110, 160]);
    }

    #[test]
    fn the_same_title_frame_shown_twice_is_not_frozen() {
        let f = |v: u8| with(100, &[0, 1], v);
        let mut c = Classifier::new(Limits::DEFAULT);
        let mut events = Vec::new();
        for (i, (t, frame)) in [(f(10), 0), (f(60), 1), (f(110), 2), (f(110), 2), (f(160), 3)].iter().enumerate() {
            let mut fr = flat(t, i as u64);
            fr.frame = *frame;
            events.extend(c.push(fr));
        }
        assert!(events.is_empty());
    }

    #[test]
    fn a_still_screen_is_not_frozen() {
        let a = all(80);
        assert!(kinds(&[a, a, a, a, a, a]).is_empty());
    }

    #[test]
    fn a_present_not_read_breaks_the_sequence() {
        let a = all(100);
        let b = with(100, &[5, 6, 7], 160);
        let mut c = Classifier::new(Limits::DEFAULT);
        let mut events = c.push(flat(&a, 0));
        events.extend(c.push(flat(&b, 1)));
        // Present 2 was skipped.
        events.extend(c.push(flat(&a, 3)));
        assert!(events.is_empty());
    }

    #[test]
    fn the_mask_names_the_tiles() {
        let mut m = Mask::default();
        [0, 64, 143].iter().for_each(|&t| m.set(t));
        assert_eq!(m.count(), 3);
        assert_eq!(m.hex(), format!("8000{:016x}{:016x}", 1, 1));
        assert_eq!(m.hex().len(), 36);
    }

    #[test]
    fn the_first_forty_then_every_twenty_fifth_are_kept() {
        let kept: Vec<u64> = (0..120).filter(|&n| kept(n)).collect();
        assert_eq!(kept.len(), 40 + 3);
        assert_eq!(&kept[38..], &[38, 39, 64, 89, 114]);
    }

    #[test]
    fn a_second_makes_a_line() {
        let mut t = Tally::default();
        let e = Event { kind: Kind::Flicker, frame: 7, at: 0.5, mask: Mask([0b111, 0, 0]), index: 1 };
        t.add(0.0, false, &[]);
        t.add(0.5, true, &[e]);
        assert_eq!(t.line(0.5, 0), None);
        t.add(1.0, true, &[]);
        let line = t.line(1.0, 2).unwrap();
        assert_eq!(line, "flicker: t=1.000 frames=3 judged=2 flicker=1 black=0 frozen=0 skipped=2 most_tiles=3 events=0.500:f:3");
    }

    #[test]
    fn the_source_tree_is_refused() {
        let here = Path::new(env!("CARGO_MANIFEST_DIR"));
        assert!(in_source_tree(&here.join("flicker")));
        assert!(!in_source_tree(&std::env::temp_dir().join("victory-flicker-test").join("flicker")));
    }

    #[test]
    fn a_pgm_holds_three_frames_side_by_side() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.pgm");
        let (a, b, c) = (vec![1u8; BYTES], vec![2u8; BYTES], vec![3u8; BYTES]);
        write_pgm(&path, &[&a, &b, &c]).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let header = b"P5\n576 108\n255\n";
        assert_eq!(&bytes[..header.len()], header);
        let pixels = &bytes[header.len()..];
        assert_eq!(pixels.len(), BYTES * 3);
        assert_eq!([pixels[0], pixels[WIDTH], pixels[2 * WIDTH], pixels[3 * WIDTH]], [1, 2, 3, 1]);
    }

    /// The pass on the software adapter: a 384x216 picture of four
    /// quadrants (white, black, grey 128, pure red) comes back as their
    /// luminance.
    #[test]
    fn the_pass_shrinks_a_picture_on_warp() {
        let Some(mut gpu) = crate::indirect::tests::WarpHarness::new() else {
            return;
        };
        let device = gpu.device.clone();
        let pass = Pass::new(&device).expect("the shrinking pass must compile on WARP");
        let (w, h) = (384u32, 216u32);
        let pitch = (w * 4) as usize;
        let (upload, at, _) = gpu.upload_buffer((pitch * h as usize) as u64);
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: plain creation; the upload mapping spans the picture; the
        // harness list is open.
        unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: u64::from(w),
                        Height: h,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut texture,
                )
                .unwrap();
            let texture = texture.unwrap();
            let pixels = std::slice::from_raw_parts_mut(at, pitch * h as usize);
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let rgba = match (x < 192, y < 108) {
                        (true, true) => [255, 255, 255, 255],
                        (false, true) => [0, 0, 0, 255],
                        (true, false) => [128, 128, 128, 255],
                        (false, false) => [255, 0, 0, 255],
                    };
                    pixels[y * pitch + x * 4..][..4].copy_from_slice(&rgba);
                }
            }
            gpu.list.CopyTextureRegion(
                &D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                },
                0,
                0,
                0,
                &D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&upload),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: w,
                                Height: h,
                                Depth: 1,
                                RowPitch: pitch as u32,
                            },
                        },
                    },
                },
                None,
            );
            let out = out_buffer(&device).unwrap();
            let readback = readback_buffer(&device).unwrap();
            pass.record(&device, &gpu.list, 0, &texture, DXGI_FORMAT_R8G8B8A8_UNORM, (w, h), &out, &readback);
            gpu.submit_and_wait();
            let y = read(&readback).unwrap();
            let at = |x: usize, row: usize| y[row * WIDTH + x];
            assert_eq!(at(0, 0), 255);
            assert_eq!(at(95, 53), 255);
            assert_eq!(at(96, 0), 0);
            assert_eq!(at(191, 53), 0);
            assert_eq!(at(0, 54), 128);
            assert_eq!(at(100, 107), 76);
        }
    }
}
