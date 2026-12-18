//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use crate::host::Trim;

/// 人脸重定位计算 CS_DefragHeap_ComputeRelocations 的调度统计。
/// Direct dispatches of CS_DefragHeap_ComputeRelocations, the groups they named,
/// and indirect dispatches whose group count is not known here.
static DEFRAG_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static DEFRAG_GROUPS: AtomicU64 = AtomicU64::new(0);
static DEFRAG_INDIRECT: AtomicU64 = AtomicU64::new(0);

const DEFRAG_HASH: &str = "02384a60fda6f2d0";

pub(crate) fn defrag_counts() -> (u64, u64, u64) {
    (
        DEFRAG_DISPATCHES.load(Ordering::Relaxed),
        DEFRAG_GROUPS.load(Ordering::Relaxed),
        DEFRAG_INDIRECT.load(Ordering::Relaxed),
    )
}

fn note_defrag(p: &HostPipeline, groups: Option<u64>) {
    let Some(stage) = p.stages.first() else {
        return;
    };
    if stage.shader.hash != DEFRAG_HASH {
        return;
    }
    if let Some(groups) = groups {
        DEFRAG_DISPATCHES.fetch_add(1, Ordering::Relaxed);
        DEFRAG_GROUPS.fetch_add(groups, Ordering::Relaxed);
    } else {
        DEFRAG_INDIRECT.fetch_add(1, Ordering::Relaxed);
    }
}

use xorcist_shader::emit::{USER_VIEW_ADDRESS, UserData};
use xorcist_shader::emit::bindless::{HeapRead, HeapReadKind};
use xorcist_shader::resource::RootIndexedView;
use xorcist_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::{HostPipeline, RootViewBinding};

pub(crate) mod closed;

/// Shader interface metadata shared by every pipeline variant and draw.
#[derive(Clone)]
pub(crate) struct TablePlan {
    groups: Vec<TableGroup>,
    // Direct entries can interleave slots. Preserve their declaration order
    // when recording resource reads, writes, and transitions.
    direct: Vec<(usize, usize)>,
}

#[derive(Clone)]
struct TableGroup {
    slot: u8,
    has_cbv: bool,
    has_uav: bool,
    max_dword: u32,
    entries: Vec<UsedResource>,
    indexed: Vec<RootIndexedView>,
    // Descriptor number -> first declaration, matching the bind-time search.
    by_descriptor: Vec<(u32, usize)>,
    bindless: Vec<(u32, HeapReadKind)>,
}

impl TablePlan {
    pub(crate) fn new(used: &[UsedResource], indexed: &[RootIndexedView]) -> Self {
        let mut slots: Vec<_> = used
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .chain(indexed.iter().map(|view| view.table_slot))
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let mut groups: Vec<_> = slots
            .iter()
            .map(|&slot| TableGroup {
                slot,
                has_cbv: false,
                has_uav: false,
                max_dword: 0,
                entries: Vec::new(),
                by_descriptor: Vec::new(),
                indexed: indexed.iter().filter(|v| v.table_slot == slot).copied().collect(),
                bindless: Vec::new(),
            })
            .collect();
        let mut direct = Vec::new();
        for &u in used.iter().filter(|u| u.root == RootType::Table) {
            let i = slots
                .binary_search(&u.slot)
                .expect("table slot collected from these declarations");
            let group = &mut groups[i];
            group.has_cbv |= u.kind == ResourceType::Cbv;
            group.has_uav |= u.kind == ResourceType::Uav;
            group.max_dword = group.max_dword.max(u.table_offset_dwords);
            direct.push((i, group.entries.len()));
            group
                .by_descriptor
                .push((u.table_offset_dwords / 8, group.entries.len()));
            group.entries.push(u);
        }
        for group in &mut groups {
            group.by_descriptor.sort_unstable();
            group.by_descriptor.dedup_by_key(|item| item.0);
        }
        Self { groups, direct }
    }

    fn group_mut(&mut self, slot: u8) -> &mut TableGroup {
        match self.groups.iter().position(|group| group.slot == slot) {
            Some(index) => &mut self.groups[index],
            None => {
                self.groups.push(TableGroup {
                    slot, has_cbv: false, has_uav: false, max_dword: 0,
                    entries: Vec::new(), indexed: Vec::new(), by_descriptor: Vec::new(), bindless: Vec::new(),
                });
                self.groups.last_mut().expect("group just added")
            }
        }
    }

    fn add_bindless(&mut self, slot: u8, offset: u32, kind: HeapReadKind) {
        let group = self.group_mut(slot);
        if group.entry(offset).is_some() {
            if matches!(kind, HeapReadKind::Typed(_) | HeapReadKind::TypedUav { .. } | HeapReadKind::FormattedUavStore
                | HeapReadKind::Uint64Texture2DUav | HeapReadKind::ByteOrTexture2DUav)
            {
                group.bindless.push((offset, kind));
            }
            return;
        }
        group.bindless.push((offset, kind));
        let resource = match kind {
            HeapReadKind::Constant => ResourceType::Cbv,
            _ if kind.is_uav() => ResourceType::Uav,
            _ => ResourceType::Srv,
        };
        group.add_entry(UsedResource {
            kind: resource, root: RootType::Table, table_offset_dwords: offset * 8,
            lower_bound: 0, stride: 0, dwords: 8, user_data: 0, slot,
        });
    }

    /// Linked proofs refer to producer views using the consumer's root words.
    /// Retain the producer's declared entry at that offset when the consumer
    /// packs its own private table. Both views use the original guest handle.
    fn retain_linked_selectors(&mut self, producer: &Self, user: &[UserData], reads: &[HeapRead], gpu: bool) {
        let mut selectors = Vec::new();
        for read in reads { read.selector_table_entries(gpu, &mut selectors); }
        selectors.sort_unstable();
        selectors.dedup();
        for (word, offset, constant) in selectors {
            let Some(root) = user.iter().find(|u| u.index == word && u.root == RootType::Table && u.dword == 0) else { continue };
            let Some(entry) = producer.groups.iter().find(|group| group.slot == root.slot)
                .and_then(|group| group.entry(offset)).copied()
                .filter(|entry| offset.checked_mul(8) == Some(entry.table_offset_dwords)
                    && entry.kind == if constant { ResourceType::Cbv } else { ResourceType::Srv })
            else { continue };
            let group = self.group_mut(root.slot);
            if group.entry(offset).is_none() {
                group.add_entry(entry);
            }
        }
    }
}

impl TableGroup {
    fn add_entry(&mut self, entry: UsedResource) {
        self.has_cbv |= entry.kind == ResourceType::Cbv;
        self.has_uav |= entry.kind == ResourceType::Uav;
        self.max_dword = self.max_dword.max(entry.table_offset_dwords);
        self.by_descriptor.push((entry.table_offset_dwords / 8, self.entries.len()));
        self.by_descriptor.sort_unstable();
        self.entries.push(entry);
    }

    fn entry(&self, descriptor: u32) -> Option<&UsedResource> {
        let i = self
            .by_descriptor
            .binary_search_by_key(&descriptor, |item| item.0)
            .ok()?;
        Some(&self.entries[self.by_descriptor[i].1])
    }

    fn needs_snapshot(&self, heap: &crate::descriptor::Heap, host_count: u32, table: u64) -> bool {
        let index_at = |dword: u32| {
            table
                .checked_add(u64::from(dword) * 4)
                .and_then(|end| heap.index(end))
        };
        match index_at(self.max_dword) {
            Some(i) => i >= host_count,
            None => self
                .entries
                .iter()
                .any(|u| index_at(u.table_offset_dwords).is_some_and(|i| i >= host_count)),
        }
    }
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default, PartialEq)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[cfg(any(windows, test))]
fn rectangle_vertex_bounds(v: VertexView, count: u32, first: u32) -> Option<(u64, u64, u32)> {
    let stride = u64::from(v.stride);
    let offset = u64::from(first).checked_mul(stride)?;
    let from = v.address.checked_add(offset)?;
    let end = (u64::from(first) + u64::from(count)).checked_mul(stride)?;
    let src_bytes = u64::from(count / 3).checked_mul(3)?.checked_mul(stride)?;
    from.checked_add(src_bytes)?;
    if v.address == 0 || stride == 0 || end > u64::from(v.size) {
        return None;
    }
    let dst_bytes = u32::try_from(u64::from(count / 3).checked_mul(6)?.checked_mul(stride)?).ok()?;
    Some((from, src_bytes, dst_bytes))
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While a stage's tables are walked: whether small placed buffer views
    /// of them are read from copies on the card ([`crate::host::card_copy`]).
    static CARD_TABLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64, bool)>> = const { std::cell::Cell::new(None) };
    /// Entries of tables not made afresh that the list of this epoch
    /// ([`HostList::epoch`]) brought up to date, and whether that read the
    /// tested depth target ([`table_same`]).
    static SAME_ENTRIES: std::cell::RefCell<(u64, Vec<(SameEntry, bool)>)> =
        const { std::cell::RefCell::new((0, Vec::new())) };
}

/// A table entry as [`SAME_ENTRIES`] knows it: its handle, the heap, read as
/// what, the record, the depth target the draw only tests.
type SameEntry = (u64, usize, ResourceType, [u64; 4], usize);

/// Whether [`State::bring_bake_sources`] synchronously uploads the exact
/// textures referenced by a decoration bake draw (`XORCIST_BAKE_SOURCES=0`: off).
fn bake_sources_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_BAKE_SOURCES").is_none_or(|v| v != "0"))
}

/// Resolves the synchronous full-heap texture pass budget before decoration
/// bakes: when `XORCIST_BAKE_SOURCES` is enabled (the default) and
/// `XORCIST_BAKE_TEXTURES_MS` is not explicitly set, return `0` so decoration
/// bakes upload only their own referenced sources instead of stalling for up
/// to 1,500 ms uploading thousands of unrelated world textures synchronously.
fn resolve_bake_ms(explicit: Option<u64>, sources_on: bool) -> u64 {
    match explicit {
        Some(ms) => ms,
        None if sources_on => 0,
        None => 1500,
    }
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`XORCIST_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds the full-heap pass may take just before a draw of the title's
/// decoration bake (`XORCIST_BAKE_TEXTURES_MS`, default 0 when
/// `XORCIST_BAKE_SOURCES=1`, else 1500).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let parse = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        (
            parse("XORCIST_EARLY_TEXTURES_MS").unwrap_or(12),
            resolve_bake_ms(parse("XORCIST_BAKE_TEXTURES_MS"), bake_sources_on()),
        )
    })
}

/// Whether the flights in the air are settled before a bake reads title
/// memory on the CPU (`XORCIST_BAKE_SETTLE=0`: no).
///
/// 2026-11-28: skin with colour noise like TV static at night.
fn bake_settle() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_BAKE_SETTLE").is_none_or(|v| v != "0"))
}

/// Whether a draw of the title's bake finds the textures it picks by index
/// as title memory has them at that moment (`XORCIST_BAKE_EXACT=0`: as the
/// pass leaves them, as before). The pass looks at a slot whose memory was
/// written or mapped a frame or two later, by when the rest of it has
/// landed, and at one uploaded whole a few frames later again, for a title
/// that fills memory unnoticed: a bake in between took the bytes from before
/// (another texture's), and what it bakes stays: coloured specks all over
/// the waitress's face for the whole diner scene (run n01), none in other
/// runs. So the pass ahead of a bake takes those slots too, and its uploads
/// wait for title memory that is being remapped (`crate::texture` `BAKING`).
fn bake_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_BAKE_EXACT").is_none_or(|v| v != "0"))
}

/// Whether a texture found changed with nothing to tell of it is looked at
/// again in the next frame (`XORCIST_RECHECK_SOON=0`: after four, as
/// before).
fn recheck_soon() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_RECHECK_SOON").is_none_or(|v| v != "0"))
}

/// Frames ahead the pass before a bake takes slots from that are due only
/// then ([`bake_exact`]): those of notices (1 and 2), and the first looks
/// again ([`RECHECK_FRAMES`]), these at the frame's first bake alone (a
/// look reads 48 KiB, and a frame bakes up to sixteen times).
const BAKE_AHEAD: [u64; 2] = [12, 2];

/// What [`crate::descriptor::host::HostHeap::texture_news`] said when the
/// pass before a bake last served all there was, plus one (0: it did not):
/// until something is new, the next bakes of the frame need no pass.
static BAKE_SERVED: AtomicU64 = AtomicU64::new(0);

/// The counts [`State::bring_bake_sources`] keeps, since the start: bake
/// draws; sources found; of them, already what title memory holds; slots
/// that showed another view; textures without a host copy yet; host
/// written textures published; sources whose memory is not mapped; host
/// copies that held other bytes; uploads that could not be made.
const BAKE_SOURCE_COUNTS: usize = 9;
static BAKE_SOURCES: [AtomicU64; BAKE_SOURCE_COUNTS] = [const { AtomicU64::new(0) }; BAKE_SOURCE_COUNTS];

/// The records of its decorations a bake reads ([`State::bake_sources`]),
/// from the words of a constant buffer of its: the first and the end record
/// at byte 0x78, if they make a range of at most 256 records.
fn bake_record_range(constants: &[u32]) -> Option<(u32, u32)> {
    const RANGE_AT: usize = 0x78 / 4;
    const MOST_RECORDS: u32 = 256;
    match constants.get(RANGE_AT..RANGE_AT + 2) {
        Some(&[first, end]) if end > first && end - first <= MOST_RECORDS => Some((first, end)),
        _ => None,
    }
}

/// The slot numbers among `words` (each once, in the order they come: the
/// constants' first, at most 1,024): those not 0 that `names_texture` says
/// hold a texture view.
fn bake_candidates(words: Vec<u32>, names_texture: impl Fn(u32) -> bool) -> Vec<u32> {
    const MOST_SOURCES: usize = 1024;
    let mut seen = std::collections::HashSet::new();
    words
        .into_iter()
        .filter(|&w| w != 0 && seen.insert(w) && names_texture(w))
        .take(MOST_SOURCES)
        .collect()
}

/// Says why a bake's source could not be brought up to date (the first
/// 64 times): the bake reads it as it stands.
fn bake_source_failed(index: u32, view: &View, why: &str) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 64 {
        let text: String = format!("{view:?}").chars().take(200).collect();
        tracing::warn!(slot = index, frame = crate::frame::current(), "a decoration bake's source was not brought up to date: {why}; {text}");
    }
}

/// Adds one bake's counts to [`BAKE_SOURCES`] and says them: every bake
/// that found a source not up to date (the first 256), and the totals at
/// bakes 1, 2, 4, 8 ...
fn note_bake_sources(frame: u64, n: [u64; BAKE_SOURCE_COUNTS]) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    let all: Vec<u64> = BAKE_SOURCES
        .iter()
        .zip(n)
        .map(|(total, one)| total.fetch_add(one, Ordering::Relaxed) + one)
        .collect();
    let stale = n[3] + n[4] + n[7] + n[5];
    if stale > 0 && SAID.fetch_add(1, Ordering::Relaxed) < 256 {
        tracing::info!(
            frame,
            sources = n[1],
            current = n[2],
            showed_another_view = n[3],
            no_host_copy = n[4],
            other_bytes = n[7],
            host_written_published = n[5],
            not_mapped = n[6],
            failed = n[8],
            "a decoration bake's sources were not what title memory holds: brought up to date before the bake (XORCIST_BAKE_SOURCES=0: not)"
        );
    }
    if all[0].is_power_of_two() {
        tracing::info!(
            bakes = all[0],
            sources = all[1],
            current = all[2],
            showed_another_view = all[3],
            no_host_copy = all[4],
            other_bytes = all[7],
            host_written_published = all[5],
            not_mapped = all[6],
            failed = all[8],
            "decoration bakes' sources, since the start"
        );
    }
}

/// Free-threaded wrapper around a reusable upload-only [`HostList`] protected
/// by [`BAKE_UPLOAD`]. D3D12 command allocators, lists, and retained COM
/// resources are free-threaded when externally synchronized.
struct BakeList(HostList);
// SAFETY: accessed exclusively under `BAKE_UPLOAD`'s mutex.
unsafe impl Send for BakeList {}

/// Serializes synchronous one-shot ped/decoration bake uploads across
/// concurrent `XORCIST_THIN=1` recording threads and owns the reusable
/// upload-only host command list.
static BAKE_UPLOAD: std::sync::Mutex<Option<BakeList>> = std::sync::Mutex::new(None);

/// Pending descriptor publications for a synchronous bake upload pass: slots
/// stay on `neutral()` (or their previous compatible view) until the dedicated
/// upload list has finished executing on the host GPU.
struct BakeSync {
    publish: Vec<(u32, u64, u64)>,
    keep: Vec<std::sync::Arc<crate::resource::HostTexture>>,
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 7] = [
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
    "fa455c8a3c32577b",
    "d126bcae5d5d8d26",
    "fcee612943c008e0",
];

/// Geometry stages shared by every ped texture compositor / decoration bake
/// permutation (`vertex 089d6271be6650ef` fullscreen-triangle ped baker and
/// `mesh d4111a6e6ea49d91` decoration projection mesh), catching pixel-shader
/// permutations beyond `BAKE_PIXEL_SHADERS`.
const BAKE_GEOMETRY_SHADERS: [&str; 2] = ["089d6271be6650ef", "d4111a6e6ea49d91"];

/// Whether `shader` is a program of the title's decoration bake.
fn bake_shader(shader: &crate::pipeline::Shader) -> bool {
    let h = shader.hash.as_str();
    BAKE_PIXEL_SHADERS.contains(&h) || BAKE_GEOMETRY_SHADERS.contains(&h)
}

/// Whether a draw with the title pipeline `pipeline` bound gets the pass of
/// its own ahead of a bake ([`State::early_textures`]) by its programs:
/// written-down lists (`crate::list::thin`) translate such draws at the
/// title's call. The bakes [`State::is_bake_draw`] finds by their targets
/// alone are not known at the bind.
pub(crate) fn bake_pipeline(pipeline: This) -> bool {
    early_budgets().1 > 0 && crate::pipeline::shaders_any(pipeline, bake_shader)
}

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `XORCIST_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`XORCIST_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours and no barrier (the scratch
/// buffer stays readable as arguments until the next clamp), until one of
/// these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_INDIRECT_WINDOW").is_some_and(|v| v == "1"))
}

/// Whether indirect executions of one record are clamped in batches
/// (`crate::indirect::batch`; `XORCIST_INDIRECT_BATCH=0`: each on its own,
/// or in windows ([`windows`])).
///
/// A frame of gameplay has 4,809 indirect executions (a capture: 3,523 mesh
/// draws, 948 dispatches, 338 draws), and with the windows still 2,355
/// clamps: each a dispatch between two full waits, with the scratch buffer
/// moved twice. The replayed frame's 84.6 ms are 75.3 ms with the clamps in
/// 133 passes, and 77.7 ms in the 980 of this.
///
/// A batch is opened by the first execution after a point where arguments
/// may have changed, and all executions up to the next such point read
/// theirs from it, each exactly the record it asks for (windows guess which
/// are next, and clamp what they do not know). Arguments in buffers change
/// by dispatches and by draws whose shaders store to buffers; those end the
/// batch, so the record an execution reads is clamped after all that was
/// recorded before it, and the pass waits for all of it, exactly as the
/// clamp of its own did. Between two executions of a batch is no wait of
/// ours: there is nothing between them to wait for but draws that store to
/// no buffer.
///
/// `XORCIST_INDIRECT_BATCH=2`: a dispatch does not end the batch before the
/// title waits for it (a barrier, or a pipeline sync) or draws: what a
/// dispatch writes is not there for a later command without a wait, and
/// dispatches the title runs side by side (its tile classes, up to 92 at a
/// time) are not held up by waits of ours. Off: whether the title has ways
/// to wait that do not pass through its lists' methods is not known.
///
/// `XORCIST_INDIRECT_BATCH=3`: as 2, but neither the title's waits nor its
/// draws end the batch: an execution whose record lies in a range shaders
/// were declared to write since the pass ([`HostList::batch_written`])
/// opens a new one. After a shader that stores by address (it may write
/// anywhere) the batch ends as with 2.
pub(crate) fn batches() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("XORCIST_INDIRECT_BATCH").as_deref() {
        Ok("0") => 0,
        Ok("2") => 2,
        Ok("3") => 3,
        _ => 1,
    })
}

/// Whether a full wait (a title barrier on buffers, a pipeline sync or
/// barrier group, the wait before a clamp or a batch of clamps) is left out
/// when nothing that writes was recorded in the list since the last one
/// (`XORCIST_QUIET_WAITS=1`; off by default).
///
/// Every barrier group and clamp pass is a wait for every earlier shader
/// write, where the card drains its work. The title waits after each of its compute
/// passes, often two or three times in a row with nothing between, and a
/// batch opened after a title wait waits again. What writes: dispatches,
/// draws whose shaders store to buffers or textures, copies, clears and
/// resolves. Draws that only write render targets and depth are not
/// waited for by these (their textures move state at use). The clamps
/// write only their scratch buffers, which move state before the draws
/// read them, and the budget, by atomics; the ambient light brings its own
/// waits. The first wait in each host list is always kept.
pub(crate) fn quiet_waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_QUIET_WAITS").is_some_and(|v| v == "1"))
}

/// The records clamped by the pass opened last ([`batches`]).
struct Batch {
    table: crate::indirect::batch::Table,
    scratch: ID3D12Resource,
    /// Dispatches since, which may have written arguments
    /// (`XORCIST_INDIRECT_BATCH=2`).
    wrote: bool,
    /// A shader since that stores by address (`XORCIST_INDIRECT_BATCH=3`).
    anywhere: bool,
}

/// The host copies arguments were read from last: what a batch opens with,
/// as the executions after the first may read theirs from another one.
static ARGUMENT_COPIES: std::sync::Mutex<Vec<std::sync::Weak<crate::shadow::Shadow>>> = std::sync::Mutex::new(Vec::new());

/// [`ARGUMENT_COPIES`] that live, and `first` put in front of them.
fn argument_copies(first: &std::sync::Arc<crate::shadow::Shadow>) -> Vec<(u64, ID3D12Resource)> {
    let mut copies = ARGUMENT_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let live: Vec<_> = copies.iter().filter_map(std::sync::Weak::upgrade).filter(|s| s.id() != first.id()).collect();
    *copies = std::iter::once(first)
        .chain(&live)
        .take(crate::indirect::batch::SOURCES)
        .map(std::sync::Arc::downgrade)
        .collect();
    live.iter().map(|s| (s.id(), s.buffer.clone())).collect()
}

type RecordedViewSlots = Vec<(u32, u64, [u32; 3])>;
type LateViewSlots = (u32, std::sync::Arc<[(u32, crate::descriptor::LateTextureBinding)]>);

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    conditional_depth: Option<std::sync::Arc<crate::conditional_depth::Snapshot>>,
    conditional_draw_recorded: bool,
    pub(crate) bindless_checkpoint: bool,
    #[cfg(feature = "diagnostics")]
    pub(crate) closed_measure_kind: Option<usize>,
    /// Keep a refused recording at its original FIFO turn even when its
    /// shader cannot use an ordered selector readback.
    pub(crate) bindless_cut: bool,
    /// The PSO variant used when recording the selector prefix.
    checkpoint_pixel_masked: Option<bool>,
    pub(crate) bindless_proof: Option<crate::bindless_snapshot::Proof>,
    pub(crate) bindless_guard: Option<crate::bindless_snapshot::Guard>,
    bindless_guards: Vec<crate::bindless_snapshot::Source>,
    byte_or_slots: Vec<(u32, usize)>,
    widened_uavs: Vec<(usize, crate::byte_texture::Copy)>,
    selector_stages: Vec<crate::bindless_snapshot::SelectorStage>,
    selector_constants: std::collections::BTreeMap<u32, std::sync::Arc<crate::bindless_snapshot::BoundConstant>>,
    selector_raw_views: std::collections::BTreeMap<u32, std::sync::Arc<crate::bindless_snapshot::BoundRawView>>,
    track_selector_constants: bool,
    track_selector_raw_views: bool,
    #[cfg(feature = "diagnostics")]
    pass_inputs: Vec<(&'static crate::capture::pass::Request, crate::capture::pass::BoundInput)>,
    /// `OMSetSampleMaskX`'s mask when it leaves samples out (`None`: all).
    sample_mask: Option<u64>,
    shading_rate: Option<u32>,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    guest_root_signatures: [Option<crate::root::Reference>; 2],
    guest_tables: [Option<std::sync::Arc<crate::root::DescriptorTables>>; 2],
    guest_compute_root: Option<blake3::Hash>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// Whether `targets` have already been transitioned to `RENDER_TARGET`
    /// since the last `set_targets`, `synced`, or `reset`.
    targets_synced: bool,
    /// Last host state transitioned for `depth` (0 when invalidated).
    last_depth_state: u32,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// Whether the title has supplied a topology to restore after internal work.
    topology_set: bool,
    host_targets: Option<BoundTargets>,
    /// Smallest effective `(width, height)` across the bound render target and
    /// depth views (`None` when none is bound), for clamping host scissors.
    target_bounds: Option<(i32, i32)>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    /// Scissor rectangles last sent to the host list.
    host_scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// The records clamped in a batch, if later executions may still read
    /// them ([`batches`]).
    batch: Option<Batch>,
    /// Nothing that writes through shaders, copies or clears was recorded
    /// in this host list since its last full wait ([`quiet_waits`]).
    quiet: bool,
    /// The user data bound last, of the last stage that has some (for the
    /// report of a removed device, `crate::host::indirects`).
    #[cfg(feature = "diagnostics")]
    user: Vec<u32>,
    /// The tables the last bind made afresh for a program the stand-in for
    /// the indirect light follows (`crate::ambient`): root parameter, bytes
    /// into the view heap.
    ambient_tables: Vec<(u8, u32)>,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_heaps: [usize; 2],
    host_heaps_set: bool,
    /// The host list (its address) and its epoch the tracking above is valid
    /// for. Another list, or the same list once its `HostList::reset` gave it
    /// a new epoch, has none of what the tracking says bound: a change here
    /// clears it, so a pipeline whose root signature a previous recording
    /// bound does not skip `Set*RootSignature` on a list without one (#2237).
    host_list: (usize, u64),
    /// The host list's [`HostList::rests`] when this state last bound: a
    /// rest pipeline since replaced the pipeline and graphics root
    /// signature it bound (`crate::mesh_rest`).
    host_rests: u64,
    mapped_detiles_seen: u64,
    msaa_depth_transfers_seen: u64,
    late_view_slots: std::collections::HashMap<(bool, RecordedViewSlots), LateViewSlots>,
    /// Tables made afresh in this list: (table, slot count, contents) → first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<(u64, u32, u64), FreshTable, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The dynamic slots the list holds: title heap, host heap id, first,
    /// count; given back when the list has run, is reset or released.
    dynamic: Vec<(usize, u64, u32, u32)>,
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: std::collections::HashMap<
        (usize, u64),
        RootSlot,
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: std::collections::HashMap<
        (usize, u64),
        RootSlot,
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
    /// Tables another list made this frame that this one uses as they are
    /// ([`SharedTables`]): title heap, host heap id, first dynamic slot; let
    /// go when the dynamic slots are given back.
    shared: Vec<(usize, u64, u32)>,
    /// Root views the list bound at a 256-aligned address (root SRVs, CBVs
    /// not copied to scratch): (address, SRV) → list epoch, count of buffer
    /// changes, GPU address, bytes. The same view again before either
    /// moves finds the same copy and asks the refresh the list already
    /// holds, so it is bound without looking (`XORCIST_ROOT_SAME`).
    root_views: std::collections::HashMap<(u64, u64), (u64, u64, u64, u64), std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The tails of host copies the list's root SRV tables asked to be
    /// brought up to date: host copy → list epoch, lowest address asked.
    /// A tail runs to the copy's end, so a later ask from at or above that
    /// address is already covered and one below it needs only the bytes up
    /// to it. Forgotten when the epoch moves (it moves at every title
    /// write the list records, and at more). The copies are held by
    /// `root_srv_slots`, so a key is not another copy's.
    root_tails: std::collections::HashMap<usize, (u64, u64)>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// This recording, for [`crate::descriptor::host::HostHeap::make_listed`]
    /// (0: it has none yet).
    recording: u64,
    /// See [`State::rebinds`].
    rebinds: [u64; 2],
    /// Calls to `SetGraphicsRootSignature` / `SetComputeRootSignature` on the host list (tests).
    #[cfg(test)]
    pub(crate) root_binds: [u64; 2],
    /// `XORCIST_BARRIER_STATS`: the title's waits and dispatches in this list.
    pub(crate) bar: crate::barstat::Track,
}

impl Drop for State {
    /// A submitted list's state lives in the `Arc` of its recording
    /// ([`crate::list::detach`]), which every flight and queued execution holds
    /// until its fence has passed: the last reference goes only when nothing
    /// can run the recording again, so its slots need no bury lag.
    fn drop(&mut self) {
        crate::descriptor::release_landed_dynamic_batch(&self.dynamic);
        for &(heap, id, first) in &self.shared {
            SharedTables::let_go(heap, id, first, true, true);
        }
    }
}

impl State {
    pub(crate) fn packet_targets(&self) -> Option<PacketTargets> {
        let t = self.host_targets.as_ref()?;
        if !t.mapped_colour.is_empty() { return None }
        if t.mapped_depth && !crate::resource::mapped_htile(self.depth as This) { return None }
        let p = crate::pipeline::host_pipeline(self.pipeline as This)?;
        if p.compute || p.stages.iter().any(closed::has_untracked_effects) { return None }
        let pipeline = if crate::asked_for!("XORCIST_QUEUE_MIXED_PSO")
            && self.checkpoint_pixel_masked == Some(false)
            && let Some(root) = &self.guest_root_signatures[0]
            && let Some((state, false)) = crate::pipeline::depth_stencil_state(self.pipeline as This)
        {
            PacketPipeline::Graphics {
                root: root.clone(), heaps: self.heaps, mesh: p.mesh, depth_state: self.depth_state,
                planes: depth_access(&state),
            }
        } else {
            PacketPipeline::Exact(self.pipeline)
        };
        Some(PacketTargets { pipeline, depth: self.depth, mapped: t.mapped_depth,
            keys: t.keys.clone(), resources: self.targets.clone() })
    }

    pub(crate) fn can_share_guarded_graphics_fence(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This)
            .is_some_and(|pipeline| pipeline.stages.iter().all(|stage| !closed::has_untracked_effects(stage)))
    }

    #[cfg(test)]
    pub(crate) fn test_keep_dynamic(&mut self, heap: usize, id: u64, first: u32, n: u32) {
        self.dynamic.push((heap, id, first, n));
    }

    /// Direct and the Thin back list both seal a selector prefix on their
    /// native queue. Check the pipeline actually selected for the Draw below.
    pub(crate) fn checkpoint_draw() -> bool {
        !crate::list::thin::on() || crate::queue::cuts()
    }

    fn checkpoint_pipeline(&self, pipeline: &HostPipeline, mesh: bool) -> bool {
        if pipeline.mesh != mesh || pipeline.compute { return false }
        pipeline.stages.iter().all(|stage| {
            let translated = stage.translated();
            let eligible = !translated.writes || self.checkpoint_uavs(pipeline, stage);
            if !eligible {
                tracing::debug!(target: "xorcist_gpu::htile_binding", shader = %stage.shader.hash,
                    stores_by_address = translated.stores_by_address, root_uavs = ?stage.root_uavs.len(),
                    indexed = ?translated.host.root_indexed_views, ambient = stage.shader.ambient.is_some(),
                    heap_proof = pipeline.bindless_reads(stage).is_some(),
                    table_uavs = ?translated.used.iter().filter(|used| used.kind == ResourceType::Uav).collect::<Vec<_>>(),
                    "shader writes need a retained UAV before a selector checkpoint");
            }
            eligible
        })
    }

    fn checkpoint_uavs(&self, pipeline: &HostPipeline, stage: &crate::pipeline::host::Stage) -> bool {
        let translated = stage.translated();
        if translated.stores_by_address || stage.has_guest_root_uav() || stage.shader.ambient.is_some()
            || !translated.host.root_indexed_views.is_empty()
            || translated.tables.groups.iter().any(|group| group.has_uav && !group.indexed.is_empty())
        {
            return false;
        }
        let Some(reads) = pipeline.bindless_reads(stage) else { return false };
        let heap_uavs = reads.iter().any(|read| read.kind.is_uav());
        let mut uavs = translated.used.iter().filter(|used| used.kind == ResourceType::Uav).peekable();
        (heap_uavs || uavs.peek().is_some()) && uavs.all(|used| {
            if used.root != RootType::Table { return false }
            let Some(&Root::Table(base)) = self.roots_ref(false).get(usize::from(used.slot)) else { return false };
            base.checked_add(u64::from(used.table_offset_dwords) * 4)
                .and_then(crate::descriptor::view)
                .is_some_and(|view| unresolved_mapped_graphics_view(&view)
                    && (crate::descriptor::host::bounded_typed_buffer_uav(&view).is_some()
                        || PlacedDrawUav::texture_extent(&view).is_some()))
        })
    }

    pub(crate) fn draw_objects(&self) -> impl Iterator<Item = usize> + '_ {
        [self.pipeline, self.depth].into_iter().chain(self.heaps).chain(self.targets.iter().copied())
            .filter(|&address| address != 0)
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn trace_graphics_root(&self) -> Option<String> {
        self.guest_root_signatures[0].as_ref().and_then(crate::root::Reference::checksum)
    }

    pub(crate) fn draw_bindings(&self) -> Self {
        let mut state = Self::default();
        state.pipeline = self.pipeline;
        state.sample_mask = self.sample_mask;
        state.checkpoint_pixel_masked = self.checkpoint_pixel_masked;
        state.shading_rate = self.shading_rate;
        state.heaps = self.heaps;
        state.graphics = self.graphics.clone();
        state.guest_root_signatures = self.guest_root_signatures.clone();
        state.guest_tables = self.guest_tables.clone();
        state.vertex = self.vertex;
        state.index = self.index;
        state.targets = self.targets.clone();
        state.depth = self.depth;
        state.depth_state = self.depth_state;
        state.topology = self.topology;
        state.topology_set = self.topology_set;
        state.host_targets = self.host_targets.clone();
        state.target_bounds = self.target_bounds;
        state.viewports = self.viewports.clone();
        state.scissors = self.scissors.clone();
        state.blend = self.blend;
        state.stencil = self.stencil;
        state.depth_bounds = self.depth_bounds;
        state
    }

    pub(crate) fn take_selector_sources(&mut self) -> Vec<crate::bindless_snapshot::Source> {
        std::mem::take(&mut self.bindless_guards)
    }

    pub(crate) fn take_selector_stages(&mut self) -> Vec<crate::bindless_snapshot::SelectorStage> {
        std::mem::take(&mut self.selector_stages)
    }

    fn recording_selector_prefix(&self) -> bool {
        self.bindless_checkpoint && self.bindless_proof.is_none() && !self.bindless_guards.is_empty()
    }

    pub(crate) fn selector_heap(&self) -> &crate::descriptor::Heap {
        crate::descriptor::heap(self.heaps[0] as This)
    }
    /// Separate the descriptor ownership of a sealed segment from the
    /// guest bindings carried into the next segment.
    pub(crate) fn seal_segment(&mut self) -> Self {
        self.root_views.clear();
        self.root_tails.clear();
        self.late_view_slots.clear();
        self.window = None;
        self.batch = None;
        self.recording = 0;
        let mut sealed = Self::default();
        sealed.dynamic = std::mem::take(&mut self.dynamic);
        sealed.shared = std::mem::take(&mut self.shared);
        sealed.fresh_tables = std::mem::take(&mut self.fresh_tables);
        sealed.root_srv_slots = std::mem::take(&mut self.root_srv_slots);
        sealed.root_uav_slots = std::mem::take(&mut self.root_uav_slots);
        sealed
    }

    /// Gives back only dynamic slots once this detached list's host fence
    /// has completed. Leave backing state to the original cleanup point.
    pub(crate) fn release_landed_slots(&mut self) {
        if !self.tables_gone {
            self.release_dynamic_slots();
        }
    }

    fn release_dynamic_slots(&mut self) {
        // One `SHADER_HEAPS` read and one heap lock per (heap, id), not per range: most
        // ranges are one slot, and the per-range locks cost several ms a frame (issue 4591).
        crate::descriptor::release_landed_dynamic_batch(&self.dynamic);
        self.dynamic.clear();
    }

    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self, retire_resources: bool) {
        if self.tables_gone && self.dynamic.is_empty() && self.shared.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        crate::descriptor::release_dynamic_batch(&self.dynamic, retire_resources);
        self.dynamic.trim();
        for (heap, id, first) in self.shared.drain(..) {
            SharedTables::let_go(heap, id, first, retire_resources, true);
        }
        self.fresh_tables.trim();
        self.recording = 0;
        self.root_srv_slots.trim();
        self.root_uav_slots.clear();
        self.root_views.trim();
        self.root_tails.clear();
        self.tables_gone = true;
    }
}

/// An experiment on the title's scissor rectangles (`XORCIST_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XORCIST_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`XORCIST_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("XORCIST_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `XORCIST_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("XORCIST_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Whether draws under the console's sample mask use the pixel shader that discards the
/// pixels it leaves out (#1407; `XORCIST_SAMPLE_MASK=0`: not).
fn sample_mask_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_SAMPLE_MASK").is_none_or(|v| v != "0"))
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    let all = DROPPED.load(Ordering::Relaxed);
    all.saturating_sub(DROPPED_TAKEN.swap(all, Ordering::Relaxed))
}

/// Draws, mesh dispatches and dispatches dropped since the start.
pub(crate) fn dropped_all() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `XORCIST_VIEW_EXTENT=0` it counts the views that were
/// read stale. With growing windows (`crate::shadow::grow`) the pass then
/// makes the slot again; what is counted is what it found before that.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
// The counters below are kept with growing windows only (diagnostics, for
// the memory line "heap slots elsewhere").
/// Of [`HEAP_VIEWS_ELSEWHERE`], the ones whose slot made again still showed
/// another copy: `make` and `buffer_copy` look the copy up differently.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_STILL_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// The heap pass's slots that showed another copy, by (kind of the copy
/// shown) * 5 + (kind of the copy found), `crate::shadow::copy_kind`.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_ELSEWHERE_WHY: [AtomicU64; 25] = [const { AtomicU64::new(0) }; 25];
/// Of them, the views that begin outside their buffer.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_ELSEWHERE_OUTSIDE: AtomicU64 = AtomicU64::new(0);
/// Slots made again on the longer window that show nothing since.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_MADE_AGAIN_NULL: AtomicU64 = AtomicU64::new(0);
/// The distinct slots that showed another copy.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_ELSEWHERE_SLOTS: std::sync::Mutex<std::collections::BTreeSet<u32>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());
/// Slots looked at, and passes, since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_LOOKS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Of the passes, nanoseconds since the last frame line: looking at slots,
/// the spans and refreshes of their copies, the texture side.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SPLIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Passes after which every buffer slot of the heap was looked at again.
const HEAP_ROUND: u64 = 16;

/// Whether the slots looked at again for no write are a part of them at
/// every pass, each slot at every sixteenth (`XORCIST_HEAP_SPREAD=0`: all of
/// them at every sixteenth pass, as before).
///
/// All at once was some 115 ms on a thread that records the frame, every
/// sixteenth frame (72,000 slots; run record-1: 11 ms a pass in the lines
/// without such a pass, 22 in those of ten frames with one). A slot is
/// looked at as often as before.
fn heap_spread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_HEAP_SPREAD").is_none_or(|v| v != "0"))
}

/// The host copy and range the buffer view of each of a heap's slots reads
/// ([`State::heap_buffers`]), by slot.
struct HeapRanges<T> {
    /// Index into `dense` per slot (`u32::MAX` = empty).
    index: Vec<u32>,
    /// Tightly packed `(slot, (T, from, to))` for active slots only.
    dense: Vec<(u32, (T, u64, u64))>,
}

impl<T> Default for HeapRanges<T> {
    fn default() -> Self {
        Self { index: Vec::new(), dense: Vec::new() }
    }
}

/// Descriptor-derived references belong to the heap that produced them.
#[derive(Default)]
pub(crate) struct BufferSweep {
    passes: u64,
    ranges: HeapRanges<std::sync::Arc<crate::shadow::Shadow>>,
    // Last refresh frame and covered interval for throttled, unwatched copies.
    unwatched: std::collections::HashMap<u64, (u64, u64, u64)>,
    last_spans: usize,
}

impl<T> HeapRanges<T> {
    fn clear(&mut self) {
        self.index.fill(u32::MAX);
        self.dense.clear();
    }

    fn remove(&mut self, slot: usize) {
        if slot >= self.index.len() {
            return;
        }
        let idx = self.index[slot];
        if idx == u32::MAX {
            return;
        }
        self.index[slot] = u32::MAX;
        let idx = idx as usize;
        self.dense.swap_remove(idx);
        if let Some((moved_slot, _)) = self.dense.get(idx) {
            self.index[*moved_slot as usize] = idx as u32;
        }
    }

    fn set(&mut self, slot: u32, range: Option<(T, u64, u64)>) {
        let slot_idx = slot as usize;
        let Some(range) = range else {
            self.remove(slot_idx);
            return;
        };
        if slot_idx >= self.index.len() {
            self.index.resize(slot_idx + 1, u32::MAX);
        }
        let idx = self.index[slot_idx];
        if idx == u32::MAX {
            self.index[slot_idx] = self.dense.len() as u32;
            self.dense.push((slot, range));
        } else {
            self.dense[idx as usize].1 = range;
        }
    }

    /// Forgets the slots of one of `parts` parts
    /// (`HostHeap::buffer_slots_of`).
    fn forget_part(&mut self, part: u32, parts: u32) {
        let mut slot = part as usize;
        let step = parts as usize;
        while slot < self.index.len() {
            self.remove(slot);
            slot += step;
        }
    }

    fn ranges(&self) -> impl Iterator<Item = &(T, u64, u64)> {
        self.dense.iter().map(|(_, r)| r)
    }

    #[cfg(test)]
    fn is_none(&self, slot: u32) -> bool {
        self.index.get(slot as usize).is_none_or(|&idx| idx == u32::MAX)
    }

    /// The slots whose kept copy `f` picks.
    fn slots_where(&self, f: impl Fn(&T) -> bool) -> Vec<u32> {
        let mut slots: Vec<u32> = self.dense.iter().filter(|(_, (copy, ..))| f(copy)).map(|&(slot, _)| slot).collect();
        // (`dense` is in no order once a slot was removed.)
        slots.sort_unstable();
        slots
    }
}

#[cfg(test)]
mod heap_range_tests {
    use super::{HEAP_ROUND, HeapRanges};

    /// Round by round every slot is looked at again once, whatever was
    /// written between, and what a slot holds is what was found last.
    #[test]
    fn every_slot_is_looked_at_again_in_a_round() {
        const SLOTS: u32 = 1000;
        let mut ranges = HeapRanges::default();
        ranges.set(7, None);
        assert_eq!(ranges.ranges().count(), 0);
        for slot in (0..SLOTS).step_by(3) {
            ranges.set(slot, Some(((), 0, 1)));
        }
        let parts = HEAP_ROUND as u32;
        for pass in 1..=HEAP_ROUND {
            let part = (pass % HEAP_ROUND) as u32;
            ranges.forget_part(part, parts);
            for slot in (0..SLOTS).step_by(3).filter(|slot| slot % parts == part) {
                assert!(ranges.is_none(slot), "slot {slot} not forgotten");
                ranges.set(slot, Some(((), pass, pass)));
            }
            assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize);
        }
        assert!(ranges.ranges().all(|r| r.1 != 0), "a slot not looked at in a round");
        ranges.set(3, None);
        assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize - 1);
    }

    /// The slots whose kept copy is a window taken over are found, and
    /// those forgotten for this pass's part are not.
    #[test]
    fn the_slots_on_a_window_taken_over_are_found() {
        let mut ranges = HeapRanges::default();
        ranges.set(2, Some((false, 0, 1)));
        ranges.set(5, Some((true, 0, 1)));
        ranges.set(9, Some((true, 4, 8)));
        ranges.set(12, None);
        assert_eq!(ranges.slots_where(|&taken| taken), [5, 9]);
        assert_eq!(ranges.slots_where(|&taken| !taken), [2]);
        // Part 1 of 4 is 1, 5, 9: the pass looks at those anyway.
        ranges.forget_part(1, 4);
        assert!(ranges.slots_where(|&taken| taken).is_empty());
    }

    /// The spans of 4,400 copies from the ranges of 72,000 slots, as a pass
    /// makes them, by slot and from the table they were in. Run with
    /// `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn spans_of_a_pass() {
        use std::collections::HashMap;
        use std::sync::Arc;
        let copies: Vec<Arc<u64>> = (0..4400).map(Arc::new).collect();
        let (mut table, mut slots) = (HashMap::new(), HeapRanges::default());
        for slot in 0..72_000u32 {
            let copy = &copies[slot as usize * 7919 % 4400];
            table.insert(slot, (copy.clone(), u64::from(slot), u64::from(slot) + 64));
            slots.set(slot, Some((copy.clone(), u64::from(slot), u64::from(slot) + 64)));
        }
        fn join<S: std::hash::BuildHasher + Default>(ranges: &mut dyn Iterator<Item = &(Arc<u64>, u64, u64)>) -> usize {
            let mut spans: HashMap<usize, (Arc<u64>, u64, u64), S> = HashMap::default();
            for (copy, from, to) in ranges {
                let span = spans.entry(Arc::as_ptr(copy) as usize).or_insert_with(|| (copy.clone(), *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
            spans.len()
        }
        let best = |f: &mut dyn FnMut() -> usize| {
            (0..30)
                .map(|_| {
                    let t = std::time::Instant::now();
                    assert_eq!(f(), 4400);
                    t.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::MAX, f64::min)
        };
        println!(
            "{:.2} ms from the table, {:.2} ms by slot",
            best(&mut || join::<std::hash::RandomState>(&mut table.values())),
            best(&mut || join::<std::hash::BuildHasherDefault<crate::host::AddressHash>>(&mut slots.ranges())),
        );
    }
}

/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);
/// The last time an exhausted texture queue asked for idle reclamation.
static LAST_IDLE_RECLAIM: AtomicU64 = AtomicU64::new(0);
static IDLE_RECLAIM_REQUESTED: AtomicBool = AtomicBool::new(false);

fn idle_reclaim_due(now: u64, last: u64) -> bool {
    now.saturating_sub(last) >= 250
}

pub(crate) fn request_idle_reclaim() {
    let now = crate::host::now_ms();
    let last = LAST_IDLE_RECLAIM.load(Ordering::Relaxed);
    if idle_reclaim_due(now, last)
        && LAST_IDLE_RECLAIM
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        IDLE_RECLAIM_REQUESTED.store(true, Ordering::Relaxed);
    }
}

pub(crate) fn take_idle_reclaim_request() -> bool {
    IDLE_RECLAIM_REQUESTED.swap(false, Ordering::Relaxed)
}

#[cfg(test)]
mod idle_reclaim_tests {
    use super::idle_reclaim_due;

    #[test]
    fn idle_reclaim_is_throttled_for_250_ms() {
        assert!(!idle_reclaim_due(249, 0));
        assert!(idle_reclaim_due(250, 0));
        assert!(idle_reclaim_due(500, 250));
        assert!(!idle_reclaim_due(200, 250));
    }
}

/// Textures a pass makes from their small levels for want of room at most
/// (`crate::resource::make_small`; 256 KiB each at most by default).
const SMALL_PER_PASS: u32 = 512;

/// With `XORCIST_TEX_PARK=1`: bytes of whole copies a pass lets be made for
/// want of room at most (in a card hole, else parked in the PC's memory);
/// past it the slot waits for the next pass, as a slot past
/// [`SMALL_PER_PASS`] did.
const PARK_PER_PASS: u64 = 512 << 20;

/// `XORCIST_TEX_PARK_CHECK=1` (off): slots made at once are looked at for a
/// copy no upload has filled yet (`crate::resource::PARK_CHECK`).
fn park_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("XORCIST_TEX_PARK_CHECK"))
}

/// Since the start: slots that waited a pass for [`PARK_PER_PASS`].
pub(crate) static PARK_PASS_FULL: AtomicU64 = AtomicU64::new(0);
/// Since the start: slots held back for want of card room (`Told::Held`, or
/// left due for the next pass). With `XORCIST_TEX_PARK=1`: none.
pub(crate) static SLOTS_HELD: AtomicU64 = AtomicU64::new(0);
/// Since the start, with `XORCIST_TEX_PARK=1`: slots made with no card room
/// whose texture could not be parked or was not found as one the park
/// weighs (a view of another kind, a placed view with no resource found,
/// one not parkable): made all the same, the texture pool placing the copy
/// where there is room (a card hole, else a parked block) or the card
/// taking it as before. Held, they were the flashing distant trees of runs
/// 153554 and 152833 (33,025 and 82,189 "card past 97 %").
pub(crate) static PARK_THROUGH: AtomicU64 = AtomicU64::new(0);

/// Bytes (whole console layouts) of textures made small that a pass with room
/// lets grow to their levels at most (`crate::resource::grow_small`).
const GROW_PER_PASS: u64 = 64 << 20;
/// [`GROW_PER_PASS`] with texture residency (`XORCIST_TEX_RESIDENCY=1`),
/// which keeps the room for them.
const GROW_PER_PASS_RESIDENCY: u64 = 256 << 20;
/// Free bytes of the texture pool kept when copies made small grow there with
/// the card short of room (`grow_small`).
const GROW_KEEP_FREE: u64 = 512 << 20;

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

/// Slots with no host texture at all admitted just over the 72% room line.
pub(crate) static HEAP_TEXTURES_FIRST_FULL: AtomicU64 = AtomicU64::new(0);

/// First uploads are bounded in one window so a whole frame of faces cannot
/// commit together. The room check charges the texture's actual bytes: a
/// 12 KiB face must not reserve 64 MiB and shut out the other faces before
/// either the window or the 80% ceiling is near.
fn first_upload_window_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("XORCIST_TEXTURE_FIRST_UPLOAD_WINDOW_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(5000)
            .max(1)
    })
}

fn first_upload_window_bytes() -> u64 {
    static MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("XORCIST_TEXTURE_FIRST_UPLOAD_WINDOW_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(128)
            .saturating_mul(1 << 20)
    })
}

static FIRST_UPLOAD_WINDOW: std::sync::Mutex<(u64, u64)> = std::sync::Mutex::new((0, 0));

/// First-upload window admission; a commit deferral stops the pass for retry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WindowAdmission {
    Admitted,
    Full,
    CommitDeferred,
}

fn first_upload_reserve(bytes: u64, memory: Option<[u64; 4]>, has_commit: bool) -> WindowAdmission {
    let now = crate::host::now_ms() / first_upload_window_ms();
    let cap = first_upload_window_cap(memory);
    let mut window = FIRST_UPLOAD_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    first_upload_admission(&mut window, now, bytes, cap, has_commit)
}

/// Without an explicit `XORCIST_TEXTURE_FIRST_UPLOAD_WINDOW_MB`, the window
/// spends the real headroom under the hard guards, not a flat 128 MiB. Each
/// upload is still checked against `room_for_first_upload`, so the 72% line
/// and 80% ceiling remain the binding limits as the window drains.
fn first_upload_window_cap(memory: Option<[u64; 4]>) -> u64 {
    static EXPLICIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *EXPLICIT.get_or_init(|| std::env::var_os("XORCIST_TEXTURE_FIRST_UPLOAD_WINDOW_MB").is_some()) {
        first_upload_window_bytes()
    } else {
        crate::resource::first_upload_headroom(memory)
    }
}

/// The accounting in [`first_upload_reserve`], kept separate so a test can
/// prove that small faces do not use a 64 MiB room-check floor as their cost.
fn first_upload_admission(
    window: &mut (u64, u64),
    now: u64,
    bytes: u64,
    cap: u64,
    has_commit: bool,
) -> WindowAdmission {
    if window.0 != now {
        *window = (now, 0);
    }
    let Some(spent) = window.1.checked_add(bytes).filter(|&spent| spent <= cap) else {
        return WindowAdmission::Full;
    };
    if !has_commit {
        return WindowAdmission::CommitDeferred;
    }
    window.1 = spent;
    WindowAdmission::Admitted
}

#[cfg(test)]
mod first_upload_window_tests {
    use super::{WindowAdmission, first_upload_admission};

    fn first_upload_spend(window: &mut (u64, u64), now: u64, bytes: u64, cap: u64) -> bool {
        first_upload_admission(window, now, bytes, cap, true) == WindowAdmission::Admitted
    }

    #[test]
    fn first_upload_deferred_for_commit_preserves_the_exact_remaining_allowance() {
        let mut window = (7, 40);
        let admit = |w: &mut (u64, u64), bytes, commit| first_upload_admission(w, 7, bytes, 100, commit);
        assert_eq!(admit(&mut window, 60, false), WindowAdmission::CommitDeferred);
        assert_eq!(window, (7, 40));
        assert_eq!(admit(&mut window, 61, true), WindowAdmission::Full);
        assert_eq!(admit(&mut window, 60, true), WindowAdmission::Admitted);
        assert_eq!(window, (7, 100));
    }

    #[test]
    fn small_first_uploads_share_the_window_by_their_own_bytes() {
        let cap = 128 << 20;
        let mut window = (7, 0);
        assert!(first_upload_spend(&mut window, 7, 12 << 10, cap));
        assert!(first_upload_spend(&mut window, 7, 217 << 10, cap));
        let spent = (12 + 217) << 10;
        assert_eq!(window, (7, spent));
        assert!(first_upload_spend(&mut window, 7, 64 << 20, cap));
        let spent = spent + (64 << 20);
        assert_eq!(window.1, spent);
        assert!(!first_upload_spend(&mut window, 7, 64 << 20, cap));
        assert_eq!(window.1, spent, "a refused upload must not spend again");
        assert!(first_upload_spend(&mut window, 8, 64 << 20, cap));
    }

    #[test]
    fn a_ceiling_sized_window_admits_a_backlog() {
        let cap = 956 << 20;
        let mut window = (7, 0);
        let each = 217 << 10;
        for _ in 0..4000 {
            assert!(first_upload_spend(&mut window, 7, each, cap));
        }
        let spent = window.1;
        assert_eq!(spent, 4000 * each);
        assert!(!first_upload_spend(&mut window, 7, cap - spent + 1, cap));
    }

    #[test]
    fn a_refused_window_opener_starves_no_smaller_face() {
        let cap = 128 << 20;
        let mut window = (7, 0);
        // The window's first request is past the cap: refused, nothing spent.
        assert!(!first_upload_spend(&mut window, 7, 256 << 20, cap));
        assert_eq!(window, (7, 0));
        // The smaller faces of the same window still go.
        assert!(first_upload_spend(&mut window, 7, 12 << 10, cap));
        assert_eq!(window.1, 12 << 10);
    }

    #[test]
    fn placed_buffer_is_excluded_from_texture_check() {
        let mut buf = [0u32; 14];
        buf[0] = 1; // D3D12_RESOURCE_DIMENSION_BUFFER
        let mut tex2d = [0u32; 14];
        tex2d[0] = 3; // D3D12_RESOURCE_DIMENSION_TEXTURE2D
        assert_eq!(crate::resource::placed_bytes(&buf), None);
        assert_ne!(buf[0], tex2d[0]);
    }
}

/// The look count of a slot a look found changed with nothing told of it
/// ([`painted_every`]): looked at again every so many frames for good,
/// not by [`RECHECK_FRAMES`].
const PAINTED: u8 = u8::MAX;

/// How many frames apart a texture picked by index is looked at once a look
/// found it changed with nothing to tell of it (`XORCIST_PAINTED_EVERY=<frames>`;
/// 0 or unset: as before, by [`RECHECK_FRAMES`], and no more after the last).
///
/// Such a texture is one the title paints through another view of its pages
/// (all of 191 in a run on an RTX 3080 Ti had blocks shown elsewhere): six
/// slots, changed again and again 13 to 53 frames after their upload, the
/// next looks of the schedule after one at the next frame. Between looks it
/// was shown as it was up to 40 frames before (three seconds at 12 frames a
/// second), and after the fifth look found it as it was, until its slot was
/// written again. A look reads 48 KiB.
fn painted_every() -> u64 {
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| std::env::var("XORCIST_PAINTED_EVERY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0).min(120))
}

/// The memory (start addresses) of textures a look found painted, with
/// [`painted_every`]: one uploaded there again starts at that pace, under
/// whatever slot, and not by [`RECHECK_FRAMES`]. The mark is a slot's, and a
/// slot written again lost it: in a run on an RTX 3080 Ti such textures were
/// found changed for the first time 56 and 176 frames after their upload,
/// at the schedule's second and third looks, shown as they were before for
/// up to that long. At most [`PAINTED_AT_MOST`] addresses; memory used again
/// for another texture costs that one a look a frame.
static PAINTED_AT: std::sync::Mutex<Option<std::collections::HashSet<u64>>> = std::sync::Mutex::new(None);

const PAINTED_AT_MOST: usize = 4096;

/// `at` holds a texture a look found painted ([`PAINTED_AT`]).
fn painted_at(at: u64) {
    let mut set = PAINTED_AT.lock().unwrap_or_else(|e| e.into_inner());
    let set = set.get_or_insert_with(Default::default);
    if set.len() >= PAINTED_AT_MOST {
        set.clear();
    }
    set.insert(at);
}

/// The wait and look count of an upload's first look: at [`painted_every`]'s
/// pace for memory found painted before ([`PAINTED_AT`]), else as given.
fn first_look(at: u64, wait: u64, looks: u8) -> (u64, u8) {
    if painted_every() > 0
        && PAINTED_AT.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|set| set.contains(&at))
    {
        (painted_every(), PAINTED)
    } else {
        (wait, looks)
    }
}

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);

/// Whether a pass over the textures picked by index on a full card holds
/// back the slots that need a new host copy (`XORCIST_FULL_CARD_PASS=0`:
/// no, as before: they stay due, each pass looks at the same ones again
/// and stops at the 257th). Held back, such a slot is looked at again
/// after about four seconds or as soon as the card has room, and the pass
/// goes on to the slots behind it: the ones whose host copy exists and
/// only wants bringing up to date, and the ones whose memory went (letting
/// their host copies go is what makes room). What is uploaded while the
/// card has room is the same either way.
fn full_card_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_FULL_CARD_PASS").is_none_or(|v| v != "0"))
}

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`XORCIST_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
/// (`XORCIST_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_HEAP_RECHECK").is_none_or(|v| v != "0"))
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_SAME: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, the frames the oldest due one has waited, and those
/// uploaded whole that wait for a look again; then, for the benchmark
/// record, due slots not uploaded since their last write whose memory no
/// look found missing (late on the layer's side) and those a look found not
/// mapped (late on the title's), and the slots held back for card room.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
/// The pace frame (`crate::frame::current`) of the pass that stored
/// [`HEAP_TEXTURES_QUEUE`], plus one (0: no pass yet), while the benchmark
/// record is on: stored after it, with Release, so a reader that loads it
/// first (Acquire) sees, in each cell, that pass's census or a later one's.
/// Not one pass's census as a whole: passes run on several recording
/// threads at once and their stores can interleave, so a reader may see
/// cells of two censuses a moment apart (the late counts then need not add
/// up to the due one).
pub(crate) static HEAP_TEXTURES_CENSUS_PACE: AtomicU64 = AtomicU64::new(0);
/// Since the start, for the benchmark record (while it is on): the pass over
/// textures picked by index, nanoseconds from its entry to its end, and
/// passes that ran to their end (one returning early is in neither). Never
/// swapped.
pub(crate) static TEX_PASS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Microseconds the pass over textures picked by index spent, since the
/// last 5-second line, on: looks again at slots uploaded whole (a
/// fingerprint of 48 KiB), asking how much of a texture's memory is mapped,
/// asking whether a host copy holds what memory holds (a digest of all of
/// it), staging uploads (`readable`); the passes in all; making host copies
/// (`resource::host_resource`: creation, residency); and making the slots'
/// views (`mirror`, the placed texture's resource). In the first runs with
/// the line (2026-11-26 16:52) the first four were a third of the passes'
/// time. The pass stops at `XORCIST_TEXTURE_STAGE_MS` (16 in
/// the launcher), and in play it ran 18-20 ms a frame for about 20
/// textures: these say what took the time.
/// In nanoseconds: in microseconds each call lost what it took below the
/// next whole one, and a slot asks five or six such short questions.
pub(crate) static HEAP_TEXTURE_NANOS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// `f`'s result, its time added to [`HEAP_TEXTURE_NANOS`]' place `slot`.
fn timed<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    HEAP_TEXTURE_NANOS[slot].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    out
}

/// Nanoseconds of the pass over textures picked by index outside the parts
/// of [`HEAP_TEXTURE_NANOS`], since the last 5-second line (2026-11-26 in a
/// cutscene: 846 of 1,408 ms were none of those): telling the queue what
/// came of each slot (`TextureQueue`, its lock included); reading the slots'
/// records (the view a slot holds, what its host slot was made from);
/// fingerprints made after an upload or a look that found the host copy
/// the same (for the looks again, `RECHECK_FRAMES`); handing first uploads
/// to the copy queue ahead (`texture::ahead`: the staging buffer is made
/// here); slots shown after their upload, flipped, or made at once; asking
/// whether a staged texture's memory is all there (`texture::staged`); the
/// other checks of an upload (the device, the staging map, the commit
/// reserve); and the pass's work before its loop over the slots (not in
/// [`HEAP_TEXTURE_NANOS`]' place 4: what was due made due, the slots due
/// found and ordered, the flips and remade views of earlier uploads).
pub(crate) static HEAP_TEXTURE_REST: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// `f`'s result, its time added to [`HEAP_TEXTURE_REST`]' place `slot`.
fn rest<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    HEAP_TEXTURE_REST[slot].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    out
}

/// Slots the pass took up since the last 5-second line, and what came of
/// them: looked at again after an upload and found unchanged; memory not
/// mapped; no more of it mapped than at its upload in part; nothing to
/// bring up to date (a texture the host writes, no texture); held back for
/// want of room on the card; the host copy held those bytes; uploaded by
/// the copy queue ahead; uploaded in the pass's list; read through tables
/// (the draws upload it). Places: [`slot_outcome`].
pub(crate) static HEAP_TEXTURE_SLOTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
/// Places of [`HEAP_TEXTURE_SLOTS`].
mod slot_outcome {
    pub(super) const TAKEN: usize = 0;
    pub(super) const UNCHANGED: usize = 1;
    pub(super) const AWAY: usize = 2;
    pub(super) const NO_MORE: usize = 3;
    pub(super) const NOTHING: usize = 4;
    pub(super) const HELD: usize = 5;
    pub(super) const SAME: usize = 6;
    pub(super) const AHEAD: usize = 7;
    pub(super) const LISTED: usize = 8;
    pub(super) const TABLED: usize = 9;
}

fn outcome(which: usize) {
    HEAP_TEXTURE_SLOTS[which].fetch_add(1, Ordering::Relaxed);
}

/// Whether the pass over textures picked by index tells the queue what came
/// of its slots a batch at a time ([`Tells`]), and takes what the queue
/// knows of a slot looked at again with the slots due
/// (`HostHeap::texture_slots_due_known`; `XORCIST_QUEUE_BATCH=0`: each told
/// and asked at its turn, a take of the queue's lock each, as before).
fn queue_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_QUEUE_BATCH").is_none_or(|v| v != "0"))
}

/// What the pass over textures picked by index found of its slots, told to
/// the queue [`Tells::BATCH`] slots at a time and when the pass ends
/// (`HostHeap::texture_slots_told`): a take of the queue's lock for a batch,
/// where each slot took it once or twice (90,000-250,000 slots in 5 s of a
/// cutscene, coolfox-20261126-233017, while the recording threads took it for
/// every record they made). A slot's entry is told of after a few more slots'
/// work, as it would be if the pass's thread had been held up for that long;
/// the queue drops what is told of a write that is not the one it holds
/// (`TextureQueue::same`), as before. With [`queue_batch`] off, each at once.
struct Tells<'a> {
    host: &'a crate::descriptor::host::HostHeap,
    told: Vec<(u32, u64, u64, crate::descriptor::host::Told)>,
    rechecks: Vec<crate::descriptor::host::TextureRecheck<'a>>,
}

impl Tells<'_> {
    /// Few slots' work (some microseconds each), so that a pass that takes
    /// the slots due meanwhile on another thread finds few of these told
    /// late.
    const BATCH: usize = 64;

    fn tell(&mut self, index: u32, write: u64, what: crate::descriptor::host::Told) {
        use crate::descriptor::host::Told;
        let host = self.host;
        if !queue_batch() {
            rest(0, || match what {
                Told::Done(again) => host.texture_slot_done(index, write, again),
                Told::Recheck(due, at, print, looks, uploaded) => {
                    host.texture_slot_recheck(index, write, due, at, print, looks, uploaded);
                }
                Told::Later(frame, most) => host.texture_slot_later(index, write, frame, most),
                Told::Held(due) => host.texture_slot_held(index, write, due),
            });
            return;
        }
        self.told.push((index, write, crate::frame::current(), what));
        if self.told.len() >= Self::BATCH {
            self.flush();
        }
    }

    fn flush(&mut self) {
        if !self.told.is_empty() {
            let host = self.host;
            rest(0, || host.texture_slots_told(&mut self.told));
        }
        self.rechecks.clear();
    }
}

impl Drop for Tells<'_> {
    fn drop(&mut self) {
        self.flush();
    }
}

/// Of [`HEAP_TEXTURE_REST`]' place 4 (slots shown after their upload,
/// flipped or made at once), since the last 5-second line: nanoseconds and
/// calls of slots made at once (`HostHeap::mirror` by the pass), of slots
/// shown after their upload (`texture_slot_show_after`), and of slots
/// flipped (`texture_slot_flip`, or made at once as they show an earlier
/// view of the same texture): [ns made, ns after, ns flipped, made, after,
/// flipped].
pub(crate) static HEAP_TEXTURE_SHOWN: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// `f`'s result, its time added to [`HEAP_TEXTURE_REST`]' place 4 and to
/// [`HEAP_TEXTURE_SHOWN`]' place `which`.
fn shown<T>(which: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    let ns = started.elapsed().as_nanos() as u64;
    HEAP_TEXTURE_REST[4].fetch_add(ns, Ordering::Relaxed);
    HEAP_TEXTURE_SHOWN[which].fetch_add(ns, Ordering::Relaxed);
    HEAP_TEXTURE_SHOWN[3 + which].fetch_add(1, Ordering::Relaxed);
    out
}

/// Of the slots the pass found nothing to bring up to date for
/// ([`slot_outcome::NOTHING`]), since the last 5-second line: views of a
/// texture object the host renders to or writes (the queue held them for
/// nothing: a host texture is never uploaded); slots with no texture view
/// or no texture the host can make; slots whose host texture is the host's
/// own (a target, depth or unordered access texture placed in title
/// memory); and of all these, the ones the pass made at once.
pub(crate) static HEAP_TEXTURE_NOTHING: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Of [`HEAP_TEXTURE_REST`]' place 7 (the passes' work before their loops),
/// since the last 5-second line, in nanoseconds: slots made due (room on the
/// card again, memory mapped, unmapped or written, levels waiting); views
/// made again and slots flipped after earlier uploads; the slots due taken
/// from the queue and ordered. (The rest of it: budgets, counts, the card
/// accounting line.)
pub(crate) static HEAP_TEXTURE_BEFORE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `f`'s result, its time added to [`HEAP_TEXTURE_BEFORE`]' place `slot`.
fn before<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    HEAP_TEXTURE_BEFORE[slot].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    out
}

/// Passes since the last 5-second line by kind (the frame's, from
/// [`State::heap_buffers`]; the early one at a frame's first draw; before a
/// bake draw), their loops' nanoseconds by kind, and the passes that stopped
/// at their time and at their bytes.
pub(crate) static HEAP_TEXTURE_PASSES: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static DROPPED: AtomicU64 = AtomicU64::new(0);
/// What [`DROPPED`] was at the last [`take_dropped`].
static DROPPED_TAKEN: AtomicU64 = AtomicU64::new(0);

static TABLE_SLOT_DROPS: AtomicU64 = AtomicU64::new(0);

/// Direct and indirect bind calls dropped because a fresh descriptor table
/// could not obtain its contiguous dynamic slots, since the last report.
pub(crate) fn take_table_slot_drops() -> u64 {
    TABLE_SLOT_DROPS.swap(0, Ordering::Relaxed)
}

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// What a render target or depth view of the host is made from: the host
/// texture, and [`crate::descriptor::RtvRecord::key`].
type TargetKey = (usize, (usize, [u32; 7]));

/// These are the possible plane accesses. Even when the depth test,
/// stencil reference or rasterisation differs, the actual operations
/// remain in the original PSO on separate ordered Execute boundaries.
fn depth_access(state: &D3D12_DEPTH_STENCIL_DESC) -> (u32, u32) {
    let depth = state.DepthEnable.as_bool();
    let stencil = state.StencilEnable.as_bool();
    let selected = u32::from(depth) | u32::from(stencil) << 1;
    let stencil_write = stencil && state.StencilWriteMask != 0 && [state.FrontFace, state.BackFace].iter().any(|face| {
        [face.StencilFailOp, face.StencilDepthFailOp, face.StencilPassOp].iter().any(|&op| op != D3D12_STENCIL_OP_KEEP)
    });
    let writes = u32::from(depth && state.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL)
        | u32::from(stencil_write) << 1;
    (selected, writes)
}

#[derive(PartialEq, Eq)]
enum PacketPipeline {
    Exact(usize),
    Graphics {
        root: crate::root::Reference,
        heaps: [usize; 2],
        mesh: bool,
        depth_state: u32,
        planes: (u32, u32),
    },
}

#[derive(PartialEq, Eq)]
pub(crate) struct PacketTargets {
    pipeline: PacketPipeline,
    depth: usize,
    pub(crate) mapped: bool,
    keys: (Vec<TargetKey>, Option<TargetKey>),
    resources: Vec<usize>,
}

#[derive(Clone)]
struct MappedColourTarget {
    texture: std::sync::Arc<crate::resource::HostTexture>,
    planes: std::sync::Arc<[crate::resource::MappedTexturePlane]>,
    view: crate::texture::MappedSubresources,
}

#[derive(Clone)]
struct BoundTargets {
    keys: (Vec<TargetKey>, Option<TargetKey>),
    colour: Vec<(Option<ID3D12Resource>, Option<D3D12_RENDER_TARGET_VIEW_DESC>)>,
    depth: Option<(ID3D12Resource, Option<D3D12_DEPTH_STENCIL_VIEW_DESC>)>,
    mapped_depth: bool,
    mapped_colour: Vec<MappedColourTarget>,
}

impl BoundTargets {
    fn restore(&self, list: &HostList, host: &crate::host::Host) {
        let handles = self.colour.iter().map(|(texture, desc)| {
            if let Some(texture) = texture {
                list.keep(texture);
            }
            host.rtv(texture.as_ref(), desc.as_ref())
        });
        let mut inline = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); 8];
        let overflow;
        let rtvs = if handles.len() <= inline.len() {
            let len = handles.len();
            for (to, from) in inline.iter_mut().zip(handles) {
                *to = from;
            }
            &inline[..len]
        } else {
            overflow = handles.collect::<Vec<_>>();
            &overflow
        };
        let dsv = self.depth.as_ref().map(|(texture, desc)| {
            list.keep(texture);
            host.dsv(texture, desc.as_ref())
        });
        // SAFETY: an open list and descriptors that still name the original attachments.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
    }
}

type ViewAddresses = Few<((u8, u32), u64), 8>;

/// Resolve each descriptor once per stage. Use the same address for page
/// preparation and both words bound to the shader, including split pairs.
fn snapshot_view_addresses(user_data: &[UserData], mut resolve: impl FnMut(u8, u32) -> u64) -> ViewAddresses {
    let mut addresses = ViewAddresses::default();
    for u in user_data {
        let RootType::Other(kind) = u.root else { continue };
        if !(USER_VIEW_ADDRESS..=USER_VIEW_ADDRESS + 1).contains(&kind) {
            continue;
        }
        let key = (u.slot, u.dword);
        if !addresses.iter().any(|&(found, _)| found == key) {
            addresses.push((key, resolve(u.slot, u.dword)));
        }
    }
    addresses
}

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `XORCIST_ROOT_VIEW_MB` sets a limit again.)
fn root_view(list: &HostList, address: u64, srv: bool) -> Option<u64> {
    root_view_len(list, address, srv).map(|(gpu, _)| gpu)
}

/// [`root_view`], with the bytes asked to be brought up to date (none for a
/// constant buffer copied to scratch).
fn root_view_len(list: &HostList, address: u64, srv: bool) -> Option<(u64, Option<u64>)> {
    if crate::gpu_va::is_mapped_domain(address) {
        let needed = if srv { 1 } else { 256 };
        let (region, offset) = crate::gpu_va::resolve(address, needed)
            .unwrap_or_else(|| crate::host::fail(format_args!("unresolvable root binding for native guest GPU VA {address:#x}")));
        // SAFETY: the retained reservation has a stable native VA.
        let gpu = unsafe { region.buffer().unwrap().GetGPUVirtualAddress() } + offset;
        let bytes = region.size() - offset;
        if !srv && !gpu.is_multiple_of(256) {
            crate::host::fail(format_args!("unaligned root constant buffer for native guest GPU VA {address:#x}"));
        }
        let bytes = if srv { bytes } else { bytes.min(crate::shadow::ROOT_CBV_LEN) };
        list.defer_native_read(crate::gpu_va::GpuRead { target: region, offset, bytes });
        return Some((gpu, Some(bytes)));
    }
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("XORCIST_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    let (shadow, len) = if srv {
        let shadow = crate::shadow::find(address, 1)?;
        let len = shadow.left(address).min(limit);
        (Some(shadow), len)
    } else {
        match crate::shadow::find_root_cbv(address)? {
            crate::shadow::RootCbv::Shadow(shadow) => {
                let len = shadow.left(address).min(crate::shadow::ROOT_CBV_LEN);
                (Some(shadow), len)
            }
            crate::shadow::RootCbv::Scratch(len) => (None, len),
        }
    };
    if let Some(shadow) = shadow {
        let gpu = shadow.gpu(address);
        if srv || gpu % 256 == 0 {
            list.check_stencil_root_read(&shadow, address, len);
            // (A root SRV gives no length: to the window's end, `crate::winreads`' wide.)
            if srv {
                shadow.refresh_wide(list, address, len);
            } else {
                shadow.refresh(list, address, len);
            }
            #[cfg(feature = "diagnostics")]
            crate::book::root(gpu, len);
            return Some((gpu, Some(len)));
        }
    }
    list.check_stencil_section_read(address, len, None);
    if let Some((_, gpu)) = list.place_constant(address as usize, len as usize) {
        return Some((gpu, None));
    }
    list.fill_scratch(address as *const u8, len).map(|gpu| (gpu, None))
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// Names, once per pipeline, why a stage that picks views from the heap by a
/// computed index has every buffer view of the heap made ready for it.
fn note_heap_buffers_for(pipeline: &str, reason: &'static str) {
    static NOTED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    if noted.iter().any(|name| name == pipeline) { return }
    noted.push(pipeline.to_owned());
    tracing::info!(pipeline, reason, "a stage that picks views by a computed index has the whole heap made ready");
}

/// Sets root argument `slot`: whether that changed it.
fn set(roots: &mut Vec<Root>, slot: u32, root: Root) -> bool {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    let changed = roots[slot] != root;
    roots[slot] = root;
    changed
}

/// [`State::rebinds`]'s counts: of root constants, of the rest.
const CONSTANTS: usize = 0;
const OTHERS: usize = 1;

static BINDLESS_ACCEPTED: AtomicU64 = AtomicU64::new(0);
static BINDLESS_FALLBACK: AtomicU64 = AtomicU64::new(0);
static BINDLESS_UAVS: AtomicU64 = AtomicU64::new(0);
static BINDLESS_UAV_BYTES: AtomicU64 = AtomicU64::new(0);
static HEAP_SWEEPS: AtomicU64 = AtomicU64::new(0);
static HEAP_SWEEPS_COMPLETED: AtomicU64 = AtomicU64::new(0);
static HEAP_SWEEP_COPIES: AtomicU64 = AtomicU64::new(0);
static HEAP_SWEEP_BYTES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn bindless_counts() -> [u64; 8] {
    [BINDLESS_ACCEPTED.load(Ordering::Relaxed), BINDLESS_FALLBACK.load(Ordering::Relaxed),
        BINDLESS_UAVS.load(Ordering::Relaxed), BINDLESS_UAV_BYTES.load(Ordering::Relaxed),
        HEAP_SWEEPS.load(Ordering::Relaxed), HEAP_SWEEPS_COMPLETED.load(Ordering::Relaxed), HEAP_SWEEP_COPIES.load(Ordering::Relaxed),
        HEAP_SWEEP_BYTES.load(Ordering::Relaxed)]
}

/// The pass over the buffer views of `heap` that shaders pick by index
/// ([`State::heap_buffers`]): their host slots are made, and the host copies
/// they show are to be refreshed.
fn heap_buffer_pass(heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap, frame: u64) -> Vec<crate::host::aside::Refresh> {
    let _allocation_source = crate::shadow::burst::operation("heap_buffer_pass");
    let serial = crate::host::serial_heap_preparation();
    crate::host::reclaim_before_heap_pass(frame);
    HEAP_SWEEPS.fetch_add(1, Ordering::Relaxed);
    let started = std::time::Instant::now();
    // Per host heap: the host copy and range each slot's buffer view
    // reads, kept from pass to pass. Only the slots written since the
    // last pass are looked at again (83,000 slots a pass otherwise, 0.1 s
    // at best); all of them every 16 passes, because a view of a
    // released resource goes stale without a write, and a slot written
    // before its memory had a host copy is only made then.
    let mut kept = host.buffer_sweep.lock().unwrap_or_else(|e| e.into_inner());
    let BufferSweep { passes, ranges, unwatched, last_spans } = &mut *kept;
    let changed = host.buffer_changes();
    let all = *passes == 0 || (*passes % HEAP_ROUND == 0 && !heap_spread());
    let mut slots = if all {
        ranges.clear();
        host.buffer_slots()
    } else if heap_spread() {
        // The written ones, and this pass's part of the others.
        let (part, parts) = ((*passes % HEAP_ROUND) as u32, HEAP_ROUND as u32);
        ranges.forget_part(part, parts);
        let mut slots = host.buffer_slots_of(part, parts);
        slots.extend(changed);
        slots
    } else {
        changed
    };
    *passes += 1;
    #[cfg(feature = "diagnostics")]
    if crate::shadow::grow() {
        HEAP_LOOKS[1].fetch_add(1, Ordering::Relaxed);
    }
    // Slots kept on a window a longer one took the place of are looked at
    // now, not at their turn in the round (up to HEAP_ROUND passes later):
    // `look` makes them again on the longer one (`crate::shadow::grow`).
    // Meanwhile what shaders write through the one is not in the other
    // before the copy back and a refresh, a frame late.
    if !all && crate::shadow::grow() && crate::shadow::any_taken_over() {
        slots.extend(ranges.slots_where(|copy| copy.is_taken_over()));
        slots.sort_unstable();
        slots.dedup();
    }
    // Whether the device was there before the pass: a view that removes
    // it is named below.
    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
    let mut unordered = Vec::new();
    /// The title's heap, for the threads that look.
    struct Shared<'a>(&'a crate::descriptor::Heap);
    // SAFETY: a heap is free-threaded (its methods are called by any thread of
    // the title's), and it lives until all of them have looked.
    unsafe impl Sync for Shared<'_> {}
    impl Shared<'_> {
        fn handle(&self, index: u32) -> Option<u64> {
            self.0.handle(index)
        }
    }
    let heap = Shared(heap);
    if serial && all {
        // Plan from guest metadata before making host descriptors. A view
        // may be rewritten while we sort. The mirror below reads its live
        // record again, so this order never excludes a candidate.
        use std::cmp::Reverse;
        slots.sort_by_cached_key(|&index| {
            let span = heap.handle(index).and_then(crate::descriptor::view).and_then(|view| {
                crate::descriptor::host::buffer_extent(&view)
                    .or_else(|| crate::descriptor::host::buffer_range(&view))
                    .and_then(|(address, bytes)| crate::shadow::finite_heap_span(address, bytes))
            });
            let (start, bytes) = span.unwrap_or((u64::MAX, 0));
            (start / crate::pagebuf::TILE, Reverse(bytes), start)
        });
    }
    // What a slot of the title's shows: its copy and range, and whether it is
    // an unordered view.
    let look = |batch: &mut crate::descriptor::host::QueueFlusher<'_>, index: u32| {
        #[cfg(feature = "diagnostics")]
        if crate::shadow::grow() {
            HEAP_LOOKS[0].fetch_add(1, Ordering::Relaxed);
        }
        // A draw's table's: the draw brings what it reads up to date.
        if host.copied_tabled(index, frame) {
            return None;
        }
        let mut view = batch.mirror_for_pass(index, heap.handle(index)?)?;
        // A slot made on a window a longer one took the place of is made
        // again on the longer one (`crate::shadow::grow`).
        if host.shows_taken_over(index) {
            host.make_again(index);
            view = batch.mirror_for_pass(index, heap.handle(index)?)?;
            crate::shadow::GROWN[1].fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            if host.shown(index).is_none() {
                HEAP_MADE_AGAIN_NULL.fetch_add(1, Ordering::Relaxed);
            }
        }
        // The copy the slot shows (`buffer_copy`), not the one the
        // view's range alone would find.
        let (mut shadow, mut address, mut len) = crate::descriptor::host::buffer_copy(&view)?;
        #[cfg(feature = "diagnostics")]
        if host.shows(index, &shadow.buffer) == Some(false) {
            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
            if crate::shadow::grow() {
                if let Some(shown) = host.shown(index) {
                    let why = crate::shadow::copy_kind(&shown) * 5 + crate::shadow::copy_kind(&shadow.buffer);
                    HEAP_ELSEWHERE_WHY[why].fetch_add(1, Ordering::Relaxed);
                }
                if crate::descriptor::host::view_outside_buffer(&view) {
                    HEAP_ELSEWHERE_OUTSIDE.fetch_add(1, Ordering::Relaxed);
                }
                HEAP_ELSEWHERE_SLOTS.lock().unwrap_or_else(|e| e.into_inner()).insert(index);
            }
        }
        // With growing windows the slot may show another copy than the one
        // brought up to date for it: a takeover between the look above and
        // here, a view's own bytes whose window moved (`view_home` counts
        // from the window's start), a title buffer made or let go since the
        // slot was. Made again once, on what is found now; what it showed is
        // retired by `keep`.
        if crate::shadow::grow() && host.shows(index, &shadow.buffer) == Some(false) {
            host.make_again(index);
            view = host.mirror(index, heap.handle(index)?, true)?;
            (shadow, address, len) = crate::descriptor::host::buffer_copy(&view)?;
            #[cfg(feature = "diagnostics")]
            if host.shows(index, &shadow.buffer) == Some(false) {
                HEAP_VIEWS_STILL_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
            }
        }
        let written = crate::picked::on() && view_kind(&view) == Some(ResourceType::Uav);
        Some(((shadow, address, address + len), written))
    };
    let mut keep_range = |(index, shows): (u32, Option<(crate::host::aside::Refresh, bool)>)| {
        let range = shows.map(|(range, written)| {
            if written {
                unordered.push(range.clone());
            }
            range
        });
        ranges.set(index, range);
    };
    // At low headroom, replace each retained range as soon as its slot is
    // ready. All slots still coexist on the heap for the same dispatch.
    const AT_A_TIME: usize = 256;
    if serial {
        for part in slots.chunks(AT_A_TIME) {
            let mut batch = crate::descriptor::host::QueueFlusher::new(host);
            for &index in part {
                keep_range((index, look(&mut batch, index)));
            }
        }
    } else {
        let parts: Vec<&[u32]> = slots.chunks(AT_A_TIME).collect();
        let found: Vec<std::sync::OnceLock<Vec<_>>> = parts.iter().map(|_| Default::default()).collect();
        crate::land::each_view(false, parts.len(), &|n| {
            let _allocation_source = crate::shadow::burst::operation("heap_buffer_pass");
            let mut batch = crate::descriptor::host::QueueFlusher::new(host);
            let looked = parts[n].iter().map(|&index| (index, look(&mut batch, index))).collect();
            let _ = found[n].set(looked);
        });
        found.into_iter().filter_map(std::sync::OnceLock::into_inner).flatten().for_each(keep_range);
    }
    if alive
        && let Some(why) = crate::descriptor::host::device_removed()
        && !GONE.swap(true, Ordering::Relaxed)
    {
        tracing::error!(why, "the host device went while buffer views of the heap were made");
        crate::host::log_removal_context();
    }
    if crate::picked::on() {
        crate::picked::shown(unordered, all);
    }
    #[cfg(feature = "diagnostics")]
    let looked = std::time::Instant::now();
    // Per host copy, the span its picked views cover.
    let mut spans: crate::host::ByCopy<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> =
        std::collections::HashMap::with_capacity_and_hasher(*last_spans, Default::default());
    let mut paged_ranges: crate::host::ByCopy<Vec<(u64, u64)>> = Default::default();
    let mut views = 0u32;
    let measured = crate::winreads::on();
    for (shadow, from, to) in ranges.ranges() {
        views += 1;
        // Each view shaders may pick (whether one does is not known): `crate::winreads`' wide.
        if measured {
            crate::winreads::read(shadow, *from, to - from, crate::winreads::Kind::Wide);
        }
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let span = spans.entry(key).or_insert_with(|| {
            crate::shadow::heap_used(shadow);
            (shadow.clone(), *from, *to)
        });
        span.1 = span.1.min(*from);
        span.2 = span.2.max(*to);
        if shadow.paged() {
            paged_ranges.entry(key).or_default().push((*from, *to));
        }
    }
    let copies = spans.len();
    *last_spans = copies;
    HEAP_SWEEP_COPIES.fetch_add(copies as u64, Ordering::Relaxed);
    // Memory that is not write-watched is copied whole by every refresh.
    // It was once refreshed only every 120 frames (unmapped pages read
    // one by one cost 14 GB a frame in run 11, before they were
    // remembered): streamed geometry then drew from stale buffers, and
    // the garbage ended runs (the card stopped answering 14-90 frames
    // into the opening cutscene; with every frame it ran on). The pass
    // costs some 30 ms a frame this way.
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("XORCIST_UNWATCHED_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
    });
    let mut found = Vec::with_capacity(spans.len());
    let mut next_unwatched = std::collections::HashMap::with_capacity(unwatched.len());
    for (key, (shadow, from, to)) in spans {
        if let Some(mut ranges) = paged_ranges.remove(&key) {
            // Preserve gaps between live views. Sending their convex hull
            // would physically populate pages no descriptor can observe.
            ranges.sort_unstable();
            let mut merged: Option<(u64, u64)> = None;
            for (lo, hi) in ranges {
                let hi = hi.min(lo + shadow.left(lo));
                if let Some((_, end)) = &mut merged
                    && lo <= *end
                {
                    *end = (*end).max(hi);
                } else if let Some((start, end)) = merged.replace((lo, hi)) {
                    found.push((shadow.clone(), start, end));
                }
            }
            if let Some((start, end)) = merged {
                found.push((shadow, start, end));
            }
            continue;
        }
        if every > 1 && shadow.unwatched() {
            let id = shadow.id();
            if let Some(&(last, low, high)) = unwatched.get(&id)
                && frame >= last && frame - last < every && low <= from && to <= high
            {
                next_unwatched.insert(id, (last, low, high));
                continue;
            }
            next_unwatched.insert(id, (frame, from, to));
        }
        let end = to.min(from + shadow.left(from));
        found.push((shadow, from, end));
    }
    *unwatched = next_unwatched;
    let bytes: u64 = found.iter().map(|(_, from, to)| to - from).sum();
    HEAP_SWEEP_BYTES.fetch_add(bytes, Ordering::Relaxed);
    drop(kept);
    #[cfg(feature = "diagnostics")]
    let refreshed = std::time::Instant::now();
    crate::watch::look_at_holes();
    #[cfg(feature = "diagnostics")]
    for (sum, time) in HEAP_SPLIT.iter().zip([looked - started, refreshed - looked]) {
        sum.fetch_add(time.as_nanos() as u64, Ordering::Relaxed);
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    // The first pass and every growth of the set by half.
    let seen = LOGGED.load(Ordering::Relaxed);
    if u64::from(views) > seen + seen / 2 {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        tracing::info!(
            slots = slots.len(),
            views,
            copies,
            mb = bytes >> 20,
            ms = started.elapsed().as_millis(),
            "buffer views of the heap made ready for shaders that pick them by index"
        );
    }
    HEAP_SWEEPS_COMPLETED.fetch_add(1, Ordering::Relaxed);
    found
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        for (heap, id, first, n) in self.dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, id, first, n, true);
        }
        for (heap, id, first) in self.shared.drain(..) {
            SharedTables::let_go(heap, id, first, true, false);
        }
        self.pipeline = pipeline as usize;
        self.shading_rate = None;
        self.heaps = [0; 2];
        self.graphics.clear();
        self.compute.clear();
        self.guest_root_signatures = Default::default();
        self.guest_tables = Default::default();
        self.guest_compute_root = None;
        self.late_view_slots.clear();
        self.vertex = Default::default();
        self.index = IndexView::default();
        self.targets.clear();
        self.depth = 0;
        self.depth_state = 0;
        self.targets_synced = false;
        self.last_depth_state = 0;
        self.topology = 0;
        self.topology_set = false;
        self.host_targets = None;
        self.target_bounds = None;
        self.viewports.clear();
        self.scissors.clear();
        self.host_scissors.clear();
        self.blend = None;
        self.stencil = None;
        self.depth_bounds = None;
        self.window = None;
        self.batch = None;
        #[cfg(feature = "diagnostics")]
        self.user.clear();
        self.ambient_tables.clear();
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        self.fresh_tables.trim();
        self.root_srv_slots.trim();
        self.root_uav_slots.clear();
        self.root_views.trim();
        self.root_tails.clear();
        self.tables_gone = false;
        self.recording = 0;
        self.rebinds = [0; 2];
    }

    /// Clears guest and cached host bindings within a recording, retaining
    /// resources and descriptor-table allocations needed by previously
    /// recorded commands.
    pub(crate) fn clear_state(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
        self.sample_mask = None;
        self.shading_rate = None;
        self.heaps = [0; 2];
        self.graphics.clear();
        self.compute.clear();
        self.guest_root_signatures = Default::default();
        self.guest_tables = Default::default();
        self.guest_compute_root = None;
        self.late_view_slots.clear();
        self.vertex = Default::default();
        self.index = IndexView::default();
        self.targets.clear();
        self.depth = 0;
        self.depth_state = 0;
        self.targets_synced = false;
        self.last_depth_state = 0;
        self.topology = 0;
        self.topology_set = false;
        self.host_targets = None;
        self.target_bounds = None;
        self.viewports.clear();
        self.scissors.clear();
        self.host_scissors.clear();
        self.blend = None;
        self.stencil = None;
        self.depth_bounds = None;
        self.window = None;
        self.batch = None;
        #[cfg(feature = "diagnostics")]
        self.user.clear();
        self.ambient_tables.clear();
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    /// `OMSetSampleMaskX(mask)`: the mask later draws are made under
    /// ([`State::pixel_mask`]).
    pub(crate) fn set_shading_rate(&mut self, rate: u32) {
        self.shading_rate = Some(rate);
    }

    pub(crate) fn set_sample_mask(&mut self, mask: u64) {
        self.sample_mask = (mask != u64::MAX).then_some(mask);
    }

    /// The pixels of each 2x2 quad the sample mask keeps, as the masked
    /// pixel shaders read them (`xorcist_shader::emit::USER_PIXEL_MASK`):
    /// bit `i` is sample 0 of pixel `i` (16 mask bits a pixel). `None` when
    /// it keeps all four.
    fn pixel_mask(&self) -> Option<u32> {
        let mask = self.sample_mask?;
        let pixels = (0..4).fold(0, |m, i| m | (((mask >> (16 * i)) & 1) as u32) << i);
        (pixels != 0xf).then_some(pixels)
    }

    /// The rest pipeline was bound on `list` since this state last bound
    /// (`crate::mesh_rest`): what it replaced is set again by the next bind.
    fn rested(&mut self, list: &HostList) {
        let rests = list.rests();
        if self.host_rests == rests {
            return;
        }
        self.host_rests = rests;
        self.host_pipeline = 0;
        self.host_roots[0] = 0;
        if crate::mesh_rest::mode() == crate::mesh_rest::Mode::Draw && self.topology_set {
            self.set_topology(list, self.topology);
        }
    }

    // The detiler binds a compute signature and replaces the shared PSO.
    // Descriptor heaps and graphics root arguments are untouched.
    fn mapped_detiles_replaced_pipeline(&mut self, list: &HostList) -> bool {
        let count = list.mapped_detiles();
        if count == self.mapped_detiles_seen {
            return false;
        }
        self.mapped_detiles_seen = count;
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        true
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.rebound(OTHERS, self.pipeline != pipeline as usize);
        self.pipeline = pipeline as usize;
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let was = std::mem::take(&mut self.heaps);
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
        self.rebound(OTHERS, was != self.heaps);
    }

    /// The title changed (`changed`) what the next draw or dispatch binds:
    /// root constants ([`CONSTANTS`]) or the rest ([`OTHERS`]).
    fn rebound(&mut self, what: usize, changed: bool) {
        self.rebinds[what] += u64::from(changed);
    }

    /// The times the title changed what the next draw or dispatch binds:
    /// root constants, and the rest (pipeline, heaps, tables, root views,
    /// vertex and index buffers). Setting what is set changes nothing
    /// ([`crate::indirect::merge`]).
    pub(crate) fn rebinds(&self) -> [u64; 2] {
        self.rebinds
    }

    #[cfg(test)]
    pub(crate) fn host_roots(&self) -> [usize; 2] {
        self.host_roots
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_root_signature(&mut self, compute: bool, root: This) {
        let stage = usize::from(compute);
        let unchanged = match &self.guest_root_signatures[stage] {
            Some(current) => current.is_same_object(root),
            None => root.is_null(),
        };
        if unchanged {
            return;
        }
        // A change of guest signature invalidates this pipeline's arguments.
        // Keep the object itself so a reused address cannot be mistaken for it.
        self.guest_root_signatures[stage] = crate::root::Reference::new(root);
        self.roots(compute).clear();
        self.rebound(CONSTANTS, true);
        self.rebound(OTHERS, true);
        self.guest_tables[stage] = crate::root::descriptor_tables(root);
        if compute {
            self.guest_compute_root = crate::root::indirect_root(root, &[], &[]);
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        let changed = set(self.roots(compute), slot, Root::Table(handle));
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        let changed = set(self.roots(compute), slot, Root::View(address));
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        let mut changed = false;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            changed = set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
                changed = true;
            }
            changed |= c[offset as usize..end] != *values;
            c[offset as usize..end].copy_from_slice(values);
        }
        self.rebound(CONSTANTS, changed);
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        let mut changed = false;
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                changed |= *slot != *v;
                *slot = *v;
            }
        }
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        let mut changed = false;
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            changed |= *slot != VertexView::default();
            *slot = VertexView::default();
        }
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        let index = view.copied().unwrap_or_default();
        self.rebound(OTHERS, self.index != index);
        self.index = index;
    }

    /// Render targets and depth, set on the host list at once, unless it has
    /// the same ones already: the title sets the same targets again and
    /// again, each time a host view per target and a call of the driver
    /// (25,662 times in a frame of another fork). `XORCIST_BIND_CACHE=0`
    /// sets them every time.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let Some(host) = crate::host::host() else {
            return;
        };
        self.targets_synced = false;
        self.last_depth_state = 0;
        self.targets.clear();
        let mut views = Few::<_, 8>::default();
        let mut keys = Few::<_, 8>::default();
        let mut mapped_colour = Vec::new();
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    views.push((None, Some(desc)));
                    keys.push((0, record.key()));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            let desc = record.desc();
            if let Some(planes) = crate::resource::mapped_texture_planes(record.resource) {
                let host_copy = crate::resource::host_copy(record.resource)
                    .unwrap_or_else(|| crate::host::fail(format_args!("mapped colour attachment has no native texture")));
                // SAFETY: the attachment remains live through its descriptor and recording.
                let layout = unsafe { texture.GetDesc() };
                let view = crate::host::depth_twin::mapped_rtv_subresources(desc.as_ref(), &layout)
                    .filter(|_| planes.len() == 1 && layout.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET))
                    .unwrap_or_else(|| crate::host::fail(format_args!("mapped colour attachment requires a supported RTV view")));
                mapped_colour.push(MappedColourTarget { texture: host_copy, planes: planes.clone(), view });
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            views.push((Some(texture), desc));
            keys.push((texture.as_raw() as usize, record.key()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            #[cfg(feature = "diagnostics")]
            crate::resource::trace_depth_view(record.resource, depth, "bound DSV");
            let texture = crate::resource::host_resource(record.resource)?;
            let desc = record.depth_desc();
            self.depth = record.resource as usize;
            self.depth_state = depth_state(texture, desc.as_ref());
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some((texture, record.key(), desc))
        });
        let depth_key = dsv.as_ref().map(|&(texture, key, _)| (texture.as_raw() as usize, key));
        static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *CACHE.get_or_init(|| std::env::var("XORCIST_BIND_CACHE").map_or(true, |v| v != "0"))
            && self.host_targets.as_ref().is_some_and(|bound| {
                bound.keys.0.as_slice() == &*keys && bound.keys.1 == depth_key
            })
        {
            return;
        }
        let mut bounds: Option<(i32, i32)> = None;
        let mut fold_bounds = |(w, h): (i32, i32)| {
            bounds = Some(match bounds {
                Some((bw, bh)) => (bw.min(w), bh.min(h)),
                None => (w, h),
            });
        };
        for &(texture, ref desc) in views.iter() {
            if let Some(t) = texture
                && let Some(b) = rtv_bounds(t, desc.as_ref())
            {
                fold_bounds(b);
            }
        }
        if let Some((texture, _, desc)) = &dsv {
            fold_bounds(dsv_bounds(texture, desc.as_ref()));
        }
        let bounds_changed = self.target_bounds != bounds;
        self.target_bounds = bounds;
        let bound = BoundTargets {
            keys: (keys.to_vec(), depth_key),
            colour: views.iter().map(|&(texture, desc)| (texture.cloned(), desc)).collect(),
            depth: dsv.map(|(texture, _, desc)| (texture.clone(), desc)),
            mapped_depth: crate::resource::mapped_texture(self.depth as This).is_some(),
            mapped_colour,
        };
        bound.restore(list, host);
        self.host_targets = Some(bound);
        if bounds_changed {
            self.sync_scissors(list, false);
        }
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        #[cfg(feature = "diagnostics")]
        if let Some(v) = viewports.first() {
            crate::host::spans::viewport(v.Width as u32, v.Height as u32);
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if rects.is_empty() {
            self.host_scissors.clear();
            crate::draw::scissors(list, rects);
            return;
        }
        self.sync_scissors(list, true);
    }

    /// Sends `self.scissors` to `list`, clamped to `self.target_bounds` when a
    /// render target or depth buffer is bound so viewport/scissor render area
    /// never exceeds the bound target (`D3D12_MESSAGE_ID_DRAW_POTENTIALLY_OUTSIDE_OF_VALID_RENDER_AREA`).
    fn sync_scissors(&mut self, list: &HostList, force: bool) {
        if self.scissors.is_empty() {
            return;
        }
        let full = RECT {
            left: 0,
            top: 0,
            right: 16384,
            bottom: 16384,
        };
        let mut clamped: Few<RECT, 16> = Few::default();
        for &r in &self.scissors {
            let base = if scissor_test() { full } else { r };
            clamped.push(clamp_scissor(base, self.target_bounds));
        }
        if force || self.host_scissors.as_slice() != &*clamped {
            self.host_scissors.clear();
            self.host_scissors.extend_from_slice(&clamped);
            crate::draw::scissors(list, &clamped);
        }
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        self.blend = factor.copied();
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: Option<&HostList>, reference: u32) {
        self.stencil = Some(reference);
        if let Some(list) = list {
            crate::draw::stencil_ref(list, reference);
        }
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some([min, max]);
        crate::draw::depth_bounds(list, min, max);
    }

    /// Restore guest bindings after a list cut or an internal depth pass.
    /// The next draw or dispatch sets its pipeline, heaps and root arguments.
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.targets_synced = false;
        self.last_depth_state = 0;
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        self.host_scissors.clear();
        if let (Some(targets), Some(host)) = (&self.host_targets, crate::host::host()) {
            targets.restore(list, host);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() && self.host_scissors.is_empty() {
            self.sync_scissors(list, true);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
        if let Some(rate) = self.shading_rate {
            crate::list::apply_shading_rate(list, rate);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`xorcist_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use xorcist_shader::emit::{USER_MEMORY_BASE, USER_ROOT_ADDRESS, USER_VIEW_BIAS};
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind == xorcist_shader::emit::USER_PIXEL_MASK {
            return self.pixel_mask().unwrap_or(0xf);
        }
        // All of every group, unless the dispatch says otherwise.
        if kind == xorcist_shader::emit::USER_DISPATCH_THREADS_X {
            return 0;
        }
        if kind == USER_ROOT_ADDRESS || kind == USER_ROOT_ADDRESS + 1 {
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) if kind == USER_ROOT_ADDRESS => address as u32,
                Some(&Root::View(address)) => (address >> 32) as u32,
                _ => 0,
            };
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => crate::shadow::find(address, 1).map_or(0, |s| {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    ((s.gpu(address) - base) & 15) as u32
                }),
                _ => 0,
            };
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        let address = self.view_address_for_shader(compute, slot, dword);
        (address >> (32 * (kind - USER_VIEW_ADDRESS))) as u32
    }

    fn view_address_for_shader(&self, compute: bool, slot: u8, dword: u32) -> u64 {
        let address = self.view_address(compute, slot, dword);
        if address == 0 {
            // The first few say what lies there instead.
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                let view = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
                    _ => None,
                };
                tracing::warn!(slot, dword, ?view, "a shader takes the address of a buffer view that is not there: it reads 0");
            }
        }
        address
    }

    /// The title address the view at dword `dword` of the table in root
    /// slot `slot` starts at, 0 without one.
    fn view_address(&self, compute: bool, slot: u8, dword: u32) -> u64 {
        match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| crate::descriptor::host::view_address(&view))
                .unwrap_or(0),
            _ => 0,
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages made ready of the root views the list has set and of
    /// the views whose addresses it takes (`t`: the ray-tracing structures
    /// it walks).
    fn memory_ready(
        &self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        compute: bool,
        use_: crate::memory::Use,
        view_addresses: &ViewAddresses,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        // (What it may write: its root views of unordered access.)
        let written: Vec<u64> = t
            .used
            .iter()
            .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Descriptor)
            .filter_map(|u| match self.roots_ref(compute).get(usize::from(u.slot)) {
                Some(&Root::View(address)) => Some(address),
                _ => None,
            })
            .collect();
        for root in self.roots_ref(compute) {
            match root {
                // (Of a program that only walks structures, the structures'
                // views below: its root views are constants and tables.)
                Root::View(address) if use_ != crate::memory::Use::Reads => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        addresses.extend(view_addresses.iter().map(|&(_, address)| address));
        crate::memory::ready(list, heap, &addresses, &written, &constants, use_, t.threads)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// The draw that makes a mirror view's material mask reads the view's
    /// colour: the 2D texture of 8 bits a channel among its tables' views.
    fn mirror_colour(&self, p: &HostPipeline) {
        for stage in &p.stages {
            let t = stage.translated();
            for u in t.used.iter().filter(|u| u.kind == ResourceType::Srv && u.root == RootType::Table) {
                let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                    continue;
                };
                let Some(view) = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) else {
                    continue;
                };
                let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
                let View::Shader(resource, _) = view else {
                    continue;
                };
                let Some(texture) = crate::resource::host_resource(resource as This) else {
                    continue;
                };
                // SAFETY: a live resource.
                let d = unsafe { texture.GetDesc() };
                if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && matches!(d.Format.0, 27..=29) {
                    crate::mirror::note_colour(resource);
                    return;
                }
            }
        }
    }

    /// Before the sky is drawn into a mirror view's lit image (this draw's
    /// first target): the light around, added there within the draw's
    /// scissor. True if the pass was recorded (it leaves its own state on
    /// the host list).
    fn mirror_light(&self, list: &HostList) -> bool {
        const RENDER_TARGET: u32 = 0x4;
        let (Some(&lit), Some(colour)) = (self.targets.first(), crate::mirror::colour()) else {
            return false;
        };
        if crate::mirror::level() == 0.0 || colour == lit {
            return false;
        }
        let rect = match (self.scissors.first(), self.viewports.first()) {
            (Some(rect), _) => *rect,
            (None, Some(v)) => RECT {
                left: v.TopLeftX as i32,
                top: v.TopLeftY as i32,
                right: (v.TopLeftX + v.Width) as i32,
                bottom: (v.TopLeftY + v.Height) as i32,
            },
            (None, None) => return false,
        };
        // The view's colour is read here, after the title's lighting, where
        // the title does not read it: mode 2 reads it only if this list
        // shows it still holds its tiles (the mask's draw or the lighting
        // used it in this list, nothing on its pages since), else the
        // light is held back for the frame (counted).
        if !list.layer_may_read(colour as This, crate::alias_rt::Site::MirrorLight) {
            return false;
        }
        // (The layer's own pass, `crate::alias_rt::Via::Layer`.)
        crate::alias_rt::layer(crate::alias_rt::Site::MirrorLight, || {
            crate::list::ensure_state(list, lit as This, RENDER_TARGET);
            // Both shader read states (0xC0), not pixel-only (0x80): graphics
            // root descriptor tables are DATA_STATIC_WHILE_SET_AT_EXECUTE across
            // all stages, so leaving `colour` in 0x80 tripped D3D12 debug layer
            // message 538 on later draws that bound it.
            crate::list::ensure_state(list, colour as This, SHADER_RESOURCE);
        });
        crate::mirror::light(list, lit as This, colour as This, rect)
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        self.prepare_with_pipeline(list, indexed, mesh, None)
    }

    pub(crate) fn prepare_conditional_depth(&self, list: &HostList)
        -> Option<std::sync::Arc<crate::conditional_depth::Snapshot>>
    {
        use crate::conditional_depth::{Inputs, Snapshot};
        use xorcist_shader::conditional_srv::TableEntry;

        if self.pixel_mask().is_some_and(|_| sample_mask_on()) {
            return None;
        }
        let pipeline = crate::pipeline::host_pipeline(self.pipeline as This)?;
        let pixel = pipeline.stages.iter().find(|stage| stage.shader.stage == "pixel")?;
        let groups = &pixel.translated().tables.groups;
        for group in groups.iter().filter(|group| group.has_cbv && group.entries.len() == 3 && group.indexed.is_empty()) {
            let Some(&Root::Table(table)) = self.roots_ref(false).get(usize::from(group.slot)) else { continue };
            let view = |entry: TableEntry| {
                (entry.slot == group.slot && entry.byte_offset.is_multiple_of(32))
                    .then(|| crate::descriptor::view(table + u64::from(entry.byte_offset))).flatten()
            };
            for entry in group.entries.iter().filter(|entry| entry.kind == ResourceType::Srv) {
                let blocked = TableEntry { slot: entry.slot, byte_offset: entry.table_offset_dwords * 4 };
                let Some(View::Shader(depth, Some(depth_words))) = view(blocked) else { continue };
                if !crate::resource::mapped_htile(depth as This) || depth == self.depth {
                    continue;
                }
                if crate::resource::full_depth_stencil_clear_profile(depth as This)
                    && list.prepare_physical_depth_srv(depth as This, &depth_words)
                {
                    continue;
                }
                let guard = pixel.shader.conditional_depth_guard(blocked)?;
                if !group.entries.iter().any(|e| e.kind == ResourceType::Srv && e.table_offset_dwords * 4 == guard.texture.byte_offset)
                    || !group.entries.iter().any(|e| e.kind == ResourceType::Cbv && e.table_offset_dwords * 4 == guard.constant.byte_offset)
                    || pipeline.stages.iter().filter(|stage| !std::ptr::eq(*stage, pixel)).any(|stage| {
                        stage.translated().tables.groups.iter().any(|g| g.slot == group.slot && (!g.indexed.is_empty()
                            || g.entries.iter().any(|e| [blocked, guard.texture, guard.constant]
                                .iter().any(|entry| e.table_offset_dwords * 4 == entry.byte_offset))))
                    })
                {
                    return None;
                }
                let id_view = view(guard.texture)?;
                let View::Shader(texture, Some(texture_words)) = &id_view else { return None };
                let cb_view = view(guard.constant)?;
                let View::Constant(constant, constant_size) = cb_view else { return None };
                let texture = *texture as This;
                if self.targets.contains(&(texture as usize)) || texture as usize == self.depth
                    || crate::resource::mapped_htile(texture) || !crate::queue::cuts()
                {
                    return None;
                }
                let heap = self.heap_of(table)?;
                let depth_view = View::Shader(depth, Some(depth_words));
                for (entry, view) in [(blocked, &depth_view), (guard.texture, &id_view), (guard.constant, &cb_view)] {
                    let handle = table + u64::from(entry.byte_offset);
                    let record = crate::descriptor::TableRecord::retain(heap, handle, view)
                        .unwrap_or_else(|| crate::host::fail(format_args!("conditional SRV descriptor changed at {handle:#x}")));
                    list.defer_native_descriptor(record);
                }
                list.flush_indirect();
                readable(list, ResourceType::Srv, &id_view);
                let snapshot = Snapshot::record(list, Inputs {
                    guard, blocked, table, texture,
                    texture_view: crate::descriptor::host::srv_desc(texture_words),
                    constant, constant_size, depth: depth as This,
                    depth_view: crate::descriptor::host::srv_desc(&depth_words),
                    plan: std::ptr::from_ref(&pixel.translated().tables) as usize,
                }).unwrap_or_else(|| crate::host::fail(format_args!(
                    "could not capture conditional depth SRV inputs at table {table:#x}, ID view={texture_words:?}, constant={constant:#x}+{constant_size:#x}")));
                return Some(snapshot);
            }
        }
        None
    }

    pub(crate) fn with_conditional_depth(&mut self, list: &HostList,
        snapshot: Option<std::sync::Arc<crate::conditional_depth::Snapshot>>, draw: impl FnOnce(&mut Self))
    {
        self.conditional_depth = snapshot.clone();
        self.conditional_draw_recorded = false;
        draw(self);
        self.conditional_depth = None;
        if let Some(snapshot) = snapshot {
            if !self.conditional_draw_recorded {
                crate::host::fail(format_args!("conditional depth SRV suffix has no original draw"));
            }
            list.flush_indirect();
            snapshot.finish_draw(list);
        }
    }

    fn prepare_with_pipeline(&mut self, list: &HostList, indexed: bool, mesh: bool, probe: Option<&HostPipeline>) -> bool {
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        // Under a sample mask, use the pipeline whose pixel shader discards
        // the masked pixels. The frame-budget mode can use the plain one
        // until that pipeline is ready.
        // (`XORCIST_SAMPLE_MASK=0`: the plain one always, as before #1407.)
        let recorded_mask = self.bindless_proof.as_ref().and(self.checkpoint_pixel_masked);
        let masked = (recorded_mask != Some(false) && self.pixel_mask().is_some() && sample_mask_on())
            .then(|| crate::pipeline::host_pipeline_masked(self.pipeline as This)).flatten();
        if recorded_mask == Some(true) && masked.is_none() { return false }
        let Some(p) = probe.or(masked).or_else(|| crate::pipeline::host_pipeline(self.pipeline as This)) else {
            return false;
        };
        if self.bindless_checkpoint {
            self.bindless_checkpoint = self.checkpoint_pipeline(p, mesh);
            self.checkpoint_pixel_masked = self.bindless_checkpoint.then_some(probe.is_none() && masked.is_some());
        }
        // The tracking of what the host list already has (`host_roots` and the
        // rest) is valid for one recording of one host list: another list, or
        // the same list after a reset began a new recording, has none of it
        // bound, so the tracking is cleared when either changed. Without
        // this, a pipeline whose root signature the previous recording bound
        // skipped `Set*RootSignature` on the new recording, whose draws the
        // driver refused at `Close` (0x80070057).
        let list_now = (std::ptr::from_ref(list) as usize, list.epoch());
        if self.host_list != list_now {
            self.host_list = list_now;
            self.host_pipeline = 0;
            self.host_roots = [0; 2];
            self.host_heaps = [0; 2];
            self.host_heaps_set = false;
        }
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        // A mirror's view (`crate::mirror`): the draw that makes its material
        // mask names the image of its surfaces' colour; right before the sky
        // is drawn into its lit image the light around is added there (the
        // view's own lighting has the sun's alone without the title's rays).
        if let Some(part) = p.stages.iter().find_map(|s| s.shader.mirror) {
            match part {
                crate::mirror::Part::Mask => self.mirror_colour(p),
                crate::mirror::Part::Sky => {
                    if self.mirror_light(list) {
                        self.replay(list);
                    }
                }
            }
        }
        let mapped_colour = self.host_targets.as_ref().is_some_and(|targets| !targets.mapped_colour.is_empty());
        let physical_htile = crate::resource::mapped_htile(self.depth as This);
        let mapped_depth = self.host_targets.as_ref().is_some_and(|targets| targets.mapped_depth)
            && (!physical_htile || p.uses_depth_stencil);
        let depth_stencil = (physical_htile && mapped_depth)
            .then(|| crate::pipeline::depth_stencil_state(self.pipeline as This)).flatten();
        let depth_usage = depth_stencil.filter(|(_, bounds)| !bounds).map(|(state, _)| depth_access(&state));
        let stencil_writes = depth_usage.and_then(|(selected, writes)| (selected == 2).then_some(writes == 2));
        let native_depth = depth_usage.filter(|&(_, writes)| writes != 0).and_then(|(selected, writes)| {
            let view = self.host_targets.as_ref()?.depth.as_ref()?.1.as_ref()?;
            list.plan_physical_depth_draw(self.depth as This, view, selected, writes)
        });
        let physical_stencil = native_depth.is_none() && stencil_writes.is_some();
        // A writable DSV still needs its native D3D12 binding state, but
        // only the enabled PSO tests determine which physical planes the
        // Draw can change. In particular, stencil can be disabled entirely.
        let physical_read_only = !physical_stencil && depth_usage.is_some_and(|(selected, writes)|
            selected != 0 && writes == 0
                && list.prepare_physical_read_only_depth(self.depth as This, selected & 1 != 0, selected & 2 != 0));
        if physical_htile && mapped_depth && native_depth.is_none() && !physical_stencil && !physical_read_only {
            let pending_stencil_clear = list.recorded_stencil_clear(self.depth as This);
            tracing::trace!(target: "xorcist_gpu::htile_binding", host_list = ?list.list, shaders = %p.name,
                roots = ?self.roots_ref(false), viewports = ?self.viewports, scissors = ?self.scissors,
                "physical depth draw inputs");
            crate::host::fail(format_args!(
                "physical HTile draw requires validated incoming tile state and post-draw summarization: address={:#x}, shaders={}, host_list={:?}, dsv_state={:#x}, depth_stencil={depth_stencil:?}, stencil_reference={:?}, recorded_stencil_clear={pending_stencil_clear:?}",
                crate::resource::gpu_address(self.depth as This), p.name, list.list, self.depth_state, self.stencil,
            ));
        }
        let stencil = (physical_stencil || native_depth.is_some() || physical_read_only).then(|| {
            crate::resource::physical_htile_backing(self.depth as This)
                .unwrap_or_else(|| crate::host::fail(format_args!("physical stencil Draw has no backing")))
        });
        let private_native = (native_depth.is_some() || physical_read_only)
            && stencil.as_ref().is_some_and(|attachment| attachment.target.private_shadow().is_some());
        let checks_bindless = private_native
            || stencil.as_ref().is_some_and(|attachment| attachment.target.is_section_texture());
        if mapped_colour || native_depth.is_some() || physical_stencil || physical_read_only {
            let legacy_attachments = self.targets.iter().chain(std::iter::once(&self.depth))
                .copied().filter(|&resource| crate::resource::at_title_address(resource as This));
            let legacy_placements = legacy_attachments.clone().all(|resource| {
                let Some(attachment) = stencil.as_ref().filter(|_| native_depth.is_some() || physical_read_only) else { return false };
                let Some((address, bytes)) = crate::resource::title_texture_placement(resource as This) else { return false };
                let target = attachment.target.clone();
                let depth = crate::gpu_va::GpuRead { bytes: target.size(), target, offset: 0 };
                let colours = self.host_targets.iter().flat_map(|targets| &targets.mapped_colour)
                    .flat_map(|target| target.planes.iter().map(|plane| plane.source.clone()));
                list.check_legacy_draw_attachment(address, bytes, std::iter::once(depth).chain(colours))
            });
            if p.stages.iter().any(|stage| {
                let shader = stage.translated();
                shader.host.root_srvs.contains(&xorcist_shader::emit::SLOT_MEMORY)
                    || shader.host.root_srvs.contains(&xorcist_shader::emit::SLOT_STRIDES) && !checks_bindless
            }) || !legacy_placements
            {
                let legacy_attachments: Vec<_> = legacy_attachments.map(|resource| crate::resource::gpu_address(resource as This)).collect();
                let depth = if self.depth == 0 { 0 } else { crate::resource::gpu_address(self.depth as This) };
                crate::host::fail(format_args!("mapped attachment drawing requires declared resource accesses and ledger-backed aliases, shaders={}, depth={:#x}, mapped_colour={mapped_colour}, private_native={private_native}, legacy_attachments={legacy_attachments:x?}",
                    p.name, depth));
            }
            for binding in p.stages.iter().flat_map(|stage| {
                stage.root_cbvs.iter().filter(|_| mapped_colour && !private_native).chain(&stage.root_uavs)
                    .chain(stage.root_srvs.iter().filter(|_| mapped_colour && !private_native))
            }) {
                if let Some(Root::View(address)) = self.roots_ref(false).get(usize::from(binding.slot))
                    && raw_cpu_xmem(*address, 1)
                {
                    crate::host::fail(format_args!(
                        "mapped attachment Draw uses a root view through legacy CPU XMem: slot={}, address={address:#x}, shaders={}",
                        binding.slot, p.name,
                    ));
                }
            }
            if mapped_colour {
                list.flush_mapped_depth();
            }
        }
        let mapped_msaa_depth = mapped_depth
            && crate::resource::mapped_msaa_depth(self.depth as This);
        if mapped_msaa_depth {
            if mesh {
                crate::host::fail(format_args!("mapped MSAA depth requires a Direct graphics draw for sample-plane transfer"));
            }
            let view = self.host_targets.as_ref().and_then(|bound| bound.depth.as_ref())
                .and_then(|(_, desc)| desc.as_ref());
            list.prepare_mapped_depth(self.depth as This, view, None, None);
        }
        let (bound, mut mapped_accesses) = if mapped_colour || mapped_depth {
            // Same-entry descriptor caches must not hide a binding from
            // this draw's physical overlap check.
            list.changed_something();
            let colour = self.host_targets.iter().flat_map(|targets| &targets.mapped_colour)
                .flat_map(|target| target.planes.iter().map(|plane| plane.source.clone())).collect();
            list.mapped_draw_bindings(stencil, colour, || self.bind(list, p, false))
        } else {
            (self.bind(list, p, false), Vec::new())
        };
        if !bound {
            return false;
        }
        let l = &list.list;
        // Vertex buffers the input layout reads.
        let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        let mut count = 0;
        for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
            if p.slots & 1 << slot == 0 {
                continue;
            }
            count = slot + 1;
            if v.address == 0 || v.size == 0 {
                continue;
            }
            if mapped_colour && raw_cpu_xmem(v.address, v.size as usize) {
                crate::host::fail(format_args!("mapped colour drawing cannot bind a vertex buffer through legacy CPU XMem"));
            }
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                continue;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            *view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                StrideInBytes: v.stride,
            };
        }
        // SAFETY: an open list; the views name live host buffers.
        unsafe {
            if count > 0 {
                l.IASetVertexBuffers(0, Some(&views[..count]));
            }
        }
        if indexed {
            let v = self.index;
            if mapped_colour && raw_cpu_xmem(v.address, v.size as usize) {
                crate::host::fail(format_args!("mapped colour drawing cannot bind an index buffer through legacy CPU XMem"));
            }
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                return false;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { l.IASetIndexBuffer(Some(&view)) };
        }
        const RENDER_TARGET: u32 = 0x4;
        if !self.targets_synced {
            for &t in &self.targets {
                if crate::resource::mapped_texture(t as This).is_none() {
                    list.target_written(t as This);
                    crate::alias_rt::via(crate::alias_rt::Via::Bind, || {
                        crate::list::ensure_state(list, t as This, RENDER_TARGET);
                    });
                }
                crate::readwatch::written(t as This, crate::readwatch::TARGET);
            }
            self.targets_synced = true;
        }
        if mapped_colour || mapped_depth {
            let bound = self.host_targets.as_ref().expect("mapped attachments");
            for entry in &bound.mapped_colour {
                mapped_accesses.extend(crate::host::depth_twin::mapped_view_accesses(&entry.planes[0], &entry.view, true));
                list.prepare_mapped_render_target(&entry.texture, &entry.planes[0], entry.view.clone());
            }
            if let Some((depth, Some(desc))) = bound.depth.as_ref().filter(|_| mapped_depth) {
                let planes = crate::resource::mapped_texture_planes(self.depth as This).expect("mapped depth planes");
                let (mip, slices) = crate::host::depth_twin::dsv_subresources(depth, desc)
                    .unwrap_or_else(|| crate::host::fail(format_args!("invalid mapped depth attachment")));
                let view = crate::texture::MappedSubresources { mips: mip..mip + 1, slices };
                let mut writes = crate::host::depth_twin::dsv_writable_planes(desc, planes.len());
                if let Some(native) = &native_depth {
                    writes = native.writable;
                } else if physical_read_only {
                    writes = 0;
                } else if stencil_writes == Some(false) {
                    writes &= !2;
                }
                for (plane, data) in planes.iter().enumerate() {
                    if physical_stencil && plane == 0
                        || native_depth.as_ref().is_some_and(|native| native.selected & (1 << plane) == 0)
                        || physical_read_only && depth_usage.is_some_and(|(selected, _)| selected & (1 << plane) == 0)
                    {
                        continue;
                    }
                    mapped_accesses.extend(crate::host::depth_twin::mapped_view_accesses(data, &view, writes & (1 << plane) != 0));
                }
                if let Some(native) = &native_depth {
                    mapped_accesses.push(crate::gpu_va::TextureAccess::new(native.metadata.clone(), true, 0, None));
                } else if physical_stencil {
                    let htile = crate::resource::stencil_fast_clear_range(self.depth as This)
                        .unwrap_or_else(|| crate::host::fail(format_args!("physical stencil Draw requires a verified X1 layout")));
                    mapped_accesses.push(crate::gpu_va::TextureAccess::new(htile, writes & 2 != 0, 0, None));
                } else if physical_read_only {
                    let htile = crate::resource::physical_fast_clear_range(self.depth as This)
                        .unwrap_or_else(|| crate::host::fail(format_args!("read-only physical DSV lost its backing")));
                    mapped_accesses.push(crate::gpu_va::TextureAccess::new(htile, false, 0, None));
                }
            }
            list.defer_graphics_alias_check(mapped_accesses);
        }
        if let Some(bound) = self.host_targets.as_ref().filter(|_| mapped_depth && !physical_read_only) {
            let depth_view = bound.depth.as_ref().and_then(|(_, desc)| desc.as_ref());
            list.prepare_mapped_depth(self.depth as This, depth_view, stencil_writes, native_depth);
        } else {
            list.flush_mapped_depth();
        }
        if self.mapped_detiles_replaced_pipeline(list) {
            // SAFETY: bind kept the graphics PSO. Internal Compute only
            // replaced the PSO and compute-side root bindings.
            unsafe { list.list.SetPipelineState(&p.pso) };
            self.host_pipeline = p.pso.as_raw() as usize;
            if p.mesh {
                list.mesh_bound();
            }
        }
        if self.depth != 0 {
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(self.depth as This, false, self.depth_state != DEPTH_READ && !physical_read_only);
            // A view that writes neither plane keeps the texture readable:
            // the depth read state, together with the shader read states
            // if this draw's shaders read the same texture (the write state
            // put it out of the state those views need, and a move to it
            // and back for every such draw).
            let state = if self.depth_state == DEPTH_READ {
                let (tested, read) = TESTED_DEPTH.get();
                if read && tested == self.depth {
                    DEPTH_READ | SHADER_RESOURCE
                } else {
                    DEPTH_READ
                }
            } else {
                DEPTH_WRITE
            };
            // Always ask `ensure_state` rather than gating on `last_depth_state`:
            // a compute dispatch, copy, or other pass on the same list can move
            // `self.depth` to `SHADER_RESOURCE` (0xC0) without clearing
            // `last_depth_state`, which left draws missing `DEPTH_READ` (D3D12
            // debug layer message 538). `HostList::transition` is a no-op when
            // the list's tracked state already matches.
            if state == DEPTH_WRITE && state != self.last_depth_state && !physical_read_only {
                crate::readwatch::written(self.depth as This, crate::readwatch::DEPTH);
            }
            // (The draw's depth: a write, or with a read-only view a read,
            // `crate::alias_rt::Via`.)
            crate::alias_rt::via(crate::alias_rt::Via::Bind, || {
                crate::list::ensure_state(list, self.depth as This, state);
            });
            self.last_depth_state = state;
        }
        if !self.widened_uavs.is_empty() {
            list.flush_indirect();
            for (_, copy) in &self.widened_uavs { copy.record(list, true); }
            // SAFETY: the list retains the original graphics pipeline and
            // widening only changed the compute root arguments.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_roots[1] = 0;
            if p.mesh { list.mesh_bound(); }
        }
        true
    }

    fn shader_depth_twins(&self, p: &HostPipeline, compute: bool) -> Option<Vec<usize>> {
        let mut copies = Vec::new();
        for stage in &p.stages {
            let shader = stage.translated();
            if stage.shader.ambient.is_some() || !shader.host.root_indexed_views.is_empty()
                || shader.tables.groups.iter().any(|group| !group.indexed.is_empty())
            {
                return None;
            }
            for group in shader.tables.groups.iter().filter(|group| group.has_uav) {
                let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(group.slot)) else { continue };
                for entry in group.entries.iter().filter(|entry| entry.kind == ResourceType::Uav) {
                    let Some(handle) = table.checked_add(u64::from(entry.table_offset_dwords) * 4) else { continue };
                    if self.heap_of(handle).is_some()
                        && let Some(View::Unordered(resource, _, _)) = crate::descriptor::view(handle)
                        && let Some(copy) = crate::resource::made_copy(resource as This)
                    {
                        copies.push(std::sync::Arc::as_ptr(&copy) as usize);
                    }
                }
            }
        }
        Some(copies)
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        #[cfg(feature = "diagnostics")]
        self.pass_inputs.clear();
        self.bindless_guards.clear();
        self.byte_or_slots.clear();
        self.widened_uavs.clear();
        self.selector_stages.clear();
        self.selector_constants.clear();
        self.selector_raw_views.clear();
        let descriptor_start = list.native_descriptor_count();
        let first = self.bindless_checkpoint.then_some(descriptor_start);
        let mut probe_tables = Vec::new();
        let mut typed_uav_writes = Vec::new();
        let mut heap_uav_writes = Vec::new();
        let mut ordered_sparse_reads = Vec::new();
        #[cfg(feature = "diagnostics")]
        if tracing::enabled!(target: "xorcist_gpu::htile_binding", tracing::Level::TRACE) {
            self.trace_htile_bindings(p, compute);
        }
        let transfers = list.msaa_depth_transfers();
        if self.msaa_depth_transfers_seen != transfers {
            self.msaa_depth_transfers_seen = transfers;
            self.replay(list);
        }
        if list.is_native_compute() && p.stages.iter().any(|stage| {
            let shader = stage.translated();
            !self.native_compute_tables(&shader.tables, !shader.host.root_uavs.is_empty()) || !shader.host.root_indexed_views.is_empty()
                || stage.shader.ambient.is_some()
        }) {
            crate::host::fail(format_args!("native Compute requires root bindings with a known resource access plan"));
        }
        if list.seed_dirty_depth_twins(|| self.shader_depth_twins(p, compute)) {
            self.replay(list);
        }
        #[cfg(feature = "diagnostics")]
        let _face = crate::facewatch::binding(p);
        #[cfg(feature = "diagnostics")]
        let mut mark = crate::copystat::stage_mark();
        let l = &list.list;
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`). Set before `early_textures` so an
        // early texture pass sees it too; a compute dispatch may move bound
        // targets or depth to shader/UAV states, so mark them for re-sync on
        // the next draw.
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            if compute {
                self.targets_synced = false;
                self.last_depth_state = 0;
            }
            0
        };
        TESTED_DEPTH.set((tested, false));
        // Textures picked by index, before anything asks for them.
        self.early_textures(list, p, compute);
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("bind.early_textures", &mut mark);
        // A list without a view heap: one of the title's for the views the
        // host itself puts into heap slots.
        if self.heaps[0] == 0
            && p.stages.iter().any(|s| !s.root_uavs.is_empty() || !s.root_srvs.is_empty())
            && let Some(heap) = crate::descriptor::lent_heap()
        {
            once!("a dispatch without a view heap that needs one gets the title's");
            self.heaps[0] = heap;
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them, with both a view heap and a sampler heap bound.
        if !self.host_heaps_set || self.host_heaps != self.heaps {
            let mut view_heap: Option<ID3D12DescriptorHeap> = None;
            let mut sampler_heap: Option<ID3D12DescriptorHeap> = None;
            for &h in &self.heaps {
                if h == 0 {
                    continue;
                }
                let title_heap = crate::descriptor::heap(h as This);
                if let Some(host_heap) = title_heap.host() {
                    if title_heap.samplers() {
                        sampler_heap = Some(host_heap.heap.clone());
                    } else {
                        view_heap = Some(host_heap.heap.clone());
                    }
                }
            }
            if view_heap.is_none() {
                view_heap = crate::host::host().and_then(|h| h.fallback_view_heap().cloned());
            }
            if sampler_heap.is_none() {
                sampler_heap = crate::host::host().and_then(|h| h.fallback_sampler_heap().cloned());
            }
            let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
            let mut n_heaps = 0;
            if let Some(h) = view_heap {
                list.keep(&h);
                heaps[n_heaps] = Some(h);
                n_heaps += 1;
            }
            if let Some(h) = sampler_heap {
                list.keep(&h);
                heaps[n_heaps] = Some(h);
                n_heaps += 1;
            }
            if n_heaps > 0 {
                // SAFETY: an open list and shader-visible heaps.
                unsafe { l.SetDescriptorHeaps(&heaps[..n_heaps]) };
            }
            self.host_heaps = self.heaps;
            self.host_heaps_set = true;
            self.host_roots = [0; 2];
        }
        // A mesh pipeline is not left bound under a pipeline of another
        // kind (`crate::mesh_rest`); one the rest pipeline took the place of
        // is bound again, with its root signature (and the topology, which a
        // rest draw sets).
        if !p.mesh {
            list.leave_mesh();
        }
        self.rested(list);
        self.mapped_detiles_replaced_pipeline(list);
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            #[cfg(test)]
            {
                self.root_binds[usize::from(compute)] += 1;
            }
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[usize::from(compute)] = root;
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = p.pso.as_raw() as usize;
            if p.mesh {
                list.mesh_bound();
            }
            // The title may release the pipeline before it submits the list.
            list.bind_pipeline(&p.name, &p.pso, &p.root);
        }
        // The card meter's count of the pipeline's draws and dispatches
        // (`XORCIST_CARD_METER_PIPELINES=1`).
        list.metered_command();
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("bind.heaps_root_pso", &mut mark);
        let closed = if !compute && self.bindless_checkpoint && self.bindless_proof.is_none()
            && closed::enabled() && list.checks_bindless_attachment_reads()
        {
            closed::select(self, p)
        } else { None };
        for (stage_index, stage) in p.stages.iter().enumerate() {
            let t = stage.translated();
            STORES.set(t.stores);
            CARD_TABLE.set(crate::host::card_copy::shader(&stage.shader.hash));
            if t.stores && crate::picked::on() && crate::picked::picks(&stage.shader, &t.picks) {
                crate::picked::runs_in(list);
            }
            // Attachment proof is mandatory wherever physical stencil is
            // in use. Independently, a shader with a complete heap footprint
            // can prepare those slots on graphics or Compute.
            let resource_heap = xorcist_shader::emit::bindless::uses_resource_heap(&t.host) != Some(false);
            let check_bindless = resource_heap && list.checks_bindless_attachment_reads();
            let picks_heap = t.host.root_srvs.contains(&xorcist_shader::emit::SLOT_STRIDES);
            let plan = (resource_heap && (check_bindless || picks_heap && crate::toggled!("XORCIST_BINDLESS_SELECTIVE")))
                .then(|| p.bindless_plan(stage)).flatten();
            let proof = plan.map(|plan| plan.reads());
            let mut exact_heap = Err("the stage does not pick views from the heap");
            let sealed = closed.as_ref().map(|closed| &closed[stage_index]);
            let mut sparse_reads = sealed.into_iter().flat_map(|stage| stage.keys().copied())
                .collect::<std::collections::BTreeSet<_>>();
            let reads = if check_bindless { proof } else { None };
            #[cfg(feature = "diagnostics")]
            if let Some(guard) = &self.bindless_guard && guard.captures_residency() {
                guard.capture_residency_stage(if resource_heap { reads } else { Some(&[]) }, closed::has_untracked_effects(stage));
            }
            let track_selectors = !compute && (self.bindless_checkpoint || self.bindless_proof.is_some());
            let gpu_selectors = track_selectors
                && reads.is_some_and(|reads| reads.iter().any(|read| read.selector_rounds(true) > 0));
            self.track_selector_constants = track_selectors
                && reads.is_some_and(|reads| reads.iter().any(|read| read.uses_constant_selector(true)));
            self.track_selector_raw_views = gpu_selectors;
            let dependent = sealed.is_none() && self.bindless_checkpoint
                && (gpu_selectors || reads.is_some_and(|reads| reads.iter().any(|read| read.sparse)));
            if dependent {
                tracing::debug!(target: "xorcist_gpu::htile_binding", shaders = %p.name,
                    stage = %stage.shader.hash, guest_root = ?self.guest_root_signatures[0].as_ref().and_then(crate::root::Reference::checksum),
                    "planned ordered bindless selector checkpoint");
            }
            let rebound = (!compute && list.tracks_attachment_bindings()
                && self.conditional_depth.is_none()).then(|| {
                let reads = reads?;
                let mut plan = if crate::list::thin::on() { None }
                    else { self.bindless_table_plan(&t.tables, &t.host.user_data, reads) };
                if gpu_selectors && t.host.stage == xorcist_shader::HwStage::Ps
                    && p.has_raster_bindless()
                    && let Some(producer) = p.stages.first()
                {
                    plan.get_or_insert_with(|| t.tables.clone()).retain_linked_selectors(
                        &producer.translated().tables, &t.host.user_data, reads, true,
                    );
                }
                plan
            }).flatten();
            let tables = rebound.as_ref().unwrap_or(&t.tables);
            #[cfg(feature = "diagnostics")]
            let (made, pass_constants) = crate::capture::pass::table_constants(
                !list.is_native_compute() && crate::capture::pass::for_shader(&stage.shader.hash)
                    .any(|request| matches!(request.binding, crate::capture::pass::Binding::Table { .. })),
                || self.tables(list, tables, compute, &mut probe_tables, &mut typed_uav_writes),
            );
            #[cfg(not(feature = "diagnostics"))]
            let made = self.tables(list, tables, compute, &mut probe_tables, &mut typed_uav_writes);
            self.track_selector_constants = false;
            self.track_selector_raw_views = false;
            if self.mapped_detiles_replaced_pipeline(list) {
                // SAFETY: this is an open list and the main bind above holds
                // both objects. Compute root arguments are written below.
                unsafe {
                    l.SetPipelineState(&p.pso);
                    if compute {
                        l.SetComputeRootSignature(&p.root);
                    }
                }
                self.host_pipeline = p.pso.as_raw() as usize;
                if compute {
                    self.host_roots[1] = root;
                }
            }
            STORES.set(true);
            CARD_TABLE.set(false);
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("bind.tables", &mut mark);
            if made.iter().any(|m| m.1 == u32::MAX) {
                TABLE_SLOT_DROPS.fetch_add(1, Ordering::Relaxed);
                once!("a draw whose descriptor table found no free slots is dropped");
                return false;
            }
            #[cfg(feature = "diagnostics")]
            if !list.is_native_compute() {
                self.note_pass_inputs(&stage.shader.hash, compute, &made, &pass_constants);
            }
            if stage.shader.ambient.is_some() {
                self.ambient_tables.clear();
                self.ambient_tables.extend(made.iter().copied());
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = (t.stores || !write_skip())
                && !crate::pipeline::builder_quarantined(self.pipeline as This);
            // Title memory by address: what the shader finds it by.
            let mut view_addresses = t.host.root_srvs.contains(&xorcist_shader::emit::SLOT_MEMORY).then(|| {
                snapshot_view_addresses(&t.host.user_data, |slot, dword| self.view_address_for_shader(compute, slot, dword))
            });
            let memory = if let Some(view_addresses) = &view_addresses {
                // Only through a store by address: what it stores through
                // views is declared with them.
                let use_ = if crate::pipeline::is_builder(self.pipeline as This) || writes && t.stores_by_address {
                    if let Some(b) = &mut self.batch {
                        b.anywhere = true;
                    }
                    crate::memory::Use::Builds { back: writes }
                } else {
                    crate::memory::Use::Reads
                };
                let Some(ready) = self.memory_ready(list, t, compute, use_, view_addresses) else {
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("bind.memory_ready", &mut mark);
            if let Some((param, dwords)) = stage.user_data {
                // (A root signature holds 64 dwords.)
                let mut room = [0u32; 64];
                let mut more = Vec::new();
                let values: &mut [u32] = match room.get_mut(..dwords as usize) {
                    Some(values) => values,
                    None => {
                        more.resize(dwords as usize, 0);
                        &mut more
                    }
                };
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        if (USER_VIEW_ADDRESS..=USER_VIEW_ADDRESS + 1).contains(&kind) {
                            // A shader can take a view's address without reading the page directory.
                            let addresses = view_addresses.get_or_insert_with(|| {
                                snapshot_view_addresses(&t.host.user_data, |slot, dword| {
                                    self.view_address_for_shader(compute, slot, dword)
                                })
                            });
                            if let Some(&(_, address)) = addresses.iter().find(|&&(key, _)| key == (u.slot, u.dword)) {
                                values[u.index as usize] = (address >> (32 * (kind - USER_VIEW_ADDRESS))) as u32;
                                continue;
                            }
                        }
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                #[cfg(feature = "diagnostics")]
                {
                    self.user.clear();
                    self.user.extend_from_slice(values);
                }
                if check_bindless
                    && let Err(reason) = self.prepare_bindless_stage(list, compute, (tables, &made), values,
                        (plan, &mut sparse_reads, dependent, sealed.is_some()), (&mut typed_uav_writes, &mut heap_uav_writes))
                {
                    self.release_probe_slots(&probe_tables);
                    return self.refuse_bindless_stage(list, p, t.host.stage, reason);
                }
                if picks_heap && !self.recording_selector_prefix() {
                    exact_heap = if resource_heap {
                        self.exact_heap_reads(list, (tables, &made), proof, values, compute)
                    } else { Ok(()) };
                }
                // SAFETY: the root constant range contains the retained values.
                unsafe {
                    if compute {
                        l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    } else {
                        l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    }
                }
            } else if check_bindless
                && let Err(reason) = self.prepare_bindless_stage(list, compute, (tables, &made), &[],
                    (plan, &mut sparse_reads, dependent, sealed.is_some()), (&mut typed_uav_writes, &mut heap_uav_writes))
            {
                self.release_probe_slots(&probe_tables);
                return self.refuse_bindless_stage(list, p, t.host.stage, reason);
            } else if picks_heap && !self.recording_selector_prefix() {
                exact_heap = if resource_heap {
                    self.exact_heap_reads(list, (tables, &made), proof, &[], compute)
                } else { Ok(()) };
            }
            if picks_heap && resource_heap && !self.recording_selector_prefix() {
                match exact_heap {
                    Ok(()) => BINDLESS_ACCEPTED.fetch_add(1, Ordering::Relaxed),
                    Err(reason) => {
                        note_heap_buffers_for(&p.name, reason);
                        BINDLESS_FALLBACK.fetch_add(1, Ordering::Relaxed)
                    }
                };
            }
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &RootViewBinding { slot, param, biased } in views {
                    if srv && slot == xorcist_shader::emit::SLOT_SPARSE_TEXTURES {
                        let checked = self.bindless_guard.is_some()
                            && t.host.root_uavs.contains(&xorcist_shader::emit::SLOT_SPARSE_CHECK);
                        #[cfg(feature = "diagnostics")]
                        let observe = checked && crate::bindless_snapshot::observes_sparse_pipeline(&p.name);
                        #[cfg(not(feature = "diagnostics"))]
                        let observe = false;
                        let Some(gpu) = self.sparse_texture_table(list, &sparse_reads, &mut ordered_sparse_reads, (checked, observe), sealed) else {
                            return self.refuse_bindless_stage(list, p, t.host.stage, "sparse texture snapshot does not cover the shader's proven indices");
                        };
                        // SAFETY: the retained table is shader-readable before this draw.
                        unsafe { l.SetGraphicsRootShaderResourceView(param, gpu) };
                        continue;
                    }
                    if srv && slot == xorcist_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, m.directory);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, m.directory);
                                }
                            }
                        }
                        continue;
                    }
                    if srv && slot == xorcist_shader::emit::SLOT_STRIDES {
                        // This prefix copies stamped RAW/CBV sources by
                        // resource and offset. Only the continuation runs
                        // the shader and needs the view heap prepared.
                        if self.recording_selector_prefix() { continue }
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes. Its
                        // proven slots are ready already; otherwise every
                        // buffer view of the heap is made ready.
                        let gpu = if exact_heap.is_ok() { self.heap_strides(list) } else { self.heap_buffers(list) };
                        match gpu {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            },
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    if srv && matches!(slot, xorcist_shader::emit::SLOT_TABLE_STRIDES | xorcist_shader::emit::SLOT_VIEW_ADDRESSES) {
                        // Reading descriptor metadata does not need the underlying buffers uploaded.
                        let offset = if slot == xorcist_shader::emit::SLOT_VIEW_ADDRESSES {
                            crate::descriptor::host::VIEW_ADDRESSES_OFFSET
                        } else {
                            0
                        };
                        match self.heap_strides(list).map(|gpu| gpu + offset) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            },
                            None => {
                                once!("a shader reads descriptor metadata without a view heap set");
                                if slot == xorcist_shader::emit::SLOT_VIEW_ADDRESSES {
                                    return false;
                                }
                            }
                        }
                        continue;
                    }
                    #[cfg(windows)]
                    if srv
                        && (xorcist_shader::emit::SLOT_TLAS_BASE..=xorcist_shader::emit::SLOT_TLAS_MAX)
                            .contains(&slot)
                    {
                        // Ours (`XORCIST_HW_RT=1`): the host structure of the
                        // console structure whose address is in the buffer
                        // descriptor the title's table holds there (an empty
                        // structure until it is built: every ray misses).
                        // (Ported from Leslie-d-a's hardware RT fork 61e389e0.)
                        let console_va = t
                            .host
                            .ray_queries
                            .tlas_srvs
                            .iter()
                            .find(|&&(s, _, _)| s == slot)
                            .map_or(0, |&(_, table, dword)| self.view_address(compute, table, dword));
                        let gpu = crate::hwrt::tlas_gpu_va(list, console_va);
                        if gpu == 0 {
                            once!(slot, "a ray query without hardware ray tracing on: the dispatch is dropped");
                            return false;
                        }
                        // SAFETY: an open list; `tlas_gpu_va` keeps the host
                        // structure on it.
                        unsafe {
                            if compute {
                                l.SetComputeRootShaderResourceView(param, gpu);
                            } else {
                                l.SetGraphicsRootShaderResourceView(param, gpu);
                            }
                        }
                        continue;
                    }
                    let tabled = srv && crate::pipeline::host::bounded_root_srvs();
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled && !self.root_srv_table(list, None, param, compute, false) {
                            return false;
                        }
                        continue;
                    };
                    if tabled {
                        if !self.root_srv_table(list, Some(address), param, compute, biased) {
                            return false;
                        }
                        continue;
                    }
                    let Some(mut gpu) = self.root_view(list, address, srv) else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            xorcist_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                        ));
                    }
                    // SAFETY: an open list; the address is in live memory.
                    unsafe {
                        match (compute, srv) {
                            (false, false) => l.SetGraphicsRootConstantBufferView(param, gpu),
                            (false, true) => l.SetGraphicsRootShaderResourceView(param, gpu),
                            (true, false) => l.SetComputeRootConstantBufferView(param, gpu),
                            (true, true) => l.SetComputeRootShaderResourceView(param, gpu),
                        }
                    }
                }
            }
            for &RootViewBinding { slot, param, .. } in &stage.root_uavs {
                if slot == xorcist_shader::emit::SLOT_PAIR_MISSES {
                    // Ours: where a console wave's halves note a meeting that ran out.
                    if let Some(gpu) = crate::pairmiss::address() {
                        // SAFETY: an open list; the buffer lives as long as the process.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, gpu);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, gpu);
                            }
                        }
                    }
                    continue;
                }
                if slot == xorcist_shader::emit::SLOT_MEET {
                    if let Some(gpu) = crate::host::bind_defrag_counter(&list.list) {
                        // SAFETY: an open list; the buffer lives for the process.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, gpu);
                            }
                        }
                    }
                    continue;
                }
                if slot == xorcist_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, m.faults);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, m.faults);
                            }
                        }
                    }
                    continue;
                }
                if slot == xorcist_shader::emit::SLOT_SAMPLED {
                    // Ours: where shaders mark the texture slots they read.
                    if let Some(gpu) = crate::sampled::gpu() {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, gpu);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, gpu);
                            }
                        }
                    }
                    continue;
                }
                if slot == xorcist_shader::emit::SLOT_SPARSE_CHECK {
                    let gpu = match &self.bindless_guard {
                        Some(guard) => guard.sparse_check_address(list),
                        None => crate::bindless_snapshot::unarmed_sparse_check_address(),
                    }.unwrap_or_else(|| crate::host::fail(format_args!("could not bind the sparse texture descriptor check")));
                    // SAFETY: the retained or process-owned UAV covers the check word.
                    unsafe { l.SetGraphicsRootUnorderedAccessView(param, gpu) };
                    continue;
                }
                #[cfg(feature = "diagnostics")]
                if slot == xorcist_shader::emit::SLOT_PIXEL_PROBE {
                    let gpu = crate::pixel_probe::uav_address().unwrap_or_else(||
                        crate::host::fail(format_args!("pixel probe has no output UAV")));
                    // SAFETY: the terminal probe retains its header and UAV.
                    unsafe { l.SetGraphicsRootUnorderedAccessView(param, gpu) };
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                if !self.root_uav(list, address, param, compute, writes) {
                    return false;
                }
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("bind.roots", &mut mark);
        }
        self.selector_constants.clear();
        let aligned_selectors = std::mem::take(&mut self.selector_raw_views);
        if let Some(first) = first && self.recording_selector_prefix() {
            let mut sources = self.take_selector_sources();
            for source in &mut sources {
                source.release_probe_slot(|heap, slot| probe_tables.iter().any(|&(owner, _, first, count)|
                    heap == owner && (first..first + count).contains(&slot)));
            }
            self.release_probe_slots(&probe_tables);
            crate::bindless_snapshot::Snapshot::record_prefix(list, sources, list.mesh_descriptor_stamps(first),
                &self.selector_stages, self.selector_heap())
                .unwrap_or_else(|| crate::host::fail(format_args!("could not record mesh selector snapshot")));
            return false;
        }
        if !aligned_selectors.is_empty() {
            self.materialize_aligned_selectors(list, aligned_selectors).unwrap_or_else(||
                crate::host::fail(format_args!("could not retain the aligned native view for Draw, shaders={}", p.name)));
        }
        for &(address, bytes) in &ordered_sparse_reads {
            let disjoint = |peer, size| list.disjoint_legacy_texture_peer((address, bytes), (peer, size));
            let typed_disjoint = typed_uav_writes.iter().all(|write| match write {
                PlacedDrawUavWrite::Buffer { address, bytes, .. } | PlacedDrawUavWrite::Texture { address, bytes, .. } =>
                    disjoint(*address, *bytes),
            });
            let heap_disjoint = heap_uav_writes.iter().all(|write| match &write.backing {
                HeapUavBacking::Shadow { address, bytes, .. } => disjoint(*address, *bytes),
                HeapUavBacking::Native(_) => false,
            });
            let tables_disjoint = p.stages.iter().all(|stage| {
                let shader = stage.translated();
                !shader.stores_by_address && !stage.has_guest_root_uav() && shader.host.root_indexed_views.is_empty()
                    && shader.used.iter().filter(|entry| entry.kind == ResourceType::Uav).all(|entry| {
                        let Some(Root::Table(base)) = self.graphics.get(usize::from(entry.slot)) else { return false };
                        entry.root == RootType::Table && base.checked_add(u64::from(entry.table_offset_dwords) * 4)
                            .and_then(crate::descriptor::view).is_some_and(|view|
                                view_disjoint_from_legacy_texture(list, &view, address, bytes))
                    })
            });
            if !typed_disjoint || !heap_disjoint || !tables_disjoint {
                crate::host::fail(format_args!(
                    "could not prove sparse texture read disjoint from Draw writes at {address:#x}, shaders={}", p.name));
            }
        }
        if self.bindless_proof.is_some() {
            for source in &self.bindless_guards {
                if typed_uav_writes.iter().any(|write| match write {
                    PlacedDrawUavWrite::Buffer { shadow, address, bytes, .. } =>
                        !source.disjoint_uav(list, &shadow.buffer, *address, *bytes),
                    PlacedDrawUavWrite::Texture { texture, address, bytes, .. } =>
                        !source.disjoint_uav(list, &texture.texture, *address, *bytes),
                }) || heap_uav_writes.iter().any(|write| match &write.backing {
                    HeapUavBacking::Shadow { shadow, address, bytes } =>
                        !source.disjoint_uav(list, &shadow.buffer, *address, *bytes),
                    HeapUavBacking::Native(_) => true,
                }) {
                    crate::host::fail(format_args!("bindless selector checkpoint cannot prove independence from a UAV, shaders={}", p.name));
                }
            }
        }
        let byte_texture = typed_uav_writes.iter().any(|write| match write {
            PlacedDrawUavWrite::Texture { record, .. } => record.static_stamp().and_then(|(handle, _)| crate::descriptor::view(handle))
                .is_some_and(|view| matches!(view, View::Unordered(_, 0, Some(words)) if crate::byte_texture::needs_widening(words[0]))),
            PlacedDrawUavWrite::Buffer { .. } => false,
        });
        if byte_texture && let Err(reason) = self.prepare_byte_texture_copies(list, p, descriptor_start, &mut typed_uav_writes)
        {
            crate::host::fail(format_args!("could not prepare byte texture atomic backing ({reason}), shaders={}", p.name));
        }
        for uav in heap_uav_writes {
            uav.prepare(list);
        }
        for uav in typed_uav_writes {
            match uav {
                PlacedDrawUavWrite::Buffer { shadow, address, bytes, .. } => shadow.shader_writes(list, address, bytes, self.pipeline),
                PlacedDrawUavWrite::Texture { texture, resource, record, .. } => {
                    list.defer_native_descriptor(record);
                    if self.widened_uavs.iter().any(|(guest, _)| *guest == resource) { continue }
                    note_texture_uav_write(list, resource as This);
                    crate::alias_rt::via(crate::alias_rt::Via::Bind, || {
                        crate::list::ensure_texture_state(list, texture.clone(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32);
                    });
                    list.retain_ordered_texture(texture);
                }
            }
        }
        true
    }

    fn materialize_aligned_selectors(
        &self, list: &HostList, selectors: std::collections::BTreeMap<u32, std::sync::Arc<crate::bindless_snapshot::BoundRawView>>,
    ) -> Option<()> {
        let heap = self.selector_heap();
        let host = heap.host()?;
        let mut backing = std::collections::BTreeMap::new();
        for (slot, range) in selectors {
            let (handle, stamp) = range.stamp;
            let view = crate::descriptor::view(handle)?;
            if crate::descriptor::record_at(handle) != Some(stamp) || !range.shadow.current_private_backing()
                || range.shadow.is_taken_over()
            {
                return None;
            }
            let key = (range.shadow.id(), range.address, range.bytes);
            let buffer = match backing.entry(key) {
                std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::btree_map::Entry::Vacant(entry) => {
                    let buffer = list.copy_scratch(range.bytes)?;
                    copy_aligned_srv(list, &range.shadow.buffer, range.shadow.offset(range.address), &buffer, range.bytes);
                    tracing::debug!(target: "xorcist_gpu::htile_binding", address = format_args!("{:#x}", range.address),
                        bytes = range.bytes, "materialized one aligned backing for draw descriptors");
                    entry.insert(buffer)
                }
            };
            if !host.buffer_copy_at(slot, &view, buffer, 0) { return None }
            list.defer_native_descriptor(crate::descriptor::TableRecord::retain_showing(heap, handle, &view, slot, buffer)?);
        }
        Some(())
    }

    fn prepare_byte_texture_copies(
        &mut self, list: &HostList, pipeline: &HostPipeline, descriptor_start: usize, writes: &mut [PlacedDrawUavWrite],
    ) -> Result<(), &'static str> {
        let owner = self.heaps[0];
        let heap = crate::descriptor::heap(owner as This);
        let host = heap.host().ok_or("native view heap")?;
        if pipeline.stages.iter().any(|stage| {
            let code = stage.translated();
            stage.shader.ambient.is_some()
                || code.host.root_srvs.contains(&xorcist_shader::emit::SLOT_MEMORY)
                || !code.host.root_indexed_views.is_empty()
                || stage.has_guest_root_uav()
        }) {
            return Err("a shader can access memory outside the admitted descriptors");
        }
        let stamps = list.mesh_descriptor_stamps(descriptor_start);
        let mut copies: Vec<(usize, crate::byte_texture::Copy)> = Vec::new();
        for write in writes {
            let PlacedDrawUavWrite::Texture { texture, resource, address, bytes, slot, record, .. } = write else { continue };
            let (handle, _) = record.static_stamp().ok_or("unordered view generation")?;
            let view = crate::descriptor::view(handle).ok_or("unordered guest view")?;
            let View::Unordered(_, 0, Some(mut words)) = view else { return Err("unordered view type") };
            if !crate::byte_texture::needs_widening(words[0]) { continue }
            if !self.byte_or_slots.contains(&(*slot, *resource)) {
                tracing::warn!(slot, handle, address = format_args!("{address:#x}"), bytes,
                    proven_slots = ?self.byte_or_slots, "byte texture has no matching atomic descriptor");
                return Err("byte-valued OR not proven for the retained view");
            }
            let copy = if let Some((_, copy)) = copies.iter().find(|(guest, _)| guest == resource) { copy } else {
                let mut span = crate::timeline::span("byte-atomic.check-overlap");
                if !list.isolated_legacy_texture(*address, *bytes) {
                    tracing::warn!(target: "xorcist_gpu::htile_binding", address = format_args!("{address:#x}"), bytes,
                        guest = ?crate::resource::texture_memory(*resource as This).map(|(_, desc)| desc),
                        "byte atomics overlap an attachment or root access");
                    return Err("attachment or root access overlaps the byte texture");
                }
                for &(other, _) in &stamps {
                    if other == handle { continue }
                    let peer = crate::descriptor::view(other).ok_or("retained peer descriptor changed")?;
                    if !view_disjoint_from_legacy_texture(list, &peer, *address, *bytes) {
                        tracing::warn!(target: "xorcist_gpu::htile_binding", address = format_args!("{address:#x}"), bytes, ?peer,
                            "byte atomics overlap a simultaneous descriptor access");
                        return Err("retained descriptor is not proven disjoint from the byte texture");
                    }
                }
                for &target in self.targets.iter().chain(std::iter::once(&self.depth)) {
                    if !view_disjoint_from_legacy_texture(list, &View::Shader(target, None), *address, *bytes) {
                        tracing::warn!(target: "xorcist_gpu::htile_binding", address = format_args!("{address:#x}"), bytes,
                            depth = target == self.depth, peer = format_args!("{:#x}", crate::resource::gpu_address(target as This)),
                            layout = ?crate::resource::texture_memory(target as This).map(|(_, desc)| desc),
                            proven_extent = ?crate::resource::checked_texture_alias_extent(target as This),
                            "byte texture attachment disjointness could not be established");
                        return Err("render target is not proven disjoint from the byte texture");
                    }
                }
                // Table UAV metadata can describe the very same heap-direct
                // access. Independent root UAVs were excluded above.
                for stage in &pipeline.stages {
                    for entry in stage.translated().used.iter().filter(|e| e.root == RootType::Table && e.kind != ResourceType::Sampler) {
                        let Some(Root::Table(base)) = self.graphics.get(usize::from(entry.slot)) else { return Err("missing declared graphics table") };
                        let fixed = base.checked_add(u64::from(entry.table_offset_dwords) * 4).ok_or("declared descriptor offset")?;
                        if fixed == handle && entry.kind == ResourceType::Uav { continue }
                        let peer = crate::descriptor::view(fixed).ok_or("missing declared table descriptor")?;
                        if !view_disjoint_from_legacy_texture(list, &peer, *address, *bytes) {
                            tracing::warn!(target: "xorcist_gpu::htile_binding", address = format_args!("{address:#x}"), bytes,
                                table = entry.slot, offset = entry.table_offset_dwords, ?peer, "byte atomic peer table descriptor");
                            return Err("declared table descriptor is not proven disjoint from the byte texture");
                        }
                    }
                }
                span.next("byte-atomic.acquire-scratch");
                let wide = crate::resource::widened_byte_texture(list, texture).ok_or("widened texture shape or allocation")?;
                span.next("byte-atomic.bind-descriptors");
                let first = host.dynamic_table(4).or_else(|| unparked_room(owner, host, 4)).ok_or("widening descriptors")?;
                self.dynamic.push((owner, host.id(), first, 4));
                let copy = crate::byte_texture::Copy::new(host, first, texture.clone(), wide).ok_or("widening format support or pipelines")?;
                tracing::debug!(target: "xorcist_gpu::htile_binding", address = format_args!("{address:#x}"), bytes,
                    serial = copy.atomic.serial, "retained widened byte texture atomics");
                copies.push((*resource, copy));
                &copies.last().expect("widened byte texture just appended").1
            };
            words[0] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT.0 as u32;
            if !host.retained_texture_uav_at(*slot, &copy.atomic.texture, &words) { return Err("widened native UAV") }
            *record = crate::descriptor::TableRecord::retain_showing(heap, handle, &view, *slot, &copy.atomic.texture)
                .ok_or("widened descriptor retention")?;
        }
        self.widened_uavs = copies;
        Ok(())
    }

    /// A selector prefix has no guest draw. Its continuation binds fresh
    /// graphics tables and checks the raw sources against the prefix proof.
    /// The probe tables only proved the sources' origin while recording; the
    /// prefix copies the retained resources and no command names these slots
    /// ([`crate::bindless_snapshot::Source::release_probe_slot`]), so what they
    /// keep needs no bury lag.
    fn release_probe_slots(&mut self, probe_tables: &[(usize, u64, u32, u32)]) {
        if probe_tables.is_empty() { return }
        self.dynamic.retain(|range| !probe_tables.contains(range));
        crate::descriptor::release_landed_dynamic_batch(probe_tables);
    }

    fn sparse_texture_table(&mut self, list: &HostList, reads: &std::collections::BTreeSet<(u32, u8)>,
        ordered_reads: &mut Vec<(u64, u64)>, (checked, observe): (bool, bool), sealed: Option<&closed::Stage>,
    ) -> Option<u64> {
        use xorcist_shader::emit::{SPARSE_TEXTURE_ARRAY_KIND, SPARSE_TEXTURE_BITS, SPARSE_TEXTURE_CUBE_KIND,
            SPARSE_TEXTURE_CUBE_KEY, SPARSE_TEXTURE_KIND, SPARSE_TEXTURE_UINT, SPARSE_TEXTURE_UINT_KEY};
        #[cfg(feature = "diagnostics")]
        let mut mark = crate::copystat::stage_mark();
        let sentinel = [u32::MAX, 0, 0, 0];
        if reads.is_empty() && !checked {
            let (gpu, data) = list.scratch(32)?;
            let rows = [[0u32; 4], sentinel];
            // SAFETY: this recording owns the 32-byte scratch allocation.
            unsafe { std::ptr::copy_nonoverlapping(rows.as_ptr().cast::<u8>(), data, 32) };
            return Some(gpu);
        }
        let heap_at = *self.heaps.first()?;
        if heap_at == 0 { return None }
        let heap = crate::descriptor::heap(heap_at as This);
        let host = heap.host()?;
        let native = crate::host::host()?;
        let null_first = if checked { host.sparse_guard_nulls()? } else { 0 };
        let mut sampled_formats = std::collections::HashMap::new();
        let slots = host.sparse_texture_slots();
        let report = |index, reason| {
            let handle = heap.handle(index);
            tracing::warn!(target: "xorcist_gpu::htile_binding", index, reason, "could not bind a proven sparse texture index");
            tracing::debug!(target: "xorcist_gpu::htile_binding", index, reason,
                record = ?handle.and_then(crate::descriptor::raw_record_at),
                journal_key = slots.get(&index).map(|entry| entry.key),
                view = ?handle.and_then(crate::descriptor::view), "sparse texture entry refused");
        };
        let mut prepare = |&(index, kind): &(u32, u8)| {
            let handle = heap.handle(index).ok_or("guest heap range")?;
            let words = crate::descriptor::record_at(handle).ok_or("guest record")?;
            let key = (u64::from(words[2]) << 32) | u64::from(words[1]);
            let mirrored = slots.get(&index).filter(|entry| entry.key == key);
            if mirrored.is_none() && let Some(previous) = slots.get(&index) {
                tracing::trace!(target: "xorcist_gpu::htile_binding", index, key, previous_key = previous.key,
                    "sparse texture record differs from its journal entry");
            }
            // Copies into guest memory can precede their journal publication.
            // Prepare the live generation; only matching journal rows may
            // contribute cached metadata to it.
            if mirrored.is_none()
                && let view @ View::Placed(false, ..) = crate::descriptor::view(handle).ok_or("guest record")?
            {
                crate::descriptor::host::placed_texture(&view).ok_or("placed texture")?;
            }
            let (handle, view, held) = heap.sparse_texture_candidate(index, key)
                .ok_or("guest record generation or texture ownership")?;
            if let Some(sealed) = sealed && sealed.get(&(index, kind)).is_none_or(|entry| entry.0 != words)
            {
                return Err("sealed texture generation changed before recording");
            }
            let uint = u32::from(kind) & SPARSE_TEXTURE_UINT != 0;
            let native_view = crate::descriptor::host::sparse_texture_view(&view, kind).ok_or("array slice or dimension")?;
            let (native_format, native_dimension) = crate::descriptor::sparse_texture_desc(&native_view).ok_or("native view type")?;
            let (format, dimension) = match mirrored {
                Some(entry) => (entry.format, entry.dimension),
                None => crate::descriptor::sparse_texture_desc(&view).unwrap_or((native_format, native_dimension)),
            };
            let incompatible = held.as_ref().and_then(|held| {
                let numeric_match = if uint { crate::descriptor::host::uint_texture_format(format) }
                    else { crate::descriptor::host::float_sample_format(format) };
                if !numeric_match { Some("numeric format") }
                else if self.targets.contains(&(held.get() as usize)) { Some("render target overlap") }
                else if held.get() as usize == self.depth { Some("depth attachment overlap") }
                else { None }
            });
            if let Some(reason) = incompatible {
                if !checked { return Err(reason); }
                // Seal incompatible candidates so that the pixel guard
                // can detect any actual use without binding those views.
                let record = crate::descriptor::TableRecord::retain(heap, handle, &view)
                    .filter(|record| record.static_stamp() == Some((handle, words)))
                    .ok_or("incompatible sparse descriptor changed before recording")?;
                list.defer_native_descriptor(record);
                tracing::debug!(target: "xorcist_gpu::htile_binding", index, kind, format, reason,
                    "left a sparse candidate for the ordered shader check");
                return Ok(None);
            }
            let tag = if u32::from(kind) == SPARSE_TEXTURE_CUBE_KIND { SPARSE_TEXTURE_CUBE_KEY }
                else if uint { SPARSE_TEXTURE_UINT_KEY } else { u32::from(u32::from(kind) == SPARSE_TEXTURE_ARRAY_KIND) };
            let lookup = index.checked_mul(2).filter(|&key| key < SPARSE_TEXTURE_CUBE_KEY).map(|key| key | tag)
                .filter(|&key| key != u32::MAX).ok_or("sparse lookup key")?;
            if native_dimension != dimension {
                tracing::debug!(target: "xorcist_gpu::htile_binding", index, dimension, native_dimension,
                    "projected sparse texture dimension");
            }
            let required_support = if u32::from(kind) == SPARSE_TEXTURE_CUBE_KIND {
                D3D12_FORMAT_SUPPORT1_TEXTURECUBE | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE
            } else if held.is_some() && !uint { D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE }
                else { D3D12_FORMAT_SUPPORT1_TEXTURE2D | D3D12_FORMAT_SUPPORT1_SHADER_LOAD };
            if !sampled_formats.entry(native_format).or_insert_with(|| closed::format_support(native, native_format))
                .contains(required_support) { return Err("adapter format support") }
            let copy = if let Some(held) = &held {
                let resource = held.get();
                let at_title_address = crate::resource::at_title_address(resource);
                if at_title_address {
                    let words = match &view {
                        View::Shader(_, Some(words)) => words,
                        View::Placed(false, _, words) => words[..10].try_into().map_err(|_| "placed texture SRV")?,
                        _ => return Err("unclassified texture SRV"),
                    };
                    let (address, bytes) = crate::resource::sparse_texture_srv_extent(resource, words).ok_or("texture placement")?;
                    if !list.track_sparse_texture(address, bytes) { return Err("texture placement proof") }
                }
                let copy = crate::resource::sparse_texture_copy(resource)
                    .map_err(|_| "native texture backing under memory pressure")?.ok_or("native texture backing")?;
                if let Some(sealed) = sealed
                    && !closed::current(sealed, (index, kind), resource, &copy)
                {
                    return Err("sealed texture backing changed before recording");
                }
                let writable = copy.flags() & 7 != 0;
                // Validate the original view: lowering its dimension must
                // preserve the mip range, plane and selected array slices.
                let depth_extent = match &view {
                    View::Shader(_, Some(words)) if matches!(u32::from(kind), SPARSE_TEXTURE_ARRAY_KIND | SPARSE_TEXTURE_KIND)
                        && copy.flags() & 7 == 2 && native_depth_srv(resource).is_some_and(|depth| depth.serial == copy.serial) =>
                        crate::resource::sparse_placed_depth_extent(resource, words, u32::from(kind) == SPARSE_TEXTURE_KIND),
                    _ => None,
                };
                let colour_kind = u32::from(kind) & !SPARSE_TEXTURE_UINT;
                let colour_view = match (&view, copy.flags() & 7, colour_kind) {
                    (View::Shader(_, Some(words)), 1 | 5, SPARSE_TEXTURE_KIND) if !uint => Some(words),
                    (View::Shader(_, Some(words)), 4, SPARSE_TEXTURE_KIND | SPARSE_TEXTURE_ARRAY_KIND) =>
                        Some(words),
                    (View::Placed(false, _, words), 4, SPARSE_TEXTURE_KIND | SPARSE_TEXTURE_ARRAY_KIND) =>
                        words[..10].try_into().ok(),
                    _ => None,
                };
                let colour_extent = colour_view.and_then(|words|
                    crate::resource::sparse_colour_target_srv_extent(resource, words, &copy));
                // A writable address-backed view already proved its whole
                // allocation above. A committed display target needs its own proof.
                if let Some((address, bytes)) = colour_extent
                    && !at_title_address
                    && !list.track_sparse_texture(address, bytes)
                {
                    return Err("colour target placement proof");
                }
                let ordered_extent = depth_extent.or(colour_extent);
                if writable && ordered_extent.is_none() || copy.mapped || copy.aliased_rt.is_some() {
                    #[cfg(feature = "diagnostics")]
                    tracing::debug!(target: "xorcist_gpu::htile_binding", index,
                        guest_backing = ?crate::resource::texture_guest_backing(resource), "sparse texture guest allocation");
                    tracing::debug!(target: "xorcist_gpu::htile_binding", index, kind, serial = copy.serial,
                        flags = format_args!("{:#x}", copy.flags()), mapped = copy.mapped, aliased = copy.aliased_rt.is_some(),
                        address = format_args!("{:#x}", crate::resource::gpu_address(resource)),
                        placement = ?crate::resource::title_texture_placement(resource),
                        desc = ?crate::resource::texture_memory(resource).map(|(_, desc)| desc), "sparse texture backing ownership");
                    return Err("native texture ownership");
                }
                if let Some(extent @ (address, bytes)) = ordered_extent {
                    if !ordered_reads.contains(&extent) { ordered_reads.push(extent); }
                    list.retain_ordered_texture(copy.clone());
                    tracing::debug!(target: "xorcist_gpu::htile_binding", index, serial = copy.serial, native_format,
                        address = format_args!("{address:#x}"), bytes,
                        depth = depth_extent.is_some(), host_list = ?list.list, "retained GPU-produced sparse texture");
                }
                Some(copy)
            } else if sealed.is_some() {
                return Err("sealed texture lost its backing before recording");
            } else { None };
            Ok(Some(((index, kind), lookup, handle, words, view, native_view, held, copy)))
        };
        let incompatible = |view: &View, kind: u8| {
            let dimension = u32::from(kind) & !SPARSE_TEXTURE_UINT;
            let view_dimension = match view {
                View::Shader(_, Some(words)) => D3D12_SRV_DIMENSION(words[1] as i32),
                View::Placed(false, _, words) => D3D12_SRV_DIMENSION(words[1] as i32),
                _ => D3D12_SRV_DIMENSION_UNKNOWN,
            };
            // 2D and 2D-array projections still go through sparse_texture_view.
            // A failure to represent their slice in D3D12 does not make the
            // guest descriptor an incompatible candidate.
            let unrelated_to_2d = matches!(dimension, SPARSE_TEXTURE_KIND | SPARSE_TEXTURE_ARRAY_KIND)
                && matches!(view_dimension, D3D12_SRV_DIMENSION_BUFFER | D3D12_SRV_DIMENSION_TEXTURE1D
                    | D3D12_SRV_DIMENSION_TEXTURE1DARRAY | D3D12_SRV_DIMENSION_TEXTURE2DMS
                    | D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY | D3D12_SRV_DIMENSION_TEXTURE3D
                    | D3D12_SRV_DIMENSION_TEXTURECUBE | D3D12_SRV_DIMENSION_TEXTURECUBEARRAY)
                && !crate::descriptor::sparse_canonical_null_srv(view)
                && !(u32::from(kind) & SPARSE_TEXTURE_UINT != 0 && matches!(view, View::Shader(0, Some(_))));
            matches!(view, View::Constant(..) | View::Unordered(..) | View::Placed(true, ..))
                || matches!(view, View::Placed(false, desc, words)
                    if desc[0] == D3D12_RESOURCE_DIMENSION_BUFFER.0 as u32 || words[10..12] == [0, 0])
                || unrelated_to_2d
                || dimension == SPARSE_TEXTURE_KIND && matches!(view, View::Shader(resource, Some(words))
                    if *resource != 0 && words[1] == D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32
                        && (words[6] != 0 || words[7] > 1)
                        && crate::resource::depth_and_unordered(*resource as This))
                || dimension == SPARSE_TEXTURE_CUBE_KIND
                    && !crate::descriptor::host::bindless_texture_dimension(view, kind) && !crate::descriptor::sparse_canonical_null_srv(view)
        };
        let mut candidates = Vec::with_capacity(reads.len());
        for entry @ &(index, kind) in reads {
            if checked && let Some(handle) = heap.handle(index) {
                let view = crate::descriptor::view(handle);
                let omitted = match &view {
                    Some(view) if incompatible(view, kind) =>
                        Some(crate::descriptor::TableRecord::retain(heap, handle, view)?),
                    None => crate::descriptor::TableRecord::retain_untagged(heap, handle),
                    _ => None,
                };
                if let Some(record) = omitted {
                    // Retain the exact guest record until the GPU check
                    // reports whether the shader actually selected this row.
                    list.defer_native_descriptor(record);
                    tracing::debug!(target: "xorcist_gpu::htile_binding", index, kind, ?view,
                        "left an incompatible or untagged sparse candidate for the ordered shader check");
                    continue;
                }
            }
            if let Some(candidate) = prepare(entry).inspect_err(|reason| report(index, *reason)).ok()? {
                candidates.push(candidate);
            }
        }
        candidates.sort_unstable_by_key(|entry| entry.1);
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("bind.sparse-prepare", &mut mark);
        let count = u32::try_from(candidates.len()).ok()?;
        if count >= 1 << SPARSE_TEXTURE_BITS { return None }
        let observe = observe && count != 0;
        let resident = self.bindless_guard.is_some() && !observe
            && crate::host::sparse_resident::enabled() && crate::host::sparse_resident::fits(candidates.len());
        #[cfg(feature = "diagnostics")]
        let mut observed = Vec::new();
        #[cfg(feature = "diagnostics")]
        let mut residency = self.bindless_guard.as_ref().filter(|guard| guard.captures_residency())
            .map(|guard| (guard, crate::bindless_snapshot::residency::Table {
                heap: host.id(), requested: reads.len(), rows: Vec::with_capacity(candidates.len()),
                source: "new", publish_ns: 0, observed: observe, native_hits: 0,
            }));
        let mut signature = Vec::with_capacity(candidates.len() + 1);
        let mut records = Vec::with_capacity(candidates.len());
        signature.push([count, null_first, u32::from(checked) | (u32::from(observe) << 1)]);
        for ((index, kind), lookup, handle, words, view, native_view, held, copy) in candidates {
            if copy.is_some() { readable_view(list, ResourceType::Srv, &view, None, true); }
            let lease = host.sparse_texture_slot(heap, (index, kind), words, &native_view, copy.as_deref())
                .or_else(|| { report(index, "native descriptor lease"); None })?;
            let slot = lease.first();
            let candidate = self.bindless_guard.as_ref().and_then(|guard| {
                let view = crate::host::sparse_resident::View::candidate(host.id(), &lease, copy.as_deref())?;
                Some((guard, view))
            });
            #[cfg(feature = "diagnostics")]
            if let Some((_, table)) = &mut residency {
                table.native_hits += usize::from(lease.published());
            }
            let resource = copy.as_ref().map(|copy| &copy.texture);
            let record = crate::descriptor::TableRecord::retain_sparse(heap, handle, &view, words, lease, resource)
                .or_else(|| { report(index, "native descriptor changed before publication"); None })?;
            if let Some((guard, view)) = candidate { guard.defer_resident_view(view); }
            #[cfg(feature = "diagnostics")]
            if observe {
                observed.push(crate::bindless_snapshot::SparseUse { index, kind, native_slot: slot, stamp: words,
                    native_format: crate::descriptor::sparse_texture_desc(&native_view)?.0,
                    texture: copy.as_ref().map(|copy| copy.serial),
                });
            }
            #[cfg(feature = "diagnostics")]
            if let Some((_, table)) = &mut residency {
                let ownership = match (&held, &copy) {
                    (Some(held), Some(copy)) if closed::owned(held.get(), copy) => 1,
                    (Some(held), Some(copy)) if crate::resource::at_title_address(held.get()) && copy.flags() & 7 == 0 => 2,
                    (_, Some(copy)) if copy.flags() & 7 != 0 => 3,
                    (_, Some(_)) => 4,
                    (_, None) => 0,
                };
                // Guest index, shader view kind, native slot and format,
                // exact descriptor record, backing serial, ownership class
                // and native resource flags.
                table.rows.push([
                    u64::from(index), u64::from(kind), u64::from(slot),
                    u64::from(crate::descriptor::sparse_texture_desc(&native_view)?.0),
                    u64::from(words[0]), u64::from(words[1]), u64::from(words[2]),
                    copy.as_ref().map_or(0, |copy| copy.serial),
                    ownership, copy.as_ref().map_or(0, |copy| u64::from(copy.flags())),
                ]);
            }
            signature.push([lookup, slot, u32::from(kind)]);
            records.push(record);
            drop(held);
        }
        #[cfg(feature = "diagnostics")]
        let started = residency.as_ref().map(|_| std::time::Instant::now());
        #[cfg(feature = "diagnostics")]
        let mut report_residency = |source| {
            if let (Some((guard, mut table)), Some(started)) = (residency.take(), started) {
                table.source = source;
                table.publish_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                guard.capture_residency_table(table);
            }
        };
        // All the rows still refer to the same leased slots. Texture
        // refreshes above still run at each use, but the table bytes already
        // recorded in this list can serve another draw.
        if !observe && let Some(gpu) = list.matching_sparse_table(heap_at, &signature) {
            #[cfg(feature = "diagnostics")]
            report_residency("local");
            return Some(gpu);
        }
        if resident && let Some(gpu) = crate::host::sparse_resident::lookup(list, host.id(), &signature) {
            for record in records { list.defer_native_descriptor(record); }
            list.note_sparse_table(heap_at, signature, gpu);
            #[cfg(feature = "diagnostics")]
            report_residency("resident");
            return Some(gpu);
        }
        static NEXT_GENERATION: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
        let generation = NEXT_GENERATION.fetch_add(1, Ordering::Relaxed).max(1);
        #[cfg(feature = "diagnostics")]
        if observe {
            self.bindless_guard.as_ref()?.retain_sparse_provenance(list, generation, observed)?;
        }
        let mut rows: Vec<_> = signature.iter().map(|&[a, b, c]| [a, b, c, generation]).collect();
        rows.push(sentinel);
        let bytes = (rows.len() * std::mem::size_of::<[u32; 4]>()) as u64;
        let gpu = if resident {
            let (table, gpu) = crate::host::sparse_resident::record(
                native, list, host.id(), signature.clone(), &rows)?;
            self.bindless_guard.as_ref()?.defer_resident_table(table);
            gpu
        } else if native.unified_memory() {
            // Both allocations would consume the same UMA budget. Like the
            // empty table above, these immutable bytes can be read directly
            // from recording scratch, which survives submission and replay.
            let (gpu, data) = list.scratch(bytes)?;
            // SAFETY: this recording owns the complete scratch range.
            unsafe { std::ptr::copy_nonoverlapping(rows.as_ptr().cast::<u8>(), data, bytes as usize) };
            gpu
        } else {
            let table = list.copy_scratch(bytes)?;
            let (upload, data) = list.upload(native, bytes)?;
            // SAFETY: the recording retains both buffers. The default-heap
            // buffer decays to COMMON when ExecuteCommandLists completes.
            unsafe {
                std::ptr::copy_nonoverlapping(rows.as_ptr().cast::<u8>(), data, bytes as usize);
                list.list.ResourceBarrier(&[crate::host::transition(&table, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
                list.list.CopyBufferRegion(&table, 0, &upload, 0, bytes);
                let shader_read = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                list.list.ResourceBarrier(&[crate::host::transition(&table, D3D12_RESOURCE_STATE_COPY_DEST, shader_read)]);
                table.GetGPUVirtualAddress()
            }
        };
        for record in records {
            list.defer_native_descriptor(record);
        }
        list.note_sparse_table(heap_at, signature, gpu);
        #[cfg(feature = "diagnostics")]
        report_residency("new");
        tracing::debug!(target: "xorcist_gpu::htile_binding", host_list = ?list.list,
            count, generation, "recorded sparse texture descriptor snapshot");
        tracing::trace!(target: "xorcist_gpu::sparse_texture", generation, keys = ?rows[1..rows.len() - 1].iter()
            .map(|r| ((r[0] & !(SPARSE_TEXTURE_UINT_KEY | SPARSE_TEXTURE_CUBE_KEY)) >> 1, r[2])).collect::<Vec<_>>(), "sparse texture keys and dimensions");
        Some(gpu)
    }

    /// Heap-direct reads can have a guest table argument without any entries
    /// in ordinary reflection. Add the proven entries to the existing native
    /// snapshot path when the table lies beyond the mirror.
    fn bindless_table_plan(&self, plan: &TablePlan, user: &[UserData], reads: &[HeapRead]) -> Option<TablePlan> {
        let heap_at = *self.heaps.first()?;
        if heap_at == 0 { return None }
        let heap = crate::descriptor::heap(heap_at as This);
        let host = heap.host()?;
        if host.has_raw_twins() { return None }
        let mut rebound = None;
        for &argument in user {
            if argument.root != RootType::Table || argument.dword != 0 { continue }
            if user.iter().any(|other| other.index != argument.index
                && other.root == RootType::Table && other.slot == argument.slot)
            {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(false).get(usize::from(argument.slot)) else { continue };
            let Some(first) = heap.index(table).filter(|&first| heap.handle(first) == Some(table)) else { continue };
            let entries = || reads.iter().filter_map(|read| {
                let (word, offset) = read.table_entry?;
                (word == argument.index).then_some((offset, read.kind))
            });
            if !entries().any(|(_, kind)| matches!(kind, HeapReadKind::Typed(_)))
                || !entries().any(|(offset, _)| first.checked_add(offset).is_some_and(|slot| slot >= host.count()))
            {
                continue;
            }
            for (offset, kind) in entries() {
                let Some(guest_index) = first.checked_add(offset).filter(|&index| heap.handle(index).is_some()) else {
                    crate::host::fail(format_args!("bindless table access outside guest heap, root={}, base={first}, offset={offset}", argument.slot));
                };
                tracing::trace!(target: "xorcist_gpu::htile_binding", root = argument.slot,
                    guest_index, mirrored_slots = host.count(), ?kind, "planned guest bindless table entry");
                rebound.get_or_insert_with(|| plan.clone()).add_bindless(argument.slot, offset, kind);
            }
        }
        rebound
    }

    fn prepare_bindless_stage(
        &mut self, list: &HostList, compute: bool, tables: (&TablePlan, &[(u8, u32)]), user: &[u32],
        (plan, sparse_reads, dependent, sealed): (Option<&std::sync::Arc<xorcist_shader::emit::bindless::HeapPlan>>,
            &mut std::collections::BTreeSet<(u32, u8)>, bool, bool),
        writes: (&mut Vec<PlacedDrawUavWrite>, &mut Vec<HeapBufferUav>),
    ) -> Result<(), &'static str> {
        let plan = plan.ok_or("bindless access is not proven in emitted shader")?;
        let reads = plan.reads();
        if dependent {
            let (tables, made) = tables;
            let mut rebased = Vec::new();
            for &(root, base) in made {
                let Some(group) = tables.groups.iter().find(|table| table.slot == root) else { continue };
                let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(root)) else { continue };
                rebased.extend(group.by_descriptor.iter().filter_map(|&(offset, _)| {
                    Some(((base / 32).checked_add(offset)?, table.checked_add(u64::from(offset) * 32)?))
                }));
            }
            let constants = rebased.iter().filter_map(|&(slot, _)| Some((slot, self.selector_constants.get(&slot)?.clone()))).collect();
            let raw_views = rebased.iter().filter_map(|&(slot, _)| Some((slot, self.selector_raw_views.get(&slot)?.clone()))).collect();
            let gpu_conditions = !compute && (self.bindless_checkpoint || self.bindless_proof.is_some());
            self.selector_stages.push(crate::bindless_snapshot::SelectorStage {
                user: user.to_vec(), plan: plan.clone(), rebased, constants, raw_views, gpu_conditions,
            });
        }
        self.prepare_mapped_bindless_reads(list, compute, tables, (user, reads, sparse_reads, sealed), writes)
            .ok_or("bindless reads have no exact descriptor admission")
    }

    fn refuse_bindless_stage(&self, list: &HostList, pipeline: &HostPipeline, stage: xorcist_shader::native::HwStage, reason: &str) -> bool {
        tracing::warn!(target: "xorcist_gpu::htile_binding", shaders = %pipeline.name, ?stage,
            depth = format_args!("{:#x}", if self.depth == 0 { 0 } else { crate::resource::gpu_address(self.depth as This) }),
            guest_root = ?self.guest_root_signatures[0].as_ref().and_then(crate::root::Reference::checksum),
            reason, "mapped attachment bindless proof refused at recording");
        if self.bindless_cut && crate::queue::cuts() {
            // Earlier parts of this list may still owe copies and draws.
            list.refuse_mesh(format!("mapped attachment {reason}, shaders={}", pipeline.name));
            return false;
        }
        crate::host::fail(format_args!("mapped attachment {reason}, shaders={}", pipeline.name));
    }

    fn bindless_slot(
        &self, heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap,
        (tables, made): (&TablePlan, &[(u8, u32)]), index: u32, raw: bool, compute: bool,
    ) -> Option<(u32, u64, bool, View)> {
        let slot = host.read_slot(index, raw)?;
        let ordinary = slot < host.count();
        let handle = if ordinary {
            heap.handle(slot)?
        } else {
            // Only a declared entry of a table retained for this command
            // can stand behind an index outside the ordinary heap slots.
            let (root, offset) = made.iter().find_map(|&(root, base)| {
                let offset = slot.checked_sub(base / 32)?;
                let table = tables.groups.iter().find(|table| table.slot == root)?;
                table.entry(offset).map(|_| (root, offset))
            })?;
            let Root::Table(table) = self.roots_ref(compute).get(usize::from(root))? else { return None };
            let handle = table.checked_add(u64::from(offset) * 32)?;
            if heap.handle(heap.index(handle)?)? != handle { return None }
            handle
        };
        Some((slot, handle, ordinary, crate::descriptor::view(handle)?))
    }

    fn prepare_mapped_bindless_reads(
        &mut self, list: &HostList, compute: bool, (tables, made): (&TablePlan, &[(u8, u32)]),
        (user, reads, sparse_reads, sealed): (&[u32], &[HeapRead], &mut std::collections::BTreeSet<(u32, u8)>, bool),
        (table_writes, buffer_writes): (&mut Vec<PlacedDrawUavWrite>, &mut Vec<HeapBufferUav>),
    ) -> Option<()> {
        use xorcist_shader::emit::bindless::{HeapRead, HeapReadKind, IndexDependency, TypedComponent};
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_R32G32_UINT};
        let heap_at = *self.heaps.first()?;
        if heap_at == 0 {
            tracing::warn!(target: "xorcist_gpu::htile_binding", pipeline = self.pipeline,
                ?user, ?made, "bindless access has no bound view heap");
            return None;
        }
        let heap = crate::descriptor::heap(heap_at as This);
        let Some(host) = heap.host() else {
            tracing::warn!(target: "xorcist_gpu::htile_binding", pipeline = self.pipeline, heap = heap_at,
                "bindless access has no native view heap");
            return None;
        };
        let gpu_conditions = !compute && (self.bindless_checkpoint || self.bindless_proof.is_some());
        let binding = |index, raw| self.bindless_slot(heap, host, (tables, made), index, raw, compute);
        let mut sources = Vec::new();
        let resolve = |selector: xorcist_shader::emit::bindless::RawSelectorInput| {
            let (slot, handle, mirrored, view) = binding(selector.descriptor_index, !selector.constant)?;
            tracing::trace!(target: "xorcist_gpu::htile_binding", ?selector, slot,
                handle = format_args!("{handle:#x}"), ?view, mirrored, checkpoint = self.bindless_checkpoint,
                "resolving raw bindless selector for GPU readback");
            if compute || !(self.bindless_checkpoint || self.bindless_proof.is_some()) || !crate::queue::cuts() { return None }
            if mirrored && self.bindless_proof.is_none() && host.mirror(slot, handle, true).as_ref() != Some(&view) { return None }
            if !selector.constant && !mirrored && let Some(view_buffer) = self.selector_raw_views.get(&slot) {
                return crate::bindless_snapshot::Source::resolve_raw_view(selector, heap, handle, &view, view_buffer.clone());
            }
            if selector.constant && !mirrored
            {
                if let Some(constant) = self.selector_constants.get(&slot) {
                    return crate::bindless_snapshot::Source::resolve_constant(selector, heap, Some(slot), handle, &view, constant.clone());
                }
                if !matches!(view, View::Constant(address, _) if crate::gpu_va::is_mapped_domain(address)) { return None }
            }
            crate::bindless_snapshot::Source::resolve(list, selector, heap, slot, handle, &view)
        };
        if self.bindless_proof.is_none() {
            let mut pending = Vec::new();
            let mut seen = std::collections::HashSet::new();
            let mut retained = Vec::new();
            for read in reads {
                if sealed && read.sparse {
                    for input in read.closed_sources(user)? {
                        if seen.insert(input) { retained.push(resolve(input)?); }
                    }
                    continue;
                }
                let Some(selectors) = read.pending_selectors(user, gpu_conditions, |_| None) else {
                    tracing::warn!(target: "xorcist_gpu::htile_binding", ?read, ?user, gpu_conditions,
                        "bindless read condition could not be resolved before readback");
                    return None;
                };
                for selector in selectors {
                    if seen.insert(selector) { pending.push(selector) }
                }
            }
            if !retained.is_empty() { list.retain_selector_sources(retained); }
            if !pending.is_empty() {
                let batch = crate::bindless_snapshot::BATCH_WORDS.saturating_sub(self.bindless_guards.len()).max(1);
                let sources = pending.into_iter().take(batch).map(|selector| {
                    let source = resolve(selector);
                    if source.is_none() {
                        let descriptor = binding(selector.descriptor_index, !selector.constant);
                        tracing::warn!(target: "xorcist_gpu::htile_binding", ?selector, ?descriptor, ?made, checkpoint = self.bindless_checkpoint,
                            "bindless raw selector refused before readback");
                    }
                    source
                }).collect::<Option<Vec<_>>>()?;
                self.bindless_guards.extend(sources);
                return Some(());
            }
        }
        let mut uavs = Vec::new();
        let mut byte_or_slots = Vec::new();
        let mut admit = |read: &HeapRead, heap_index| {
            let raw = matches!(read.kind, HeapReadKind::Raw | HeapReadKind::RawUav);
            let (slot, handle, mirrored, view) = binding(heap_index, raw)?;
            tracing::trace!(target: "xorcist_gpu::htile_binding", kind = ?read.kind, heap_index, slot,
                handle = format_args!("{handle:#x}"), ?view, "mapped attachment bindless read");
            if read.kind.is_texture_uav() {
                if compute || crate::list::thin::on() && !(self.bindless_checkpoint || self.bindless_proof.is_some()) {
                    return None;
                }
                if !crate::descriptor::host::matches_bindless_table_entry(&view, read.kind) { return None; }
                let PlacedDrawUav::Texture { texture, resource, address, bytes, mut words } = PlacedDrawUav::for_view(&view)? else {
                    return None;
                };
                if read.kind == HeapReadKind::Uint64Texture2DUav && words[0] == DXGI_FORMAT_R32G32_FLOAT.0 as u32 {
                    // This index can resolve inside a table already made for
                    // the Draw, even without a proof that rebasing its root
                    // word is safe. Only specialize the Draw's private slot.
                    if mirrored { return None }
                    let PlacedDrawUavWrite::Texture { native_format, record, .. } = table_writes.iter_mut().find(|write| matches!(write,
                        PlacedDrawUavWrite::Texture { texture: retained, slot: native_slot, .. }
                            if *native_slot == slot && retained.serial == texture.serial))? else { return None };
                    let stamp = record.static_stamp()?;
                    if stamp.0 != handle || crate::descriptor::record_at(handle) != Some(stamp.1) { return None }
                    if *native_format == DXGI_FORMAT_R32G32_FLOAT.0 as u32 {
                        words[0] = DXGI_FORMAT_R32G32_UINT.0 as u32;
                        if !host.retained_texture_uav_at(slot, &texture.texture, &words) { return None }
                        let typed = crate::descriptor::TableRecord::retain_showing(heap, handle, &view, slot, &texture.texture)?;
                        if typed.static_stamp() != Some(stamp) { return None }
                        *record = typed;
                        *native_format = words[0];
                        tracing::debug!(target: "xorcist_gpu::htile_binding", slot, handle,
                            "specialized a retained Draw texture UAV for a 64-bit atomic");
                    }
                    if *native_format != DXGI_FORMAT_R32G32_UINT.0 as u32 { return None }
                }
                // Materialise an ordinary slot from the guest record before
                // checking which native resource it shows.
                if mirrored && host.mirror(slot, handle, true).as_ref() != Some(&view) { return None }
                if host.shows(slot, &texture.texture) != Some(true) { return None }
                if read.kind == HeapReadKind::ByteOrTexture2DUav
                    && matches!(&view, View::Unordered(_, 0, Some(words)) if crate::byte_texture::needs_widening(words[0]))
                {
                    if mirrored || self.bindless_proof.is_none() { return None }
                    if !byte_or_slots.contains(&(slot, resource)) { byte_or_slots.push((slot, resource)); }
                }
                if mirrored {
                    if !list.check_stencil_uav_placement(address, bytes) { return None }
                    let record = crate::descriptor::TableRecord::retain_showing(heap, handle, &view, slot, &texture.texture)?;
                    table_writes.push(PlacedDrawUavWrite::Texture { texture, resource, address, bytes, slot, native_format: words[0], record });
                } else if self.bindless_proof.is_some() && !table_writes.iter().any(|write| matches!(write,
                    PlacedDrawUavWrite::Texture { texture: retained, .. } if retained.serial == texture.serial))
                {
                    return None;
                }
                return Some(());
            }
            if mirrored && read.kind.is_uav() {
                if !uavs.iter().any(|(index, kind, _)| *index == slot && *kind == read.kind) {
                    let uav = heap_buffer_uav(heap, host, (slot, handle, true), &view, read.kind)?;
                    if !uav.check(list) { return None }
                    uavs.push((slot, read.kind, uav));
                }
                return Some(());
            }
            if read.kind == HeapReadKind::RawUav {
                // Only a private table entry already prepared for this Draw
                // has an ordered writeback and a backing retained to its fence.
                if mirrored || !host.read_slot_present(slot, true) { return None }
                if self.bindless_proof.is_some() && !crate::descriptor::host::bounded_typed_buffer_uav(&view)
                    .is_some_and(|(address, bytes, _)| retained_buffer_write(table_writes, address, bytes))
                {
                    return None;
                }
                if crate::descriptor::host::matches_bindless_table_entry(&view, read.kind) {
                    return Some(());
                }
                // A raw twin already has its own native index. Without one,
                // only the Draw's private slot can change representation.
                if host.has_raw_twins() {
                    return crate::descriptor::host::bounded_typed_buffer_uav(&view)
                        .is_some_and(|(_, _, desc)| desc.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT)
                        .then_some(());
                }
                if reads.iter().any(|other| other.kind.is_uav() && other.kind != HeapReadKind::RawUav
                    && other.index.evaluate(user).is_none_or(|index| host.read_slot(index, false) == Some(slot)))
                {
                    return None;
                }
                list.defer_native_descriptor(retain_r32_uav_as_raw(heap, host, slot, handle, &view, table_writes)?);
                return Some(());
            }
            if read.kind == HeapReadKind::FormattedUavStore {
                let (address, bytes, _) = crate::descriptor::host::bounded_typed_buffer_uav(&view)?;
                if retained_buffer_write(table_writes, address, bytes) {
                    return (host.read_slot_present(slot, false)
                        && crate::descriptor::host::matches_bindless_table_entry(&view, read.kind)).then_some(());
                }
                if !uavs.iter().any(|(index, kind, _)| *index == slot && *kind == read.kind) {
                    let uav = heap_buffer_uav(heap, host, (slot, handle, false), &view, read.kind)?;
                    if !uav.check(list) { return None }
                    uavs.push((slot, read.kind, uav));
                }
                return Some(());
            }
            if let HeapReadKind::TypedUav { .. } = read.kind {
                // As a raw UAV: only a private table entry prepared for this
                // Draw has its ordered writeback and fence-retained backing.
                let retained = self.bindless_proof.is_none() || crate::descriptor::host::bounded_typed_buffer_uav(&view)
                    .is_some_and(|(address, bytes, _)| retained_buffer_write(table_writes, address, bytes));
                return (retained && !mirrored && host.read_slot_present(slot, false)
                    && crate::descriptor::host::matches_bindless_table_entry(&view, read.kind)).then_some(());
            }
            if matches!(read.kind, HeapReadKind::Typed(_))
                && !crate::descriptor::host::matches_bindless_table_entry(&view, read.kind)
            {
                return None;
            }
            // An explicit empty R32_UINT buffer has no backing. Native raw
            // loads on that same null buffer return zero, including after
            // the private table is rebound for the continuation.
            let empty_buffer = !compute
                && (matches!(read.kind, HeapReadKind::Typed(_)) || read.kind == HeapReadKind::Raw)
                && crate::descriptor::host::empty_typed_buffer_srv(&view);
            let null_typed = read.kind == HeapReadKind::Typed(TypedComponent::FromView)
                && crate::descriptor::canonical_null_1d(&view);
            // An explicit null texture owns a descriptor generation but no
            // resource, so read_slot_present cannot establish its admission.
            let null_texture = matches!(read.kind, HeapReadKind::Texture { dimension }
                if matches!(view, View::Shader(0, Some(_)))
                    && crate::descriptor::host::bindless_texture_dimension(&view, dimension));
            if empty_buffer || null_typed || null_texture
                || (read.kind == HeapReadKind::Constant && view == View::Constant(0, 0))
            {
                list.defer_native_descriptor(crate::descriptor::TableRecord::retain(heap, handle, &view)?);
                let ready = if mirrored { host.mirror(slot, handle, true).as_ref() == Some(&view) }
                    else { host.make_at(slot, &view) };
                if (empty_buffer || null_typed) && ready {
                    tracing::debug!(target: "xorcist_gpu::htile_binding", guest_index = heap.index(handle), native_index = slot,
                        kind = ?read.kind, null_typed, "admitted null binding for a buffer read");
                }
                return ready.then_some(());
            }
            let texture_dimension = match read.kind {
                HeapReadKind::Texture { dimension } => Some(dimension),
                HeapReadKind::UintTexture2D if crate::descriptor::host::matches_bindless_table_entry(&view, read.kind) => Some(2),
                _ => None,
            };
            if let Some(dimension) = texture_dimension {
                if !crate::descriptor::host::is_texture_view(&view) { return None }
                if (read.index.dependency() == IndexDependency::BoundedVarying || self.bindless_proof.is_some())
                    && !crate::descriptor::host::bindless_texture_dimension(&view, dimension)
                {
                    return None;
                }
                if unresolved_mapped_graphics_view(&view) {
                    let (address, bytes, buffer) = stencil_placed_range(&view)?;
                    if buffer { return None }
                    list.check_stencil_section_read(address, bytes, None);
                }
                if mirrored || self.bindless_proof.is_some() {
                    readable(list, ResourceType::Srv, &view);
                }
                if mirrored && host.mirror(slot, handle, true).as_ref() != Some(&view) { return None }
                if self.bindless_proof.is_some() {
                    let placed = crate::descriptor::host::placed_texture(&view);
                    let View::Shader(resource, _) = placed.as_ref().unwrap_or(&view) else { return None };
                    let texture = crate::resource::host_copy(*resource as This)?;
                    list.defer_native_descriptor(crate::descriptor::TableRecord::retain_showing(
                        heap, handle, &view, slot, &texture.texture,
                    )?);
                } else if mirrored {
                    list.defer_native_descriptor(crate::descriptor::TableRecord::retain(heap, handle, &view)?);
                }
                if !host.read_slot_present(slot, false) { return None }
                return Some(());
            }
            let (kind, address, bytes) = match &view {
                View::Constant(address, bytes) if !matches!(read.kind, HeapReadKind::Typed(_)) => (ResourceType::Cbv, *address, u64::from(*bytes)),
                _ if read.kind != HeapReadKind::Constant && view_kind(&view) == Some(ResourceType::Srv) => {
                    let (address, bytes) = crate::descriptor::host::buffer_range(&view)?;
                    (ResourceType::Srv, address, bytes)
                }
                _ => return None,
            };
            if !crate::gpu_va::is_mapped_domain(address) {
                list.check_stencil_section_read(address, bytes, None);
            }
            if mirrored {
                list.defer_native_descriptor(crate::descriptor::TableRecord::retain(heap, handle, &view)?);
                readable(list, kind, &view);
                if host.mirror(slot, handle, true).as_ref() != Some(&view) {
                    return None;
                }
            }
            if !host.read_slot_present(slot, raw) && (mirrored || !self.selector_raw_views.contains_key(&slot)) {
                return None;
            }
            Some(())
        };
        let mut words = std::collections::HashMap::new();
        let mut fetch = |input| {
            if let Some(&value) = words.get(&input) { return Some(value) }
            let proof = self.bindless_proof.as_ref()?;
            let source = resolve(input)?;
            let value = proof.resolve(&source)?;
            sources.push(source);
            words.insert(input, value);
            Some(value)
        };
        for read in reads {
            if sealed && read.sparse { continue }
            let Some(used) = read.is_used_with(user, gpu_conditions, &mut fetch) else {
                tracing::warn!(target: "xorcist_gpu::htile_binding", ?read, gpu_conditions, "bindless read condition could not be evaluated");
                return None;
            };
            if !used { continue }
            // Cube lowering uses the sparse table only inside a checked
            // continuation. Otherwise the shader reads the native heap.
            let checked_cube = matches!(read.kind, HeapReadKind::Texture { dimension }
                if u32::from(dimension) == xorcist_shader::emit::SPARSE_TEXTURE_CUBE_KIND);
            let sparse = read.sparse && !compute && (!checked_cube || self.bindless_guard.is_some());
            let mut check = |heap_index| {
                if sparse {
                    use xorcist_shader::emit::{SPARSE_TEXTURE_KIND, SPARSE_TEXTURE_UINT};
                    let kind = match read.kind {
                        HeapReadKind::Texture { dimension } => dimension,
                        HeapReadKind::UintTexture2D => (SPARSE_TEXTURE_KIND | SPARSE_TEXTURE_UINT) as u8,
                        _ => return None,
                    };
                    sparse_reads.insert((heap_index, kind));
                    return Some(());
                }
                let allowed = admit(read, heap_index);
                if allowed.is_none() {
                    let raw = matches!(read.kind, HeapReadKind::Raw | HeapReadKind::RawUav);
                    let descriptor = binding(heap_index, raw);
                    let texture_uav = descriptor.as_ref().and_then(|(slot, _, _, view)| {
                        if !read.kind.is_texture_uav() { return None }
                        let View::Unordered(resource, ..) = view else { return None };
                        let resource = *resource as This;
                        let native = crate::resource::made_copy(resource).map(|copy| {
                            // SAFETY: the retained copy holds a live native resource.
                            (unsafe { copy.texture.GetDesc() }, host.shows(*slot, &copy.texture))
                        });
                        Some((crate::resource::texture_memory(resource), crate::resource::mapped_texture(resource).is_some(),
                            PlacedDrawUav::texture_extent(view), native))
                    });
                    tracing::warn!(target: "xorcist_gpu::htile_binding", kind = ?read.kind, heap_index,
                        dependency = ?read.index.dependency(), table_entry = ?read.table_entry,
                        raw, raw_twins = host.has_raw_twins(), ?descriptor, ?texture_uav,
                        retained_tables = ?made, "bindless heap index refused");
                }
                allowed
            };
            if let Some(heap_index) = read.index.evaluate_with(user, &mut fetch) {
                check(heap_index)?;
            } else if read.index.dependency() == IndexDependency::BoundedVarying {
                // This path prepares every candidate and retains its
                // descriptor through the normal native access plan.
                let limit = if sparse { (1 << xorcist_shader::emit::SPARSE_TEXTURE_BITS) - 1 } else { 64 };
                let Some(candidates) = read.index.bounded_candidates_with(user, limit, &mut fetch) else {
                    tracing::warn!(target: "xorcist_gpu::htile_binding", ?read, limit,
                        "bindless index could not be resolved within the candidate limit");
                    return None;
                };
                for heap_index in candidates {
                    check(heap_index)?;
                }
            } else {
                tracing::warn!(target: "xorcist_gpu::htile_binding", ?read, "bindless index could not be evaluated");
                return None;
            }
        }
        buffer_writes.extend(uavs.into_iter().map(|(_, _, uav)| uav));
        self.byte_or_slots.extend(byte_or_slots);
        self.bindless_guards.extend(sources);
        Some(())
    }

    /// Record the table inputs before any upload rejects the binding.
    /// The report describes declared accesses, including shader branches
    /// that might not execute. Constants are observations of the CPU view.
    #[cfg(feature = "diagnostics")]
    fn trace_htile_bindings(&self, p: &HostPipeline, compute: bool) {
        use crate::descriptor::View;
        let roots = self.roots_ref(compute);
        for stage in &p.stages {
            let translated = stage.translated();
            let entries = || translated.used.iter().filter(|entry| entry.root == RootType::Table)
                .filter_map(|entry| {
                    let Root::Table(base) = roots.get(usize::from(entry.slot))? else { return None };
                    let handle = base.checked_add(u64::from(entry.table_offset_dwords) * 4)?;
                    Some((entry, handle, crate::descriptor::view(handle)?))
                });
            let physical = |view: &View| matches!(view, View::Shader(resource, _)
                if crate::resource::is_resource(*resource as This) && crate::resource::mapped_htile(*resource as This));
            if !entries().any(|(_, _, view)| physical(&view)) {
                continue;
            }
            for (entry, handle, view) in entries() {
                let address = match view {
                    View::Shader(resource, _) if crate::resource::is_resource(resource as This) =>
                        Some(crate::resource::gpu_address(resource as This)),
                    View::Constant(address, _) => Some(address),
                    _ => None,
                };
                let mut bytes = [0u8; 32];
                let constants: Option<[u32; 8]> = match view {
                    View::Constant(address, size) if size >= 32 =>
                        crate::host::read_into(address as *const u8, &mut bytes).then(|| {
                            std::array::from_fn(|word| {
                                let at = word * 4;
                                u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
                            })
                        }),
                    _ => None,
                };
                tracing::trace!(target: "xorcist_gpu::htile_binding",
                    pipeline = %p.name, shader = %stage.shader.hash, root = entry.slot,
                    table_byte_offset = entry.table_offset_dwords * 4, kind = ?entry.kind,
                    handle = format_args!("{handle:#x}"), ?address, ?view, ?constants,
                    "shader table admission");
            }
        }
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `XORCIST_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`XORCIST_ROOT_UAV_MB` sets a limit for all three).
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        if let Some(address) = address.filter(|&address| crate::gpu_va::is_mapped_domain(address)) {
            return self.root_native_uav(list, address, param, compute, writes);
        }
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("XORCIST_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let find = |a: u64| {
            let s = crate::shadow::find(a, 1)?;
            // SAFETY: a live buffer.
            let flags = unsafe { s.buffer.GetDesc() }.Flags;
            if flags.0 & UNORDERED == 0 {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let pipeline = self.pipeline;
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            s.refresh_wide(list, a, len);
            if writes {
                s.shader_writes(list, a, len, pipeline);
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            ready(a, &s);
            // From the 16 bytes below: the shader adds the rest.
            // SAFETY: a live buffer.
            let base = unsafe { s.buffer.GetGPUVirtualAddress() };
            let gpu = base + ((s.gpu(a) - base) & !15);
            // SAFETY: an open list; the address is in a live buffer.
            unsafe {
                if compute {
                    list.list.SetComputeRootUnorderedAccessView(param, gpu);
                } else {
                    list.list.SetGraphicsRootUnorderedAccessView(param, gpu);
                }
            }
            return true;
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0));
        let index = if let Some(&(index, ref shadow)) = self.root_uav_slots.get(&key) {
            if let Some((a, s)) = address.zip(shadow.as_ref()) {
                ready(a, s);
            }
            index
        } else {
            let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
            let Some(index) = host.dynamic_table(1).or_else(|| unparked_room(key.0, host, 1)).or_else(|| {
                crate::host::settle_for_fence();
                host.dynamic(1)
            }) else {
                return false;
            };
            self.dynamic.push((key.0, host.id(), index, 1));
            if let Some((a, s)) = &shadow {
                // SAFETY: a live buffer.
                let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                let offset = s.gpu(*a) - base;
                // Raw views start on 16 bytes: from the 16 bytes
                // below, and the shader adds the rest to its offsets
                // (`xorcist_shader::emit::USER_VIEW_BIAS`). (An address
                // not on 16 bytes got a null view at first: the
                // builder's counters are at such addresses.)
                let bias = offset & 15;
                host.raw_uav_at(index, &s.buffer, offset - bias, s.left(*a).min(limit) + bias);
                ready(*a, s);
            } else {
                host.null_raw_uav_at(index);
            }
            self.root_uav_slots
                .insert(key, (index, shadow.map(|(_, s)| s)));
            index
        };
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    fn root_native_uav(&mut self, list: &HostList, address: u64, param: u32, compute: bool, writes: bool) -> bool {
        let (region, offset) = crate::gpu_va::resolve(address, 1).filter(|(region, _)| region.unordered())
            .unwrap_or_else(|| crate::host::fail(format_args!("root UAV has no writable reservation at {address:#x}")));
        let buffer = region.buffer().unwrap();
        let aligned = offset & !15;
        let bytes = region.size() - aligned;
        // SAFETY: the live buffer is held through the entire submission below.
        unsafe {
            if crate::pipeline::host::bounded_root_srvs() {
                let Some(heap) = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This)) else {
                    crate::host::fail(format_args!("native root UAV needs a bound descriptor heap"));
                };
                let host = heap.host().unwrap();
                let key = (std::ptr::from_ref(heap) as usize, address);
                let index = if let Some(&(index, _)) = self.root_uav_slots.get(&key) {
                    index
                } else {
                    let index = host.dynamic_table(1).or_else(|| unparked_room(key.0, host, 1))
                        .unwrap_or_else(|| crate::host::fail(format_args!("native root UAV descriptor heap is full")));
                    host.raw_uav_at(index, buffer, aligned, bytes);
                    self.dynamic.push((key.0, host.id(), index, 1));
                    self.root_uav_slots.insert(key, (index, None));
                    index
                };
                let handle = host.gpu_handle(index);
                if compute {
                    list.list.SetComputeRootDescriptorTable(param, handle);
                } else {
                    list.list.SetGraphicsRootDescriptorTable(param, handle);
                }
            } else {
                let gpu = buffer.GetGPUVirtualAddress() + aligned;
                if compute {
                    list.list.SetComputeRootUnorderedAccessView(param, gpu);
                } else {
                    list.list.SetGraphicsRootUnorderedAccessView(param, gpu);
                }
            }
        }
        if writes {
            list.defer_native_write(crate::gpu_va::GpuWrite { target: region, offset: aligned, bytes, stores: None, htile: None });
        } else {
            list.defer_native_read(crate::gpu_va::GpuRead { target: region, offset: aligned, bytes });
        }
        true
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> bool {
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return false;
        };
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (
            std::ptr::from_ref(heap) as usize,
            address.unwrap_or(0) | u64::from(biased) << 63,
        );
        let index = if let Some((index, shadow)) = self.root_srv_slots.get(&key).map(|(i, s)| (*i, s.clone())) {
            // As for root descriptors (`root_view`): all that is left of the
            // buffer is brought up to date. The first 1 MiB only left what lay
            // past it stale (most mesh vertex streams reach further).
            if let Some((a, s)) = address.zip(shadow.as_ref()) {
                list.check_stencil_root_read(s, a, s.left(a));
                self.refresh_tail(list, s, a);
            } else if let Some(address) = address.filter(|&address| list.checks_stencil_root_reads() && raw_cpu_xmem(address, 1)) {
                crate::host::fail(format_args!("mapped stencil Draw cannot retain legacy root SRV at {address:#x}"));
            }
            index
        } else {
            let shadow = address.and_then(|a| crate::shadow::find(a, 1).map(|s| (a, s)));
            if shadow.is_none()
                && let Some(address) = address.filter(|&address| list.checks_stencil_root_reads() && raw_cpu_xmem(address, 1))
            {
                crate::host::fail(format_args!("mapped stencil Draw cannot retain legacy root SRV at {address:#x}"));
            }
            let Some(index) = host.dynamic_table(1).or_else(|| unparked_room(key.0, host, 1)).or_else(|| {
                crate::host::settle_for_fence();
                host.dynamic(1)
            }) else {
                return false;
            };
            self.dynamic.push((key.0, host.id(), index, 1));
            match &shadow {
                Some((a, s)) => {
                    list.check_stencil_root_read(s, *a, s.left(*a));
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    let offset = s.gpu(*a) - base;
                    if biased {
                        // From the 16 bytes below; the shader adds the
                        // rest (`xorcist_shader::emit::USER_VIEW_BIAS`).
                        let bias = offset & 15;
                        host.raw_at(index, &s.buffer, offset - bias, s.left(*a) + bias);
                    } else if offset.is_multiple_of(16) {
                        host.raw_at(index, &s.buffer, offset, s.left(*a));
                    } else {
                        // Raw views start on 16 bytes; one from the
                        // aligned start would shift every read.
                        once!(
                            address = format_args!("{a:#x}"),
                            "a root SRV not on 16 bytes reads zeros"
                        );
                        host.null_raw_at(index);
                    }
                    self.refresh_tail(list, s, *a);
                }
                None => host.null_raw_at(index),
            }
            self.root_srv_slots
                .insert(key, (index, shadow.map(|(_, s)| s)));
            index
        };
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    /// [`root_view`], or what it gave for the same view earlier in the list
    /// when nothing it looks at has moved since (`root_views`). Draws mostly
    /// bind the root views the draw before bound.
    fn root_view(&mut self, list: &HostList, address: u64, srv: bool) -> Option<u64> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if list.checks_stencil_root_reads() {
            let view = root_view(list, address, srv);
            if view.is_none() && raw_cpu_xmem(address, 1) {
                crate::host::fail(format_args!("mapped stencil Draw cannot retain legacy root view at {address:#x}, srv={srv}"));
            }
            return view;
        }
        if !*ON.get_or_init(|| crate::switch::on("XORCIST_ROOT_SAME")) {
            return root_view(list, address, srv);
        }
        let key = (address, u64::from(srv));
        let at = (list.epoch(), crate::shadow::changes());
        if let Some(&(epoch, changes, gpu, _len)) = self.root_views.get(&key)
            && (epoch, changes) == at
        {
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::add(crate::copystat::C::RootSameHit, 1);
                crate::book::root(gpu, _len);
            }
            return Some(gpu);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::RootSameMiss, 1);
        let (gpu, len) = root_view_len(list, address, srv)?;
        if let Some(len) = len {
            self.root_views.insert(key, (at.0, at.1, gpu, len));
        }
        Some(gpu)
    }

    /// Brings a host copy up to date from `address` to its end for a root
    /// SRV table, less what an earlier tail of the list since its last
    /// title write already asked for (`root_tails`). With
    /// `XORCIST_ROOT_TAILS` unset every one is asked in full, as before.
    fn refresh_tail(&mut self, list: &HostList, s: &std::sync::Arc<crate::shadow::Shadow>, address: u64) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let left = s.left(address);
        if !*ON.get_or_init(|| crate::switch::on("XORCIST_ROOT_TAILS")) {
            s.refresh_wide(list, address, left);
            return;
        }
        let epoch = list.epoch();
        let low = match self.root_tails.get(&(std::sync::Arc::as_ptr(s) as usize)) {
            Some(&(e, low)) if e == epoch => low,
            _ => u64::MAX,
        };
        let len = left.min(low.saturating_sub(address));
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::RootTailAsked, left);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::RootTailCovered, left - len);
        if len > 0 {
            s.refresh_wide(list, address, len);
            self.root_tails.insert(std::sync::Arc::as_ptr(s) as usize, (epoch, address));
        }
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // `XORCIST_KEEP_SHOWN=3`: texture slots written since the frame's
        // pass get theirs now, before this draw reads them
        // (`HostHeap::hurry_pass`).
        if let Some(_pass) = host.hurry_pass(crate::frame::current()) {
            let _ = self.heap_textures(list, heap, host, None);
        }
        // Stride buffers have aligned GPU addresses. Tag the list key so it
        // is distinct from aligned guest resource pointers.
        if !list.first_use(gpu as usize | 1) {
            return Some(gpu);
        }
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        let frame = crate::frame::current();
        if host.buffer_frame.swap(frame, Ordering::Relaxed) == frame {
            return Some(gpu);
        }
        let started = std::time::Instant::now();
        let mut stage = crate::timeline::span("the heap pass: begun, or done here");
        if crate::host::aside::on() && !crate::host::serial_heap_preparation() {
            let at = std::ptr::from_ref(heap) as usize;
            list.refreshes_coming(move || {
                crate::descriptor::with_heap(at, |heap| {
                    // The list retains the original stride buffer. A newly
                    // allocated heap at the same CPU address has another one.
                    heap.host().filter(|h| h.strides_gpu() == Some(gpu)).map(|h| heap_buffer_pass(heap, h, frame))
                })
                    .flatten()
                    .unwrap_or_default()
            });
        } else {
            for (shadow, from, to) in heap_buffer_pass(heap, host, frame) {
                // (`crate::winreads` counted the pass's views, one by one.)
                shadow.refresh_counted(list, from, to - from);
            }
        }
        #[cfg(feature = "diagnostics")]
        let refreshed = std::time::Instant::now();
        stage.next("the heap pass: textures");
        let pass = host.texture_pass_guard();
        let _ = self.heap_textures(list, heap, host, None);
        drop(pass);
        stage.end();
        #[cfg(feature = "diagnostics")]
        HEAP_SPLIT[2].fetch_add(refreshed.elapsed().as_nanos() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        crate::cores::log::note(crate::cores::log::HEAP, started.elapsed().as_micros() as u64);
        Some(gpu)
    }

    /// The GPU address of the bound view heap's stride/kind table without
    /// running the bindless heap buffer/texture sweep (for shaders that only
    /// inspect descriptors already mirrored via their descriptor tables).
    fn heap_strides(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // Tag bit 1 (distinct from `heap_buffers`'s `| 1` and aligned guest pointers).
        if list.first_use(gpu as usize | 2)
            && let Some(buffer) = host.strides_buffer()
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// For a shader that picks views from the view heap by an index it
    /// computes, when its emitted DXIL proves every heap access
    /// ([`xorcist_shader::emit::bindless::prove`]) and each index evaluates
    /// from root data or to a bounded set of candidates: exactly those slots
    /// are made and brought up to date as a table's entries are
    /// ([`prepare_heap_slot`]), with unordered writes written back in order,
    /// instead of every buffer view of the heap ([`State::heap_buffers`]).
    /// `Err` names why the whole heap is prepared for this stage instead.
    fn exact_heap_reads(
        &self, list: &HostList, tables: (&TablePlan, &[(u8, u32)]),
        reads: Option<&[xorcist_shader::emit::bindless::HeapRead]>, user: &[u32], compute: bool,
    ) -> Result<(), &'static str> {
        use xorcist_shader::emit::bindless::{HeapReadKind, IndexDependency};
        if !crate::toggled!("XORCIST_BINDLESS_SELECTIVE") { return Err("selective preparation disabled") }
        let reads = reads.ok_or("heap access is not proven in the emitted shader")?;
        let heap = self.heaps.iter().filter(|&&h| h != 0).map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers()).ok_or("no view heap is set")?;
        let host = heap.host().ok_or("the view heap has no host heap")?;
        let strict_attachment = list.checks_bindless_attachment_reads();
        let structured_twin = |ordinary, kind, view: &View| ordinary && !strict_attachment
            && kind == HeapReadKind::Raw && host.has_raw_twins()
            && crate::descriptor::host::structured_srv_for_raw_twin(view);
        let mut slots: Vec<(u32, u64, bool, View, HeapReadKind)> = Vec::new();
        let mut resolve = |read: &HeapRead| -> Result<(), &'static str> {
            if read.sparse { return Err("a sparse texture read is indexed through its own table") }
            if !read.is_used(user).ok_or("a read's condition depends on GPU values")? { return Ok(()) }
            let indices = match read.index.evaluate(user) {
                Some(index) => vec![index],
                None if read.index.dependency() == IndexDependency::BoundedVarying => {
                    // Trying a larger finite domain is still much smaller than a
                    // full sweep. No partially enumerated set can be admitted.
                    let Some(candidates) = read.index.bounded_candidates(user, 256) else {
                        if crate::shadow::burst::enabled() {
                            static FIRST_UNRESOLVED: std::sync::Once = std::sync::Once::new();
                            FIRST_UNRESOLVED.call_once(|| tracing::info!(frame = crate::frame::current(),
                                ?read, "first selective heap index without finite candidates"));
                        }
                        return Err("a varying index has no bounded candidates");
                    };
                    candidates
                }
                None => return Err("an index depends on GPU values"),
            };
            let raw = matches!(read.kind, HeapReadKind::Raw | HeapReadKind::RawUav);
            for heap_index in indices {
                let (slot, handle, ordinary, view) = self.bindless_slot(heap, host, tables, heap_index, raw, compute)
                    .ok_or("an index has no matching guest descriptor")?;
                let matches = if read.kind.is_uav() {
                    matches_heap_uav(host, &view, read.kind)
                } else {
                    crate::descriptor::host::matches_bindless_table_entry(&view, read.kind)
                };
                if !matches && !structured_twin(ordinary, read.kind, &view) {
                    if crate::shadow::burst::enabled() {
                        static FIRST_MISMATCH: std::sync::Once = std::sync::Once::new();
                        FIRST_MISMATCH.call_once(|| tracing::info!(frame = crate::frame::current(),
                            heap_index, slot, ordinary, expected = ?read.kind, ?view,
                            has_raw_twins = host.has_raw_twins(), "first selective heap descriptor class mismatch"));
                    }
                    return Err("an index names a view of another kind than the shader reads");
                }
                if !slots.iter().any(|s| s.0 == slot && s.4 == read.kind) {
                    slots.push((slot, handle, ordinary, view, read.kind));
                }
            }
            Ok(())
        };
        let mut fallback = None;
        for read in reads {
            if let Err(reason) = resolve(read) {
                fallback.get_or_insert(reason);
            }
        }
        // A whole-heap refresh can cover an unresolved read, but cannot
        // publish the bytes of a known UAV. Record its own ordered write
        // even if another access in this stage needs the sweep.
        if !strict_attachment {
            for (slot, handle, ordinary, view, kind) in slots.iter().filter(|slot| slot.4.is_uav()) {
                if let Some(uav) = heap_buffer_uav(heap, host, (*slot, *handle, *ordinary), view, *kind)
                    .filter(|uav| uav.check(list))
                {
                    uav.prepare(list);
                } else {
                    fallback.get_or_insert("a heap UAV has no proven writable backing");
                }
            }
        }
        if let Some(reason) = fallback { return Err(reason) }
        let mut batch = crate::descriptor::host::QueueFlusher::new(host);
        for (slot, handle, ordinary, view, kind) in slots {
            if structured_twin(ordinary, kind, &view) {
                if prepare_structured_raw_twin(list, heap, host, slot, handle, &view).is_none() {
                    return Err("a structured raw twin has no exact readable backing");
                }
                continue;
            }
            let raw = matches!(kind, HeapReadKind::Raw | HeapReadKind::RawUav);
            let resource = if kind == HeapReadKind::Constant { ResourceType::Cbv } else { ResourceType::Srv };
            if ordinary && !kind.is_uav()
                && prepare_heap_slot(list, heap, host, &mut batch, (slot, handle), resource).as_ref() != Some(&view)
            {
                return Err("a slot changed while it was prepared");
            }
            if !host.read_slot_present(slot, raw) { return Err("a slot has no host view") }
        }
        Ok(())
    }

    /// Ensures textures claimed by background copy-queue uploads
    /// (`XORCIST_UPLOAD_AHEAD=1`) or deferred behind the `neutral()` gray
    /// stand-in (`XORCIST_SHOW_AFTER=1` / `shows_other`) have finished
    /// uploading and flipped to their real descriptors before a one-shot
    /// decoration bake draw samples them.
    fn flush_for_bake(
        &self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        mut sync: Option<&mut BakeSync>,
    ) {
        static RESCUED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
        let drained = crate::texture::ahead::drain();
        let mut settled = false;
        let mut flipped = 0usize;
        for _ in 0..4 {
            let need_settle = host.needs_gpu_settle_for_bake();
            if need_settle {
                settled = true;
                crate::host::settle_for_fence();
            }
            flipped += host.texture_views_remade();
            flipped += host.texture_slots_flip();
            if !need_settle || !host.needs_gpu_settle_for_bake() {
                break;
            }
        }
        let pending = host.take_pending_list_flips();
        let mut promoted = 0usize;
        if !pending.is_empty() {
            let this_list = (std::ptr::from_ref(list) as usize, list.epoch());
            let sampled = UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 0,
            };
            for item in pending {
                let (origin, index, handle, key) = (item.origin, item.index(), item.handle(), item.key());
                if !host.slot_still_at(handle, key) {
                    continue;
                }
                let Some(view) = crate::descriptor::view(handle) else {
                    continue;
                };
                if let View::Placed(_, resource, desc) = &view {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                    if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                        host.restore_pending_list_flip(item);
                        continue;
                    }
                }
                if sync.is_some() || origin != this_list {
                    let placed = crate::descriptor::host::placed_texture(&view);
                    if let Some(&View::Shader(resource, _)) = placed.as_ref().or(Some(&view)) {
                        let resource = resource as This;
                        let Ok(texture) = crate::resource::host_resource_for_upload(resource) else {
                            host.restore_pending_list_flip(item);
                            continue;
                        };
                        let title_fills = texture.is_some_and(crate::texture::title_written);
                        let first = match (&placed, &view) {
                            (Some(_), View::Placed(_, _, desc)) => crate::resource::first_mip(desc),
                            _ => 0,
                        };
                        if let (Some(sync), Some(copy)) = (sync.as_deref_mut(), crate::resource::host_copy(resource)) {
                            sync.keep.push(copy);
                        }
                        if title_fills
                            && !crate::texture::ahead::there(resource)
                            && (sync.is_some() || !crate::texture::unchanged(resource, first))
                        {
                            let was_staged = crate::texture::is_staged(resource);
                            let _ = crate::residency::take_staging_deferred();
                            readable(list, sampled.kind, &view);
                            let failed = crate::residency::take_staging_deferred() || crate::residency::upload_refused();
                            if !was_staged {
                                crate::texture::unstage(resource);
                            }
                            if failed {
                                host.restore_pending_list_flip(item);
                                continue;
                            }
                        }
                    }
                }
                if let Some(sync) = sync.as_deref_mut() {
                    sync.publish.push((index, handle, key));
                } else {
                    let _ = host.mirror(index, handle, true);
                }
                promoted += 1;
            }
        }
        if drained > 0 || settled || flipped > 0 || promoted > 0 {
            let n = RESCUED[0].fetch_add(1, Ordering::Relaxed) + 1;
            let all_drained = RESCUED[1].fetch_add(drained as u64, Ordering::Relaxed) + drained as u64;
            let all_flipped = RESCUED[2].fetch_add(flipped as u64, Ordering::Relaxed) + flipped as u64;
            let all_promoted = RESCUED[3].fetch_add(promoted as u64, Ordering::Relaxed) + promoted as u64;
            if n.is_power_of_two() {
                tracing::info!(
                    frame = crate::frame::current(),
                    flushes = n,
                    drained_ahead = all_drained,
                    flipped = all_flipped,
                    promoted_from_lists = all_promoted,
                    settled,
                    "flushed deferred texture stand-ins before decoration bake"
                );
            }
        }
    }

    /// Whether a graphics draw is a one-shot texture compositor / decoration
    /// bake whose bindless texture inputs must be flushed and up to date
    /// before recording the draw. Matches known bake pixel/geometry shaders
    /// and structurally detects depth-less 4+ MRT square atlas bakes
    /// (`>= 512x512`) so unseen NPC/head/clothing shader permutations never
    /// bake `neutral()` or `null` stand-ins into permanent ped textures.
    fn is_bake_draw(&self, p: &HostPipeline) -> bool {
        if p.stages.iter().any(|s| bake_shader(&s.shader)) {
            return true;
        }
        self.depth == 0
            && self.targets.len() >= 4
            && self
                .targets
                .first()
                .and_then(|&t| crate::resource::texture_kind(t as This))
                .is_some_and(|(w, h, _)| w >= 512 && w == u64::from(h))
    }

    /// The title slots a draw of the title's bake can pick textures from.
    ///
    /// The bake programs (`PS_BakeDecorations_*`, `PS_DecorationBlend_*`,
    /// from their native code) name no texture in a table: the skin's own
    /// texture is the heap slot at byte 0x20 of the constants at table 1,
    /// and each decoration's textures are slots named in its record of the
    /// structured buffer at table 1 (304 bytes a record), the records from
    /// the one the constants hold at 0x78 to the one at 0x7c. So: every
    /// word of the draw's constants (root and table) and of the records of
    /// its buffers that is the number of a slot holding a texture view. The
    /// records of a buffer are those the constants' words at 0x78 and 0x7c
    /// name when they make a range of a few records inside it; else its
    /// first 64 KiB. A word that is a slot number by chance costs one look
    /// at that texture's memory (and its upload if the card's copy is not
    /// what that memory holds).
    fn bake_sources(&self, p: &HostPipeline, heap: &crate::descriptor::Heap) -> Vec<u32> {
        const MOST_BYTES: u64 = 64 << 10;
        let read = |address: u64, len: u64, words: &mut Vec<u32>| {
            let mut bytes = vec![0u8; (len.min(MOST_BYTES) as usize) & !3];
            if !bytes.is_empty() && crate::host::read_into(address as *const u8, &mut bytes) {
                words.extend(bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])));
            }
        };
        let roots = self.roots_ref(false);
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = roots.get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut words = Vec::new();
        // (Vertex or mesh stage, then the pixel stage: the one that samples.)
        let last = p.stages.len().saturating_sub(1);
        for (i, stage) in p.stages.iter().enumerate() {
            let t = stage.translated();
            // Constants first: they say which records the buffers' are.
            let mut range = None;
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Cbv) {
                let Some(View::Constant(address, size)) = entry(u.slot, u.table_offset_dwords) else {
                    continue;
                };
                let from = words.len();
                read(address, u64::from(size), &mut words);
                range = bake_record_range(&words[from..]).or(range);
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Constants) {
                if let Some(Root::Constants(constants)) = roots.get(usize::from(u.slot)) {
                    words.extend_from_slice(constants);
                }
            }
            // The pixel stage's buffers alone: a mesh stage's are vertices and
            // meshlets, whose small integers would name slots by the hundred.
            if i != last {
                continue;
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Srv) {
                let Some((address, len)) = entry(u.slot, u.table_offset_dwords)
                    .as_ref()
                    .and_then(crate::descriptor::host::buffer_range)
                else {
                    continue;
                };
                let stride = u64::from(u.stride);
                match range {
                    Some((first, end)) if stride > 0 && u64::from(end) * stride <= len => {
                        let at = u64::from(first) * stride;
                        read(address + at, u64::from(end - first) * stride, &mut words);
                    }
                    _ => read(address, len, &mut words),
                }
            }
        }
        // (Not a null view: slot 1 and others hold views of no resource,
        // which small numbers among the words name all the time; they were
        // the "failed" sources of the first runs, 588 of 3,720.)
        bake_candidates(words, |w| {
            heap.handle(w).and_then(crate::descriptor::view).as_ref().is_some_and(|view| {
                crate::descriptor::host::is_texture_view(view) && !matches!(view, View::Shader(0, _))
            })
        })
    }

    /// Before a draw of the title's bake: every slot it can pick a texture
    /// from ([`State::bake_sources`]) shows that texture as title memory
    /// holds it now, whatever the pass over the queue got to. That pass
    /// serves due slots newest write first within a budget, refuses new
    /// host copies while the card has no room (and holds such slots back
    /// for about four seconds), and does not look at a slot it served
    /// before unless something told of a change: a bake that ran with one
    /// of its sources missed baked that slot's stand-in (another texture of
    /// the same kind, `XORCIST_KEEP_SHOWN`) or the texture's old bytes, for
    /// good. Here, a source whose host slot is not made from its present
    /// view, or whose host copy was not filled from the bytes its memory
    /// holds now (`crate::texture::unchanged`), is uploaded on `list` (the
    /// bake's own, run before the bake) whatever the card's room and the
    /// pass's budget, and published with the others in `sync`. Returns
    /// the counts for the line ([`BAKE_SOURCES`]). `XORCIST_BAKE_SOURCES=0`:
    /// not done (only the pass, as before).
    fn bring_bake_sources(
        &self,
        list: &HostList,
        p: &HostPipeline,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        sync: &mut BakeSync,
    ) -> Option<[u64; BAKE_SOURCE_COUNTS]> {
        if !bake_sources_on() {
            return None;
        }
        let mut n = [0u64; BAKE_SOURCE_COUNTS];
        n[0] = 1;
        for index in self.bake_sources(p, heap) {
            let Some(handle) = heap.handle(index) else { continue };
            let Some((view, key)) = host.prepare_texture_slot(index, handle) else { continue };
            n[1] += 1;
            let placed = crate::descriptor::host::placed_texture(&view);
            let resource = match placed.as_ref().or(Some(&view)) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => continue,
            };
            let mut first = 0;
            if let View::Placed(false, desc_words, desc) = &view {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                first = crate::resource::first_mip(desc);
                let len = crate::resource::placed_bytes_from(desc_words, first).unwrap_or(1);
                if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                    // Not there (yet): what the console reads there is no
                    // texture either.
                    n[6] += 1;
                    continue;
                }
            }
            let shown = host.texture_slot_made_from(index, handle);
            let had_copy = crate::resource::made_copy(resource).is_some();
            let Some(texture) = crate::resource::host_resource(resource) else {
                // The host refused it (its creation failed).
                n[8] += 1;
                bake_source_failed(index, &view, "the host has no copy of it (refused)");
                continue;
            };
            // A view placed in the memory of a texture the host writes, in
            // another format (`crate::resource::alias_of`): `readable`
            // copies that texture's texels into it on the host, no upload.
            // (Lighting tables read as R9G9B9E5: 6 to 13 sources a run were
            // counted as failed for want of an upload.)
            if crate::resource::is_aliased(resource) {
                readable(list, ResourceType::Srv, &view);
                n[if shown { 2 } else { 5 }] += 1;
                if !shown {
                    sync.publish.push((index, handle, key));
                }
                continue;
            }
            if !crate::texture::title_written(texture) || crate::texture::host_wrote(resource as usize) {
                // A texture the host renders to, writes or copied into: its
                // contents are the host's own; the slot only has to show it.
                if shown {
                    n[2] += 1;
                } else {
                    n[5] += 1;
                    sync.publish.push((index, handle, key));
                }
                continue;
            }
            if shown && crate::texture::unchanged(resource, first) {
                n[2] += 1;
                continue;
            }
            // Why it is not what the bake must read: the slot shows
            // another view; the texture has no host copy yet; its host copy
            // holds other bytes than its memory now.
            n[if !shown { 3 } else if !had_copy { 4 } else { 7 }] += 1;
            // The pass recorded its upload on this list already (with
            // `BAKING`: read exactly at submission): nothing more to do.
            if crate::texture::upload_listed(list, resource, first) {
                sync.publish.push((index, handle, key));
                continue;
            }
            let was_staged = crate::texture::is_staged(resource);
            let _ = crate::residency::take_staging_deferred();
            crate::texture::UPLOAD_STAGED.set(false);
            readable(list, ResourceType::Srv, &view);
            let why = if crate::residency::take_staging_deferred() {
                Some("its staging buffer was deferred")
            } else if crate::residency::upload_refused() {
                Some("uploads are refused for a moment after the host ran out of memory")
            } else if !crate::texture::UPLOAD_STAGED.get() {
                Some("no upload was recorded (no console layout, an XOR mode, or no staging buffer)")
            } else {
                None
            };
            if !was_staged {
                crate::texture::unstage(resource);
            }
            if let Some(why) = why {
                n[8] += 1;
                bake_source_failed(index, &view, why);
                continue;
            }
            if let Some(copy) = crate::resource::host_copy(resource) {
                sync.keep.push(copy);
            }
            sync.publish.push((index, handle, key));
        }
        Some(n)
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. For decoration bakes, uploads run synchronously
    /// on a dedicated internal command list and descriptors are published only
    /// after the GPU copy finishes so concurrent `XORCIST_THIN=1` lists can
    /// never submit a bake draw ahead of its texture uploads.
    fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        let (early_ms, bake_ms) = early_budgets();
        let bake_active = bake_ms > 0 || bake_sources_on();
        if compute || (early_ms == 0 && !bake_active) {
            return;
        }
        let is_bake = bake_active && self.is_bake_draw(p);
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        let first = FRAME.swap(frame, Ordering::Relaxed) != frame;
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        if !is_bake && !(first && early_ms > 0) {
            return;
        }
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        if is_bake {
            let began = std::time::Instant::now();
            let mut bake_slot = BAKE_UPLOAD.lock().unwrap_or_else(|e| e.into_inner());
            let gpu = crate::host::host();
            if bake_slot.is_none()
                && let Some(gpu) = gpu
            {
                match gpu.new_list() {
                    Ok(upload_list) => *bake_slot = Some(BakeList(upload_list)),
                    Err(e) => tracing::warn!(error = %e, "no host list for synchronous bake uploads"),
                }
            }
            let exact = bake_exact();
            if let (Some(gpu), Some(BakeList(bake_list))) = (gpu, bake_slot.as_ref()) {
                let mut sync = BakeSync { publish: Vec::new(), keep: Vec::new() };
                // The flights in the air settled first: with `PLACED_READS` /
                // `PLACED_ORDER` a submission no longer waits for them, and
                // `bake_sources` reads the title's constants and records on
                // the CPU, which flights still in the air may be writing
                // (colour noise on skin).
                // `XORCIST_BAKE_SETTLE=0`: not.
                if bake_settle() {
                    crate::host::settle_for_fence();
                }
                crate::texture::BAKING.set(exact);
                self.flush_for_bake(bake_list, host, Some(&mut sync));
                let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
                let run_pass = left > 0
                    && (first
                        || !exact
                        || {
                            let (writes, noted) = host.texture_news();
                            noted || BAKE_SERVED.load(Ordering::Relaxed) != writes + 1
                        });
                let mut served = false;
                if run_pass {
                    let n = EARLY_TEXTURE_PASSES[1].fetch_add(1, Ordering::Relaxed) + 1;
                    if n.is_power_of_two() {
                        let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
                        tracing::info!(
                            frame,
                            bakes = n,
                            queued_at_the_last_pass = slots,
                            due_at_the_last_pass = due,
                            uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                            "a draw of the title's decoration bake: textures picked by index are uploaded synchronously first (XORCIST_BAKE_TEXTURES_MS=0: not)"
                        );
                    }
                    BAKE_SERVED.store(0, Ordering::Relaxed);
                    PASS_BUDGET.set(Some((left, 2 << 30, true)));
                    served = self.heap_textures(bake_list, heap, host, Some(&mut sync));
                    PASS_BUDGET.set(None);
                }
                // Whatever the pass got to: the slots this very draw picks
                // from are what title memory holds (still uploading with
                // `BAKING`, on the bake's own list).
                if let Some(n) = self.bring_bake_sources(bake_list, p, heap, host, &mut sync) {
                    note_bake_sources(frame, n);
                }
                crate::texture::BAKING.set(false);
                if bake_list.has_recorded_work() {
                    bake_list.close();
                    gpu.execute_sync_internal(bake_list);
                    bake_list.reset();
                } else if !sync.publish.is_empty() {
                    crate::host::settle_for_fence();
                }
                for (index, handle, key) in sync.publish {
                    let _ = host.publish_uploaded_slot(index, handle, key);
                }
                host.texture_views_remade();
                host.texture_slots_flip();
                drop(sync.keep);
                if run_pass && served && exact {
                    BAKE_SERVED.store(host.texture_news().0 + 1, Ordering::Relaxed);
                }
                BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
                return;
            }
            // Fallback when no host GPU list can be created (e.g. headless tests).
            crate::texture::BAKING.set(exact);
            self.flush_for_bake(list, host, None);
            crate::texture::BAKING.set(false);
            let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
            if left == 0 {
                return;
            }
            if !first && exact {
                let (writes, noted) = host.texture_news();
                if !noted && BAKE_SERVED.load(Ordering::Relaxed) == writes + 1 {
                    return;
                }
            }
            EARLY_TEXTURE_PASSES[1].fetch_add(1, Ordering::Relaxed);
            PASS_BUDGET.set(Some((left, 2 << 30, true)));
            crate::texture::BAKING.set(exact);
            let _ = self.heap_textures(list, heap, host, None);
            crate::texture::BAKING.set(false);
            PASS_BUDGET.set(None);
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
            return;
        }
        let budget = if first && early_ms > 0 {
            (early_ms, 64 << 20)
        } else {
            return;
        };
        EARLY_TEXTURE_PASSES[0].fetch_add(1, Ordering::Relaxed);
        PASS_BUDGET.set(Some((budget.0, budget.1, false)));
        let _ = self.heap_textures(list, heap, host, None);
        PASS_BUDGET.set(None);
    }

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `XORCIST_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("XORCIST_CARD_ACCOUNTING").is_some_and(|v| v == "1")) {
            return;
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        // (With levels on demand the card may never be without room: the
        // lines then start with the first texture made that way.)
        let by_level = crate::tiles::STATS[4].load(Ordering::Relaxed) > 0;
        let due_now = if next == 0 { !room || by_level } else { now >= next };
        if !due_now || NEXT.compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.handle(index).and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((0, crate::resource::placed_bytes(&resource).unwrap_or(0), address)),
                    }
                }
                Some(View::Shader(object, _)) if crate::resource::title_fills(object as This) => {
                    crate::resource::copy_state(object as This)
                }
                _ => None,
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `XORCIST_HEAP_TEXTURES=0` turns it off.
    fn heap_textures(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        mut sync: Option<&mut BakeSync>,
    ) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("XORCIST_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return true;
        }
        /// Marks this thread as the pass's while it runs
        /// (`crate::descriptor::IN_TEXTURE_PASS`).
        struct InPass(bool);
        impl Drop for InPass {
            fn drop(&mut self) {
                crate::descriptor::IN_TEXTURE_PASS.set(self.0);
            }
        }
        let _in_pass = InPass(crate::descriptor::IN_TEXTURE_PASS.replace(true));
        let entered = std::time::Instant::now();
        let mut memory = crate::host::host().and_then(|h| h.video_memory());
        // `XORCIST_TEXTURE_STAGE_MB` sets it: a backlog of tens of thousands of
        // textures (a scene's first minutes) then drains in fewer frames.
        static PER_FRAME_MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let asked = *PER_FRAME_MB.get_or_init(|| {
            std::env::var("XORCIST_TEXTURE_STAGE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok())
        });
        let per_frame = match asked {
            Some(mb) => mb << 20,
            None => {
                let base = staging_budget_per_frame(memory.map(|[budget, ..]| budget));
                if crate::residency::limited_host_ram() {
                    base.min(128 << 20)
                } else {
                    base
                }
            }
        };
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) != frame {
            SPENT.store(0, Ordering::Relaxed);
        }
        // No more of them are made while the card has no room
        // (`resource::room`): by what is alive now, not by what was ever
        // staged (4 GB in all, after which later textures stayed empty for
        // the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        let mut room = crate::resource::room(memory);
        if !room {
            request_idle_reclaim();
        }
        // `XORCIST_TEX_PARK=1`: card blocks are made only with room
        // (`crate::pool::park_card_room`); the bytes of whole copies let be
        // made this pass with no room (`PARK_PER_PASS`).
        let mut park_bytes = 0u64;
        if crate::pool::park_on() {
            crate::pool::park_card_room(room, memory);
            crate::pool::park_report(frame, memory);
        }
        crate::resource::quality::report(frame);
        // Bytes uploaded by this pass since the card was last asked
        // whether it has room: asked again every 32 MiB (a pass may upload
        // 192 MB and more, and one asking a pass let the queue run some
        // 400 MB past its line while the world loaded: run 193).
        let mut since_asked = 0u64;
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        let mut refused = 0;
        // Textures made from their small levels this pass for want of room
        // (`resource::make_small`), at most `SMALL_PER_PASS`.
        let mut small_made = 0u32;
        let baking = crate::texture::BAKING.get();
        let required = PASS_BUDGET.get().is_some_and(|(_, _, bake)| bake);
        let frame_pass = !required && !baking && sync.is_none();
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP.get_or_init(|| std::env::var_os("XORCIST_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
        let pressured = crate::residency::pressured();
        let vram_budget = memory.map(|[budget, ..]| budget);
        // With `XORCIST_DUE_INDEX=1` and `XORCIST_TEXSPK_PASS_MS` set, skip the
        // queue prep and due snapshot when this frame's pass time ceiling is
        // already spent (even under catch-up scaling), while still flipping
        // views whose uploads finished.
        if crate::descriptor::host::due_index()
            && frame_pass
            && let Some(cap) = texspk_pass_ms()
            && PASS_FRAME.load(Ordering::Relaxed) == frame
        {
            let max_cap = texspk_cap_ms(cap, vram_budget, room, pressured, catchup && room && !pressured);
            if PASS_FRAME_NANOS.load(Ordering::Relaxed) >= max_cap.saturating_mul(1_000_000) {
                before(1, || {
                    host.texture_views_remade();
                    host.texture_slots_flip();
                });
                return false;
            }
        }
        before(0, || {
            // Room again: the slots held back while the card was full are
            // due now (`full_card_pass`).
            if crate::resource::tex_residency_three() {
                // Texture residency mode 3: the textures made small for
                // want of room grow by the room eviction made (below the
                // target, which `room` does not see until the line), a
                // byte budget a frame, the most recently sampled first.
                crate::resource::tex_residency_grow(memory, frame);
                if room {
                    host.texture_slots_room(frame);
                }
            } else if room && crate::resource::tex_residency_on() {
                // Texture residency made the room: the textures made small
                // for want of room grow first, and more of them a pass,
                // then the slots held back are due.
                crate::resource::grow_small(GROW_PER_PASS_RESIDENCY);
                host.texture_slots_room(frame);
            } else if room {
                host.texture_slots_room(frame);
                // And the textures made small for want of room get their
                // levels, a part each pass (their copies are made at the
                // next pass; the queue asks for room every 32 MiB).
                crate::resource::grow_small(GROW_PER_PASS);
            } else if let Some(free) = crate::pool::texture_room().checked_sub(GROW_KEEP_FREE).filter(|&f| f > 0) {
                // No room on the card, but blocks of the texture pool that
                // are already the card's stand partly free (run lt6: 1.5 GB
                // of 4.5 GB, for minutes): copies grown there take no more
                // of it, and the small ones they replace go back there.
                crate::resource::grow_small(free.min(GROW_PER_PASS));
            }
            // Slots whose texture's memory the runtime mapped, unmapped or
            // wrote since the last pass are due again.
            host.texture_slots_remapped(frame);
            if baking {
                host.texture_slots_bake_written(frame);
            }
            host.texture_slots_short(frame);
        });
        before(1, || {
            // The slots of textures whose first level with memory (levels
            // on demand), or whose host copy for one with more levels,
            // changed since the last pass are made again from it; those
            // whose new view's upload has run are made from that.
            host.texture_views_remade();
            host.texture_slots_flip();
        });
        // And with room, the textures whose upload left a held level
        // without the card's memory are uploaded again.
        if room {
            before(0, || host.texture_slots_waiting(frame));
        }
        // (And what the queue knew of each, `known`: see `Tells`.)
        let (mut due, mut known, census) =
            before(2, || host.texture_slots_due_known(frame, if baking { 1 << 16 } else { 4096 }));
        // (Those that are due later after all that are due.)
        let on_time = due.len();
        if baking {
            before(2, || {
                let taken: std::collections::HashSet<u32> = due.iter().map(|&(index, _)| index).collect();
                static AHEAD: AtomicU64 = AtomicU64::new(u64::MAX);
                let again = AHEAD.swap(frame, Ordering::Relaxed) == frame;
                let (ahead, ahead_known, _) = host.texture_slots_due_known(frame + BAKE_AHEAD[usize::from(again)], 1 << 16);
                for (slot, knew) in ahead.into_iter().zip(ahead_known) {
                    if !taken.contains(&slot.0) {
                        due.push(slot);
                        known.push(knew);
                    }
                }
            });
        }
        // Texture residency mode 2: the slots of textures back from their
        // tiny copies go first, whatever the pass's time and bytes and the
        // card's room (`urgent`); those not due yet are asked again.
        let mut urgent: std::collections::HashSet<u32> = std::collections::HashSet::new();
        if crate::resource::tex_residency_two() && sync.is_none() {
            let wanted = crate::resource::tex_residency_urgent(host.id());
            if !wanted.is_empty() {
                let wanted_set: std::collections::HashSet<u32> = wanted.iter().copied().collect();
                let (mut first, mut first_known) = (Vec::new(), Vec::new());
                let (mut rest, mut rest_known) = (Vec::with_capacity(due.len()), Vec::with_capacity(due.len()));
                for (slot, knew) in due.drain(..).zip(known.drain(..)) {
                    if wanted_set.contains(&slot.0) && urgent.insert(slot.0) {
                        first.push(slot);
                        first_known.push(knew);
                    } else {
                        rest.push(slot);
                        rest_known.push(knew);
                    }
                }
                first.extend(rest);
                first_known.extend(rest_known);
                (due, known) = (first, first_known);
                let missed: Vec<u32> = wanted.into_iter().filter(|index| !urgent.contains(index)).collect();
                if !missed.is_empty() && crate::resource::tex_residency_three() {
                    // Mode 3: not found due (the remapping makes them due
                    // from the next frame, and a full queue may not hand
                    // them out at all): due now, and first.
                    let now = host.texture_slots_due_now(&missed, frame);
                    if !now.is_empty() {
                        let n = now.len();
                        for &(index, _) in &now {
                            urgent.insert(index);
                        }
                        let mut first: Vec<(u32, u64)> = now;
                        first.append(&mut due);
                        let mut first_known: Vec<_> = (0..n).map(|_| None).collect();
                        first_known.append(&mut known);
                        (due, known) = (first, first_known);
                    }
                    let still: Vec<u32> = missed.into_iter().filter(|index| !urgent.contains(index)).collect();
                    if !still.is_empty() {
                        crate::resource::tex_residency_urgent_again(host.id(), still);
                    }
                } else if !missed.is_empty() {
                    crate::resource::tex_residency_urgent_again(host.id(), missed);
                }
            }
        }
        HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        if crate::bench::on() {
            HEAP_TEXTURES_CENSUS_PACE.store(frame.wrapping_add(1), Ordering::Release);
        }
        // Where the card's memory is, and what the due slots would need
        // (`XORCIST_CARD_ACCOUNTING=1`; a line when the card first has no
        // room, and every five seconds after it).
        Self::card_accounting(heap, host, frame, room);
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1);
        let most = (4000 / took).clamp(16, 256);
        // What a table entry of a texture a shader samples says.
        let sampled = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        // Also within a time per pass: the pass runs on a thread that
        // records the frame, and making and staging 192 MB of textures took
        // 1.6-2.2 s of each of the world's first twenty frames (run 20).
        // The rest waits for the next frames, as it does past the bytes.
        static SPAN_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let span = std::time::Duration::from_millis(*SPAN_MS.get_or_init(|| {
            std::env::var("XORCIST_TEXTURE_STAGE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(250)
        }));
        // A backlog (a scene's first minutes: 22,000 slots due, 2-3 minutes of black
        // surfaces at 192 MB a frame) gets three times the bytes and the time until it
        // drains; `XORCIST_TEXTURE_CATCHUP=0` keeps the plain budget.
        let catchup_active = catchup && on_time >= 1024 && room && !pressured;
        let (per_frame, span) = if catchup_active { (per_frame * 3, span * 3) } else { (per_frame, span) };
        // A run made early (`State::early_textures`) has a budget of its
        // own: its bytes on top of what the frame has spent so far.
        // (Not `most`: that is the longest wait between looks, used below.)
        let (span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes, _)) => {
                (std::time::Duration::from_millis(ms), SPENT.load(Ordering::Relaxed).saturating_add(bytes))
            }
            None => (span, per_frame),
        };
        // Apply the shared frame ceiling after early-pass and catch-up budgets.
        // A bake samples its inputs immediately and cannot retry that draw.
        let bytes_at_most = if required || asked.is_some() {
            bytes_at_most
        } else {
            crate::residency::prefetch_limit(
                bytes_at_most,
                crate::residency::texture_pressured(),
                crate::residency::critical_commit(),
                crate::residency::limited_host_ram(),
                crate::texture::live_staging_bytes(),
            )
        };

        // A frame's runs of the pass (its own and the early ones, not those
        // before a bake) within `XORCIST_TEXSPK_PASS_MS` together
        // ([`texspk_pass_ms`]).
        let span = match texspk_pass_ms() {
            Some(cap) if frame_pass => {
                if PASS_FRAME.swap(frame, Ordering::Relaxed) != frame {
                    PASS_FRAME_NANOS.store(0, Ordering::Relaxed);
                }
                let cap = texspk_cap_ms(cap, vram_budget, room, pressured, catchup_active);
                pass_span_left(span, cap, PASS_FRAME_NANOS.load(Ordering::Relaxed))
            }
            _ => span,
        };
        let began = std::time::Instant::now();
        let before_loop = began.duration_since(entered).as_nanos() as u64;
        HEAP_TEXTURE_REST[7].fetch_add(before_loop, Ordering::Relaxed);
        // The frame's pass, the early one, or the one before a bake.
        let kind = match PASS_BUDGET.get() {
            None => 0,
            Some((_, _, false)) => 1,
            Some((_, _, true)) => 2,
        };
        HEAP_TEXTURE_PASSES[kind].fetch_add(1, Ordering::Relaxed);
        if sync.is_none() {
            BAKE_SERVED.store(0, Ordering::Relaxed);
        }
        let mut served = true;
        let mut tells = Tells { host, told: Vec::with_capacity(Tells::BATCH), rechecks: Vec::new() };
        let mut claim_cache: std::collections::VecDeque<(usize, Option<crate::descriptor::host::TextureRecheck<'_>>)> =
            std::collections::VecDeque::new();
        use crate::descriptor::host::Told;
        // Slots another run of the frame works on are passed over
        // (`XORCIST_TEX_PASS_CLAIM=1`, `crate::texture::claim`); let go
        // after `tells`, so what came of them is told first.
        let mut slot_claims = (frame_pass && crate::texture::claim::on())
            .then(|| crate::texture::claim::RunClaims::new(&crate::texture::claim::CLAIMS, std::ptr::from_ref(host) as usize));
        for pos in 0..due.len() {
            let cached_claim = if claim_cache.front().is_some_and(|&(p, _)| p == pos) {
                claim_cache.pop_front().map(|(_, c)| c)
            } else {
                None
            };
            let (index, write) = due[pos];
            let knew = known[pos];
            let at_time = began.elapsed() > span;
            let is_urgent = !urgent.is_empty() && urgent.contains(&index);
            if (at_time || SPENT.load(Ordering::Relaxed) >= bytes_at_most) && !is_urgent {
                HEAP_TEXTURE_PASSES[if at_time { 6 } else { 7 }].fetch_add(1, Ordering::Relaxed);
                served = false;
                break;
            }
            let mark = if queue_batch() { host.texture_slot_write(index) } else { None };
            if !baking && sync.is_none() && mark == Some(0) {
                // Already left the queue (finished by a concurrent pass, read
                // through a table, made stale, or overwritten with a non-texture):
                // nothing to tell back (`TextureQueue::same` would drop it).
                continue;
            }
            if let Some(slot_claims) = slot_claims.as_mut()
                && !slot_claims.take(index)
            {
                continue;
            }
            outcome(slot_outcome::TAKEN);
            // A placed texture whose memory is not mapped (not streamed in
            // yet, or streamed out again: the heap keeps tens of thousands
            // of such views) gets no host texture; looked at again soon (a
            // title writes a texture's view before its pages are mapped,
            // and the pass runs early in a frame). One of which some is
            // mapped (a texture streaming in: its smaller mips lie at the
            // start of its memory and arrive first) is uploaded with what
            // is there, and again when more is. (It was uploaded again
            // every 120 frames, changed or not; and asked by its first
            // page alone, one whose first page is the one missing counted
            // as not there.)
            // A slot uploaded whole is looked at again a few times
            // (`RECHECK_FRAMES`): the title writes a texture's view, and
            // may fill the texture's memory itself only afterwards, with
            // no descriptor write and nothing from the runtime to tell of
            // it. The host copy then kept what the memory held at the
            // first look for the rest of the run. The look reads 48 KiB
            // (all of the texture with `XORCIST_FULL_FINGERPRINT=1`); only
            // a changed texture is uploaded again.
            // `XORCIST_HEAP_RECHECK=0`: uploaded once, as before.
            // One found changed by such a look is looked at in the next frame
            // again: the textures left that change unnoticed are ones the
            // title paints all the time through another view of their pages
            // (all their blocks are shown at other addresses too), and each
            // was shown four frames late, over and over.
            let mut again_in = RECHECK_FRAMES[0];
            // The look count the upload's next look starts from ([`PAINTED`]).
            let mut looks_next = 0;
            // What the queue knew of it when the slots due were taken, while
            // its marks say it holds the write handed out still; else (or with
            // `XORCIST_QUEUE_BATCH=0`) asked now.
            let checked = match mark {
                Some(cur) if cur == write => knew,
                Some(0) => None,
                _ => rest(0, || host.texture_slot_checked(index)),
            };
            if let Some(expected @ (at, len, print, looks, uploaded)) = checked {
                // An ordinary pass can leave a recheck to another pass.
                // Bakes must record their own inputs before sampling them.
                if frame_pass && queue_batch() {
                    let claim = match cached_claim {
                        Some(claim) if mark == Some(write) && knew == Some(expected) => claim,
                        other => {
                            drop(other);
                            if claim_cache.is_empty() && mark == Some(write) && knew == Some(expected) {
                                let mut cands = Vec::with_capacity(Tells::BATCH);
                                let mut cand_pos = Vec::with_capacity(Tells::BATCH);
                                cands.push((index, write, expected));
                                cand_pos.push(pos);
                                let look_end = (pos + 1 + Tells::BATCH * 2).min(due.len());
                                for j in (pos + 1)..look_end {
                                    if cands.len() >= Tells::BATCH {
                                        break;
                                    }
                                    if let Some(exp) = known[j] {
                                        let (idx, w) = due[j];
                                        if host.texture_slot_write(idx) == Some(w) {
                                            cands.push((idx, w, exp));
                                            cand_pos.push(j);
                                        }
                                    }
                                }
                                let mut claims = host.claim_texture_rechecks(&cands, frame).into_iter();
                                let first = claims.next().flatten();
                                for (j, claim) in cand_pos.into_iter().skip(1).zip(claims) {
                                    claim_cache.push_back((j, claim));
                                }
                                first
                            } else {
                                host.claim_texture_recheck(index, write, frame, expected)
                            }
                        }
                    };
                    let Some(claim) = claim else {
                        continue;
                    };
                    tells.rechecks.push(claim);
                }
                let looked = timed(0, || crate::texture::fingerprint(at, len));
                if looked == print {
                    HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                    outcome(slot_outcome::UNCHANGED);
                    let next = if looks == PAINTED && painted_every() > 0 {
                        Some((painted_every(), PAINTED))
                    } else {
                        RECHECK_FRAMES.get(usize::from(looks) + 1).map(|&wait| (wait, looks + 1))
                    };
                    tells.tell(index, write, match next {
                        Some((wait, looks)) => Told::Recheck(frame + wait, (at, len), print, looks, uploaded),
                        None => Told::Done(None),
                    });
                    continue;
                }
                if recheck_soon() {
                    again_in = 1;
                }
                if painted_every() > 0 {
                    (again_in, looks_next) = (painted_every(), PAINTED);
                    painted_at(at);
                }
                let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                if n < 200 || n.is_multiple_of(1000) {
                    // Whether its pages are the title's at other addresses
                    // too: what is written there is told of there alone.
                    let elsewhere = crate::inplace::shown_elsewhere(at as usize & !0xffff, (at + len) as usize);
                    let first = heap.handle(index).and_then(crate::descriptor::view).map_or(0, |view| match view {
                        View::Placed(false, _, desc) => crate::resource::first_mip(&desc),
                        _ => 0,
                    });
                    tracing::warn!(
                        first_level = first,
                        blocks_shown_elsewhere = elsewhere.len(),
                        slot = index,
                        address = format_args!("{at:#x}"),
                        bytes = len,
                        frames_after_upload = frame.saturating_sub(uploaded),
                        looks,
                        changed = n + 1,
                        "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                    );
                }
            }
            let mut partly = None;
            let mut there = None;
            let mut placed_len = 1u64;
            let mut is_texture = false;
            let mut first_upload = false;
            // The view the slot holds now, read once for the looks below.
            let (held, held_key) = rest(1, || {
                heap.handle(index).and_then(|handle| host.prepare_texture_slot(index, handle))
                    .map_or((None, None), |(view, key)| (Some(view), Some(key)))
            });
            if let Some(View::Placed(false, resource, desc)) = &held && resource[0] != 1 {
                is_texture = true;
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let first = crate::resource::first_mip(desc);
                let len = crate::resource::placed_bytes_from(resource, first).unwrap_or(1);
                placed_len = len;
                let mapped = timed(1, || crate::texture::mapped_bytes(address as *const u8, len as usize));
                if mapped == 0 {
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    outcome(slot_outcome::AWAY);
                    // Streamed out: what the slot showed is let go.
                    rest(0, || host.texture_slot_gone(index));
                    tells.tell(index, write, Told::Later(frame, most));
                    continue;
                }
                rest(0, || host.texture_slot_here(index));
                there = Some(mapped);
                if mapped < len {
                    if mapped <= rest(0, || host.texture_slot_mapped(index)) {
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        outcome(slot_outcome::NO_MORE);
                        tells.tell(index, write, Told::Later(frame, most));
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                }
            } else if let Some(View::Shader(object, _)) = &held
                && let Some(len) = crate::resource::object_texture_bytes(*object as This)
            {
                placed_len = len.max(1);
            }
            // A texture object the host renders to or writes holds the
            // host's own contents: nothing to bring up to date, and this
            // pass is no use of it (its host copy is made when something
            // uses it, and its slots then: `descriptor::make_waiting`).
            if let Some(View::Shader(object, _)) = held
                && crate::resource::buffer_bytes(object as This).is_none()
            {
                if !crate::resource::title_fills(object as This) {
                    outcome(slot_outcome::NOTHING);
                    HEAP_TEXTURE_NOTHING[0].fetch_add(1, Ordering::Relaxed);
                    tells.tell(index, write, Told::Done(None));
                    continue;
                }
                is_texture = true;
                placed_len = crate::resource::texture_bytes(object as This).unwrap_or(1);
            }
            // From here on a host texture is made: not without room. The
            // slot stays due.
            // Not so a slot already made from this very view: its host
            // texture exists, and uploading it again takes none of the
            // card's memory. It was refused all the same, so a texture the
            // title filled after its first upload kept its empty host copy
            // from the moment the card reached the line, which is the first
            // world frame in eight launches of nine: the same slots were
            // found changed again at every pass and never uploaded (run
            // 179: 33,000 such findings), and the main character's face
            // had its colour only in the launches that entered the world
            // under the line. `XORCIST_REUPLOAD_WHEN_FULL=0`: refused, as
            // before.
            if !room && is_texture {
                let made = rest(1, || heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle)));
                let has_its_texture = reupload_when_full() && made;
                if !has_its_texture {
                    // A slot with no host texture at all is the black face:
                    // `reupload_when_full` cannot help it. Admit a bounded
                    // number of first uploads just over the line, up to the
                    // hard 80% ceiling that keeps the target/buffer reserves.
                    let reserve = placed_len;
                    let visible = crate::sampled::sampled_lately(index, 120).unwrap_or(true);
                    if visible && rest(6, || crate::resource::room_for_first_upload(memory, reserve)) {
                        let has_commit = rest(6, || crate::residency::admit_texture_pass(required));
                        match first_upload_reserve(reserve, memory, has_commit) {
                            WindowAdmission::Admitted => first_upload = true,
                            WindowAdmission::Full => {}
                            WindowAdmission::CommitDeferred => {
                                served = false;
                                break;
                            }
                        }
                    }
                    // Not admitted whole: the texture is made from its small
                    // levels instead of waiting (`resource::make_small`), so
                    // its slot shows it, blurred, not the neutral texture or
                    // the texture it showed before; it grows when there is
                    // room (`resource::grow_small`).
                    // A texture evicted to its tiny copy by texture
                    // residency: that copy is made whatever the room (it
                    // is tiny), so that its slots let the whole one go.
                    // (Mode 2: one back from its tiny copy likewise, whole.)
                    let tiny = !first_upload
                        && (is_urgent || crate::resource::tex_residency_watching()
                        && match &held {
                            Some(View::Shader(object, _)) => crate::resource::tex_residency_evicted(*object as This),
                            Some(View::Placed(false, resource, desc)) if resource[0] != 1 => rest(1, || {
                                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                                crate::resource::texture_at(address, resource)
                                    .is_some_and(crate::resource::tex_residency_evicted)
                            }),
                            _ => false,
                        });
                    // `XORCIST_TEX_PARK=1`: never made small. Its whole copy
                    // is made now, in a card hole or else in the PC's memory
                    // (`crate::pool::park_on`), within a pass's bytes.
                    // (The texture admitted: its bytes are weighed as the
                    // copy will have them, less what `XORCIST_TEXTURE_QUALITY`
                    // cuts.)
                    let admitted = if first_upload || tiny || !crate::pool::park_on() {
                        None
                    } else if park_bytes >= PARK_PER_PASS {
                        PARK_PASS_FULL.fetch_add(1, Ordering::Relaxed);
                        None
                    } else {
                        match &held {
                            Some(View::Shader(object, _)) => {
                                let object = *object as This;
                                rest(1, || crate::resource::park_admit(object).then_some(object))
                            }
                            Some(View::Placed(false, resource, desc)) if resource[0] != 1 => rest(1, || {
                                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                                crate::resource::texture_at(address, resource).filter(|&t| crate::resource::park_admit(t))
                            }),
                            _ => None,
                        }
                    };
                    let pass_full = !first_upload && !tiny && crate::pool::park_on() && park_bytes >= PARK_PER_PASS;
                    // Nothing it could weigh, or not parkable: made all the
                    // same, never held (`PARK_THROUGH`).
                    let through = !first_upload && !tiny && crate::pool::park_on() && !pass_full && admitted.is_none();
                    if through {
                        PARK_THROUGH.fetch_add(1, Ordering::Relaxed);
                        park_bytes += placed_len;
                    }
                    let parked = admitted.is_some() || through;
                    if let Some(texture) = admitted {
                        park_bytes += crate::resource::quality::scaled_len(texture, placed_len);
                    }
                    let small = !first_upload
                        && !tiny
                        && !parked
                        && !crate::pool::park_on()
                        && if small_made >= SMALL_PER_PASS {
                            crate::resource::SMALL_WHY[7].fetch_add(1, Ordering::Relaxed);
                            false
                        } else if !crate::resource::small_room(memory) {
                            crate::resource::SMALL_WHY[8].fetch_add(1, Ordering::Relaxed);
                            false
                        } else {
                            match held {
                                Some(View::Shader(object, _)) => rest(1, || crate::resource::make_small(object as This)),
                                // A texture placed in the title's heap (what
                                // the title streams in, a face's skin among
                                // them): its resource, as `placed_texture`
                                // finds it.
                                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => rest(1, || {
                                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                                    crate::resource::texture_at(address, &resource).is_some_and(crate::resource::make_small)
                                }),
                                ref other => {
                                    crate::resource::SMALL_WHY[9].fetch_add(1, Ordering::Relaxed);
                                    let kind = match other {
                                        None => 0,
                                        Some(View::Placed(false, ..)) => 1,
                                        Some(View::Unordered(..) | View::Placed(true, ..)) => 2,
                                        Some(_) => 3,
                                    };
                                    crate::resource::SMALL_NO_VIEW[kind].fetch_add(1, Ordering::Relaxed);
                                    false
                                }
                            }
                        };
                    if small {
                        small_made += 1;
                    } else if pass_full {
                        // Not held back for seconds: due again at the next
                        // pass, which lets the next bytes be made.
                        break;
                    } else if !first_upload && !tiny && !parked {
                        refused += 1;
                        SLOTS_HELD.fetch_add(1, Ordering::Relaxed);
                        outcome(slot_outcome::HELD);
                        if full_card_pass() {
                            // Held back for the frames of about four seconds
                            // (`most`), or until the card has room; the pass
                            // goes on, within a count that bounds one pass.
                            tells.tell(index, write, Told::Held(frame + most));
                            if refused > 1024 {
                                break;
                            }
                        } else if refused > 256 {
                            break;
                        }
                        continue;
                    }
                    let n = if first_upload { HEAP_TEXTURES_FIRST_FULL.fetch_add(1, Ordering::Relaxed) + 1 } else { 0 };
                    if n == 1 || n > 0 && n.is_multiple_of(250) {
                        tracing::info!(
                            so_far = n,
                            slot = index,
                            bytes = reserve,
                            "a first host texture was admitted just over the room line (black face fix)"
                        );
                    }
                } else {
                    let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1;
                    if n == 1 || n.is_multiple_of(500) {
                        tracing::info!(
                            so_far = n,
                            slot = index,
                            "a texture already on the card is brought up to date although the card has no room for new ones"
                        );
                    }
                }
            }
            // Gate new host texture creation / staging on commit reserve after
            // `mapped == 0` reclamation (`texture_slot_gone`) has run, and
            // before mirroring a slot to an unuploaded texture.
            if !first_upload && !rest(6, || crate::residency::admit_texture_pass(required)) {
                served = false;
                break;
            }
            // A slot that shows the texture by an earlier view of it (one
            // from another level) goes on doing so until the upload of what
            // the new one shows has run.
            let sync_bake = sync.is_some();
            // `XORCIST_TEX_PARK=2`: a texture whose host copy was moved whole
            // likewise: the slot holds the old copy and shows it until the
            // new one's upload has run (made from this very record, so made
            // again by force then: `texture_slot_flip_moved`). Made at once,
            // it showed the new copy's piece before its bytes were in: what
            // the piece held before, another texture's (run p2-park2).
            let moved = !baking
                && !sync_bake
                && crate::pool::park_on()
                && match &held {
                    Some(View::Shader(object, _)) => crate::resource::park_moved(*object as This),
                    Some(View::Placed(false, resource, desc)) if resource[0] != 1 => rest(1, || {
                        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                        crate::resource::texture_at(address, resource).is_some_and(crate::resource::park_moved)
                    }),
                    _ => false,
                };
            let shows_other = moved
                || !baking
                    && !sync_bake
                    && crate::resource::held_only()
                    && rest(1, || heap.handle(index).is_some_and(|handle| host.texture_slot_shows_other(index, handle)));
            // A slot that shows nothing of it yet, or something else, shows it
            // when the upload has run too.
            let late = !shows_other
                && !baking
                && !sync_bake
                && crate::descriptor::host::show_after()
                && rest(1, || heap.handle(index).is_some_and(|handle| !host.texture_slot_made_from(index, handle)));
            let (view, upload_key) = timed(6, || {
                if sync_bake {
                    match heap.handle(index).and_then(|handle| host.prepare_texture_slot(index, handle)) {
                        Some((view, key)) => (Some(view), Some(key)),
                        None => (None, None),
                    }
                } else if shows_other || late {
                    // The view read at the start of this slot's turn (read
                    // again, the views' table was asked twice a slot).
                    (held, held_key)
                } else {
                    (heap.handle(index).and_then(|handle| host.mirror(index, handle, true)), None)
                }
            });
            let bake_key = if sync_bake { upload_key } else { None };
            // (`nothing`: the slot has nothing to bring up to date.)
            let at_once = |nothing: bool| {
                if (late || bake_key.is_some()) && let Some(handle) = heap.handle(index) {
                    HEAP_TEXTURE_NOTHING[3].fetch_add(u64::from(nothing), Ordering::Relaxed);
                    shown(0, || {
                        let _ = host.mirror(index, handle, true);
                    });
                }
            };
            let placed = timed(6, || view.as_ref().and_then(crate::descriptor::host::placed_texture));
            if crate::residency::upload_refused() {
                served = false;
                break;
            }
            let resource = match placed.as_ref().or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    at_once(true);
                    outcome(slot_outcome::NOTHING);
                    HEAP_TEXTURE_NOTHING[1].fetch_add(1, Ordering::Relaxed);
                    tells.tell(index, write, Told::Done(None));
                    continue;
                }
            };
            // `XORCIST_TEX_PARK_CHECK=1`: a slot made at once from a copy no
            // upload has filled yet is counted (the park's line).
            if !shows_other && !late && park_check() {
                crate::resource::park_check_at_once(resource);
            }
            // A view over a texture the host copied into takes its levels
            // from it first (`crate::texture::seed_later`).
            crate::texture::seed_pending(list, resource);
            let Ok(texture) = timed(5, || crate::resource::host_resource_for_upload(resource)) else {
                served = false;
                break;
            };
            if crate::residency::upload_refused() {
                served = false;
                break;
            }
            let title_fills = rest(6, || texture.is_some_and(crate::texture::title_written));
            if !title_fills {
                at_once(true);
                // a render target, a depth or unordered access texture: the host's own
                outcome(slot_outcome::NOTHING);
                HEAP_TEXTURE_NOTHING[2].fetch_add(1, Ordering::Relaxed);
                tells.tell(index, write, Told::Done(None));
                continue;
            }
            // A texture that has a staging buffer now is one draws read
            // through a table: they upload it, and check it at every
            // submission that samples it.
            let tabled = rest(6, || crate::texture::is_staged(resource));
            // The host copy holds these very bytes: nothing to upload.
            let first = match (&placed, &view) {
                (Some(_), Some(View::Placed(_, _, desc))) => crate::resource::first_mip(desc),
                _ => 0,
            };
            let same = !tabled && timed(2, || crate::texture::unchanged(resource, first));
            if same {
                HEAP_TEXTURES_SAME.fetch_add(1, Ordering::Relaxed);
                outcome(slot_outcome::SAME);
                if let (Some(sync), Some(key), Some(handle)) = (sync.as_deref_mut(), bake_key, heap.handle(index)) {
                    if let Some(copy) = crate::resource::host_copy(resource) {
                        sync.keep.push(copy);
                    }
                    sync.publish.push((index, handle, key));
                } else {
                    if shows_other && let Some(handle) = heap.handle(index) {
                        shown(2, || {
                            let _ = host.mirror(index, handle, true);
                        });
                    }
                    // Its bytes are in, or on the way there in a list before.
                    if late && texture.is_some_and(crate::pool::fresh) && !crate::texture::ahead::there(resource) {
                        if let (Some(handle), Some(key)) = (heap.handle(index), upload_key) {
                            shown(1, || host.texture_slot_show_after(list, index, handle, key));
                        }
                    } else {
                        at_once(false);
                    }
                }
                let again = partly.map(|mapped| (frame + 1, mapped));
                let memory = rest(2, || {
                    let memory = if again.is_none() && heap_recheck() { crate::texture::title_span(resource, first) } else { None };
                    memory.map(|(at, len)| (at, len, crate::texture::fingerprint(at, len)))
                });
                tells.tell(index, write, match memory {
                    Some((at, len, print)) => {
                        let (wait, looks) = first_look(at, again_in, looks_next);
                        Told::Recheck(frame + wait, (at, len), print, looks, frame)
                    }
                    None => Told::Done(again),
                });
                continue;
            }
            // The first upload of a texture no list has used: on a queue of
            // its own, and the slot shows it as soon as that has run.
            let ahead = if late && !tabled && texture.is_some_and(crate::pool::fresh) {
                rest(3, || {
                    crate::texture::ahead::take(resource, first, there.filter(|_| partly.is_none()).unwrap_or(u64::MAX))
                })
            } else {
                None
            };
            if let Some(ahead) = &ahead {
                use crate::texture::ahead::Taken;
                let (Taken::New(job) | Taken::Known(job)) = ahead;
                rest(3, || {
                    if let (Some(handle), Some(key)) = (heap.handle(index), upload_key) {
                        host.texture_slot_show_ahead(job, index, handle, key);
                    }
                    if let Taken::New(job) = ahead {
                        crate::texture::ahead::send(job);
                    }
                });
            }
            if ahead.is_none() && crate::residency::upload_refused() {
                served = false;
                break;
            }
            let late = late && ahead.is_none();
            let _ = crate::residency::take_staging_deferred();
            if let Some(view) = &view
                && ahead.is_none()
            {
                // (What was found mapped of it a moment ago is not asked
                // again, unless the host copy may need more.)
                crate::texture::PICKING.set(Some(there.filter(|_| partly.is_none()).unwrap_or(u64::MAX)));
                timed(3, || readable(list, sampled.kind, view));
                crate::texture::PICKING.set(None);
            }
            // A failed or deferred staging allocation leaves this slot due.
            // Publishing it or marking it served would lose the only retry for
            // some materials.
            if ahead.is_none()
                && (crate::residency::take_staging_deferred() || crate::residency::upload_refused())
            {
                served = false;
                break;
            }
            if let (Some(sync), Some(key), Some(handle)) = (sync.as_deref_mut(), bake_key, heap.handle(index)) {
                if let Some(copy) = crate::resource::host_copy(resource) {
                    sync.keep.push(copy);
                }
                sync.publish.push((index, handle, key));
            }
            if moved && let (Some(handle), Some(key)) = (heap.handle(index), upload_key) {
                crate::resource::PARK_CHECK[crate::resource::CHECK_DEFERRED].fetch_add(1, Ordering::Relaxed);
                shown(2, || host.texture_slot_flip_moved(list, index, handle, key));
            } else if shows_other && let (Some(handle), Some(key)) = (heap.handle(index), upload_key) {
                shown(2, || host.texture_slot_flip(list, index, handle, key));
            }
            if late && let (Some(handle), Some(key)) = (heap.handle(index), upload_key) {
                shown(1, || host.texture_slot_show_after(list, index, handle, key));
            }
            #[cfg(feature = "diagnostics")]
            if crate::book::on()
                && let Some(texture) = texture.filter(|t| crate::pool::fresh(t))
            {
                use windows::core::Interface;
                let raw = texture.as_raw() as usize;
                let asked = crate::host::submissions();
                list.defer_host(move || {
                    let (started, finished) = crate::host::submissions();
                    crate::book::note(raw, || {
                        format!(
                            "; upload for slot {index} recorded at submissions {asked:?}, sent as submission {started} (finished {finished}) at {:.3} s",
                            crate::host::now_ms() as f64 / 1e3
                        )
                    });
                });
            }
            // A texture view the host refuses removes the device: name it.
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !GONE.load(Ordering::Relaxed)
                && let Some(why) = rest(6, crate::descriptor::host::device_removed)
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                crate::host::log_removal_context();
                return false;
            }
            let (bytes, whole) = rest(5, || crate::texture::staged(resource, there.is_none())).unwrap_or((0, true));
            // Not all of it there: looked at again next frame, and from
            // then on as a slot with nothing new (a placed texture: until
            // more of it is mapped; a texture object at an address the
            // title mapped: again in 120 frames, as before).
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => (!whole).then_some((frame + 120, 0)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if tabled {
                // Nothing was staged here, so nothing is counted or spent,
                // and the staging buffer stays: taking it away made the
                // next draw that reads the texture through a table stage,
                // detile and upload all of it once more.
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                outcome(slot_outcome::TABLED);
                tells.tell(index, write, Told::Done(again));
                continue;
            }
            // Uploaded: the list holds the staging buffer until it has run;
            // a table read, or the next look at a texture not all mapped
            // yet, makes it anew. (Kept for those until now: every partly
            // streamed texture of the heap held a staging buffer of its full
            // size for good.)
            outcome(if ahead.is_some() { slot_outcome::AHEAD } else { slot_outcome::LISTED });
            let staged_fingerprint = rest(2, || {
                let memory = if again.is_none() && heap_recheck() { crate::texture::staged_memory(resource) } else { None };
                memory.map(|(at, len)| (at, len, crate::texture::fingerprint(at, len)))
            });
            rest(6, || crate::texture::unstage(resource));
            SPENT.fetch_add(bytes, Ordering::Relaxed);
            since_asked += bytes;
            if first_upload || (room && since_asked >= 32 << 20) {
                since_asked = 0;
                // The next first-upload check and its window use this same budget sample.
                (memory, room) = rest(6, || {
                    let current = crate::host::host().and_then(|h| h.video_memory());
                    (current, crate::resource::room(current))
                });
                if crate::pool::park_on() {
                    crate::pool::park_card_room(room, memory);
                }
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            tells.tell(index, write, match staged_fingerprint {
                // Whole and uploaded: looked at again (see above).
                Some((at, len, print)) => {
                    let (wait, looks) = first_look(at, again_in, looks_next);
                    Told::Recheck(frame + wait, (at, len), print, looks, frame)
                }
                None => Told::Done(again),
            });
        }
        // Told before anything after the loop looks at the queue.
        tells.flush();
        if let Some(mut slot_claims) = slot_claims.take() {
            slot_claims.release();
            crate::texture::claim::PASSED.fetch_add(slot_claims.passed, Ordering::Relaxed);
        }
        if sync.is_none() && baking && served {
            BAKE_SERVED.store(host.texture_news().0 + 1, Ordering::Relaxed);
        }
        let took = began.elapsed().as_nanos() as u64;
        HEAP_TEXTURE_NANOS[4].fetch_add(took, Ordering::Relaxed);
        HEAP_TEXTURE_PASSES[3 + kind].fetch_add(took, Ordering::Relaxed);
        // (From the two readings above: no clock read of its own, and
        // nothing with the record off.)
        if crate::bench::on() {
            TEX_PASS[0].fetch_add(before_loop.saturating_add(took), Ordering::Relaxed);
            TEX_PASS[1].fetch_add(1, Ordering::Relaxed);
        }
        if frame_pass && texspk_pass_ms().is_some() {
            PASS_FRAME_NANOS.fetch_add(took, Ordering::Relaxed);
        }
        served
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: u32) {
        // It may write the arguments a window holds clamped.
        self.window = None;
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            if list.is_native_compute() {
                crate::host::fail(format_args!("the configured shader skip is incompatible with native Compute"));
            }
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            if list.is_native_compute() {
                crate::host::fail(format_args!("the disabled structure builder is incompatible with native Compute"));
            }
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            if list.is_native_compute() {
                crate::host::fail(format_args!("a native Compute Dispatch has no compiled pipeline"));
            }
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            if list.is_native_compute() {
                crate::host::fail(format_args!("a native Compute Dispatch requires a compute pipeline"));
            }
            once!("a dispatch with a graphics pipeline");
            return;
        }
        if self.sky_miss_left_out(p) {
            if list.is_native_compute() {
                crate::host::fail(format_args!("the configured ray miss substitution is incompatible with native Compute"));
            }
            return;
        }
        if !self.bind(list, p, true) {
            if list.is_native_compute() {
                crate::host::fail(format_args!("a native Compute Dispatch could not bind its resources"));
            }
            DROPPED.fetch_add(1, Ordering::Relaxed);
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_rests("one of its dispatches could not be bound");
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_builder(self.pipeline as This) {
            crate::capture::op(list as *const _ as usize, || format!("builder {}", p.name));
            self.list_dropped_roots([x, y, z]);
        }
        // Counted in threads: whole groups of them, and the program is told
        // how many of the last one run, where it asks (its `bind` set that to
        // all of them).
        let size = (flags & THREAD_DIMENSIONS != 0 && thread_dimensions())
            .then(|| p.stages.first().and_then(|s| s.translated().threads))
            .flatten();
        let threads = [x, y, z];
        let [x, y, z] = size.map_or(threads, |size| dispatch_groups(threads, size));
        if size.is_some() {
            if !crate::pipeline::is_builder(self.pipeline as This) {
                once!(pipeline = p.name, "a dispatch counted in threads that is not the structure builder's");
            }
            if let Some((param, word)) = compute_word(p, xorcist_shader::emit::USER_DISPATCH_THREADS_X) {
                // SAFETY: an open list; the root signature has the word.
                unsafe { list.list.SetComputeRoot32BitConstant(param, threads[0], word) };
            }
        }
        note_defrag(p, Some(u64::from(x) * u64::from(y) * u64::from(z)));
        #[cfg(windows)]
        if crate::hwrt::requested()
            && let Some(s) = p.stages.first()
        {
            crate::hwrt::note_dispatch(&s.translated().host.ray_queries);
        }
        #[cfg(feature = "diagnostics")]
        let samples = self.sample_pass_textures(list, p);
        // SAFETY: an open list with everything set.
        unsafe { list.list.Dispatch(x, y, z) };
        #[cfg(feature = "diagnostics")]
        list.finish_pass_samples(&samples);
        if list.is_native_compute() {
            list.finish_mapped_texture_uses();
        }
        if crate::barstat::on() {
            let access = self.barstat_access(p, true);
            self.bar.dispatch(access, false);
        }
        self.buffers_written();
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient)
            && crate::ambient::on(role)
            && ![x, y, z].contains(&0)
            && self.ambient(list, p, role)
        {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
        self.finish_depth_writes(list);
    }

    #[cfg(feature = "diagnostics")]
    fn note_pass_inputs(&mut self, shader: &str, compute: bool, made: &Few<(u8, u32), 16>,
        constants: &crate::capture::pass::Constants,
    ) {
        use crate::capture::pass::{self, Binding, BoundInput};
        for request in pass::for_shader(shader) {
            let Binding::Table { root, dwords } = request.binding else { continue };
            let input = (|| {
                let Root::Table(table) = self.roots_ref(compute).get(usize::from(root))? else { return None };
                let guest = table.checked_add(u64::from(dwords) * 4)?;
                let heap = self.heap_of(*table)?;
                let native = heap.host()?;
                let base = made.iter().find(|&&(slot, _)| slot == root).map(|&(_, bytes)| bytes / 32)
                    .or_else(|| heap.index(*table))?;
                if dwords % 8 != 0 { return None }
                let index = base.checked_add(dwords / 8)?;
                let view = crate::descriptor::view(guest)?;
                match &view {
                    View::Constant(address, _) => {
                        let (_, bound) = constants.iter().rev().find(|(key, _)| *key == (native.id(), index))?;
                        Some(BoundInput::Constant(bound.clone().at_title_view(guest, *address)))
                    }
                    View::Shader(..) | View::Placed(..) | View::Unordered(..) => {
                        let source = native.shown(index)?;
                        let is_buffer = match &view {
                            View::Placed(_, resource, _) => resource[0] == D3D12_RESOURCE_DIMENSION_BUFFER.0 as u32,
                            View::Shader(_, Some(desc)) => desc[1] == D3D12_SRV_DIMENSION_BUFFER.0 as u32,
                            View::Unordered(_, _, Some(desc)) => desc[1] == D3D12_UAV_DIMENSION_BUFFER.0 as u32,
                            _ => false,
                        };
                        if is_buffer {
                            let (address, bytes) = bounded_buffer_range(&view)?;
                            let buffer = pass::BufferRange::from_shadow(source, address, bytes)?.at_title_view(guest, address);
                            Some(match view {
                                View::Unordered(..) | View::Placed(true, ..) => BoundInput::WritableBuffer(buffer),
                                _ => BoundInput::Buffer(buffer),
                            })
                        } else {
                            Some(BoundInput::Texture(source, guest))
                        }
                    }
                    _ => None,
                }
            })();
            if let Some(input) = input {
                self.pass_inputs.push((request, input));
            } else {
                request.unavailable("no snapshot of the native table slot in this binding");
            }
        }
    }

    #[cfg(feature = "diagnostics")]
    fn sample_pass_textures(&mut self, list: &HostList, pipeline: &HostPipeline) -> Vec<usize> {
        use crate::capture::pass::{self, Binding, BoundInput};
        let mut samples: Vec<_> = self.pass_inputs.drain(..).filter_map(|(request, input)| match input {
            BoundInput::Texture(texture, guest) => {
                let sample = list.sample_pass_texture(request, guest as usize, &texture)?;
                let view = crate::descriptor::view(guest);
                let alias = (|| {
                    let View::Placed(false, desc, words) = view.as_ref()? else { return None };
                    let address = u64::from(words[10]) | u64::from(words[11]) << 32;
                    let current = crate::resource::hold_texture_at_made(address, desc)?;
                    crate::resource::alias_of(current.get()).map(|source| source.get() as usize)
                })();
                tracing::info!(binding = ?request.binding, handle = format_args!("{guest:#x}"),
                    ?view, alias = ?alias.map(|source| format!("{source:#x}")), epoch = list.epoch(), "captured a native table texture");
                Some(sample)
            }
            BoundInput::Constant(constant) => list.sample_pass_buffer(request, &constant, true, false),
            BoundInput::Buffer(buffer) => list.sample_pass_buffer(request, &buffer, false, false),
            BoundInput::WritableBuffer(buffer) => list.sample_pass_buffer(request, &buffer, false, true),
        }).collect();
        samples.extend(pipeline.stages.iter().flat_map(|stage| pass::for_shader(&stage.shader.hash))
            .filter_map(|request| match request.binding {
                Binding::Table { .. } | Binding::IndirectDispatch | Binding::IndirectSource => None,
                Binding::DepthTarget => {
                    let bound = self.host_targets.as_ref().filter(|_| !pipeline.compute)?;
                    let Some((texture, view)) = bound.depth.as_ref() else {
                        request.unavailable("no live depth attachment");
                        return None;
                    };
                    if let Some(view) = view {
                        // SAFETY: Texture2D is the indicated union member.
                        if view.ViewDimension != D3D12_DSV_DIMENSION_TEXTURE2D
                            || unsafe { view.Anonymous.Texture2D.MipSlice } != 0
                        {
                            request.unavailable("requires the mip-zero Texture2D attachment");
                            return None;
                        }
                    }
                    let sample = list.sample_pass_texture(request, self.depth, texture)?;
                    if let Some((depth, depth_bounds)) = crate::pipeline::depth_stencil_state(self.pipeline as This) {
                        tracing::info!(pipeline = %pipeline.name, ?depth, depth_bounds,
                            stencil_ref = ?self.stencil, epoch = list.epoch(), "captured a native DSV pass");
                    }
                    Some(sample)
                }
                Binding::RenderTarget(slot) => {
                    let bound = self.host_targets.as_ref().filter(|_| !pipeline.compute)?;
                    let slot = usize::from(slot);
                    let Some((Some(texture), _)) = bound.colour.get(slot) else {
                        request.unavailable("no live colour attachment at that slot");
                        return None;
                    };
                    // BoundTargets retains typed null RTV slots. State::targets
                    // contains only live guest resources.
                    let live = bound.colour[..slot].iter().filter(|(texture, _)| texture.is_some()).count();
                    let &resource = self.targets.get(live)?;
                    list.sample_pass_texture(request, resource, texture)
                }
            }));
        samples
    }

    /// Which surfaces a dispatch of the reflections' miss program (`CS_RayMiss`) is of: its first
    /// root constant (`crate::ambient::MISS_OPAQUE`, `MISS_ALPHA`, then water's); `u32::MAX` if unknown.
    fn miss_layer(&self, p: &HostPipeline) -> u32 {
        p.stages
            .first()
            .map(|s| s.translated())
            .and_then(|t| t.used.iter().find(|u| u.root == RootType::Constants))
            .and_then(|u| match self.roots_ref(true).get(usize::from(u.slot)) {
                Some(Root::Constants(c)) => c.first().copied(),
                _ => None,
            })
            .unwrap_or(u32::MAX)
    }

    /// The legacy non-DXR mode can leave out the opaque reflections miss
    /// program unless `XORCIST_RAYMISS_KEEP=1`. Without ray-tracing structures
    /// nearly every ray the screen-space march does not resolve reaches it, and it gives each the
    /// sky's light: on floors seen at a grazing angle, a white grain the title's denoiser cannot
    /// smooth (play session 2026-11-27, the house's parquet). Left out, those rays keep what the
    /// screen-space passes found. The transparent layer's runs: left out too, glass reflections
    /// formed in squares and slow shapes (RTX 5060 Ti, 2026-12-01). Water's are kept: without
    /// them its reflections hold earlier frames' bytes.
    fn sky_miss_left_out(&self, p: &HostPipeline) -> bool {
        static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        !*KEEP.get_or_init(|| crate::hwrt::requested() || crate::switch::on("XORCIST_RAYMISS_KEEP"))
            && p.stages.first().and_then(|s| s.shader.ambient) == Some(crate::ambient::Role::Miss)
            && self.miss_layer(p) == crate::ambient::MISS_OPAQUE
    }

    /// The stand-in for the indirect light after a dispatch of `p`
    /// (`crate::ambient`). Whether it recorded anything.
    fn ambient(&self, list: &HostList, p: &HostPipeline, role: crate::ambient::Role) -> bool {
        use crate::ambient::{AIR, DEPTH, LIGHT, MISS_DEPTH, MISS_LIGHT, MissNote, RADIANCE, Role, Views};
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        // Which surfaces the miss program's rays are of (its first root
        // constant): water's reflections are left as they are (the depth
        // here is of what lies under it).
        let layer = match role {
            Role::Miss => self.miss_layer(p),
            _ => 0,
        };
        // The alpha layer only with XORCIST_AMBIENT_SPECULAR_ALPHA=1: its pixels
        // are of transparent surfaces (glass, foam, wakes on water) and the
        // depth read is the opaque one behind them; outdoors on water that is
        // the bottom, the reflected direction is wrong and the estimate dark
        // (play session 2026-11-27: dark patches on the water around a boat).
        // On again by default (2026-11-27): those dark patches were water tiles the tile
        // list had dropped (`XORCIST_LOOPS_WAVE`), not this; without it glass in a dark room
        // mirrors the bright sky (run fix2, spectacles 75 s into the opening). `=0`: off.
        let alpha_too = !std::env::var("XORCIST_AMBIENT_SPECULAR_ALPHA").is_ok_and(|v| v.trim() == "0");
        if role == Role::Miss
            && !(layer == crate::ambient::MISS_OPAQUE || (alpha_too && layer == crate::ambient::MISS_ALPHA))
        {
            crate::ambient::note_miss(MissNote::Water);
            return false;
        }
        let Some(heap) = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()
        else {
            return false;
        };
        // The title resources of the shader views found, by their handle: the
        // depth the pass reads is made readable before it runs (it may still
        // be in the depth-read state the title's draws left it in).
        let found_views: std::cell::RefCell<Vec<(u64, usize)>> = std::cell::RefCell::default();
        let entry = |kind: ResourceType, (slot, offset): (u8, u32)| {
            t.used.iter().find(|u| {
                u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return None;
            };
            // A view of a texture the title placed in its memory is a placed
            // record; its host texture is the one placed_texture names (run
            // final-3: the miss program's depth and most of its textures).
            let view = crate::descriptor::view(table + u64::from(offset) * 4)?;
            let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
            let resource = match view {
                View::Shader(r, _) | View::Unordered(r, ..) => r,
                _ => return None,
            };
            let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
                Some(m) => m.1,
                None => self.user_value(true, slot, RootType::Table, 0),
            };
            let host = crate::resource::host_resource(resource as This)?;
            // SAFETY: a live resource.
            let desc = unsafe { host.GetDesc() };
            let handle = heap.gpu_handle((start + offset * 4) / 32);
            if kind == ResourceType::Srv {
                found_views.borrow_mut().push((handle.ptr, resource));
            }
            Some((desc, handle))
        };
        let at = match role {
            Role::Resolve => LIGHT,
            Role::Radiance => RADIANCE,
            Role::Air => AIR,
            Role::Miss => MISS_LIGHT,
        };
        // Variants of the miss program bind the rays' image and the depth at
        // other places of their tables than the one found first (run
        // final-1: 416 of 472 dispatches had "other tables"): where the
        // usual place has none, the first table entry of that kind that
        // fits (a 2D R11G11B10 image; a 2D 32-bit depth at least its size).
        // A depth-stencil texture's view of its stencil plane (formats
        // X32_TYPELESS_G8X24_UINT, X24_TYPELESS_G8_UINT, or a 2D view of plane
        // 1) is no depth: the estimate made of it puts every point far away
        // with its normal to the camera (flat floors). Seen in the capture
        // haze2: after the _ReflectiveCaustics variant 34fb51b8a0312e82 the
        // place (0,464) named #6481's stencil plane.
        // (The description's words are D3D12_SHADER_RESOURCE_VIEW_DESC's: its
        // union starts at word 4, so a 2D view's plane is word 6; word 5 is
        // its levels, which run final-3 mistook for the plane.)
        fn stencil_view(view: Option<View>) -> bool {
            let view = view.map(|v| crate::descriptor::host::placed_texture(&v).unwrap_or(v));
            match view {
                Some(View::Shader(_, Some(d))) => {
                    matches!(crate::resource::pc_format(d[0]), 22 | 47) || (d[1] == 4 && d[6] == 1)
                }
                _ => false,
            }
        }
        let stencil_at = |(slot, offset): (u8, u32)| {
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return false;
            };
            stencil_view(crate::descriptor::view(table + u64::from(offset) * 4))
        };
        let depth_like = |d: &D3D12_RESOURCE_DESC| {
            use windows::Win32::Graphics::Dxgi::Common::{
                DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
            };
            d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                && matches!(
                    d.Format,
                    DXGI_FORMAT_R32_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT
                        | DXGI_FORMAT_R32G8X24_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                        | DXGI_FORMAT_R24G8_TYPELESS
                        | DXGI_FORMAT_D24_UNORM_S8_UINT
                )
        };
        let scan = |kind: ResourceType, fits: &dyn Fn(&D3D12_RESOURCE_DESC) -> bool| {
            t.used
                .iter()
                .filter(|u| u.kind == kind && u.root == RootType::Table)
                .filter(|u| kind != ResourceType::Srv || !stencil_at((u.slot, u.table_offset_dwords)))
                .filter_map(|u| entry(kind, (u.slot, u.table_offset_dwords)))
                .find(|(desc, _)| fits(desc))
        };
        let image = match role {
            Role::Miss => entry(ResourceType::Uav, at).or_else(|| {
                scan(ResourceType::Uav, &|d| {
                    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.Format.0 == 26
                })
            }),
            _ => entry(ResourceType::Uav, at),
        };
        // The optional neutral probe pass has no depth dependency. It has
        // its own root signature and must also work when real depth exists.
        let neutral_view = || {
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(at.0)) else { return false };
            let Some(view) = crate::descriptor::view(table + u64::from(at.1) * 4) else { return false };
            match crate::descriptor::host::placed_texture(&view).unwrap_or(view) {
                View::Unordered(_, _, words) => crate::ambient::neutral_uav(words.as_ref()),
                _ => false,
            }
        };
        if role == Role::Resolve && crate::ambient::neutral_level().is_some() && neutral_view()
            && let Some((desc, handle)) = image.as_ref()
            && crate::ambient::neutral_after(list, role, desc, *handle)
        {
            return true;
        }
        let usual_depth = |at: (u8, u32)| {
            if stencil_at(at) {
                static STENCIL: AtomicU64 = AtomicU64::new(0);
                if STENCIL.fetch_add(1, Ordering::Relaxed) == 0 {
                    tracing::info!(?role, ?at, "stand-in: the depth place names a stencil plane; another depth view of the tables is taken (counted once)");
                }
                None
            } else {
                entry(ResourceType::Srv, at)
            }
        };
        let depth = match role {
            Role::Resolve => usual_depth(DEPTH).or_else(|| {
                let size = image.as_ref().map(|(d, _)| (d.Width, d.Height));
                scan(ResourceType::Srv, &|d| depth_like(d) && size == Some((d.Width, d.Height)))
            }),
            Role::Miss => usual_depth(MISS_DEPTH)
                .filter(|(d, _)| {
                    image.as_ref().is_some_and(|(i, _)| {
                        d.Width.abs_diff(i.Width * 2) <= 1 && u64::from(d.Height).abs_diff(u64::from(i.Height) * 2) <= 1
                    })
                })
                .or_else(|| {
                let half = image.as_ref().map(|(d, _)| (d.Width, d.Height));
                // The picture's depth: twice the rays' image each way (run
                // final-4: a looser match took another depth texture, which the
                // size check then refused, "another image").
                scan(ResourceType::Srv, &|d| {
                    use windows::Win32::Graphics::Dxgi::Common::{
                        DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_TYPELESS,
                        DXGI_FORMAT_R32G8X24_TYPELESS,
                    };
                    depth_like(d)
                        && matches!(
                            d.Format,
                            DXGI_FORMAT_R32_TYPELESS
                                | DXGI_FORMAT_D32_FLOAT
                                | DXGI_FORMAT_R32G8X24_TYPELESS
                                | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                        )
                        && half.is_some_and(|(w, h)| {
                            d.Width.abs_diff(w * 2) <= 1 && u64::from(d.Height).abs_diff(u64::from(h) * 2) <= 1
                        })
                })
            })
            .or_else(|| {
                // In the opening's cutscenes the miss program's own places hold no depth of
                // the picture (its usual place a 1x1 texture; run loops1: no stand-in for 80 s,
                // reflections of the bright sky in dark rooms and on eyes). The picture's
                // depth is still in the frame's table, at a place this program does not read
                // (capture haze2: place 752 of table 0, the depth plane of the depth-stencil
                // target; place 448 its stencil plane). So: every place of that table, the
                // depth-stencil target's depth plane first, then any 32-bit depth of that size.
                use windows::Win32::Graphics::Dxgi::Common::{
                    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_TYPELESS,
                    DXGI_FORMAT_R32G8X24_TYPELESS,
                };
                let (w, h) = image.as_ref().map(|(d, _)| (d.Width, d.Height))?;
                let Some(Root::Table(table)) = self.roots_ref(true).first() else { return None };
                let start = match self.ambient_tables.iter().find(|m| m.0 == 0) {
                    Some(m) => m.1,
                    None => self.user_value(true, 0, RootType::Table, 0),
                };
                let mut plain = None;
                for offset in (0..1600u32).step_by(8) {
                    let Some(view) = crate::descriptor::view(table + u64::from(offset) * 4) else { continue };
                    if stencil_view(Some(view.clone())) {
                        continue;
                    }
                    let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
                    let View::Shader(resource, _) = view else { continue };
                    let Some(host) = crate::resource::host_resource(resource as This) else { continue };
                    // SAFETY: a live resource.
                    let d = unsafe { host.GetDesc() };
                    let fits = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                        && d.Width.abs_diff(w * 2) <= 1
                        && u64::from(d.Height).abs_diff(u64::from(h) * 2) <= 1;
                    if !fits {
                        continue;
                    }
                    let found = (d, heap.gpu_handle((start + offset * 4) / 32));
                    found_views.borrow_mut().push((found.1.ptr, resource));
                    match d.Format {
                        DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => {
                            static WIDE: AtomicU64 = AtomicU64::new(0);
                            if WIDE.fetch_add(1, Ordering::Relaxed) == 0 {
                                tracing::info!(offset, "reflections stand-in: the picture's depth taken from the frame's table, a place the miss program does not read (counted once)");
                            }
                            return Some(found);
                        }
                        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT if plain.is_none() => plain = Some(found),
                        _ => {}
                    }
                }
                plain
            }),
            Role::Radiance | Role::Air => image,
        };
        // The rays' image alone, for a miss program whose tables hold no depth
        // of the picture (`crate::ambient::without_depth`).
        let without_depth = |of: &D3D12_RESOURCE_DESC, image: D3D12_GPU_DESCRIPTOR_HANDLE| {
            role == Role::Miss
                && of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                && of.Format.0 == 26
                && crate::ambient::without_depth(list, &Views {
                    image,
                    depth: image,
                    size: [of.Width as u32, of.Height],
                    slices: 1,
                    depth_size: [of.Width as u32, of.Height],
                })
        };
        let (Some((of, image)), Some((seen, depth))) = (image, depth) else {
            once!(?role, "no stand-in for the indirect light: other tables");
            // With the image and no depth: the light around, without a
            // direction, if that is asked for.
            let bound = image.is_some_and(|(of, image)| without_depth(&of, image));
            if role == Role::Miss {
                crate::ambient::note_miss(if bound { MissNote::Bound } else { MissNote::NotReady });
                // Once per program: what its tables hold, so one run names
                // the place of the rays' image and of the depth.
                static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                if seen.len() < 16 && !seen.contains(&p.name) {
                    seen.push(p.name.clone());
                    let held: Vec<String> = t
                        .used
                        .iter()
                        .filter(|u| u.root == RootType::Table && matches!(u.kind, ResourceType::Uav | ResourceType::Srv))
                        .map(|u| {
                            let at = (u.slot, u.table_offset_dwords);
                            match entry(u.kind, at) {
                                Some((d, _)) => format!(
                                    "{:?}{:?} {}x{} f{} dim{}{}",
                                    u.kind,
                                    at,
                                    d.Width,
                                    d.Height,
                                    d.Format.0,
                                    d.Dimension.0,
                                    if stencil_at(at) { " stencil" } else { "" }
                                ),
                                None => format!("{:?}{:?} -", u.kind, at),
                            }
                        })
                        .collect();
                    tracing::info!(program = %p.name, tables = %held.join("; "), "reflections stand-in: a miss program whose rays' image or depth was not found");
                }
            }
            return bound;
        };
        // (R32_UINT holding R9G9B9E5; R11G11B10_FLOAT.)
        let format = if role == Role::Resolve { 42 } else { 26 };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        // The miss program's image is of half the picture's size, its depth
        // (32-bit) of the whole.
        let sizes = match role {
            Role::Miss => {
                use windows::Win32::Graphics::Dxgi::Common::{
                    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_FLOAT,
                    DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
                };
                matches!(
                    seen.Format,
                    DXGI_FORMAT_R32_TYPELESS
                        | DXGI_FORMAT_R32_FLOAT
                        | DXGI_FORMAT_D32_FLOAT
                        | DXGI_FORMAT_R32G8X24_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                ) && seen.Width >= of.Width
                    && seen.Height >= of.Height
                    && seen.Width <= of.Width * 4
            }
            _ => (seen.Width, seen.Height) == (of.Width, of.Height),
        };
        if of.Format.0 != format || !sizes || volume != (role == Role::Air) {
            once!(?role, format = of.Format.0, "no stand-in for the indirect light: another image");
            // The image is the rays', the depth found is not the picture's.
            if without_depth(&of, image) {
                crate::ambient::note_miss(MissNote::Bound);
                return true;
            }
            if role == Role::Miss {
                crate::ambient::note_miss(MissNote::NotReady);
            }
            return false;
        }
        // The depth the pass reads (Resolve and Miss; Radiance and Air read
        // none): a shader resource, and still depth-read for the title's
        // draws that test it (D3D12 debug layer message 538 otherwise). A
        // texture that is no depth target takes the shader states only.
        let depth_title = found_views.borrow().iter().find(|(h, _)| *h == depth.ptr).map(|&(_, r)| r);
        if let Some(resource) = depth_title {
            let state = if seen.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) {
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            // The depth is read by the pass, not by the title's program
            // (a place of its tables it may not even declare): mode 2 reads
            // an aliased one only if this list shows it still holds its
            // tiles (the title's own use of it in this list, the program's
            // binding included, nothing on its pages since); else no
            // stand-in for this one (counted).
            if !list.layer_may_read(resource as This, crate::alias_rt::Site::Ambient) {
                return false;
            }
            // (The ambient pass's read: the layer's, `crate::alias_rt::Via::Layer`.)
            crate::alias_rt::layer(crate::alias_rt::Site::Ambient, || {
                crate::list::ensure_state(list, resource as This, state);
            });
        }
        let ran = crate::ambient::after(list, role, &Views {
            image,
            depth,
            size: [of.Width as u32, of.Height],
            slices: u32::from(of.DepthOrArraySize),
            depth_size: [seen.Width as u32, seen.Height],
        });
        if ran && role == Role::Miss {
            crate::ambient::note_miss(MissNote::Ran(layer));
        }
        ran
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for (&RootViewBinding { slot, .. }, is_cbv) in stage
                .root_cbvs
                .iter()
                .map(|b| (b, true))
                .chain(stage.root_srvs.iter().chain(&stage.root_uavs).map(|b| (b, false)))
            {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = if is_cbv {
                        match crate::shadow::find_root_cbv(*address) {
                            Some(crate::shadow::RootCbv::Shadow(s)) => Some((s.gpu(*address), s.left(*address))),
                            _ => None,
                        }
                    } else {
                        crate::shadow::find(*address, 1).map(|s| (s.gpu(*address), s.left(*address)))
                    };
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

    /// For the frame listing, after a draw whose shader `XORCIST_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let Some(stage) = p.stages.iter().find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(heap, &format!("table:{label}"), 0, index)),
                        None => {
                            let _ = write!(text, "\n    ~table {label} title=[{}]", view_state(Some(&view)));
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t.used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        }
        let words: Vec<u32> =
            bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }

    /// A mesh draw under `XORCIST_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&mut self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = clamp_scissor(RECT { left: 0, top: 0, right: 1, bottom: 1 }, self.target_bounds);
            self.host_scissors.clear();
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else {
            self.sync_scissors(list, true);
        }
    }

    /// Records the three group counts supplied by the command list.
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, groups: [u32; 3]) {
        self.window = None;
        let grid = direct_mesh_grid(groups);
        if grid.map(|(dims, _)| dims) != Some(groups) {
            once!(?groups, "mesh dispatch exceeds D3D12 grid limits");
        }
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", groups[0], 0);
        if tracing::enabled!(target: "xorcist_gpu::htile_binding", tracing::Level::TRACE)
            && crate::resource::mapped_htile(self.depth as This)
        {
            tracing::trace!(target: "xorcist_gpu::htile_binding", host_list = ?list.list, ?groups,
                pipeline = format_args!("{:#x}", self.pipeline), "physical depth mesh grid");
        }
        let ran = if let Some(([x, y, z], _total)) = grid
            && mesh_test() != 1
            && mesh_kept(self.pipeline)
            && self.prepare_for(list, false, true)
        {
            match list.list.cast::<ID3D12GraphicsCommandList6>() {
                Ok(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}x{y}x{z}"), false));
                    self.mesh_scissor(list, true);
                    let pipeline = crate::pipeline::host_pipeline(self.pipeline as This);
                    #[cfg(feature = "diagnostics")]
                    if let Some(p) = pipeline {
                        list.ran_indirect(p.pso.as_raw() as usize, &p.name, crate::host::indirects::DIRECT, _total, &self.user);
                    }
                    #[cfg(feature = "diagnostics")]
                    let samples = pipeline.map_or_else(Vec::new, |p| self.sample_pass_textures(list, p));
                    if let Some(guard) = &self.bindless_guard { guard.enable(list); }
                    // SAFETY: an open list with the pipeline bound and a grid within host limits.
                    unsafe { l6.DispatchMesh(x, y, z) };
                    if let Some(guard) = &self.bindless_guard { guard.disable(list); }
                    #[cfg(feature = "diagnostics")]
                    list.finish_pass_samples(&samples);
                    self.drew(list, pipeline);
                    self.mesh_scissor(list, false);
                    self.finish_depth_writes(list);
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    true
                }
                Err(_) => false,
            }
        } else {
            false
        };
        if !ran {
            self.note_draw_failure(list);
        }
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> = census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by_key(|r| std::cmp::Reverse(r.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self.scissors.first().map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    /// Admit mapped views and bounded volatile raw buffers with a known
    /// access range. Static colour SRVs may share a representation with UAVs
    /// when their subresource selections are disjoint.
    fn native_compute_tables(&self, plan: &TablePlan, root_uav: bool) -> bool {
        let mut colour_views = Vec::new();
        let mut first_writer = None;
        let mut distinct_writers = false;
        let mut writers = 0;
        let mut late_texture_writers = 0;
        let mut static_mapped_texture_read = false;
        let mut note_writer = |resource| {
            writers += 1;
            distinct_writers |= *first_writer.get_or_insert(resource) != resource;
        };
        let admitted = plan.groups.iter().all(|group| {
            let Some(&Root::Table(table)) = self.compute.get(usize::from(group.slot)) else { return false };
            let Some(heap) = self.heap_of(table) else { return false };
            let Some(host) = heap.host() else { return false };
            if let Some((_, late_views, _)) = self.native_late_views(group) {
                for (_, _, view) in late_views {
                    if let View::Unordered(resource, ..) = view {
                        note_writer(resource);
                        late_texture_writers += usize::from(crate::resource::mapped_colour_uav(resource as This));
                    }
                }
                return true;
            }
            group.indexed.is_empty() && !heap.samplers() && !group.needs_snapshot(heap, host.count(), table)
                && group.entries.iter().all(|entry| {
                    let Some(handle) = table.checked_add(u64::from(entry.table_offset_dwords) * 4) else { return false };
                    heap.index(handle).is_some_and(|index| index < host.count())
                        && crate::descriptor::view(handle).is_some_and(|view| {
                            match (&view, entry.kind) {
                                (View::Shader(resource, desc), ResourceType::Srv) => {
                                    static_mapped_texture_read |= crate::resource::mapped_texture(*resource as This).is_some();
                                    if crate::resource::mapped_colour_uav(*resource as This) {
                                        colour_views.push((*resource, ResourceType::Srv,
                                            crate::texture::mapped_colour_srv(*resource as This, desc.as_ref())));
                                    }
                                    crate::resource::mapped_texture_planes(*resource as This).is_some_and(|planes|
                                        planes.len() == 1 || !self.volatile_table_entry(group.slot, entry))
                                        || (!self.volatile_table_entry(group.slot, entry)
                                            && native_depth_srv(*resource as This).is_some())
                                }
                                (View::Unordered(resource, ..), ResourceType::Uav) => {
                                    note_writer(*resource);
                                    if self.volatile_table_entry(group.slot, entry) {
                                        return false;
                                    }
                                    if let Some((_, _, selection)) = native_colour_uav(&view) {
                                        colour_views.push((*resource, ResourceType::Uav, Some(selection)));
                                        true
                                    } else {
                                        native_depth_uav(&view).is_some()
                                    }
                                }
                                _ => false,
                            }
                        })
                })
        });
        // Guest GPU VAs may map to the same physical pages at Execute.
        // Separate writable representations cannot merge unknown texel writes
        // from the same Dispatch if their physical ranges alias.
        admitted && (late_texture_writers == 0 || writers == late_texture_writers && !root_uav && !static_mapped_texture_read)
            && colour_views.iter().all(|(resource, kind, write)| {
            *kind != ResourceType::Uav || !(distinct_writers || root_uav)
                && colour_views.iter().filter(|(other, other_kind, _)| resource == other && *other_kind == ResourceType::Srv)
                    .all(|(_, _, read)| write.as_ref().zip(read.as_ref()).is_some_and(|(write, read)| !write.intersects(read)))
        })
    }

    fn table_entry(
        &self,
        list: &HostList,
        u: &UsedResource,
        compute: bool,
        flusher: &mut Option<crate::descriptor::host::QueueFlusher<'static>>,
    ) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TableEntries, 1);
        // The same entry brought up to date in this list for the same
        // reader, with nothing changed in the list since: done already.
        let key: Option<SameEntry> = (table_same() && u.kind != ResourceType::Uav).then(|| {
            // SAFETY: a descriptor slot in title memory.
            let record = unsafe { (handle as *const [u64; 4]).read_unaligned() };
            (handle, std::ptr::from_ref(heap) as usize, u.kind, record, TESTED_DEPTH.get().0)
        });
        if let Some(key) = &key {
            let epoch = list.epoch();
            let known = SAME_ENTRIES.with_borrow_mut(|(at, seen)| {
                if *at != epoch {
                    *at = epoch;
                    seen.clear();
                }
                seen.iter().find(|(k, _)| k == key).map(|&(_, depth)| depth)
            });
            if let Some(depth) = known {
                if depth {
                    TESTED_DEPTH.set((key.4, true));
                }
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TableEntriesSame, 1);
                return;
            }
        }
        let depth_before = TESTED_DEPTH.get();
        if key.is_some() {
            TESTED_DEPTH.set((depth_before.0, false));
        }
        if !flusher.as_ref().is_some_and(|f| f.same_host(host)) {
            *flusher = Some(crate::descriptor::host::QueueFlusher::new(host));
        }
        let batch = flusher.as_mut().expect("flusher initialized");
        if prepare_heap_slot(list, heap, host, batch, (index, handle), u.kind).is_some() {
            if let Some(key) = key {
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
                // (The epoch as it is now: what this entry changed itself it
                // need not do again.)
                let epoch = list.epoch();
                SAME_ENTRIES.with_borrow_mut(|(at, seen)| {
                    if *at != epoch {
                        *at = epoch;
                        seen.clear();
                    }
                    if seen.len() < 256 {
                        seen.push((key, depth));
                    }
                });
            }
        } else if key.is_some() {
            TESTED_DEPTH.set(depth_before);
        }
    }

    fn volatile_table_entry(&self, slot: u8, entry: &UsedResource) -> bool {
        let kind = match entry.kind {
            ResourceType::Srv => D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            ResourceType::Uav => D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
            _ => return false,
        };
        entry.table_offset_dwords.is_multiple_of(8)
            && self.guest_tables[1].as_ref().is_some_and(|tables|
                tables.volatile_range(slot, entry.table_offset_dwords / 8, kind))
    }

    fn native_late_views(&self, group: &TableGroup) -> Option<(&crate::descriptor::Heap, Vec<(u32, u64, View)>, bool)> {
        if !group.indexed.is_empty() || group.entries.is_empty() {
            return None;
        }
        let volatile = group.entries.iter().all(|entry| self.volatile_table_entry(group.slot, entry));
        let static_as = !volatile && self.guest_tables[1].as_ref().is_some_and(|tables|
            group.entries.iter().all(|entry| entry.kind == ResourceType::Srv
                && entry.table_offset_dwords.is_multiple_of(8)
                && tables.static_srv_volatile_data(group.slot, entry.table_offset_dwords / 8)));
        if !volatile && !static_as {
            return None;
        }
        let Root::Table(table) = self.compute.get(usize::from(group.slot))? else { return None };
        let heap = self.heap_of(*table)?;
        let host = heap.host()?;
        if heap.samplers() || (*table - heap.start) % 32 != 0 || group.needs_snapshot(heap, host.count(), *table) {
            return None;
        }
        let mut views = Vec::with_capacity(group.by_descriptor.len());
        for entry in &group.entries {
            let handle = table.checked_add(u64::from(entry.table_offset_dwords) * 4)?;
            if heap.index(handle)? >= host.count() {
                return None;
            }
            let view = crate::descriptor::view(handle)?;
            let supported = if static_as {
                crate::descriptor::native_acceleration_view(&view).is_some()
            } else {
                match (&view, entry.kind) {
                    (View::Shader(resource, Some(_)), ResourceType::Srv) =>
                        crate::descriptor::host::native_raw_srv(&view).is_some()
                            || crate::descriptor::native_acceleration_view(&view).is_some()
                            || crate::resource::mapped_texture_planes(*resource as This).is_some_and(|planes| planes.len() == 1),
                    (View::Unordered(resource, 0, Some(desc)), ResourceType::Uav) =>
                        crate::descriptor::host::native_raw_uav(&view).is_some()
                            || crate::texture::mapped_colour_uav_selection(*resource as This,
                                &crate::descriptor::host::uav_desc(desc)).is_some(),
                    _ => false,
                }
            };
            if !supported {
                return None;
            }
            views.push((entry.table_offset_dwords / 8, handle, view));
        }
        views.sort_unstable_by_key(|view| view.0);
        views.dedup_by_key(|view| view.0);
        Some((heap, views, static_as))
    }

    fn late_native_table(&mut self, list: &HostList, group: &TableGroup) -> Option<u32> {
        let (heap, views, static_as) = self.native_late_views(group)?;
        let key = views.iter().map(|(offset, handle, _)| {
            Some((*offset, *handle, crate::descriptor::record_at(*handle)?))
        }).collect::<Option<Vec<_>>>()?;
        let key = (static_as, key);
        let (index, bindings) = if let Some(bindings) = self.late_view_slots.get(&key) {
            bindings.clone()
        } else {
            // The translated shader consumes a byte offset as a root constant
            // and indexes the host heap directly, outside native table flags.
            let (records, index, bindings) = crate::descriptor::TableRecord::leased_table(heap, &views, static_as)
                .unwrap_or_else(|| crate::host::fail(format_args!("could not lease a native descriptor table")));
            for record in records {
                list.defer_native_descriptor(record);
            }
            self.late_view_slots.insert(key, (index, bindings.clone()));
            (index, bindings)
        };
        let mut views = views.into_iter();
        for (offset, binding) in bindings.iter() {
            let (_, _, view) = views.find(|(view_offset, _, _)| view_offset == offset)
                .expect("leased mapped texture slot is part of the descriptor table");
            match view {
                View::Shader(resource, Some(desc)) =>
                    crate::texture::upload_volatile_mapped_srv(list, resource as This, &desc, binding.clone()),
                View::Unordered(resource, 0, Some(desc)) => {
                    let resource = resource as This;
                    let planes = crate::resource::mapped_texture_planes(resource).expect("late mapped UAV storage");
                    let selection = crate::texture::mapped_colour_uav_selection(resource, &crate::descriptor::host::uav_desc(&desc))
                        .unwrap_or_else(|| crate::host::fail(format_args!("late mapped UAV has an incompatible recording view")));
                    list.prepare_mapped_view(&binding.representation, &planes[0], selection, true, Some(binding.alias.clone()));
                }
                _ => crate::host::fail(format_args!("mapped volatile texture requires a bounded descriptor")),
            }
        }
        Some(index * 32)
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        compute: bool,
        probe_tables: &mut Vec<(usize, u64, u32, u32)>,
        typed_uav_writes: &mut Vec<PlacedDrawUavWrite>,
    ) -> Few<(u8, u32), 16> {
        #[cfg(feature = "diagnostics")]
        let mut mark = crate::copystat::stage_mark();
        let mut fresh = [0u64; 4];
        let mut late = [0u64; 4];
        let mut retained = [0u64; 4];
        let mut made = Few::default();
        let conditional = self.conditional_depth.clone().filter(|snapshot|
            !compute && snapshot.plan == std::ptr::from_ref(plan) as usize);
        let mapped_graphics = !compute && self.host_targets.as_ref().is_some_and(|targets|
            (!targets.mapped_colour.is_empty() || targets.mapped_depth) && list.tracks_attachment_bindings());
        let stencil_placed_reads = mapped_graphics && list.checks_stencil_root_reads();
        let selected_slot = |mask: &[u64; 4], slot: u8| mask[usize::from(slot / 64)] & (1u64 << (slot % 64)) != 0;
        for group in &plan.groups {
            let slot = group.slot;
            if let Some(snapshot) = &conditional && slot == snapshot.blocked.slot {
                fresh[usize::from(slot / 64)] |= 1u64 << (slot % 64);
                continue;
            }
            if compute && list.is_native_compute() && let Some(offset) = self.late_native_table(list, group) {
                late[usize::from(slot / 64)] |= 1u64 << (slot % 64);
                made.push((slot, offset));
                continue;
            }
            let needs_snapshot = group.has_cbv
                || match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => self.heap_of(table).is_some_and(|heap| {
                        heap.host()
                            .is_some_and(|host| group.needs_snapshot(heap, host.count(), table))
                    }),
                    _ => false,
                };
            if mapped_graphics {
                retained[usize::from(slot / 64)] |= 1u64 << (slot % 64);
            }
            if needs_snapshot || selected_slot(&retained, slot) {
                fresh[usize::from(slot / 64)] |= 1u64 << (slot % 64);
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("tables.check", &mut mark);
        {
            let mut flusher: Option<crate::descriptor::host::QueueFlusher<'static>> = None;
            for &(g, e) in &plan.direct {
                let group = &plan.groups[g];
                if !selected_slot(&fresh, group.slot) && !selected_slot(&late, group.slot) {
                    self.table_entry(list, &group.entries[e], compute, &mut flusher);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("tables.direct", &mut mark);
        for group in &plan.groups {
            let slot = group.slot;
            if !selected_slot(&fresh, slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let entries = &group.entries;
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heap.host() else {
                continue;
            };
            let mut selected: Few<u32, 16> = Few::default();
            for index in &group.indexed {
                let constant = self.user_value(
                    compute,
                    index.constant_slot,
                    RootType::Constants,
                    index.constant_dword,
                );
                // The shader adds i32 byte offsets and shifts by 5.
                let offset = index.byte_offset.wrapping_add(constant << index.shift);
                if mapped_graphics && !offset.is_multiple_of(32) {
                    crate::host::fail(format_args!("mapped attachment Draw has an unaligned table index, slot={slot}, offset={offset:#x}"));
                }
                selected.push(offset / 32);
            }
            if selected.len() > 1 {
                selected.sort_unstable();
                selected.dedup();
            }
            let n = (group.max_dword / 8).max(selected.last().copied().unwrap_or(0)) + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                if selected_slot(&retained, slot) || conditional.as_ref().is_some_and(|proof| proof.blocked.slot == slot) {
                    crate::host::fail(format_args!("retained table exceeds available descriptors, slot={slot}, count={n}"));
                }
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            if let Some(snapshot) = &conditional && snapshot.blocked.slot == slot {
                if snapshot.table != table {
                    crate::host::fail(format_args!("conditional SRV table changed before the draw"));
                }
                let heap_at = std::ptr::from_ref(heap) as usize;
                let first = host.dynamic_table(n).or_else(|| unparked_room(heap_at, host, n))
                    .unwrap_or_else(|| crate::host::fail(format_args!("conditional SRV table has no descriptor space")));
                crate::list::ensure_state(list, snapshot.depth_resource as This, SHADER_RESOURCE);
                for k in 0..n {
                    let index = first + k;
                    match k * 32 {
                        offset if offset == snapshot.blocked.byte_offset => {
                            host.snapshot_srv(index, &snapshot.depth.texture, &snapshot.depth_view);
                        }
                        offset if offset == snapshot.guard.texture.byte_offset => {
                            host.snapshot_srv(index, &snapshot.texture, &snapshot.texture_view);
                        }
                        offset if offset == snapshot.guard.constant.byte_offset => {
                            // SAFETY: the retained snapshot is a live constant resource.
                            let address = unsafe { snapshot.constant.GetGPUVirtualAddress() };
                            host.constant_at(index, &snapshot.constant, address, snapshot.constant_size);
                        }
                        _ => host.make_null(index),
                    }
                }
                self.dynamic.push((heap_at, host.id(), first, n));
                made.push((slot, first * 32));
                continue;
            }
            if selected_slot(&retained, slot) || self.track_selector_constants && group.has_cbv {
                // Attachment access is already encoded in this list. Keep the
                // descriptors it was encoded against in private slots and
                // verify their generations again at guest queue execution.
                if entries.iter().any(|entry| !entry.table_offset_dwords.is_multiple_of(8)) {
                    crate::host::fail(format_args!("mapped attachment Draw requires a bounded aligned table, slot={slot}"));
                }
                let heap_at = std::ptr::from_ref(heap) as usize;
                // Every native read is checked against the declared entries
                // or the selected indexed views. Keep their guest offsets,
                // without allocating the unused prefix before the first read.
                let start = group.by_descriptor.first().map_or(n, |&(offset, _)| offset)
                    .min(selected.first().copied().unwrap_or(n)).min(host.count()).min(n - 1);
                let count = n - start;
                let first = host.dynamic_table(count).or_else(|| unparked_room(heap_at, host, count)).or_else(|| {
                    if crate::list::thin::on() || host.has_raw_twins() { return None }
                    crate::host::settle_for_fence();
                    host.dynamic_table(count)
                })
                    .unwrap_or_else(|| {
                        host.report_dynamic_space(count);
                        crate::host::fail(format_args!(
                            "mapped attachment Draw has no volatile descriptor space, slot={slot}, range={start}..{n}, declarations={}, indexed={selected:?}, cbv={}, uav={}, pipeline={:#x}",
                            group.by_descriptor.len(), group.has_cbv, group.has_uav, self.pipeline,
                        ));
                    });
                let base = first - start;
                for k in start..n {
                    let index = base + k;
                    let entry = group.entry(k);
                    if entry.is_none() && selected.binary_search(&k).is_err() {
                        host.make_null(index);
                        continue;
                    }
                    let handle = table + u64::from(k) * 32;
                    let (view, record, kind, typed_uav) = crate::descriptor::view(handle)
                        .and_then(|view| {
                            if group.bindless.iter().any(|&(offset, kind)| offset == k
                                && !crate::descriptor::host::matches_bindless_table_entry(&view, kind))
                            {
                                return None;
                            }
                            let record = crate::descriptor::TableRecord::retain(heap, handle, &view)?;
                            let kind = if matches!(view, View::Constant(..)) { Some(ResourceType::Cbv) } else { view_kind(&view) };
                            let kind = kind?;
                            let unresolved = unresolved_mapped_graphics_view(&view);
                            let typed_uav = (unresolved && stencil_placed_reads && kind == ResourceType::Uav)
                                .then(|| PlacedDrawUav::for_view(&view)).flatten();
                            (entry.is_none_or(|entry| entry.kind == kind)
                                && (!unresolved || typed_uav.is_some()
                                    || stencil_placed_reads && (matches!(view, View::Constant(..)) || stencil_placed_range(&view).is_some())))
                                .then_some((view, record, kind, typed_uav))
                        })
                        .unwrap_or_else(|| {
                            let view = crate::descriptor::view(handle);
                            let extent = view.as_ref().and_then(crate::descriptor::host::buffer_extent);
                            let range = view.as_ref().and_then(crate::descriptor::host::buffer_range);
                            let mapped = range.is_some_and(|(address, _)| crate::gpu_va::is_mapped_domain(address));
                            let texture = match &view {
                                Some(View::Shader(resource, _)) => crate::resource::texture_memory(*resource as This),
                                Some(View::Unordered(resource, ..)) => crate::resource::texture_memory(*resource as This),
                                _ => None,
                            };
                            let depth = match &view {
                                Some(View::Shader(resource, _)) if *resource != 0 => {
                                    let resource = *resource as This;
                                    Some((crate::resource::title_texture_placement(resource),
                                        crate::resource::mapped_texture_planes(resource).map(|planes| planes.len()),
                                        crate::resource::made_copy(resource).map(|copy| {
                                            // SAFETY: the retained copy owns a live native resource.
                                            unsafe { copy.texture.GetDesc() }
                                        })))
                                }
                                _ => None,
                            };
                            crate::host::fail(format_args!(
                                "mapped attachment Draw cannot retain volatile table slot={slot}, entry={k}, kind={:?}, handle={handle:#x}, view={view:?}, extent={extent:x?}, range={range:x?}, mapped={mapped}, texture={texture:x?}, depth={depth:x?}, stencil_check={stencil_placed_reads}, pipeline={:#x}",
                                entry.map(|entry| entry.kind), self.pipeline,
                            ))
                        });
                    let constant_stamp = self.track_selector_constants.then(|| record.static_stamp()).flatten();
                    let raw_stamp = self.track_selector_raw_views.then(|| record.static_stamp()).flatten();
                    list.defer_native_descriptor(record);
                    if group.bindless.iter().any(|&(offset, _)| offset == k) {
                        tracing::debug!(target: "xorcist_gpu::htile_binding", root = slot,
                            guest_index = heap.index(handle), native_index = index, ?view,
                            "retained guest bindless table entry");
                    }
                    if let Some(uav) = typed_uav {
                        let (address, bytes) = uav.extent();
                        if !list.check_stencil_uav_placement(address, bytes) {
                            crate::host::fail(format_args!("mapped Draw typed UAV at {address:#x}+{bytes:#x} has no disjoint backing"));
                        }
                        match uav {
                            PlacedDrawUav::Buffer { desc, .. } => {
                                let (shadow, _, _) = crate::descriptor::host::buffer_copy(&view)
                                    .filter(|(shadow, _, _)| shadow.offset_in(address).is_some() && shadow.left(address) >= bytes)
                                    .unwrap_or_else(|| crate::host::fail(format_args!("mapped Draw typed UAV at {address:#x}+{bytes:#x} has no complete Shadow")));
                                list.check_stencil_placed_copy(&shadow, address, bytes);
                                shadow.refresh(list, address, bytes);
                                if !host.typed_buffer_uav_at(index, &view, &shadow.buffer, shadow.offset(address), desc) {
                                    crate::host::fail(format_args!("could not bind mapped Draw typed buffer UAV at {address:#x}+{bytes:#x}"));
                                }
                                if STORES.get() || !write_skip() {
                                    // A selector prefix may end before the Draw.
                                    typed_uav_writes.push(PlacedDrawUavWrite::Buffer { shadow, address, bytes, slot: index });
                                }
                                tracing::debug!(target: "xorcist_gpu::htile_binding", address = format_args!("{address:#x}"), bytes,
                                    "retained typed buffer UAV for physical depth Draw");
                            }
                            PlacedDrawUav::Texture { texture, resource, mut words, .. } => {
                                // The Gen9 image instruction supplies the numeric
                                // interpretation. Windows requires the unsigned
                                // view for an i64 atomic on this typeless family.
                                if group.bindless.contains(&(k, HeapReadKind::Uint64Texture2DUav)) {
                                    words[0] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_UINT.0 as u32;
                                }
                                let record = host.retained_texture_uav_at(index, &texture.texture, &words)
                                    .then(|| crate::descriptor::TableRecord::retain_showing(heap, handle, &view, index, &texture.texture))
                                    .flatten()
                                    .unwrap_or_else(|| crate::host::fail(format_args!(
                                        "could not bind mapped Draw typed texture UAV, slot={slot}, entry={k}, address={address:#x}")));
                                tracing::debug!(target: "xorcist_gpu::htile_binding", address = format_args!("{address:#x}"),
                                    slot, entry = k, serial = texture.serial, host_list = ?list.list, "retained typed texture UAV for physical depth Draw");
                                typed_uav_writes.push(PlacedDrawUavWrite::Texture {
                                    texture, resource, address, bytes, slot: index, native_format: words[0], record,
                                });
                            }
                        }
                    } else if stencil_placed_reads && let Some((address, bytes, buffer)) = stencil_placed_range(&view) {
                        if !buffer {
                            list.check_stencil_section_read(address, bytes, None);
                            readable(list, kind, &view);
                            if !host.make_at(index, &view) {
                                crate::host::fail(format_args!("could not bind placed stencil Draw texture SRV at {address:#x}+{bytes:#x}"));
                            }
                            if let View::Shader(resource, words) = &view
                                && let Some(depth) = native_depth_srv(*resource as This)
                            {
                                let depth = if crate::resource::exact_physical_d16_srv(*resource as This, words.as_ref()) {
                                    crate::resource::physical_d16_depth_copy(*resource as This)
                                        .unwrap_or_else(|| crate::host::fail(format_args!("placed Draw lost its exact D16 SRV")))
                                } else { depth };
                                let retained = crate::descriptor::TableRecord::retain_showing(
                                    heap, handle, &view, index, &depth.texture,
                                ).unwrap_or_else(|| crate::host::fail(format_args!(
                                    "placed Draw depth SRV changed while binding slot={slot}, entry={k}, address={address:#x}")));
                                list.defer_native_descriptor(retained);
                            }
                            tracing::debug!(address = format_args!("{address:#x}"), bytes, "retained placed texture SRV for physical stencil draw");
                            continue;
                        }
                        let (shadow, _, _) = crate::descriptor::host::buffer_copy(&view)
                            .filter(|(shadow, _, _)| shadow.left(address) >= bytes)
                            .unwrap_or_else(|| crate::host::fail(format_args!("placed SRV at {address:#x}+{bytes:#x} has no complete Shadow")));
                        list.check_stencil_placed_read(&shadow, address, bytes);
                        shadow.refresh(list, address, bytes);
                        let offset = shadow.offset(address);
                        let needs_alignment = crate::descriptor::host::buffer_srv_needs_alignment(&view, offset)
                            || raw_stamp.is_some() && crate::descriptor::host::buffer_needs_raw_alignment(&view, offset);
                        let (buffer, offset) = if !needs_alignment {
                            (shadow.buffer.clone(), offset)
                        } else if let Some(stamp) = raw_stamp {
                            let previous = self.bindless_proof.as_ref().and_then(|proof| proof.raw_view(stamp))
                                .or_else(|| self.selector_raw_views.values().find(|view| view.stamp == stamp).cloned());
                            let retained = match previous {
                                Some(retained) if (retained.address, retained.bytes) == (address, bytes)
                                    && std::sync::Arc::ptr_eq(&retained.shadow, &shadow) => retained,
                                Some(_) => crate::host::fail(format_args!("mapped Draw selector SRV changed its backing at {address:#x}")),
                                None => {
                                    std::sync::Arc::new(crate::bindless_snapshot::BoundRawView {
                                        address, bytes, stamp, shadow: shadow.clone(),
                                    })
                                }
                            };
                            self.selector_raw_views.insert(index, retained);
                            continue;
                        } else {
                            // Copy the exact bytes when the host Shadow offset
                            // cannot represent the original view's elements.
                            let scratch = list.copy_scratch(bytes).unwrap_or_else(||
                                crate::host::fail(format_args!("could not align placed stencil SRV at {address:#x}+{bytes:#x}")));
                            copy_aligned_srv(list, &shadow.buffer, offset, &scratch, bytes);
                            (scratch, 0)
                        };
                        if !host.buffer_copy_at(index, &view, &buffer, offset) {
                            crate::host::fail(format_args!("could not bind placed stencil Draw SRV at {address:#x}+{bytes:#x}"));
                        }
                        tracing::debug!(address = format_args!("{address:#x}"), bytes, "retained placed buffer SRV for physical stencil draw");
                    } else if let View::Constant(address, size) = view
                        && !crate::gpu_va::is_mapped_domain(address)
                    {
                        if address == 0 || size == 0 {
                            if !host.make_at(index, &view) {
                                crate::host::fail(format_args!("mapped attachment Draw could not create null CBV, slot={slot}, entry={k}"));
                            }
                            continue;
                        }
                        if stencil_placed_reads || constant_stamp.is_some() {
                            list.check_stencil_section_read(address, u64::from(size), None);
                        }
                        if let Some(stamp) = constant_stamp {
                            let constant = self.bindless_proof.as_ref().and_then(|proof| proof.constant(stamp))
                                .or_else(|| self.selector_constants.values().find(|constant| constant.stamp == stamp).cloned())
                                .or_else(|| retain_selector_constant(list, stamp, address, size))
                                .unwrap_or_else(|| crate::host::fail(format_args!("mapped Draw could not retain selector CBV at {address:#x}+{size:#x}")));
                            list.keep(&constant.buffer);
                            host.constant_at(index, &constant.buffer, constant.gpu, constant.size);
                            self.selector_constants.insert(index, constant);
                            continue;
                        }
                        let (buffer, gpu) = list.place_constant(address as usize, size as usize)
                            .or_else(|| list.scratch_recorded(u64::from(size)).map(|(buffer, gpu, dst)| {
                                list.defer_exact_copy(dst, address as *const u8, size as usize);
                                (buffer, gpu)
                            }))
                            .unwrap_or_else(|| crate::host::fail(format_args!(
                                "mapped attachment Draw could not retain CBV, slot={slot}, entry={k}, address={address:#x}, bytes={size}")));
                        host.constant_at(index, &buffer, gpu, size);
                    } else {
                        readable(list, kind, &view);
                        if !host.make_at(index, &view) {
                            crate::host::fail(format_args!("mapped attachment Draw could not create retained view, slot={slot}, entry={k}, view={view:?}"));
                        }
                    }
                }
                let owned = (heap_at, host.id(), first, count);
                self.dynamic.push(owned);
                if self.bindless_checkpoint && self.bindless_proof.is_none() {
                    probe_tables.push(owned);
                }
                made.push((slot, base * 32));
                continue;
            }
            // The table and what its entries hold (record words).
            let key = {
                let mut h = RecordHash::default();
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    h.add(unsafe { (at as *const [u32; 3]).read_unaligned() });
                }
                (table, n, h.0)
            };
            // Who reads of it, and as what, as far as [`readable`] goes by it.
            let reader = ReadyReader {
                plan: std::ptr::from_ref(plan) as usize,
                tested_depth: TESTED_DEPTH.get().0,
                direct_len: plan.direct.len() as u32,
                stores: STORES.get(),
                depth: false,
            };
            let heap_key = (std::ptr::from_ref(heap) as usize, key);
            if shared_tables()
                && !self.fresh_tables.contains_key(&key)
                && let Some(first) = SharedTables::find(heap_key, host.id())
            {
                // Another list made it this frame, with no constant views in
                // it: its slots are used as they are, brought up to date for
                // this list's draw below.
                self.shared.push((heap_key.0, host.id(), first));
                self.fresh_tables.insert(key, FreshTable { first, epoch: 0, ready: Vec::new() });
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("tables.key", &mut mark);
            if let Some(known) = self.fresh_tables.get_mut(&key) {
                let first = known.first;
                // This reader had it brought up to date, and nothing in the
                // list changed since: nothing to do again.
                let once = ready_once() && selected.is_empty() && !group.has_uav;
                if once && let Some(depth) = known.find_ready(list.epoch(), &reader) {
                    if depth {
                        TESTED_DEPTH.set((reader.tested_depth, true));
                    }
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::stage("tables.hit", &mut mark);
                    made.push((slot, first * 32));
                    continue;
                }
                let depth_before = TESTED_DEPTH.get();
                TESTED_DEPTH.set((depth_before.0, false));
                for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    if let Some(view) = crate::descriptor::view(handle) {
                        readable(list, u.kind, &view);
                    }
                }
                for &k in selected.iter() {
                    if group.entry(k).is_some() {
                        continue;
                    }
                    let handle = table + u64::from(k) * 32;
                    if let Some(view) = crate::descriptor::view(handle)
                        && let Some(kind) = view_kind(&view)
                    {
                        readable(list, kind, &view);
                    }
                }
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
                if once && let Some(known) = self.fresh_tables.get_mut(&key) {
                    // (The epoch as it is now: what this changed itself it
                    // need not do again.)
                    known.note_ready(list.epoch(), reader, depth);
                }
                #[cfg(feature = "diagnostics")]
                crate::copystat::stage("tables.hit", &mut mark);
                made.push((slot, first * 32));
                continue;
            }
            let Some(first) = host.dynamic_table(n).or_else(|| unparked_room(heap_key.0, host, n)).or_else(|| {
                crate::host::settle_for_fence();
                host.dynamic(n)
            }) else {
                // No room, but another list made a table of the same
                // records this frame at another table: the draw reads that
                // run, and this table's title slots are marked a table's as
                // a made one's are.
                if shared_tables()
                    && same_tables()
                    && let Some(first) = SharedTables::find_same(heap_key.0, host.id(), n, key.2)
                {
                    #[cfg(feature = "diagnostics")]
                    {
                        crate::copystat::add(crate::copystat::C::FreshSameUsed, 1);
                        crate::copystat::add(crate::copystat::C::FreshSameUsedSlots, u64::from(n));
                    }
                    self.shared.push((heap_key.0, host.id(), first));
                    self.fresh_tables.insert(key, FreshTable { first, epoch: 0, ready: Vec::new() });
                    for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        if let Some(view) = crate::descriptor::view(handle) {
                            readable(list, u.kind, &view);
                        }
                    }
                    for &k in selected.iter() {
                        if group.entry(k).is_some() {
                            continue;
                        }
                        let handle = table + u64::from(k) * 32;
                        if let Some(view) = crate::descriptor::view(handle)
                            && let Some(kind) = view_kind(&view)
                        {
                            readable(list, kind, &view);
                        }
                    }
                    if let Some(title) = heap.index(table).filter(|first| first + n <= host.count()) {
                        for k in 0..n {
                            let read = group.entry(k).is_some() || selected.binary_search(&k).is_ok();
                            if n <= 64 || group.entry(k).is_some() {
                                host.slot_tabled(title + k);
                            }
                            let at = table + u64::from(k) * 32;
                            if let Some(view) = crate::descriptor::view(at)
                                && crate::descriptor::host::is_texture_view(&view)
                            {
                                host.texture_slot_tabled(title + k, read);
                                if read {
                                    host.mirror_after(list, title + k, at);
                                }
                            }
                        }
                    }
                    made.push((slot, first * 32));
                    continue;
                }
                // The draw must not run with the title's own offsets
                // (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            self.fresh_tables.insert(key, FreshTable { first, epoch: 0, ready: Vec::new() });
            // A constant view's bytes are this list's (copied at its
            // submission), so a table holding one is not shared.
            let mut constants = false;
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = heap.index(table).filter(|first| first + n <= host.count());
            // They are such a table's, whatever they hold. (Of a big one,
            // which may lie over slots shaders pick by index, only the ones
            // the shader names.)
            if let Some(title) = title_first {
                for k in (0..n).filter(|&k| n <= 64 || group.entry(k).is_some()) {
                    host.slot_tabled(title + k);
                }
            }
            let list_views = crate::descriptor::host::list_views();
            if self.recording == 0 {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                self.recording = NEXT.fetch_add(1, Ordering::Relaxed);
            }
            let recording = self.recording;
            let card_table = CARD_TABLE.get();
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays).
            for k in 0..n {
                let index = first + k;
                // A small placed buffer the shader reads, from its copy on
                // the card. The copy is this list's: the table is not shared.
                if card_table
                    && group.entry(k).is_some_and(|u| u.kind == ResourceType::Srv)
                    && let Some(view @ View::Placed(false, ..)) = crate::descriptor::view(table + u64::from(k) * 32)
                    && let Some((start, len, element)) = crate::descriptor::host::placed_buffer_bytes(&view)
                    && let Some(shadow) = crate::shadow::find(start, len)
                    && let Some((ring, at)) = list.card_copy(&shadow, start, len, element)
                    && host.buffer_copy_at(index, &view, &ring, at)
                {
                    readable(list, ResourceType::Srv, &view);
                    constants = true;
                    continue;
                }
                // A view this list has made before: its descriptor copied,
                // and nothing more if nothing changed in the list since.
                if list_views
                    && let Some(words) = crate::descriptor::record_at(table + u64::from(k) * 32)
                    && let Some(mut listed) = host.make_listed(recording, words, index)
                {
                    let kind = group
                        .entry(k)
                        .map(|u| u.kind)
                        .or_else(|| selected.binary_search(&k).ok().and(listed.kind));
                    let was = (listed.ready, listed.tabled);
                    if let Some(kind) = kind {
                        let tested = TESTED_DEPTH.get();
                        if kind == ResourceType::Srv && listed.ready.0 == list.epoch() && listed.ready.1 == tested.0 {
                            if listed.ready.2 {
                                TESTED_DEPTH.set((tested.0, true));
                            }
                        } else if let Some(view) = crate::descriptor::host::listed_view(recording, words) {
                            let _ = crate::residency::take_staging_deferred();
                            TESTED_DEPTH.set((tested.0, false));
                            readable(list, kind, &view);
                            let depth = TESTED_DEPTH.get().1;
                            TESTED_DEPTH.set((tested.0, tested.1 || depth));
                            if kind == ResourceType::Srv && !crate::residency::take_staging_deferred() {
                                listed.ready = (list.epoch(), tested.0, depth);
                            }
                        }
                    }
                    // (Told once per record and recording; with
                    // `XORCIST_TABLED_REREAD=1` also of a slot the queue
                    // holds again since: written after its first read.)
                    if let Some(title) = title_first
                        && listed.texture
                        && (listed.tabled != Some((title + k, kind.is_some()))
                            || (crate::descriptor::host::tabled_reread()
                                && kind.is_some()
                                && host.texture_slot_queued(title + k)))
                    {
                        listed.tabled = Some((title + k, kind.is_some()));
                        host.texture_slot_tabled(title + k, kind.is_some());
                        if kind.is_some() {
                            host.mirror_after(list, title + k, table + u64::from(k) * 32);
                        }
                    }
                    if was != (listed.ready, listed.tabled) {
                        crate::descriptor::host::note_listed(recording, words, listed);
                    }
                    continue;
                }
                let used = group.entry(k);
                match crate::descriptor::view(table + u64::from(k) * 32) {
                    Some(View::Constant(address, size)) => {
                        constants = true;
                        // Renderer port 5: title memory in place is the
                        // card's to read where it is; nothing is copied.
                        if crate::port_cbv::in_place_on() {
                            match crate::shadow::find(address, u64::from(size)).filter(|s| s.in_place()) {
                                Some(shadow) => {
                                    if host.constant_raw_at(index, &shadow.buffer, shadow.gpu(address), size) {
                                        crate::port_cbv::in_place(size);
                                        continue;
                                    }
                                    crate::port_cbv::copied(false);
                                }
                                None => crate::port_cbv::copied(true),
                            }
                        }
                        if let Some((buffer, gpu)) = list.place_constant(address as usize, size as usize) {
                            host.constant_at(index, &buffer, gpu, size);
                            continue;
                        }
                        let slot = (std::ptr::from_ref(heap) as usize, index);
                        let Some((buffer, gpu)) = list.constants_held(address as *const u8, u64::from(size), slot) else {
                            host.make_null(index);
                            continue;
                        };
                        host.constant_at(index, &buffer, gpu, size);
                    }
                    Some(view) => {
                        let made = host.make_at(index, &view);
                        let kind = used.map(|u| u.kind).or_else(|| {
                            selected.binary_search(&k).ok().and_then(|_| view_kind(&view))
                        });
                        if let Some(kind) = kind {
                            readable(list, kind, &view);
                        }
                        // Not made: the neutral texture, unless
                        // `XORCIST_NO_NEUTRAL` makes it now that its upload
                        // is in this list, or shows its tiny copy.
                        if !made && crate::descriptor::host::is_texture_view(&view) {
                            host.table_slot_unmade(index, &view, kind.is_some());
                        }
                        // The title's slot is a table's: out of the queue
                        // of textures picked by index if the draw read it
                        // (its texture is up to date now), and made in
                        // place as the texture pass would have made it,
                        // for a shader that picks it by index all the same.
                        if let Some(title) = title_first
                            && crate::descriptor::host::is_texture_view(&view)
                        {
                            host.texture_slot_tabled(title + k, kind.is_some());
                            if kind.is_some() {
                                host.mirror_after(list, title + k, table + u64::from(k) * 32);
                            }
                        }
                    }
                    None => {
                        host.make_null(index);
                        if used.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
            }
            if shared_tables() && !constants {
                SharedTables::add(heap_key, host.id(), first, n);
                self.shared.push((heap_key.0, host.id(), first));
            } else {
                self.dynamic.push((heap_key.0, host.id(), first, n));
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("tables.new", &mut mark);
            made.push((slot, first * 32));
        }
        made
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    fn record_framegen_camera(&self, list: &HostList) {
        if !crate::streamline::fsr::ml_active() {
            return;
        }
        let Some(pipeline) = crate::pipeline::host_pipeline(self.pipeline as This) else { return };
        // The fullscreen velocity pass verified in Marvisak's upstream PR #2751.
        if !pipeline.stages.iter().any(|stage| stage.shader.hash == "4adcfeaa24ae6450")
            || !pipeline.stages.iter().any(|stage| stage.shader.hash == "9ab96b7a002d6ac8")
        {
            return;
        }
        let Some(Root::Table(table)) = self.roots_ref(false).get(1) else { return };
        let Some(handle) = table.checked_add(8 * 4) else { return };
        let Some(View::Constant(address, size)) = crate::descriptor::view(handle) else { return };
        let Some(viewport) = self.viewports.first() else { return };
        crate::streamline::fsr::camera::record(list, address, size, [viewport.Width, viewport.Height]);
    }

    #[cfg(feature = "diagnostics")]
    fn record_pixel_probe(&mut self, list: &HostList, indexed: bool, args: [u32; 4], draw: impl FnOnce(&Self)) -> bool {
        if !crate::pixel_probe::in_guest_draw() {
            return false;
        }
        let Some(request) = crate::pixel_probe::request() else { return false };
        if !crate::pipeline::pixel_probe_matches(self.pipeline as This, &request.pixel) {
            return false;
        }
        let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(request.root)) else { return false };
        let Some(handle) = table.checked_add(u64::from(request.table_offset) * 4) else { return false };
        let Some(crate::descriptor::View::Shader(resource, _)) = crate::descriptor::view(handle) else { return false };
        if !crate::resource::is_resource(resource as This) || !crate::resource::mapped_htile(resource as This) {
            return false;
        }
        if self.topology == RECTANGLES || sample_mask_on() && self.pixel_mask().is_some() {
            crate::host::fail(format_args!("pixel probe requires ordinary topology and unmodified pixel coverage"));
        }
        if self.host_targets.as_ref().is_some_and(|targets| !targets.mapped_colour.is_empty()) {
            crate::host::fail(format_args!("pixel probe cannot publish a mapped guest render target"));
        }
        let probe = crate::pipeline::pixel_probe_pipeline(self.pipeline as This, request)
            .unwrap_or_else(|error| crate::host::fail(format_args!("pixel probe pipeline: {error:#}")));
        let readback = crate::pixel_probe::Readback::new(list, request)
            .unwrap_or_else(|| crate::host::fail(format_args!("pixel probe buffers are unavailable")));
        if !readback.bind(|| self.prepare_with_pipeline(list, indexed, false, Some(&probe))) {
            crate::host::fail(format_args!("pixel probe could not prepare the original vertex and raster state"));
        }
        list.keep(&probe.pso);
        list.keep(&probe.root);
        draw(self);
        readback.record_end(list);
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        let [count, instances, first, first_instance] = args;
        tracing::info!(indexed, count, instances, first, first_instance, shader = %request.pixel,
            root = request.root, table_byte_offset = request.table_offset * 4,
            address = format_args!("{:#x}", crate::resource::gpu_address(resource as This)),
            "recorded terminal pixel probe at guest Draw");
        true
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        #[cfg(feature = "diagnostics")]
        if self.record_pixel_probe(list, false, [vertices, instances, first, first_instance], |state| {
            let frontend = if vertices == 3 && instances == 1 { state.native_frontend_viewport() } else { None };
            if let Some(viewport) = frontend {
                viewports(list, &[viewport]);
            }
            // SAFETY: the probe prepared the original vertex and raster state.
            unsafe { list.list.DrawInstanced(vertices, instances, first, first_instance) };
            if frontend.is_some() {
                viewports(list, &state.viewports);
            }
        }) {
            return;
        }
        if crate::streamline::hudless_wanted() {
            self.before_shown_target(list, vertices == 3 && instances == 1);
        }
        let ready = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !self.completes_rects();
        let expanded = if rects {
            (vertices / 3).checked_mul(6)
        } else {
            Some(vertices)
        };
        let ran = ready
            && expanded.is_some()
            && (!rects || self.rectangles(list, vertices, first));
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (expanded.unwrap_or(0), 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            let frontend = if count == 3 && instances == 1 { self.native_frontend_viewport() } else { None };
            if let Some(viewport) = frontend {
                viewports(list, &[viewport]);
            }
            let pipeline = crate::pipeline::host_pipeline(self.pipeline as This);
            #[cfg(feature = "diagnostics")]
            let samples = pipeline.map_or_else(Vec::new, |p| self.sample_pass_textures(list, p));
            if let Some(guard) = &self.bindless_guard { guard.enable(list); }
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            if let Some(guard) = &self.bindless_guard { guard.disable(list); }
            #[cfg(feature = "diagnostics")]
            list.finish_pass_samples(&samples);
            if frontend.is_some() {
                viewports(list, &self.viewports);
            }
            if count == 3 && instances == 1 {
                self.record_framegen_camera(list);
            }
            self.drew(list, pipeline);
            self.finish_depth_writes(list);
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            self.note_draw_failure(list);
        }
    }

    /// With frame generation (`crate::streamline`), before a draw into one
    /// colour target without depth: if the target is one the title presents,
    /// the draw is told there, where the colour without the interface is
    /// copied in front of the title's interface composite. `triangle`: one
    /// triangle, one instance (the composite's shape). Only copies and
    /// barriers are recorded; the target is moved back to a render target by
    /// the draw's own preparation.
    fn before_shown_target(&self, list: &HostList, triangle: bool) {
        if self.depth != 0 {
            return;
        }
        let &[target] = self.targets.as_slice() else {
            return;
        };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return;
        };
        if p.compute || p.mesh {
            return;
        }
        crate::streamline::before_target_draw(list, target as This, p, triangle);
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// With a 1440p output (`XORCIST_NATIVE_1440P=1`, set by the runner when
    /// it patches the image for it): the frontend's last triangle is drawn
    /// in output pixels, but some screens project it against the legacy
    /// 3840x2160 canvas; for that draw the viewport is the canvas, so that
    /// the projection lands on the 2560x1440 target. The scissor and target
    /// stay 1440p. From DexNom's fork (`State::native_frontend_viewport`,
    /// GPL-3.0-or-later).
    fn native_frontend_viewport(&self) -> Option<D3D12_VIEWPORT> {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ENABLED.get_or_init(|| std::env::var("XORCIST_NATIVE_1440P").as_deref() == Ok("1"))
            || self.depth != 0
        {
            return None;
        }
        let [viewport] = self.viewports.as_slice() else {
            return None;
        };
        if (viewport.TopLeftX, viewport.TopLeftY, viewport.Width, viewport.Height) != (0.0, 0.0, 2560.0, 1440.0) {
            return None;
        }
        let pipeline = crate::pipeline::host_pipeline(self.pipeline as This)?;
        if !pipeline.stages.iter().any(|stage| stage.shader.hash == "0602c2384acbb3b2")
            || !pipeline.stages.iter().any(|stage| stage.shader.hash == "a78d088fa55aa495")
        {
            return None;
        }
        let Root::Table(table) = self.roots_ref(false).first()? else {
            return None;
        };
        let View::Constant(address, 480) = crate::descriptor::view(table.checked_add(64)?)? else {
            return None;
        };
        let mut matrix = [0u8; 64];
        if !crate::host::read_into(address.checked_add(64)? as *const u8, &mut matrix) {
            return None;
        }
        #[rustfmt::skip]
        let legacy_projection: [f32; 16] = [
            2.0 / 3840.0, 0.0, 0.0, 0.0,
            0.0, -2.0 / 2160.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            -1.0, 1.0, 0.0, 1.0,
        ];
        if !matrix.as_chunks::<4>().0.iter().zip(legacy_projection).all(|(word, expected)| f32::from_le_bytes(*word) == expected)
        {
            return None;
        }
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| tracing::info!("the frontend's legacy 4K projection drawn on the 1440p target"));
        Some(D3D12_VIEWPORT { Width: 3840.0, Height: 2160.0, ..*viewport })
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let Some((from, src_bytes, dst_bytes)) = rectangle_vertex_bounds(v, count, first)
                .filter(|&(from, src_bytes, _)| crate::shadow::find(from, src_bytes).is_some())
            else {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            };
            let Some((gpu, to)) = list.scratch(u64::from(dst_bytes)) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, v.stride as usize);
            let (src_len, dst_len) = (src_bytes as usize, dst_bytes as usize);
            list.defer_host_read(from, src_len, move || {
                // The vertices are read through the kernel, at submission; in
                // place only if that fails, with no change of mapping under
                // the read (see `crate::watch::title_memory_reading`): while
                // the world streams a change is under way most of the time,
                // and this is the thread that submits.
                let mut read = vec![0u8; src_len];
                let held = (!crate::host::read_into(from as *const u8, &mut read)).then(crate::watch::title_memory_reading);
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        if held.is_some() { std::slice::from_raw_parts(from as *const u8, src_len) } else { &read[..] },
                        std::slice::from_raw_parts_mut(to as *mut u8, dst_len),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: dst_bytes,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        #[cfg(feature = "diagnostics")]
        if self.record_pixel_probe(list, true, [indices, instances, first, first_instance], |_| {
            // SAFETY: the probe prepared the original indexed vertex and raster state.
            unsafe { list.list.DrawIndexedInstanced(indices, instances, first, base, first_instance) };
        }) {
            return;
        }
        if crate::streamline::hudless_wanted() {
            self.before_shown_target(list, false);
        }
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("indexed rectangles not drawn");
        }
        let ran = !lost && self.prepare(list, true);
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            let pipeline = crate::pipeline::host_pipeline(self.pipeline as This);
            #[cfg(feature = "diagnostics")]
            let samples = pipeline.map_or_else(Vec::new, |p| self.sample_pass_textures(list, p));
            if let Some(guard) = &self.bindless_guard { guard.enable(list); }
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            if let Some(guard) = &self.bindless_guard { guard.disable(list); }
            #[cfg(feature = "diagnostics")]
            list.finish_pass_samples(&samples);
            self.drew(list, pipeline);
            self.finish_depth_writes(list);
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            self.note_draw_failure(list);
        }
    }
}

impl State {
    fn note_draw_failure(&self, list: &HostList) {
        list.taint_queries();
        // The guest list seals a selector prefix with the original draw as
        // its continuation. The queue executes that draw with the proof.
        if list.bindless_recording().is_none() {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    fn finish_depth_writes(&mut self, list: &HostList) {
        if !self.widened_uavs.is_empty() {
            list.flush_indirect();
            for (resource, copy) in self.widened_uavs.drain(..) {
                copy.write_back(list);
                note_texture_uav_write(list, resource as This);
            }
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
        self.conditional_draw_recorded |= self.conditional_depth.is_some();
        list.mapped_depth_written();
        list.finish_mapped_texture_uses();
        if list.twins_written() {
            self.replay(list);
        }
    }

    /// Shaders that can write buffers were recorded: arguments may be others
    /// from here on.
    fn buffers_written(&mut self) {
        self.quiet = false;
        match &mut self.batch {
            Some(batch) if batches() >= 2 => batch.wrote = true,
            batch => *batch = None,
        }
    }

    /// `XORCIST_BARRIER_STATS`: what a dispatch of `p` touches, from its bindings (`None`: not known).
    fn barstat_access(&self, p: &HostPipeline, compute: bool) -> Option<crate::barstat::Access> {
        use crate::barstat::{Access, Key};
        let mut a = Access::default();
        let roots = self.roots_ref(compute);
        // A view as the shader reads or writes it; false if it is not understood.
        let view = |a: &mut Access, v: &View| -> bool {
            let (resource, counter, write) = match v {
                View::Constant(address, size) => {
                    a.range(*address, u64::from(*size), false);
                    return true;
                }
                View::Sampler(_) | View::ConsoleSampler(_) => return true,
                View::Placed(..) => return false,
                View::Shader(r, _) => (*r, 0, false),
                View::Unordered(r, c, _) => (*r, *c, true),
            };
            let one = |a: &mut Access, r: usize, range: Option<(u64, u64)>| -> bool {
                if let Some((at, len)) = range {
                    a.range(at, len, write);
                } else if let Some((data, size)) = crate::resource::buffer_bytes(r as This) {
                    a.range(data as u64, size, write);
                } else if crate::resource::alias_of(r as This).is_some() {
                    return false;
                } else {
                    let twin = crate::resource::twin_resource(r as This).map(|t| t.as_raw() as usize);
                    let host = crate::resource::host_resource(r as This).map(|t| t.as_raw() as usize);
                    if twin.is_none() && host.is_none() {
                        return false;
                    }
                    for t in twin.into_iter().chain(host) {
                        a.0.push((Key::Texture(t), write));
                    }
                }
                true
            };
            if !one(a, resource, crate::descriptor::host::buffer_range(v).filter(|r| r.1 > 0)) {
                return false;
            }
            counter == 0 || one(a, counter, None)
        };
        for stage in &p.stages {
            let t = stage.translated();
            if stage.root_srvs.iter().any(|b| b.slot == xorcist_shader::emit::SLOT_MEMORY || b.slot == xorcist_shader::emit::SLOT_STRIDES) {
                return None;
            }
            for group in &t.tables.groups {
                if !group.indexed.is_empty() {
                    return None;
                }
                let Some(&Root::Table(table)) = roots.get(usize::from(group.slot)) else {
                    return None;
                };
                for u in &group.entries {
                    let v = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)?;
                    if !view(&mut a, &v) {
                        return None;
                    }
                }
            }
            for (views, write) in [(&stage.root_cbvs, false), (&stage.root_srvs, false), (&stage.root_uavs, true)] {
                for &RootViewBinding { slot, .. } in views {
                    if matches!(slot, xorcist_shader::emit::SLOT_FAULTS | xorcist_shader::emit::SLOT_TABLE_STRIDES
                        | xorcist_shader::emit::SLOT_SPARSE_CHECK)
                    {
                        continue;
                    }
                    let Some(&Root::View(address)) = roots.get(usize::from(slot)) else {
                        return None;
                    };
                    let (start, len) = crate::shadow::extent(address)?;
                    a.range(address, start + len - address.min(start + len), write);
                }
            }
        }
        Some(a)
    }

    /// A draw with the pipeline `p` was recorded (as [`State::buffers_written`]
    /// if its shaders can store to buffers).
    fn drew(&mut self, list: &HostList, p: Option<&HostPipeline>) {
        if tracing::enabled!(target: "xorcist_gpu::id_origin", tracing::Level::TRACE) && let Some(p) = p {
            for &target in self.targets.iter().filter(|&&target| target != 0) {
                let address = crate::resource::gpu_address(target as This);
                tracing::trace!(target: "xorcist_gpu::id_origin", host_list = ?list.list,
                    resource = format_args!("{target:#x}"), address = format_args!("{address:#x}"),
                    shaders = %p.name, "recorded draw with colour attachment");
            }
        }
        if crate::barstat::on() {
            self.bar.other_work();
        }
        if p.is_none_or(|p| p.stages.iter().any(|stage| stage.translated().stores)) {
            self.batch = None;
        }
        if p.is_none_or(|p| p.stages.iter().any(|stage| stage.translated().writes)) {
            self.quiet = false;
        }
    }

    /// A copy, clear or resolve was recorded ([`quiet_waits`]).
    pub(crate) fn wrote(&mut self) {
        self.quiet = false;
    }

    /// Whether a full wait recorded now in `list` has anything to wait for,
    /// or is kept anyway ([`quiet_waits`]).
    pub(crate) fn wait_needed(&mut self, list: &HostList) -> bool {
        if list.first_use(Self::QUIET_USE) {
            self.quiet = false;
        }
        let needed = !self.quiet;
        self.quiet = true;
        #[cfg(feature = "diagnostics")]
        if !needed {
            crate::copystat::add(crate::copystat::C::WaitsQuiet, 1);
        }
        needed || !quiet_waits()
    }

    const QUIET_USE: usize = usize::MAX - 0x79;

    /// Whether anything that writes was recorded in `list` since our last
    /// full wait, without counting one (`list::uav_fold`).
    pub(crate) fn wrote_since_wait(&mut self, list: &HostList) -> bool {
        if list.first_use(Self::QUIET_USE) {
            self.quiet = false;
        }
        !self.quiet
    }

    /// A full wait of the title's was kept (`list::uav_fold`).
    pub(crate) fn waited(&mut self) {
        self.quiet = true;
    }

    /// A buffer was copied to: what was clamped of it ahead is clamped anew.
    pub(crate) fn copied(&mut self) {
        self.quiet = false;
        if crate::barstat::on() {
            self.bar.other_work();
        }
        self.window = None;
        self.batch = None;
    }

    /// The title waits for earlier work (a barrier or a pipeline sync).
    pub(crate) fn synced(&mut self) {
        self.targets_synced = false;
        self.last_depth_state = 0;
        if self.batch.as_ref().is_some_and(|b| b.wrote && (batches() != 3 || b.anywhere)) {
            self.batch = None;
        }
    }

    /// Where the clamped record of `kind` at `arguments` (`len` bytes) of the copy `args`
    /// is, from the open batch or a new one ([`batches`]): the scratch
    /// buffer, the offset, the step between records there (a slot), and
    /// whether the pass of a new batch was recorded for it. `None` if it
    /// cannot be clamped in one.
    fn batched(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        (arguments, len): (u64, u64),
        kind: u32,
    ) -> Option<(ID3D12Resource, u64, u32, bool)> {
        const SLOT: u32 = crate::indirect::batch::SLOT;
        const BATCH_USE: usize = usize::MAX - 0x78;
        const DISPATCH: u32 = 2;
        // Another host list, or this one after its reset ([`windows`]).
        if list.first_use(BATCH_USE) {
            self.batch = None;
        }
        // A draw after dispatches waits for them.
        if kind != DISPATCH {
            self.synced();
        }
        if batches() == 3 && self.batch.is_some() && list.batch_written(arguments, len) {
            self.batch = None;
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BatchArgsWritten, 1);
        }
        let (id, offset) = (args.id(), args.offset(arguments));
        if let Some(b) = &mut self.batch
            && let Some(at) = b.table.place(id, offset, kind)
        {
            return Some((b.scratch.clone(), at, SLOT, false));
        }
        self.batch = None;
        // What is held back runs before the new batch's pass.
        unsettle_indirect(list);
        let wait = self.wait_needed(list);
        let (mut table, scratch) = crate::indirect::open_batch(list, (id, &args.buffer), &argument_copies(args), wait)?;
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        let at = table.place(id, offset, kind)?;
        self.batch = Some(Batch { table, scratch: scratch.clone(), wrote: false, anywhere: false });
        if batches() == 3 {
            list.batch_opened();
        }
        Some((scratch, at, SLOT, true))
    }

    /// Address-free DISPATCH records are consumed from the current GPU
    /// backings. Constant descriptors select translated root DWORDs without
    /// rewriting the recorded data or reading it back to the CPU.
    pub(crate) fn native_dispatch_indirect(
        &mut self,
        list: &HostList,
        dispatch: &crate::signature::Dispatch,
        max: u32,
        argument: crate::gpu_va::GpuRead,
        counter: Option<crate::gpu_va::GpuRead>,
    ) {
        self.check_indirect_root(dispatch);
        if !dispatch.views().is_empty() {
            crate::host::fail(format_args!("native indirect dispatch needs a resource proof for GPU-written root views"));
        }
        let pipeline = self.pipeline as This;
        if crate::pipeline::is_builder(pipeline) && !crate::pipeline::builder_runs() {
            crate::host::fail(format_args!("the disabled structure builder is incompatible with native indirect dispatch"));
        }
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(pipeline) {
            crate::host::fail(format_args!("the configured shader skip is incompatible with native indirect dispatch"));
        }
        let p = crate::pipeline::host_pipeline(pipeline).filter(|p| p.compute)
            .unwrap_or_else(|| crate::host::fail(format_args!("native indirect dispatch has no compiled compute pipeline")));
        let translated = if dispatch.constants().is_empty() {
            None
        } else {
            let ranges = map_indirect_constants(p, dispatch.constants()).unwrap_or_else(||
                crate::host::fail(format_args!("native indirect constants require an ordered, lossless translated DWORD mapping")));
            let host = crate::host::host().expect("native indirect dispatch host");
            Some(dispatch.host(&host.device, &p.root, ranges).unwrap_or_else(|error|
                crate::host::fail(format_args!("native indirect root signature rejected: {error}"))))
        };
        let reads = std::iter::once(&argument).chain(counter.as_ref());
        for binding in p.stages.iter().flat_map(|stage| &stage.root_uavs) {
            if let Some(Root::View(address)) = self.roots_ref(true).get(usize::from(binding.slot))
                && let Some((region, _)) = crate::gpu_va::resolve(*address, 1)
                && reads.clone().any(|read| std::sync::Arc::ptr_eq(&read.target, &region))
            {
                crate::host::fail(format_args!("native indirect dispatch cannot also bind its argument buffer as a UAV"));
            }
        }
        if self.sky_miss_left_out(p) || !self.bind(list, p, true) {
            crate::host::fail(format_args!("native indirect dispatch could not bind its resources"));
        }
        let signature = if let Some(signature) = &translated {
            list.keep(signature);
            signature
        } else {
            host_signature(2, dispatch.stride)
                .unwrap_or_else(|| crate::host::fail(format_args!("invalid host indirect dispatch signature")))
        };
        let enhanced = list.list7()
            .unwrap_or_else(|| crate::host::fail(format_args!("native indirect dispatch requires enhanced buffer barriers")));
        let args = argument.target.buffer().expect("registered indirect argument buffer");
        let count = counter.as_ref().map(|read| read.target.buffer().expect("registered indirect count buffer"));
        let distinct_count = count.filter(|other| other.as_raw() != args.as_raw());
        let scope = |target: &crate::gpu_va::Region| {
            let mut sync = D3D12_BARRIER_SYNC_EXECUTE_INDIRECT;
            let mut access = D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT;
            for stage in &p.stages {
                for (views, read) in [
                    (&stage.root_cbvs, D3D12_BARRIER_ACCESS_CONSTANT_BUFFER),
                    (&stage.root_srvs, D3D12_BARRIER_ACCESS_SHADER_RESOURCE),
                ] {
                    if views.iter().any(|binding| {
                        let Some(Root::View(address)) = self.roots_ref(true).get(usize::from(binding.slot)) else {
                            return false;
                        };
                        crate::gpu_va::resolve(*address, 1)
                            .is_some_and(|(region, _)| std::ptr::eq(region.as_ref(), target))
                    }) {
                        sync |= D3D12_BARRIER_SYNC_COMPUTE_SHADING;
                        access |= read;
                    }
                }
            }
            (sync, access)
        };
        let args_scope = scope(&argument.target);
        let count_scope = counter.as_ref().map(|read| scope(&read.target));
        let before_after = |buffer, (sync, access), after| {
            // SAFETY: the sealed submission owns both buffers and its queue
            // resolves their physical ranges before issuing this list.
            unsafe {
                crate::list::native_buffer_access(enhanced, buffer, sync, access, after);
            }
        };
        before_after(args, args_scope, false);
        if let Some((distinct, scope)) = distinct_count.zip(count_scope) {
            before_after(distinct, scope, false);
        }
        // SAFETY: signature, offsets, and maximum record extent were checked.
        unsafe {
            list.list.ExecuteIndirect(signature, max, args, argument.offset, count, counter.as_ref().map_or(0, |read| read.offset));
        }
        before_after(args, args_scope, true);
        if let Some((distinct, scope)) = distinct_count.zip(count_scope) {
            before_after(distinct, scope, true);
        }
        list.defer_native_read(argument);
        if let Some(counter) = counter {
            list.defer_native_read(counter);
        }
        self.reset_indirect_arguments(dispatch.constants(), dispatch.views());
        list.finish_mapped_texture_uses();
        self.window = None;
        self.buffers_written();
    }

    fn check_indirect_root(&self, dispatch: &crate::signature::Dispatch) {
        if !dispatch.matches_root(self.guest_compute_root) {
            crate::host::fail(format_args!("native indirect dispatch does not match the bound guest root signature"));
        }
    }

    /// The empty command set still applies the binding resets of the signature.
    pub(crate) fn zero_dispatch_indirect(&mut self, dispatch: &crate::signature::Dispatch) {
        self.check_indirect_root(dispatch);
        if !crate::pipeline::shaders_any(self.pipeline as This, |shader| shader.stage == "compute") {
            crate::host::fail(format_args!("native indirect dispatch has no bound compute pipeline"));
        }
        self.reset_indirect_arguments(dispatch.constants(), dispatch.views());
    }

    fn reset_indirect_arguments(&mut self, constants: &[crate::signature::Constants], views: &[crate::signature::View]) {
        let zeros = [0; 64];
        for &crate::signature::Constants { param, offset, words } in constants {
            self.set_constants(true, param, &zeros[..words as usize], offset);
        }
        for view in views {
            self.set_view(true, view.param, 0);
        }
    }

    /// Execute a one-argument signature from the host copy of the guest
    /// argument and optional count buffers. Returns false if unsupported.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        #[cfg(feature = "diagnostics")]
        let mut mark = crate::copystat::stage_mark();
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        if kind == DISPATCH && self.sky_miss_left_out(p) {
            once!("reflections' miss program left out for opaque surfaces (XORCIST_RAYMISS_KEEP=1 runs it)");
            return false;
        }
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        // The copies and clamp passes below are recorded past no mesh
        // pipeline (`crate::mesh_rest`; an execution's own one is bound
        // again by its bind).
        list.leave_mesh();
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("ei.lookup", &mut mark);
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (XORCIST_MESH_TEST=skip)");
            return false;
        }
        // A selector prefix only needs the binding proof. Preparing the
        // indirect arguments before that cut records an unused clamp, then
        // the resumed Draw records the clamp again from the actual source.
        let needs_selector_proof = self.bindless_checkpoint && self.bindless_proof.is_none()
            && p.stages.iter().any(|stage| p.bindless_reads(stage).is_some_and(|reads|
                reads.iter().any(|read| read.sparse || read.selector_rounds(true) > 0)));
        let prepared_graphics = if needs_selector_proof {
            unsettle_indirect(list);
            let prepared = if kind == MESH { self.prepare_for(list, false, true) }
                else { self.prepare(list, kind == INDEXED) };
            if !prepared {
                if list.bindless_recording().is_none() { why("prepare failed"); }
                return false;
            }
            let bound = if self.host_pipeline == p.pso.as_raw() as usize {
                p
            } else {
                crate::pipeline::host_pipeline_masked(self.pipeline as This)
                    .filter(|masked| masked.pso.as_raw() as usize == self.host_pipeline)
                    .unwrap_or_else(|| crate::host::fail(format_args!("protected indirect Draw lost its prepared graphics pipeline")))
            };
            Some(bound.pso.clone())
        } else {
            None
        };
        // One record without a count: clamped in a batch (`batches`).
        let batch = if prepared_graphics.is_none() && batches() > 0 && max == 1 && count.is_none() {
            args.refresh(list, arguments, len);
            self.batched(list, &args, (arguments, len), kind)
        } else {
            None
        };
        if batch.is_some() {
            self.window = None;
        }
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        const WINDOW_USE: usize = usize::MAX - 0x77;
        let offset = args.offset(arguments);
        let windowed = prepared_graphics.is_none() && windows()
            && kind != DISPATCH
            && max == 1
            && count.is_none()
            && !p.stages.iter().any(|stage| stage.translated().stores);
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        if !windowed || list.first_use(WINDOW_USE) {
            self.window = None;
        }
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = self
            .window
            .as_ref()
            .filter(|w| same(w) && offset >= w.base)
            .filter(|w| (offset - w.base) % u64::from(w.step) == 0 && (offset - w.base) / u64::from(w.step) < u64::from(w.records))
            .map(|w| (w.scratch.clone(), offset - w.base, w.step, false));
        // The scratch buffer, the record's offset there, the step to the
        // next record there, and whether a clamp pass was recorded for it.
        let (bounded, at, step, clamped) = match batch.or(hit) {
            Some(hit) => hit,
            None => {
                // A record a short step after the last window's last one
                // (the same step as that window's, if it had one): the
                // title walks the buffer, so the ones that step apart
                // after it are clamped with it.
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        if walks {
                            let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                            (step as u32, (if w.records == 1 { 16 } else { w.records * 2 }).min(fit).max(1))
                        } else {
                            (stride, max)
                        }
                    }
                    _ => (stride, max),
                };
                args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0. What is held back runs before it.
                unsettle_indirect(list);
                if prepared_graphics.is_some() { list.leave_mesh(); }
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                let wait = self.wait_needed(list);
                let bounded = if windowed && records > 1 {
                    crate::indirect::bound_ahead(list, (&args.buffer, offset), (kind, step, records), wait)
                } else {
                    crate::indirect::bound(list, (&args.buffer, offset), count_arg, (kind, step, records), wait)
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    self.quiet = false;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.window = windowed.then(|| Window {
                    copy: args.id(),
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.clone(),
                });
                (bounded, 0, step, true)
            }
        };
        // Joined to the run before it, or weighed for the frame line
        // (`crate::indirect::merge`).
        use crate::indirect::merge;
        let call = merge::Call {
            calls: list.title_calls(),
            rebinds: self.rebinds(),
            kind,
            pipeline: p.pso.as_raw() as usize,
            single: max == 1 && count.is_none(),
            alone: crate::pipeline::is_builder(self.pipeline as This) || kind == MESH && mesh_test() == 2,
            clamped,
            epoch: list.epoch(),
            buffer: bounded.as_raw() as usize,
            at,
            step,
        };
        #[cfg(feature = "diagnostics")]
        let sampling = !list.is_native_compute() && p.stages.iter().any(|stage|
            crate::capture::pass::for_shader(&stage.shader.hash).next().is_some());
        #[cfg(not(feature = "diagnostics"))]
        let sampling = false;
        let joining = merge::on() && !sampling && prepared_graphics.is_none()
            && !self.bindless_checkpoint && self.bindless_guard.is_none();
        let verdict;
        let joined = {
            let mut run = list.indirect_run();
            verdict = merge::verdict(run.as_ref().map(|(r, _)| r), &call);
            // One record more for the execution held back, recorded with a
            // signature of the run's step; this one's binding would be the
            // same as the run's.
            let joined = verdict == merge::Verdict::Joins
                && joining
                && match run.as_mut() {
                    Some((r, Some(held))) => match host_signature(kind, r.step) {
                        Some(signature) => {
                            if held.signature.as_raw() != signature.as_raw() {
                                held.signature = ID3D12CommandSignature::clone(signature);
                            }
                            r.join(&call, call.epoch);
                            true
                        }
                        None => false,
                    },
                    _ => false,
                };
            if !joined {
                // What is held back runs before this binding; a binding
                // that fails halfway leaves the list as no run's.
                list.record_held(&mut run);
                if let Some((r, _)) = run.as_mut() {
                    r.settled = false;
                }
            }
            joined
        };
        merge::count(verdict, joined);
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("ei.window_bound", &mut mark);
        if !joined {
            let ran = if let Some(graphics) = &prepared_graphics {
                // SAFETY: the retained graphics pipeline was prepared on
                // this list. The argument clamp only changes Compute state
                // and the current PSO.
                unsafe { list.list.SetPipelineState(graphics) };
                self.host_pipeline = graphics.as_raw() as usize;
                if kind == MESH { list.mesh_bound(); }
                true
            } else {
                match kind {
                    DRAW | INDEXED => self.prepare(list, kind == INDEXED),
                    MESH => self.prepare_for(list, false, true),
                    DISPATCH => {
                        let bound = self.bind(list, p, true);
                        if bound {
                            note_defrag(p, None);
                        }
                        bound
                    }
                    _ => false,
                }
            };
            if !ran {
                if list.bindless_recording().is_none() {
                    why("prepare failed");
                }
                return false;
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("ei.prepare_bind", &mut mark);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| {
                self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
            });
            let epoch = list.epoch();
            if joining && call.single && !call.alone {
                // Held back for the next ones to join.
                *list.indirect_run() = Some((
                    merge::Run::of(&call, epoch),
                    Some(merge::Held {
                        signature: ID3D12CommandSignature::clone(signature),
                        buffer: bounded.clone(),
                    }),
                ));
                list.hold_indirect();
            } else {
                if kind == MESH {
                    self.mesh_scissor(list, true);
                }
                #[cfg(feature = "diagnostics")]
                let samples = if sampling { self.sample_pass_textures(list, p) } else { Vec::new() };
                #[cfg(feature = "diagnostics")]
                if sampling && matches!(kind, DISPATCH | MESH) && max == 1 && count.is_none() {
                    use crate::capture::pass::{self, Binding};
                    // Both native dispatch arguments are three DWORD group counts.
                    const DISPATCH_BYTES: usize = std::mem::size_of::<D3D12_DISPATCH_ARGUMENTS>();
                    const _: () = assert!(DISPATCH_BYTES == std::mem::size_of::<D3D12_DISPATCH_MESH_ARGUMENTS>());
                    for request in p.stages.iter().flat_map(|stage| pass::for_shader(&stage.shader.hash)) {
                        match request.binding {
                            Binding::IndirectDispatch => list.sample_pass_indirect_dispatch(request, &bounded, at),
                            Binding::IndirectSource => {
                                if let Some(source) = pass::BufferRange::from_shadow(args.buffer.clone(), arguments, DISPATCH_BYTES as u64) {
                                    list.sample_pass_buffer(request, &source, false, false);
                                } else {
                                    request.unavailable("no live Shadow for the indirect source range");
                                }
                            }
                            _ => {}
                        }
                    }
                }
                #[cfg(feature = "diagnostics")]
                if max == 1 && count.is_none() && let Some(guard) = &self.bindless_guard {
                    guard.observe_indirect(list, kind, (&args, arguments), (&bounded, at));
                }
                if let Some(guard) = &self.bindless_guard { guard.enable(list); }
                // SAFETY: an open list with everything set; the scratch buffer and
                // host copies are kept alive by the list, and the signature is cached.
                unsafe {
                    list.list.ExecuteIndirect(
                        signature,
                        max,
                        &bounded,
                        at,
                        counter.as_ref().map(|(s, _)| &s.buffer),
                        counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
                    )
                };
                if let Some(guard) = &self.bindless_guard { guard.disable(list); }
                #[cfg(feature = "diagnostics")]
                list.finish_pass_samples(&samples);
                if kind == MESH {
                    self.mesh_scissor(list, false);
                }
                let mut run = list.indirect_run();
                match run.as_mut() {
                    Some((r, _)) if verdict == merge::Verdict::Joins => r.join(&call, epoch),
                    _ => *run = Some((merge::Run::of(&call, epoch), None)),
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        list.ran_indirect(p.pso.as_raw() as usize, &p.name, kind, max, &self.user);
        if kind == DISPATCH {
            if crate::barstat::on() {
                let access = self.barstat_access(p, true).map(|mut a| {
                    a.range(arguments, u64::from(stride) * u64::from(max.max(1)), false);
                    if let Some(c) = count {
                        a.range(c, 4, false);
                    }
                    a
                });
                self.bar.dispatch(access, true);
            }
            self.buffers_written();
        } else {
            self.drew(list, Some(p));
        }
        // The stand-in for reflections after the program that gives rays
        // that found nothing the sky (`crate::ambient`, `Role::Miss`): the
        // execution held back is recorded first. (Not after one joined to
        // the run before: the tables noted are another program's.)
        if kind == DISPATCH
            && !joined
            && let Some(role @ crate::ambient::Role::Miss) = p.stages.first().and_then(|s| s.shader.ambient)
            && crate::ambient::on(role)
        {
            unsettle_indirect(list);
            if self.ambient(list, p, role) {
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
            }
        }
        self.finish_depth_writes(list);
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("ei.after", &mut mark);
        true
    }
}

/// Before something is recorded into `list` for an indirect execution (a
/// clamp pass, a binding): the execution held back is recorded first, and
/// the list's run is no longer one the next execution can join without
/// binding again ([`crate::indirect::merge`]).
fn unsettle_indirect(list: &HostList) {
    list.flush_indirect();
    if let Some((run, _)) = list.indirect_run().as_mut() {
        run.settled = false;
    }
}

/// `DispatchX`: the counts are threads (the console's dispatch initiator bit
/// "use thread dimensions"; DexNom/Xorcist bc3cd4b0). Taken for groups, a
/// rehydration stage of the structure builder ran up to 64 times its threads
/// and stored over the structures after its own (runs light-1 to light-9).
const THREAD_DIMENSIONS: u32 = 0x20;

/// `XORCIST_THREAD_DIMENSIONS=0`: such counts are taken for groups, as before.
fn thread_dimensions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XORCIST_THREAD_DIMENSIONS").is_none_or(|v| v != "0"))
}

/// The groups of `size` threads that hold `threads`.
fn dispatch_groups(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|i| threads[i].div_ceil(size[i]))
}

/// Where a compute pipeline's user data has a word the host computes: the
/// root parameter and the dword in it.
fn compute_word(p: &HostPipeline, kind: u32) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let word = stage.translated().host.user_data.iter().find(|u| u.root == RootType::Other(kind))?;
    Some((param, word.index))
}

#[cfg(test)]
mod thread_tests {
    use super::*;

    #[test]
    fn threads_are_counted_in_the_programs_groups() {
        assert_eq!(dispatch_groups([8847, 1, 1], [64, 1, 1]), [139, 1, 1]);
        assert_eq!(dispatch_groups([74, 1, 1], [64, 1, 1]), [2, 1, 1]);
        assert_eq!(dispatch_groups([32, 1, 1], [32, 1, 1]), [1, 1, 1]);
        assert_eq!(dispatch_groups([0, 12, 9], [64, 4, 4]), [0, 3, 3]);
    }
}

/// Translates the signature's binding locations, not the argument data.
fn map_indirect_constants(p: &HostPipeline, guest: &[crate::signature::Constants])
    -> Option<Vec<crate::signature::Constants>>
{
    use crate::signature::Constants;
    let [stage] = p.stages.as_slice() else { return None };
    let shader = stage.translated();
    let (param, words) = stage.user_data?;
    if shader.tables.groups.iter().any(|group| !group.indexed.is_empty())
        || !shader.host.root_indexed_views.is_empty()
        || shader.host.root_srvs.contains(&xorcist_shader::emit::SLOT_MEMORY)
    {
        // These bindings can depend on CPU-resolved user data. The signature
        // cannot change the producer's GPU values without resolving that access too.
        return None;
    }
    let mut translated = Vec::<Constants>::new();
    for &range in guest {
        for dword in range.offset..range.offset + range.words {
            let mut used = shader.host.user_data.iter().filter(|entry|
                u32::from(entry.slot) == range.param && entry.dword == dword && entry.root == RootType::Constants);
            let host = used.next()?.index;
            if host >= words || used.next().is_some() { return None; }
            if let Some(previous) = translated.last_mut() {
                let end = previous.offset + previous.words;
                if host < end { return None; }
                if host == end {
                    previous.words += 1;
                    continue;
                }
            }
            translated.push(Constants { param, offset: host, words: 1 });
        }
    }
    Some(translated)
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once and cached per thread as a `'static` reference (zero COM refcount
/// traffic per indirect execution and zero COM calls during thread teardown).
fn host_signature(kind: u32, stride: u32) -> Option<&'static ID3D12CommandSignature> {
    type Entry = ((u32, u32), &'static ID3D12CommandSignature);
    static MADE: std::sync::Mutex<Vec<Entry>> = std::sync::Mutex::new(Vec::new());
    thread_local! {
        static CACHE: std::cell::RefCell<Vec<Entry>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let key = (kind, stride);
    if let Ok(Some(sig)) = CACHE.try_with(|cache| {
        cache
            .borrow()
            .iter()
            .find_map(|&(k, s)| (k == key).then_some(s))
    }) {
        return Some(sig);
    }
    let sig = {
        let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&(_, s)) = made.iter().find(|&&(k, _)| k == key) {
            s
        } else {
            let argument = D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
                ..Default::default()
            };
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: stride,
                NumArgumentDescs: 1,
                pArgumentDescs: &argument,
                NodeMask: 0,
            };
            let mut signature: Option<ID3D12CommandSignature> = None;
            // SAFETY: a description of one argument; no root arguments.
            let result = unsafe {
                crate::host::host()?.device.CreateCommandSignature(
                    &desc,
                    None::<&ID3D12RootSignature>,
                    &mut signature,
                )
            };
            if let Err(e) = result {
                once!(error = %e, kind, stride, "host command signature refused");
                return None;
            }
            let sig: &'static ID3D12CommandSignature = Box::leak(Box::new(signature?));
            made.push((key, sig));
            sig
        }
    };
    let _ = CACHE.try_with(|cache| {
        let mut cache = cache.borrow_mut();
        if !cache.iter().any(|&(k, _)| k == key) {
            cache.push((key, sig));
        }
    });
    Some(sig)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
pub(crate) fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// A few things, up to `N` of them without memory of the heap: what a draw's
/// tables are gone through with, some six lists a stage.
pub(crate) struct Few<T, const N: usize> {
    few: [T; N],
    len: usize,
    /// All of them, if they are more.
    many: Vec<T>,
}

impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Few { few: [T::default(); N], len: 0, many: Vec::new() }
    }
}

impl<T: Copy, const N: usize> Few<T, N> {
    fn push(&mut self, what: T) {
        if self.many.is_empty() && self.len < N {
            self.few[self.len] = what;
            self.len += 1;
        } else {
            if self.many.is_empty() {
                self.many.extend_from_slice(&self.few);
            }
            self.many.push(what);
        }
    }

    fn dedup(&mut self)
    where
        T: PartialEq,
    {
        if self.many.is_empty() {
            if self.len <= 1 {
                return;
            }
            let mut write = 1;
            for read in 1..self.len {
                if self.few[read] != self.few[write - 1] {
                    self.few[write] = self.few[read];
                    write += 1;
                }
            }
            self.len = write;
        } else {
            self.many.dedup();
            if self.many.len() <= N {
                let n = self.many.len();
                self.few[..n].copy_from_slice(&self.many);
                self.len = n;
                self.many.clear();
            }
        }
    }
}

impl<T: PartialEq, const N: usize> PartialEq for Few<T, N> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: Eq, const N: usize> Eq for Few<T, N> {}

impl<T: std::fmt::Debug, const N: usize> std::fmt::Debug for Few<T, N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.many.is_empty() { &self.few[..self.len] } else { &self.many }
    }
}

impl<T, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.many.is_empty() { &mut self.few[..self.len] } else { &mut self.many }
    }
}

/// A reader whose entries of a [`FreshTable`] were brought up to date at the
/// table's epoch, plus whether those entries read the tested depth target.
#[derive(Clone, Copy, Default)]
struct ReadyReader {
    plan: usize,
    tested_depth: usize,
    direct_len: u32,
    stores: bool,
    depth: bool,
}

impl ReadyReader {
    #[inline]
    fn same_reader(&self, other: &Self) -> bool {
        self.plan == other.plan
            && self.direct_len == other.direct_len
            && self.stores == other.stores
            && self.tested_depth == other.tested_depth
    }
}

/// A table made afresh in dynamic slots, in a list ([`State::tables`]).
struct FreshTable {
    first: u32,
    /// The list's epoch ([`HostList::epoch`]) at which all its entries that
    /// these readers (a stage's list of what it reads, whether it stores, the
    /// tested depth target) read were brought up to date, and whether that read the
    /// tested depth target.
    epoch: u64,
    ready: Vec<ReadyReader>,
}

impl FreshTable {
    fn find_ready(&self, epoch: u64, reader: &ReadyReader) -> Option<bool> {
        (self.epoch == epoch)
            .then(|| self.ready.iter().find(|r| r.same_reader(reader)).map(|r| r.depth))
            .flatten()
    }

    fn note_ready(&mut self, epoch: u64, mut reader: ReadyReader, depth: bool) {
        if self.epoch != epoch {
            self.epoch = epoch;
            self.ready.clear();
        }
        if self.ready.len() < 16 {
            reader.depth = depth;
            self.ready.push(reader);
        }
    }
}

/// Whether a table a list reads again, with nothing changed in the list
/// since, is left as it is (`XORCIST_READY_ONCE=0`: every entry is gone
/// through again at every draw).
fn ready_once() -> bool {
    crate::toggled!("XORCIST_READY_ONCE")
}

/// Whether a table made afresh with no constant views in it is used as it
/// is by the frame's other lists that ask for the same one
/// (`XORCIST_SHARED_TABLES=1`; off, each list makes its own, as before).
fn shared_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("XORCIST_SHARED_TABLES"))
}

/// Whether a shared table whose last list has run is kept for the frame's
/// later lists (parked) instead of going back at once
/// (`XORCIST_PARK_TABLES=1`, with [`shared_tables`]). In one run lists asked
/// again for 516 million slots' worth of tables another list had made that
/// frame with no constant views, of 656 million made, and found none of
/// them shared: the first list had run and given them back before the next
/// one asked.
fn park_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("XORCIST_PARK_TABLES"))
}

/// Whether a table that finds no dynamic slots reads a run another list
/// made this frame from the same records at another table, rather than
/// its draw being dropped (`XORCIST_SAME_TABLES=1`, with [`shared_tables`];
/// off, dropped as before). In one frame of a flash of light the title asked
/// for 451,641 slots against a ring of 606,784, 340,417 of them for tables
/// remade, and 4,531 tables were refused.
fn same_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("XORCIST_SAME_TABLES"))
}

/// `n` dynamic slots of `host` once the tables parked in the title heap at
/// `heap` went back, if any were.
fn unparked_room(heap: usize, host: &crate::descriptor::host::HostHeap, n: u32) -> Option<u32> {
    reclaim_parked_tables(heap, host).then(|| host.dynamic(n)).flatten()
}

pub(crate) fn reclaim_parked_tables(heap: usize, host: &crate::descriptor::host::HostHeap) -> bool {
    SharedTables::unpark(heap, host)
}

/// Title heap, then the table, its slot count and a hash of its records.
type FreshKey = (usize, (u64, u32, u64));
#[derive(Clone, Copy)]
struct SharedRun {
    slots: u32,
    users: u32,
    key: (u64, u32, u64),
    all_landed: bool,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct GoneSharedRun {
    heap: usize,
    host_id: u64,
    first: u32,
    slots: u32,
    all_landed: bool,
}

/// Tables made afresh this frame that other lists use as they are
/// ([`shared_tables`]). A run of dynamic slots is given back once the last
/// list using it has run, or with [`park_tables`] kept until the next frame
/// or until a table finds no room.
#[derive(Default)]
struct SharedTables {
    frame: u64,
    /// Key and host heap id: first dynamic slot, made this frame.
    made: std::collections::HashMap<(FreshKey, u64), u32>,
    /// (title heap, host heap id, first dynamic slot): slot count, lists
    /// using it (0: parked), key.
    held: std::collections::HashMap<(usize, u64, u32), SharedRun>,
    /// (title heap, host heap id, slot count, contents): the run of `made`
    /// last made from them, at whichever table ([`same_tables`]).
    same: std::collections::HashMap<(usize, u64, u32, u64), u32>,
    /// Runs parked.
    parked: u32,
    /// Parked runs of past frames, to go back once the lock is let go:
    /// (title heap, host heap id, first dynamic slot, slot count, every user landed).
    gone: Vec<GoneSharedRun>,
}

static SHARED_TABLES: std::sync::Mutex<Option<SharedTables>> = std::sync::Mutex::new(None);

impl SharedTables {
    fn this_frame(&mut self, frame: u64) {
        if self.frame != frame {
            self.frame = frame;
            self.made.clear();
            self.same.clear();
            self.unparked(None);
        }
    }

    /// Moves the parked runs of one title heap and host heap (of all for
    /// `None`) to `gone`; whether there were any.
    fn unparked(&mut self, heap: Option<(usize, u64)>) -> bool {
        if self.parked == 0 {
            return false;
        }
        let before = self.gone.len();
        let (made, same, gone) = (&mut self.made, &mut self.same, &mut self.gone);
        self.held.retain(|&(at, id, first), held| {
            if held.users > 0 || heap.is_some_and(|h| h != (at, id)) {
                return true;
            }
            if made.get(&((at, held.key), id)) == Some(&first) {
                made.remove(&((at, held.key), id));
            }
            if same.get(&(at, id, held.key.1, held.key.2)) == Some(&first) {
                same.remove(&(at, id, held.key.1, held.key.2));
            }
            gone.push(GoneSharedRun { heap: at, host_id: id, first, slots: held.slots, all_landed: held.all_landed });
            false
        });
        let taken = self.gone.len() - before;
        self.parked -= taken as u32;
        taken > 0
    }

    /// The first slot of the table made this frame for `key`, now used by
    /// one list more.
    fn found(&mut self, frame: u64, key: FreshKey, id: u64) -> Option<u32> {
        self.this_frame(frame);
        let first = *self.made.get(&(key, id))?;
        self.used(key.0, id, first)
    }

    /// The first slot of a run made this frame from the records `contents`
    /// of `n` slots in title heap `heap` and host heap `id`, at any table,
    /// now used by one list more.
    fn found_same(&mut self, frame: u64, heap: usize, id: u64, n: u32, contents: u64) -> Option<u32> {
        self.this_frame(frame);
        let first = *self.same.get(&(heap, id, n, contents))?;
        self.used(heap, id, first)
    }

    fn used(&mut self, heap: usize, id: u64, first: u32) -> Option<u32> {
        let held = self.held.get_mut(&(heap, id, first))?;
        if held.users == 0 {
            self.parked -= 1;
        }
        held.users += 1;
        Some(first)
    }

    fn added(&mut self, frame: u64, key: FreshKey, id: u64, first: u32, n: u32) {
        self.this_frame(frame);
        self.made.insert((key, id), first);
        self.same.insert((key.0, id, key.1.1, key.1.2), first);
        self.held.insert(
            (key.0, id, first),
            SharedRun { slots: n, users: 1, key: key.1, all_landed: true },
        );
    }

    /// One list less uses the run at `first`: its slot count once none does
    /// and it is not parked.
    fn dropped(&mut self, heap: usize, id: u64, first: u32, park: bool, landed: bool) -> Option<(u32, bool)> {
        let held = self.held.get_mut(&(heap, id, first))?;
        held.all_landed &= landed;
        held.users -= 1;
        if held.users > 0 {
            return None;
        }
        // Still the run a list asking for this table would find.
        if park && self.made.get(&((heap, held.key), id)) == Some(&first) {
            self.parked += 1;
            return None;
        }
        let held = self.held.remove(&(heap, id, first))?;
        if self.made.get(&((heap, held.key), id)) == Some(&first) {
            self.made.remove(&((heap, held.key), id));
        }
        if self.same.get(&(heap, id, held.key.1, held.key.2)) == Some(&first) {
            self.same.remove(&(heap, id, held.key.1, held.key.2));
        }
        Some((held.slots, held.all_landed))
    }

    fn find(key: FreshKey, id: u64) -> Option<u32> {
        let mut guard = SHARED_TABLES.lock().unwrap_or_else(|e| e.into_inner());
        let shared = guard.get_or_insert_with(Default::default);
        let found = shared.found(crate::frame::current(), key, id);
        let gone = std::mem::take(&mut shared.gone);
        drop(guard);
        Self::give_back(gone);
        found
    }

    fn find_same(heap: usize, id: u64, n: u32, contents: u64) -> Option<u32> {
        let mut guard = SHARED_TABLES.lock().unwrap_or_else(|e| e.into_inner());
        let shared = guard.get_or_insert_with(Default::default);
        let found = shared.found_same(crate::frame::current(), heap, id, n, contents);
        let gone = std::mem::take(&mut shared.gone);
        drop(guard);
        Self::give_back(gone);
        found
    }

    fn add(key: FreshKey, id: u64, first: u32, n: u32) {
        let mut guard = SHARED_TABLES.lock().unwrap_or_else(|e| e.into_inner());
        let shared = guard.get_or_insert_with(Default::default);
        shared.added(crate::frame::current(), key, id, first, n);
        let gone = std::mem::take(&mut shared.gone);
        drop(guard);
        Self::give_back(gone);
    }

    /// Runs parked in past frames go back.
    fn give_back(gone: Vec<GoneSharedRun>) {
        let mut landed = Vec::new();
        let mut pending = Vec::new();
        for gone in gone {
            if gone.all_landed {
                landed.push((gone.heap, gone.host_id, gone.first, gone.slots));
            } else {
                pending.push((gone.heap, gone.host_id, gone.first, gone.slots));
            }
        }
        crate::descriptor::release_landed_dynamic_batch(&landed);
        crate::descriptor::release_dynamic_batch(&pending, true);
    }

    /// The runs parked in the title heap at `heap` go back to `host`, its
    /// host heap; whether there were any.
    fn unpark(heap: usize, host: &crate::descriptor::host::HostHeap) -> bool {
        let mut guard = SHARED_TABLES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(shared) = guard.as_mut() else {
            return false;
        };
        let before = shared.gone.len();
        if !shared.unparked(Some((heap, host.id()))) {
            return false;
        }
        let ours = shared.gone.split_off(before);
        drop(guard);
        let mut landed = Vec::new();
        let mut pending = Vec::new();
        for gone in ours {
            if gone.all_landed {
                landed.push((gone.first, gone.slots));
            } else {
                pending.push((gone.first, gone.slots));
            }
        }
        host.release_landed_batch(host.id(), landed.into_iter());
        host.release_batch(host.id(), pending.into_iter(), true);
        true
    }

    fn let_go(heap: usize, id: u64, first: u32, retire_resources: bool, landed: bool) {
        let released = SHARED_TABLES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .and_then(|shared| shared.dropped(heap, id, first, park_tables(), landed));
        if let Some((n, all_landed)) = released {
            if retire_resources && all_landed {
                crate::descriptor::release_landed_dynamic_batch(&[(heap, id, first, n)]);
            } else {
                crate::descriptor::release_dynamic(heap, id, first, n, retire_resources);
            }
        }
    }
}

/// Whether an entry of a table not made afresh, read again in a list for the
/// same reader with nothing changed in the list since, is left as it is
/// (`XORCIST_TABLE_SAME=1`; off by default: every entry is gone through again
/// at every draw). Not entries read as unordered access.
fn table_same() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("XORCIST_TABLE_SAME") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("XORCIST_TABLE_SAME"))
}

/// A hash of records' words: 64 bits, two multiplications a record. (The
/// standard library's took 3 % of the recording threads' time.)
#[derive(Default)]
struct RecordHash(u64);

impl RecordHash {
    fn add(&mut self, [a, b, c]: [u32; 3]) {
        let fold = |x: u64, y: u64| {
            let p = u128::from(x) * u128::from(y);
            p as u64 ^ (p >> 64) as u64
        };
        let words = u64::from(a) << 32 | u64::from(b);
        let first = fold(self.0 ^ words ^ 0x2d35_8dcc_aa6c_78a5, 0x8bb8_4b93_962e_acc9 ^ u64::from(c));
        self.0 = fold(first ^ 0x4b33_a62e_d433_d4a3, 0x4d5a_2da5_1de1_aa47 ^ self.0.rotate_left(23)) ^ first;
    }
}

fn retain_selector_constant(
    list: &HostList, stamp: (u64, [u32; 3]), address: u64, size: u32,
) -> Option<std::sync::Arc<crate::bindless_snapshot::BoundConstant>> {
    if size == 0 || size > 65_536 { return None }
    let address = usize::try_from(address).ok()?;
    let (buffer, gpu, cpu_copy) = if let Some((buffer, gpu)) = list.place_constant_backing(address, size as usize, true) {
        (buffer, gpu, None)
    } else {
        let bytes = u64::from(size).next_multiple_of(256);
        let (buffer, cpu) = crate::host::host()?.upload_buffer_own(bytes)?;
        // SAFETY: the upload buffer is retained by the list. Initialise CBV
        // alignment padding and fill exactly the guest range at submission.
        let gpu = unsafe {
            std::ptr::write_bytes(cpu, 0, bytes as usize);
            buffer.GetGPUVirtualAddress()
        };
        let saved = list.defer_selector_constant(cpu, address as *const u8, size as usize);
        (buffer, gpu, Some(saved))
    };
    Some(std::sync::Arc::new(crate::bindless_snapshot::BoundConstant { buffer, gpu, size, stamp, cpu_copy }))
}

pub(crate) fn copy_aligned_srv(list: &HostList, source: &ID3D12Resource, offset: u64, dest: &ID3D12Resource, bytes: u64) {
    let enhanced = list.list7().unwrap_or_else(||
        crate::host::fail(format_args!("placed stencil SRV copy requires enhanced barriers")));
    let copy = crate::list::native_copy_barrier;
    // SAFETY: the source and destination cover the full view and are retained by the list.
    unsafe {
        copy(enhanced, source, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
        copy(enhanced, dest, D3D12_BARRIER_ACCESS_COPY_DEST, false);
        list.list.CopyBufferRegion(dest, 0, source, offset, bytes);
        copy(enhanced, dest, D3D12_BARRIER_ACCESS_COPY_DEST, true);
        copy(enhanced, source, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
    }
    list.keep(source);
}

fn readable(list: &HostList, kind: ResourceType, view: &View) {
    readable_view(list, kind, view, None, false);
}

fn view_disjoint_from_legacy_texture(list: &HostList, view: &View, address: u64, bytes: u64) -> bool {
    let check = |peer, size| list.disjoint_legacy_texture_peer((address, bytes), (peer, size));
    let resource = |guest: usize| {
        let guest = guest as This;
        if guest.is_null() { return true }
        if !crate::resource::at_title_address(guest) {
            // A committed display SRV still conflicts with a UAV of the
            // same resource. Heap ownership cannot prove those views disjoint.
            return crate::resource::gpu_address(guest) != address;
        }
        if let Some((data, bytes)) = crate::resource::buffer_bytes(guest) {
            return check(data as u64, bytes);
        }
        crate::resource::checked_texture_alias_extent(guest)
            .is_some_and(|(address, bytes)| check(address, bytes))
    };
    match view {
        View::Constant(peer, size) => *peer == 0 || *size == 0 || check(*peer, u64::from(*size)),
        View::Shader(guest, _) => resource(*guest),
        View::Unordered(guest, counter, _) => resource(*guest) && resource(*counter),
        View::Placed(unordered, desc, words) => {
            if let Some((peer, size)) = bounded_buffer_range(view) {
                return check(peer, size);
            }
            crate::resource::checked_placed_texture_alias_extent(*unordered, desc, words)
                .is_some_and(|(peer, size)| check(peer, size))
        }
        View::Sampler(_) | View::ConsoleSampler(_) => true,
    }
}

fn raw_cpu_xmem(address: u64, bytes: usize) -> bool {
    !crate::gpu_va::is_mapped_domain(address)
        && usize::try_from(address).is_ok_and(|at| crate::inplace::cover(at, bytes) != crate::inplace::Cover::None)
}

fn unresolved_mapped_graphics_view(view: &View) -> bool {
    match view {
        View::Shader(resource, _) => crate::resource::at_title_address(*resource as This),
        View::Unordered(resource, counter, _) => [resource, counter].into_iter()
            .any(|&resource| crate::resource::at_title_address(resource as This)),
        View::Constant(address, len) => !crate::gpu_va::is_mapped_domain(*address)
            && usize::try_from(*address).is_ok_and(|at| crate::inplace::overlaps_section(at, *len as usize)),
        View::Placed(_, resource, _) => !bounded_placed_buffer(view, resource).is_some_and(|(address, _)|
            crate::gpu_va::is_mapped_domain(address)),
        View::Sampler(..) | View::ConsoleSampler(..) => false,
    }
}

pub(crate) enum PlacedDrawUavWrite {
    Buffer { shadow: std::sync::Arc<crate::shadow::Shadow>, address: u64, bytes: u64, slot: u32 },
    Texture { texture: std::sync::Arc<crate::resource::HostTexture>, resource: usize,
        address: u64, bytes: u64, slot: u32, native_format: u32, record: crate::descriptor::TableRecord },
}

fn retained_buffer_write(writes: &[PlacedDrawUavWrite], address: u64, bytes: u64) -> bool {
    writes.iter().any(|write| matches!(write, PlacedDrawUavWrite::Buffer { address: from, bytes: len, .. }
        if *from == address && *len == bytes))
}

fn retain_r32_uav_as_raw(
    heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap, slot: u32, handle: u64,
    view: &View, writes: &[PlacedDrawUavWrite],
) -> Option<crate::descriptor::TableRecord> {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT};
    if slot < host.count() || host.has_raw_twins() { return None }
    let (address, bytes, mut desc) = crate::descriptor::host::bounded_typed_buffer_uav(view)?;
    if desc.Format != DXGI_FORMAT_R32_UINT { return None }
    let shadow = writes.iter().find_map(|write| match write {
        PlacedDrawUavWrite::Buffer { shadow, address: from, bytes: len, slot: index }
            if (*from, *len, *index) == (address, bytes, slot) => Some(shadow),
        _ => None,
    })?;
    shadow.offset_in(address)?;
    if shadow.left(address) < bytes { return None }
    let record = crate::descriptor::TableRecord::retain_showing(heap, handle, view, slot, &shadow.buffer)?;
    desc.Format = DXGI_FORMAT_R32_TYPELESS;
    desc.Anonymous.Buffer = D3D12_BUFFER_UAV {
        NumElements: u32::try_from(bytes / 4).ok()?, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default()
    };
    host.typed_buffer_uav_at(slot, view, &shadow.buffer, shadow.offset(address), desc).then_some(record)
}

struct HeapBufferUav {
    record: crate::descriptor::TableRecord,
    backing: HeapUavBacking,
}

enum HeapUavBacking {
    Native(crate::gpu_va::GpuWrite),
    Shadow { shadow: std::sync::Arc<crate::shadow::Shadow>, address: u64, bytes: u64 },
}

impl HeapBufferUav {
    fn check(&self, list: &HostList) -> bool {
        match &self.backing {
            HeapUavBacking::Native(_) => true,
            HeapUavBacking::Shadow { shadow, address, bytes } => {
                // Native Compute has no deferred Shadow handback. Also
                // require the native ledger path for shared section aliases.
                !list.is_native_compute() && !shadow.is_taken_over() && shadow.current_private_backing()
                    && !crate::inplace::overlaps_section(*address as usize, *bytes as usize)
                    && list.check_bindless_shadow_uav(*address, *bytes)
            }
        }
    }

    fn prepare(self, list: &HostList) {
        list.defer_native_descriptor(self.record);
        let bytes = match &self.backing {
            HeapUavBacking::Native(write) => write.bytes,
            HeapUavBacking::Shadow { bytes, .. } => *bytes,
        };
        BINDLESS_UAVS.fetch_add(1, Ordering::Relaxed);
        BINDLESS_UAV_BYTES.fetch_add(bytes, Ordering::Relaxed);
        match self.backing {
            HeapUavBacking::Native(write) => list.defer_native_write(write),
            HeapUavBacking::Shadow { shadow, address, bytes } => {
                shadow.refresh(list, address, bytes);
                shadow.shader_writes(list, address, bytes, 0);
            }
        }
    }
}

fn matches_heap_uav(host: &crate::descriptor::host::HostHeap, view: &View, kind: HeapReadKind) -> bool {
    use crate::descriptor::host::{bounded_raw_buffer_uav, bounded_typed_buffer_uav, matches_bindless_table_entry};
    matches_bindless_table_entry(view, kind) || kind == HeapReadKind::RawUav
        && (bounded_raw_buffer_uav(view).is_some() || host.has_raw_twins()
            && bounded_typed_buffer_uav(view).is_some_and(|(_, _, desc)|
                desc.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT))
}

/// Resolve the same ordinary slot used by the shader, then prove that its
/// native descriptor and the access plan name the same backing and range.
/// The guest record generation and native resource are rechecked at issue.
fn heap_buffer_uav(
    heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap,
    (slot, handle, ordinary): (u32, u64, bool), view: &View, kind: HeapReadKind,
) -> Option<HeapBufferUav> {
    use crate::descriptor::host::{bounded_raw_buffer_uav, bounded_typed_buffer_uav, buffer_copy, buffer_extent, native_raw_uav};
    if !matches_heap_uav(host, view, kind) { return None }
    let raw = kind == HeapReadKind::RawUav;
    let backing = if raw && let Some(write) = native_raw_uav(view) {
        HeapUavBacking::Native(write)
    } else {
        let (address, bytes, _) = if raw {
            bounded_raw_buffer_uav(view).or_else(|| host.has_raw_twins().then(|| bounded_typed_buffer_uav(view)).flatten())?
        } else {
            bounded_typed_buffer_uav(view)?
        };
        let (base, width) = buffer_extent(view)?;
        let end = base.checked_add(width)?;
        if crate::gpu_va::mapped_domain_overlaps(base, end) {
            let (target, base_offset) = crate::gpu_va::resolve(base, width)?;
            let offset = base_offset.checked_add(address.checked_sub(base)?)?;
            if !target.unordered() || raw && !offset.is_multiple_of(16) { return None }
            HeapUavBacking::Native(crate::gpu_va::GpuWrite { target, offset, bytes, stores: None, htile: None })
        } else {
            let (shadow, start, size) = buffer_copy(view)?;
            shadow.offset_in(address)?;
            let offset = shadow.offset(address);
            if (start, size) != (address, bytes) || shadow.left(address) < bytes
                || raw && !offset.is_multiple_of(16)
            {
                return None;
            }
            HeapUavBacking::Shadow { shadow, address, bytes }
        }
    };
    if ordinary {
        if host.shows_taken_over(slot) { host.make_again(slot); }
        if host.mirror(slot, handle, true).as_ref() != Some(view) { return None }
    }
    if !host.read_slot_present(slot, raw) {
        return None;
    }
    let buffer = match &backing {
        HeapUavBacking::Native(write) => write.target.buffer()?,
        HeapUavBacking::Shadow { shadow, .. } => &shadow.buffer,
    };
    let record = crate::descriptor::TableRecord::retain_showing(heap, handle, view, slot, buffer)?;
    Some(HeapBufferUav { record, backing })
}

enum PlacedDrawUav {
    Buffer { address: u64, bytes: u64, desc: D3D12_UNORDERED_ACCESS_VIEW_DESC },
    Texture { address: u64, bytes: u64, texture: std::sync::Arc<crate::resource::HostTexture>, resource: usize, words: [u32; 10] },
}

impl PlacedDrawUav {
    fn texture_extent(view: &View) -> Option<(u64, u64)> {
        let View::Unordered(resource, 0, Some(words)) = view else { return None };
        if words[1] != D3D12_UAV_DIMENSION_TEXTURE2D.0 as u32 || words[2] != 0 || words[3] != 0 { return None }
        crate::resource::placed_colour_uav_extent(*resource as This)
    }

    fn for_view(view: &View) -> Option<Self> {
        use crate::descriptor::host::bounded_typed_buffer_uav;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R32_UINT,
            DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_R32G32_UINT, DXGI_FORMAT,
        };
        if let Some((address, bytes, desc)) = bounded_typed_buffer_uav(view) {
            return Some(Self::Buffer { address, bytes, desc });
        }
        let View::Unordered(resource, 0, Some(words)) = view else { return None };
        if !matches!(DXGI_FORMAT(words[0] as i32), DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_FLOAT | DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8_UINT)
            || words[1] != D3D12_UAV_DIMENSION_TEXTURE2D.0 as u32
        {
            return None;
        }
        let (address, bytes) = Self::texture_extent(view)?;
        let texture = crate::resource::host_copy(*resource as This)?;
        Some(Self::Texture { address, bytes, texture, resource: *resource, words: *words })
    }

    fn extent(&self) -> (u64, u64) {
        match *self {
            Self::Buffer { address, bytes, .. } | Self::Texture { address, bytes, .. } => (address, bytes),
        }
    }
}

fn stencil_placed_range(view: &View) -> Option<(u64, u64, bool)> {
    if let View::Shader(resource, Some(words)) = view
        && words[1] == D3D12_SRV_DIMENSION_BUFFER.0 as u32
    {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_UNKNOWN};
        let raw = words[0] == DXGI_FORMAT_R32_TYPELESS.0 as u32
            && words[7] == 0 && words[8] == D3D12_BUFFER_SRV_FLAG_RAW.0 as u32;
        let structured = words[0] == DXGI_FORMAT_UNKNOWN.0 as u32 && words[8] == 0
            && (4..=2048).contains(&words[7]) && words[7].is_multiple_of(4);
        let typed = words[7] == 0 && words[8] == 0
            && crate::resource::element(words[0]).is_some_and(|(bytes, block)| bytes != 0 && block == 1);
        // The native descriptor constructor validates the concrete typed
        // format against the device before publishing the private slot.
        if !(raw || structured || typed) || words[2] != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING
            || !crate::resource::at_title_address(*resource as This)
        {
            return None;
        }
        let (address, bytes) = bounded_buffer_range(view)?;
        return (!crate::gpu_va::is_mapped_domain(address)).then_some((address, bytes, true));
    }
    if let View::Shader(resource, words) = view {
        let resource = *resource as This;
        let (address, bytes) = crate::resource::title_texture_placement(resource)?;
        let copy = crate::resource::host_copy(resource)?;
        // SAFETY: the retained native representation supplies the sample
        // count and flags of this title-address texture.
        let desc = unsafe { copy.texture.GetDesc() };
        let depth = desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        // A legacy title-address placement has no MappedTexture planes.
        // The non-HTile D16S8 profile uses the ordinary Depth Twin and the
        // compatible Windows plane-zero SRV on its R24G8 backing.
        let depth_srv = depth && crate::resource::d16s8_without_htile(resource)
            && words.as_ref().is_some_and(|words|
                words[0] == 119 && words[1] == D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32
                    && words[4] == 0 && matches!(words[5], 1 | u32::MAX) && words[6] == 0)
            && desc.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R24G8_TYPELESS
            && desc.MipLevels == 1 && desc.DepthOrArraySize == 1
            && native_depth_srv(resource).is_some();
        return (desc.SampleDesc.Count == 1
            && (!depth || depth_srv)
            && !crate::gpu_va::is_mapped_domain(address)).then_some((address, bytes, false));
    }
    let View::Placed(false, resource, words) = view else { return None };
    if resource[0] != 1 {
        let address = u64::from(words[10]) | u64::from(words[11]) << 32;
        let bytes = crate::resource::placed_bytes(resource)?;
        return (address != 0 && !crate::gpu_va::is_mapped_domain(address)
            && resource[9] == 1 && resource[12] & 2 == 0).then_some((address, bytes, false));
    }
    if words[1] != D3D12_SRV_DIMENSION_BUFFER.0 as u32 || words[2] != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING { return None }
    let (address, bytes) = bounded_placed_buffer(view, resource)?;
    (!crate::gpu_va::is_mapped_domain(address)).then_some((address, bytes, true))
}

fn bounded_placed_buffer(view: &View, resource: &[u32; 14]) -> Option<(u64, u64)> {
    let View::Placed(_, _, desc) = view else { return None };
    if resource[0] != 1 || desc[1] != D3D12_SRV_DIMENSION_BUFFER.0 as u32 { return None }
    bounded_buffer_range(view)
}

fn bounded_buffer_range(view: &View) -> Option<(u64, u64)> {
    let (address, bytes) = crate::descriptor::host::buffer_range(view)?;
    let (base, width) = crate::descriptor::host::buffer_extent(view)?;
    let end = address.checked_sub(base)?.checked_add(bytes)?;
    (bytes != 0 && end <= width).then_some((address, bytes))
}

fn prepare_structured_raw_twin(
    list: &HostList, heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap,
    slot: u32, handle: u64, view: &View,
) -> Option<()> {
    let (address, bytes) = bounded_buffer_range(view)?;
    if u32::try_from(bytes / 4).is_err() { return None }
    if host.shows_taken_over(slot) { host.make_again(slot); }
    if host.mirror(slot, handle, true).as_ref() != Some(view) || !host.read_slot_present(slot, true) {
        return None;
    }
    // The aligned structured range is emitted as a raw view by buffer_srv_on.
    // Confirm that both descriptors still name the resource being refreshed.
    let (shadow, start, size) = crate::descriptor::host::buffer_copy(view)?;
    shadow.offset_in(address)?;
    let offset = shadow.offset(address);
    if (start, size) != (address, bytes) || shadow.left(address) < bytes
        || !offset.is_multiple_of(16) || offset.checked_add(bytes)? > shadow.width()
        || shadow.in_place() || shadow.is_taken_over() || !shadow.current_private_backing()
    {
        return None;
    }
    let record = crate::descriptor::TableRecord::retain_showing(heap, handle, view, slot, &shadow.buffer)?;
    list.defer_native_descriptor(record);
    shadow.refresh(list, address, bytes);
    host.slot_tabled(slot);
    Some(())
}

fn native_depth_srv(resource: This) -> Option<std::sync::Arc<crate::resource::HostTexture>> {
    let copy = crate::resource::made_copy(resource)?;
    let flags = D3D12_RESOURCE_FLAGS(copy.flags() as i32);
    (flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
        && !flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
        && (copy.aliased_rt.is_none() || crate::alias_rt::strict() && crate::alias_rt::depth_twins())).then_some(copy)
}

pub(crate) fn native_depth_uav(view: &View) -> Option<(crate::gpu_va::DepthWrite, D3D12_UNORDERED_ACCESS_VIEW_DESC)> {
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_R32_TYPELESS,
        DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
    };
    let View::Unordered(resource, 0, Some(words)) = view else { return None };
    let resource = *resource as This;
    let mapped = crate::resource::mapped_texture(resource).is_some();
    if !crate::resource::depth_and_unordered(resource) || (!mapped && crate::texback::wanted(resource)) {
        return None;
    }
    // The first use of a mapped depth resource can be a UAV operation.
    let depth = if mapped { crate::resource::host_copy(resource) } else { native_depth_srv(resource) }?;
    let desc = crate::descriptor::host::uav_desc(words);
    // SAFETY: the live DSV and the tagged UAV members describe the selected range.
    let layout = unsafe { depth.texture.GetDesc() };
    let (plane, selection) = crate::texture::uav_subresources(&desc, &layout)?;
    let stencil = match (layout.Format, desc.Format, plane) {
        (DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_FLOAT, 0) => false,
        (DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_R32_FLOAT | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, 0) => false,
        (DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT, 1) => true,
        _ => return None,
    };
    let twin = crate::resource::twin(resource)?;
    let (native, native_desc) = crate::descriptor::host::depth_twin_clear_uav(resource, Some(&desc))?;
    let expected = if stencil || layout.Format == DXGI_FORMAT_R32_TYPELESS {
        &twin.colour.texture
    } else {
        &twin.plane.as_ref()?.texture
    };
    if native != expected || (layout.Format == DXGI_FORMAT_R32G8X24_TYPELESS && !depth.mapped
        && (twin.plane.is_none() || twin.through.is_none()))
    {
        return None;
    }
    Some((crate::gpu_va::DepthWrite {
        depth, twin, views: vec![crate::gpu_va::DepthView { mip: selection.mips.start, slices: selection.slices, stencil }],
    }, native_desc))
}

fn native_colour_uav(view: &View) -> Option<(This, std::sync::Arc<crate::resource::HostTexture>, crate::texture::MappedSubresources)> {
    let View::Unordered(resource, 0, Some(words)) = view else { return None };
    let resource = *resource as This;
    let (texture, selection) = crate::texture::mapped_colour_uav(resource, &crate::descriptor::host::uav_desc(words))?;
    Some((resource, texture, selection))
}

/// Host slot `index` of the title's view heap made for a reader of `kind`,
/// and what it views brought up to date for it ([`readable_view`]): refreshed
/// before, written back after through unordered access. Both a descriptor
/// table's entry and a heap index a shader is proven to compute take this
/// path. `None` when the title's slot holds no view.
fn prepare_heap_slot(
    list: &HostList, heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap,
    batch: &mut crate::descriptor::host::QueueFlusher<'_>, (index, handle): (u32, u64), kind: ResourceType,
) -> Option<View> {
    let (mut view, mut already_tabled) = batch.mirror_tabled(index, handle)?;
    // A slot made on a window a longer one took the place of is made
    // again on the longer one here, as the pass over the heap does
    // for the slots it looks at (`crate::shadow::grow`): the pass
    // leaves a draw's table to the draw, and the slot would show the
    // shorter window until the title wrote it again, while root
    // views, vertex buffers and the slots made since use the longer
    // one. What shaders write through the one is in the other only
    // after the copy back and a refresh: a frame late.
    if host.shows_taken_over(index) {
        host.make_again(index);
        (view, already_tabled) = batch.mirror_tabled(index, handle)?;
        crate::shadow::GROWN[2].fetch_add(1, Ordering::Relaxed);
    }
    // Read through slot `index` of the title's heap: with the
    // sampled marks on, a slot no shader sampled lately is no read
    // (`crate::alias_rt::Via::Idle`).
    let mapped = match &view {
        View::Shader(resource, _) => crate::resource::mapped_texture(*resource as This).is_some(),
        View::Unordered(resource, ..) => crate::resource::mapped_colour_uav(*resource as This),
        _ => false,
    };
    let native_depth = list.is_native_compute() && match (&view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => native_depth_srv(*resource as This).is_some(),
        (View::Unordered(..), ResourceType::Uav) => native_depth_uav(&view).is_some(),
        _ => false,
    };
    let record = (mapped || native_depth).then(|| crate::descriptor::TableRecord::retain(heap, handle, &view)
        .unwrap_or_else(|| crate::host::fail(format_args!("native texture descriptor disappeared during binding"))));
    crate::alias_rt::in_slot(index, || readable_view(list, kind, &view, record, false));
    // Up to date by this draw: not the texture pass's to make.
    if !already_tabled {
        if crate::descriptor::host::is_texture_view(&view) {
            host.texture_slot_tabled(index, true);
        } else {
            host.slot_tabled(index);
        }
    }
    Some(view)
}

fn readable_view(list: &HostList, kind: ResourceType, view: &View, table: Option<crate::descriptor::TableRecord>, required: bool) {
    #[cfg(feature = "diagnostics")]
    let mut mark = crate::copystat::stage_mark();
    const UNORDERED_ACCESS: u32 = 0x8;
    if kind == ResourceType::Uav && let View::Unordered(resource, ..) = view
        && crate::resource::mapped_htile(*resource as This)
    {
        crate::host::fail(format_args!("physical HTile UAV binding requires validated tile state, address={:#x}",
            crate::resource::gpu_address(*resource as This)));
    }
    if kind == ResourceType::Uav && let View::Unordered(resource, ..) = view
        && crate::resource::mapped_colour_uav(*resource as This)
    {
        let graphics = !list.is_native_compute() && list.tracks_attachment_bindings();
        let (resource, texture, selection) = native_colour_uav(view).filter(|_| list.is_native_compute() || graphics)
            .unwrap_or_else(|| crate::host::fail(format_args!("mapped colour UAV requires tracked native access and a typed texture view")));
        let planes = crate::resource::mapped_texture_planes(resource).expect("mapped colour UAV storage");
        crate::readwatch::written(resource, crate::readwatch::UAV);
        #[cfg(feature = "diagnostics")]
        crate::capture::note_target(resource);
        if graphics {
            let accesses: Vec<_> = crate::host::depth_twin::mapped_view_accesses(&planes[0], &selection, true).collect();
            list.prepare_attachment_uav(accesses.into_iter(), || list.prepare_mapped_view(&texture, &planes[0], selection, true, None));
        } else {
            let record = table.unwrap_or_else(|| crate::host::fail(format_args!("mapped colour UAV requires a tracked table slot")));
            list.defer_native_descriptor(record);
            list.prepare_mapped_view(&texture, &planes[0], selection, true, None);
        }
        return;
    }
    if list.is_native_compute() && kind == ResourceType::Uav && let Some((write, _)) = native_depth_uav(view) {
        let record = table.unwrap_or_else(|| crate::host::fail(format_args!("native depth UAV requires a tracked guest table slot")));
        if let View::Unordered(resource, ..) = view {
            crate::readwatch::written(*resource as This, crate::readwatch::UAV);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
        }
        list.defer_native_descriptor(record);
        if write.depth.mapped {
            let View::Unordered(resource, ..) = view else { unreachable!() };
            list.prepare_mapped_depth_uav(*resource as This, &write);
        } else {
            list.defer_depth_write(write);
        }
        return;
    }
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if kind == ResourceType::Uav && crate::descriptor::host::prepare_native_uav(list, view, STORES.get() || !write_skip()) {
        return;
    }
    if matches!(kind, ResourceType::Srv | ResourceType::Cbv)
        && let Some((address, len)) = match view {
            View::Constant(address, bytes) => Some((*address, u64::from(*bytes))),
            _ => crate::descriptor::host::buffer_range(view),
        }
        && len > 0 && crate::gpu_va::is_mapped_domain(address)
    {
        crate::shadow::native_read(list, address, len)
            .unwrap_or_else(|| crate::host::fail(format_args!("native GPU VA view escapes its resource")));
        return;
    }
    if let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(view) {
        shadow.refresh(list, address, len);
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() || !write_skip() {
                shadow.shader_writes(list, address, len, 0);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::stage("rd.buffer", &mut mark);
    match (view, kind) {
        (View::Shader(resource, desc), ResourceType::Srv) => {
            if list.is_native_compute() && let Some(depth) = native_depth_srv(*resource as This) && !depth.mapped {
                let record = table.unwrap_or_else(|| crate::host::fail(format_args!("native depth SRV requires a tracked guest table slot")));
                list.defer_native_descriptor(record);
                list.defer_depth_read(depth);
                return;
            }
            if crate::resource::mapped_texture(*resource as This).is_some() {
                // Native Compute validates the original guest slot at submit.
                // Direct can also read a descriptor owned by its retained
                // dynamic table. The detile itself retains the source and
                // destination independently of the descriptor's storage.
                if let Some(record) = table {
                    list.defer_native_descriptor(record);
                } else if list.is_native_compute() {
                    crate::host::fail(format_args!("native Compute mapped SRV requires a tracked guest table slot"));
                }
                if list.is_native_compute()
                    && let Some(selection) = crate::texture::mapped_colour_srv(*resource as This, desc.as_ref())
                {
                    let planes = crate::resource::mapped_texture_planes(*resource as This).expect("mapped colour SRV storage");
                    let texture = crate::resource::host_copy(*resource as This)
                        .unwrap_or_else(|| crate::host::fail(format_args!("mapped colour SRV allocation failed")));
                    list.prepare_mapped_view(&texture, &planes[0], selection, false, None);
                    return;
                }
                crate::texture::upload_mapped_srv(list, *resource as This, desc.as_ref());
                if crate::resource::exact_physical_d16_srv(*resource as This, desc.as_ref()) { return }
                let state = if list.is_native_compute() { 0x40 } else { SHADER_RESOURCE };
                crate::list::ensure_state(list, *resource as This, state);
                return;
            }
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            // (Both copies on the host stand in for title memory the
            // console reads as it is: the layer's uses of the textures,
            // `crate::alias_rt::Via::Layer`.)
            crate::alias_rt::layer(crate::alias_rt::Site::Seed, || {
                crate::texture::seed_pending(list, *resource as This);
            });
            let aliased = crate::alias_rt::layer(crate::alias_rt::Site::FormatAlias, || {
                crate::resource::alias_of(*resource as This)
                    .is_some_and(|source| crate::texture::alias(list, *resource as This, source.get()))
            });
            if !aliased
                && let Some(t) = crate::resource::host_copy(*resource as This)
                && t.flags() & 0x7 == 0
            {
                // (A texture the title writes: no target, depth or unordered
                // access, `crate::texture::title_written`.)
                // Of a texture the title placed, the levels the view shows.
                let first = match (&placed, view) {
                    (Some(_), View::Shader(_, Some(desc))) => crate::resource::first_mip(desc),
                    _ => 0,
                };
                crate::texture::upload_from_view(list, *resource as This, first, required);
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("rd.texture", &mut mark);
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(*resource as This, false, false);
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            // (A slot the draw's shaders declare: a read, for aliased
            // textures, `crate::alias_rt::Via`.)
            crate::alias_rt::via(crate::alias_rt::Via::Bind, || {
                crate::list::ensure_state(list, *resource as This, state);
            });
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("rd.state", &mut mark);
            // `XORCIST_DUMP_READS=1`: textures shaders read are dumped with the targets too
            // (a pass's input written in an earlier frame, which no pass of the frame writes).
            #[cfg(feature = "diagnostics")]
            {
                static READS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                // Only textures the card writes (targets, depth, unordered access), not materials.
                if *READS.get_or_init(|| crate::switch::on("XORCIST_DUMP_READS"))
                    && crate::resource::host_copy(*resource as This).is_some_and(|t| t.flags() & 0x7 != 0)
                {
                    crate::capture::note_target(*resource as This);
                }
            }
            #[cfg(feature = "diagnostics")]
            if tracing::enabled!(tracing::Level::DEBUG)
                && let Some(t) = crate::resource::host_resource(*resource as This)
            {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            note_texture_uav_write(list, *resource as This);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(*resource as This, true, true) {
                crate::alias_rt::via(crate::alias_rt::Via::Bind, || {
                    crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
                });
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("rd.uav", &mut mark);
        }
        _ => {}
    }
}

fn note_texture_uav_write(list: &HostList, resource: This) {
    #[cfg(feature = "diagnostics")]
    crate::capture::note_target(resource);
    list.texture_written(resource);
    crate::readwatch::written(resource, crate::readwatch::UAV);
}

/// The pixel shaders whose draws get their slots listed
/// ([`State::slots_text`]): `XORCIST_LIST_SLOTS`, hash prefixes separated
/// by commas. None by default.
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("XORCIST_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same value, which `slots.py` knows), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!("memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}", print_4k(at), print_4k(last))
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            // (Last, so that readers of the older lines still find
            // theirs: the level the view starts at, and how many it shows.)
            format!("placed texture view_format={} {state} view_levels={}+{}", d[0], d[4], d[5] as i32)
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {} view_levels={}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This),
                d.as_ref().map_or("all".to_owned(), |d| format!("{}+{}", d[4], d[5] as i32))
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Effective `(width, height)` of a bound render target view at its mip slice.
fn rtv_bounds(texture: &ID3D12Resource, desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>) -> Option<(i32, i32)> {
    // SAFETY: a live resource.
    let r = unsafe { texture.GetDesc() };
    if r.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return None;
    }
    let mip = match desc {
        // SAFETY: each arm reads the union variant matching `d.ViewDimension`.
        Some(d) => unsafe {
            match d.ViewDimension {
                D3D12_RTV_DIMENSION_TEXTURE1D => d.Anonymous.Texture1D.MipSlice,
                D3D12_RTV_DIMENSION_TEXTURE1DARRAY => d.Anonymous.Texture1DArray.MipSlice,
                D3D12_RTV_DIMENSION_TEXTURE2D => d.Anonymous.Texture2D.MipSlice,
                D3D12_RTV_DIMENSION_TEXTURE2DARRAY => d.Anonymous.Texture2DArray.MipSlice,
                D3D12_RTV_DIMENSION_TEXTURE3D => d.Anonymous.Texture3D.MipSlice,
                _ => 0,
            }
        },
        None => 0,
    };
    let w = (r.Width >> mip).max(1).min(i32::MAX as u64) as i32;
    let h = if r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        1
    } else {
        (r.Height >> mip).max(1).min(i32::MAX as u32) as i32
    };
    Some((w, h))
}

/// Effective `(width, height)` of a bound depth-stencil view at its mip slice.
fn dsv_bounds(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> (i32, i32) {
    // SAFETY: a live resource.
    let r = unsafe { texture.GetDesc() };
    let mip = match desc {
        // SAFETY: each arm reads the union variant matching `d.ViewDimension`.
        Some(d) => unsafe {
            match d.ViewDimension {
                D3D12_DSV_DIMENSION_TEXTURE1D => d.Anonymous.Texture1D.MipSlice,
                D3D12_DSV_DIMENSION_TEXTURE1DARRAY => d.Anonymous.Texture1DArray.MipSlice,
                D3D12_DSV_DIMENSION_TEXTURE2D => d.Anonymous.Texture2D.MipSlice,
                D3D12_DSV_DIMENSION_TEXTURE2DARRAY => d.Anonymous.Texture2DArray.MipSlice,
                _ => 0,
            }
        },
        None => 0,
    };
    let w = (r.Width >> mip).max(1).min(i32::MAX as u64) as i32;
    let h = if r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        1
    } else {
        (r.Height >> mip).max(1).min(i32::MAX as u32) as i32
    };
    (w, h)
}

/// Clamps `rect` to `[0..width, 0..height]` when target bounds are present so
/// the viewport/scissor render area never exceeds the smallest bound target.
fn clamp_scissor(rect: RECT, bounds: Option<(i32, i32)>) -> RECT {
    match bounds {
        Some((w, h)) => {
            let left = rect.left.clamp(0, w);
            let top = rect.top.clamp(0, h);
            RECT {
                left,
                top,
                right: rect.right.clamp(left, w),
                bottom: rect.bottom.clamp(top, h),
            }
        }
        None => rect,
    }
}

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Ok(l1) = list.list.cast::<ID3D12GraphicsCommandList1>()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

/// The frame [`PASS_FRAME_NANOS`] counts for, and the nanoseconds its runs
/// of the pass over textures picked by index took ([`texspk_pass_ms`]).
static PASS_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static PASS_FRAME_NANOS: AtomicU64 = AtomicU64::new(0);

/// The milliseconds a frame's runs of the pass over textures picked by index
/// take together at most (`XORCIST_TEXSPK_PASS_MS=<n>`, 1 to 1000; unset or
/// 0: each run within `XORCIST_TEXTURE_STAGE_MS` alone, as before). The
/// slots left wait for the next frame's runs, as those past a run's time do
/// now; runs before a bake keep their own budget.
///
/// The pass runs several times a frame (its own, the early one at the
/// frame's first draw, 16 ms each in the launcher): walking through the
/// world it took 2.2-2.7 s of each 5 seconds in the stretches with frames
/// over 50 ms (3,000 uploads a second, every one through a staging buffer
/// made for it and detiled whole), 0.6-0.9 s in calm ones. With 8 ms (RTX
/// 4090, Ryzen 9 7950X3D, DLSS Quality, no frame cap, the walking route
/// through the first boat mission) the mean went from 39.4 to 47.0 fps.
/// What changes for the picture: a texture picked by index may show a frame
/// or more later in such a burst (its slot shows what it showed until then,
/// `XORCIST_SHOW_NEW_LATER`).
fn texspk_pass_ms() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("XORCIST_TEXSPK_PASS_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&ms| ms > 0)
            .map(|ms| ms.min(1000))
    })
}

/// A run's time within the frame's cap of `cap_ms` milliseconds when the
/// frame's runs took `spent_ns` nanoseconds already: no more than `span`.
fn pass_span_left(span: std::time::Duration, cap_ms: u64, spent_ns: u64) -> std::time::Duration {
    let cap = std::time::Duration::from_millis(cap_ms);
    span.min(cap.saturating_sub(std::time::Duration::from_nanos(spent_ns)))
}

/// Effective per-frame texture pass cap in milliseconds from the configured
/// `XORCIST_TEXSPK_PASS_MS` baseline.
///
/// Cards with > 12 GiB VRAM and free room get twice the baseline cap (capped
/// at 1000 ms) so larger staging budgets can drain, and an active catch-up
/// burst (`on_time >= 1024`, `room`, not pressured) triples the baseline cap
/// instead of being clamped back down to the calm-frame cap. Cards at
/// `<= 12 GiB`, full cards (`!room`), or pressured host RAM keep the baseline
/// cap.
fn texspk_cap_ms(
    base_cap_ms: u64,
    vram_budget: Option<u64>,
    room: bool,
    pressured: bool,
    catchup_active: bool,
) -> u64 {
    const GIB: u64 = 1 << 30;
    if !room || pressured {
        return base_cap_ms;
    }
    let scaled = if catchup_active {
        base_cap_ms.saturating_mul(3)
    } else if vram_budget.is_some_and(|b| b > 12 * GIB) {
        base_cap_ms.saturating_mul(2)
    } else {
        base_cap_ms
    };
    scaled.min(1000)
}

/// Preserve the existing per-axis clamp and check the grid before submitting it.
fn direct_mesh_grid(groups: [u32; 3]) -> Option<([u32; 3], u32)> {
    // DirectX-Headers d3d12.h. The pinned windows bindings omit this constant.
    const D3D12_MS_DISPATCH_MAX_THREAD_GROUPS_PER_GRID: u64 = 0x3f_ffff;
    let dims = groups.map(|n| n.min(D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION));
    let [x, y, z] = dims.map(u64::from);
    let total = x * y * z;
    (total <= D3D12_MS_DISPATCH_MAX_THREAD_GROUPS_PER_GRID).then_some((dims, total as u32))
}

/// Per-frame texture staging byte budget scaled from the adapter's local VRAM
/// budget (`None` keeps the 192 MiB 12 GiB baseline).
fn staging_budget_per_frame(vram_budget: Option<u64>) -> u64 {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    match vram_budget {
        Some(budget) if budget <= 6 * GIB => 96 * MIB,
        Some(budget) if budget >= 20 * GIB => 384 * MIB,
        Some(budget) if budget > 12 * GIB => 256 * MIB,
        _ => 192 * MIB,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "requires a native D3D12 adapter"]
    fn legacy_d16s8_depth_srv_is_admitted_without_mapped_planes() -> anyhow::Result<()> {
        use super::*;
        use anyhow::Context;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R24_UNORM_X8_TYPELESS, DXGI_SAMPLE_DESC};
        use windows::core::Interface;

        let host = crate::host::host().context("native D3D12 adapter")?;
        let null = std::ptr::null();
        let memory = vec![0u8; 4 * crate::pagebuf::TILE as usize];
        let address = (memory.as_ptr() as u64).next_multiple_of(crate::pagebuf::TILE);
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 32, Height: 32, DepthOrArraySize: 1, MipLevels: 1,
            Format: DXGI_FORMAT(118), SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAGS(0x8030_0006u32 as i32),
            ..Default::default()
        };
        struct Guest(This);
        impl Drop for Guest {
            fn drop(&mut self) {
                crate::resource::resource_release(self.0);
            }
        }
        let mut resource = null;
        assert_eq!(crate::resource::create_at_address(null, address, (&raw const desc).cast(), 0, null.cast(),
            &crate::resource::PAGEABLE_IIDS[0], &mut resource), 0);
        let _resource = Guest(resource);
        let (_, bytes) = crate::resource::title_texture_placement(resource).context("legacy placement extent")?;
        assert!(bytes <= 3 * crate::pagebuf::TILE);
        assert!(crate::resource::mapped_texture_planes(resource).is_none());
        let mut words = [119, 4, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, 0, 0, 1, 0, 0, 0, 0];
        assert_eq!(stencil_placed_range(&View::Shader(resource as usize, Some(words))), Some((address, bytes, false)));
        assert_eq!(crate::descriptor::host::srv_desc(&words).Format, DXGI_FORMAT_R24_UNORM_X8_TYPELESS);
        struct GuestHeap(This);
        impl Drop for GuestHeap {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    crate::object::slot::<extern "system" fn(This) -> u32>(self.0, 0x10)(self.0);
                }
            }
        }
        let mut guest_heap = GuestHeap(null);
        let heap_desc = [0u32, 16, 1, 0, 0, 0, 0, 0];
        let iid = ID3D12DescriptorHeap::IID;
        let iid = crate::object::guid(iid.data1, iid.data2, iid.data3, iid.data4);
        assert_eq!(crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut guest_heap.0), 0);
        let heap = crate::descriptor::heap(guest_heap.0);
        let native = heap.host().context("native descriptor heap")?;
        let index = native.dynamic_table(1).context("private table entry")?;
        let handle = heap.start;
        crate::descriptor::create_srv(null, resource, &words, handle);
        let view = crate::descriptor::view(handle).context("guest depth SRV")?;
        let depth = native_depth_srv(resource).context("native depth SRV backing")?;
        assert!(native.make_at(index, &view));
        assert!(crate::descriptor::TableRecord::retain_showing(heap, handle, &view, index, &depth.texture).is_some());
        words[6] = 1;
        assert!(stencil_placed_range(&View::Shader(resource as usize, Some(words))).is_none());
        assert!(host.log_messages().is_none());
        Ok(())
    }

    #[test]
    #[ignore = "requires a D3D12 adapter with shader model 6.6"]
    fn structured_raw_srv_and_ordinary_raw_uav_keep_view_bounds() -> anyhow::Result<()> {
        raw_srv_and_uav_keep_view_bounds(false)
    }

    #[test]
    #[ignore = "requires D3D12 shader model 6.6 with RAW twins disabled"]
    fn retained_r32_uint_uav_uses_raw_view_of_the_same_buffer_range() -> anyhow::Result<()> {
        raw_srv_and_uav_keep_view_bounds(true)
    }

    fn raw_srv_and_uav_keep_view_bounds(typed: bool) -> anyhow::Result<()> {
        use super::*;
        use anyhow::{Context, ensure};
        use crate::{descriptor, object};
        use xorcist_shader::emit::bindless::RawSelectorInput;

        let host = crate::host::host().context("native D3D12 adapter")?;
        let (adapter, _) = host.adapter_name().context("adapter name")?;
        let _ = host.log_messages();
        let null: This = std::ptr::null();
        let mut dev = null;
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        assert_eq!(crate::device::create(null.cast(), &crate::device::CHECKED_VERSION, &crate::device::IID, &mut dev), 0);
        let mut owner = null;
        let guid = ID3D12DescriptorHeap::IID;
        let iid = object::guid(guid.data1, guid.data2, guid.data3, guid.data4);
        let heap_desc = [0u32, 2, 1, 0, 0, 0, 0, 0];
        assert_eq!(descriptor::create_heap(dev, heap_desc.as_ptr().cast(), &iid, &mut owner), 0);
        let heap = descriptor::heap(owner);
        let native = heap.host().context("native view heap")?;
        let index = xorcist_shader::emit::raw_views();
        assert_eq!(native.has_raw_twins(), index != 0);
        if std::env::var("XORCIST_RAW_VIEWS").as_deref() == Ok("0") {
            assert_eq!(index, 0);
        }
        assert_eq!(native.read_slot(index, true), Some(0));
        let handle = heap.handle(0).context("guest slot zero")?;
        let output_handle = heap.handle(1).context("guest slot one")?;

        use crate::memcalls::sys::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        // SAFETY: this test owns a private page until the GPU read is complete.
        let data = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        // SAFETY: the output is a separate private allocation for exact write-back.
        let output = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        ensure!(!data.is_null() && !output.is_null());
        let payload = [0x1122_3344u32, 0x5566_7788, 0x99aa_bbcc, 0xddee_ff01];
        // SAFETY: these words and the initialized output lie inside their private pages.
        unsafe {
            data.cast::<u32>().add(11).write(0xdead_beef);
            std::ptr::copy_nonoverlapping(payload.as_ptr(), data.cast::<u32>().add(4), payload.len());
            output.cast::<u8>().write_bytes(0xad, 48);
        }
        let mut resource = [0; 14];
        resource[0] = 1;
        resource[4] = 48;
        let mut desc = [0; 16];
        desc[1] = D3D12_SRV_DIMENSION_BUFFER.0 as u32;
        desc[2] = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        desc[4] = 1;
        desc[6] = 1;
        desc[7] = 16;
        let address = data as u64;
        desc[10] = address as u32;
        desc[11] = (address >> 32) as u32;
        descriptor::create_placed_srv(dev, &resource, &desc, handle);
        let mut uav = [0; 16];
        uav[0] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS.0 as u32;
        uav[1] = D3D12_UAV_DIMENSION_BUFFER.0 as u32;
        uav[2] = 4;
        uav[4] = 6;
        uav[8] = D3D12_BUFFER_UAV_FLAG_RAW.0 as u32;
        let output_address = output as u64;
        uav[10] = output_address as u32;
        uav[11] = (output_address >> 32) as u32;
        if typed {
            ensure!(!native.has_raw_twins());
            uav[0] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT.0 as u32;
            uav[8] = 0;
        }
        descriptor::create_placed_uav(dev, &resource, &uav, output_handle);
        uav[4] = 9;
        let oversized = View::Placed(true, resource, uav);
        assert!(descriptor::host::bounded_raw_buffer_uav(&oversized).is_none());
        assert!(descriptor::host::bounded_typed_buffer_uav(&oversized).is_none());
        let view = descriptor::view(handle).context("structured guest SRV")?;
        let write_view = descriptor::view(output_handle).context("raw guest UAV")?;
        ensure!(descriptor::host::structured_srv_for_raw_twin(&view));
        assert!(!descriptor::host::structured_srv_has_exact_raw_window(&view, 20, 48));
        assert!(!descriptor::host::structured_srv_has_exact_raw_window(&view, 16, 31));
        let list = host.new_list()?;
        prepare_structured_raw_twin(&list, heap, native, 0, handle, &view).context("exact native RAW SRV")?;
        let selector = RawSelectorInput { descriptor_index: index, byte_offset: 28, constant: false };
        let outside = crate::bindless_snapshot::Source::resolve(&list, selector, heap, 0, handle, &view)
            .context("out-of-bounds selector in a 16-byte SRV")?;
        let extent = crate::bindless_snapshot::Source::resolve(&list, RawSelectorInput { byte_offset: u32::MAX, ..selector }, heap, 0, handle, &view)
            .context("bounded RAW view size")?;
        let stamp = (handle, descriptor::record_at(handle).context("guest SRV stamp")?);
        let snapshot = crate::bindless_snapshot::Snapshot::record(&list, vec![outside, extent], vec![stamp])
            .context("bounded selector checkpoint")?;
        let output_index = if typed {
            let (address, bytes, desc) = descriptor::host::bounded_typed_buffer_uav(&write_view).context("typed UAV range")?;
            let (shadow, _, _) = descriptor::host::buffer_copy(&write_view).context("typed UAV backing")?;
            let slot = native.dynamic_table(1).context("private UAV descriptor")?;
            shadow.refresh(&list, address, bytes);
            assert!(native.typed_buffer_uav_at(slot, &write_view, &shadow.buffer, shadow.offset(address), desc));
            let writes = [PlacedDrawUavWrite::Buffer { shadow: shadow.clone(), address, bytes, slot }];
            assert!(retain_r32_uav_as_raw(heap, native, 1, output_handle, &write_view, &writes).is_none());
            assert!(retain_r32_uav_as_raw(heap, native, slot, output_handle, &write_view, &[]).is_none());
            let record = retain_r32_uav_as_raw(heap, native, slot, output_handle, &write_view, &writes)
                .context("RAW descriptor of private UAV range")?;
            list.defer_native_descriptor(record);
            shadow.shader_writes(&list, address, bytes, 0);
            slot
        } else {
            let write = heap_buffer_uav(heap, native, (1, output_handle, true), &write_view, HeapReadKind::RawUav)
                .context("exact ordinary raw UAV")?;
            ensure!(write.check(&list));
            write.prepare(&list);
            index + 1
        };
        let shader = crate::hlsl::dxc_compile_for("structured RAW SRV bounds", r#"
cbuffer Indices : register(b0) { uint inputIndex; uint outputIndex; };
[RootSignature("RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=2,b0)")]
[numthreads(1,1,1)]
void main() {
    ByteAddressBuffer input = ResourceDescriptorHeap[inputIndex];
    RWByteAddressBuffer output = ResourceDescriptorHeap[outputIndex];
    uint bytes;
    input.GetDimensions(bytes);
    output.Store4(0, input.Load4(0));
    output.Store(16, bytes);
    output.Store(20, input.Load(28));
    output.Store(24, 0xffffffff);
    DeviceMemoryBarrier();
    uint previous;
    output.InterlockedOr(0, 0x80000000, previous);
}
"#, "main", "cs_6_6")?;
        // SAFETY: the open list and its resources belong to the same device.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &shader)?;
            let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
                ..Default::default()
            })?;
            list.list.SetDescriptorHeaps(&[Some(native.heap.clone())]);
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pso);
            list.list.SetComputeRoot32BitConstants(0, 2, [index, output_index].as_ptr().cast(), 0);
            list.list.Dispatch(1, 1, 1);
            list.keep(&root);
            list.keep(&pso);
        }
        list.close();
        host.execute(&[&list]);
        // SAFETY: the synchronous submission published the UAV and the test owns the full page.
        let actual = unsafe { std::slice::from_raw_parts(output.cast::<u32>(), 12) };
        assert_eq!(&actual[..4], &[0xadad_adad; 4]);
        assert_eq!(&actual[4..8], &[payload[0] | 0x8000_0000, payload[1], payload[2], payload[3]]);
        assert_eq!(actual[8], 16);
        assert_eq!(actual[9], 0);
        assert_eq!(&actual[10..], &[0xadad_adad; 2]);
        let proof = snapshot.take_proof().context("completed selector checkpoint")?;
        assert_eq!(proof.observed(selector), Some(actual[9]));
        assert_eq!(proof.observed(RawSelectorInput { byte_offset: u32::MAX, ..selector }), Some(actual[8]));
        assert_eq!(host.log_messages(), None);
        eprintln!("{adapter}: Thin={}, typed UAV={typed}, raw twins={}, dimensions={}, Load(28)={}",
            crate::list::thin::on(), native.has_raw_twins(), actual[8], actual[9]);

        drop(list);
        if typed { native.release(native.id(), output_index, 1, true); }
        let release = object::slot::<extern "system" fn(object::This) -> u32>;
        for object in [owner, dev] {
            release(object, 0x10)(object);
        }
        // SAFETY: the list finished and no more guest code accesses this page.
        assert_ne!(unsafe { VirtualFree(data, 0, MEM_RELEASE) }, 0);
        // SAFETY: the output has been published and compared.
        assert_ne!(unsafe { VirtualFree(output, 0, MEM_RELEASE) }, 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires a Gen9 direct-heap null SRV fixture and a graphics adapter"]
    fn bindless_null_texture_slots_are_admitted_without_a_backing() -> anyhow::Result<()> {
        use super::*;
        use anyhow::{Context, ensure};
        use crate::{descriptor, object};
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;

        let path = std::env::var_os("XORCIST_NULL_SRV_FIXTURE").context("Gen9 null SRV fixture path")?;
        let bytes = std::fs::read(path)?;
        let shader = xorcist_shader::emit::translate(&bytes)?;
        let reads = xorcist_shader::emit::bindless::prove(&bytes, &shader).context("shader heap reads")?;
        ensure!(reads.len() == 9, "expected nine texture reads: {reads:?}");
        let host = crate::host::host().context("D3D12 host")?;
        let (adapter, _) = host.adapter_name().context("D3D12 adapter")?;
        eprintln!("Checking null texture admission on {adapter}");
        let null: This = std::ptr::null();
        struct GuestHeap(This);
        impl Drop for GuestHeap {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    object::slot::<extern "system" fn(This) -> u32>(self.0, 0x10)(self.0);
                }
            }
        }
        let mut owner = GuestHeap(null);
        let heap_desc = [0u32, 9, 1, 0, 0, 0, 0, 0];
        let iid = ID3D12DescriptorHeap::IID;
        let iid = object::guid(iid.data1, iid.data2, iid.data3, iid.data4);
        ensure!(descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut owner.0) == 0);
        let heap = descriptor::heap(owner.0);
        let shapes = [D3D12_SRV_DIMENSION_TEXTURE1D, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURE2DMS,
            D3D12_SRV_DIMENSION_TEXTURE3D, D3D12_SRV_DIMENSION_TEXTURECUBE, D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY, D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY, D3D12_SRV_DIMENSION_TEXTURECUBEARRAY];
        for (index, shape) in shapes.into_iter().enumerate() {
            let handle = heap.handle(index as u32).context("null view slot")?;
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                ViewDimension: shape, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, ..Default::default() };
            descriptor::create_srv(null, null, (&raw const view).cast(), handle);
        }
        let mut state = State::default();
        state.heaps = [owner.0 as usize, 0];
        let list = host.new_list()?;
        let mut sparse_reads = std::collections::BTreeSet::new();
        state.prepare_mapped_bindless_reads(&list, true, (&TablePlan::new(&[], &[]), &[]),
            (&[0; 8], &reads, &mut sparse_reads, false), (&mut Vec::new(), &mut Vec::new()))
            .context("explicit null textures were refused")?;
        ensure!(sparse_reads.is_empty());
        Ok(())
    }

    #[test]
    #[ignore = "requires a physical D3D12 adapter with typed buffer UAVs and tiled buffers"]
    fn bindless_typed_buffer_uav_slots_publish_ordered_physical_writes() -> anyhow::Result<()> {
        use super::*;
        use anyhow::{Context, ensure};
        use crate::{descriptor, gpu_va, object};
        use xorcist_shader::emit::bindless::TypedComponent;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;

        let host = crate::host::host().context("D3D12 host")?;
        let page = crate::pagebuf::TILE;
        let va = 0xac_8600_0000;
        let mut section = gpu_va::OrdinarySectionFixture::new(2);
        let alias = section.alias_address();
        let mut initial = [0xadu8; 64];
        initial[16..20].copy_from_slice(&10u32.to_le_bytes());
        initial[20..24].copy_from_slice(&4u32.to_le_bytes());
        section.write(0, &initial);
        section.write(page as usize, &initial);
        let ranges = [va, va + page].map(|at| gpu_va::reserve_gpu_uav_buffer(at, page).expect("writable reservation"));
        for region in &ranges {
            crate::queue::map_native_test_page(region.address(), section.address(0));
        }

        let null: This = std::ptr::null();
        let mut dev = null;
        crate::device::note_runtime_build(crate::device::NEWER_LAYOUT_BUILD);
        assert_eq!(crate::device::create(null.cast(), &crate::device::CHECKED_VERSION, &crate::device::IID, &mut dev), 0);
        let iid = |g: windows::core::GUID| object::guid(g.data1, g.data2, g.data3, g.data4);
        let resources = ranges.each_ref().map(|region| {
            let desc = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..gpu_va::buffer_desc(page) };
            let mut resource = null;
            assert_eq!(crate::resource::create_at_address(dev, region.address(), (&raw const desc).cast(), u32::MAX,
                null.cast(), &iid(ID3D12Resource::IID), &mut resource), 0);
            resource
        });
        let mut owner = null;
        let heap_desc = [0u32, 2, 1, 0, 0, 0, 0, 0];
        assert_eq!(descriptor::create_heap(dev, heap_desc.as_ptr().cast(), &iid(ID3D12DescriptorHeap::IID), &mut owner), 0);
        let heap = descriptor::heap(owner);
        let native_heap = heap.host().context("native view heap")?;
        let retained_slot = native_heap.dynamic(1).context("space for retained slot")?;
        let desc = |first, count| D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT, ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV { FirstElement: first, NumElements: count, ..Default::default() },
            },
        };
        let handles = [heap.handle(0).context("slot 0")?, heap.handle(1).context("slot 1")?];
        let write_view = |slot: usize, first, count| {
            let view = desc(first, count);
            descriptor::create_uav(dev, resources[slot], null, (&raw const view).cast(), handles[slot]);
        };
        let kind = HeapReadKind::TypedUav { component: TypedComponent::Unsigned, components: 1 };
        write_view(0, page / 4 - 1, 2);
        let out_of_bounds = descriptor::view(handles[0]).context("out-of-bounds guest record")?;
        assert!(!matches_heap_uav(native_heap, &out_of_bounds, kind));
        write_view(0, 4, 2);
        write_view(1, 4, 2);
        let view = descriptor::view(handles[1]).context("retained guest view")?;
        let (_, _, native_desc) = descriptor::host::bounded_typed_buffer_uav(&view).context("retained typed bounds")?;
        ensure!(native_heap.typed_buffer_uav_at(retained_slot, &view, ranges[1].buffer().context("retained backing")?, 16, native_desc));

        let shader = crate::hlsl::dxc_compile_for("bindless typed UAV", r#"
cbuffer Indices : register(b0) { uint slot; };
[RootSignature("RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=1,b0)")]
[numthreads(1,1,1)]
void main() {
    RWBuffer<uint> buffer = ResourceDescriptorHeap[slot];
    uint payload = buffer[1];
    uint prior;
    InterlockedAdd(buffer[0], 7, prior);
    buffer[1] = payload + prior;
}
"#, "main", "cs_6_6")?;
        // SAFETY: both objects are created for this device from the same
        // compiled shader and its serialized root signature.
        let (root, pso) = unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &shader)?;
            let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
                ..Default::default()
            })?;
            (root, pso)
        };
        let mut tables = TablePlan::new(&[], &[]);
        tables.add_bindless(0, 0, kind);
        let mut state = State::default();
        state.compute.push(Root::Table(handles[1]));
        let made = [(0, retained_slot * 32)];
        let record = |index| -> anyhow::Result<HostList> {
            let binding = state.bindless_slot(heap, native_heap, (&tables, &made), index, false, true)
                .context("resolve heap index")?;
            assert_eq!(binding.2, index == 0);
            let uav = heap_buffer_uav(heap, native_heap, (binding.0, binding.1, binding.2), &binding.3, kind)
                .context("admit typed UAV")?;
            let list = host.new_list()?;
            ensure!(uav.check(&list));
            uav.prepare(&list);
            // SAFETY: the open list, descriptor heap, and pipeline all
            // belong to the same device and live through these submissions.
            unsafe {
                list.list.SetDescriptorHeaps(&[Some(native_heap.heap.clone())]);
                list.list.SetComputeRootSignature(&root);
                list.list.SetPipelineState(&pso);
                list.list.SetComputeRoot32BitConstant(0, index, 0);
                list.list.Dispatch(1, 1, 1);
            }
            list.close();
            Ok(list)
        };
        let ordinary = record(0)?;
        let retained = record(retained_slot)?;
        let verify = |page_offset: u64, counter: u32, payload: u32| {
            let mut expected = initial;
            expected[16..20].copy_from_slice(&counter.to_le_bytes());
            expected[20..24].copy_from_slice(&payload.to_le_bytes());
            // SAFETY: the synchronous submission has published the bytes,
            // and the fixture retains the CPU alias for both pages.
            let actual = unsafe { std::slice::from_raw_parts((alias + page_offset) as *const u8, expected.len()) };
            assert_eq!(actual, expected);
        };
        host.execute(&[&ordinary]);
        verify(0, 17, 14);
        host.execute(&[&retained]);
        verify(0, 24, 31);
        crate::queue::map_native_test_page(va + page, section.address(page as usize));
        host.execute(&[&retained]);
        verify(0, 24, 31);
        verify(page, 17, 14);

        drop((ordinary, retained));
        native_heap.release(native_heap.id(), retained_slot, 1, true);
        let release = object::slot::<extern "system" fn(object::This) -> u32>;
        for object in [owner, resources[0], resources[1], dev] {
            release(object, 0x10)(object);
        }
        Ok(())
    }

    use super::{GoneSharedRun, SharedTables, staging_budget_per_frame};

    #[test]
    fn table_plan_keeps_slots_used_only_through_root_indexing() {
        let indexed = super::RootIndexedView { table_slot: 2, constant_slot: 3, constant_dword: 0, byte_offset: 64, shift: 5 };
        let plan = super::TablePlan::new(&[], &[indexed]);
        assert!(plan.direct.is_empty());
        assert_eq!(plan.groups[0].slot, 2);
        assert_eq!(plan.groups[0].indexed, [indexed]);
    }

    #[test]
    fn retained_placed_buffer_uses_the_view_span_inside_the_declared_width() {
        let mut resource = [0; 14];
        resource[0] = 1;
        resource[4] = 608;
        let mut desc = [0; 16];
        desc[1] = 1;
        desc[4] = 1;
        desc[6] = 1;
        desc[7] = 304;
        desc[10] = 0x10000;
        let view = super::View::Placed(false, resource, desc);
        assert_eq!(super::bounded_placed_buffer(&view, &resource), Some((0x10130, 304)));
        desc[6] = 2;
        assert_eq!(super::bounded_placed_buffer(&super::View::Placed(false, resource, desc), &resource), None);
    }

    #[test]
    fn zero_indirect_resets_only_the_signature_compute_arguments() {
        use super::{Root, State};
        use crate::signature::{Constants, View};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_ROOT_PARAMETER_TYPE_CBV, D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_UAV,
        };

        let mut state = State::default();
        state.set_constants(false, 0, &[19, 21, 22], 0);
        state.set_constants(true, 0, &[5, 6, 7], 0);
        for slot in 1..=4 {
            state.set_view(false, slot, 256 * u64::from(slot));
            state.set_view(true, slot, 512 * u64::from(slot));
        }
        let views = [
            View { param: 1, kind: D3D12_ROOT_PARAMETER_TYPE_CBV },
            View { param: 2, kind: D3D12_ROOT_PARAMETER_TYPE_SRV },
            View { param: 3, kind: D3D12_ROOT_PARAMETER_TYPE_UAV },
        ];

        state.reset_indirect_arguments(&[Constants { param: 0, offset: 1, words: 1 }], &views);

        assert_eq!(state.graphics, [Root::Constants(vec![19, 21, 22]), Root::View(256), Root::View(512),
            Root::View(768), Root::View(1024)]);
        assert_eq!(state.compute, [Root::Constants(vec![5, 0, 7]), Root::View(0), Root::View(0),
            Root::View(0), Root::View(2048)]);
    }

    #[test]
    fn packet_depth_access_tracks_both_faces_and_write_masks() {
        use windows::Win32::Graphics::Direct3D12::*;
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP, StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP, StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        let mut state = D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: true.into(), DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
            StencilEnable: true.into(), StencilWriteMask: 0xff, FrontFace: keep, BackFace: keep,
            ..Default::default()
        };
        assert_eq!(super::depth_access(&state), (3, 1));
        state.BackFace.StencilDepthFailOp = D3D12_STENCIL_OP_REPLACE;
        assert_eq!(super::depth_access(&state), (3, 3));
        state.StencilWriteMask = 0;
        state.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        assert_eq!(super::depth_access(&state), (3, 0));
        state.StencilWriteMask = 1;
        state.BackFace = keep;
        state.FrontFace.StencilPassOp = D3D12_STENCIL_OP_ZERO;
        state.DepthEnable = false.into();
        assert_eq!(super::depth_access(&state), (2, 2));
        state.StencilEnable = false.into();
        assert_eq!(super::depth_access(&state), (0, 0));
    }

    #[test]
    fn guest_root_signature_identity_controls_each_pipelines_root_arguments() {
        use super::{Root, State};
        use crate::object::{S_OK, This, slot};
        use windows::Win32::Graphics::Direct3D12::*;

        let range = D3D12_DESCRIPTOR_RANGE { NumDescriptors: 1, RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV, ..Default::default() };
        let parameters = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &range },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS { Num32BitValues: 1, ..Default::default() },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: parameters.len() as u32, pParameters: parameters.as_ptr(), ..Default::default()
        };
        let mut blob = None;
        // SAFETY: the description and both its referenced arrays live throughout serialization.
        unsafe { D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1_0, &mut blob, None) }.unwrap();
        let blob = blob.unwrap();
        let null = std::ptr::null();
        let make = || {
            let mut out: This = null;
            // SAFETY: this live blob owns the input bytes copied by `create`.
            let (data, size) = unsafe { (blob.GetBufferPointer().cast(), blob.GetBufferSize()) };
            assert_eq!(crate::root::create(null, 0, data, size, &crate::root::ROOT_SIGNATURE_IIDS[0], &mut out), S_OK);
            out
        };
        let (first, second) = (make(), make());
        assert_ne!(first, second);
        assert_eq!(crate::root::indirect_root(first, &[], &[]), crate::root::indirect_root(second, &[], &[]));
        {
            // Equal serialised roots do not permit borrowing the other object's bindings.
            let contract = |root, heaps, planes| super::PacketPipeline::Graphics {
                root: crate::root::Reference::new(root).unwrap(), heaps, mesh: true, depth_state: 0, planes,
            };
            let key = contract(first, [3, 4], (3, 1));
            assert!(key == contract(first, [3, 4], (3, 1)));
            assert!(key != contract(second, [3, 4], (3, 1)));
            assert!(key != contract(first, [3, 5], (3, 1)));
            assert!(key != contract(first, [3, 4], (3, 3)));
        }
        let release = slot::<extern "system" fn(This) -> u32>(first, 0x10);
        let mut state = State::default();
        state.set_root_signature(false, first);
        state.set_root_signature(true, first);
        state.set_table(false, 0, 0x1000);
        state.set_constants(false, 1, &[7], 0);
        state.set_table(true, 0, 0x2000);
        state.set_constants(true, 1, &[9], 0);

        let rebinds = state.rebinds();
        state.set_root_signature(false, first);
        assert_eq!(state.graphics, [Root::Table(0x1000), Root::Constants(vec![7])]);
        assert_eq!(state.rebinds(), rebinds);

        state.set_root_signature(false, second);
        assert!(state.graphics.is_empty());
        assert_eq!(state.compute, [Root::Table(0x2000), Root::Constants(vec![9])]);
        state.set_table(false, 0, 0x3000);
        state.set_root_signature(true, second);
        assert!(state.compute.is_empty());
        assert_eq!(state.graphics, [Root::Table(0x3000)]);
        assert_eq!(release(first), 0);

        state.clear_state(null);
        assert!(state.graphics.is_empty() && state.compute.is_empty());
        assert_eq!(crate::object::add_ref(second), 2);
        assert_eq!(release(second), 1);
        state.set_root_signature(false, second);
        state.set_root_signature(true, second);
        state.set_table(false, 0, 0x4000);
        state.set_table(true, 0, 0x5000);
        state.reset(null);
        assert!(state.graphics.is_empty() && state.compute.is_empty());
        assert_eq!(release(second), 0);
    }

    #[test]
    fn shared_tables_go_back_with_the_last_list() {
        let mut shared = SharedTables::default();
        let (a, b) = ((1, (0x1000, 4, 9)), (1, (0x2000, 4, 9)));
        assert_eq!(shared.found(5, a, 7), None);
        shared.added(5, a, 7, 100, 4);
        // Same records at another table, another title heap or another host
        // heap: not the same table.
        assert_eq!(shared.found(5, b, 7), None);
        assert_eq!(shared.found(5, (2, a.1), 7), None);
        assert_eq!(shared.found(5, a, 8), None);
        assert_eq!(shared.found(5, a, 7), Some(100));
        assert_eq!(shared.found(5, a, 7), Some(100));
        assert_eq!(shared.dropped(1, 7, 100, false, false), None);
        assert_eq!(shared.dropped(1, 7, 100, false, false), None);
        // The next frame makes its own; the last list still using the old
        // run gives it back.
        assert_eq!(shared.found(6, a, 7), None);
        assert_eq!(shared.dropped(1, 7, 100, false, false), Some((4, false)));
        assert_eq!(shared.dropped(1, 7, 100, false, false), None);
        // Two lists that made the same table at once: each run goes back
        // with its own list, and the one found later is the last made.
        shared.added(6, a, 7, 200, 4);
        shared.added(6, a, 7, 300, 4);
        assert_eq!(shared.found(6, a, 7), Some(300));
        assert_eq!(shared.dropped(1, 7, 200, false, false), Some((4, false)));
        assert_eq!(shared.found(6, a, 7), Some(300));
        assert_eq!(shared.dropped(1, 7, 300, false, false), None);
        assert_eq!(shared.dropped(1, 7, 300, false, false), None);
        assert_eq!(shared.dropped(1, 7, 300, false, false), Some((4, false)));
        assert_eq!(shared.found(6, a, 7), None);
        assert!(shared.gone.is_empty());
    }

    #[test]
    fn same_records_at_another_table_are_found_until_their_run_goes() {
        let mut shared = SharedTables::default();
        let (a, b) = ((1, (0x1000, 4, 9)), (1, (0x2000, 4, 9)));
        assert_eq!(shared.found_same(5, 1, 7, 4, 9), None);
        shared.added(5, a, 7, 100, 4);
        // Another table of the same records, not another heap, host heap,
        // count or contents.
        assert_eq!(shared.found(5, b, 7), None);
        assert_eq!(shared.found_same(5, 1, 7, 4, 9), Some(100));
        assert_eq!(shared.found_same(5, 2, 7, 4, 9), None);
        assert_eq!(shared.found_same(5, 1, 8, 4, 9), None);
        assert_eq!(shared.found_same(5, 1, 7, 8, 9), None);
        assert_eq!(shared.found_same(5, 1, 7, 4, 7), None);
        // Parked, it is used again; once it goes back, it is not found.
        assert_eq!(shared.dropped(1, 7, 100, true, false), None);
        assert_eq!(shared.dropped(1, 7, 100, true, false), None);
        assert_eq!(shared.parked, 1);
        assert_eq!(shared.found_same(5, 1, 7, 4, 9), Some(100));
        assert_eq!(shared.parked, 0);
        assert_eq!(shared.dropped(1, 7, 100, false, false), Some((4, false)));
        assert_eq!(shared.found_same(5, 1, 7, 4, 9), None);
        // The last made of the same records is the one found; a parked
        // run unparked for room is not.
        shared.added(5, a, 7, 200, 4);
        shared.added(5, b, 7, 300, 4);
        assert_eq!(shared.found_same(5, 1, 7, 4, 9), Some(300));
        assert_eq!(shared.dropped(1, 7, 300, true, false), None);
        assert_eq!(shared.dropped(1, 7, 300, true, false), None);
        assert!(shared.unparked(Some((1, 7))));
        assert_eq!(shared.found_same(5, 1, 7, 4, 9), None);
        // Nor one of a frame gone by.
        assert_eq!(shared.found_same(6, 1, 7, 4, 9), None);
        assert_eq!(shared.dropped(1, 7, 200, true, false), Some((4, false)));
    }

    #[test]
    fn selector_checkpoint_admission_is_independent_of_console_profile() {
        let before = crate::console::current();
        let direct = !crate::list::thin::on();
        crate::console::set(crate::console::Console::SeriesS);
        let series_s = super::State::checkpoint_draw();
        crate::console::set(crate::console::Console::SeriesX);
        let series_x = super::State::checkpoint_draw();
        crate::console::set(before);
        assert_eq!(series_s, series_x);
        assert_eq!(series_x, direct || crate::queue::cuts());
    }

    #[test]
    #[ignore = "requires native D3D12 descriptor heaps"]
    fn guarded_sparse_table_keeps_incompatible_views_out_of_texture_rows() -> anyhow::Result<()> {
        use super::*;
        use anyhow::{Context, ensure};
        use crate::{descriptor, object, resource};
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R16_UNORM,
            DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, DXGI_SAMPLE_DESC};
        let host = crate::host::host().context("native Direct adapter")?;
        let null = std::ptr::null();
        let (guest, handle) = descriptor::test_view_heap(13);
        let heap = descriptor::heap(guest);
        descriptor::create_uav(null, null, null, &[42, 8, 0, 0, 0, 0, 0, 0, 0, 0], handle);
        let srv = heap.handle(1).context("second descriptor")?;
        descriptor::create_srv(null, null, &[28, 4, 5768, 0, 0, 1, 0, 0, 0, 0], srv);
        let placed = heap.handle(2).context("placed buffer descriptor")?;
        let buffer = [1, 0, 0, 0, 2044, 0, 1, 65537, 0, 1, 0, 1, 0, 0];
        let placed_srv = [0, 1, 5768, 0, 0, 0, 1, 2044, 0, 0, 0x10000, 0, 0, 0, 0, 0];
        descriptor::create_placed_srv(null, &buffer, &placed_srv, placed);
        let empty = heap.handle(3).context("canonical empty descriptor")?;
        descriptor::create_srv(null, null, &[42, 1, 5768, 0, 0, 0, 0, 0, 0, 0], empty);
        let volume = heap.handle(4).context("placed volume descriptor")?;
        let texture3d = [4, 0, 0, 0, 17, 0, 17, 65553, 10, 1, 0, 261, 3145728, 0];
        let view3d = [10, 8, 5768, 0, 0, 1, 0, 0, 0, 0, 0x20000, 0, 0, 0, 0, 3];
        descriptor::create_placed_srv(null, &texture3d, &view3d, volume);
        let untagged = heap.handle(6).context("untagged descriptor slot")?;
        // SAFETY: this test owns the heap and writes exactly one record.
        unsafe { (untagged as *mut [u32; 3]).write_unaligned([131081, 0, 0]) };
        let tile = crate::pagebuf::TILE as u32;
        let uint_page = 1 + 3_686_400u32.div_ceil(tile);
        let section = crate::gpu_va::OrdinarySectionFixture::new(uint_page + 1);
        let formats = [(7, 61, 32, 256, 8192), (8, 41, 1280, 720, 3_686_400)];
        let mut expected = Vec::new();
        for (slot, format, width, height, bytes) in formats {
            let address = section.address((slot as usize - 7) * tile as usize);
            let colour = heap.handle(slot).context("ordered colour descriptor")?;
            let colour_desc = [3, 0, 4096, 0, width, 0, height, 65537, format, 1, 0, 258, 0x300004, 0];
            let colour_view = [format, 4, 5768, 0, 0, 1, 0, 0, 0, 0, address as u32, (address >> 32) as u32, 0, 0, 0, 0];
            descriptor::create_placed_srv(null, &colour_desc, &colour_view, colour);
            expected.push((address, bytes));
        }
        let uint_address = section.address(uint_page as usize * tile as usize);
        let uint = heap.handle(5).context("UINT Texture2D descriptor")?;
        let uint_desc = [3, 0, 4096, 0, 32, 0, 256, 65537, 42, 1, 0, 258, 0x300004, 0];
        let uint_view = [42, 4, 5768, 0, 0, 1, 0, 0, 0, 0,
            uint_address as u32, (uint_address >> 32) as u32, 0, 0, 0, 0];
        descriptor::create_placed_srv(null, &uint_desc, &uint_view, uint);
        let constant = heap.handle(9).context("constant buffer descriptor")?;
        let address = section.address(0);
        descriptor::create_cbv(null, &[address as u32, (address >> 32) as u32, 256, 0], constant);
        let depth_handle = heap.handle(10).context("depth attachment SRV")?;
        let properties = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let depth_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 32, Height: 32,
            DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R32G8X24_TYPELESS,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, ..Default::default()
        };
        let guid = ID3D12Resource::IID;
        let iid = object::guid(guid.data1, guid.data2, guid.data3, guid.data4);
        let mut depth = null;
        ensure!(resource::create_committed(null, (&raw const properties).cast(), 0, (&raw const depth_desc).cast(),
            DEPTH_WRITE, null.cast(), &iid, &mut depth) == 0, "depth attachment resource");
        let depth_view = [DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS.0 as u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0];
        descriptor::create_srv(null, depth, &depth_view, depth_handle);
        let depth_array_handle = heap.handle(11).context("first depth array slice SRV")?;
        let array_bytes = 393_216;
        let memory = vec![0u8; (array_bytes + crate::pagebuf::TILE) as usize];
        let address = (memory.as_ptr() as u64).next_multiple_of(crate::pagebuf::TILE);
        let depth_array_desc = D3D12_RESOURCE_DESC {
            Width: 256, Height: 256, DepthOrArraySize: 3, Format: DXGI_FORMAT_R16_TYPELESS,
            Flags: D3D12_RESOURCE_FLAGS(0x8030_0006u32 as i32), ..depth_desc
        };
        let mut depth_array = null;
        ensure!(resource::create_at_address(null, address, (&raw const depth_array_desc).cast(), 0, null.cast(),
            &iid, &mut depth_array) == 0, "placed depth array");
        let depth_array_view = [DXGI_FORMAT_R16_UNORM.0 as u32, 5, 5768, 0, 0, 1, 0, 1, 0, 0];
        descriptor::create_srv(null, depth_array, &depth_array_view, depth_array_handle);
        let later_depth_slice = heap.handle(12).context("later depth array slice SRV")?;
        let mut later_depth_view = depth_array_view;
        later_depth_view[6] = 1;
        descriptor::create_srv(null, depth_array, &later_depth_view, later_depth_slice);
        expected.push((address, array_bytes));
        let mut state = State::default();
        state.heaps[0] = guest as usize;
        state.depth = depth as usize;
        state.depth_state = DEPTH_WRITE;
        let reads = (0..13).map(|index| (index, 2)).collect();
        let unchecked = host.new_list()?;
        let uint_as_float = std::collections::BTreeSet::from([(5, 2)]);
        assert!(state.sparse_texture_table(&unchecked, &uint_as_float, &mut Vec::new(), (false, false), None).is_none());
        let depth_overlap = std::collections::BTreeSet::from([(10, 2)]);
        assert!(state.sparse_texture_table(&unchecked, &depth_overlap, &mut Vec::new(), (false, false), None).is_none());
        let unrepresentable = std::collections::BTreeSet::from([(12, 2)]);
        assert!(state.sparse_texture_table(&unchecked, &unrepresentable, &mut Vec::new(), (false, false), None).is_none());
        let list = host.new_list()?;
        let mut ordered = Vec::new();
        state.sparse_texture_table(&list, &reads, &mut ordered, (true, false), None)
            .context("guarded table with a Texture2D and incompatible candidates")?;
        assert_eq!(list.native_descriptor_count(), 13);
        assert_eq!(ordered, expected);
        list.close();
        host.execute(&[&list]);
        assert!(matches!(descriptor::view(handle), Some(View::Unordered(..))));
        assert!(matches!(descriptor::view(placed), Some(View::Placed(false, _, _))));
        assert!(matches!(descriptor::view(constant), Some(View::Constant(..))));
        ensure!(host.log_messages().is_none(), "D3D12 rejected the guarded sparse table");
        descriptor::test_release_heap(guest);
        resource::resource_release(depth_array);
        resource::resource_release(depth);
        Ok(())
    }

    #[test]
    #[ignore = "requires native D3D12 with Shader Model 6.6 and the debug layer"]
    fn sparse_display_srv_reads_the_original_rtv_backing() -> anyhow::Result<()> {
        sparse_colour_target_reads_original_texture(ColourTarget::DisplayDcc)
    }

    #[test]
    #[ignore = "requires native D3D12 with Shader Model 6.6 and the debug layer"]
    fn sparse_display_srv_reads_the_original_rtv_without_compression() -> anyhow::Result<()> {
        sparse_colour_target_reads_original_texture(ColourTarget::DisplayWithoutCompression)
    }

    #[test]
    #[ignore = "requires native D3D12 with Shader Model 6.6 and the debug layer"]
    fn sparse_placed_r8_srv_reads_the_original_rtv_mip() -> anyhow::Result<()> {
        sparse_colour_target_reads_original_texture(ColourTarget::PlacedR8)
    }

    #[test]
    #[ignore = "requires native D3D12 with Shader Model 6.6 and the debug layer"]
    fn sparse_placed_a8_srv_reads_the_original_rtv_alpha() -> anyhow::Result<()> {
        sparse_colour_target_reads_original_texture(ColourTarget::PlacedA8)
    }

    #[test]
    #[ignore = "requires native D3D12 with Shader Model 6.6 and the debug layer"]
    fn sparse_placed_bgra_srv_reads_the_original_rtv() -> anyhow::Result<()> {
        sparse_colour_target_reads_original_texture(ColourTarget::PlacedBgra)
    }

    #[test]
    #[ignore = "requires native D3D12 with Shader Model 6.6 and the debug layer"]
    fn sparse_placed_fp16_srv_reads_the_original_rtv_and_rtv_uav_mip() -> anyhow::Result<()> {
        sparse_colour_target_reads_original_texture(ColourTarget::PlacedFp16)?;
        sparse_colour_target_reads_original_texture(ColourTarget::PlacedMippedFp16)
    }

    #[test]
    #[ignore = "requires native D3D12 with typed UAV stores, Shader Model 6.6 and the debug layer"]
    fn sparse_placed_r11g11b10_srv_reads_a_written_uav_mip() -> anyhow::Result<()> {
        sparse_colour_target_reads_original_texture(ColourTarget::PlacedR11)
    }

    enum ColourTarget { DisplayDcc, DisplayWithoutCompression, PlacedR8, PlacedA8, PlacedBgra, PlacedR11, PlacedFp16, PlacedMippedFp16 }

    fn sparse_colour_target_reads_original_texture(target: ColourTarget) -> anyhow::Result<()> {
        use super::*;
        use anyhow::{Context, ensure};
        use crate::{descriptor, object, resource};
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC,
        };

        let host = crate::host::host().context("native Direct adapter")?;
        let (adapter, _) = host.adapter_name().context("adapter name")?;
        let null = std::ptr::null();
        let (guest, handle) = descriptor::test_view_heap(1);
        let heap = descriptor::heap(guest);
        let native_heap = heap.host().context("shader-visible heap")?;
        let uav_only = matches!(target, ColourTarget::PlacedR11);
        let placed = !matches!(target, ColourTarget::DisplayDcc | ColourTarget::DisplayWithoutCompression);
        let (width, height, format, mips, mip, flags, bytes, texel) = match target {
            ColourTarget::DisplayDcc =>
                (3840, 2160, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 0, 0x00c0_0005, 33_619_968, [1.0, 0.0, 1.0, 1.0]),
            ColourTarget::DisplayWithoutCompression =>
                (1920, 1080, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 0, 0x0030_0005, 8_847_360, [1.0, 0.0, 1.0, 1.0]),
            ColourTarget::PlacedR8 =>
                (4096, 4096, DXGI_FORMAT_R8_UNORM, 4, 3, 0x0030_0005, 22_282_240, [1.0, 0.0, 0.0, 1.0]),
            ColourTarget::PlacedA8 =>
                (3840, 2160, DXGI_FORMAT_A8_UNORM, 1, 0, 0x0030_0001, 8_847_360, [0.0, 0.0, 0.0, 85.0 / 255.0]),
            ColourTarget::PlacedBgra =>
                (2048, 2048, DXGI_FORMAT_B8G8R8A8_UNORM, 1, 0, 0x0030_0001, 16_777_216, [1.0, 0.0, 0.0, 1.0]),
            ColourTarget::PlacedR11 =>
                (640, 360, DXGI_FORMAT_R11G11B10_FLOAT, 5, 4, 0x0030_0004, 1_237_760, [1.0, 0.0, 0.0, 1.0]),
            ColourTarget::PlacedFp16 =>
                (256, 256, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, 0, 0x0030_0001, 524_288, [0.25, 0.5, 0.75, 1.0]),
            ColourTarget::PlacedMippedFp16 =>
                (300, 200, DXGI_FORMAT_R16G16B16A16_FLOAT, 3, 2, 0x0030_0005, 1_114_112, [0.25, 0.5, 0.75, 1.0]),
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: width, Height: height,
            DepthOrArraySize: 1, MipLevels: mips, Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT(if uav_only { 0x102 } else { 0 }),
            Flags: D3D12_RESOURCE_FLAGS(flags), ..Default::default()
        };
        let properties = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let guid = ID3D12Resource::IID;
        let iid = object::guid(guid.data1, guid.data2, guid.data3, guid.data4);
        let mut target = null;
        let memory = placed.then(|| vec![0u8; (bytes + crate::pagebuf::TILE) as usize]);
        let created = if let Some(memory) = &memory {
            let address = (memory.as_ptr() as u64).next_multiple_of(crate::pagebuf::TILE);
            resource::create_at_address(null, address, (&raw const desc).cast(), 0, null.cast(), &iid, &mut target)
        } else {
            resource::create_committed(null, (&raw const properties).cast(), 8, (&raw const desc).cast(),
                0, null.cast(), &iid, &mut target)
        };
        ensure!(created == 0, "Gen9 colour target resource");
        let backing = resource::host_copy(target).context("original native colour target")?;
        let srv = [format.0 as u32, 4, 5768, 0, mip, 1, 0, 0, 0, 0];
        let address = resource::gpu_address(target);
        assert_eq!(resource::sparse_colour_target_srv_extent(target, &srv, &backing), Some((address, bytes)));
        let mut outside_mips = srv;
        outside_mips[4] = u32::from(mips);
        assert_eq!(resource::sparse_colour_target_srv_extent(target, &outside_mips, &backing), None);
        let mut wrong_view = srv;
        wrong_view[0] = 42;
        assert_eq!(resource::sparse_colour_target_srv_extent(target, &wrong_view, &backing), None);
        descriptor::create_srv(null, target, &srv, handle);

        if uav_only {
            write_sparse_test_uav(host, target, &backing, format, mip)?;
        } else {
            let producer = host.new_list()?;
            let rtv_heap: ID3D12DescriptorHeap;
            crate::list::ensure_state(&producer, target, D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32);
            let clear = if format == DXGI_FORMAT_A8_UNORM { [0.0, 1.0, 0.0, texel[3]] } else { texel };
            // SAFETY: the original backing is an RTV resource and both it and
            // the descriptor heap are retained through completion of this list.
            unsafe {
                rtv_heap = host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default()
                })?;
                let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
                let view = D3D12_RENDER_TARGET_VIEW_DESC {
                    Format: format, ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_RTV { MipSlice: mip, PlaneSlice: 0 },
                    },
                };
                host.device.CreateRenderTargetView(&backing.texture, Some(&view), rtv);
                producer.list.ClearRenderTargetView(rtv, &clear, None);
            }
            producer.changed_something();
            producer.close();
            host.execute(&[&producer]);
        }

        let consumer = host.new_list()?;
        assert!(!view_disjoint_from_legacy_texture(&consumer, &View::Unordered(target as usize, 0, None),
            address, bytes));
        let mut state = State::default();
        state.heaps[0] = guest as usize;
        state.targets.push(target as usize);
        let mut ordered = Vec::new();
        let reads = [(0, 2)].into_iter().collect();
        let overlap = host.new_list()?;
        assert!(state.sparse_texture_table(&overlap, &reads, &mut ordered, (false, false), None).is_none());
        state.sparse_texture_table(&overlap, &reads, &mut ordered, (true, false), None)
            .context("guarded table with an overlapping render target candidate")?;
        assert!(ordered.is_empty());
        assert_eq!(overlap.native_descriptor_count(), 1);
        state.targets.clear();
        let table = state.sparse_texture_table(&consumer, &reads, &mut ordered, (true, false), None)
            .context("guarded colour target SRV")?;
        assert_eq!(ordered, [(address, bytes)]);
        let shader = crate::hlsl::dxc_compile_for("sparse colour target SRV", r#"
ByteAddressBuffer table: register(t0);
RWByteAddressBuffer output: register(u0);
[RootSignature("RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), SRV(t0), UAV(u0)")]
[numthreads(1,1,1)]
void main() {
    Texture2D<float4> view = ResourceDescriptorHeap[table.Load(20)];
    uint width, height;
    view.GetDimensions(width, height);
    output.Store4(0, asuint(view.Load(int3(0, 0, 0))));
    output.Store4(16, asuint(view.Load(int3(width - 1, height - 1, 0))));
}
"#, "main", "cs_6_6")?;
        let output = host.uav_buffer_now(32).context("sample output")?;
        let readback = consumer.native_direct_read_back(32).context("sample readback")?;
        // SAFETY: pipeline, heap, output and readback use the same device.
        // The list retains the SRV lease and transitions the original texture.
        let (_root, _pso) = unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &shader)?;
            let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
                ..Default::default()
            })?;
            let barrier = crate::host::transition;
            consumer.list.ResourceBarrier(&[barrier(&output, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            consumer.list.SetDescriptorHeaps(&[Some(native_heap.heap.clone())]);
            consumer.list.SetComputeRootSignature(&root);
            consumer.list.SetPipelineState(&pso);
            consumer.list.SetComputeRootShaderResourceView(0, table);
            consumer.list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
            consumer.list.Dispatch(1, 1, 1);
            consumer.list.ResourceBarrier(&[barrier(&output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            consumer.list.CopyBufferRegion(readback.resource(), readback.offset(), &output, 0, 32);
            (root, pso)
        };
        consumer.close();
        host.execute(&[&consumer]);
        // SAFETY: the fence covers the two sampled float4 values.
        let actual = unsafe { std::slice::from_raw_parts(readback.data().cast::<f32>(), 8) };
        assert_eq!(&actual[..4], &texel);
        assert_eq!(&actual[4..], &texel);
        ensure!(host.log_messages().is_none(), "D3D12 rejected colour target sampling");
        drop(consumer);
        descriptor::test_release_heap(guest);
        resource::resource_release(target);
        eprintln!("{adapter} Thin={}: sampled two texels from mip {mip} of the original colour resource", crate::list::thin::on());
        Ok(())
    }

    fn write_sparse_test_uav(
        host: &crate::host::Host, target: crate::object::This, backing: &crate::resource::HostTexture,
        format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, mip: u32,
    ) -> anyhow::Result<()> {
        use super::*;
        let shader = crate::hlsl::dxc_compile_for("sparse colour UAV producer", r#"
RWTexture2D<float3> target : register(u0);
[RootSignature("DescriptorTable(UAV(u0))")]
[numthreads(1,1,1)]
void main() {
    uint width, height;
    target.GetDimensions(width, height);
    target[uint2(0, 0)] = float3(1, 0, 0);
    target[uint2(width - 1, height - 1)] = float3(1, 0, 0);
}
"#, "main", "cs_6_6")?;
        let list = host.new_list()?;
        crate::list::ensure_state(&list, target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32);
        // SAFETY: the original backing, descriptor heap and pipeline remain
        // live through execution. The UAV names the chosen mip of that backing.
        let (_heap, _root, _pso) = unsafe {
            let heap: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, ..Default::default()
            })?;
            let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_UAV { MipSlice: mip, PlaneSlice: 0 },
                },
            };
            host.device.CreateUnorderedAccessView(&backing.texture, None, Some(&view), heap.GetCPUDescriptorHandleForHeapStart());
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &shader)?;
            let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: shader.as_ptr().cast(), BytecodeLength: shader.len() },
                ..Default::default()
            })?;
            list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.list.SetPipelineState(&pso);
            list.list.SetComputeRootSignature(&root);
            list.list.SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
            list.list.Dispatch(1, 1, 1);
            (heap, root, pso)
        };
        list.changed_something();
        list.close();
        host.execute(&[&list]);
        Ok(())
    }

    #[test]
    #[ignore = "requires a physical Direct D3D12 adapter"]
    fn sparse_reservation_reclaims_parked_tables_and_preserves_live_runs() -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use crate::descriptor::{self, SparseSlots};
        crate::console::set(crate::console::Console::SeriesX);
        ensure!(!crate::list::thin::on());
        let host = crate::host::host().context("D3D12 host")?;
        ensure!(!host.adapter_name().context("adapter")?.1);
        let (guest, handle) = descriptor::test_view_heap(2);
        let heap = descriptor::heap(guest);
        let native = heap.host().context("descriptor heap")?;
        let capacity = native.free_dynamic();
        let live = native.dynamic_table(capacity - 1).context("live contiguous range")?;
        let parked = native.dynamic_table(1).context("parked table")?;
        let owner = std::ptr::from_ref(heap) as usize;
        let id = native.id();
        SharedTables::add((owner, (handle, 1, 0)), id, parked, 1);
        {
            let mut shared = super::SHARED_TABLES.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(shared.as_mut().context("shared tables")?.dropped(owner, id, parked, true, false), None);
        }
        assert_eq!(native.free_dynamic(), 0);
        let (lease, slot) = SparseSlots::reserve(heap, 1).context("reclaim the parked table for a sparse slot")?;
        assert_eq!(slot, parked);
        assert_eq!(native.free_dynamic(), 0);
        drop(lease);
        native.release(id, live, capacity - 1, true);
        assert_eq!(native.free_dynamic(), capacity);
        descriptor::test_release_heap(guest);
        Ok(())
    }

    #[test]
    fn parked_tables_wait_for_the_next_list_or_frame() {
        let mut shared = SharedTables::default();
        let (a, b) = ((1, (0x1000, 4, 9)), (1, (0x2000, 8, 9)));
        shared.added(5, a, 7, 100, 4);
        shared.added(5, b, 7, 200, 8);
        // The list that made them has run: they stay for a later list.
        assert_eq!(shared.dropped(1, 7, 100, true, true), None);
        assert_eq!(shared.dropped(1, 7, 200, true, true), None);
        assert_eq!(shared.parked, 2);
        assert_eq!(shared.found(5, a, 7), Some(100));
        assert_eq!(shared.parked, 1);
        assert_eq!(shared.found(5, a, 7), Some(100));
        assert_eq!(shared.dropped(1, 7, 100, true, true), None);
        assert_eq!(shared.dropped(1, 7, 100, true, true), None);
        // No room in another title heap or host heap leaves them; in theirs
        // they go.
        assert!(!shared.unparked(Some((2, 7))));
        assert!(!shared.unparked(Some((1, 8))));
        assert!(shared.unparked(Some((1, 7))));
        assert_eq!(shared.parked, 0);
        shared.gone.sort_unstable();
        assert_eq!(
            std::mem::take(&mut shared.gone),
            [
                GoneSharedRun { heap: 1, host_id: 7, first: 100, slots: 4, all_landed: true },
                GoneSharedRun { heap: 1, host_id: 7, first: 200, slots: 8, all_landed: true },
            ]
        );
        assert_eq!(shared.found(5, a, 7), None);
        // A run parked at the end of a frame goes back with the next.
        shared.added(5, a, 7, 300, 4);
        assert_eq!(shared.dropped(1, 7, 300, true, true), None);
        assert_eq!(shared.found(6, a, 7), None);
        assert_eq!(
            shared.gone,
            [GoneSharedRun { heap: 1, host_id: 7, first: 300, slots: 4, all_landed: true }]
        );
        assert_eq!(shared.parked, 0);
        // Of a frame gone by, nothing is parked.
        shared.gone.clear();
        shared.added(6, a, 7, 400, 4);
        assert_eq!(shared.found(7, b, 7), None);
        assert_eq!(shared.dropped(1, 7, 400, true, true), Some((4, true)));
        assert_eq!(shared.parked, 0);
    }

    #[test]
    fn a_dropped_recording_state_releases_slot_resources_without_the_bury_lag() {
        let Some(host) = crate::host::host() else { return };
        let (guest, _) = crate::descriptor::test_view_heap(2);
        let heap = crate::descriptor::heap(guest);
        if let Some(native) = heap.host() {
            let slot = native.dynamic(1).expect("dynamic slot");
            let (buffer, _) = host.upload_buffer_own(256).expect("buffer");
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let before = crate::host::references(&buffer);
            native.constant_at(slot, &buffer, gpu, 256);
            assert_eq!(crate::host::references(&buffer), before + 1);
            let mut state = super::State::default();
            state.test_keep_dynamic(guest as usize, native.id(), slot, 1);
            drop(state);
            assert_eq!(crate::host::references(&buffer), before, "the slot's resource waited in the retirement queue");
        }
        crate::descriptor::test_release_heap(guest);
    }

    #[test]
    fn released_probe_slots_drop_their_resources_without_the_bury_lag() {
        let Some(host) = crate::host::host() else { return };
        let (guest, _) = crate::descriptor::test_view_heap(2);
        let heap = crate::descriptor::heap(guest);
        if let Some(native) = heap.host() {
            let (probe, kept) = (native.dynamic(1).expect("probe slot"), native.dynamic(1).expect("kept slot"));
            let (a, _) = host.upload_buffer_own(256).expect("probe buffer");
            let (b, _) = host.upload_buffer_own(256).expect("kept buffer");
            // SAFETY: live buffers.
            let (a_gpu, b_gpu) = unsafe { (a.GetGPUVirtualAddress(), b.GetGPUVirtualAddress()) };
            let (a_refs, b_refs) = (crate::host::references(&a), crate::host::references(&b));
            native.constant_at(probe, &a, a_gpu, 256);
            native.constant_at(kept, &b, b_gpu, 256);
            let mut state = super::State::default();
            state.test_keep_dynamic(guest as usize, native.id(), probe, 1);
            state.test_keep_dynamic(guest as usize, native.id(), kept, 1);
            state.release_probe_slots(&[(guest as usize, native.id(), probe, 1)]);
            assert_eq!(crate::host::references(&a), a_refs, "the probe slot's resource waited in the retirement queue");
            assert_eq!(crate::host::references(&b), b_refs + 1, "a slot a draw binds must keep its resource");
            drop(state);
            assert_eq!(crate::host::references(&b), b_refs);
        }
        crate::descriptor::test_release_heap(guest);
    }

    #[test]
    fn shared_table_releases_are_fence_safe_only_when_every_user_landed() {
        let mut shared = SharedTables::default();
        let key = (1, (0x1000, 4, 9));

        shared.added(5, key, 7, 100, 4);
        assert_eq!(shared.found(5, key, 7), Some(100));
        assert_eq!(shared.dropped(1, 7, 100, true, true), None);
        assert_eq!(shared.dropped(1, 7, 100, true, false), None);
        assert_eq!(shared.found(6, key, 7), None);
        assert_eq!(
            std::mem::take(&mut shared.gone),
            [GoneSharedRun { heap: 1, host_id: 7, first: 100, slots: 4, all_landed: false }]
        );

        shared.added(6, key, 7, 200, 4);
        assert_eq!(shared.dropped(1, 7, 200, true, true), None);
        assert_eq!(shared.found(7, key, 7), None);
        assert_eq!(
            std::mem::take(&mut shared.gone),
            [GoneSharedRun { heap: 1, host_id: 7, first: 200, slots: 4, all_landed: true }]
        );
    }

    #[test]
    fn direct_mesh_grid_limits() {
        use super::direct_mesh_grid;
        assert_eq!(direct_mesh_grid([2047, 2049, 1]), Some(([2047, 2049, 1], 4_194_303)));
        assert_eq!(direct_mesh_grid([2048, 2048, 1]), None);
        assert_eq!(direct_mesh_grid([u32::MAX; 3]), None);
        assert_eq!(direct_mesh_grid([65_536, 1, 1]), Some(([65_535, 1, 1], 65_535)));
        assert_eq!(direct_mesh_grid([4, 0, 2]), Some(([4, 0, 2], 0)));
        assert_eq!(direct_mesh_grid([4, 3, 0]), Some(([4, 3, 0], 0)));
    }

    #[test]
    fn view_address_snapshot_resolves_each_descriptor_once() {
        use super::{RootType, USER_VIEW_ADDRESS, UserData, snapshot_view_addresses};
        let word = |index, slot, dword, kind| UserData { index, slot, dword, root: RootType::Other(kind) };
        let data = [
            word(0, 1, 4, USER_VIEW_ADDRESS + 1),
            word(1, 1, 8, USER_VIEW_ADDRESS),
            word(2, 1, 4, USER_VIEW_ADDRESS),
            word(3, 2, 4, USER_VIEW_ADDRESS + 1),
            word(4, 3, 4, USER_VIEW_ADDRESS + 4),
        ];
        let mut seen = Vec::new();
        let addresses = snapshot_view_addresses(&data, |slot, dword| {
            seen.push((slot, dword));
            (seen.len() as u64) << 32 | u64::from(dword)
        });
        assert_eq!(seen, [(1, 4), (1, 8), (2, 4)]);
        assert_eq!(&*addresses, &[(seen[0], 0x1_0000_0004), (seen[1], 0x2_0000_0008), (seen[2], 0x3_0000_0004)]);
    }

    #[test]
    fn a_frames_pass_runs_share_the_texspk_cap() {
        use super::pass_span_left;
        use std::time::Duration;
        let ms = Duration::from_millis;
        // The first run of a frame: the run's own time, or the cap if less.
        assert_eq!(pass_span_left(ms(16), 8, 0), ms(8));
        assert_eq!(pass_span_left(ms(4), 8, 0), ms(4));
        // Later runs: what the frame has left.
        assert_eq!(pass_span_left(ms(16), 8, 5_000_000), ms(3));
        // Spent: nothing (the run stops at its first slot).
        assert_eq!(pass_span_left(ms(16), 8, 9_000_000), Duration::ZERO);
    }

    #[test]
    fn texspk_cap_scales_with_vram_and_catchup() {
        use super::texspk_cap_ms;
        const GIB: u64 = 1 << 30;
        // 12 GiB baseline keeps 8 ms when calm and scales to 24 ms on catchup.
        assert_eq!(texspk_cap_ms(8, Some(12 * GIB), true, false, false), 8);
        assert_eq!(texspk_cap_ms(8, Some(12 * GIB), true, false, true), 24);
        // >12 GiB (e.g. 16 GiB RTX 5080) with room doubles calm cap to 16 ms, 24 ms on catchup.
        assert_eq!(texspk_cap_ms(8, Some(16 * GIB), true, false, false), 16);
        assert_eq!(texspk_cap_ms(8, Some(16 * GIB), true, false, true), 24);
        // Full card or host-RAM pressure never expands the cap.
        assert_eq!(texspk_cap_ms(8, Some(16 * GIB), false, false, true), 8);
        assert_eq!(texspk_cap_ms(8, Some(16 * GIB), true, true, true), 8);
        // Clamped at 1000 ms.
        assert_eq!(texspk_cap_ms(600, Some(16 * GIB), true, false, true), 1000);
    }

    #[test]
    fn staging_budget_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(staging_budget_per_frame(None), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(4 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(6 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(8 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(12 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(13 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(14 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(16 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(20 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(24 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(32 * GIB)), 384 * MIB);
    }

    /// The bake's decoration records: the range at byte 0x78 of its
    /// constants, only a plausible one.
    #[test]
    fn a_bakes_record_range_is_read_at_0x78() {
        use super::bake_record_range;
        let mut constants = vec![0u32; 0x80 / 4];
        assert_eq!(bake_record_range(&constants), None);
        constants[0x78 / 4] = 3;
        constants[0x7c / 4] = 7;
        assert_eq!(bake_record_range(&constants), Some((3, 7)));
        // Empty, reversed, implausibly long, or not there.
        constants[0x7c / 4] = 3;
        assert_eq!(bake_record_range(&constants), None);
        constants[0x7c / 4] = 2;
        assert_eq!(bake_record_range(&constants), None);
        constants[0x7c / 4] = 3 + 257;
        assert_eq!(bake_record_range(&constants), None);
        constants[0x7c / 4] = 3 + 256;
        assert_eq!(bake_record_range(&constants), Some((3, 259)));
        assert_eq!(bake_record_range(&constants[..0x78 / 4 + 1]), None);
    }

    /// Slot numbers among a bake's words: each once in the order they come,
    /// not 0, only those that hold a texture view, at most 1,024.
    #[test]
    fn bake_candidates_are_texture_slots_once() {
        use super::bake_candidates;
        let words = vec![12, 0, 9, 12, 0x3f80_0000, 5, 9, 7];
        assert_eq!(bake_candidates(words, |w| w < 1000 && w != 7), vec![12, 9, 5]);
        let many: Vec<u32> = (1..3000).rev().collect();
        let got = bake_candidates(many, |_| true);
        assert_eq!(got.len(), 1024);
        assert_eq!(got.first(), Some(&2999));
        assert!(bake_candidates(vec![0, 0], |_| true).is_empty());
    }

    /// `OMSetRenderTargets` records references to the bound render-target and
    /// depth-stencil host textures straight onto the command list. Even when no
    /// draw runs with them (dropped draws or later target switches) and the
    /// title releases the resources before submission, the list must keep both
    /// host textures alive until `reset` releases them cleanly.
    #[test]
    fn render_and_depth_targets_stay_alive_until_list_reset() {
        use super::State;
        use crate::object::{S_OK, This};
        use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
        use windows::core::Interface;

        type Release = extern "system" fn(This) -> u32;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let _ = host.log_messages();

        let null = std::ptr::null();
        let res_iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let make_target = |format: u32, flags: u32| -> This {
            let heap_props: [u32; 5] = [1, 0, 0, 0, 0];
            let desc: [u32; 14] = [
                3,
                0,
                0,
                0,
                16,
                0,
                16,
                1 | (1 << 16),
                format,
                1,
                0,
                0,
                flags,
                0,
            ];
            let mut out = null;
            assert_eq!(
                crate::resource::create_committed(
                    null,
                    heap_props.as_ptr().cast(),
                    0,
                    desc.as_ptr().cast(),
                    0,
                    null.cast(),
                    &res_iid,
                    &mut out,
                ),
                S_OK
            );
            out
        };
        let release = |o: This| crate::object::slot::<Release>(o, 0x10)(o);
        let com_refs = |r: &ID3D12Resource| -> u32 {
            // SAFETY: `r` is a live COM object; one reference is added and released.
            unsafe {
                let raw = r.as_raw();
                let unknown = &*(raw as *const *const windows::core::IUnknown_Vtbl);
                ((**unknown).AddRef)(raw);
                ((**unknown).Release)(raw)
            }
        };

        let mut rtv_slot = [0u64; 16];
        let mut dsv_slot = [0u64; 16];
        let rtv = rtv_slot.as_mut_ptr() as u64;
        let dsv = dsv_slot.as_mut_ptr() as u64;

        // Part 1: bind RTV + DSV, switch away, release both title resources
        // with no probe held, close, and submit — D3D12 debug layer flags a
        // deleted resource on `Close` if the command list did not retain them.
        let rt1 = make_target(28, 1); // DXGI_FORMAT_R8G8B8A8_UNORM, ALLOW_RENDER_TARGET
        let ds1 = make_target(40, 2); // DXGI_FORMAT_D32_FLOAT, ALLOW_DEPTH_STENCIL
        crate::descriptor::create_rtv(null, rt1, std::ptr::null(), rtv);
        crate::descriptor::create_dsv(null, ds1, std::ptr::null(), dsv);
        let list = host.new_list().unwrap();
        let mut state = State::default();
        state.set_targets(&list, &[rtv], dsv);
        state.set_targets(&list, &[], 0);
        assert_eq!(release(rt1), 0);
        assert_eq!(release(ds1), 0);
        list.close();
        assert_eq!(
            host.log_messages(),
            None,
            "releasing bound render/depth targets before submission must not trigger D3D12 errors"
        );
        host.execute(&[&list]);
        assert_eq!(
            host.log_messages(),
            None,
            "submitting a list whose bound render/depth targets were released must stay valid"
        );
        list.reset();

        // Part 2: verify exact COM reference retention on the list across
        // target switch + submission and clean release on `HostList::reset`.
        let rt2 = make_target(28, 1);
        let ds2 = make_target(40, 2);
        crate::descriptor::create_rtv(null, rt2, std::ptr::null(), rtv);
        crate::descriptor::create_dsv(null, ds2, std::ptr::null(), dsv);
        let probe_rt = crate::resource::host_resource(rt2).cloned().expect("host RT");
        let probe_ds = crate::resource::host_resource(ds2).cloned().expect("host DS");
        let rt_base = com_refs(&probe_rt);
        let ds_base = com_refs(&probe_ds);
        state.reset(null);
        state.set_targets(&list, &[rtv], dsv);
        state.set_targets(&list, &[], 0);
        assert_eq!(
            com_refs(&probe_rt),
            rt_base + 1,
            "command list must keep bound render target alive after switching targets"
        );
        assert_eq!(
            com_refs(&probe_ds),
            ds_base + 1,
            "command list must keep bound depth target alive after switching targets"
        );
        assert_eq!(release(rt2), 0);
        assert_eq!(release(ds2), 0);
        list.close();
        host.execute(&[&list]);
        assert_eq!(host.log_messages(), None);
        let rt_before_reset = com_refs(&probe_rt);
        let ds_before_reset = com_refs(&probe_ds);
        assert!(rt_before_reset > 1);
        assert!(ds_before_reset > 1);
        list.reset();
        assert_eq!(
            com_refs(&probe_rt),
            rt_before_reset - 1,
            "list reset must release its reference to the bound render target"
        );
        assert_eq!(
            com_refs(&probe_ds),
            ds_before_reset - 1,
            "list reset must release its reference to the bound depth target"
        );
        drop((probe_rt, probe_ds));
    }

    #[test]
    fn rectangle_vertex_bounds_widens_first_plus_count() {
        use super::{VertexView, rectangle_vertex_bounds};
        let view = VertexView {
            address: 0x1000_0000,
            size: 96,
            stride: 16,
        };
        assert_eq!(rectangle_vertex_bounds(view, 3, 1), Some((0x1000_0010, 48, 96)));
        assert_eq!(rectangle_vertex_bounds(view, 3, u32::MAX - 2), None);
        assert_eq!(rectangle_vertex_bounds(view, u32::MAX, 1), None);
        let wrap_addr = VertexView {
            address: u64::MAX - 16,
            ..view
        };
        assert_eq!(rectangle_vertex_bounds(wrap_addr, 3, 2), None);
        assert_eq!(rectangle_vertex_bounds(wrap_addr, 3, 0), None);
        let wide = VertexView {
            size: u32::MAX,
            stride: 0x4000_0000,
            ..view
        };
        assert_eq!(rectangle_vertex_bounds(wide, 3, 0), None);
    }

    #[cfg(windows)]
    fn test_title_list(kind: u32, pipeline: crate::object::This) -> (crate::object::This, crate::object::This) {
        use crate::object::{IUNKNOWN, S_OK};
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            crate::list::create_allocator(null, kind, &IUNKNOWN, &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            crate::list::create_list(null, 0, kind, allocator, pipeline, &IUNKNOWN, &mut list),
            S_OK
        );
        (list, allocator)
    }

    #[cfg(windows)]
    fn test_release(object: crate::object::This) {
        use crate::object::{This, slot};
        assert_eq!(slot::<extern "system" fn(This) -> u32>(object, 0x10)(object), 0);
    }

    /// A Wave32 compute shader that stores a literal to the buffer UAV at table slot 0.
    #[cfg(windows)]
    fn test_store_pipeline(value: u32) -> crate::object::This {
        use crate::object::{IUNKNOWN, S_OK, This};
        let code = [
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x7E00_02FF, value, // v_mov_b32 v0, literal
            0xE070_0000, 0x8002_0000, // buffer_store_dword v0, off, s[8:11], 0
            0xBF81_0000, // s_endpgm
        ];
        let packet = [0u32, 0, 0, 0x0001_0001, 0x0010_0001, 0, 5 << 1];
        let meta = [
            0x403, 36, code.len() as u32, 0, 0, 0x0001_0440,
            // Resource record: a 4-dword UAV in the table passed in s4.
            0x41, 0x0303, 0, 0, 1, 0x0404, u32::MAX, 0,
        ];
        let code_offset = 64 + size_of_val(&packet) as u32;
        let meta_offset = code_offset + size_of_val(&code) as u32;
        let directory = [
            u32::from_le_bytes(*b"FSPX"), 1, 3, meta_offset + size_of_val(&meta) as u32,
            0, 64, size_of_val(&packet) as u32, 0,
            6, code_offset, size_of_val(&code) as u32, 0,
            7, meta_offset, size_of_val(&meta) as u32, 0,
        ];
        let part_size = directory[3];
        let header = [
            u32::from_le_bytes(*b"DXBC"), 0, 0, 0, 0, 1, 44 + part_size, 1, 36,
            u32::from_le_bytes(*b"ACCC"), part_size,
        ];
        let bytes: Vec<_> = header
            .into_iter()
            .chain(directory)
            .chain(packet)
            .chain(code)
            .chain(meta)
            .flat_map(u32::to_le_bytes)
            .collect();
        #[repr(C)]
        struct ComputeDesc {
            root: This,
            code: *const u8,
            size: usize,
        }
        let null = std::ptr::null();
        let desc = ComputeDesc {
            root: null,
            code: bytes.as_ptr(),
            size: bytes.len(),
        };
        let mut pipeline = null;
        assert_eq!(
            crate::pipeline::create_compute(
                null,
                std::ptr::from_ref(&desc).cast(),
                &IUNKNOWN,
                &mut pipeline
            ),
            S_OK
        );
        let started = std::time::Instant::now();
        while crate::pipeline::host_pipeline(pipeline).is_none() {
            assert!(
                started.elapsed() < std::time::Duration::from_secs(10),
                "the host did not make the compute pipeline"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        pipeline
    }

    #[cfg(windows)]
    #[test]
    fn clear_state_switches_compute_pipeline_without_losing_recorded_work() {
        use crate::object::{HRESULT, IUNKNOWN, S_OK, This, slot};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let _ = host.log_messages();
        let expected = [0x1357_9bdfu32, 0x2468_ace0];
        let [a, b] = expected.map(test_store_pipeline);
        let (list, allocator) = test_title_list(2, a);

        let heap_desc: [u32; 8] = [0, 64, 1, 1, 0, 0, 0, 0];
        let mut heap = std::ptr::null();
        assert_eq!(
            crate::descriptor::create_heap(std::ptr::null(), heap_desc.as_ptr().cast(), &IUNKNOWN, &mut heap),
            S_OK
        );
        let start = crate::descriptor::heap(heap).start;
        let handles = [start, start + 32];
        let buffers = [crate::resource::test_buffer(64), crate::resource::test_buffer(64)];
        let ptrs = buffers.map(|buf| {
            let (ptr, _) = crate::resource::buffer_bytes(buf).expect("test buffer bytes");
            // SAFETY: 64 bytes of committed test buffer memory.
            unsafe { ptr.write_bytes(0, 64) };
            ptr
        });
        let uav = [39u32, 1, 0, 0, 1, 0, 0, 0, 1, 0];
        let heaps = slot::<extern "system" fn(This, u32, *const This)>(list, 0x100);
        let table = slot::<extern "system" fn(This, u32, u64)>(list, 0x118);
        let dispatch = slot::<extern "system" fn(This, u32, u32, u32)>(list, 0x70);
        let record = |buffer, handle| {
            let null = std::ptr::null();
            crate::descriptor::create_uav(null, buffer, null, &uav, handle);
            heaps(list, 1, &heap);
            table(list, 0, handle);
            dispatch(list, 1, 1, 1);
        };
        record(buffers[0], handles[0]);
        slot::<extern "system" fn(This, This)>(list, 0x58)(list, b);
        record(buffers[1], handles[1]);
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list), S_OK);
        test_release(a);
        test_release(b);
        host.execute(&[crate::list::host_list(list).expect("host list")]);
        assert_eq!(host.log_messages(), None);

        // SAFETY: both test buffers are mapped and the GPU has finished.
        let results = ptrs.map(|ptr| unsafe { ptr.cast::<u32>().read_volatile() });
        assert_eq!(results, expected);
        for object in [list, allocator, heap, buffers[0], buffers[1]] {
            test_release(object);
        }
    }

    #[cfg(windows)]
    #[test]
    fn clear_state_clears_graphics_bindings_retains_allocations_and_ignores_closed() {
        use super::FreshTable;
        use crate::object::{HRESULT, S_OK, This, slot};
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let _ = host.log_messages();
        let null = std::ptr::null();
        let (list, allocator) = test_title_list(0, null);
        crate::list::with_state(list, |host_list, state| {
            state.pipeline = 1;
            state.set_sample_mask(0x3);
            state.heaps = [0x100, 0x200];
            state.set_constants(false, 0, &[5], 0);
            state.set_view(true, 0, 7);
            state.vertex[0].address = 8;
            state.index.address = 16;
            state.targets.push(1);
            state.depth = 1;
            state.depth_state = 0x10;
            state.targets_synced = true;
            state.last_depth_state = 0x10;
            state.set_topology(host_list, 4);
            state.set_viewports(
                host_list,
                &[D3D12_VIEWPORT {
                    Width: 1.0,
                    Height: 1.0,
                    MaxDepth: 1.0,
                    ..Default::default()
                }],
            );
            state.set_scissors(
                host_list,
                &[RECT { right: 1, bottom: 1, ..Default::default() }],
            );
            state.set_blend_factor(host_list, Some(&[0.5; 4]));
            state.set_stencil_ref(Some(host_list), 1);
            state.set_depth_bounds(host_list, 0.25, 0.75);
            state.host_pipeline = 1;
            state.host_roots = [1; 2];
            state.host_heaps = [1; 2];
            state.host_heaps_set = true;
            state.fresh_tables.insert(
                (1, 2, 3),
                FreshTable {
                    first: 4,
                    epoch: 5,
                    ready: Vec::new(),
                },
            );
            state.root_views.insert((0x1000, 1), (2, 3, 4, 5));
        });

        let clear = slot::<extern "system" fn(This, This)>(list, 0x58);
        clear(list, null);
        crate::list::with_state(list, |_, state| {
            assert_eq!(state.pipeline, 0);
            assert_eq!(state.sample_mask, None);
            assert_eq!(state.heaps, [0; 2]);
            assert!(state.graphics.is_empty() && state.compute.is_empty());
            assert!(state.vertex.iter().all(|v| v.address == 0));
            assert_eq!(state.index.address, 0);
            assert!(state.targets.is_empty());
            assert_eq!(state.depth, 0);
            assert_eq!(state.depth_state, 0);
            assert!(!state.targets_synced);
            assert_eq!(state.last_depth_state, 0);
            assert_eq!(state.topology, 0);
            assert!(!state.topology_set);
            assert!(state.host_targets.is_none());
            assert!(state.target_bounds.is_none());
            assert!(state.viewports.is_empty());
            assert!(state.scissors.is_empty() && state.host_scissors.is_empty());
            assert_eq!(state.blend, None);
            assert_eq!(state.stencil, None);
            assert_eq!(state.depth_bounds, None);
            assert_eq!(state.host_pipeline, 0);
            assert_eq!(state.host_roots, [0; 2]);
            assert_eq!(state.host_heaps, [0; 2]);
            assert!(!state.host_heaps_set);
            assert_eq!(state.fresh_tables.get(&(1, 2, 3)).map(|t| t.first), Some(4));
            assert_eq!(state.root_views.get(&(0x1000, 1)), Some(&(2, 3, 4, 5)));
        });

        // Calling ClearState after Close must be ignored cleanly.
        let pso = test_store_pipeline(0x1111_2222);
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list), S_OK);
        clear(list, pso);
        crate::list::with_state(list, |_, state| {
            assert_eq!(state.pipeline, 0);
        });
        assert_eq!(host.log_messages(), None);

        // Reset re-opens the list so ClearState applies again.
        assert_eq!(
            slot::<extern "system" fn(This, This, This) -> HRESULT>(list, 0x50)(list, allocator, null),
            S_OK
        );
        clear(list, pso);
        crate::list::with_state(list, |_, state| {
            assert_eq!(state.pipeline, pso as usize);
        });
        assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list), S_OK);
        assert_eq!(host.log_messages(), None);

        test_release(pso);
        test_release(list);
        test_release(allocator);
    }
}

#[cfg(test)]
mod scissor_clamp_tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob};
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::s;

    #[test]
    fn scissors_clamp_to_smallest_target_and_preserve_unbounded_draws() {
        let full_1440p = RECT { left: 0, top: 0, right: 2560, bottom: 1440 };
        assert_eq!(clamp_scissor(full_1440p, None), full_1440p);
        assert_eq!(
            clamp_scissor(full_1440p, Some((1706, 960))),
            RECT { left: 0, top: 0, right: 1706, bottom: 960 }
        );
        let inside = RECT { left: 531, top: 0, right: 1200, bottom: 800 };
        assert_eq!(clamp_scissor(inside, Some((1706, 960))), inside);
        let straddling = RECT { left: 531, top: 0, right: 1789, bottom: 1337 };
        assert_eq!(
            clamp_scissor(straddling, Some((1706, 960))),
            RECT { left: 531, top: 0, right: 1706, bottom: 960 }
        );
        let negative = RECT { left: -16, top: -8, right: 2560, bottom: 1440 };
        assert_eq!(
            clamp_scissor(negative, Some((1706, 960))),
            RECT { left: 0, top: 0, right: 1706, bottom: 960 }
        );
        let outside = RECT { left: 1800, top: 1000, right: 2560, bottom: 1440 };
        assert_eq!(
            clamp_scissor(outside, Some((1706, 960))),
            RECT { left: 1706, top: 960, right: 1706, bottom: 960 }
        );
    }

    /// Reproduces the `#726` DLSS Quality scenario (`2560x1440` viewport and
    /// scissor over a `1706x960` render target, switching targets in both
    /// orders, mip-sliced RTVs, and `State::replay`) on the hardware GPU with
    /// the D3D12 debug layer enabled when installed, asserting zero `id=1378`
    /// (`DRAW_POTENTIALLY_OUTSIDE_OF_VALID_RENDER_AREA`) warnings or errors.
    #[test]
    fn oversized_2560x1440_viewport_and_scissor_on_1706x960_target_runs_cleanly() {
        // SAFETY: optional debug-layer enablement before creating devices.
        unsafe {
            let mut dbg: Option<ID3D12Debug> = None;
            // Only when asked: the layer turned on after the host device was made (an
            // earlier test in this process) removes that device, and every later GPU
            // test fails (XORCIST_TEST_DEBUG_LAYER=1, the test alone).
            if std::env::var_os("XORCIST_TEST_DEBUG_LAYER").is_some_and(|v| v == "1")
                && D3D12GetDebugInterface(&mut dbg).is_ok()
                && let Some(d) = &dbg
            {
                d.EnableDebugLayer();
            }
        }
        let Some(host) = crate::host::host() else {
            return;
        };

        // 1. Verify `State` target/scissor tracking across all bind orders, mip slices, and `replay`.
        let make_title_rt = |width: u64, height: u32, mips: u16| -> This {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                CreationNodeMask: 1,
                VisibleNodeMask: 1,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: width,
                Height: height,
                DepthOrArraySize: 1,
                MipLevels: mips,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            };
            let mut out: This = std::ptr::null();
            let hr = crate::resource::create_committed(
                std::ptr::null(),
                (&raw const heap).cast(),
                0,
                (&raw const desc).cast(),
                0x4,
                std::ptr::null(),
                &crate::resource::PAGEABLE_IIDS[0],
                &mut out,
            );
            assert_eq!(hr, crate::object::S_OK);
            out
        };
        let rt_960 = make_title_rt(1706, 960, 1);
        let rt_1440 = make_title_rt(2560, 1440, 1);
        let rt_mipped = make_title_rt(2048, 2048, 4);
        let mut rtv_slots = vec![[0u64; 16]; 3];
        let h_960 = rtv_slots[0].as_mut_ptr() as u64;
        let h_1440 = rtv_slots[1].as_mut_ptr() as u64;
        let h_mip2 = rtv_slots[2].as_mut_ptr() as u64;
        crate::descriptor::create_rtv(std::ptr::null(), rt_960, std::ptr::null(), h_960);
        crate::descriptor::create_rtv(std::ptr::null(), rt_1440, std::ptr::null(), h_1440);
        // R8G8B8A8_UNORM (28), TEXTURE2D (4), MipSlice = 2 (512x512), PlaneSlice = 0
        let mip2_desc = [28u32, 4, 2, 0, 0, 0];
        crate::descriptor::create_rtv(std::ptr::null(), rt_mipped, &mip2_desc, h_mip2);

        let vp_1440 = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 2560.0,
            Height: 1440.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let sc_1440 = RECT { left: 0, top: 0, right: 2560, bottom: 1440 };
        let sc_960 = RECT { left: 0, top: 0, right: 1706, bottom: 960 };

        let list1 = host.new_list().expect("host list");
        let mut state = State::default();
        // Order A: viewport & scissor set BEFORE binding the 1706x960 target.
        state.set_viewports(&list1, &[vp_1440]);
        state.set_scissors(&list1, &[sc_1440]);
        assert_eq!(state.host_scissors, vec![sc_1440]);
        state.set_targets(&list1, &[h_960], 0);
        assert_eq!(state.scissors, vec![sc_1440], "title scissor must remain untouched");
        assert_eq!(state.target_bounds, Some((1706, 960)));
        assert_eq!(state.host_scissors, vec![sc_960], "host scissor must clamp to 1706x960 target");

        // Switching to a 2560x1440 target without re-setting scissors widens back to 2560x1440.
        state.set_targets(&list1, &[h_1440], 0);
        assert_eq!(state.target_bounds, Some((2560, 1440)));
        assert_eq!(state.host_scissors, vec![sc_1440]);

        // Multiple targets (2560x1440 + 1706x960): clamps to the smallest (1706x960).
        state.set_targets(&list1, &[h_1440, h_960], 0);
        assert_eq!(state.target_bounds, Some((1706, 960)));
        assert_eq!(state.host_scissors, vec![sc_960]);

        // Mip-sliced RTV (MipSlice = 2 of 2048x2048 => 512x512).
        state.set_targets(&list1, &[h_mip2], 0);
        assert_eq!(state.target_bounds, Some((512, 512)));
        assert_eq!(state.host_scissors, vec![RECT { left: 0, top: 0, right: 512, bottom: 512 }]);

        // Order B + replay onto a second host list: 1706x960 target bound first, then 2560x1440 scissor.
        state.set_targets(&list1, &[h_960], 0);
        state.set_scissors(&list1, &[sc_1440]);
        assert_eq!(state.host_scissors, vec![sc_960]);
        list1.close();

        let list2 = host.new_list().expect("second host list");
        state.replay(&list2);
        assert_eq!(state.target_bounds, Some((1706, 960)));
        assert_eq!(state.host_scissors, vec![sc_960]);
        list2.close();

        // Command-list reuse via `State::reset` must clear `target_bounds` and `host_scissors`.
        state.reset(std::ptr::null());
        assert_eq!(state.target_bounds, None);
        assert!(state.host_scissors.is_empty());
        let list3 = host.new_list().expect("third host list");
        state.set_scissors(&list3, &[sc_1440]);
        assert_eq!(state.host_scissors, vec![sc_1440], "after reset, unbounded scissors must not stay clamped");
        list3.close();

        // 2. Execute the actual draw on a standalone hardware device + InfoQueue and read back corner texels.
        let Some((adapter, _, _)) = xorcist_shader::emit::host::hardware_adapter() else {
            return;
        };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain hardware device creation.
        if unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            return;
        }
        let Some(device) = device else { return };
        let info = device.cast::<ID3D12InfoQueue>().ok();
        if let Some(q) = &info {
            // SAFETY: clears startup messages before recording.
            unsafe { q.ClearStoredMessages() };
        }

        const SHADER: &[u8] = br#"
#define RS "RootFlags(0)"
[RootSignature(RS)]
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}
[RootSignature(RS)]
float4 ps() : SV_Target { return float4(0, 1, 0, 1); }
"#;
        // SAFETY: compiles a minimal fullscreen triangle PSO, draws with a 2560x1440 viewport
        // and clamped scissor onto 1706x960, and verifies InfoQueue + pixel readback.
        unsafe {
            let compile = |entry, target| -> ID3DBlob {
                let mut blob = None;
                D3DCompile(SHADER.as_ptr().cast(), SHADER.len(), s!("sc"), None, None, entry, target, 0, 0, &mut blob, None).unwrap();
                blob.unwrap()
            };
            let (vs, ps) = (compile(s!("vs"), s!("vs_5_1")), compile(s!("ps"), s!("ps_5_1")));
            let vs_bytes = std::slice::from_raw_parts(vs.GetBufferPointer().cast::<u8>(), vs.GetBufferSize());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, vs_bytes).unwrap();
            let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.GetBufferPointer(), BytecodeLength: vs.GetBufferSize() },
                PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.GetBufferPointer(), BytecodeLength: ps.GetBufferSize() },
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            pso_desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            pso_desc.BlendState.RenderTarget[0].RenderTargetWriteMask = 0xf;
            let pso: ID3D12PipelineState = device.CreateGraphicsPipelineState(&pso_desc).unwrap();

            let clear = D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0; 4] },
            };
            let mut target: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: 1706,
                        Height: 960,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    Some(&clear),
                    &mut target,
                )
                .unwrap();
            let target = target.unwrap();
            let rtv_heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .unwrap();
            let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateRenderTargetView(&target, None, rtv);

            let mut readback: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
            let readback = readback.unwrap();

            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, &pso).unwrap();

            let bounds = rtv_bounds(&target, None);
            assert_eq!(bounds, Some((1706, 960)));
            let clamped = clamp_scissor(sc_1440, bounds);
            assert_eq!(clamped, sc_960);

            list.ClearRenderTargetView(rtv, &[0.0; 4], None);
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.SetGraphicsRootSignature(&root);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.RSSetViewports(&[vp_1440]);
            list.RSSetScissorRects(&[clamped]);
            list.DrawInstanced(3, 1, 0, 0);

            if let Some(q) = &info {
                let mut bad = Vec::new();
                for i in 0..q.GetNumStoredMessages() {
                    let mut size = 0;
                    if q.GetMessage(i, None, &mut size).is_err() || size == 0 {
                        continue;
                    }
                    let mut buf = vec![0u64; size.div_ceil(8)];
                    let m = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
                    if q.GetMessage(i, Some(m), &mut size).is_ok()
                        && ((*m).Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0
                            || (*m).ID == D3D12_MESSAGE_ID_DRAW_POTENTIALLY_OUTSIDE_OF_VALID_RENDER_AREA)
                    {
                        let text = std::slice::from_raw_parts((*m).pDescription, (*m).DescriptionByteLength);
                        bad.push(format!("id={} sev={}: {}", (*m).ID.0, (*m).Severity.0, String::from_utf8_lossy(text).trim_end_matches('\0')));
                    }
                }
                q.ClearStoredMessages();
                assert!(bad.is_empty(), "unexpected D3D12 draw validation messages: {bad:?}");
            }

            // Copy bottom-right pixel (1705, 959) to verify rasterization reached the target edge.
            list.ResourceBarrier(&[crate::host::transition(
                &target,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&target),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&readback),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            Width: 1,
                            Height: 1,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let box_ = D3D12_BOX { left: 1705, top: 959, front: 0, right: 1706, bottom: 960, back: 1 };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, Some(&box_));
            list.Close().unwrap();

            let cmd: ID3D12CommandList = list.cast().unwrap();
            queue.ExecuteCommandLists(&[Some(cmd)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            WaitForSingleObject(event, INFINITE);

            assert!(device.GetDeviceRemovedReason().is_ok());
            let mut ptr = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut ptr)).unwrap();
            let pixel = ptr.cast::<[u8; 4]>().read();
            readback.Unmap(0, None);
            assert_eq!(pixel, [0, 255, 0, 255]);

            for r in [rt_960, rt_1440, rt_mipped] {
                crate::object::slot::<extern "system" fn(This) -> u32>(r, 0x10)(r);
            }
        }
    }
}

#[cfg(test)]
mod record_hash_tests {
    use super::{Few, RecordHash};

    #[test]
    fn a_few_things_are_kept_in_order_however_many() {
        for n in 0..10u32 {
            let mut few: Few<u32, 4> = Few::default();
            (0..n).for_each(|i| few.push(n - i));
            assert_eq!(few.to_vec(), (0..n).map(|i| n - i).collect::<Vec<_>>());
            few.sort_unstable();
            assert_eq!(few.to_vec(), (1..=n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn records_that_differ_hash_apart() {
        let of = |records: &[[u32; 3]]| {
            let mut h = RecordHash::default();
            records.iter().for_each(|r| h.add(*r));
            h.0
        };
        let mut seen = std::collections::HashSet::new();
        // One record, one word or two of it different; runs of zeros; order.
        for a in 0..64u32 {
            for b in 0..64u32 {
                for c in [0, 1, 0x8000_0000, u32::MAX] {
                    assert!(seen.insert(of(&[[a, b, c]])));
                    assert!(seen.insert(of(&[[1, 2, 3], [a, b, c]])));
                    assert!(seen.insert(of(&[[a, b, c], [1, 2, 3], [0, 0, 0]])));
                }
            }
        }
        assert!(seen.insert(of(&[])));
        // (One record of zeros is among the above.)
        let zeros: Vec<u64> = (2..100).map(|n| of(&vec![[0; 3]; n])).collect();
        assert!(zeros.iter().all(|h| seen.insert(*h)));
    }

    #[test]
    fn bake_pass_budget_skips_full_heap_when_sources_on() {
        assert_eq!(super::resolve_bake_ms(None, true), 0);
        assert_eq!(super::resolve_bake_ms(None, false), 1500);
        assert_eq!(super::resolve_bake_ms(Some(250), true), 250);
        assert_eq!(super::resolve_bake_ms(Some(0), false), 0);
    }
}

#[cfg(test)]
mod zero_alloc_tests {
    use super::{Few, FreshTable, ReadyReader, host_signature};

    #[test]
    fn fresh_table_fits_single_cache_line_bucket() {
        const { assert!(std::mem::size_of::<ReadyReader>() <= 24); }
        const { assert!(std::mem::size_of::<FreshTable>() <= 48); }
        const { assert!(std::mem::size_of::<((u64, u32, u64), FreshTable)>() <= 64); }
    }

    #[test]
    fn ready_reader_layout_and_fresh_table_matching_and_clearing() {
        const { assert!(std::mem::size_of::<ReadyReader>() <= 24); }

        let mut table = FreshTable { first: 10, epoch: 0, ready: Vec::new() };
        assert_eq!(table.ready.capacity(), 0);
        let r = |plan: usize, direct_len: u32, stores: bool, tested_depth: usize| ReadyReader {
            plan,
            tested_depth,
            direct_len,
            stores,
            depth: false,
        };

        let r0 = r(0x1000, 4, false, 0);
        let r1 = r(0x1000, 4, true, 0);
        let r2 = r(0x1000, 5, false, 0);
        let r3 = r(0x1000, 4, false, 0xdead);

        assert_eq!(table.find_ready(1, &r0), None);
        table.note_ready(1, r0, false);
        assert_eq!(table.find_ready(1, &r0), Some(false));
        assert_eq!(table.find_ready(1, &ReadyReader { depth: true, ..r0 }), Some(false));
        assert_eq!(table.find_ready(1, &r1), None);
        assert_eq!(table.find_ready(1, &r2), None);
        assert_eq!(table.find_ready(1, &r3), None);

        table.note_ready(1, r1, false);
        table.note_ready(1, r2, true);
        table.note_ready(1, r3, true);
        assert_eq!(table.ready.len(), 4);
        assert_eq!(table.find_ready(1, &r2), Some(true));
        assert_eq!(table.find_ready(1, &r3), Some(true));

        // 5th through 16th are retained; 17th+ are capped at 16.
        for i in 4..20usize {
            table.note_ready(1, r(0x2000 + i, 1, false, 0), i % 2 == 0);
        }
        assert_eq!(table.ready.len(), 16);
        assert_eq!(table.find_ready(1, &r(0x2000 + 15, 1, false, 0)), Some(false));
        assert_eq!(table.find_ready(1, &r(0x2000 + 16, 1, false, 0)), None);

        // Advancing epoch clears previous readers while preserving Vec capacity.
        let cap = table.ready.capacity();
        assert_eq!(table.find_ready(2, &r0), None);
        table.note_ready(2, r3, true);
        assert_eq!(table.epoch, 2);
        assert_eq!(table.ready.len(), 1);
        assert_eq!(table.ready.capacity(), cap);
        assert_eq!(table.find_ready(2, &r3), Some(true));
        assert_eq!(table.find_ready(2, &r0), None);
        assert_eq!(table.find_ready(1, &r3), None);
    }

    #[test]
    fn few_dedup_and_eq_preserve_inline_invariant() {
        // Empty and single-element inline dedup.
        let mut a: Few<u32, 4> = Few::default();
        a.dedup();
        assert!(a.is_empty() && a.many.is_empty());
        a.push(9);
        a.dedup();
        assert_eq!(&*a, &[9]);
        assert!(a.many.is_empty());

        // Inline duplicates and exact-boundary inline dedup.
        let mut b: Few<u32, 4> = Few::default();
        for x in [1, 1, 2, 2] {
            b.push(x);
        }
        assert!(b.many.is_empty());
        b.dedup();
        assert_eq!(&*b, &[1, 2]);
        assert!(b.many.is_empty());
        assert_eq!(format!("{b:?}"), "[1, 2]");

        let mut exact: Few<u32, 4> = Few::default();
        for x in [1, 2, 3, 4] {
            exact.push(x);
        }
        assert!(exact.many.is_empty());
        exact.dedup();
        assert_eq!(&*exact, &[1, 2, 3, 4]);
        assert!(exact.many.is_empty());

        // Spilled staying spilled.
        let mut spilled: Few<u32, 4> = Few::default();
        for x in [1, 1, 2, 3, 4, 4, 5] {
            spilled.push(x);
        }
        assert!(!spilled.many.is_empty());
        spilled.dedup();
        assert_eq!(&*spilled, &[1, 2, 3, 4, 5]);
        assert!(!spilled.many.is_empty());

        // Spilled shrinking to exact inline boundary (`len == N`) moves back inline.
        let mut shrink_exact: Few<u32, 4> = Few::default();
        for x in [1, 1, 2, 3, 4] {
            shrink_exact.push(x);
        }
        assert!(!shrink_exact.many.is_empty());
        shrink_exact.dedup();
        assert_eq!(&*shrink_exact, &[1, 2, 3, 4]);
        assert!(shrink_exact.many.is_empty());
        assert_eq!(shrink_exact, exact);
        assert_ne!(shrink_exact, b);
        shrink_exact.push(5);
        assert_eq!(&*shrink_exact, &[1, 2, 3, 4, 5]);
        assert!(!shrink_exact.many.is_empty());
        assert_eq!(shrink_exact, spilled);

        // Spilled all-equal shrinks back inline and stays inline on next push.
        let mut all_eq: Few<u32, 4> = Few::default();
        for _ in 0..7 {
            all_eq.push(7);
        }
        assert!(!all_eq.many.is_empty());
        all_eq.dedup();
        assert_eq!(&*all_eq, &[7]);
        assert!(all_eq.many.is_empty());
        all_eq.push(8);
        assert_eq!(&*all_eq, &[7, 8]);
        assert!(all_eq.many.is_empty());
        assert_ne!(all_eq, b);
    }

    #[test]
    fn host_signature_shares_static_com_pointer_across_threads() {
        use windows::core::Interface;

        if crate::host::host().is_none() {
            return; // no host GPU
        }
        const THREADS: usize = 4;
        const DRAW: u32 = 0;
        const DISPATCH: u32 = 2;

        let barrier = std::sync::Arc::new(std::sync::Barrier::new(THREADS));
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    let draw_first = host_signature(DRAW, 16).expect("draw signature");
                    let disp_first = host_signature(DISPATCH, 12).expect("dispatch signature");
                    let draw_raw = draw_first.as_raw() as usize;
                    let disp_raw = disp_first.as_raw() as usize;
                    for _ in 0..32 {
                        let d = host_signature(DRAW, 16).expect("cached draw signature");
                        let c = host_signature(DISPATCH, 12).expect("cached dispatch signature");
                        assert_eq!(d.as_raw() as usize, draw_raw);
                        assert_eq!(c.as_raw() as usize, disp_raw);
                    }
                    (draw_raw, disp_raw)
                })
            })
            .collect();

        let results: Vec<_> = handles
            .into_iter()
            .map(|h| h.join().expect("worker thread should exit cleanly"))
            .collect();
        let expected = results[0];
        assert_ne!(expected.0, 0);
        assert_ne!(expected.1, 0);
        assert_ne!(expected.0, expected.1);
        for &r in &results[1..] {
            assert_eq!(r, expected);
        }

        // Verify zero COM refcount churn on repeated TLS cache hits.
        let sig = host_signature(DRAW, 16).expect("main thread draw signature");
        assert_eq!(sig.as_raw() as usize, expected.0);
        let refs_before = crate::host::references(sig);
        for _ in 0..64 {
            let hit = host_signature(DRAW, 16).expect("hot draw signature");
            assert_eq!(hit.as_raw() as usize, expected.0);
        }
        assert_eq!(crate::host::references(sig), refs_before);
    }

    /// Opt-in release microbenchmark comparing per-draw state paths:
    /// baseline (`Vec<u32>` + SipHash + `Arc::clone` + 40-byte tuple) vs
    /// optimized (`Few<u32, 16>` + `AddressHash` + borrowed `&Arc` + 24-byte `ReadyReader`).
    #[test]
    #[ignore]
    fn draw_zero_alloc_bench() {
        use std::collections::HashMap;
        use std::hash::BuildHasherDefault;
        use std::hint::black_box;
        use std::sync::Arc;
        use std::time::Instant;

        const DRAWS: usize = 250_000;
        let keys: [(usize, u64); 16] =
            std::array::from_fn(|i| (0x7fff_0000usize, 0x1_0000_0000u64 + (i as u64) * 0x1000));
        let shadows: [Arc<u64>; 16] = std::array::from_fn(|i| Arc::new(i as u64 + 1));

        let mut base_map: HashMap<(usize, u64), (u32, Option<Arc<u64>>)> = HashMap::new();
        let mut fast_map: HashMap<
            (usize, u64),
            (u32, Option<Arc<u64>>),
            BuildHasherDefault<crate::host::AddressHash>,
        > = HashMap::default();
        for (i, (&key, shadow)) in keys.iter().zip(&shadows).enumerate() {
            base_map.insert(key, (i as u32, Some(shadow.clone())));
            fast_map.insert(key, (i as u32, Some(shadow.clone())));
        }

        // Baseline loop
        let mut base_ready: Vec<((usize, usize, bool, usize), bool)> = Vec::new();
        let mut base_acc = 0u64;
        let t_base = Instant::now();
        for i in 0..DRAWS {
            // selected indices in tables
            let mut sel: Vec<u32> = vec![3, 1, 3];
            sel.sort_unstable();
            sel.dedup();
            base_acc = base_acc.wrapping_add(u64::from(*sel.last().unwrap_or(&0)));
            // FreshTable::ready epoch refresh (40-byte tuple)
            let reader = (0x8000usize + (i & 3), 6usize, false, 0x5000usize);
            if i & 7 == 0 {
                base_ready.clear();
            }
            if let Some((_, depth)) = base_ready.iter().find(|(r, _)| *r == reader) {
                base_acc = base_acc.wrapping_add(u64::from(*depth));
            } else if base_ready.len() < 16 {
                base_ready.push((reader, false));
            }
            // root_srv_slots SipHash + Arc::clone hit
            let lookup = black_box(keys[i & 15]);
            if let Some((slot, shadow)) = base_map.get(&lookup) {
                let cloned = shadow.clone();
                base_acc = base_acc
                    .wrapping_add(u64::from(*slot))
                    .wrapping_add(cloned.as_deref().copied().unwrap_or(0));
            }
        }
        black_box(base_acc);
        let base_ns = t_base.elapsed().as_nanos() as f64;

        // Optimized loop
        let mut fast_table = FreshTable { first: 0, epoch: 0, ready: Vec::new() };
        let mut fast_acc = 0u64;
        let t_fast = Instant::now();
        for i in 0..DRAWS {
            // selected indices in tables (zero heap alloc)
            let mut sel: Few<u32, 16> = Few::default();
            sel.push(3);
            sel.push(1);
            sel.push(3);
            if sel.len() > 1 {
                sel.sort_unstable();
                sel.dedup();
            }
            fast_acc = fast_acc.wrapping_add(u64::from(*sel.last().unwrap_or(&0)));
            // FreshTable::ready packed 24-byte ReadyReader in Vec<ReadyReader>
            let epoch = (i >> 3) as u64 + 1;
            let reader = ReadyReader {
                plan: 0x8000usize + (i & 3),
                tested_depth: 0x5000usize,
                direct_len: 6,
                stores: false,
                depth: false,
            };
            if let Some(depth) = fast_table.find_ready(epoch, &reader) {
                fast_acc = fast_acc.wrapping_add(u64::from(depth));
            } else {
                fast_table.note_ready(epoch, reader, false);
            }
            // root_srv_slots AddressHash + borrowed Arc hit (zero atomic)
            let lookup = black_box(keys[i & 15]);
            if let Some(&(slot, ref shadow)) = fast_map.get(&lookup) {
                fast_acc = fast_acc
                    .wrapping_add(u64::from(slot))
                    .wrapping_add(shadow.as_deref().copied().unwrap_or(0));
            }
        }
        black_box(fast_acc);
        assert_eq!(base_acc, fast_acc);
        let fast_ns = t_fast.elapsed().as_nanos() as f64;

        println!(
            "Per-draw state ({DRAWS} draws): baseline(Vec+SipHash+Arc::clone+40B)={:.1} ns/draw | zero_alloc(Few+AddressHash+borrow+24B)={:.1} ns/draw | speedup={:.2}x",
            base_ns / DRAWS as f64,
            fast_ns / DRAWS as f64,
            base_ns / fast_ns
        );
    }
}

#[cfg(test)]
mod root_cbv_tests {
    use super::root_view_len;
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_SHADER_BYTECODE, ID3D12PipelineState,
        ID3D12RootSignature,
    };
    use windows::core::s;
    use crate::memcalls::sys::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
        VirtualFree,
    };

    /// End-to-end D3D12 verification for `root_view_len` on root CBVs:
    /// - unaligned loose root CBVs (both inside a cell abutting an uncommitted
    ///   page and near a 4 MiB cell boundary, including `XORCIST_WINDOW_REACH_KB=0`)
    ///   allocate no `shadow::LOOSE` window for their address, return a 256-byte
    ///   aligned scratch GPU VA, copy exact committed bytes, and zero-fill past
    ///   uncommitted boundaries;
    /// - small (`< 64 KiB`) registered `BUFFERS` entries still hit `BUFFERS`
    ///   for both aligned and unaligned offsets without touching `LOOSE`;
    /// - aligned loose root CBV near a 4 MiB cell boundary binds directly through
    ///   the shared `shadow::find(_, 0)` loose window with exact bytes.
    /// - overlapping finite asks across a placement boundary share a copy and
    ///   the GPU reads the bytes on both sides of that boundary.
    #[test]
    fn root_cbv_scratch_small_registered_and_aligned_loose_read_exact_bytes() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU
        };

        // Reserve 12 MiB of exclusive virtual address space so `[cell0, cell0 + 8 MiB)`
        // contains two complete 4 MiB cells owned exclusively by this test (isolated
        // from any unrelated concurrent test's `LOOSE` allocations).
        let window = crate::shadow::TEST_WINDOW as usize;
        let reserve_len = 3 * window;
        const PAGE: usize = 4096;
        // SAFETY: reserving fresh virtual address space for synthetic testing.
        let base = unsafe { VirtualAlloc(std::ptr::null(), reserve_len, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(base, 0);
        let cell0 = (base + window - 1) & !(window - 1);
        let cell1 = cell0 + window;
        assert!(cell1 + window <= base + reserve_len);

        // Commit ONLY:
        // - the first 4 KiB page of `cell0` (`cell0 + PAGE` stays uncommitted)
        // - the last 4 KiB page of `cell0` right before the 4 MiB boundary (`cell1` stays uncommitted!)
        // - the two pages around the 64 KiB boundary for the finite window and registered buffer tests.
        let boundary = cell0 + 0x1_0000;
        for page in [cell0, cell1 - PAGE, boundary - PAGE, boundary] {
            // SAFETY: each page lies inside our reserved 12 MiB region.
            let p = unsafe { VirtualAlloc(page as *mut _, PAGE, MEM_COMMIT, PAGE_READWRITE) } as usize;
            assert_eq!(p, page);
        }

        const UNALIGNED_OFF: usize = 0x10;
        let unaligned = cell0 + UNALIGNED_OFF;
        let near_end_unaligned = cell1 - PAGE + UNALIGNED_OFF;
        const COMMITTED_WORDS: usize = (PAGE - UNALIGNED_OFF) / 4; // 1020 u32s = 4080 B
        const READ_WORDS: usize = 1040; // 4160 B -> crosses 80 B into the uncommitted page
        let expected_word = |i: usize| -> u32 { 0x5a00_0001u32.wrapping_add((i as u32).wrapping_mul(0x0101_0003)) };
        let expected_near_end = |i: usize| -> u32 { 0x7c00_0001u32.wrapping_add((i as u32).wrapping_mul(0x0001_0007)) };
        // SAFETY: both pages are committed read-write memory of `PAGE` bytes.
        unsafe {
            let s0 = std::slice::from_raw_parts_mut(unaligned as *mut u32, COMMITTED_WORDS);
            for (i, slot) in s0.iter_mut().enumerate() {
                *slot = expected_word(i);
            }
            let s1 = std::slice::from_raw_parts_mut(near_end_unaligned as *mut u32, COMMITTED_WORDS);
            for (i, slot) in s1.iter_mut().enumerate() {
                *slot = expected_near_end(i);
            }
            let reg_words = std::slice::from_raw_parts_mut((cell0 + 0x1_0000) as *mut u32, PAGE / 4);
            for (i, slot) in reg_words.iter_mut().enumerate() {
                *slot = 0xa300_0000u32.wrapping_add(i as u32);
            }
            let before_boundary = std::slice::from_raw_parts_mut((boundary - 256) as *mut u32, 64);
            for (i, slot) in before_boundary.iter_mut().enumerate() {
                *slot = 0xb400_0000 + i as u32;
            }
        }

        // Compile a tiny compute shader that copies `dword_count` (<= 1040) u32s
        // from root CBV b0 into root UAV u0, bounding GPU loads strictly to the
        // bytes available in the bound CBV for each test case.
        const SHADER: &[u8] = br#"
#define RS "RootConstants(num32BitConstants=1, b1), CBV(b0), UAV(u0)"
cbuffer Params : register(b1) { uint dword_count; };
cbuffer Cb : register(b0) { uint4 cb_data[260]; };
RWStructuredBuffer<uint> out_buf : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void cs(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < dword_count) {
        uint4 v = cb_data[i >> 2];
        uint lane = i & 3;
        out_buf[i] = lane == 0 ? v.x : (lane == 1 ? v.y : (lane == 2 ? v.z : v.w));
    }
}
"#;
        // SAFETY: compiles a valid CS_5_1 shader and creates its root signature and PSO on `host.device`.
        let (root_sig, pso) = unsafe {
            let mut blob: Option<ID3DBlob> = None;
            D3DCompile(
                SHADER.as_ptr().cast(),
                SHADER.len(),
                s!("root_cbv"),
                None,
                None,
                s!("cs"),
                s!("cs_5_1"),
                0,
                0,
                &mut blob,
                None,
            )
            .expect("compile compute shader");
            let cs = blob.unwrap();
            let cs_bytes = std::slice::from_raw_parts(cs.GetBufferPointer().cast::<u8>(), cs.GetBufferSize());
            let root_sig: ID3D12RootSignature = host.device.CreateRootSignature(0, cs_bytes).expect("root signature");
            let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root_sig),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: cs.GetBufferPointer(),
                    BytecodeLength: cs.GetBufferSize(),
                },
                ..Default::default()
            };
            let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&pso_desc).expect("compute PSO");
            (root_sig, pso)
        };

        let run_readback = |list: &crate::host::HostList, cbv_gpu: u64, dword_count: usize| -> Vec<u32> {
            assert!(dword_count > 0 && dword_count <= READ_WORDS);
            let (out_buf, out_ptr) = host.shared_buffer((dword_count * 4) as u64).expect("shared UAV");
            // SAFETY: open command list, valid root signature/PSO, 256-byte aligned CBV VA, and UAV buffer.
            unsafe {
                list.list.SetComputeRootSignature(&root_sig);
                list.list.SetPipelineState(&pso);
                list.list.SetComputeRoot32BitConstant(0, dword_count as u32, 0);
                list.list.SetComputeRootConstantBufferView(1, cbv_gpu);
                list.list.SetComputeRootUnorderedAccessView(2, out_buf.GetGPUVirtualAddress());
                list.list.Dispatch(dword_count.div_ceil(64) as u32, 1, 1);
            }
            list.close();
            host.execute(&[list]);
            assert_eq!(host.log_messages(), None);
            // SAFETY: `out_ptr` is mapped for `dword_count * 4` bytes and GPU execution has finished.
            unsafe { std::slice::from_raw_parts(out_ptr.cast::<u32>(), dword_count).to_vec() }
        };

        let is_grow = crate::shadow::is_grow_for_test();

        // 1. Unaligned loose root CBV near an uncommitted 4 KiB page boundary:
        //    when `!grow()`, must allocate no LOOSE window covering `unaligned`,
        //    return aligned scratch GPU VA, and read exact bytes + zero tail.
        assert_eq!(crate::shadow::loose_covering(unaligned as u64), None);
        let list = host.new_list().expect("host list");
        let (gpu, refreshed) = root_view_len(&list, unaligned as u64, false).expect("unaligned loose root CBV");
        assert_eq!(refreshed, None, "unaligned loose root CBV must go through scratch");
        assert_eq!(gpu % 256, 0, "scratch root CBV GPU VA must be 256-byte aligned");
        if !is_grow {
            assert_eq!(
                crate::shadow::loose_covering(unaligned as u64),
                None,
                "unaligned loose root CBV must not allocate any LOOSE window"
            );
        }
        let avail1 = crate::shadow::expected_root_cbv_scratch_len(unaligned as u64);
        let words1 = READ_WORDS.min((avail1 / 4) as usize);
        let got = run_readback(&list, gpu, words1);
        for (i, &w) in got[..COMMITTED_WORDS].iter().enumerate() {
            assert_eq!(w, expected_word(i), "committed word mismatch at index {i}");
        }
        assert!(
            got[COMMITTED_WORDS..].iter().all(|&w| w == 0),
            "bytes past uncommitted page boundary must be zero-filled"
        );

        // 2. Unaligned loose root CBV near the 4 MiB cell boundary (`cell1 - 4096 + 0x10`):
        //    preserves exact pre-patch scratch length (4080 B under XORCIST_WINDOW_REACH_KB=0,
        //    64 KiB under default 2 MiB reach), allocates no LOOSE window when `!grow()`,
        //    and bounds GPU loads strictly to the available bytes.
        if !is_grow {
            assert_eq!(crate::shadow::loose_covering(near_end_unaligned as u64), None);
        }
        let list_near = host.new_list().expect("host list near cell end");
        let (gpu_near, refreshed_near) =
            root_view_len(&list_near, near_end_unaligned as u64, false).expect("near-end unaligned loose root CBV");
        assert_eq!(refreshed_near, None);
        assert_eq!(gpu_near % 256, 0);
        if !is_grow {
            assert_eq!(crate::shadow::loose_covering(near_end_unaligned as u64), None);
        }
        let avail_near = crate::shadow::expected_root_cbv_scratch_len(near_end_unaligned as u64);
        let words_near = READ_WORDS.min((avail_near / 4) as usize);
        let got_near = run_readback(&list_near, gpu_near, words_near);
        for (i, &w) in got_near[..COMMITTED_WORDS].iter().enumerate() {
            assert_eq!(w, expected_near_end(i), "near-end committed word mismatch at index {i}");
        }
        assert!(
            got_near[COMMITTED_WORDS..].iter().all(|&w| w == 0),
            "bytes past uncommitted cell boundary must be zero-filled"
        );

        // 3. Small (< 64 KiB) registered title buffer: aligned and unaligned offsets
        //    must both hit BUFFERS (clamped to remaining length) without touching LOOSE.
        let reg_start = (cell0 + 0x1_0000) as u64;
        let reg_len = PAGE as u64;
        crate::shadow::register(0x2024_d001, reg_start, reg_len);

        let list2 = host.new_list().expect("host list 2");
        let (gpu_reg_aligned, len_reg_aligned) =
            root_view_len(&list2, reg_start, false).expect("aligned registered root CBV");
        assert_eq!(gpu_reg_aligned % 256, 0);
        assert_eq!(len_reg_aligned, Some(reg_len));
        if !is_grow {
            assert_eq!(crate::shadow::loose_covering(reg_start), None);
        }
        let got_reg = run_readback(&list2, gpu_reg_aligned, (reg_len / 4) as usize);
        assert_eq!(got_reg[0], 0xa300_0000);
        assert_eq!(got_reg[1023], 0xa300_0000 + 1023);

        let list3 = host.new_list().expect("host list 3");
        let (gpu_reg_unaligned, len_reg_unaligned) =
            root_view_len(&list3, reg_start + 0x20, false).expect("unaligned registered root CBV");
        assert_eq!(gpu_reg_unaligned % 256, 0);
        assert_eq!(len_reg_unaligned, None);
        if !is_grow {
            assert_eq!(crate::shadow::loose_covering(reg_start + 0x20), None);
        }
        let got_reg_unaligned = run_readback(&list3, gpu_reg_unaligned, ((reg_len - 0x20) / 4) as usize);
        assert_eq!(got_reg_unaligned[0], 0xa300_0000 + 8);
        assert_eq!(got_reg_unaligned[1015], 0xa300_0000 + 1023);

        crate::shadow::unregister(0x2024_d001, reg_start);

        // 4. Aligned loose root CBV starting 256 bytes before the 4 MiB cell boundary:
        //    binds directly through the shared `shadow::find(_, 0)` loose window,
        //    and bounds GPU loads strictly to the bytes left in that window
        //    (e.g. 64 dwords = 256 B under `XORCIST_WINDOW_REACH_KB=0`).
        let aligned_loose = (cell1 - 256) as u64;
        let uav_shadow = crate::shadow::find(aligned_loose, 0).expect("shared loose window");
        let expected_aligned_len = uav_shadow.left(aligned_loose).min(crate::shadow::ROOT_CBV_LEN);
        let list4 = host.new_list().expect("host list 4");
        let (gpu_aligned_loose, len_aligned_loose) =
            root_view_len(&list4, aligned_loose, false).expect("aligned loose root CBV");
        assert_eq!(gpu_aligned_loose, uav_shadow.gpu(aligned_loose));
        assert_eq!(gpu_aligned_loose % 256, 0);
        assert_eq!(len_aligned_loose, Some(expected_aligned_len));
        let words_aligned = READ_WORDS.min((expected_aligned_len / 4) as usize);
        let got_aligned_loose = run_readback(&list4, gpu_aligned_loose, words_aligned);
        // `aligned_loose = cell1 - 256` starts at word index `(PAGE - 256 - UNALIGNED_OFF) / 4` of `s1`.
        let word_start = (PAGE - 256 - UNALIGNED_OFF) / 4;
        for i in 0..64 {
            assert_eq!(
                got_aligned_loose[i],
                expected_near_end(word_start + i),
                "aligned boundary CBV mismatch at word {i}"
            );
        }
        assert!(
            got_aligned_loose[64..].iter().all(|&w| w == 0),
            "bytes past uncommitted cell1 boundary must be zero-filled"
        );

        if !is_grow {
            let address = (boundary - 256) as u64;
            let finite = crate::shadow::find(address, 512).expect("finite loose window");
            let overlapping = crate::shadow::find(address + 32, 448).expect("overlapping finite view");
            assert!(std::sync::Arc::ptr_eq(&finite, &overlapping));
            let list = host.new_list().expect("finite window list");
            finite.refresh(&list, address, 512);
            let got = run_readback(&list, finite.gpu(address), 128);
            let expected: Vec<_> = (0..64).map(|i| 0xb400_0000 + i).chain((0..64).map(|i| 0xa300_0000 + i)).collect();
            assert_eq!(got, expected);
            let (start, bytes) = finite.span();
            crate::shadow::remove_loose_for_test(start, bytes);
        }

        // Clean up the test's own LOOSE window(s) and free virtual memory.
        let (win_start, win_len) = uav_shadow.span();
        drop(uav_shadow);
        crate::shadow::remove_loose_for_test(win_start, win_len);
        if let Some((s, l)) = crate::shadow::loose_covering(unaligned as u64) {
            crate::shadow::remove_loose_for_test(s, l);
        }
        // SAFETY: `base` came from `VirtualAlloc` and all GPU work has completed.
        unsafe {
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
        }
    }
}
