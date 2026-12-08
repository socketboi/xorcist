//! Physical-page aliasing for transient render targets, depth buffers, and UAV
//! textures (`VICTORY_ALIAS_TARGETS=1`).
//!
//! Xbox Series X fits all transient render-graph targets (G-buffers, shadow
//! maps, compute scratch UAVs) inside a single 710 MiB physical page pool
//! (`XMemAllocatePhysicalPages` + `XMemMapPhysicalPages`), aliasing non-overlapping
//! pass lifetimes onto the same 64 KiB physical pages across distinct VAs.
//!
//! Without aliasing, each transient VA allocates an independent host
//! `CreateCommittedResource`, inflating 710 MiB to 1.5–3.1 GiB of local VRAM.
//! On D3D12 Heap Tier 2 + Tiled Resources Tier 2+ GPUs (all modern NVIDIA GPUs),
//! this module backs aliased transient targets with `CreateReservedResource`
//! mapped 1:1 onto lazy 16 MiB Tier-2 `ID3D12Heap` chunks indexed by the title's
//! physical `(section, page_index)`, matching console VRAM usage while emitting
//! D3D12 aliasing barriers on write transitions.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::Host;
use crate::inplace::SectionIdentity;

mod gpu_tiles;
use gpu_tiles::{GpuTileLayout, TileTarget, resource_regions};
#[cfg(test)]
use gpu_tiles::VirtualTiles;

/// Standard D3D12 tiled-resource tile size (matches Xbox 64 KiB physical pages).
const TILE_BYTES: u64 = 64 << 10;
/// Tiles per lazy heap chunk (16 MiB).
const CHUNK_TILES: u32 = 256;
const CHUNK_BYTES: u64 = CHUNK_TILES as u64 * TILE_BYTES;
/// Overflow tiles per private chunk (4 MiB) for minor PC vs console pitch padding.
const OVERFLOW_CHUNK_TILES: u32 = 64;
const MAX_OVERFLOW_TILES: usize = 32;
/// Ignore giant streaming pools (> 2 GiB); only alias transient target pools.
const MAX_SECTION_BYTES: u64 = 2 << 30;

/// Stats: aliased textures created, virtual bytes saved (sum of their nominal sizes),
/// physical heap bytes allocated, overflow tiles used, fallback count.
static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const ST_COUNT: usize = 0;
const ST_VIRTUAL: usize = 1;
const ST_PHYSICAL: usize = 2;
const ST_OVERFLOW: usize = 3;
const ST_FALLBACK: usize = 4;

/// `VICTORY_ALIAS_TARGETS`: 0 off (the default: mode 1 left block
/// artifacts), 1 the first aliasing as it was, 2 the strict mode
/// ([`strict`]).
pub(crate) fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_ALIAS_TARGETS").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

/// Whether physical-page transient RT aliasing is enabled (off by default:
/// it left block artifacts; `VICTORY_ALIAS_TARGETS=1` or `=2` turns it on).
pub(crate) fn on() -> bool {
    mode() != 0
}

/// `VICTORY_ALIAS_TARGETS=2`, what mode 1 lacked against D3D12's rules for
/// reserved resources whose tiles another resource used:
/// - every activation (the first write of a resource, or a write after
///   another resource wrote or used any of its tiles) is an aliasing
///   barrier followed by `DiscardResource`, recorded after the barriers of
///   the batch it belongs to (D3D12: a render target or depth texture must
///   be cleared, discarded or copied to whole after its tiles were another
///   resource's; mode 1 only put the barrier, and its compression metadata
///   was the other resource's); no discard where the write is a clear of
///   every texel (that is the initialisation) or the texture has unordered
///   access only (D3D12 asks nothing of it but the barrier);
/// - a resource read first in a list and written later is checked for
///   activation too (mode 1 checked only lists whose first use was a write,
///   and left such a write without any barrier);
/// - only pages the title's texture holds whole are shared: the 64 KiB
///   page its first byte lies in, if it starts inside a page, and the page
///   its last byte lies in, if it ends inside one, hold another texture's
///   bytes too on the console; on the host a tile is all or nothing, so
///   those get a tile of their own;
/// - textures refused: a texture whose pages repeat (a tile of the host
///   texture would alias another of its own), one whose tiles the mapping
///   plan does not cover exactly once (planes, packed tails); a depth
///   texture the title also writes through unordered access only with
///   `VICTORY_ALIAS_DEPTH_TWINS=0` ([`depth_twins`]);
/// - the heaps stay alive as long as a texture is mapped onto them (mode 1
///   let them go when the title let its section go);
/// - a texture read back to title memory when the list closes is not read
///   if another texture wrote its tiles after it in the list.
pub(crate) fn strict() -> bool {
    mode() == 2
}

/// Mode 2: a depth texture the title also writes through unordered access
/// (whose colour twin the shaders write) is aliased too. Its twin copies
/// are uses of it in GPU order, as the title's: the twin is copied into it
/// right after the draw or dispatch that wrote the twin (where the console
/// wrote the depth texture), a write of it that takes its pages back (an
/// activation first if another texture took them); the copies the other
/// way read it where the title's use is; those its list's prelude makes
/// are judged at the list's submission, ahead of the list. (It used to be
/// copied when the list closed, after passes the list recorded later may
/// have taken its tiles: refused.) `VICTORY_ALIAS_DEPTH_TWINS=0` refuses
/// them as before.
pub(crate) fn depth_twins() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    strict() && *ON.get_or_init(|| std::env::var("VICTORY_ALIAS_DEPTH_TWINS").as_deref() != Ok("0"))
}

/// `VICTORY_ALIAS_CHECK`: 0 off; `1` checks one aliased texture in
/// [`CHECK_SAMPLE`]; `all` every one. A use of a checked texture whose
/// tiles another texture wrote since it was last written is a warning
/// naming both ([`read_conflict`]). Mode 2 counts such uses of every
/// aliased texture without it (the 600-frame line, [`report`]): reads in
/// the list's order as recorded, the rest at the list's submission, in the
/// order the card runs lists (the check used to look at the table of
/// owners while lists were translated, several at once on threads of ours,
/// and found writes of lists that run after the one it checked).
pub(crate) fn check() -> u64 {
    static CHECK: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CHECK.get_or_init(|| match std::env::var("VICTORY_ALIAS_CHECK").as_deref() {
        Ok("1") => CHECK_SAMPLE,
        Ok("all") => 1,
        _ => 0,
    })
}

/// One aliased texture in this many is checked with `VICTORY_ALIAS_CHECK=1`.
const CHECK_SAMPLE: u64 = 4;

/// What made a use of an aliased texture, for the conflict counts: a read
/// whose tiles hold another texture's writes is only a real read if a
/// shader or a copy reads it; a title barrier to a read state reads nothing.
///
/// Who made it decides what such a read is ([`read_conflict`]): a use the
/// title made (a binding, a title copy, resolve or clear) runs where the
/// console runs it (one host queue, in the title's order, its waits kept),
/// on the very pages the console uses (the title's own); a read of pages
/// another texture of the title took then finds that texture's bytes on
/// the console as well: the title's own aliasing, a read the title does
/// not use (a stale descriptor in a slot the shader declares). A use the
/// layer makes ([`Via::Layer`]) has no console counterpart at that point:
/// that is a hazard of ours.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Via {
    /// A title barrier (`ResourceBarrier`): a state change, no texel read
    /// or written by it.
    Barrier = 0,
    /// A draw or dispatch binds it in a slot its shaders declare (shader
    /// resource or unordered access), or as its render target or depth.
    Bind = 1,
    /// The title's copies, resolves and clears.
    Other = 2,
    /// The layer's own uses, which the console does not make there: the
    /// upscaler's inputs and output, the ambient pass, the mirror light,
    /// the copies that stand in for a view in another format.
    Layer = 3,
    /// A read through a table slot the shader declares that the sampled
    /// marks (`VICTORY_SAMPLED_MARKS=1`) show no shader sampled for
    /// [`IDLE_FRAMES`] frames: a descriptor left there, not a read.
    Idle = 4,
}

impl Via {
    fn name(self) -> &'static str {
        match self {
            Via::Barrier => "a title barrier",
            Via::Bind => "a draw's binding",
            Via::Other => "a title copy, resolve or clear",
            Via::Layer => "the layer's own use",
            Via::Idle => "a slot no shader sampled lately",
        }
    }

    fn from_bits(bits: u64) -> Self {
        match bits & 7 {
            0 => Via::Barrier,
            1 => Via::Bind,
            3 => Via::Layer,
            4 => Via::Idle,
            _ => Via::Other,
        }
    }
}

/// Which of the layer's own uses ([`Via::Layer`]) a use is: the 600-frame
/// line counts the layer's reads that found another texture's writes in
/// their tiles by site ([`report`]), and the self-check names it
/// ([`read_conflict`]).
///
/// Two kinds of site: those that stand in for a read the title makes at
/// that very place in its list ([`Site::stands_in`]: the upscaler that
/// replaces the title's FidelityFX dispatch reads the dispatch's own
/// inputs, the copies that give a view the bytes the title reads through
/// it, the twin copies that carry out the title's own uses of a depth
/// texture), whose reads are where the console's are; and the layer's own
/// reads with no console counterpart there (the ambient pass, the mirror
/// light, frame generation's present, the interface-less copy), which must
/// never read tiles another texture took: they read an aliased texture
/// only while it provably still holds them (`crate::host::HostList::layer_may_read`: in this list the texture's own last use with nothing on
/// its pages since), else they are held back and counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Site {
    /// No site named: a title use, or a layer use not told apart.
    Unnamed = 0,
    /// DLSS or DLAA, recorded where the title's FidelityFX dispatch is,
    /// reading that dispatch's inputs (colour, depth, motion, exposure,
    /// reactive mask).
    Dlss = 1,
    /// The PC FidelityFX dispatch or the fallback upscaler in its place.
    HostUpscale = 2,
    /// Frame generation's copies of depth and motion vectors, made where
    /// the upscaling is (`VICTORY_FRAMEGEN_SNAPSHOT=1`, and always for
    /// aliased inputs in mode 2).
    FgSnapshot = 3,
    /// Frame generation reading the upscaling's depth and motion vectors
    /// themselves at the present (no snapshot): checked at the present.
    FgPresent = 4,
    /// The copy of the presented texture without the interface (frame
    /// generation), before the interface composite.
    HudCopy = 5,
    /// Other work of the layer's in the title's list (`crate::list::external`).
    External = 6,
    /// The stand-in for the indirect light reading the picture's depth.
    Ambient = 7,
    /// The mirror view's light reading the view's colour.
    MirrorLight = 8,
    /// The copy that gives a view in another format a texture's texels.
    FormatAlias = 9,
    /// A view's first copy from the texture it was made from.
    Seed = 10,
    /// A texture copied back to title memory as its list closes.
    ReadBack = 11,
    /// The copies between a depth texture and its colour twin.
    Twin = 12,
}

const SITES: usize = 13;
const SITE_NAMES: [&str; SITES] = [
    "unnamed",
    "dlss",
    "host-upscale",
    "fg-snapshot",
    "fg-present",
    "hud-copy",
    "external",
    "ambient",
    "mirror-light",
    "format-alias",
    "seed",
    "read-back",
    "twin",
];

impl Site {
    fn name(self) -> &'static str {
        SITE_NAMES[self as usize]
    }

    fn from_index(i: usize) -> Self {
        match i {
            1 => Site::Dlss,
            2 => Site::HostUpscale,
            3 => Site::FgSnapshot,
            4 => Site::FgPresent,
            5 => Site::HudCopy,
            6 => Site::External,
            7 => Site::Ambient,
            8 => Site::MirrorLight,
            9 => Site::FormatAlias,
            10 => Site::Seed,
            11 => Site::ReadBack,
            12 => Site::Twin,
            _ => Site::Unnamed,
        }
    }

    /// The site reads what the title reads at that place of its list:
    /// the console reads the same tiles there.
    fn stands_in(self) -> bool {
        matches!(
            self,
            Site::Dlss | Site::HostUpscale | Site::FgSnapshot | Site::FormatAlias | Site::Seed | Site::Twin
        )
    }
}

/// Counts of the layer's reads by site ([`Site`]): rows [`SITE_HAZARD`]
/// (no title read vouches for what it read), [`SITE_STAND_IN`] (it stands
/// in for the title's read there), [`SITE_VOUCHED`] (the title itself used
/// those very tiles earlier in the list, nothing touched them since: it
/// read what the title did), and [`SITE_HELD`] (not made: the texture's
/// tiles could not be shown to be its own).
static SITE_COUNTS: [[AtomicU64; SITES]; 4] = [const { [const { AtomicU64::new(0) }; SITES] }; 4];
const SITE_HAZARD: usize = 0;
const SITE_STAND_IN: usize = 1;
const SITE_VOUCHED: usize = 2;
const SITE_HELD: usize = 3;
const SITE_ROWS: [&str; 4] = ["hazard", "stand-in", "vouched", "held"];

/// A read of the layer's at `site` not made: the aliased texture's tiles
/// could not be shown to hold it still.
pub(crate) fn held(site: Site) {
    SITE_COUNTS[SITE_HELD][site as usize].fetch_add(1, Ordering::Relaxed);
}

/// The per-site counts since the last call, as `"site: row n, ..."`
/// (nonzero only), and the hazards among them.
fn take_site_counts() -> (String, u64) {
    let mut parts = Vec::new();
    let mut hazards = 0;
    for site in 0..SITES {
        let counts: Vec<u64> = (0..4).map(|row| SITE_COUNTS[row][site].swap(0, Ordering::Relaxed)).collect();
        hazards += counts[SITE_HAZARD];
        let said: Vec<String> = counts
            .iter()
            .zip(SITE_ROWS)
            .filter(|(n, _)| **n > 0)
            .map(|(n, row)| format!("{row} {n}"))
            .collect();
        if !said.is_empty() {
            parts.push(format!("{}: {}", SITE_NAMES[site], said.join(" ")));
        }
    }
    (if parts.is_empty() { "none".to_owned() } else { parts.join(", ") }, hazards)
}

/// Frames a table slot must have gone unsampled for its read to count as
/// [`Via::Idle`] (the marks are read back every 2 to 30 frames).
const IDLE_FRAMES: u64 = 120;

thread_local! {
    /// The [`Via`] of the uses [`crate::host::HostList::transition`]
    /// records on this thread now ([`via`]).
    static VIA: std::cell::Cell<Via> = const { std::cell::Cell::new(Via::Other) };
    /// The view heap slot a draw's table entry is read through now
    /// ([`in_slot`]), for [`Via::Idle`].
    static SLOT: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    /// Whether the use recorded now is a write that sets every texel of
    /// the texture ([`whole_init`]).
    static INIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The [`Site`] of the layer's uses recorded on this thread now ([`layer`]).
    static SITE: std::cell::Cell<Site> = const { std::cell::Cell::new(Site::Unnamed) };
}

/// Runs `f` with the uses it records counted as the layer's own
/// ([`Via::Layer`]) at `site`.
pub(crate) fn layer<R>(site: Site, f: impl FnOnce() -> R) -> R {
    struct Back(Site);
    impl Drop for Back {
        fn drop(&mut self) {
            SITE.set(self.0);
        }
    }
    let _back = Back(SITE.replace(site));
    via(Via::Layer, f)
}

/// The [`Site`] of a use recorded on this thread now ([`Site::Unnamed`]
/// unless it is the layer's, [`layer`]).
pub(crate) fn current_site() -> Site {
    if VIA.get() == Via::Layer { SITE.get() } else { Site::Unnamed }
}

/// Runs `f` (a draw's table entry made readable) with its uses read
/// through view heap slot `index`: a read the sampled marks show unsampled
/// is [`Via::Idle`].
pub(crate) fn in_slot<R>(index: u32, f: impl FnOnce() -> R) -> R {
    struct Back(Option<u32>);
    impl Drop for Back {
        fn drop(&mut self) {
            SLOT.set(self.0);
        }
    }
    let _back = Back(SLOT.replace(Some(index)));
    f()
}

/// Runs `f` with the write it records counted as one that sets every texel
/// (`whole`: a clear without rectangles of a one-level, one-layer texture,
/// both planes of a depth-stencil one): the D3D12 initialisation of a
/// render target or depth texture whose tiles were another's, so its
/// activation needs no discard ([`record_activation`]).
pub(crate) fn whole_init<R>(whole: bool, f: impl FnOnce() -> R) -> R {
    struct Back(bool);
    impl Drop for Back {
        fn drop(&mut self) {
            INIT.set(self.0);
        }
    }
    let _back = Back(INIT.replace(whole));
    f()
}

/// Whether the use recorded on this thread now sets every texel ([`whole_init`]).
pub(crate) fn current_init() -> bool {
    INIT.get()
}

thread_local! {
    /// Whether the transitions recorded on this thread now put a texture
    /// back in the state it had ([`restoring`]).
    static RESTORE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f`, whose transitions only put a texture back in the state it
/// had before the layer's copy of it (a write state the draw that binds it
/// asked for earlier): no use, neither read nor write, of its tiles. (A
/// move back to a target or unordered state counted as a write took the
/// texture's tiles back, an activation with a discard, where nothing was
/// written.)
pub(crate) fn restoring<R>(f: impl FnOnce() -> R) -> R {
    struct Back(bool);
    impl Drop for Back {
        fn drop(&mut self) {
            RESTORE.set(self.0);
        }
    }
    let _back = Back(RESTORE.replace(true));
    f()
}

/// Whether the transitions recorded on this thread now are [`restoring`] ones.
pub(crate) fn is_restoring() -> bool {
    RESTORE.get()
}

/// Whether a view of `texture` with no rectangles covers every texel: a
/// 2D texture of one level and one layer (a clear of such a view is the
/// whole of it).
pub(crate) fn whole_one_level(texture: &ID3D12Resource) -> bool {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    whole_desc(&d)
}

fn whole_desc(d: &D3D12_RESOURCE_DESC) -> bool {
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.MipLevels == 1 && d.DepthOrArraySize == 1 && d.SampleDesc.Count <= 1
}

/// Whether `texture`'s format has a stencil plane (a clear of depth alone
/// leaves it as it was).
pub(crate) fn has_stencil(texture: &ID3D12Resource) -> bool {
    // SAFETY: a live resource.
    stencil_format(unsafe { texture.GetDesc() }.Format.0)
}

/// R32G8X24 and R24G8, typeless, depth or plane views.
fn stencil_format(format: i32) -> bool {
    matches!(format, 19..=22 | 44..=47)
}

/// The [`Via`] of a use with `wanted_state` recorded on this thread now:
/// [`current_via`], a read by a binding through a table slot that the
/// sampled marks show unsampled made [`Via::Idle`] ([`idle_demoted`]).
pub(crate) fn use_via(wanted_state: u32) -> Via {
    let via = current_via();
    let is_write = wanted_state & WRITE_STATES != 0;
    if via != Via::Bind || is_write {
        return via;
    }
    let sampled = SLOT.get().and_then(|index| crate::sampled::sampled_lately(index, IDLE_FRAMES));
    idle_demoted(via, is_write, sampled)
}

/// A read by a binding (`via`) through a slot the marks say no shader
/// sampled lately (`sampled`: `Some(false)`) is [`Via::Idle`]; unknown
/// marks (off, none read back yet) leave it a read. Writes never are.
fn idle_demoted(via: Via, is_write: bool, sampled: Option<bool>) -> Via {
    if via == Via::Bind && !is_write && sampled == Some(false) { Via::Idle } else { via }
}

/// Runs `f` with the uses it records counted as made by `how`.
pub(crate) fn via<R>(how: Via, f: impl FnOnce() -> R) -> R {
    /// Puts the thread's [`Via`] back, also if `f` unwinds.
    struct Back(Via);
    impl Drop for Back {
        fn drop(&mut self) {
            VIA.set(self.0);
        }
    }
    let _back = Back(VIA.replace(how));
    f()
}

/// The [`Via`] of a use recorded on this thread now.
pub(crate) fn current_via() -> Via {
    VIA.get()
}

/// Whether the texture of `serial` is one [`check`] checks.
pub(crate) fn checked(serial: u64) -> bool {
    let every = check();
    every != 0 && serial.is_multiple_of(every)
}

/// Why a texture got no aliased tiles: counted, and said every 600 frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// Multisampled, a buffer, a 1D texture, or a volume without tier 3.
    Shape,
    /// Its memory is not a view of a section, or no page of it is shown twice.
    NotShared,
    /// The section is too large or empty.
    Section,
    /// `CreateReservedResource` or `GetResourceTiling` failed.
    Create,
    /// Needs more tiles of its own than [`MAX_OVERFLOW_TILES`].
    Overflow,
    /// A page shows up twice inside it (mode 2).
    RepeatedPage,
    /// The mapping plan does not cover every tile exactly once.
    Coverage,
    /// A depth texture with a colour twin (mode 2).
    DepthTwin,
    /// Its range lies inside one page shared at both ends (mode 2).
    Boundary,
    /// No heap chunk or no tile mapping.
    Heap,
    /// Its memory is a view of a section, but no page of it is shown in a
    /// second view (yet) when it is made: [`NotShared`](Refusal::NotShared)
    /// told apart; aliased anyway with `VICTORY_ALIAS_SINGLE_VIEW=1`.
    SingleView,
    /// Every page of it lies in a view of a physical section, but of two
    /// sections or more: [`NotShared`](Refusal::NotShared) told apart (the
    /// rest of those: memory in no view, the title's own, which no other
    /// texture shares on the console either).
    TwoSections,
}

const REFUSALS: usize = 12;
const REFUSAL_NAMES: [&str; REFUSALS] = [
    "shape",
    "not-shared",
    "section",
    "create",
    "overflow",
    "repeated-page",
    "coverage",
    "depth-twin",
    "boundary",
    "heap",
    "single-view",
    "two-sections",
];
static REFUSED: [AtomicU64; REFUSALS] = [const { AtomicU64::new(0) }; REFUSALS];
/// The title's bytes of the textures refused, by reason.
static REFUSED_BYTES: [AtomicU64; REFUSALS] = [const { AtomicU64::new(0) }; REFUSALS];

/// Counts a texture of `bytes` (the title's) that got no aliased tiles.
pub(crate) fn refuse(why: Refusal, bytes: u64) {
    REFUSED[why as usize].fetch_add(1, Ordering::Relaxed);
    REFUSED_BYTES[why as usize].fetch_add(bytes, Ordering::Relaxed);
}

/// `VICTORY_ALIAS_SINGLE_VIEW=1` (mode 2, off by default): a texture whose
/// memory is a view of a section gets tiles of the section's heaps even if
/// no page of it is shown in a second view when it is made. A view the
/// title maps later onto the same pages then shares them; until then it
/// costs what a texture of its own does (heap chunks are made as needed).
pub(crate) fn single_view() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_ALIAS_SINGLE_VIEW").as_deref() == Ok("1"))
}

/// Activations, by where they were recorded, and what followed them.
static EVENTS: [AtomicU64; 19] = [const { AtomicU64::new(0) }; 19];
const EV_IN_LIST: usize = 0;
const EV_PRELUDE: usize = 1;
const EV_DISCARDS: usize = 2;
/// Activations of a render target or depth texture with no discard
/// possible (none of those flags: never, as the shapes go).
const EV_NO_INIT: usize = 3;
const EV_LATE_SKIPPED: usize = 4;
/// Uses that found another texture's writes in their tiles, by [`Via`] of
/// the use: in the list's own order, or against what the lists submitted
/// before it wrote, at its submission. Title uses of title writes: a
/// barrier, a binding, a title copy; then slots unsampled, and the
/// hazards, the layer's reads and title reads of what the layer wrote.
const EV_CONFLICT_BARRIER: usize = 5;
const EV_CONFLICT_BIND: usize = 6;
const EV_CONFLICT_OTHER: usize = 7;
const EV_BOUNDARY_TILES: usize = 8;
/// Textures aliased with no page shown twice (`VICTORY_ALIAS_SINGLE_VIEW=1`).
const EV_SINGLE_VIEW: usize = 9;
/// Title conflicts (binding or title copy) whose tiles a write by a
/// binding took (the rest: by a title barrier or a title copy or clear).
const EV_CONFLICT_BOUND_WRITER: usize = 10;
const EV_CONFLICT_IDLE: usize = 11;
const EV_CONFLICT_LAYER_READ: usize = 12;
const EV_CONFLICT_LAYER_WRITER: usize = 13;
/// Activations of textures with unordered access only: the aliasing
/// barrier alone (D3D12 asks a discard, clear or copy of render targets
/// and depth textures only).
const EV_UAV_ONLY: usize = 14;
/// Activations whose first write is a clear of every texel: the clear is
/// the initialisation, no discard.
const EV_INIT_BY_CLEAR: usize = 15;
/// Writes of the layer's into a texture whose pages another took since
/// its last write ([`ListAliasTracker::resolve_prelude_init`]).
const EV_LAYER_REVIVALS: usize = 16;
/// The layer's reads that found another texture's writes where they stand
/// in for the title's read there ([`Site::stands_in`]), and where the
/// title's own use of the same tiles earlier in the list vouches for them:
/// both read what the console reads there.
const EV_CONFLICT_LAYER_STAND_IN: usize = 17;
const EV_CONFLICT_LAYER_VOUCHED: usize = 18;
/// Aliased textures alive and the bytes their host layouts span.
static ALIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Physical local VRAM bytes currently held by aliased RT heap chunks.
pub(crate) fn allocated_bytes() -> u64 {
    STATS[ST_PHYSICAL].load(Ordering::Relaxed)
}

/// Hardware support: `(heap_tier_2, tiled_tier)`.
fn tiers(device: &ID3D12Device) -> (bool, i32) {
    static TIERS: std::sync::OnceLock<(bool, i32)> = std::sync::OnceLock::new();
    *TIERS.get_or_init(|| {
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: plain capability query into struct of matching size.
        let ok = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut opts).cast(),
                std::mem::size_of_val(&opts) as u32,
            )
        }
        .is_ok();
        let heap2 = ok && opts.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0;
        let tiled = if ok { opts.TiledResourcesTier.0 } else { 0 };
        tracing::info!(
            enabled = on(),
            heap_tier = opts.ResourceHeapTier.0,
            tiled_tier = tiled,
            supported = heap2 && tiled >= D3D12_TILED_RESOURCES_TIER_2.0,
            "physical-page transient RT aliasing (VICTORY_ALIAS_TARGETS=0: off)"
        );
        (heap2, tiled)
    })
}

struct HeapChunk {
    heap: ID3D12Heap,
}

// SAFETY: `ID3D12Heap` is free-threaded in D3D12.
unsafe impl Send for HeapChunk {}
// SAFETY: shared access can only use the free-threaded heap interface.
unsafe impl Sync for HeapChunk {}

impl HeapChunk {
    fn new(heap: ID3D12Heap) -> Self {
        STATS[ST_PHYSICAL].fetch_add(CHUNK_BYTES, Ordering::Relaxed);
        Self { heap }
    }
}

impl Drop for HeapChunk {
    fn drop(&mut self) {
        STATS[ST_PHYSICAL].fetch_sub(CHUNK_BYTES, Ordering::Relaxed);
    }
}

struct OverflowSlots {
    chunks: usize,
    next_tile: u32,
    free: Vec<(usize, u32)>,
}

impl OverflowSlots {
    fn new() -> Self {
        Self { chunks: 0, next_tile: OVERFLOW_CHUNK_TILES, free: Vec::new() }
    }

    fn pop_free(&mut self) -> Option<(usize, u32)> {
        self.free.pop()
    }

    fn needs_chunk(&self) -> bool {
        self.next_tile >= OVERFLOW_CHUNK_TILES
    }

    fn push_chunk(&mut self) {
        self.chunks += 1;
        self.next_tile = 0;
    }

    fn take_fresh(&mut self) -> (usize, u32) {
        let tile = self.next_tile;
        self.next_tile += 1;
        (self.chunks - 1, tile)
    }

    fn release(&mut self, tiles: &mut Vec<(usize, u32)>) {
        self.free.append(tiles);
    }
}

struct OverflowPool {
    heaps: Vec<ID3D12Heap>,
    slots: OverflowSlots,
}

// SAFETY: `ID3D12Heap` is free-threaded in D3D12.
unsafe impl Send for OverflowPool {}

/// RAII lease of overflow tiles from [`OverflowPool`]. Returned to the pool's
/// free list when the owning `HostTexture` drops (after GPU fence retirement)
/// or if [`try_create`] fails before constructing a `HostTexture`.
/// It holds the section heap chunks that back the texture's tiles and keeps
/// those physical bytes charged while a recorded list can still use them.
pub(crate) struct OverflowLease {
    tiles: Vec<(usize, u32)>,
    section_chunks: Vec<Arc<HeapChunk>>,
}

impl Drop for OverflowLease {
    fn drop(&mut self) {
        if !self.tiles.is_empty() {
            release_overflow_tiles(&mut self.tiles);
        }
    }
}

/// D3D12 states that write into an aliased render target, depth buffer, or UAV:
/// `RENDER_TARGET | UNORDERED_ACCESS | DEPTH_WRITE | COPY_DEST | RESOLVE_DEST`.
pub(crate) const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x400 | 0x1000;

/// Physical pages mapped into an aliased reserved texture, sorted and
/// coalesced into disjoint `(start_page, count)` runs inside `section`.
#[derive(Clone, Debug)]
pub(crate) struct AliasFootprint {
    section: SectionIdentity,
    orders: Arc<crate::gpu_va::PhysicalOrders>,
    pub(crate) ranges: Vec<(u32, u32)>,
    /// Physical page at each native texture tile index. A private tile
    /// has no guest page and cannot prove that two representations alias.
    tile_pages: std::sync::Arc<[Option<u32>]>,
    /// The bytes the host texture's tiles span (shared and its own).
    pub(crate) host_bytes: u64,
}

impl AliasFootprint {
    fn new(section: SectionIdentity, tile_pages: Arc<[Option<u32>]>, orders: Arc<crate::gpu_va::PhysicalOrders>) -> Self {
        let mut sorted: Vec<_> = tile_pages.iter().flatten().copied().collect();
        sorted.sort_unstable();
        sorted.dedup();
        Self { section, orders, ranges: coalesce_runs(&sorted), tile_pages, host_bytes: 0 }
    }

    fn same_tile_bindings(&self, other: &Self) -> bool {
        self.section == other.section
            && self.tile_pages == other.tile_pages
            && self.all_tiles_shared()
    }

    fn all_tiles_shared(&self) -> bool {
        !self.tile_pages.is_empty() && self.tile_pages.iter().all(Option::is_some)
    }

    /// Every page of it, in order.
    fn pages(&self) -> impl Iterator<Item = u32> + '_ {
        self.ranges.iter().flat_map(|&(s, c)| s..s.saturating_add(c))
    }
}

/// Process-wide physical-page write ownership table across command-list
/// submissions. Maps each physical `(section, page)` to the `HostTexture::serial`
/// of the last aliased resource written there (`0` = never written), with
/// the [`Via`] of that write in the top bits ([`VIA_SHIFT`]).
#[derive(Default)]
pub(crate) struct OwnerTable {
    sections: HashMap<SectionIdentity, SectionOwners>,
    next_generation: u64,
    // HostTexture::drop can re-enter STATE. Drain after releasing the lock.
    retired_depth: Vec<DepthSource>,
}

#[derive(Default)]
struct SectionOwners {
    owners: Vec<Owner>,
    depth_candidates: HashMap<u64, std::sync::Weak<crate::resource::HostTexture>>,
    // The last representation remains usable until its physical pages are
    // superseded or the section retires, even after guest Release.
    depth_sources: HashMap<u64, DepthSource>,
}

struct DepthSource {
    texture: Arc<crate::resource::HostTexture>,
    pages: usize,
}

#[derive(Clone, Copy, Default)]
struct Owner {
    entry: u64,
    generation: u64,
}

/// Where an owner's [`Via`] sits in an [`OwnerTable`] entry (three bits).
const VIA_SHIFT: u32 = 61;
const SERIAL_MASK: u64 = (1 << VIA_SHIFT) - 1;

/// The serial of an [`OwnerTable`] entry.
fn who(entry: u64) -> u64 {
    entry & SERIAL_MASK
}

impl OwnerTable {
    /// Whether writing `serial` over `fp` overlaps any page currently owned by
    /// a different aliased resource.
    pub(crate) fn needs_barrier(&self, fp: &AliasFootprint, serial: u64) -> bool {
        let Some(owners) = self.sections.get(&fp.section).map(|section| &section.owners) else {
            return false;
        };
        for &(start, count) in &fp.ranges {
            let lo = start as usize;
            let hi = lo.saturating_add(count as usize).min(owners.len());
            if lo < hi && owners[lo..hi].iter().any(|o| who(o.entry) != 0 && who(o.entry) != serial) {
                return true;
            }
        }
        false
    }

    /// Marks every page of `fp` as currently owned by `serial`.
    #[cfg(test)]
    pub(crate) fn set_owner(&mut self, fp: &AliasFootprint, serial: u64) {
        self.set_owner_via(fp, serial, Via::Other);
    }

    /// As [`OwnerTable::set_owner`], the write made by `via`.
    pub(crate) fn set_owner_via(&mut self, fp: &AliasFootprint, serial: u64, via: Via) {
        let max_end = fp
            .ranges
            .iter()
            .map(|&(s, c)| (s as usize).saturating_add(c as usize))
            .max()
            .unwrap_or(0);
        if max_end == 0 {
            return;
        }
        self.next_generation = self.next_generation.checked_add(1).expect("physical texture generations exhausted");
        let section = self.sections.entry(fp.section).or_default();
        let owners = &mut section.owners;
        if owners.len() < max_end {
            owners.resize(max_end, Owner::default());
        }
        let entry = (serial & SERIAL_MASK) | ((via as u64) << VIA_SHIFT);
        let depth = &mut section.depth_sources;
        if let std::collections::hash_map::Entry::Vacant(slot) = depth.entry(serial)
            && let Some(texture) = section.depth_candidates.get(&serial).and_then(std::sync::Weak::upgrade)
        {
            let pages = fp.pages().filter(|&page| who(owners[page as usize].entry) == serial).count();
            slot.insert(DepthSource { texture, pages });
        }
        let mut added = 0;
        for &(start, count) in &fp.ranges {
            let lo = start as usize;
            let hi = lo.saturating_add(count as usize);
            let range = &mut owners[lo..hi];
            if !depth.is_empty() {
                for previous in range.iter().map(|owner| who(owner.entry)).filter(|&owner| owner != serial) {
                    added += 1;
                    if let std::collections::hash_map::Entry::Occupied(mut held) = depth.entry(previous) {
                        held.get_mut().pages -= 1;
                        if held.get().pages == 0 {
                            self.retired_depth.push(held.remove());
                        }
                    }
                }
            }
            range.fill(Owner { entry, generation: self.next_generation });
        }
        if let Some(current) = depth.get_mut(&serial) {
            current.pages += added;
        }
    }

    /// Mode 2: whether writing `serial` over `fp` is an activation: some page
    /// of it was last written by another resource, or never written (its
    /// tiles hold whatever a texture that lived there left, or nothing a
    /// render target or depth texture may start from).
    pub(crate) fn needs_activation(&self, fp: &AliasFootprint, serial: u64) -> bool {
        let Some(owners) = self.sections.get(&fp.section).map(|section| &section.owners) else {
            return !fp.ranges.is_empty();
        };
        fp.pages().any(|p| owners.get(p as usize).is_none_or(|o| who(o.entry) != serial))
    }

    /// The last writer of `page` of `section` (0: never written).
    #[cfg(test)]
    pub(crate) fn owner(&self, section: SectionIdentity, page: u32) -> u64 {
        who(self.entry(section, page))
    }

    #[cfg(test)]
    fn entry(&self, section: SectionIdentity, page: u32) -> u64 {
        self.sections.get(&section).and_then(|o| o.owners.get(page as usize)).map_or(0, |o| o.entry)
    }

    /// The first page of `ranges` of `section` whose last writer is neither
    /// `serial` nor nobody: that writer and how it wrote.
    fn other_writer(&self, section: SectionIdentity, ranges: &[(u32, u32)], serial: u64) -> Option<(u64, Via)> {
        let owners = &self.sections.get(&section)?.owners;
        for &(start, end) in ranges {
            let lo = (start as usize).min(owners.len());
            let hi = (end as usize).min(owners.len());
            if let Some(o) = owners[lo..hi].iter().find(|o| who(o.entry) != 0 && who(o.entry) != serial) {
                return Some((who(o.entry), Via::from_bits(o.entry >> VIA_SHIFT)));
            }
        }
        None
    }

    /// The prelude's own uses ahead of the list, in order ([`PreludeUse`]):
    /// a read is checked against the owners (a twin copy carries out the
    /// title's use of the depth texture: a title copy's read); a write
    /// takes the pages, and needs an activation first if another texture
    /// (or none) wrote them last.
    fn prelude_uses(&mut self, uses: &[PreludeUse<'_>]) -> (Vec<bool>, Vec<ReadConflict>) {
        let mut activate = Vec::with_capacity(uses.len());
        let mut conflicts = Vec::new();
        for u in uses {
            if u.write {
                activate.push(self.needs_activation(u.footprint, u.serial));
                self.set_owner_via(u.footprint, u.serial, Via::Other);
            } else {
                activate.push(false);
                let ranges: Vec<(u32, u32)> =
                    u.footprint.ranges.iter().map(|&(s, c)| (s, s.saturating_add(c))).collect();
                if let Some((writer, writer_via)) = self.other_writer(u.footprint.section, &ranges, u.serial) {
                    conflicts.push(ReadConflict {
                        serial: u.serial,
                        via: Via::Other,
                        writer,
                        writer_via,
                        at_submission: true,
                        site: Site::Unnamed,
                        vouched: false,
                    });
                }
            }
        }
        (activate, conflicts)
    }

    fn uniform_owner(&self, fp: &AliasFootprint) -> Option<u64> {
        let owners = &self.sections.get(&fp.section)?.owners;
        let mut pages = fp.pages();
        let serial = who(owners.get(pages.next()? as usize)?.entry);
        (serial != 0 && pages.all(|p| owners.get(p as usize).is_some_and(|o| who(o.entry) == serial)))
            .then_some(serial)
    }

    fn generation(&self, fp: &AliasFootprint, serial: u64) -> Option<u64> {
        let owners = &self.sections.get(&fp.section)?.owners;
        fp.pages().try_fold(0, |generation, page| {
            let owner = owners.get(page as usize)?;
            (who(owner.entry) == serial).then_some(generation.max(owner.generation))
        })
    }

    /// Drops all ownership records for a freed physical section.
    pub(crate) fn section_gone(&mut self, section: SectionIdentity) {
        if let Some(owners) = self.sections.remove(&section) {
            self.retired_depth.extend(owners.depth_sources.into_values());
        }
    }
}

/// One half-open physical page interval `[start, end)` touched inside a single
/// command list, tracking the last aliased resource that touched those pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span {
    section: SectionIdentity,
    start: u32,
    end: u32,
    serial: u64,
    /// How it was touched (written: how it was written).
    via: Via,
}

struct FirstWrite<T> {
    serial: u64,
    footprint: AliasFootprint,
    handle: T,
    /// Whether the list writes it (mode 2 also keeps first uses that read).
    wrote: bool,
    /// Its first use is a write that sets every texel ([`whole_init`]):
    /// its activation needs no discard.
    init: bool,
}

struct FinalWrite {
    serial: u64,
    footprint: AliasFootprint,
    via: Via,
}

/// A read of an aliased texture whose pages this list had not written
/// before it: what they hold is the last write of the lists submitted
/// before this one, known only at its submission
/// ([`ListAliasTracker::read_conflicts`]). Lists are translated on several
/// threads at once (`VICTORY_THIN=1`), in no order with their submissions:
/// the table of owners as it is while a list records may hold writes of a
/// list that runs after it, and lack those of one that runs before it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PendingRead {
    serial: u64,
    section: SectionIdentity,
    /// Half-open `[start, end)` page runs.
    ranges: Vec<(u32, u32)>,
    /// The [`Via`]s of the reads, a bit each.
    vias: u8,
    /// The [`Site`]s of the layer's reads among them, a bit each.
    sites: u16,
    /// Every layer read among them was vouched for: the texture's own use
    /// by the title (or its own write) was the last on these pages in the
    /// list ([`ListAliasTracker::held_by`]).
    vouched: bool,
}

/// Reads of one list kept for its submission, at most; past it they are
/// not checked.
const MAX_PENDING_READS: usize = 4096;

/// A use found to read another texture's writes
/// ([`ListAliasTracker::record_use`], [`ListAliasTracker::read_conflicts`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReadConflict {
    /// The texture used.
    pub(crate) serial: u64,
    /// How: a real read if not [`Via::Barrier`].
    pub(crate) via: Via,
    /// The texture whose writes its tiles hold, and how it wrote them.
    pub(crate) writer: u64,
    pub(crate) writer_via: Via,
    /// Found at submission (else in the list's own order).
    pub(crate) at_submission: bool,
    /// For a read of the layer's: its site ([`Site::Unnamed`] otherwise).
    pub(crate) site: Site,
    /// For a read of the layer's: the title's own use of the same tiles
    /// earlier in the list vouches for what it read.
    pub(crate) vouched: bool,
}

/// What [`ListAliasTracker::record_use`] found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Touch {
    /// The caller must activate the texture now (an aliasing barrier, and
    /// in mode 2 a discard).
    pub(crate) activate: bool,
    /// A read of pages another texture wrote earlier in this list.
    pub(crate) conflict: Option<ReadConflict>,
    /// The write that activates it sets every texel: no discard.
    pub(crate) init: bool,
}

/// Per-command-list tracker for aliased transient RTs.
///
/// Tracks physical-page touches during command-list recording so that:
/// - Read-only uses never emit an aliasing barrier (emitting one before a read
///   invalidates render-target/depth metadata and contents under D3D12).
/// - Repeated writes to the same resource with no intervening write/touch by a
///   different alias emit no spurious aliasing barrier.
/// - Intra-list handoffs (another alias touched overlapping pages earlier in the
///   same list, followed by a write to this resource) emit an aliasing barrier
///   immediately inside the list rather than in the prelude.
/// - Cross-list handoffs (this list's first touch of those pages is a write) are
///   checked against the global [`OwnerTable`] at submission time in the prelude.
/// - Reads (when checked) find another texture's writes in their tiles:
///   against this list's writes before them as they are recorded, and for
///   the pages the list had not written, against the owners at its
///   submission, in the order the card runs the lists.
pub(crate) struct ListAliasTracker<T = std::sync::Arc<crate::resource::HostTexture>> {
    touched: Vec<Span>,
    /// As `touched`, for writes only: the last writer of each page.
    written: Vec<Span>,
    prelude_candidates: Vec<FirstWrite<T>>,
    writes: Vec<FinalWrite>,
    /// Reads checked at submission.
    reads: Vec<PendingRead>,
    /// Per page, the texture that touched it last in the list and whether
    /// that texture's uses since its last vouching one (a write, a read by
    /// a title binding or copy) vouch for its texels: [`Via::Other`] yes,
    /// [`Via::Layer`] no ([`ListAliasTracker::held_by`]). Kept with reads
    /// checked only.
    vouch: Vec<Span>,
    /// Mode 2 ([`strict`]).
    strict: bool,
    /// Whether reads are checked (mode 2, or [`check`]).
    check_reads: bool,
}

impl<T> Default for ListAliasTracker<T> {
    fn default() -> Self {
        Self::new(false)
    }
}

impl<T> ListAliasTracker<T> {
    /// An empty tracker; `strict`: mode 2's rules ([`strict`]), reads
    /// checked too.
    pub(crate) fn new(strict: bool) -> Self {
        Self {
            touched: Vec::new(),
            written: Vec::new(),
            prelude_candidates: Vec::new(),
            writes: Vec::new(),
            reads: Vec::new(),
            vouch: Vec::new(),
            strict,
            check_reads: strict,
        }
    }

    /// Reads checked or not, whatever the mode.
    pub(crate) fn with_reads(mut self, on: bool) -> Self {
        self.check_reads = on;
        self
    }
}

impl<T: Clone> ListAliasTracker<T> {
    pub(crate) fn clear(&mut self) {
        self.touched.clear();
        self.written.clear();
        self.prelude_candidates.clear();
        self.writes.clear();
        self.reads.clear();
        self.vouch.clear();
    }

    /// Whether texture `serial` provably holds every page of `fp` now, as
    /// the list records: on each page the last use in this list is its own
    /// and since its last write or title read of it (a binding, a title
    /// copy) no other texture touched the page. A read of the layer's made
    /// then reads what that title use read or wrote: the console's bytes at
    /// that point, whatever the lists before did. A page the list has not
    /// touched, or touched only through uses that vouch for nothing (a
    /// barrier, a slot unsampled, the layer's own reads), is unknown until
    /// submission: not held.
    pub(crate) fn held_by(&self, serial: u64, fp: &AliasFootprint) -> bool {
        if fp.ranges.is_empty() {
            return false;
        }
        fp.ranges.iter().all(|&(start, count)| {
            let end = start.saturating_add(count);
            let mut at = start;
            for v in &self.vouch {
                if v.section < fp.section || (v.section == fp.section && v.end <= at) {
                    continue;
                }
                if v.section > fp.section || v.start > at {
                    return false;
                }
                if v.serial != serial || v.via != Via::Other {
                    return false;
                }
                at = v.end;
                if at >= end {
                    return true;
                }
            }
            at >= end
        })
    }

    /// Notes a use of `serial` on `fp` in [`Self::vouch`]: a vouching one
    /// takes the pages; another leaves its own vouching pages as they are
    /// and makes the rest its own, unvouched.
    fn note_vouch(&mut self, serial: u64, fp: &AliasFootprint, vouches: bool) {
        for &(start, count) in &fp.ranges {
            let end = start.saturating_add(count);
            if vouches {
                insert_range(&mut self.vouch, fp.section, start, end, serial, Via::Other);
                continue;
            }
            // The runs of [start, end) not already this texture's.
            let mut gaps = Vec::new();
            let mut at = start;
            for v in &self.vouch {
                if v.section < fp.section || (v.section == fp.section && v.end <= at) {
                    continue;
                }
                if v.section > fp.section || v.start >= end {
                    break;
                }
                if v.serial == serial {
                    if v.start > at {
                        gaps.push((at, v.start));
                    }
                    at = v.end.max(at);
                }
            }
            if at < end {
                gaps.push((at, end));
            }
            for (a, b) in gaps {
                insert_range(&mut self.vouch, fp.section, a, b.min(end), serial, Via::Layer);
            }
        }
    }

    /// The resource that wrote any page of `fp` last in this list, if that
    /// is not `serial`.
    pub(crate) fn written_by_other(&self, serial: u64, fp: &AliasFootprint) -> Option<u64> {
        self.local_writer_conflict(serial, fp, |_| None)
    }

    /// Page by page of `fp`: the last writer in this list, else `global`'s
    /// answer; the first that is neither `serial` nor 0.
    fn local_writer_conflict(
        &self,
        serial: u64,
        fp: &AliasFootprint,
        mut global: impl FnMut(u32) -> Option<u64>,
    ) -> Option<u64> {
        for page in fp.pages() {
            let local = self
                .written
                .iter()
                .find(|s| s.section == fp.section && s.start <= page && page < s.end)
                .map(|s| s.serial);
            let writer = match local {
                Some(w) => Some(w),
                None => global(page),
            };
            if let Some(w) = writer
                && w != 0
                && w != serial
            {
                return Some(w);
            }
        }
        None
    }

    /// Of `fp`: the first writer in this list other than `serial` (and how
    /// it wrote), and the page runs this list has not written so far.
    fn split_by_local_writes(&self, serial: u64, fp: &AliasFootprint) -> (Option<(u64, Via)>, Vec<(u32, u32)>) {
        let mut other = None;
        let mut unwritten = Vec::new();
        for &(start, count) in &fp.ranges {
            let end = start.saturating_add(count);
            let mut at = start;
            // `written` is sorted by section and start; its spans do not overlap.
            for s in &self.written {
                if s.section < fp.section || (s.section == fp.section && s.end <= at) {
                    continue;
                }
                if s.section > fp.section || s.start >= end {
                    break;
                }
                if s.start > at {
                    unwritten.push((at, s.start));
                }
                if other.is_none() && s.serial != serial {
                    other = Some((s.serial, s.via));
                }
                at = s.end.min(end);
                if at >= end {
                    break;
                }
            }
            if at < end {
                unwritten.push((at, end));
            }
        }
        (other, unwritten)
    }

    pub(crate) fn has_writes(&self) -> bool {
        !self.writes.is_empty() || !self.prelude_candidates.is_empty()
    }

    /// Whether the list has reads to check at submission.
    pub(crate) fn has_reads(&self) -> bool {
        !self.reads.is_empty()
    }

    /// Records a state transition of aliased resource `(serial, handle)` covering
    /// `fp` to `wanted_state`. Returns `true` if the caller must emit an
    /// intra-list `D3D12_RESOURCE_BARRIER_TYPE_ALIASING` for `handle` right now.
    #[cfg(test)]
    pub(crate) fn record_touch(
        &mut self,
        serial: u64,
        handle: &T,
        fp: &AliasFootprint,
        wanted_state: u32,
    ) -> bool {
        self.record_use(serial, handle, fp, wanted_state, Via::Other).activate
    }

    /// As [`ListAliasTracker::record_touch`], made by `via`. A read (when
    /// reads are checked) is checked against this list's writes before it;
    /// the pages it had not written are kept for
    /// [`ListAliasTracker::read_conflicts`].
    #[cfg(test)]
    pub(crate) fn record_use(
        &mut self,
        serial: u64,
        handle: &T,
        fp: &AliasFootprint,
        wanted_state: u32,
        via: Via,
    ) -> Touch {
        self.record_use_init(serial, handle, fp, wanted_state, via, false)
    }

    /// As [`ListAliasTracker::record_use`]; `init`: a write that sets
    /// every texel ([`whole_init`]).
    #[cfg(test)]
    pub(crate) fn record_use_init(
        &mut self,
        serial: u64,
        handle: &T,
        fp: &AliasFootprint,
        wanted_state: u32,
        via: Via,
        init: bool,
    ) -> Touch {
        self.record_use_site(serial, handle, fp, wanted_state, via, init, Site::Unnamed)
    }

    /// As [`ListAliasTracker::record_use_init`], a use of the layer's
    /// (`via` [`Via::Layer`]) made at `site`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_use_site(
        &mut self,
        serial: u64,
        handle: &T,
        fp: &AliasFootprint,
        wanted_state: u32,
        via: Via,
        init: bool,
        site: Site,
    ) -> Touch {
        let is_write = wanted_state & WRITE_STATES != 0;
        // Only reads are left unsampled; a write is the binding's.
        let via = if is_write && via == Via::Idle { Via::Bind } else { via };
        let init = init && is_write;
        let site = if via == Via::Layer { site } else { Site::Unnamed };
        let mut conflict = None;
        if !is_write && self.check_reads {
            // A read of the layer's is vouched for by the title's own use
            // of these pages earlier in the list, nothing on them since.
            let vouched = via == Via::Layer && self.held_by(serial, fp);
            let (other, unwritten) = self.split_by_local_writes(serial, fp);
            conflict = other.map(|(writer, writer_via)| ReadConflict {
                serial,
                via,
                writer,
                writer_via,
                at_submission: false,
                site,
                vouched,
            });
            if !unwritten.is_empty() {
                let bit = 1u8 << (via as u8);
                let site_bit = if via == Via::Layer { 1u16 << (site as u8) } else { 0 };
                let layer_vouched = via != Via::Layer || vouched;
                if let Some(r) = self
                    .reads
                    .iter_mut()
                    .find(|r| r.serial == serial && r.section == fp.section && r.ranges == unwritten)
                {
                    // The same pages, unwritten since: the same answer.
                    r.vias |= bit;
                    r.sites |= site_bit;
                    r.vouched &= layer_vouched;
                } else if self.reads.len() < MAX_PENDING_READS {
                    self.reads.push(PendingRead {
                        serial,
                        section: fp.section,
                        ranges: unwritten,
                        vias: bit,
                        sites: site_bit,
                        vouched: layer_vouched,
                    });
                }
            }
        }
        if self.check_reads {
            self.note_vouch(serial, fp, is_write || matches!(via, Via::Bind | Via::Other));
        }
        let (mut had_other, mut had_same) = (false, false);
        for &(start, count) in &fp.ranges {
            if count == 0 {
                continue;
            }
            let end = start.saturating_add(count);
            for s in &self.touched {
                if s.section < fp.section {
                    continue;
                }
                if s.section > fp.section || s.start >= end {
                    break;
                }
                if s.end > start {
                    if s.serial == serial {
                        had_same = true;
                    } else {
                        had_other = true;
                    }
                }
            }
        }
        for &(start, count) in &fp.ranges {
            insert_range(&mut self.touched, fp.section, start, start.saturating_add(count), serial, Via::Other);
            if is_write {
                insert_range(&mut self.written, fp.section, start, start.saturating_add(count), serial, via);
            }
        }
        if self.strict {
            if is_write && self.writes.last().is_none_or(|w| w.serial != serial) {
                self.writes.push(FinalWrite { serial, footprint: fp.clone(), via });
            }
            if !had_same && !had_other {
                // Its first use in the list, read or write: the prelude
                // activates it if the list writes it and another resource
                // was the last to write any of its pages.
                self.prelude_candidates.push(FirstWrite {
                    serial,
                    footprint: fp.clone(),
                    handle: handle.clone(),
                    wrote: is_write,
                    init,
                });
            } else if is_write
                && !had_other
                && let Some(c) = self.prelude_candidates.iter_mut().rev().find(|c| c.serial == serial)
            {
                c.wrote = true;
            }
            return Touch { activate: is_write && had_other, conflict, init };
        }
        if !is_write {
            return Touch { activate: false, conflict, init: false };
        }
        if self.writes.last().is_none_or(|w| w.serial != serial) {
            self.writes.push(FinalWrite { serial, footprint: fp.clone(), via });
        }
        if had_other {
            return Touch { activate: true, conflict, init };
        }
        if !had_same {
            self.prelude_candidates.push(FirstWrite {
                serial,
                footprint: fp.clone(),
                handle: handle.clone(),
                wrote: true,
                init,
            });
        }
        Touch { activate: false, conflict, init }
    }

    /// At submission, before [`ListAliasTracker::resolve_prelude`] adds this
    /// list's writes to `owners`: the reads whose pages (those the list had
    /// not written before them) hold another texture's writes, by the lists
    /// submitted before this one. One per read, of the most real kind it
    /// was made by (binding, else other, else barrier).
    pub(crate) fn read_conflicts(&self, owners: &OwnerTable) -> Vec<ReadConflict> {
        let mut out = Vec::new();
        for r in &self.reads {
            if let Some((writer, writer_via)) = owners.other_writer(r.section, &r.ranges, r.serial) {
                // The most real of the reads made of these pages: the
                // layer's, a binding's, a title copy's, a slot unsampled,
                // a barrier's.
                let via = [Via::Layer, Via::Bind, Via::Other, Via::Idle]
                    .into_iter()
                    .find(|&v| r.vias & (1 << v as u8) != 0)
                    .unwrap_or(Via::Barrier);
                // The layer's site: the first named, else unnamed. A title
                // binding's read of the same pages, unwritten since, read
                // the same texels: it vouches for the layer's.
                let site = (1..SITES).find(|&i| r.sites & (1 << i) != 0).map_or(Site::Unnamed, Site::from_index);
                let vouched = via == Via::Layer && (r.vouched || r.vias & (1 << Via::Bind as u8) != 0);
                out.push(ReadConflict { serial: r.serial, via, writer, writer_via, at_submission: true, site, vouched });
            }
        }
        out
    }

    /// Resolves which `prelude_candidates` need a prelude aliasing barrier against
    /// `owners`, then updates `owners` with every write recorded in this list.
    #[cfg(test)]
    pub(crate) fn resolve_prelude(&self, owners: &mut OwnerTable) -> Vec<T> {
        self.resolve_prelude_init(owners).into_iter().map(|(h, _)| h).collect()
    }

    /// As [`ListAliasTracker::resolve_prelude`], each with whether the
    /// list's first use of it is a write that sets every texel (its
    /// activation needs no discard).
    pub(crate) fn resolve_prelude_init(&self, owners: &mut OwnerTable) -> Vec<(T, bool)> {
        let mut need = Vec::new();
        for cand in &self.prelude_candidates {
            let needed = if self.strict {
                cand.wrote && owners.needs_activation(&cand.footprint, cand.serial)
            } else {
                owners.needs_barrier(&cand.footprint, cand.serial)
            };
            if needed {
                need.push((cand.handle.clone(), cand.init));
            }
        }
        for w in &self.writes {
            // A write of the layer's into a texture that holds its pages
            // (the upscaler's output, the mirror light's target: written
            // where the title writes it) is as the title's; one into a
            // texture whose pages another took since revives it where the
            // console does not write it: kept the layer's, and counted.
            let via = if w.via == Via::Layer && !owners.needs_activation(&w.footprint, w.serial) {
                Via::Other
            } else {
                w.via
            };
            if via == Via::Layer {
                EVENTS[EV_LAYER_REVIVALS].fetch_add(1, Ordering::Relaxed);
            }
            owners.set_owner_via(&w.footprint, w.serial, via);
        }
        need
    }
}

fn insert_range(spans: &mut Vec<Span>, section: SectionIdentity, start: u32, end: u32, serial: u64, via: Via) {
    if start >= end {
        return;
    }
    let new = Span { section, start, end, serial, via };
    let mut out = Vec::with_capacity(spans.len() + 2);
    let mut inserted = false;
    for &s in spans.iter() {
        if s.section < section || (s.section == section && s.end <= start) {
            out.push(s);
            continue;
        }
        if !inserted && (s.section > section || s.start >= end) {
            out.push(new);
            inserted = true;
        }
        if s.section > section || s.start >= end {
            out.push(s);
            continue;
        }
        if s.start < start {
            out.push(Span { end: start, ..s });
        }
        if !inserted {
            out.push(new);
            inserted = true;
        }
        if s.end > end {
            out.push(Span { start: end, ..s });
        }
    }
    if !inserted {
        out.push(new);
    }
    spans.clear();
    for s in out {
        match spans.last_mut() {
            Some(last)
                if last.section == s.section && last.end == s.start && last.serial == s.serial && last.via == s.via =>
            {
                last.end = s.end;
            }
            _ => spans.push(s),
        }
    }
}

/// Builds a `D3D12_RESOURCE_BARRIER_TYPE_ALIASING` (`NULL -> texture`) whose
/// borrowed pointer stays valid for the lifetime of `texture`.
pub(crate) fn aliasing_barrier(texture: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                pResourceBefore: std::mem::ManuallyDrop::new(None),
                // SAFETY: borrowed pointer held alive by the caller's list states.
                pResourceAfter: unsafe { std::mem::transmute_copy(texture) },
            }),
        },
    }
}

/// Resolves prelude aliasing barriers for a submitted command list and updates
/// global physical-page write ownership; before that, checks the list's reads
/// against what the lists submitted before it wrote ([`read_conflict`]).
/// Takes no lock when the list recorded no writes to aliased textures and
/// no reads to check.
/// Each texture with whether its first use in the list sets every texel
/// (its activation needs no discard, [`record_activation`]).
/// A use of an aliased texture the prelude makes before the list runs
/// (the copies between a depth texture and its colour twin the list's
/// prelude brings up to date): `write` it, else read it.
pub(crate) struct PreludeUse<'a> {
    pub(crate) serial: u64,
    pub(crate) footprint: &'a AliasFootprint,
    pub(crate) write: bool,
}

/// Resolves a submitted list's prelude activations and its reads (as
/// [`ListAliasTracker::resolve_prelude_init`]), with `before`, the uses the prelude makes
/// ahead of the list, judged first in GPU order (reads against what the
/// lists before wrote, writes taking their pages): for each, whether it
/// is a write that must be activated before it (an aliasing barrier and
/// a discard: another texture's writes are on its pages).
pub(crate) fn resolve_prelude_after(
    tracker: &ListAliasTracker,
    before: &[PreludeUse<'_>],
) -> (Vec<(std::sync::Arc<crate::resource::HostTexture>, bool)>, Vec<bool>) {
    if before.is_empty() && !tracker.has_writes() && !tracker.has_reads() {
        return (Vec::new(), Vec::new());
    }
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let (activate, mut conflicts) = st.owners.prelude_uses(before);
    if tracker.has_reads() {
        conflicts.extend(tracker.read_conflicts(&st.owners));
    }
    let need = tracker.resolve_prelude_init(&mut st.owners);
    let retired = std::mem::take(&mut st.owners.retired_depth);
    drop(st);
    drop(retired);
    for c in conflicts {
        read_conflict(c);
    }
    (need, activate)
}

/// Queue dependencies use the section ledger also used by ordinary GPU VA
/// backing. The footprint keeps that exact generation live after CPU unmap.
/// The per-page order describes access, and says nothing about whether an
/// opaque host texture contains an equivalent copy of the physical bytes.
pub(crate) fn queue_bindings(fp: &AliasFootprint) -> Vec<std::sync::Arc<Mutex<crate::gpu_va::BindingOrder>>> {
    fp.pages().map(|page| fp.orders.at(u64::from(page) * TILE_BYTES)).collect()
}

pub(crate) fn register_texture(texture: &Arc<crate::resource::HostTexture>) {
    if !depth_layout_is_inheritable(texture) {
        return;
    }
    let fp = texture.aliased_rt.as_ref().expect("eligible depth aliases have a footprint");
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    // Native heap cache entries live from UpdateTileMappings preparation
    // until the backing generation is retired. A late submission still
    // has its flight references but cannot make the retired section keep
    // a new persistent source.
    if state.sections.contains_key(&fp.section) {
        state.owners.sections.entry(fp.section).or_default().depth_candidates
            .entry(texture.serial).or_insert_with(|| Arc::downgrade(texture));
    }
}

fn depth_layout_is_inheritable(texture: &crate::resource::HostTexture) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS;
    if texture.flags() & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 as u32 == 0
        || !texture.aliased_rt.as_ref().is_some_and(AliasFootprint::all_tiles_shared)
    {
        return false;
    }
    // SAFETY: the caller holds the native resource.
    let layout = unsafe { texture.texture.GetDesc() };
    layout.Format == DXGI_FORMAT_R32_TYPELESS && layout.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && layout.SampleDesc.Count == 1
        && layout.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
}

/// Exact-layout inheritance only. A partial overlap or a write through
/// another view format needs the guest representation and its conversion.
pub(crate) fn depth_inheritance_source(target: &crate::resource::HostTexture) -> Option<Arc<crate::resource::HostTexture>> {
    let fp = target.aliased_rt.as_ref()?;
    if !depth_layout_is_inheritable(target) {
        return None;
    }
    let table = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let owner = table.owners.uniform_owner(fp)?;
    if owner == target.serial {
        return None;
    }
    let source = table.owners.sections.get(&fp.section)?.depth_sources.get(&owner)?.texture.clone();
    drop(table);
    let from = source.aliased_rt.as_ref()?;
    (from.same_tile_bindings(fp)
        && target.alias_layout.is_some() && source.alias_layout == target.alias_layout)
        .then_some(source)
}

pub(crate) fn owner_generation(fp: &AliasFootprint, serial: u64) -> Option<u64> {
    STATE.lock().unwrap_or_else(|e| e.into_inner()).owners.generation(fp, serial)
}

#[cfg(test)]
pub(crate) fn retains_depth_source(fp: &AliasFootprint, serial: u64) -> bool {
    let state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    state.owners.sections.get(&fp.section).is_some_and(|section| section.depth_sources.contains_key(&serial))
}

pub(crate) fn publish_native_owner(fp: &AliasFootprint, serial: u64, inherited: bool) -> u64 {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    debug_assert!(inherited || !state.owners.needs_activation(fp, serial));
    state.owners.set_owner_via(fp, serial, Via::Other);
    let generation = state.owners.next_generation;
    let retired = std::mem::take(&mut state.owners.retired_depth);
    drop(state);
    drop(retired);
    generation
}

/// Frame generation reads texture `serial` (aliased on `fp`) at the
/// present, where the console does not: the lists submitted so far must
/// have left its pages its own ([`Site::FgPresent`]). Counted as a hazard
/// (and said) if another texture wrote them since.
pub(crate) fn present_read(serial: u64, fp: &AliasFootprint) {
    if !strict() && check() == 0 {
        return;
    }
    let ranges: Vec<(u32, u32)> = fp.ranges.iter().map(|&(s, c)| (s, s.saturating_add(c))).collect();
    let found = STATE.lock().unwrap_or_else(|e| e.into_inner()).owners.other_writer(fp.section, &ranges, serial);
    if let Some((writer, writer_via)) = found {
        read_conflict(ReadConflict {
            serial,
            via: Via::Layer,
            writer,
            writer_via,
            at_submission: true,
            site: Site::FgPresent,
            vouched: false,
        });
    }
}

/// Whether aliased textures are described for the warnings: mode 2's
/// self-check names both textures of a hazard ([`read_conflict`]), and
/// [`check`] all it finds.
fn described() -> bool {
    strict() || check() != 0
}

/// What each aliased texture is, by serial, for the warnings
/// ([`described`]).
static DESCRIPTIONS: std::sync::LazyLock<Mutex<HashMap<u64, String>>> = std::sync::LazyLock::new(Default::default);

/// A new aliased host texture: counted alive, and described if checked.
pub(crate) fn made(serial: u64, fp: &AliasFootprint, describe: impl FnOnce() -> String) {
    ALIVE[0].fetch_add(1, Ordering::Relaxed);
    ALIVE[1].fetch_add(fp.host_bytes, Ordering::Relaxed);
    if described() {
        let text = format!(
            "{} (serial {serial}, section {:?}, pages {:?}, host {} KiB)",
            describe(),
            fp.section,
            &fp.ranges[..fp.ranges.len().min(8)],
            fp.host_bytes >> 10
        );
        DESCRIPTIONS.lock().unwrap_or_else(|e| e.into_inner()).insert(serial, text);
    }
}

/// An aliased host texture let go (after the lists that named it ran).
pub(crate) fn dropped(serial: u64, fp: &AliasFootprint) {
    {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(section) = state.owners.sections.get_mut(&fp.section) {
            section.depth_candidates.remove(&serial);
        }
    }
    ALIVE[0].fetch_sub(1, Ordering::Relaxed);
    ALIVE[1].fetch_sub(fp.host_bytes, Ordering::Relaxed);
    if described() {
        DESCRIPTIONS.lock().unwrap_or_else(|e| e.into_inner()).remove(&serial);
    }
}

/// What a use that found another texture's writes in its tiles is
/// ([`ConflictKind`], see [`Via`]).
fn conflict_kind(c: &ReadConflict) -> ConflictKind {
    match (c.via, c.writer_via) {
        (Via::Barrier, _) => ConflictKind::Barrier,
        (Via::Idle, _) => ConflictKind::Unsampled,
        (Via::Layer, _) if c.site.stands_in() => ConflictKind::LayerStandIn,
        (Via::Layer, _) if c.vouched => ConflictKind::LayerVouched,
        (Via::Layer, _) => ConflictKind::LayerRead,
        (_, Via::Layer) => ConflictKind::LayerWriter,
        (Via::Bind, _) => ConflictKind::TitleBound,
        (Via::Other, _) => ConflictKind::TitleCopied,
    }
}

/// The kinds of [`read_conflict`], each counted in the 600-frame line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConflictKind {
    /// A title barrier: nothing read.
    Barrier,
    /// A slot no shader sampled lately: nothing read.
    Unsampled,
    /// The layer read tiles another texture took: a hazard.
    LayerRead,
    /// The layer read them standing in for the title's read at that place
    /// ([`Site::stands_in`]): the console reads them there too.
    LayerStandIn,
    /// The layer read them where the title's own use of them earlier in
    /// the list (nothing on them since) read or wrote the same texels.
    LayerVouched,
    /// The title read tiles the layer wrote as another texture: a hazard.
    LayerWriter,
    /// The title read (binding, copy) tiles another texture of the title
    /// wrote, both in the title's own order on the title's own pages: the
    /// console reads that texture's bytes there too.
    TitleBound,
    TitleCopied,
}

impl ConflictKind {
    fn event(self) -> usize {
        match self {
            ConflictKind::Barrier => EV_CONFLICT_BARRIER,
            ConflictKind::Unsampled => EV_CONFLICT_IDLE,
            ConflictKind::LayerRead => EV_CONFLICT_LAYER_READ,
            ConflictKind::LayerStandIn => EV_CONFLICT_LAYER_STAND_IN,
            ConflictKind::LayerVouched => EV_CONFLICT_LAYER_VOUCHED,
            ConflictKind::LayerWriter => EV_CONFLICT_LAYER_WRITER,
            ConflictKind::TitleBound => EV_CONFLICT_BIND,
            ConflictKind::TitleCopied => EV_CONFLICT_OTHER,
        }
    }

    /// A read whose outcome can differ from the console's.
    fn hazard(self) -> bool {
        matches!(self, ConflictKind::LayerRead | ConflictKind::LayerWriter)
    }
}

/// Counts a use that found another texture's writes in its tiles, by what
/// it is ([`conflict_kind`]); with [`check`], says it (once a pair, at most
/// 256 lines): a hazard always, the rest if the texture is one checked.
pub(crate) fn read_conflict(c: ReadConflict) {
    let kind = conflict_kind(&c);
    EVENTS[kind.event()].fetch_add(1, Ordering::Relaxed);
    if matches!(kind, ConflictKind::TitleBound | ConflictKind::TitleCopied) && c.writer_via == Via::Bind {
        EVENTS[EV_CONFLICT_BOUND_WRITER].fetch_add(1, Ordering::Relaxed);
    }
    if c.via == Via::Layer {
        let row = match kind {
            ConflictKind::LayerStandIn => SITE_STAND_IN,
            ConflictKind::LayerVouched => SITE_VOUCHED,
            _ => SITE_HAZARD,
        };
        SITE_COUNTS[row][c.site as usize].fetch_add(1, Ordering::Relaxed);
    }
    // The self-check, mode 2 without any switch: a hazard is said, naming
    // the site and both textures (a few a period, once a pair).
    if kind.hazard() && strict() && check() == 0 {
        let site = if c.via == Via::Layer { c.site.name() } else { "a title read of a layer write" };
        let what = format!(
            "[{kind:?}] a read at {site} ({}), its tiles written by {}",
            if c.at_submission { "against the lists submitted before" } else { "in the list's own order" },
            c.writer_via.name()
        );
        if HAZARDS_SAID.load(Ordering::Relaxed) < HAZARDS_A_PERIOD && warn_conflict(&what, c.serial, c.writer) {
            HAZARDS_SAID.fetch_add(1, Ordering::Relaxed);
        }
        return;
    }
    if check() != 0 && (kind.hazard() || checked(c.serial)) {
        let what = format!(
            "[{kind:?}] a use by {} ({}), its tiles written by {}",
            c.via.name(),
            if c.at_submission { "against the lists submitted before" } else { "in the list's own order" },
            c.writer_via.name()
        );
        warn_conflict(&what, c.serial, c.writer);
    }
}

/// Hazard warnings of the self-check said in the current 600-frame period
/// ([`report`] starts it over).
static HAZARDS_SAID: AtomicU64 = AtomicU64::new(0);
/// At most this many hazard warnings a period (and once a pair of textures,
/// 256 in a run, [`warn_conflict`]).
const HAZARDS_A_PERIOD: u64 = 4;

/// Says (once a pair, at most 256 lines) that `what` of texture `serial`
/// found its tiles holding texture `other`'s writes; whether it said it.
pub(crate) fn warn_conflict(what: &str, serial: u64, other: u64) -> bool {
    static SAID: std::sync::LazyLock<Mutex<std::collections::HashSet<(u64, u64)>>> =
        std::sync::LazyLock::new(Default::default);
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() >= 256 || !said.insert((serial, other)) {
        return false;
    }
    drop(said);
    let descriptions = DESCRIPTIONS.lock().unwrap_or_else(|e| e.into_inner());
    let name = |s: u64| descriptions.get(&s).cloned().unwrap_or_else(|| format!("serial {s} (not described: unchecked or gone)"));
    tracing::warn!(
        mode = mode(),
        "alias check: {what} of {} while its tiles hold what {} wrote since: two textures in use at once share a tile",
        name(serial),
        name(other)
    );
    true
}

/// The state `DiscardResource` needs a texture of host resource `flags` in
/// on a direct list: render target, else depth write; `None` if it is
/// neither. D3D12 asks a render target or depth texture whose tiles were
/// another resource's to be cleared, discarded or copied to whole before
/// anything else (its compression data is the other's); a texture with
/// unordered access only has no such rule, the aliasing barrier is all it
/// needs (it was discarded too, with a move to the unordered state and
/// back when it was elsewhere).
pub(crate) fn discard_state(flags: u32) -> Option<u32> {
    if flags & 0x1 != 0 {
        Some(0x4)
    } else if flags & 0x2 != 0 {
        Some(0x10)
    } else {
        None
    }
}

/// The barriers and discard of an activation ([`strict`]): `texture` (host
/// resource `flags`) is in `state` in `list` (a direct list) and is left
/// there. `prelude`: counted as a prelude activation, else as one in the
/// list. `init`: the write it is activated for sets every texel (a clear
/// of all of it, [`whole_init`]), which is the initialisation D3D12 asks:
/// the aliasing barrier only. A texture with unordered access only gets
/// the barrier only too ([`discard_state`]).
///
/// # Safety
/// `list` is open and direct; `texture` is live and in `state` in it.
pub(crate) unsafe fn record_activation(
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    flags: u32,
    state: u32,
    prelude: bool,
    init: bool,
) {
    EVENTS[if prelude { EV_PRELUDE } else { EV_IN_LIST }].fetch_add(1, Ordering::Relaxed);
    let host_state = |s: u32| D3D12_RESOURCE_STATES(s as i32);
    let mut first = vec![aliasing_barrier(texture)];
    let Some(discard) = discard_state(flags).filter(|_| !init) else {
        EVENTS[activation_without_discard(flags, init)].fetch_add(1, Ordering::Relaxed);
        // SAFETY: the caller's.
        unsafe { crate::barstat::rb(list, &first) };
        return;
    };
    if discard != state {
        first.push(crate::host::transition(texture, host_state(state), host_state(discard)));
    }
    // SAFETY: the caller's: an open direct list, a live texture in `state`,
    // moved to the state the discard needs and back.
    unsafe {
        crate::barstat::rb(list, &first);
        list.DiscardResource(texture, None);
        if discard != state {
            crate::barstat::rb(list, &[crate::host::transition(texture, host_state(discard), host_state(state))]);
        }
    }
    EVENTS[EV_DISCARDS].fetch_add(1, Ordering::Relaxed);
}

/// Where an activation with the aliasing barrier only is counted: a
/// render target or depth texture whose first write is a clear of every
/// texel, a texture with unordered access only, else one with no flag a
/// discard takes (none of the shapes aliased).
fn activation_without_discard(flags: u32, init: bool) -> usize {
    if discard_state(flags).is_some() && init {
        EV_INIT_BY_CLEAR
    } else if flags & 0x4 != 0 {
        EV_UAV_ONLY
    } else {
        EV_NO_INIT
    }
}

/// Mode 2: a texture read back to title memory as the list closes whose
/// tiles another texture wrote after it in the list is not read: counted.
pub(crate) fn late_read_skipped() {
    EVENTS[EV_LATE_SKIPPED].fetch_add(1, Ordering::Relaxed);
    held(Site::ReadBack);
}

/// Every 600 frames, with aliasing on: the aliased textures alive, the
/// bytes they save, and the activations and refusals since the last report.
pub(crate) fn report(frame: u64) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let last = LAST.load(Ordering::Relaxed);
    if !on() || frame < last.saturating_add(600) || LAST.compare_exchange(last, frame, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    if last == 0 {
        // The first call only notes where the count of frames starts.
        return;
    }
    let take = |a: &AtomicU64| a.swap(0, Ordering::Relaxed);
    let virt = ALIVE[1].load(Ordering::Relaxed);
    let phys = STATS[ST_PHYSICAL].load(Ordering::Relaxed);
    let refusals: Vec<String> = REFUSAL_NAMES
        .iter()
        .zip(REFUSED.iter().zip(&REFUSED_BYTES))
        .filter_map(|(name, (n, bytes))| {
            let (n, bytes) = (take(n), take(bytes));
            (n > 0).then(|| format!("{name} {n} ({} MB)", bytes >> 20))
        })
        .collect();
    let (barrier, bind, other) = (
        take(&EVENTS[EV_CONFLICT_BARRIER]),
        take(&EVENTS[EV_CONFLICT_BIND]),
        take(&EVENTS[EV_CONFLICT_OTHER]),
    );
    let (layer_read, layer_writer) = (take(&EVENTS[EV_CONFLICT_LAYER_READ]), take(&EVENTS[EV_CONFLICT_LAYER_WRITER]));
    let (layer_sites, _) = take_site_counts();
    HAZARDS_SAID.store(0, Ordering::Relaxed);
    tracing::info!(
        mode = mode(),
        frame,
        aliased = ALIVE[0].load(Ordering::Relaxed),
        host_mb = virt >> 20,
        heaps_mb = phys >> 20,
        saved_mb = virt.saturating_sub(phys) >> 20,
        activations_in_list = take(&EVENTS[EV_IN_LIST]),
        activations_prelude = take(&EVENTS[EV_PRELUDE]),
        discards = take(&EVENTS[EV_DISCARDS]),
        // Activations with the aliasing barrier only: textures with
        // unordered access only, and those whose first write is a clear
        // of every texel.
        activations_uav_only = take(&EVENTS[EV_UAV_ONLY]),
        activations_init_by_clear = take(&EVENTS[EV_INIT_BY_CLEAR]),
        without_init = take(&EVENTS[EV_NO_INIT]),
        late_reads_skipped = take(&EVENTS[EV_LATE_SKIPPED]),
        // Reads of tiles another texture wrote since. Hazards (0 is what
        // a clean run shows): the layer's own reads, and reads of what the
        // layer wrote. The title's reads of the title's writes, in its
        // order on its pages, read what the console reads there
        // (console_same: by a binding, conflicts_bound; by a title copy,
        // conflicts_copied); slots the sampled marks show unsampled
        // (conflicts_unsampled) and title barriers read nothing.
        real_read_conflicts = layer_read + layer_writer,
        conflicts_layer_read = layer_read,
        conflicts_layer_writer = layer_writer,
        // The layer's reads that found another texture's writes where they
        // stand in for the title's read at that place (the upscaler's
        // inputs, a view's copy, twin copies), and where the title's own
        // use of the same tiles earlier in the list vouched for them: what
        // the console reads there, not hazards. By site (with the reads
        // held back, `held`: never made, the tiles not shown to be the
        // texture's): layer_sites.
        conflicts_layer_stand_in = take(&EVENTS[EV_CONFLICT_LAYER_STAND_IN]),
        conflicts_layer_vouched = take(&EVENTS[EV_CONFLICT_LAYER_VOUCHED]),
        layer_sites = %layer_sites,
        console_same = bind + other,
        conflicts_bound = bind,
        conflicts_copied = other,
        conflicts_bound_writer = take(&EVENTS[EV_CONFLICT_BOUND_WRITER]),
        conflicts_unsampled = take(&EVENTS[EV_CONFLICT_IDLE]),
        // Writes of the layer's into a texture another took the pages of
        // (where the console does not write it): what they clobber shows
        // as conflicts_layer_writer when it is read.
        layer_revivals = take(&EVENTS[EV_LAYER_REVIVALS]),
        barrier_conflicts = barrier,
        boundary_tiles = take(&EVENTS[EV_BOUNDARY_TILES]),
        single_view = take(&EVENTS[EV_SINGLE_VIEW]),
        "aliased targets, last 600 frames; refused: {}",
        if refusals.is_empty() { "none".to_owned() } else { refusals.join(", ") }
    );
}

/// Mode 2: of `pages` (the title's 64 KiB pages of `address..address +
/// bytes`, the first holding `address`), those the texture holds whole:
/// the first is left out if the texture starts inside it, the last if it
/// ends inside it (the console keeps another texture's bytes in the rest
/// of such a page; a host tile is all of it). Refused if a page repeats
/// (two tiles of one texture on one page) or none is left.
pub(crate) fn whole_pages(address: usize, bytes: u64, pages: &[u32]) -> Result<Vec<u32>, Refusal> {
    let mut sorted = pages.to_vec();
    sorted.sort_unstable();
    if sorted.windows(2).any(|w| w[0] == w[1]) {
        return Err(Refusal::RepeatedPage);
    }
    let mut out = pages.to_vec();
    let end = (address as u64).saturating_add(bytes);
    if !end.is_multiple_of(TILE_BYTES) {
        out.pop();
    }
    if !(address as u64).is_multiple_of(TILE_BYTES) && !out.is_empty() {
        out.remove(0);
    }
    if out.is_empty() {
        return Err(Refusal::Boundary);
    }
    Ok(out)
}

/// Whether `plans` (`(start_tile, count)` runs) cover every tile
/// of `total` exactly once. A tile left out stays unmapped (writes lost,
/// reads zero: a second plane, a packed tail placed wrongly); a tile twice
/// is mapped twice.
pub(crate) fn covers_exactly(total: usize, plans: &[(usize, usize)]) -> bool {
    let mut seen = vec![false; total];
    for &(start, count) in plans {
        let Some(end) = start.checked_add(count).filter(|&e| e <= total) else {
            return false;
        };
        for s in &mut seen[start..end] {
            if std::mem::replace(s, true) {
                return false;
            }
        }
    }
    seen.iter().all(|&s| s)
}

#[derive(Default)]
struct State {
    /// `section_identity -> (chunk_idx -> 16 MiB Tier-2 ID3D12Heap)`.
    sections: HashMap<SectionIdentity, HashMap<u32, Arc<HeapChunk>>>,
    overflow: Option<OverflowPool>,
    owners: OwnerTable,
}

static STATE: std::sync::LazyLock<Mutex<State>> = std::sync::LazyLock::new(Default::default);

/// Retires the cache references for this backing. Texture leases can still hold the heaps.
pub(crate) fn section_gone(section: SectionIdentity) {
    let (removed, retired) = {
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        st.owners.section_gone(section);
        (st.sections.remove(&section), std::mem::take(&mut st.owners.retired_depth))
    };
    drop((removed, retired));
}

fn create_tier2_heap(device: &ID3D12Device, size: u64) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        // Tier 2: allows Color RT, Depth-Stencil, UAV, and SRV textures to alias
        // the exact same 64 KiB physical tiles.
        Flags: D3D12_HEAP_FLAG_NONE | crate::host::not_resident(),
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain heap creation.
    if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
        crate::residency::allocation_error(&e);
        tracing::warn!(error = %e, size_mb = size >> 20, "alias_rt: failed to create Tier-2 heap chunk");
        return None;
    }
    let heap = heap?;
    crate::cardledger::heap(&heap, crate::cardledger::Kind::AliasHeap);
    // Render targets only: kept on the card before textures when it is full.
    crate::host::prioritise_target_heap(device, &heap);
    if let Err(e) = crate::host::resident(device, &heap).and_then(|()| crate::host::mapped(device)) {
        tracing::warn!(error = %e, "alias_rt: heap chunk failed residency");
        return None;
    }
    crate::host::name(&heap, || format!("aliased RT physical chunk ({} MiB)", size >> 20));
    Some(heap)
}

/// Ensures every chunk needed by `pages` exists, retaining its heap and budget charge.
fn ensure_chunks(
    device: &ID3D12Device,
    section: SectionIdentity,
    pages: &[u32],
) -> Option<HashMap<u32, Arc<HeapChunk>>> {
    let mut needed: Vec<u32> = pages.iter().map(|&p| p / CHUNK_TILES).collect();
    needed.sort_unstable();
    needed.dedup();
    let mut out = HashMap::with_capacity(needed.len());
    let mut missing = Vec::new();
    section.while_registered(|| {
        let st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(sec) = st.sections.get(&section) {
            for &c in &needed {
                if let Some(chunk) = sec.get(&c) {
                    out.insert(c, Arc::clone(chunk));
                } else {
                    missing.push(c);
                }
            }
        } else {
            missing = needed;
        }
    })?;
    if !missing.is_empty() {
        // Driver allocation and residency are outside both ledgers' locks.
        let mut created = Vec::with_capacity(missing.len());
        for c in missing {
            let heap = create_tier2_heap(device, CHUNK_BYTES)?;
            created.push((c, Arc::new(HeapChunk::new(heap))));
        }
        publish_chunks(section, &created, &mut out)?;
    }
    Some(out)
}

/// The view ledger is held before the alias cache lock. Registry retirement
/// releases its write lock before invalidating the cache, so it cannot miss
/// a chunk published while the generation is still current.
fn publish_chunks(
    section: SectionIdentity,
    created: &[(u32, Arc<HeapChunk>)],
    out: &mut HashMap<u32, Arc<HeapChunk>>,
) -> Option<()> {
    section.while_registered(|| {
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let sec = st.sections.entry(section).or_default();
        for (c, chunk) in created {
            let cached = sec.entry(*c).or_insert_with(|| Arc::clone(chunk));
            out.insert(*c, Arc::clone(cached));
        }
    })
}

fn release_overflow_tiles(tiles: &mut Vec<(usize, u32)>) {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pool) = st.overflow.as_mut() {
        let count = tiles.len() as u64;
        pool.slots.release(tiles);
        STATS[ST_OVERFLOW].fetch_sub(count, Ordering::Relaxed);
    }
}

/// Allocates `count` non-aliased overflow tiles (for minor NVIDIA vs console pitch padding),
/// reusing freed tiles from dropped aliased RTs before growing a new 4 MiB Tier-2 heap.
fn take_overflow_tiles(device: &ID3D12Device, count: usize) -> Option<(Vec<(usize, ID3D12Heap, u32)>, OverflowLease)> {
    if count == 0 {
        return Some((Vec::new(), OverflowLease { tiles: Vec::new(), section_chunks: Vec::new() }));
    }
    let mut out = Vec::with_capacity(count);
    let mut leased = Vec::with_capacity(count);
    {
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let pool = st.overflow.get_or_insert_with(|| OverflowPool {
            heaps: Vec::new(),
            slots: OverflowSlots::new(),
        });
        for _ in 0..count {
            let (heap_idx, tile) = if let Some(reused) = pool.slots.pop_free() {
                reused
            } else {
                if pool.slots.needs_chunk() {
                    let Some(heap) = create_tier2_heap(device, u64::from(OVERFLOW_CHUNK_TILES) * TILE_BYTES) else {
                        pool.slots.release(&mut leased);
                        return None;
                    };
                    STATS[ST_PHYSICAL].fetch_add(u64::from(OVERFLOW_CHUNK_TILES) * TILE_BYTES, Ordering::Relaxed);
                    pool.heaps.push(heap);
                    pool.slots.push_chunk();
                }
                pool.slots.take_fresh()
            };
            let heap = pool.heaps[heap_idx].clone();
            out.push((heap_idx, heap, tile));
            leased.push((heap_idx, tile));
        }
    }
    STATS[ST_OVERFLOW].fetch_add(count as u64, Ordering::Relaxed);
    Some((out, OverflowLease { tiles: leased, section_chunks: Vec::new() }))
}

/// Coalesces consecutive tile indices inside a single heap into `(start_tile, count)` runs.
fn coalesce_runs(tiles: &[u32]) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &t in tiles {
        match runs.last_mut() {
            Some(last) if last.0 + last.1 == t => last.1 += 1,
            _ => runs.push((t, 1)),
        }
    }
    runs
}

/// Attempts to create a reserved D3D12 texture backed by the exact physical-page
/// heap tiles aliased by `address..address+xbox_bytes`. Returns `None` to fall
/// back cleanly to `CreateCommittedResource`.
pub(crate) fn try_create(
    host: &Host,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    clear: Option<&D3D12_CLEAR_VALUE>,
    address: usize,
    xbox_bytes: u64,
) -> Option<(ID3D12Resource, AliasFootprint, OverflowLease)> {
    if !on() || address == 0 || xbox_bytes < TILE_BYTES {
        return None;
    }
    if desc.SampleDesc.Count > 1 {
        refuse(Refusal::Shape, xbox_bytes);
        return None;
    }
    let (heap2, tiled_tier) = tiers(&host.device);
    if !heap2 || tiled_tier < D3D12_TILED_RESOURCES_TIER_2.0 {
        return None;
    }
    match desc.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => {}
        D3D12_RESOURCE_DIMENSION_TEXTURE3D if tiled_tier >= D3D12_TILED_RESOURCES_TIER_3.0 => {}
        _ => {
            refuse(Refusal::Shape, xbox_bytes);
            return None;
        }
    }
    // Mode 2 tells a texture outside every section view from one in a
    // view whose pages no other view shows yet (`single_view`).
    let found = if strict() {
        crate::inplace::section_pages(address, xbox_bytes as usize)
    } else {
        crate::inplace::aliased_section_pages(address, xbox_bytes as usize).map(|(s, b, p)| (s, b, p, true))
    };
    let Some((section, section_bytes, pages, shared)) = found else {
        let why = if crate::inplace::spans_sections(address, xbox_bytes as usize) {
            Refusal::TwoSections
        } else {
            Refusal::NotShared
        };
        refuse(why, xbox_bytes);
        return None;
    };
    if !shared && !single_view() {
        refuse(Refusal::SingleView, xbox_bytes);
        return None;
    }
    if section_bytes == 0 || section_bytes > MAX_SECTION_BYTES || pages.is_empty() {
        refuse(Refusal::Section, xbox_bytes);
        return None;
    }
    let all_pages = pages.len();
    let pages = if strict() {
        match whole_pages(address, xbox_bytes, &pages) {
            Ok(p) => p,
            Err(why) => {
                refuse(why, xbox_bytes);
                return None;
            }
        }
    } else {
        pages
    };
    let mut d = *desc;
    d.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
    d.Alignment = 0;
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: plain reserved resource creation with valid description and optional clear value.
    let made = unsafe {
        host.device.CreateReservedResource(
            &d,
            state,
            clear.map(|c| c as *const D3D12_CLEAR_VALUE),
            &mut texture,
        )
    };
    if made.is_err() {
        STATS[ST_FALLBACK].fetch_add(1, Ordering::Relaxed);
        refuse(Refusal::Create, xbox_bytes);
        return None;
    }
    let texture = texture?;

    // Host tiling comes from the resource and format we actually created.
    // A multi-plane format needs a separate mapping policy for its planes.
    let mut format = D3D12_FEATURE_DATA_FORMAT_INFO { Format: d.Format, PlaneCount: 0 };
    // SAFETY: the live device fills the format-info structure of the specified size.
    let format_known = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_INFO,
            (&raw mut format).cast(),
            std::mem::size_of_val(&format) as u32,
        )
    }.is_ok();
    if !format_known || format.PlaneCount != 1 {
        refuse(Refusal::Coverage, xbox_bytes);
        return None;
    }
    // SAFETY: this resource is alive and was created from the host description.
    let native_desc = unsafe { texture.GetDesc() };
    let mips = u32::from(native_desc.MipLevels);
    let slices = if native_desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(native_desc.DepthOrArraySize)
    };
    let subresource_count = mips.checked_mul(slices)?;
    let mut total_tiles = 0u32;
    let mut packed = D3D12_PACKED_MIP_INFO::default();
    let mut num_sub = subresource_count;
    let mut tilings = vec![D3D12_SUBRESOURCE_TILING::default(); subresource_count as usize];
    // SAFETY: valid live reserved texture and properly sized output slice.
    unsafe {
        host.device.GetResourceTiling(
            &texture,
            Some(&mut total_tiles),
            Some(&mut packed),
            None,
            Some(&mut num_sub),
            0,
            tilings.as_mut_ptr(),
        );
    }
    if total_tiles == 0 {
        STATS[ST_FALLBACK].fetch_add(1, Ordering::Relaxed);
        refuse(Refusal::Create, xbox_bytes);
        return None;
    }
    let total = total_tiles as usize;
    let overflow_needed = total.saturating_sub(pages.len());
    if overflow_needed > MAX_OVERFLOW_TILES {
        STATS[ST_FALLBACK].fetch_add(1, Ordering::Relaxed);
        refuse(Refusal::Overflow, xbox_bytes);
        tracing::debug!(
            total_tiles,
            xbox_pages = pages.len(),
            width = d.Width,
            height = d.Height,
            format = d.Format.0,
            "alias_rt: tile count exceeds xbox pages by >32, falling back to committed"
        );
        return None;
    }
    // Only the returned prefix contains the driver's subresource records.
    let Some(tilings) = tilings.get(..num_sub as usize) else {
        refuse(Refusal::Coverage, xbox_bytes);
        return None;
    };
    let Some(plans) = resource_regions(total_tiles, mips, slices, packed, tilings) else {
        tracing::debug!(total_tiles, mips, slices, num_sub, "alias_rt: refusing inconsistent host tiling metadata");
        refuse(Refusal::Coverage, xbox_bytes);
        return None;
    };
    let Some(layout) = GpuTileLayout::new(total, &plans) else {
        tracing::debug!(
            total_tiles,
            regions = plans.len(),
            format = d.Format.0,
            "alias_rt: refusing an incomplete or invalid GPU tile layout"
        );
        refuse(Refusal::Coverage, xbox_bytes);
        return None;
    };
    let Some(chunks) = ensure_chunks(&host.device, section, &pages[..total.min(pages.len())]) else {
        refuse(Refusal::Heap, xbox_bytes);
        return None;
    };
    let Some((overflow, mut overflow_lease)) = take_overflow_tiles(&host.device, overflow_needed) else {
        refuse(Refusal::Heap, xbox_bytes);
        return None;
    };
    let mut targets: Vec<TileTarget> = Vec::with_capacity(total);
    for &p in &pages[..total.min(pages.len())] {
        let c = p / CHUNK_TILES;
        let Some(h) = chunks.get(&c) else {
            refuse(Refusal::Heap, xbox_bytes);
            return None;
        };
        targets.push(TileTarget { heap: h.heap.clone(), tile: p % CHUNK_TILES, section_page: Some(p) });
    }
    for (_, heap, tile) in overflow {
        targets.push(TileTarget { heap, tile, section_page: None });
    }
    let Some(mapping) = layout.bind(section, &targets, section.queue_orders()?) else {
        refuse(Refusal::Coverage, xbox_bytes);
        return None;
    };
    drop(targets);
    // The section cache may retire before the texture and its recorded lists.
    overflow_lease.section_chunks.extend(chunks.into_values());
    if strict() {
        let shared_left_out = all_pages.saturating_sub(pages.len()) as u64;
        if shared_left_out > 0 {
            EVENTS[EV_BOUNDARY_TILES].fetch_add(shared_left_out, Ordering::Relaxed);
        }
    }

    // Execute UpdateTileMappings synchronously on the dedicated COPY queue so
    // page-table entries are committed before any recording/direct queue touches `texture`.
    let mapped = crate::host::with_copy_queue_sync(&host.device, |queue| mapping.enqueue(queue, &texture));
    if let Err(e) = mapped {
        tracing::warn!(error = %e, "alias_rt: UpdateTileMappings failed, falling back to committed");
        STATS[ST_FALLBACK].fetch_add(1, Ordering::Relaxed);
        refuse(Refusal::Heap, xbox_bytes);
        return None;
    }

    let n = STATS[ST_COUNT].fetch_add(1, Ordering::Relaxed) + 1;
    let virt = STATS[ST_VIRTUAL].fetch_add(u64::from(total_tiles) * TILE_BYTES, Ordering::Relaxed)
        + u64::from(total_tiles) * TILE_BYTES;
    let phys = STATS[ST_PHYSICAL].load(Ordering::Relaxed);
    if n == 1 || n.is_power_of_two() || n.is_multiple_of(50) {
        tracing::info!(
            aliased_rts = n,
            virtual_mb = virt >> 20,
            physical_mb = phys >> 20,
            saved_mb = virt.saturating_sub(phys) >> 20,
            overflow_tiles = STATS[ST_OVERFLOW].load(Ordering::Relaxed),
            fallbacks = STATS[ST_FALLBACK].load(Ordering::Relaxed),
            "physical-page transient RT aliasing active"
        );
    }
    if !shared {
        EVENTS[EV_SINGLE_VIEW].fetch_add(1, Ordering::Relaxed);
    }
    Some((texture, mapping.into_footprint(), overflow_lease))
}

/// The alias tests on the card: a device on the card `VICTORY_ADAPTER`
/// names, never on the RTX 5070 the game's benchmarks run on, with heap
/// tier 2 and tiled resources tier 2. `None`: not run (it says why).
#[cfg(test)]
fn test_device(test: &str) -> Option<ID3D12Device> {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    let Some((adapter, name, _)) = victory_shader::emit::host::hardware_adapter() else {
        eprintln!("{test}: not run: no hardware adapter");
        return None;
    };
    if name.contains("5070") || std::env::var_os("VICTORY_ADAPTER").is_none() {
        eprintln!("{test}: not run: VICTORY_ADAPTER must name a card other than the RTX 5070 (it is {name})");
        return None;
    }
    let mut dev: Option<ID3D12Device> = None;
    // SAFETY: plain hardware device creation.
    if unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut dev) }.is_err() {
        eprintln!("{test}: not run: no device on {name}");
        return None;
    }
    let device = dev?;
    let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: plain feature query.
    let ok = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut opts).cast(), std::mem::size_of_val(&opts) as u32)
    }
    .is_ok();
    if !ok
        || opts.ResourceHeapTier.0 < D3D12_RESOURCE_HEAP_TIER_2.0
        || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
    {
        eprintln!("{test}: not run: {name} lacks heap tier 2 or tiled resources tier 2");
        return None;
    }
    eprintln!("{test}: on {name}");
    Some(device)
}

#[cfg(test)]
fn test_section(handle: usize) -> SectionIdentity {
    SectionIdentity::for_test(handle, 1)
}

#[cfg(test)]
fn test_footprint(handle: usize, pages: &[u32]) -> AliasFootprint {
    AliasFootprint::new(test_section(handle), pages.iter().copied().map(Some).collect(), Arc::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    const RTV: u32 = 0x4;
    const UAV: u32 = 0x8;
    const SRV: u32 = 0x80;
    const COPY_SRC: u32 = 0x800;

    #[test]
    fn overflow_slots_recycle_released_tiles_without_growing_chunks() {
        let mut slots = OverflowSlots::new();
        let mut batch = Vec::new();
        for _ in 0..8 {
            if let Some(reused) = slots.pop_free() {
                batch.push(reused);
            } else {
                if slots.needs_chunk() {
                    slots.push_chunk();
                }
                batch.push(slots.take_fresh());
            }
        }
        assert_eq!(slots.chunks, 1);
        assert_eq!(slots.next_tile, 8);
        slots.release(&mut batch);
        assert!(batch.is_empty());

        // Allocating 8 tiles again across many cycles reuses the freed tiles and never allocates a 2nd chunk.
        for _ in 0..100 {
            let mut next = Vec::new();
            for _ in 0..8 {
                next.push(slots.pop_free().expect("reused tile"));
            }
            assert_eq!(slots.chunks, 1);
            assert_eq!(slots.next_tile, 8);
            slots.release(&mut next);
        }
    }

    #[test]
    fn coalesce_runs_merges_contiguous_tile_ranges() {
        assert_eq!(coalesce_runs(&[]), vec![]);
        assert_eq!(coalesce_runs(&[5]), vec![(5, 1)]);
        assert_eq!(coalesce_runs(&[0, 1, 2, 10, 11, 3, 4]), vec![(0, 3), (10, 2), (3, 2)]);
        assert_eq!(coalesce_runs(&[7, 7, 8]), vec![(7, 1), (7, 2)]);
    }

    #[test]
    fn alias_inheritance_requires_the_same_physical_page_at_each_tile() {
        let a = test_footprint(1, &[4, 5]);
        let reordered = test_footprint(1, &[5, 4]);
        let partial = test_footprint(1, &[5, 6]);
        let private = AliasFootprint::new(test_section(1), [Some(4), Some(5), None].into(), Arc::default());

        assert!(a.same_tile_bindings(&test_footprint(1, &[4, 5])));
        assert_eq!(a.ranges, reordered.ranges);
        assert!(!a.same_tile_bindings(&reordered));
        assert!(!a.same_tile_bindings(&partial));
        assert!(!a.same_tile_bindings(&test_footprint(2, &[4, 5])));
        assert!(!private.same_tile_bindings(&private.clone()));
    }

    #[test]
    fn depth_source_survives_partial_page_takeover_until_the_last_page_changes_owner() {
        let Some(device) = test_device("depth owner retention on partial page takeover") else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: TILE_BYTES,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut native = None;
        // SAFETY: this test resource is used only to observe destruction of its owner.
        unsafe {
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut native,
            ).unwrap();
        }
        let source = Arc::new(crate::resource::HostTexture::committed_fixture(native.unwrap(), 0));
        let weak = Arc::downgrade(&source);
        let mut owners = OwnerTable::default();
        let all = test_footprint(1, &[4, 5]);
        let left = test_footprint(1, &[4]);
        let right = test_footprint(1, &[5]);
        owners.sections.entry(all.section).or_default().depth_candidates.insert(11, weak.clone());
        owners.set_owner(&all, 11);
        drop(source);
        assert!(weak.upgrade().is_some(), "guest Release must preserve the physical producer");
        owners.set_owner(&right, 22);
        owners.set_owner(&right, 22);
        assert_eq!(owners.owner(all.section, 4), 11);
        assert_eq!(owners.owner(all.section, 5), 22);
        assert!(owners.retired_depth.is_empty(), "the remaining page keeps the source");
        let flight = weak.upgrade().expect("consumer captures the current source");
        owners.set_owner(&left, 22);
        assert_eq!(owners.retired_depth.len(), 1);
        owners.retired_depth.clear();
        assert_eq!(Arc::strong_count(&flight), 1, "the last page released the ledger's reference");
        drop(flight);
        assert!(weak.upgrade().is_none(), "retirement releases the last flight reference");
    }

    #[test]
    fn read_only_list_emits_no_aliasing_barrier() {
        let mut owners = OwnerTable::default();
        let fp = test_footprint(1, &[0, 1, 2, 3]);

        // List 1 writes resource A.
        let mut list1 = ListAliasTracker::<u64>::default();
        assert!(!list1.record_touch(10, &10, &fp, RTV));
        assert!(list1.resolve_prelude(&mut owners).is_empty());

        // List 2 only reads resource A (SRV / COPY_SOURCE): must emit zero
        // intra-list or prelude aliasing barriers so A's data/metadata stay intact.
        let mut list2 = ListAliasTracker::<u64>::default();
        assert!(!list2.record_touch(10, &10, &fp, SRV));
        assert!(!list2.record_touch(10, &10, &fp, COPY_SRC));
        assert!(!list2.has_writes());
        assert!(list2.resolve_prelude(&mut owners).is_empty());
    }

    #[test]
    fn same_resource_rmw_emits_no_spurious_aliasing_barrier() {
        let mut owners = OwnerTable::default();
        let fp = test_footprint(1, &[4, 5, 6, 7]);

        // Intra-list RTV -> SRV -> RTV on the same resource A.
        let mut list1 = ListAliasTracker::<u64>::default();
        assert!(!list1.record_touch(10, &10, &fp, RTV));
        assert!(!list1.record_touch(10, &10, &fp, SRV));
        assert!(!list1.record_touch(10, &10, &fp, RTV));
        assert!(list1.resolve_prelude(&mut owners).is_empty());

        // Cross-list second write to the same resource A with no other alias in between.
        let mut list2 = ListAliasTracker::<u64>::default();
        assert!(!list2.record_touch(10, &10, &fp, RTV));
        assert!(list2.resolve_prelude(&mut owners).is_empty());
    }

    #[test]
    fn cross_list_and_partial_overlap_handoffs_emit_prelude_barrier() {
        let mut owners = OwnerTable::default();
        let fp_a = test_footprint(1, &[0, 1, 2, 3]);
        let fp_b = test_footprint(1, &[2, 3, 4, 5]); // partial overlap with A
        let fp_c = test_footprint(1, &[6, 7]); // disjoint from A and B

        let mut list1 = ListAliasTracker::<u64>::default();
        assert!(!list1.record_touch(1, &1, &fp_a, RTV));
        assert!(list1.resolve_prelude(&mut owners).is_empty());

        // B overlaps pages 2..4 of A -> prelude barrier required for B; C is disjoint -> none.
        let mut list2 = ListAliasTracker::<u64>::default();
        assert!(!list2.record_touch(2, &2, &fp_b, UAV));
        assert!(!list2.record_touch(3, &3, &fp_c, RTV));
        assert_eq!(list2.resolve_prelude(&mut owners), vec![2]);

        // Now B owns 2..6 while A still owns 0..2; re-writing A overlaps 2..4 -> barrier for A.
        let mut list3 = ListAliasTracker::<u64>::default();
        assert!(!list3.record_touch(1, &1, &fp_a, RTV));
        assert_eq!(list3.resolve_prelude(&mut owners), vec![1]);

        // Freeing the section clears ownership.
        owners.section_gone(test_section(1));
        let mut list4 = ListAliasTracker::<u64>::default();
        assert!(!list4.record_touch(2, &2, &fp_b, RTV));
        assert!(list4.resolve_prelude(&mut owners).is_empty());
    }

    #[test]
    fn physical_generations_invalidate_only_overlapping_depth_owners() {
        let a = test_footprint(9, &[0, 1, 2]);
        let b = test_footprint(9, &[2, 3]);
        let disjoint = test_footprint(9, &[4]);
        let mut owners = OwnerTable::default();
        owners.set_owner(&a, 11);
        let input = owners.generation(&a, 11).unwrap();
        owners.set_owner(&disjoint, 33);
        assert_eq!(owners.generation(&a, 11), Some(input));
        owners.set_owner(&b, 22);
        assert_eq!(owners.generation(&a, 11), None);
        let neighbor = owners.generation(&disjoint, 33);
        owners.set_owner(&a, 11);
        assert!(owners.generation(&a, 11).unwrap() > input);
        assert_eq!(owners.generation(&b, 22), None);
        assert_eq!(owners.generation(&disjoint, 33), neighbor);
    }

    #[test]
    fn alias_ownership_isolated_when_the_same_section_handle_is_reused() {
        let old = AliasFootprint::new(SectionIdentity::for_test(1, 10), [Some(4), Some(5)].into(), Arc::default());
        let current = AliasFootprint::new(SectionIdentity::for_test(1, 11), [Some(4), Some(5)].into(), Arc::default());
        let mut owners = OwnerTable::default();
        owners.set_owner(&old, 1);
        assert_eq!(owners.owner(current.section, 4), 0);
        assert!(!owners.needs_barrier(&current, 2));

        let mut late = ListAliasTracker::<u64>::new(false);
        late.record_touch(3, &3, &old, RTV);
        assert_eq!(late.written_by_other(2, &current), None);

        owners.set_owner(&current, 2);
        owners.section_gone(old.section);
        assert_eq!(owners.owner(old.section, 4), 0);
        assert_eq!(owners.owner(current.section, 4), 2);

        // Work recorded against the retired backing can still submit. It
        // owns different physical heaps even when page numbers coincide.
        assert!(late.resolve_prelude(&mut owners).is_empty());
        assert_eq!(owners.owner(old.section, 4), 3);
        assert_eq!(owners.owner(current.section, 4), 2);
        assert!(!owners.needs_barrier(&current, 2));
    }

    #[test]
    fn alias_heap_chunks_follow_backing_generation_and_lease_lifetime() {
        let Some(device) = test_device("alias heap chunks are generation scoped and charged while leased") else { return };
        let baseline = allocated_bytes();
        let handle = usize::MAX;
        let register = || {
            crate::inplace::title_memory_section(handle, 2 * CHUNK_BYTES, false);
            SectionIdentity::registered_for_test(handle).unwrap()
        };
        let old = register();
        let old_chunks = ensure_chunks(&device, old, &[4]).expect("old backing chunk");
        let late_heap = create_tier2_heap(&device, CHUNK_BYTES).expect("staged old backing chunk");
        let late_chunks = [(1, Arc::new(HeapChunk::new(late_heap)))];

        let (_, mut lease) = take_overflow_tiles(&device, 0).unwrap();
        lease.section_chunks.extend(old_chunks.into_values());
        let current = std::thread::scope(|scope| scope.spawn(register).join().unwrap());
        assert_ne!(old, current);
        assert!(ensure_chunks(&device, old, &[4]).is_none());
        let mut out = HashMap::new();
        assert!(publish_chunks(old, &late_chunks, &mut out).is_none());
        assert!(out.is_empty());
        drop(late_chunks);
        assert_eq!(allocated_bytes(), baseline + CHUNK_BYTES, "only the held old backing remains");

        let current_chunks = ensure_chunks(&device, current, &[4]).expect("current backing chunk");
        assert_ne!(lease.section_chunks[0].heap, current_chunks[&0].heap);
        assert_eq!(allocated_bytes(), baseline + 2 * CHUNK_BYTES, "evicted but still held by the texture");
        let reused = ensure_chunks(&device, current, &[4]).expect("cached current backing chunk");
        assert!(Arc::ptr_eq(&reused[&0], &current_chunks[&0]));
        assert_eq!(allocated_bytes(), baseline + 2 * CHUNK_BYTES, "same heap charged once");
        drop(lease);
        assert_eq!(allocated_bytes(), baseline + CHUNK_BYTES, "final old backing holder released");

        crate::inplace::title_memory_section_gone(handle);
        drop(reused);
        drop(current_chunks);
        assert_eq!(allocated_bytes(), baseline);
    }

    #[test]
    fn intra_list_read_then_alias_write_defers_barrier_past_read() {
        let mut owners = OwnerTable::default();
        let fp = test_footprint(7, &[10, 11]);

        // List 1 writes A.
        let mut list1 = ListAliasTracker::<u64>::default();
        assert!(!list1.record_touch(100, &100, &fp, RTV));
        assert!(list1.resolve_prelude(&mut owners).is_empty());

        // List 2 first reads A, then writes B on the same pages, then writes B again.
        // B must get an intra-list aliasing barrier AFTER A's read (not in prelude,
        // which would invalidate A before List 2 reads it), and B's second write needs none.
        let mut list2 = ListAliasTracker::<u64>::default();
        assert!(!list2.record_touch(100, &100, &fp, SRV));
        assert!(list2.record_touch(200, &200, &fp, RTV));
        assert!(!list2.record_touch(200, &200, &fp, SRV));
        assert!(!list2.record_touch(200, &200, &fp, RTV));
        assert!(list2.resolve_prelude(&mut owners).is_empty());

        // Subsequent List 3 writing A sees B as global owner -> prelude barrier for A.
        let mut list3 = ListAliasTracker::<u64>::default();
        assert!(!list3.record_touch(100, &100, &fp, RTV));
        assert_eq!(list3.resolve_prelude(&mut owners), vec![100]);

        // Reset clears per-list state cleanly.
        list2.clear();
        assert!(!list2.has_writes());
        assert!(!list2.record_touch(200, &200, &fp, SRV));
    }

    #[test]
    fn aliased_rt_read_after_write_and_handoff_on_d3d12() {
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

        // On the card VICTORY_ADAPTER names, never the RTX 5070.
        let Some(device) = test_device("aliased_rt_read_after_write_and_handoff_on_d3d12") else { return };

        // SAFETY: self-contained synthetic D3D12 test exercising two reserved
        // 64x64 RGBA8 render targets aliased to the same 64 KiB Tier-2 heap tile.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("direct queue");
            let mapping_queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COPY,
                    ..Default::default()
                })
                .expect("tile mapping queue");
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("allocator");
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .expect("command list");
            list.Close().expect("initial close");
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            let event = CreateEventW(None, false, false, None).expect("event");
            let mut fence_val = 0u64;

            let mut heap: Option<ID3D12Heap> = None;
            device
                .CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: TILE_BYTES,
                        Properties: D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        Flags: D3D12_HEAP_FLAG_NONE,
                        ..Default::default()
                    },
                    &mut heap,
                )
                .expect("tier-2 heap");
            let heap = heap.expect("heap");

            let rt_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let make_rt = |init_state| -> ID3D12Resource {
                let mut r: Option<ID3D12Resource> = None;
                device
                    .CreateReservedResource(&rt_desc, init_state, None, &mut r)
                    .expect("reserved RT");
                let r = r.expect("reserved RT");
                let regions = [VirtualTiles { subresource: 0, width: 1, height: 1, packed: false, start: 0, count: 1 }];
                let layout = GpuTileLayout::new(1, &regions).unwrap();
                let target = [TileTarget { heap: heap.clone(), tile: 0, section_page: Some(0) }];
                let mapping = layout.bind(test_section(1), &target, Arc::default()).unwrap();
                mapping.enqueue(&mapping_queue, &r);
                assert_eq!(mapping.into_footprint().ranges, vec![(0, 1)]);
                r
            };
            let rt_a = make_rt(D3D12_RESOURCE_STATE_RENDER_TARGET);
            let rt_b = make_rt(D3D12_RESOURCE_STATE_RENDER_TARGET);
            fence_val += 1;
            crate::host::finish_copy_mapping(&mapping_queue, &fence, fence_val, event);

            let rtv_heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 2,
                    ..Default::default()
                })
                .expect("rtv heap");
            let inc = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
            let rtv_a = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            let rtv_b = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_a.ptr + inc as usize };
            device.CreateRenderTargetView(&rt_a, None, rtv_a);
            device.CreateRenderTargetView(&rt_b, None, rtv_b);

            let mut rb: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256 * 64 * 2,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb,
                )
                .expect("readback buffer");
            let rb = rb.expect("readback");

            let mut run = |f: &dyn Fn(&ID3D12GraphicsCommandList)| {
                alloc.Reset().expect("alloc reset");
                list.Reset(&alloc, None).expect("list reset");
                f(&list);
                list.Close().expect("list close");
                let cmd: ID3D12CommandList = windows::core::Interface::cast(&list).expect("cast");
                queue.ExecuteCommandLists(&[Some(cmd)]);
                fence_val += 1;
                queue.Signal(&fence, fence_val).expect("signal");
                if fence.GetCompletedValue() < fence_val {
                    fence.SetEventOnCompletion(fence_val, event).expect("event");
                    WaitForSingleObject(event, INFINITE);
                }
            };
            let copy_rt = |cmd: &ID3D12GraphicsCommandList, src: &ID3D12Resource, dst_off: u64| {
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(rb.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: dst_off,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: 64,
                                Height: 64,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(src.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                cmd.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
                let _ = std::mem::ManuallyDrop::into_inner(dst_loc.pResource);
                let _ = std::mem::ManuallyDrop::into_inner(src_loc.pResource);
            };
            let trans = |r: &ID3D12Resource, before, after| D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        // SAFETY: borrowed pointer live for the duration of `ResourceBarrier`.
                        pResource: std::mem::transmute_copy(r),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: before,
                        StateAfter: after,
                    }),
                },
            };
            let read_pixel = |off: usize| -> [u8; 4] {
                let mut ptr = std::ptr::null_mut();
                rb.Map(0, None, Some(&mut ptr)).expect("map");
                let px = *(ptr.cast::<u8>().add(off) as *const [u8; 4]);
                rb.Unmap(0, None);
                px
            };
            let assert_px = |got: [u8; 4], exp: [u8; 4], label: &str| {
                for i in 0..4 {
                    assert!(
                        got[i].abs_diff(exp[i]) <= 1,
                        "{label}: got {got:?}, expected {exp:?}"
                    );
                }
            };

            let fp = test_footprint(1, &[0]);
            let mut owners = OwnerTable::default();

            // List 1: clear RT A and transition to COPY_SOURCE.
            let mut t1 = ListAliasTracker::<usize>::default();
            assert!(!t1.record_touch(1, &0, &fp, RTV));
            assert!(!t1.record_touch(1, &0, &fp, COPY_SRC));
            assert!(t1.resolve_prelude(&mut owners).is_empty());
            run(&|cmd| {
                cmd.ClearRenderTargetView(rtv_a, &[0.25, 0.5, 0.75, 1.0], None);
                let b = trans(&rt_a, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
                cmd.ResourceBarrier(&[b]);
            });

            // List 2: read-only copy from RT A -> zero aliasing barriers, exact pixels preserved.
            let mut t2 = ListAliasTracker::<usize>::default();
            assert!(!t2.record_touch(1, &0, &fp, COPY_SRC));
            assert!(t2.resolve_prelude(&mut owners).is_empty());
            run(&|cmd| copy_rt(cmd, &rt_a, 0));
            assert_px(read_pixel(0), [64, 128, 191, 255], "list 2 readback of RT A");

            // List 3: cross-list handoff to RT B -> prelude aliasing barrier emitted for RT B.
            let mut t3 = ListAliasTracker::<usize>::default();
            assert!(!t3.record_touch(2, &1, &fp, RTV));
            assert!(!t3.record_touch(2, &1, &fp, COPY_SRC));
            assert_eq!(t3.resolve_prelude(&mut owners), vec![1]);
            run(&|cmd| {
                cmd.ResourceBarrier(&[aliasing_barrier(&rt_b)]);
                cmd.ClearRenderTargetView(rtv_b, &[0.75, 0.25, 0.5, 1.0], None);
                let b = trans(&rt_b, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
                cmd.ResourceBarrier(&[b]);
            });

            // List 4: read-only copy from RT B -> zero aliasing barriers, exact pixels preserved.
            let mut t4 = ListAliasTracker::<usize>::default();
            assert!(!t4.record_touch(2, &1, &fp, COPY_SRC));
            assert!(t4.resolve_prelude(&mut owners).is_empty());
            run(&|cmd| copy_rt(cmd, &rt_b, 0));
            assert_px(read_pixel(0), [191, 64, 128, 255], "list 4 readback of RT B");

            // List 5: intra-list read(RT B) followed by write(RT A) on the same tile.
            // Prelude must be empty (preserving RT B for the read), while the write to RT A
            // emits an intra-list aliasing barrier right after RT B's read.
            let mut t5 = ListAliasTracker::<usize>::default();
            assert!(!t5.record_touch(2, &1, &fp, COPY_SRC));
            assert!(t5.record_touch(1, &0, &fp, RTV));
            assert!(!t5.record_touch(1, &0, &fp, COPY_SRC));
            assert!(t5.resolve_prelude(&mut owners).is_empty());
            run(&|cmd| {
                copy_rt(cmd, &rt_b, 0);
                cmd.ResourceBarrier(&[aliasing_barrier(&rt_a)]);
                let b1 = trans(&rt_a, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
                cmd.ResourceBarrier(&[b1]);
                cmd.ClearRenderTargetView(rtv_a, &[0.1, 0.9, 0.2, 1.0], None);
                let b2 = trans(&rt_a, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
                cmd.ResourceBarrier(&[b2]);
                copy_rt(cmd, &rt_a, 256 * 64);
            });
            assert_px(read_pixel(0), [191, 64, 128, 255], "list 5 RT B read before handoff");
            assert_px(read_pixel(256 * 64), [26, 230, 51, 255], "list 5 RT A write after handoff");

            let _ = CloseHandle(event);
        }
    }
}

#[cfg(test)]
mod strict_tests {
    use super::*;

    const RTV: u32 = 0x4;
    const UAV: u32 = 0x8;
    const SRV: u32 = 0x80;

    #[test]
    fn mode1_leaves_a_write_after_a_first_read_without_any_barrier() {
        // The mode 1 gap: B read first in a list (stale), then written, after
        // A owned the pages: no intra-list barrier and no prelude barrier.
        let mut owners = OwnerTable::default();
        let fp = test_footprint(1, &[0, 1]);
        let mut l1 = ListAliasTracker::<u64>::new(false);
        assert!(!l1.record_touch(1, &1, &fp, RTV));
        l1.resolve_prelude(&mut owners);
        let mut l2 = ListAliasTracker::<u64>::new(false);
        assert!(!l2.record_touch(2, &2, &fp, SRV));
        assert!(!l2.record_touch(2, &2, &fp, RTV));
        assert!(l2.resolve_prelude(&mut owners).is_empty(), "mode 1 emits nothing here");
        // Mode 2 activates B in the prelude.
        let mut owners = OwnerTable::default();
        let mut l1 = ListAliasTracker::<u64>::new(true);
        assert!(!l1.record_touch(1, &1, &fp, RTV));
        assert_eq!(l1.resolve_prelude(&mut owners), vec![1], "first write on never-written pages");
        let mut l2 = ListAliasTracker::<u64>::new(true);
        assert!(!l2.record_touch(2, &2, &fp, SRV));
        assert!(!l2.record_touch(2, &2, &fp, RTV));
        assert_eq!(l2.resolve_prelude(&mut owners), vec![2]);
    }

    #[test]
    fn strict_activates_once_per_takeover_and_never_for_reads_only() {
        let mut owners = OwnerTable::default();
        let a = test_footprint(3, &[4, 5, 6]);
        let b = test_footprint(3, &[6, 7]);
        let mut l1 = ListAliasTracker::<u64>::new(true);
        assert!(!l1.record_touch(10, &10, &a, RTV));
        assert_eq!(l1.resolve_prelude(&mut owners), vec![10]);
        // A again: it owns all its pages, no activation.
        let mut l2 = ListAliasTracker::<u64>::new(true);
        assert!(!l2.record_touch(10, &10, &a, RTV));
        assert!(l2.resolve_prelude(&mut owners).is_empty());
        // B only read: nothing.
        let mut l3 = ListAliasTracker::<u64>::new(true);
        assert!(!l3.record_touch(20, &20, &b, SRV));
        assert!(l3.resolve_prelude(&mut owners).is_empty());
        // Intra-list takeover: A read, then B written -> activation in the list.
        let mut l4 = ListAliasTracker::<u64>::new(true);
        assert!(!l4.record_touch(10, &10, &a, SRV));
        assert!(l4.record_touch(20, &20, &b, RTV));
        assert!(!l4.record_touch(20, &20, &b, RTV), "a second write of B is no activation");
        assert!(l4.resolve_prelude(&mut owners).is_empty());
        // A written again after B took page 6: prelude activation.
        let mut l5 = ListAliasTracker::<u64>::new(true);
        assert!(!l5.record_touch(10, &10, &a, RTV));
        assert_eq!(l5.resolve_prelude(&mut owners), vec![10]);
    }

    #[test]
    fn tile_ownership_finds_two_live_textures_on_one_tile() {
        let mut owners = OwnerTable::default();
        let a = test_footprint(9, &[0, 1, 2, 3]);
        let b = test_footprint(9, &[3, 4]);
        let c = test_footprint(9, &[8]);
        let mut l1 = ListAliasTracker::<u64>::new(true);
        l1.record_touch(1, &1, &a, RTV);
        l1.resolve_prelude(&mut owners);
        let mut l2 = ListAliasTracker::<u64>::new(true);
        l2.record_touch(2, &2, &b, RTV);
        // In the list: A's page 3 written by B since.
        assert_eq!(l2.written_by_other(1, &a), Some(2));
        assert_eq!(l2.written_by_other(2, &b), None);
        assert_eq!(l2.written_by_other(3, &c), None);
        l2.resolve_prelude(&mut owners);
        // Across lists: a read of A now finds B's writes on page 3.
        let l3 = ListAliasTracker::<u64>::new(true);
        assert_eq!(l3.local_writer_conflict(1, &a, |p| Some(owners.owner(test_section(9), p))), Some(2));
        assert_eq!(l3.local_writer_conflict(2, &b, |p| Some(owners.owner(test_section(9), p))), None);
        // A written again in the list: its own writes count before the table's.
        let mut l4 = ListAliasTracker::<u64>::new(true);
        l4.record_touch(1, &1, &a, RTV);
        assert_eq!(l4.local_writer_conflict(1, &a, |p| Some(owners.owner(test_section(9), p))), None);
        assert_eq!(l4.local_writer_conflict(2, &b, |p| Some(owners.owner(test_section(9), p))), Some(1));
    }

    #[test]
    fn whole_pages_leave_out_pages_shared_with_neighbours() {
        let k = TILE_BYTES as usize;
        // Aligned both ends: all pages.
        assert_eq!(whole_pages(4 * k, 2 * TILE_BYTES, &[7, 8]), Ok(vec![7, 8]));
        // Starts inside a page: the first goes (and the last, shared at the end).
        assert_eq!(whole_pages(4 * k + 4096, 2 * TILE_BYTES, &[7, 8, 9]), Ok(vec![8]));
        // Ends inside a page: the last goes.
        assert_eq!(whole_pages(4 * k, TILE_BYTES + 4096, &[7, 8]), Ok(vec![7]));
        // Inside two pages shared at both ends: refused.
        assert_eq!(whole_pages(4 * k + 4096, TILE_BYTES, &[7, 8]), Err(Refusal::Boundary));
        // A page twice: refused.
        assert_eq!(whole_pages(4 * k, 3 * TILE_BYTES, &[7, 8, 7]), Err(Refusal::RepeatedPage));
    }

    #[test]
    fn coverage_needs_every_tile_once() {
        assert!(covers_exactly(4, &[(0, 2), (2, 2)]));
        assert!(!covers_exactly(4, &[(0, 2)]), "a second plane left unmapped");
        assert!(!covers_exactly(4, &[(0, 3), (2, 2)]), "a tile mapped twice");
        assert!(!covers_exactly(4, &[(3, 2)]), "past the end");
        assert!(covers_exactly(0, &[]));
    }

    /// The false conflicts of the record-time check: lists are translated
    /// on several threads (`VICTORY_THIN=1`). K writes A, L reads A, K is
    /// submitted before L; the previous frame's M wrote B on A's pages. L
    /// read the owners while K was not yet submitted and found B. Checked
    /// at submission, L finds A.
    #[test]
    fn reads_are_judged_in_submission_order_not_recording_order() {
        let mut owners = OwnerTable::default();
        let a = test_footprint(5, &[10, 11, 12]);
        let b = test_footprint(5, &[11, 12, 13]);
        // The previous frame: B written last.
        let mut m = ListAliasTracker::<u64>::new(true);
        m.record_use(2, &2, &b, RTV, Via::Bind);
        assert!(m.read_conflicts(&owners).is_empty());
        m.resolve_prelude(&mut owners);
        // L records first (another thread), K after; K is submitted first.
        let mut l = ListAliasTracker::<u64>::new(true);
        let touch = l.record_use(1, &1, &a, SRV, Via::Bind);
        assert_eq!(touch.conflict, None, "nothing written in L before the read");
        // What the record-time check saw: B owns pages 11 and 12.
        assert_eq!(l.local_writer_conflict(1, &a, |p| Some(owners.owner(test_section(5), p))), Some(2));
        let mut k = ListAliasTracker::<u64>::new(true);
        assert!(!k.record_use(1, &1, &a, RTV, Via::Bind).activate);
        assert!(k.read_conflicts(&owners).is_empty());
        assert_eq!(k.resolve_prelude(&mut owners), vec![1], "K activates A");
        assert!(l.read_conflicts(&owners).is_empty(), "at L's submission A is A's");
        l.resolve_prelude(&mut owners);
        // Without K, the read is real: B's writes, by a binding.
        let mut m2 = ListAliasTracker::<u64>::new(true);
        m2.record_use(2, &2, &b, RTV, Via::Bind);
        m2.resolve_prelude(&mut owners);
        let mut l2 = ListAliasTracker::<u64>::new(true);
        l2.record_use(1, &1, &a, SRV, Via::Barrier);
        l2.record_use(1, &1, &a, SRV, Via::Bind);
        assert_eq!(l2.reads.len(), 1, "the same pages, one read");
        assert_eq!(l2.read_conflicts(&owners), vec![ReadConflict {
            serial: 1,
            via: Via::Bind,
            writer: 2,
            writer_via: Via::Bind,
            at_submission: true,
            site: Site::Unnamed,
            vouched: false,
        }]);
    }

    #[test]
    fn a_read_after_another_write_in_the_list_is_found_at_once() {
        let owners = OwnerTable::default();
        let a = test_footprint(5, &[0, 1, 2, 3]);
        let b = test_footprint(5, &[2, 3]);
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use(1, &1, &a, RTV, Via::Bind);
        assert!(l.record_use(2, &2, &b, 0x8, Via::Barrier).activate, "B takes A's pages in the list");
        let touch = l.record_use(1, &1, &a, SRV, Via::Bind);
        assert_eq!(
            touch.conflict,
            Some(ReadConflict {
                serial: 1,
                via: Via::Bind,
                writer: 2,
                writer_via: Via::Barrier,
                at_submission: false,
                site: Site::Unnamed,
                vouched: false,
            })
        );
        assert!(!l.has_reads(), "every page of A was written in the list");
        assert!(l.read_conflicts(&owners).is_empty());
        // A title barrier alone is told apart.
        let touch = l.record_use(1, &1, &a, 0x0, Via::Barrier);
        assert_eq!(touch.conflict.map(|c| c.via), Some(Via::Barrier));
    }

    #[test]
    fn pages_the_list_did_not_write_wait_for_submission() {
        let mut owners = OwnerTable::default();
        let a = test_footprint(5, &[0, 1, 2, 3, 4, 5]);
        let c = test_footprint(5, &[0, 1]);
        let d = test_footprint(5, &[4]);
        let mut before = ListAliasTracker::<u64>::new(true);
        before.record_use(3, &3, &c, RTV, Via::Other);
        before.resolve_prelude(&mut owners);
        let mut l = ListAliasTracker::<u64>::new(true);
        // A written on pages 2..4 in the list (a second footprint of it).
        let part = test_footprint(5, &[2, 3]);
        l.record_use(1, &1, &part, RTV, Via::Bind);
        l.record_use(4, &4, &d, RTV, Via::Bind);
        let touch = l.record_use(1, &1, &a, SRV, Via::Other);
        assert_eq!(touch.conflict.map(|c| c.writer), Some(4), "page 4: D in the list");
        assert_eq!(l.reads[0].ranges, vec![(0, 2), (5, 6)], "pages 0, 1 and 5 wait");
        let found = l.read_conflicts(&owners);
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].writer, found[0].writer_via, found[0].via), (3, Via::Other, Via::Other));
    }

    #[test]
    fn reads_are_not_kept_unless_checked() {
        let a = test_footprint(5, &[0, 1]);
        let mut l = ListAliasTracker::<u64>::new(false);
        l.record_use(1, &1, &a, SRV, Via::Bind);
        assert!(!l.has_reads());
        let mut l = ListAliasTracker::<u64>::new(false).with_reads(true);
        l.record_use(1, &1, &a, SRV, Via::Bind);
        assert!(l.has_reads());
        l.clear();
        assert!(!l.has_reads());
    }

    #[test]
    fn owner_via_bits_leave_the_serial_compare_alone() {
        let mut owners = OwnerTable::default();
        let a = test_footprint(6, &[7, 8]);
        owners.set_owner_via(&a, 9, Via::Other);
        assert_eq!(owners.owner(test_section(6), 7), 9);
        assert!(!owners.needs_activation(&a, 9));
        assert!(!owners.needs_barrier(&a, 9));
        assert!(owners.needs_activation(&a, 10));
        assert_eq!(owners.other_writer(test_section(6), &[(7, 9)], 10), Some((9, Via::Other)));
        assert_eq!(owners.other_writer(test_section(6), &[(7, 9)], 9), None);
        assert_eq!(owners.other_writer(test_section(6), &[(100, 200)], 10), None, "past the table");
    }

    #[test]
    fn discard_states_follow_the_flags() {
        assert_eq!(discard_state(0x1 | 0x4), Some(0x4));
        assert_eq!(discard_state(0x2), Some(0x10));
        assert_eq!(discard_state(0x4), None, "unordered access only: the aliasing barrier alone");
        assert_eq!(discard_state(0x8), None);
        // Where the activations without a discard are counted.
        assert_eq!(activation_without_discard(0x4, false), EV_UAV_ONLY);
        assert_eq!(activation_without_discard(0x4, true), EV_UAV_ONLY);
        assert_eq!(activation_without_discard(0x1 | 0x4, true), EV_INIT_BY_CLEAR);
        assert_eq!(activation_without_discard(0x2, true), EV_INIT_BY_CLEAR);
        assert_eq!(activation_without_discard(0x0, false), EV_NO_INIT);
    }

    /// A render target, depth or unordered access binding is a write: a
    /// binding that takes another texture's tiles is an activation, never
    /// a read conflict, in the list or across lists.
    #[test]
    fn output_bindings_are_writes_not_reads() {
        const UAV: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const DEPTH_READ: u32 = 0x20;
        let a = test_footprint(2, &[0, 1, 2, 3]);
        let b = test_footprint(2, &[2, 3]);
        for wanted in [RTV, UAV, DEPTH_WRITE, RTV | UAV] {
            let mut l = ListAliasTracker::<u64>::new(true);
            // A in the list, then B bound for output over A's pages.
            l.record_use(1, &1, &a, RTV, Via::Bind);
            let touch = l.record_use(2, &2, &b, wanted, Via::Bind);
            assert!(touch.activate, "{wanted:#x}: an activation in the list");
            assert_eq!(touch.conflict, None, "{wanted:#x}: no read");
            assert!(!l.has_reads());
            // B first in its list, across lists: a prelude activation, no read.
            let mut owners = OwnerTable::default();
            let mut k = ListAliasTracker::<u64>::new(true);
            k.record_use(1, &1, &a, RTV, Via::Bind);
            k.resolve_prelude(&mut owners);
            let mut m = ListAliasTracker::<u64>::new(true);
            let touch = m.record_use(2, &2, &b, wanted, Via::Bind);
            assert_eq!((touch.activate, touch.conflict), (false, None));
            assert!(m.read_conflicts(&owners).is_empty(), "{wanted:#x}: no read at submission");
            assert_eq!(m.resolve_prelude(&mut owners), vec![2]);
        }
        // A depth the draw only tests is a read of it.
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use(2, &2, &b, RTV, Via::Bind);
        let touch = l.record_use(1, &1, &a, DEPTH_READ, Via::Bind);
        assert_eq!(touch.conflict.map(|c| (c.via, c.writer)), Some((Via::Bind, 2)));
        // A slot unsampled is never made a write, and a write never Idle.
        assert_eq!(idle_demoted(Via::Bind, false, Some(false)), Via::Idle);
        assert_eq!(idle_demoted(Via::Bind, false, Some(true)), Via::Bind);
        assert_eq!(idle_demoted(Via::Bind, false, None), Via::Bind, "marks off: a read");
        assert_eq!(idle_demoted(Via::Bind, true, Some(false)), Via::Bind);
        assert_eq!(idle_demoted(Via::Other, false, Some(false)), Via::Other);
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use(1, &1, &a, RTV, Via::Bind);
        let touch = l.record_use(2, &2, &b, RTV, Via::Idle);
        assert!(touch.activate);
        assert_eq!(l.writes.last().map(|w| w.via), Some(Via::Bind), "an output binding is a binding's write");
    }

    /// The overlap is judged page by page: a read of pages only some of
    /// which another texture took finds it; a read whose pages lie beside
    /// the other's finds nothing, and pages the reader wrote itself since
    /// are its own.
    #[test]
    fn partial_page_overlap_is_judged_per_page() {
        let mut owners = OwnerTable::default();
        // W (2560x1440-like) over pages 10..20; R inside it on 14..16, S
        // beside it on 21..23, one texture across its end on 19..21.
        let w = test_footprint(7, &(10..20).collect::<Vec<_>>());
        let r = test_footprint(7, &[14, 15]);
        let s = test_footprint(7, &[21, 22]);
        let straddle = test_footprint(7, &[19, 20]);
        let mut l0 = ListAliasTracker::<u64>::new(true);
        l0.record_use(2, &2, &r, RTV, Via::Bind);
        l0.record_use(3, &3, &s, RTV, Via::Bind);
        l0.record_use(4, &4, &straddle, RTV, Via::Bind);
        l0.resolve_prelude(&mut owners);
        let mut l1 = ListAliasTracker::<u64>::new(true);
        l1.record_use(1, &1, &w, RTV, Via::Bind);
        l1.resolve_prelude(&mut owners);
        let mut l2 = ListAliasTracker::<u64>::new(true);
        l2.record_use(2, &2, &r, SRV, Via::Bind);
        l2.record_use(3, &3, &s, SRV, Via::Bind);
        l2.record_use(4, &4, &straddle, SRV, Via::Bind);
        let found: Vec<(u64, u64)> = l2.read_conflicts(&owners).iter().map(|c| (c.serial, c.writer)).collect();
        assert_eq!(found, vec![(2, 1), (4, 1)], "R inside W and the straddler's page 19; S beside W is intact");
        // R wrote one of its two pages again since W: the other is still W's.
        let half = test_footprint(7, &[14]);
        let mut l3 = ListAliasTracker::<u64>::new(true);
        l3.record_use(2, &2, &half, RTV, Via::Bind);
        let touch = l3.record_use(2, &2, &r, SRV, Via::Bind);
        assert_eq!(touch.conflict, None);
        assert_eq!(l3.reads[0].ranges, vec![(15, 16)], "only page 15 waits for submission");
        assert_eq!(l3.read_conflicts(&owners).iter().map(|c| c.writer).collect::<Vec<_>>(), vec![1]);
        // All of R written again: nothing.
        let mut l4 = ListAliasTracker::<u64>::new(true);
        l4.record_use(2, &2, &r, RTV, Via::Bind);
        l4.record_use(2, &2, &r, SRV, Via::Bind);
        assert!(!l4.has_reads());
    }

    /// Lists of one submission are judged in its order: K (the takeover)
    /// before L (the read) is a conflict; L before K is none, and K's
    /// takeover is then an activation of W only.
    #[test]
    fn lists_of_one_submission_are_judged_in_its_order() {
        let r = test_footprint(4, &[0, 1]);
        let w = test_footprint(4, &[0, 1, 2]);
        let start = || {
            let mut owners = OwnerTable::default();
            let mut l0 = ListAliasTracker::<u64>::new(true);
            l0.record_use(1, &1, &r, RTV, Via::Bind);
            l0.resolve_prelude(&mut owners);
            owners
        };
        let list = |serial, fp: &AliasFootprint, state| {
            let mut l = ListAliasTracker::<u64>::new(true);
            l.record_use(serial, &serial, fp, state, Via::Bind);
            l
        };
        // The submission [K, L]: each resolved in turn as `Host::submit` does.
        let mut owners = start();
        let (k, l) = (list(2, &w, RTV), list(1, &r, SRV));
        assert!(k.read_conflicts(&owners).is_empty());
        assert_eq!(k.resolve_prelude(&mut owners), vec![2]);
        let found = l.read_conflicts(&owners);
        assert_eq!(found.iter().map(|c| (c.serial, c.writer, c.at_submission)).collect::<Vec<_>>(), vec![(1, 2, true)]);
        l.resolve_prelude(&mut owners);
        // The submission [L, K].
        let mut owners = start();
        let (k, l) = (list(2, &w, RTV), list(1, &r, SRV));
        assert!(l.read_conflicts(&owners).is_empty(), "R is still R's when L runs");
        assert!(l.resolve_prelude(&mut owners).is_empty());
        assert_eq!(k.resolve_prelude(&mut owners), vec![2]);
        // One list, read then takeover: the read is R's, the takeover an activation in the list.
        let mut owners = start();
        let mut one = ListAliasTracker::<u64>::new(true);
        assert_eq!(one.record_use(1, &1, &r, SRV, Via::Bind).conflict, None);
        assert!(one.record_use(2, &2, &w, RTV, Via::Bind).activate);
        assert!(one.read_conflicts(&owners).is_empty());
        one.resolve_prelude(&mut owners);
    }

    /// Who made the read and who made the write decide what a conflict is:
    /// the layer's on either side is a hazard; the title's on both reads
    /// what the console reads there; barriers and unsampled slots read
    /// nothing. The owner table keeps the layer's writes as such.
    #[test]
    fn conflicts_are_told_apart_by_who_made_them() {
        let c = |via, writer_via| ReadConflict { serial: 1, via, writer: 2, writer_via, at_submission: true, site: Site::Unnamed, vouched: false };
        assert_eq!(conflict_kind(&c(Via::Bind, Via::Bind)), ConflictKind::TitleBound);
        assert_eq!(conflict_kind(&c(Via::Other, Via::Barrier)), ConflictKind::TitleCopied);
        assert_eq!(conflict_kind(&c(Via::Layer, Via::Bind)), ConflictKind::LayerRead);
        assert_eq!(conflict_kind(&c(Via::Bind, Via::Layer)), ConflictKind::LayerWriter);
        assert_eq!(conflict_kind(&c(Via::Idle, Via::Layer)), ConflictKind::Unsampled);
        assert_eq!(conflict_kind(&c(Via::Barrier, Via::Layer)), ConflictKind::Barrier);
        assert!(ConflictKind::LayerRead.hazard() && ConflictKind::LayerWriter.hazard());
        assert!(!ConflictKind::TitleBound.hazard() && !ConflictKind::Unsampled.hazard());
        // Every Via survives the owner table's bits.
        let mut owners = OwnerTable::default();
        let a = test_footprint(6, &[7]);
        for via in [Via::Barrier, Via::Bind, Via::Other, Via::Layer, Via::Idle] {
            owners.set_owner_via(&a, SERIAL_MASK, via);
            assert_eq!(owners.other_writer(test_section(6), &[(7, 8)], 1), Some((SERIAL_MASK, via)));
        }
        // A write of the layer's into a texture that holds its pages is as
        // the title's; into one whose pages another took, the layer's.
        let t = test_footprint(11, &[0, 1]);
        let r = test_footprint(11, &[1]);
        let mut owners = OwnerTable::default();
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use(5, &5, &t, RTV, Via::Bind);
        l.resolve_prelude(&mut owners);
        let mut up = ListAliasTracker::<u64>::new(true);
        up.record_use(5, &5, &t, 0x8, Via::Layer);
        up.resolve_prelude(&mut owners);
        assert_eq!(owners.other_writer(test_section(11), &[(1, 2)], 6), Some((5, Via::Other)), "the upscaler's output, live");
        let mut take = ListAliasTracker::<u64>::new(true);
        take.record_use(6, &6, &r, RTV, Via::Bind);
        take.resolve_prelude(&mut owners);
        let mut up = ListAliasTracker::<u64>::new(true);
        up.record_use(5, &5, &t, 0x8, Via::Layer);
        assert_eq!(up.resolve_prelude(&mut owners), vec![5], "revived: activated");
        assert_eq!(owners.other_writer(test_section(11), &[(1, 2)], 6), Some((5, Via::Layer)));
        let mut read = ListAliasTracker::<u64>::new(true);
        read.record_use(6, &6, &r, SRV, Via::Bind);
        let found = read.read_conflicts(&owners);
        assert_eq!(found.iter().map(conflict_kind).collect::<Vec<_>>(), vec![ConflictKind::LayerWriter]);
        // The most real read of the same pages is kept: the layer's first.
        let mut before = ListAliasTracker::<u64>::new(true);
        let mut owners = OwnerTable::default();
        let b = test_footprint(6, &[7, 8]);
        before.record_use(2, &2, &b, RTV, Via::Bind);
        before.resolve_prelude(&mut owners);
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use(1, &1, &a, SRV, Via::Idle);
        assert_eq!(l.read_conflicts(&owners)[0].via, Via::Idle);
        l.record_use(1, &1, &a, SRV, Via::Bind);
        assert_eq!(l.read_conflicts(&owners)[0].via, Via::Bind);
        l.record_use(1, &1, &a, SRV, Via::Layer);
        assert_eq!(l.read_conflicts(&owners)[0].via, Via::Layer);
    }

    /// A first write that sets every texel is the initialisation: its
    /// activation, in the prelude or in the list, needs no discard. A read
    /// first, or a write of part, keeps it.
    #[test]
    fn a_whole_clear_first_needs_no_discard() {
        let a = test_footprint(8, &[0, 1]);
        let b = test_footprint(8, &[1, 2]);
        let taken = || {
            let mut owners = OwnerTable::default();
            let mut l = ListAliasTracker::<u64>::new(true);
            l.record_use(2, &2, &b, RTV, Via::Bind);
            l.resolve_prelude(&mut owners);
            owners
        };
        let mut owners = taken();
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use_init(1, &1, &a, RTV, Via::Other, true);
        l.record_use(1, &1, &a, RTV, Via::Bind);
        assert_eq!(l.resolve_prelude_init(&mut owners), vec![(1, true)]);
        let mut owners = taken();
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use(1, &1, &a, RTV, Via::Bind);
        assert_eq!(l.resolve_prelude_init(&mut owners), vec![(1, false)], "a draw first: discarded");
        let mut owners = taken();
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use(1, &1, &a, SRV, Via::Bind);
        l.record_use_init(1, &1, &a, RTV, Via::Other, true);
        assert_eq!(l.resolve_prelude_init(&mut owners), vec![(1, false)], "a read first: discarded");
        // A read state is never an initialisation.
        let mut l = ListAliasTracker::<u64>::new(true);
        assert!(!l.record_use_init(1, &1, &a, SRV, Via::Other, true).init);
        // In the list: B's whole clear over A's page activates B without a discard.
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use(1, &1, &a, RTV, Via::Bind);
        let touch = l.record_use_init(2, &2, &b, RTV, Via::Other, true);
        assert!(touch.activate && touch.init);
        let touch = l.record_use(1, &1, &a, RTV, Via::Bind);
        assert!(touch.activate && !touch.init);
        // What a clear without rectangles covers whole.
        let d = |levels, layers| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            MipLevels: levels,
            DepthOrArraySize: layers,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        assert!(whole_desc(&d(1, 1)));
        assert!(!whole_desc(&d(2, 1)), "a view is one level of several");
        assert!(!whole_desc(&d(1, 6)), "a view may be one layer");
        assert!(stencil_format(45) && stencil_format(19) && stencil_format(44));
        assert!(!stencil_format(40) && !stencil_format(55), "D32 and D16 have no stencil");
    }

    /// What the layer may read where the title does not: a texture whose
    /// last use in the list was its own title use (a binding's read, a
    /// title copy, any write of it), nothing on its pages since. The
    /// layer's own reads keep that, vouch for nothing themselves; another
    /// texture's touch, a barrier, a slot unsampled, a page the list never
    /// touched: not held.
    #[test]
    fn the_title_vouches_for_a_layer_read_in_its_list() {
        let a = test_footprint(1, &[0, 1]);
        let b = test_footprint(1, &[1, 2]);
        let layer_read = |l: &mut ListAliasTracker<u64>, serial: u64, fp: &AliasFootprint| {
            l.record_use_site(serial, &serial, fp, SRV, Via::Layer, false, Site::MirrorLight)
        };
        let mut l = ListAliasTracker::<u64>::new(true);
        assert!(!l.held_by(1, &a), "nothing in the list yet");
        l.record_use(1, &1, &a, SRV, Via::Bind);
        assert!(l.held_by(1, &a), "the mask's draw read it");
        layer_read(&mut l, 1, &a);
        assert!(l.held_by(1, &a), "the layer's read changes nothing");
        assert!(!l.held_by(2, &b));
        l.record_use(2, &2, &b, RTV, Via::Bind);
        assert!(!l.held_by(1, &a), "B took page 1");
        assert!(l.held_by(1, &test_footprint(1, &[0])), "page 0 is still A's");
        assert!(l.held_by(2, &b));
        // Uses that vouch for nothing.
        for via in [Via::Barrier, Via::Idle, Via::Layer] {
            let mut l = ListAliasTracker::<u64>::new(true);
            l.record_use(1, &1, &a, SRV, via);
            assert!(!l.held_by(1, &a), "{via:?}");
        }
        // Writes of its own do, also the layer's (its own output).
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use(1, &1, &a, UAV, Via::Layer);
        assert!(l.held_by(1, &a));
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use(1, &1, &a, RTV, Via::Bind);
        l.record_use(1, &1, &a, SRV, Via::Barrier);
        assert!(l.held_by(1, &a), "its own barrier after its write");
        // Vouched on page 0 only, then T on page 1, then the layer reads A
        // whole: page 0 stays held, page 1 is A's now but unvouched.
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use(1, &1, &test_footprint(1, &[0]), SRV, Via::Bind);
        l.record_use(3, &3, &test_footprint(1, &[1]), SRV, Via::Bind);
        layer_read(&mut l, 1, &a);
        assert!(l.held_by(1, &test_footprint(1, &[0])));
        assert!(!l.held_by(1, &a));
        assert!(!l.held_by(3, &test_footprint(1, &[1])), "A touched page 1 after T");
        // Another section is another page.
        assert!(!l.held_by(1, &test_footprint(2, &[0])));
        // Unchecked reads (mode 1 without the check) keep no record.
        let mut l = ListAliasTracker::<u64>::new(false);
        l.record_use(1, &1, &a, SRV, Via::Bind);
        assert!(!l.held_by(1, &a));
        l.clear();
    }

    /// The layer's reads that found another texture's writes, told apart:
    /// at a site that stands in for the title's read, vouched for by the
    /// title's own use earlier in the list (or a title binding's read of
    /// the same pages), else a hazard; each with its site.
    #[test]
    fn layer_reads_are_told_apart_by_site_and_vouch() {
        let a = test_footprint(4, &[0, 1]);
        let b = test_footprint(4, &[1, 2]);
        let taken = || {
            let mut owners = OwnerTable::default();
            let mut l = ListAliasTracker::<u64>::new(true);
            l.record_use(1, &1, &a, RTV, Via::Bind);
            l.resolve_prelude(&mut owners);
            let mut l = ListAliasTracker::<u64>::new(true);
            l.record_use(2, &2, &b, RTV, Via::Bind);
            l.resolve_prelude(&mut owners);
            owners
        };
        let owners = taken();
        let found = |l: &ListAliasTracker<u64>| -> Vec<(ConflictKind, Site)> {
            l.read_conflicts(&owners).iter().map(|c| (conflict_kind(c), c.site)).collect()
        };
        // The ambient pass alone: a hazard, named.
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use_site(1, &1, &a, SRV, Via::Layer, false, Site::Ambient);
        assert_eq!(found(&l), vec![(ConflictKind::LayerRead, Site::Ambient)]);
        assert!(ConflictKind::LayerRead.hazard());
        // A title binding read the same pages in the list first: vouched.
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use(1, &1, &a, SRV, Via::Bind);
        l.record_use_site(1, &1, &a, SRV, Via::Layer, false, Site::MirrorLight);
        assert_eq!(l.reads.len(), 1);
        assert_eq!(found(&l), vec![(ConflictKind::LayerVouched, Site::MirrorLight)]);
        assert!(!ConflictKind::LayerVouched.hazard());
        // A barrier first vouches for nothing.
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use(1, &1, &a, SRV, Via::Barrier);
        l.record_use_site(1, &1, &a, SRV, Via::Layer, false, Site::HudCopy);
        assert_eq!(found(&l), vec![(ConflictKind::LayerRead, Site::HudCopy)]);
        // The upscaler's inputs stand in for the title's dispatch.
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use_site(1, &1, &a, SRV, Via::Layer, false, Site::Dlss);
        assert_eq!(found(&l), vec![(ConflictKind::LayerStandIn, Site::Dlss)]);
        assert!(!ConflictKind::LayerStandIn.hazard());
        // A title read keeps no site.
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use_site(1, &1, &a, SRV, Via::Bind, false, Site::Ambient);
        assert_eq!(found(&l), vec![(ConflictKind::TitleBound, Site::Unnamed)]);
        // In the list's own order: A written, B over it, the layer reads A.
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use(1, &1, &a, RTV, Via::Bind);
        l.record_use(2, &2, &b, RTV, Via::Bind);
        assert!(!l.held_by(1, &a));
        let c = l.record_use_site(1, &1, &a, SRV, Via::Layer, false, Site::Ambient).conflict.expect("found at once");
        assert_eq!((conflict_kind(&c), c.site, c.vouched), (ConflictKind::LayerRead, Site::Ambient, false));
        // The sites' names and indices agree.
        for i in 0..SITES {
            assert_eq!(Site::from_index(i) as usize, i);
            assert_eq!(Site::from_index(i).name(), SITE_NAMES[i]);
        }
        const { assert!(SITES <= 16, "a bit each in PendingRead::sites") };
    }

    /// The twin copies a list's prelude makes run ahead of the list: judged
    /// first, a copy into an aliased depth texture whose pages another took
    /// is activated, and its pages are the depth texture's for the list;
    /// a copy out of it reads what the lists before left.
    #[test]
    fn prelude_twin_copies_are_judged_ahead_of_the_list() {
        let d = test_footprint(9, &[0, 1, 2]);
        let y = test_footprint(9, &[2, 3]);
        let mut owners = OwnerTable::default();
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use(1, &1, &d, RTV, Via::Bind);
        l.resolve_prelude(&mut owners);
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use(2, &2, &y, RTV, Via::Bind);
        l.resolve_prelude(&mut owners);
        // A copy out of D: Y's writes on page 2 (a title copy's read).
        let (activate, conflicts) = owners.prelude_uses(&[PreludeUse { serial: 1, footprint: &d, write: false }]);
        assert_eq!(activate, vec![false]);
        assert_eq!(conflicts.iter().map(|c| (c.writer, conflict_kind(c))).collect::<Vec<_>>(), vec![(2, ConflictKind::TitleCopied)]);
        // A copy into D: activated; then D's, and the list's read of it is clean.
        let (activate, conflicts) = owners.prelude_uses(&[PreludeUse { serial: 1, footprint: &d, write: true }]);
        assert_eq!((activate, conflicts.len()), (vec![true], 0));
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use(1, &1, &d, SRV, Via::Bind);
        assert!(l.read_conflicts(&owners).is_empty());
        assert!(l.resolve_prelude(&mut owners).is_empty());
        // Again: D holds its pages, no activation.
        let (activate, _) = owners.prelude_uses(&[PreludeUse { serial: 1, footprint: &d, write: true }]);
        assert_eq!(activate, vec![false]);
        // A later write of Y over page 2 is Y's activation, as before.
        let mut l = ListAliasTracker::<u64>::new(true);
        l.record_use(2, &2, &y, RTV, Via::Bind);
        assert_eq!(l.resolve_prelude(&mut owners), vec![2]);

        // Each twin write must activate in place. The second texture takes
        // a tile from the first, which has to activate again for its next copy.
        let (activate, conflicts) = owners.prelude_uses(&[
            PreludeUse { serial: 1, footprint: &d, write: true },
            PreludeUse { serial: 2, footprint: &y, write: true },
            PreludeUse { serial: 1, footprint: &d, write: true },
        ]);
        assert_eq!(activate, [true, true, true]);
        assert!(conflicts.is_empty());
        assert_eq!(owners.owner(test_section(9), 2), 1);
    }

    /// Two reserved textures on the same heap tiles, on the real adapter:
    /// A drawn, then B activated (aliasing barrier and discard, as
    /// `record_activation` records it, from a state the discard does not
    /// take), drawn and read whole; then B mapped elsewhere while the queue
    /// is idle, and both drawn and read: each keeps its own pixels.
    #[test]
    fn activation_and_idle_remap_on_the_adapter() {
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::{D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob};
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
        use windows::core::s;

        // On the card VICTORY_ADAPTER names, never the RTX 5070.
        let Some(device) = test_device("activation_and_idle_remap_on_the_adapter") else { return };
        const W: u32 = 256;
        const H: u32 = 256; // 256 KiB of RGBA8: 4 tiles
        const SHADER: &[u8] = br#"
#define RS "RootFlags(0), RootConstants(num32BitConstants=4, b0)"
cbuffer C : register(b0) { float4 colour; };
[RootSignature(RS)]
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}
[RootSignature(RS)]
float4 ps() : SV_Target { return colour; }
"#;
        // SAFETY: a self-contained test on its own device: every object is
        // live while the lists that name them run (each run is waited for).
        unsafe {
            let compile = |entry, target| -> ID3DBlob {
                let mut blob = None;
                D3DCompile(SHADER.as_ptr().cast(), SHADER.len(), s!("alias"), None, None, entry, target, 0, 0, &mut blob, None)
                    .expect("compile");
                blob.expect("blob")
            };
            let (vs, ps) = (compile(s!("vs"), s!("vs_5_1")), compile(s!("ps"), s!("ps_5_1")));
            let vs_bytes = std::slice::from_raw_parts(vs.GetBufferPointer().cast::<u8>(), vs.GetBufferSize());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, vs_bytes).expect("root");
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
            let pso: ID3D12PipelineState = device.CreateGraphicsPipelineState(&pso_desc).expect("pso");

            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .expect("queue");
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
            list.Close().expect("close");
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            let event = CreateEventW(None, false, false, None).expect("event");
            let mut fence_val = 0u64;
            let mut run = |f: &dyn Fn(&ID3D12GraphicsCommandList)| {
                alloc.Reset().expect("alloc reset");
                list.Reset(&alloc, None).expect("list reset");
                f(&list);
                list.Close().expect("list close");
                queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).expect("cast"))]);
                fence_val += 1;
                queue.Signal(&fence, fence_val).expect("signal");
                if fence.GetCompletedValue() < fence_val {
                    fence.SetEventOnCompletion(fence_val, event).expect("event");
                    WaitForSingleObject(event, INFINITE);
                }
            };

            let mut heap: Option<ID3D12Heap> = None;
            device
                .CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: 8 * TILE_BYTES,
                        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        ..Default::default()
                    },
                    &mut heap,
                )
                .expect("heap");
            let heap = heap.expect("heap");
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(W),
                Height: H,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let map = |r: &ID3D12Resource, first_tile: u32| {
                let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
                let region = D3D12_TILE_REGION_SIZE { NumTiles: 4, ..Default::default() };
                let flag = D3D12_TILE_RANGE_FLAG_NONE;
                let count = 4u32;
                queue.UpdateTileMappings(
                    r,
                    1,
                    Some(&raw const coord),
                    Some(&raw const region),
                    &heap,
                    1,
                    Some(&raw const flag),
                    Some(&raw const first_tile),
                    Some(&raw const count),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            };
            let reserved = || -> ID3D12Resource {
                let mut r: Option<ID3D12Resource> = None;
                device
                    .CreateReservedResource(&desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None, &mut r)
                    .expect("reserved");
                r.expect("reserved")
            };
            let (a, b) = (reserved(), reserved());
            let mut total = 0u32;
            device.GetResourceTiling(&a, Some(&mut total), None, None, None, 0, std::ptr::null_mut());
            assert_eq!(total, 4, "a 256x256 RGBA8 texture is 4 tiles");
            map(&a, 0);
            map(&b, 0);
            let rtv_heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 2,
                    ..Default::default()
                })
                .expect("rtv heap");
            let inc = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
            let rtv_a = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            let rtv_b = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_a.ptr + inc };
            device.CreateRenderTargetView(&a, None, rtv_a);
            device.CreateRenderTargetView(&b, None, rtv_b);
            let mut rb: Option<ID3D12Resource> = None;
            let pitch = W * 4;
            let slot_bytes = u64::from(pitch * H);
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: slot_bytes * 2,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb,
                )
                .expect("readback");
            let rb = rb.expect("readback");
            let draw = |cmd: &ID3D12GraphicsCommandList, rtv: D3D12_CPU_DESCRIPTOR_HANDLE, colour: [f32; 4]| {
                cmd.SetPipelineState(&pso);
                cmd.SetGraphicsRootSignature(&root);
                cmd.SetGraphicsRoot32BitConstants(0, 4, colour.as_ptr().cast(), 0);
                cmd.OMSetRenderTargets(1, Some(&raw const rtv), false, None);
                cmd.RSSetViewports(&[D3D12_VIEWPORT { Width: W as f32, Height: H as f32, MaxDepth: 1.0, ..Default::default() }]);
                cmd.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: W as i32, bottom: H as i32 }]);
                cmd.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                cmd.DrawInstanced(3, 1, 0, 0);
            };
            let trans = |r: &ID3D12Resource, before: u32, after: u32| {
                crate::host::transition(r, D3D12_RESOURCE_STATES(before as i32), D3D12_RESOURCE_STATES(after as i32))
            };
            let copy_out = |cmd: &ID3D12GraphicsCommandList, src: &ID3D12Resource, slot: u64| {
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(rb.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: slot * slot_bytes,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: W,
                                Height: H,
                                Depth: 1,
                                RowPitch: pitch,
                            },
                        },
                    },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(src.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                cmd.CopyTextureRegion(&dst, 0, 0, 0, &src_loc, None);
                let _ = std::mem::ManuallyDrop::into_inner(dst.pResource);
                let _ = std::mem::ManuallyDrop::into_inner(src_loc.pResource);
            };
            let all_pixels = |slot: u64, want: [u8; 4], label: &str| {
                let mut ptr = std::ptr::null_mut();
                rb.Map(0, None, Some(&mut ptr)).expect("map");
                let bytes = std::slice::from_raw_parts(ptr.cast::<u8>().add((slot * slot_bytes) as usize), slot_bytes as usize);
                let bad = |px: &&[u8]| px.iter().zip(want).any(|(g, w)| g.abs_diff(w) > 1);
                let wrong = bytes.chunks_exact(4).filter(bad).count();
                let first = bytes.chunks_exact(4).find(bad).map(<[u8]>::to_vec);
                rb.Unmap(0, None);
                assert_eq!(wrong, 0, "{label}: {wrong} of {} pixels wrong, first {first:?}", W * H);
            };
            const RT: u32 = 0x4;
            const COPY_SRC: u32 = 0x800;
            let rt_flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 as u32;

            // A drawn red and read.
            run(&|cmd| {
                cmd.DiscardResource(&a, None);
                draw(cmd, rtv_a, [1.0, 0.0, 0.0, 1.0]);
                cmd.ResourceBarrier(&[trans(&a, RT, COPY_SRC)]);
                copy_out(cmd, &a, 0);
            });
            all_pixels(0, [255, 0, 0, 255], "A");

            // B activated from COPY_SOURCE (the discard moves it to
            // RENDER_TARGET and back), then drawn green over the whole of
            // it: every pixel green.
            run(&|cmd| {
                cmd.ResourceBarrier(&[trans(&b, RT, COPY_SRC)]);
                record_activation(cmd, &b, rt_flags, COPY_SRC, false, false);
                cmd.ResourceBarrier(&[trans(&b, COPY_SRC, RT)]);
                draw(cmd, rtv_b, [0.0, 1.0, 0.0, 1.0]);
                cmd.ResourceBarrier(&[trans(&b, RT, COPY_SRC)]);
                copy_out(cmd, &b, 1);
            });
            all_pixels(1, [0, 255, 0, 255], "B after activation");

            // A activated again in the state RENDER_TARGET, drawn blue.
            run(&|cmd| {
                cmd.ResourceBarrier(&[trans(&a, COPY_SRC, RT)]);
                record_activation(cmd, &a, rt_flags, RT, false, false);
                draw(cmd, rtv_a, [0.0, 0.0, 1.0, 1.0]);
                cmd.ResourceBarrier(&[trans(&a, RT, COPY_SRC)]);
                copy_out(cmd, &a, 0);
            });
            all_pixels(0, [0, 0, 255, 255], "A activated again");

            // Remap B onto tiles 4..8 while the queue is idle (every run is
            // waited for): A and B then live at once.
            map(&b, 4);
            run(&|cmd| {
                record_activation(cmd, &b, rt_flags, COPY_SRC, false, false);
                record_activation(cmd, &a, rt_flags, COPY_SRC, false, false);
                cmd.ResourceBarrier(&[trans(&a, COPY_SRC, RT), trans(&b, COPY_SRC, RT)]);
                draw(cmd, rtv_a, [1.0, 1.0, 0.0, 1.0]);
                draw(cmd, rtv_b, [0.0, 1.0, 1.0, 1.0]);
                cmd.ResourceBarrier(&[trans(&a, RT, COPY_SRC), trans(&b, RT, COPY_SRC)]);
                copy_out(cmd, &a, 0);
                copy_out(cmd, &b, 1);
            });
            all_pixels(0, [255, 255, 0, 255], "A beside B after B's remap");
            all_pixels(1, [0, 255, 255, 255], "B on its own tiles after the remap");
            // A written once more: B, now on its own tiles, keeps its pixels.
            run(&|cmd| {
                cmd.ResourceBarrier(&[trans(&a, COPY_SRC, RT)]);
                draw(cmd, rtv_a, [1.0, 0.0, 1.0, 1.0]);
                copy_out(cmd, &b, 1);
            });
            all_pixels(1, [0, 255, 255, 255], "B untouched by A after the remap");
            let _ = CloseHandle(event);
        }
    }

    /// What mode 2's depth textures with a colour twin rely on, on the card
    /// `VICTORY_ADAPTER` names: a reserved depth texture (R32 typeless,
    /// depth-stencil) and a render target on the same heap tiles. The
    /// target cleared (activated: its whole clear the initialisation), then
    /// the depth texture activated in the copy destination state (aliasing
    /// barrier, discard, as `record_activation` records it) and the twin
    /// (R32 float, unordered access) copied into it whole: the depth
    /// texture holds the twin's bits exactly. Then the target again, and
    /// the depth texture again: each time the one just written reads back
    /// whole.
    #[test]
    fn twin_copy_into_an_activated_depth_texture_on_the_adapter() {
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

        let Some(device) = test_device("twin_copy_into_an_activated_depth_texture_on_the_adapter") else { return };
        const W: u32 = 128;
        const H: u32 = 128; // 64 KiB at 4 bytes a texel
        const HEAP_TILES: u32 = 8;
        // SAFETY: a self-contained test on its own device: every object is
        // live while the lists that name them run (each run is waited for).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .expect("queue");
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
            list.Close().expect("close");
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            let event = CreateEventW(None, false, false, None).expect("event");
            let mut fence_val = 0u64;
            let mut run = |f: &dyn Fn(&ID3D12GraphicsCommandList)| {
                alloc.Reset().expect("alloc reset");
                list.Reset(&alloc, None).expect("list reset");
                f(&list);
                list.Close().expect("list close");
                queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).expect("cast"))]);
                fence_val += 1;
                queue.Signal(&fence, fence_val).expect("signal");
                if fence.GetCompletedValue() < fence_val {
                    fence.SetEventOnCompletion(fence_val, event).expect("event");
                    WaitForSingleObject(event, INFINITE);
                }
            };
            let mut heap: Option<ID3D12Heap> = None;
            device
                .CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: u64::from(HEAP_TILES) * TILE_BYTES,
                        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        ..Default::default()
                    },
                    &mut heap,
                )
                .expect("heap");
            let heap = heap.expect("heap");
            let texture_desc = |format, flags| D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(W),
                Height: H,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                Flags: flags,
                ..Default::default()
            };
            let reserved = |desc: &D3D12_RESOURCE_DESC, state| -> (ID3D12Resource, u32) {
                let mut r: Option<ID3D12Resource> = None;
                device.CreateReservedResource(desc, state, None, &mut r).expect("reserved");
                let r = r.expect("reserved");
                let mut total = 0u32;
                device.GetResourceTiling(&r, Some(&mut total), None, None, None, 0, std::ptr::null_mut());
                assert!((1..=HEAP_TILES).contains(&total), "{total} tiles");
                // All its tiles onto the heap's first ones.
                let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
                let region = D3D12_TILE_REGION_SIZE { NumTiles: total, ..Default::default() };
                let flag = D3D12_TILE_RANGE_FLAG_NONE;
                let start = 0u32;
                queue.UpdateTileMappings(
                    &r,
                    1,
                    Some(&raw const coord),
                    Some(&raw const region),
                    &heap,
                    1,
                    Some(&raw const flag),
                    Some(&raw const start),
                    Some(&raw const total),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
                (r, total)
            };
            let depth_desc = texture_desc(DXGI_FORMAT_R32_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
            let (depth, depth_tiles) = reserved(&depth_desc, D3D12_RESOURCE_STATE_COPY_DEST);
            let (target, target_tiles) = reserved(
                &texture_desc(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            );
            eprintln!("depth texture {depth_tiles} tiles, target {target_tiles} tiles, from tile 0 both");
            // The twin: a committed R32 float texture with unordered access.
            let mut twin: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                        ..texture_desc(DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut twin,
                )
                .expect("twin");
            let twin = twin.expect("twin");
            let buffer = |kind, bytes: u64, state| -> ID3D12Resource {
                let mut r: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: bytes,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut r,
                    )
                    .expect("buffer");
                r.expect("buffer")
            };
            let pitch = W * 4; // 512: a multiple of 256
            let slot_bytes = u64::from(pitch * H);
            // Depth values the twin holds: one distinct float a texel.
            let pattern: Vec<u32> = (0..W * H).map(|i| (i as f32 / (W * H) as f32).to_bits()).collect();
            let upload = buffer(D3D12_HEAP_TYPE_UPLOAD, slot_bytes, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut ptr = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut ptr)).expect("map upload");
            std::ptr::copy_nonoverlapping(pattern.as_ptr().cast::<u8>(), ptr.cast::<u8>(), slot_bytes as usize);
            upload.Unmap(0, None);
            let rb = buffer(D3D12_HEAP_TYPE_READBACK, slot_bytes * 2, D3D12_RESOURCE_STATE_COPY_DEST);
            let rtv_heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .expect("rtv heap");
            let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateRenderTargetView(&target, None, rtv);
            let trans = |r: &ID3D12Resource, before: u32, after: u32| {
                crate::host::transition(r, D3D12_RESOURCE_STATES(before as i32), D3D12_RESOURCE_STATES(after as i32))
            };
            let location = |r: &ID3D12Resource, footprint: Option<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>| match footprint {
                Some(f) => D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(r.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: f },
                },
                None => D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(r.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                },
            };
            let copy = |cmd: &ID3D12GraphicsCommandList, dst: D3D12_TEXTURE_COPY_LOCATION, src: D3D12_TEXTURE_COPY_LOCATION| {
                cmd.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                let _ = std::mem::ManuallyDrop::into_inner(dst.pResource);
                let _ = std::mem::ManuallyDrop::into_inner(src.pResource);
            };
            // The footprint of `r`'s level 0 at `offset` of a buffer.
            let footprint = |r: &ID3D12Resource, offset: u64| {
                let desc = r.GetDesc();
                let mut f = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
                device.GetCopyableFootprints(&desc, 0, 1, offset, Some(&mut f), None, None, None);
                f
            };
            let read = |slot: u64, f: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| -> Vec<u32> {
                let mut ptr = std::ptr::null_mut();
                rb.Map(0, None, Some(&mut ptr)).expect("map readback");
                let base = ptr.cast::<u8>().add((slot * slot_bytes) as usize);
                let mut out = Vec::with_capacity((W * H) as usize);
                for row in 0..H as usize {
                    let at = base.add(row * f.Footprint.RowPitch as usize).cast::<u32>();
                    out.extend_from_slice(std::slice::from_raw_parts(at, W as usize));
                }
                rb.Unmap(0, None);
                out
            };
            const RT: u32 = 0x4;
            const COPY_DEST: u32 = 0x400;
            const COPY_SRC: u32 = 0x800;
            let rt_flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 as u32;
            let ds_flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 as u32;
            let target_fp = footprint(&target, 0);
            let depth_fp = footprint(&depth, slot_bytes);
            eprintln!("depth texture's copy footprint: format {} pitch {}", depth_fp.Footprint.Format.0, depth_fp.Footprint.RowPitch);
            assert!(depth_fp.Footprint.RowPitch as u64 * u64::from(H) <= slot_bytes);
            // The twin filled once, then a copy source.
            run(&|cmd| {
                let twin_fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R32_FLOAT, Width: W, Height: H, Depth: 1, RowPitch: pitch },
                };
                copy(cmd, location(&twin, None), location(&upload, Some(twin_fp)));
                cmd.ResourceBarrier(&[trans(&twin, COPY_DEST, COPY_SRC)]);
            });
            let clear_target = |cmd: &ID3D12GraphicsCommandList, colour: [f32; 4]| {
                // Activated by its whole clear: the aliasing barrier alone.
                record_activation(cmd, &target, rt_flags, RT, false, true);
                cmd.ClearRenderTargetView(rtv, &colour, None);
                cmd.ResourceBarrier(&[trans(&target, RT, COPY_SRC)]);
                copy(cmd, location(&rb, Some(target_fp)), location(&target, None));
                cmd.ResourceBarrier(&[trans(&target, COPY_SRC, RT)]);
            };
            let twin_into_depth = |cmd: &ID3D12GraphicsCommandList| {
                // The twin copy into the depth texture: activated first in
                // the copy destination state (barrier, discard), then the
                // copy of all of it; read back.
                record_activation(cmd, &depth, ds_flags, COPY_DEST, false, false);
                cmd.CopyResource(&depth, &twin);
                cmd.ResourceBarrier(&[trans(&depth, COPY_DEST, COPY_SRC)]);
                copy(cmd, location(&rb, Some(depth_fp)), location(&depth, None));
                cmd.ResourceBarrier(&[trans(&depth, COPY_SRC, COPY_DEST)]);
            };
            let target_is = |want: [u8; 4], label: &str| {
                let got = read(0, &target_fp);
                let want = u32::from_le_bytes(want);
                let wrong = got.iter().filter(|&&p| p != want).count();
                assert_eq!(wrong, 0, "{label}: {wrong} of {} texels wrong, first {:?}", W * H, got.iter().find(|&&p| p != want));
            };
            let depth_is_twin = |label: &str| {
                let got = read(1, &depth_fp);
                let wrong = got.iter().zip(&pattern).filter(|(g, w)| g != w).count();
                let first = got.iter().zip(&pattern).position(|(g, w)| g != w);
                assert_eq!(wrong, 0, "{label}: {wrong} of {} texels differ from the twin, first at {first:?}", W * H);
            };
            run(&|cmd| clear_target(cmd, [1.0, 0.0, 0.0, 1.0]));
            target_is([255, 0, 0, 255], "the target, cleared red");
            run(&twin_into_depth);
            depth_is_twin("the depth texture after the twin copy over the target's tiles");
            run(&|cmd| clear_target(cmd, [0.0, 1.0, 0.0, 1.0]));
            target_is([0, 255, 0, 255], "the target again, cleared green over the depth texture's tiles");
            // In one list: the target, then the depth texture over it.
            run(&|cmd| {
                clear_target(cmd, [0.0, 0.0, 1.0, 1.0]);
                twin_into_depth(cmd);
            });
            target_is([0, 0, 255, 255], "the target in the list before the depth texture took its tiles");
            depth_is_twin("the depth texture after the target in the same list");
            let _ = CloseHandle(event);
        }
    }
}
