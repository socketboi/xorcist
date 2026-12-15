//! Diagnostics for tracked allocation sizes, by what they are for. It only
//! counts and logs; nothing is decided from it. These sizes are not a
//! measurement of unique physical backing or residency.
//!
//! Registered resources and heaps are told here where they are made
//! ([`made`], [`heap`]), with a kind. The ledger hangs an object of its
//! own on the resource (private data, as `crate::pool` and `crate::book`
//! do), which the resource releases when it really goes: after the last
//! reference, also one a queue of retired resources held. So what is added
//! is taken away once, whoever lets the resource go. A resource that changes
//! hands (a buffer made ahead that becomes a title buffer's copy, a scratch
//! piece that goes back to its pool) is told again with [`retag`].
//!
//! A committed resource counts with the size the host says it takes
//! (`GetResourceAllocationInfo`: a buffer of 256 bytes is 64 KiB). A heap
//! counts whole; the textures placed in a texture block move its bytes from
//! spare to used ([`place`], [`unplace`]). Memory the CPU maps that is not
//! the card's own (upload, read-back, shared buffers) is counted as
//! [`Kind::Shared`], beside the sum, for comparison with DXGI's other figure.
//!
//! Not counted: what the driver holds for itself (pipelines, shaders,
//! descriptor heaps, command allocators, page tables), what DLSS and
//! Streamline make inside their own libraries, and resources of creation
//! sites that are not told here. Shared backing and aliases may overlap.
//! DXGI reports process segment usage, not the resident bytes of each
//! tracked resource; subtracting these sums cannot establish unaccounted
//! physical memory.
//!
//! The shared kind is also split by where its memory was made ([`Origin`]:
//! the heap type, a resource of its own or a block) and what it is for
//! ([`Use`]: told by the caller with [`shared_use`], or by a [`retag`] to a
//! card kind, such as a title buffer's copy the card had no room for). The
//! report gives that split in lines of its own. A buffer cut from a block
//! (`crate::pool`) has no notice of its own: its block counts it, under the
//! block's origin, with no use.
//!
//! Off by default; `XORCIST_CARD_LEDGER=1` turns it on. Every call returns
//! at once when it is off. [`report`], called once a frame, logs the kinds
//! every 600 frames.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

/// What bytes of the card are for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Kind {
    /// A title buffer's copy on the card (`crate::shadow`'s `card_room_for`).
    BufferCopy,
    /// The hashes of a copy's pieces from before shaders wrote it.
    BeforeTwin,
    /// A window outside buffers, in the card's own memory.
    Window,
    /// A window in card memory the CPU maps (`GPU_UPLOAD`).
    WindowMapped,
    /// A title buffer's copy in card memory the CPU maps.
    BufferCopyMapped,
    /// A ray-tracing arena named by address.
    RtArena,
    /// Buffers made ahead and not yet taken (`crate::ahead`, `host::reserve`).
    AheadStore,
    /// The pieces of texture blocks that textures hold.
    TextureBlockUsed,
    /// Texture blocks with nothing in them, kept. (Between reports it holds
    /// every byte of the blocks that no texture holds; [`report`] takes the
    /// slack of the other blocks out of it.)
    TextureBlockSpare,
    /// What no texture holds in texture blocks that are not empty: free
    /// ranges and pieces that rest. Told by [`report`] only.
    TextureBlockSlack,
    /// A title-filled texture with memory of its own.
    TextureCommitted,
    RenderTarget,
    DepthTarget,
    /// A texture shaders write that is no target.
    UavTexture,
    /// The colour twin of a depth texture, and the buffer it is copied through.
    TwinTexture,
    /// The heaps reserved textures get their tiles from (`crate::tiles`).
    TiledTexture,
    /// The heaps aliased targets get their tiles from (`crate::alias_rt`).
    AliasHeap,
    /// The tiles with memory of title buffers' copies held page by page
    /// (`crate::pagebuf`), in the card's memory.
    PagedTiles,
    /// What no such tile holds of the heaps on the card they come from.
    PagedSpare,
    /// Acceleration structures of hardware ray tracing.
    AccelStructure,
    /// Scratch, instance and sanitised-copy pieces that a list holds.
    RtScratch,
    /// Such pieces given back and kept (`hwrt::LeasePool`).
    RtLeaseSpare,
    /// Scratch buffers shaders write that a list or a pass holds.
    Scratch,
    /// Such buffers given back and kept (`host::uav_pool`, the linear spares).
    UavPool,
    /// Buffers of indirect arguments.
    Indirect,
    /// The swap chain's back buffers and their stand-ins.
    SwapChain,
    /// What another library made on the device, where it says how much.
    External,
    /// Card memory the CPU maps that no caller named.
    OtherMapped,
    /// The card's own memory that no caller named.
    OtherLocal,
    /// Not the card's own: memory of the PC the card shares.
    Shared,
}

const KINDS: usize = 30;

const NAMES: [(Kind, &str); KINDS] = [
    (Kind::BufferCopy, "buffer-copy"),
    (Kind::BeforeTwin, "before-twin"),
    (Kind::Window, "window"),
    (Kind::WindowMapped, "window-mapped"),
    (Kind::BufferCopyMapped, "copy-mapped"),
    (Kind::RtArena, "rt-arena"),
    (Kind::AheadStore, "ahead-store"),
    (Kind::TextureBlockUsed, "tex-block-used"),
    (Kind::TextureBlockSpare, "tex-block-spare"),
    (Kind::TextureBlockSlack, "tex-block-slack"),
    (Kind::TextureCommitted, "tex-committed"),
    (Kind::RenderTarget, "render-target"),
    (Kind::DepthTarget, "depth-target"),
    (Kind::UavTexture, "uav-texture"),
    (Kind::TwinTexture, "twin-texture"),
    (Kind::TiledTexture, "tiled-heaps"),
    (Kind::AliasHeap, "alias-heaps"),
    (Kind::PagedTiles, "paged-tiles"),
    (Kind::PagedSpare, "paged-heap-spare"),
    (Kind::AccelStructure, "accel"),
    (Kind::RtScratch, "rt-scratch"),
    (Kind::RtLeaseSpare, "rt-lease-spare"),
    (Kind::Scratch, "scratch"),
    (Kind::UavPool, "uav-pool"),
    (Kind::Indirect, "indirect"),
    (Kind::SwapChain, "swap-chain"),
    (Kind::External, "external"),
    (Kind::OtherMapped, "other-mapped"),
    (Kind::OtherLocal, "other-local"),
    (Kind::Shared, "shared"),
];

/// Where memory of the PC the card shares ([`Kind::Shared`]) was made.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Origin {
    /// An upload buffer of its own.
    Upload,
    /// A read-back buffer of its own.
    ReadBack,
    /// A buffer of its own in write-back memory of the PC the card reads
    /// and writes (`CUSTOM`, `L0`: `Host::shared_buffer`).
    PcMapped,
    /// A block that upload buffers are cut from (`crate::pool`).
    UploadBlock,
    /// A block that such shared buffers are cut from.
    PcBlock,
    /// Anything else.
    Other,
}

const ORIGINS: usize = 6;
const ORIGIN_NAMES: [&str; ORIGINS] = ["upload", "read-back", "pc-mapped", "upload-block", "pc-block", "other"];

/// What memory of the PC the card shares is for, beside the card kinds a
/// [`retag`] may name (a title buffer's copy, a window, an arena ...).
/// Numbered after the kinds: a use is a kind's number or one of these.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
#[allow(dead_code)]
pub(crate) enum Use {
    /// The host's copy of a title buffer (`crate::shadow`).
    TitleCopy = KINDS as u8,
    /// A single shared buffer is the GPU-visible Shadow, without a second side.
    ShadowSingle,
    /// The PC side of a window or copy that has two.
    SecondSide,
    /// A copy of title memory made for the host (`shadow` `copy_of`).
    CopyOf,
    /// A ray-tracing arena the card had no room for.
    RtSpill,
    /// A view of title memory by address (`shadow` `exact`).
    TitleView,
    /// Scratch chunks of command lists.
    ListScratch,
    /// Upload buffers of command lists.
    ListUpload,
    /// Buffers title memory is fetched into.
    Fetch,
    /// Staging of textures, a buffer of its own or a block.
    TexStaging,
    /// Read backs of textures.
    TexBack,
    /// A heap opened on memory the title already has (`crate::inplace`): its pages are pinned.
    Imported,
    /// A tile of title memory's page held in a heap of its own (`crate::gpu_va`'s ordinary pages).
    PageTile,
}

/// The names of the uses after the kinds, in [`Use`]'s order.
const USE_NAMES: [&str; 13] = [
    "title-copy", "shadow-single", "second-side", "copy-of", "rt-spill", "title-view", "list-scratch", "list-upload",
    "fetch", "tex-staging", "tex-back", "imported", "page-tile",
];
const USES: usize = KINDS + USE_NAMES.len();
/// The use of what no caller named ([`Kind::Shared`]'s number).
const UNNAMED: u8 = Kind::Shared as u8;

/// The name of use `n`: a kind's, "unnamed" for [`UNNAMED`], or one of [`USE_NAMES`].
fn use_name(n: usize) -> &'static str {
    match n {
        n if n == UNNAMED as usize => "unnamed",
        n if n < KINDS => NAMES[n].1,
        n => USE_NAMES.get(n - KINDS).copied().unwrap_or("?"),
    }
}

/// Frames between two reports.
const EVERY: u64 = 600;
/// A log line stays under this many characters.
const LINE: usize = 400;

/// One kind's figures.
struct Row {
    /// Bytes and resources alive now.
    live: AtomicU64,
    count: AtomicU64,
    /// Bytes ever made and ever freed.
    made: AtomicU64,
    freed: AtomicU64,
    /// Of the live bytes, those the callers asked for: a buffer's width, or
    /// what its holder said it needs ([`asked`]); the rest is what the card
    /// takes past that (a buffer of 48 bytes takes 64 KiB).
    asked: AtomicU64,
}

/// Live bytes and count of one origin and use of the shared kind.
struct Pair {
    live: AtomicU64,
    count: AtomicU64,
}

struct Ledger {
    rows: [Row; KINDS],
    /// The shared kind by origin and use: the same bytes as its row.
    shared: [[Pair; USES]; ORIGINS],
    /// The frame of the last report (`u64::MAX`: none yet).
    reported: AtomicU64,
}

/// A kind's figures at one moment: live bytes, live count, made, freed.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct Sample {
    pub(crate) live: u64,
    pub(crate) count: u64,
    pub(crate) made: u64,
    pub(crate) freed: u64,
}

/// Takes `n` from a figure, not below zero should something be taken that
/// was never added.
fn take(from: &AtomicU64, n: u64) {
    let _ = from.fetch_update(Relaxed, Relaxed, |v| Some(v.saturating_sub(n)));
}

impl Ledger {
    const fn new() -> Ledger {
        Ledger {
            rows: [const {
                Row {
                    live: AtomicU64::new(0),
                    count: AtomicU64::new(0),
                    made: AtomicU64::new(0),
                    freed: AtomicU64::new(0),
                    asked: AtomicU64::new(0),
                }
            }; KINDS],
            shared: [const { [const { Pair { live: AtomicU64::new(0), count: AtomicU64::new(0) } }; USES] }; ORIGINS],
            reported: AtomicU64::new(u64::MAX),
        }
    }

    fn add(&self, kind: Kind, bytes: u64) {
        self.add_asked(kind, bytes, bytes);
    }

    /// [`Ledger::add`] of a resource whose callers asked for `asked` of its bytes.
    fn add_asked(&self, kind: Kind, bytes: u64, asked: u64) {
        let row = &self.rows[kind as usize];
        row.live.fetch_add(bytes, Relaxed);
        row.count.fetch_add(1, Relaxed);
        row.made.fetch_add(bytes, Relaxed);
        row.asked.fetch_add(asked, Relaxed);
    }

    fn sub(&self, kind: Kind, bytes: u64) {
        self.sub_asked(kind, bytes, bytes);
    }

    fn sub_asked(&self, kind: Kind, bytes: u64, asked: u64) {
        let row = &self.rows[kind as usize];
        take(&row.live, bytes);
        take(&row.count, 1);
        row.freed.fetch_add(bytes, Relaxed);
        take(&row.asked, asked);
    }

    /// One resource of `bytes` is of kind `to` from now on.
    #[cfg_attr(not(test), allow(dead_code))]
    fn moved(&self, from: Kind, to: Kind, bytes: u64) {
        self.moved_asked(from, to, bytes, bytes);
    }

    /// [`Ledger::moved`] of a resource whose callers asked for `asked` of its bytes.
    fn moved_asked(&self, from: Kind, to: Kind, bytes: u64, asked: u64) {
        if from != to {
            self.sub_asked(from, bytes, asked);
            self.add_asked(to, bytes, asked);
        }
    }

    /// The bytes asked for of kind `kind` changed by `plus` minus `minus`
    /// (the live bytes stay: a slot cut from a buffer counted whole).
    fn asked_by(&self, kind: Kind, plus: u64, minus: u64) {
        let row = &self.rows[kind as usize];
        row.asked.fetch_add(plus, Relaxed);
        take(&row.asked, minus);
    }

    /// The bytes asked for, kind by kind.
    fn askeds(&self) -> [u64; KINDS] {
        std::array::from_fn(|i| self.rows[i].asked.load(Relaxed))
    }

    /// `bytes` of a block counted as `spare` are held by one more resource
    /// of kind `used`. The block stays one resource of `spare`.
    fn place(&self, spare: Kind, used: Kind, bytes: u64) {
        take(&self.rows[spare as usize].live, bytes);
        let row = &self.rows[used as usize];
        row.live.fetch_add(bytes, Relaxed);
        row.count.fetch_add(1, Relaxed);
        row.made.fetch_add(bytes, Relaxed);
        row.asked.fetch_add(bytes, Relaxed);
    }

    /// The other way: the resource is gone, its bytes are the block's again.
    fn unplace(&self, spare: Kind, used: Kind, bytes: u64) {
        let row = &self.rows[used as usize];
        take(&row.live, bytes);
        take(&row.count, 1);
        row.freed.fetch_add(bytes, Relaxed);
        take(&row.asked, bytes);
        self.rows[spare as usize].live.fetch_add(bytes, Relaxed);
    }

    /// A kind that is one figure, told whole each time it changes.
    fn set(&self, kind: Kind, bytes: u64, count: u64) {
        let row = &self.rows[kind as usize];
        let before = row.live.swap(bytes, Relaxed);
        row.asked.store(bytes, Relaxed);
        row.count.store(count, Relaxed);
        row.made.fetch_add(bytes.saturating_sub(before), Relaxed);
        row.freed.fetch_add(before.saturating_sub(bytes), Relaxed);
    }

    fn shared_add(&self, origin: Origin, usage: u8, bytes: u64) {
        let pair = &self.shared[origin as usize][usize::from(usage).min(USES - 1)];
        pair.live.fetch_add(bytes, Relaxed);
        pair.count.fetch_add(1, Relaxed);
    }

    fn shared_sub(&self, origin: Origin, usage: u8, bytes: u64) {
        let pair = &self.shared[origin as usize][usize::from(usage).min(USES - 1)];
        take(&pair.live, bytes);
        take(&pair.count, 1);
    }

    /// The shared figures, origin by origin, use by use: live bytes and count.
    fn shared_samples(&self) -> SharedSamples {
        std::array::from_fn(|o| std::array::from_fn(|u| (self.shared[o][u].live.load(Relaxed), self.shared[o][u].count.load(Relaxed))))
    }

    fn samples(&self) -> [Sample; KINDS] {
        std::array::from_fn(|i| {
            let row = &self.rows[i];
            Sample { live: row.live.load(Relaxed), count: row.count.load(Relaxed), made: row.made.load(Relaxed), freed: row.freed.load(Relaxed) }
        })
    }
}

/// [`Ledger::shared_samples`]: (live bytes, count) by origin, then use.
type SharedSamples = [[(u64, u64); USES]; ORIGINS];

static LEDGER: Ledger = Ledger::new();

/// The kinds whose largest objects [`report`] lists one by one: where the
/// card's memory goes past what the console title itself would hold.
const LISTED: [Kind; 9] = [
    Kind::RenderTarget,
    Kind::UavTexture,
    Kind::DepthTarget,
    Kind::TwinTexture,
    Kind::Scratch,
    Kind::SwapChain,
    Kind::AheadStore,
    Kind::Indirect,
    Kind::BeforeTwin,
];

/// How many of the largest objects [`report`] lists.
const LISTED_MOST: usize = 25;

/// A texture's or a buffer's description, as the report tells it.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct Shape {
    /// 1 buffer, 2 1D, 3 2D, 4 3D (D3D12's dimensions); 0 a heap.
    pub(crate) dimension: u32,
    pub(crate) width: u64,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) mips: u32,
    pub(crate) format: u32,
    pub(crate) samples: u32,
    pub(crate) flags: u32,
}

impl Shape {
    fn text(&self) -> String {
        match self.dimension {
            0 => "heap".to_owned(),
            1 => format!("buffer {}", self.width),
            d => format!(
                "{} {}x{}x{} m{} s{} f{} fl{:#x}",
                match d {
                    2 => "1d",
                    3 => "2d",
                    _ => "3d",
                },
                self.width,
                self.height,
                self.depth,
                self.mips,
                self.samples,
                self.format,
                self.flags
            ),
        }
    }
}

/// One counted object, for the list of the largest ([`report`]).
#[derive(Clone, Copy, Debug)]
struct Entry {
    /// Tells apart two notices one object had one after the other.
    serial: u64,
    kind: Kind,
    bytes: u64,
    shape: Shape,
    /// Where it was made, and where it last changed hands ([`retag`]).
    made_at: &'static std::panic::Location<'static>,
    tagged_at: Option<&'static std::panic::Location<'static>>,
    /// The frame it was made in and the last frame it was used in (made,
    /// changed hands, or asked for: [`touch`]).
    made: u64,
    used: u64,
}

/// Every object counted while the ledger is on, by the address of its
/// interface as its maker had it. Written only when the ledger is on.
static OBJECTS: std::sync::Mutex<Option<std::collections::HashMap<usize, Entry>>> = std::sync::Mutex::new(None);
static SERIAL: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static RECOVERY_RELEASED: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Measures only native allocation notices removed by this thread during
/// reclamation. A reference dropped while another owner remains contributes
/// nothing. Releases on the sweeper and submission threads are independent.
pub(crate) fn measure_releases(reclaim: impl FnOnce() -> u64) -> (u64, Option<u64>) {
    if !on() {
        return (reclaim(), None);
    }
    RECOVERY_RELEASED.with(|count| {
        let previous = count.replace(Some(0));
        let nominal = reclaim();
        let released = count.replace(previous);
        if let (Some(outer), Some(inner)) = (previous, released) {
            count.set(Some(outer.saturating_add(inner)));
        }
        (nominal, released)
    })
}

fn objects() -> std::sync::MutexGuard<'static, Option<std::collections::HashMap<usize, Entry>>> {
    OBJECTS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Notes object `key`; returns the serial its notice keeps.
fn enter(key: usize, kind: Kind, bytes: u64, shape: Shape, made_at: &'static std::panic::Location<'static>, frame: u64) -> u64 {
    let serial = SERIAL.fetch_add(1, Relaxed);
    objects().get_or_insert_with(Default::default).insert(
        key,
        Entry { serial, kind, bytes, shape, made_at, tagged_at: None, made: frame, used: frame },
    );
    serial
}

/// The object of `key` and `serial` is gone (a newer notice of the same
/// object keeps its entry).
fn leave(key: usize, serial: u64) {
    if let Some(map) = objects().as_mut()
        && map.get(&key).is_some_and(|e| e.serial == serial)
        && let Some(entry) = map.remove(&key)
    {
        let _ = RECOVERY_RELEASED.try_with(|count| {
            if let Some(bytes) = count.get() {
                count.set(Some(bytes.saturating_add(entry.bytes)));
            }
        });
    }
}

fn entry_retagged(key: usize, serial: u64, kind: Kind, at: &'static std::panic::Location<'static>, frame: u64) {
    if let Some(e) = objects().as_mut().and_then(|map| map.get_mut(&key)).filter(|e| e.serial == serial) {
        e.kind = kind;
        e.tagged_at = Some(at);
        e.used = frame;
    }
}

/// Says that the counted object `object` (a resource as its maker had it)
/// was used in this frame: the list of the largest tells frames since. Only
/// while the ledger is on; nothing for an object that was never counted.
#[cfg(windows)]
pub(crate) fn touch(object: &impl windows::core::Interface) {
    if !on() {
        return;
    }
    let frame = crate::frame::current();
    if let Some(e) = objects().as_mut().and_then(|map| map.get_mut(&(object.as_raw() as usize))) {
        e.used = frame;
    }
}

/// The lines of the largest objects of the [`LISTED`] kinds, then for each
/// such kind what of it was not used for 60 and for 600 frames.
fn top_lines(frame: u64, entries: &[Entry]) -> Vec<String> {
    let mut listed: Vec<&Entry> = entries.iter().filter(|e| LISTED.contains(&e.kind)).collect();
    if listed.is_empty() {
        return Vec::new();
    }
    listed.sort_by(|a, b| b.bytes.cmp(&a.bytes).then(a.serial.cmp(&b.serial)));
    let name = |kind: Kind| NAMES[kind as usize].1;
    let short = |at: &std::panic::Location<'_>| {
        let file = at.file().rsplit(['/', '\\']).next().unwrap_or(at.file());
        format!("{file}:{}", at.line())
    };
    let mut out = Vec::new();
    let most = listed.len().min(LISTED_MOST);
    for (i, e) in listed.iter().take(most).enumerate() {
        let mut line = format!(
            "card ledger largest {}/{most}: {} {:.1} MB {}, made at {}",
            i + 1,
            name(e.kind),
            e.bytes as f64 / (1 << 20) as f64,
            e.shape.text(),
            short(e.made_at)
        );
        if let Some(at) = e.tagged_at {
            line.push_str(&format!(", taken at {}", short(at)));
        }
        line.push_str(&format!(
            ", made {} frames ago, unused for {} frames",
            frame.saturating_sub(e.made),
            frame.saturating_sub(e.used)
        ));
        line.truncate(LINE - 1);
        out.push(line);
    }
    let mut line = String::from("card ledger unused, MB of kind (count) unused 60+ / 600+ frames:");
    for kind in LISTED {
        let of: Vec<&&Entry> = listed.iter().filter(|e| e.kind == kind).collect();
        if of.is_empty() {
            continue;
        }
        let sum = |least: u64| {
            let gone: Vec<_> = of.iter().filter(|e| frame.saturating_sub(e.used) >= least).collect();
            (gone.iter().map(|e| e.bytes).sum::<u64>(), gone.len())
        };
        let (all, (b60, n60), (b600, n600)) = (of.iter().map(|e| e.bytes).sum::<u64>(), sum(60), sum(600));
        let item = format!(" {} {} ({}) {} ({}) / {} ({}),", name(kind), mb(all), of.len(), mb(b60), n60, mb(b600), n600);
        if line.len() + item.len() >= LINE {
            break;
        }
        line.push_str(&item);
    }
    line.pop();
    out.push(line);
    out
}

/// Whether the ledger is kept (`XORCIST_CARD_LEDGER=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("XORCIST_CARD_LEDGER").is_some_and(|v| v == "1");
        if on {
            tracing::info!("card ledger: the card's memory this process allocates is counted by kind, a report every 600 frames and samples near the local budget (XORCIST_CARD_LEDGER=1)");
        }
        on
    })
}

/// One resource of `bytes` of kind `kind` was made. (For what has no object of
/// the host to hang the count on; nothing needs it yet.)
#[allow(dead_code)]
pub(crate) fn add(kind: Kind, bytes: u64) {
    if on() {
        LEDGER.add(kind, bytes);
    }
}

/// One resource of `bytes` of kind `kind` is gone. (For what has no object of
/// the host to hang the count on; nothing needs it yet.)
#[allow(dead_code)]
pub(crate) fn sub(kind: Kind, bytes: u64) {
    if on() {
        LEDGER.sub(kind, bytes);
    }
}

/// A resource cut from a pooled block took `bytes` of it: they move from
/// the block's kind `spare` to `used`.
pub(crate) fn place(spare: Kind, used: Kind, bytes: u64) {
    if on() {
        LEDGER.place(spare, used, bytes);
    }
}

/// The resource is gone and its `bytes` are the block's again.
pub(crate) fn unplace(spare: Kind, used: Kind, bytes: u64) {
    if on() {
        LEDGER.unplace(spare, used, bytes);
    }
}

/// A kind that is one figure (the swap chain): `count` resources of `bytes`
/// in all, replacing what was told before.
pub(crate) fn set(kind: Kind, bytes: u64, count: u64) {
    if on() {
        LEDGER.set(kind, bytes, count);
    }
}

/// Bytes counted while it lives: they are taken from its kind when it is
/// dropped. The kind may change meanwhile ([`Held::retag`]).
pub(crate) struct Held {
    kind: AtomicU8,
    bytes: u64,
    /// Of `bytes`, those its callers asked for ([`Ledger::add_asked`]).
    asked: AtomicU64,
    /// Of the shared kind: where it was made and what it is for.
    origin: Origin,
    usage: AtomicU8,
}

impl Held {
    /// Counts `bytes` as `kind` in the process's ledger, on or off: callers
    /// ask [`on`] first. Of the shared kind, also under `origin` and use
    /// `usage` ([`Use`], a kind's number, or [`UNNAMED`]).
    #[cfg_attr(not(test), allow(dead_code))]
    fn new(kind: Kind, bytes: u64, origin: Origin, usage: u8) -> Held {
        Held::new_asked(kind, bytes, bytes, origin, usage)
    }

    /// [`Held::new`] of a resource whose callers asked for `asked` of its bytes.
    fn new_asked(kind: Kind, bytes: u64, asked: u64, origin: Origin, usage: u8) -> Held {
        let asked = asked.min(bytes);
        LEDGER.add_asked(kind, bytes, asked);
        if kind == Kind::Shared {
            LEDGER.shared_add(origin, usage, bytes);
        }
        Held { kind: AtomicU8::new(kind as u8), bytes, asked: AtomicU64::new(asked), origin, usage: AtomicU8::new(usage) }
    }

    /// Its callers asked for `asked` of its bytes (at most all of them).
    #[cfg_attr(not(windows), allow(dead_code))]
    fn set_asked(&self, asked: u64) {
        let asked = asked.min(self.bytes);
        let before = self.asked.swap(asked, Relaxed);
        LEDGER.asked_by(self.kind(), asked, before);
    }

    /// Of the shared kind: it is for `usage` from now on. (Of the others: nothing.)
    fn set_use(&self, usage: u8) {
        if self.kind() != Kind::Shared {
            return;
        }
        let before = self.usage.swap(usage, Relaxed);
        if before != usage {
            LEDGER.shared_sub(self.origin, before, self.bytes);
            LEDGER.shared_add(self.origin, usage, self.bytes);
        }
    }

    fn kind(&self) -> Kind {
        NAMES[usize::from(self.kind.load(Relaxed)).min(KINDS - 1)].0
    }

    fn retag(&self, to: Kind) {
        let from = NAMES[usize::from(self.kind.swap(to as u8, Relaxed)).min(KINDS - 1)].0;
        LEDGER.moved_asked(from, to, self.bytes, self.asked.load(Relaxed));
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        let kind = self.kind();
        LEDGER.sub_asked(kind, self.bytes, self.asked.load(Relaxed));
        if kind == Kind::Shared {
            LEDGER.shared_sub(self.origin, self.usage.load(Relaxed), self.bytes);
        }
    }
}

#[cfg(windows)]
mod object {
    use super::{Held, Kind, Origin, UNNAMED, Use, on};
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicU32, Ordering};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::{GUID, HRESULT, IUnknown, Interface};

    /// The private data a counted resource or heap holds ([`Notice`]).
    const KEY: GUID = GUID::from_u128(0x8a3e51c7_2d94_4f0b_b6a1_3c5d9e7f1042);

    /// An object the resource holds and releases when it goes: its bytes
    /// leave the ledger then.
    #[repr(C)]
    struct Notice {
        methods: &'static [*const (); 3],
        references: AtomicU32,
        held: Held,
        /// Its entry in the list of objects ([`super::OBJECTS`]).
        key: usize,
        serial: u64,
    }

    struct Methods([*const (); 3]);
    // SAFETY: function addresses only.
    unsafe impl Sync for Methods {}
    static NOTICE: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        // SAFETY: COM's arguments.
        unsafe {
            if out.is_null() {
                return HRESULT(0x8000_4003_u32 as i32);
            }
            if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
                add_ref(this);
                *out = this;
                return HRESULT(0);
            }
            *out = std::ptr::null_mut();
        }
        HRESULT(0x8000_4002_u32 as i32)
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: one of ours, alive while a reference to it is.
        unsafe { (*this.cast::<Notice>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: as above; the last reference frees the box it was made as,
        // and with it the bytes it held in the ledger.
        unsafe {
            let left = (*this.cast::<Notice>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
            if left == 0 {
                let notice = Box::from_raw(this.cast::<Notice>());
                if crate::shadow::burst::enabled() {
                    tracing::info!(frame = crate::frame::current(), allocation = notice.serial,
                        resource = notice.key, "shadow burst allocation released");
                }
                super::leave(notice.key, notice.serial);
                drop(notice);
            }
            left
        }
    }

    /// Counts `bytes` as `kind` until `object` goes. An object counted
    /// before is counted anew (the host releases the notice it held).
    #[allow(clippy::too_many_arguments)]
    fn hang(
        object: &ID3D12Object,
        kind: Kind,
        (bytes, asked): (u64, u64),
        origin: Origin,
        usage: u8,
        key: usize,
        shape: super::Shape,
        at: &'static std::panic::Location<'static>,
    ) {
        let serial = super::enter(key, kind, bytes, shape, at, crate::frame::current());
        if crate::shadow::burst::enabled() {
            let source = crate::shadow::burst::source();
            tracing::info!(frame = crate::frame::current(), allocation = serial, resource = key, ?kind, ?origin,
                allocated_bytes = bytes, resource_bytes = asked, operation = source.operation, owner = source.owner,
                request_start = source.address, request_bytes = source.bytes, caller = %at, "shadow burst allocation");
        }
        let notice = Box::into_raw(Box::new(Notice {
            methods: &NOTICE.0,
            references: AtomicU32::new(1),
            held: Held::new_asked(kind, bytes, asked, origin, usage),
            key,
            serial,
        }));
        // SAFETY: a COM object of ours with one reference, which this drops
        // at the end; the object takes its own. Refused, the drop takes the
        // bytes out again.
        unsafe {
            let notice = IUnknown::from_raw(notice.cast());
            let _ = object.SetPrivateDataInterface(&KEY, &notice);
        }
    }

    /// The kinds of card memory the CPU maps.
    fn mapped(kind: Kind) -> bool {
        matches!(kind, Kind::WindowMapped | Kind::BufferCopyMapped | Kind::OtherMapped)
    }

    /// Where a resource of heap properties `heap` is counted when its caller
    /// says `kind`: memory of the PC is [`Kind::Shared`] whatever the caller
    /// says, and card memory the CPU maps is never one of the card-only kinds.
    pub(super) fn kind_in(heap: &D3D12_HEAP_PROPERTIES, kind: Kind) -> Kind {
        match heap.Type {
            D3D12_HEAP_TYPE_UPLOAD | D3D12_HEAP_TYPE_READBACK => Kind::Shared,
            D3D12_HEAP_TYPE_CUSTOM if heap.MemoryPoolPreference == D3D12_MEMORY_POOL_L0 => Kind::Shared,
            D3D12_HEAP_TYPE_GPU_UPLOAD if !mapped(kind) => Kind::OtherMapped,
            _ => kind,
        }
    }

    /// Where memory of heap properties `heap` that is [`Kind::Shared`] was
    /// made: by heap type, and whether it is a block (`block`) or a resource
    /// of its own.
    pub(super) fn origin_of(heap: &D3D12_HEAP_PROPERTIES, block: bool) -> Origin {
        let l0 = heap.Type == D3D12_HEAP_TYPE_CUSTOM && heap.MemoryPoolPreference == D3D12_MEMORY_POOL_L0;
        match heap.Type {
            D3D12_HEAP_TYPE_UPLOAD if block => Origin::UploadBlock,
            D3D12_HEAP_TYPE_UPLOAD => Origin::Upload,
            D3D12_HEAP_TYPE_READBACK => Origin::ReadBack,
            _ if l0 && block => Origin::PcBlock,
            _ if l0 => Origin::PcMapped,
            _ => Origin::Other,
        }
    }

    /// The first use of what is counted as `counted` and its caller called
    /// `said`: the caller's kind when the heap made it shared, else unnamed.
    pub(super) fn first_use(counted: Kind, said: Kind) -> u8 {
        if counted == Kind::Shared && said != Kind::Shared { said as u8 } else { UNNAMED }
    }

    /// A committed resource was made on `device`: it is counted as `kind`
    /// (or as its heap type says, [`kind_in`]) with the bytes the host says
    /// a resource of its description takes, until it goes.
    #[track_caller]
    pub(crate) fn made(device: &ID3D12Device, resource: &ID3D12Resource, kind: Kind) {
        if !on() {
            return;
        }
        let at = std::panic::Location::caller();
        let mut heap = D3D12_HEAP_PROPERTIES::default();
        // SAFETY: plain queries of a live resource and the device; the out
        // pointer is ours.
        let (heap, bytes, asked, shape) = unsafe {
            // (Refused for a reserved resource, which has no memory of its own.)
            if resource.GetHeapProperties(Some(&mut heap), None).is_err() {
                return;
            }
            let desc = resource.GetDesc();
            let info = device.GetResourceAllocationInfo(0, &[desc]);
            let buffer = desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
            let width = if buffer { desc.Width } else { 0 };
            let bytes = if info.SizeInBytes == u64::MAX { width } else { info.SizeInBytes };
            // A buffer's callers asked for its width; a texture's for what it takes.
            (heap, bytes, if buffer { width } else { bytes }, shape_of(&desc))
        };
        let Ok(object) = resource.cast::<ID3D12Object>() else { return };
        let counted = kind_in(&heap, kind);
        hang(
            &object,
            counted,
            (bytes, asked),
            origin_of(&heap, false),
            first_use(counted, kind),
            resource.as_raw() as usize,
            shape,
            at,
        );
    }

    /// A heap was made: it is counted whole as `kind` (or as its type says)
    /// until it goes.
    #[track_caller]
    pub(crate) fn heap(heap: &ID3D12Heap, kind: Kind) {
        if !on() {
            return;
        }
        let at = std::panic::Location::caller();
        // SAFETY: a plain query of a live heap.
        let desc = unsafe { heap.GetDesc() };
        let Ok(object) = heap.cast::<ID3D12Object>() else { return };
        let counted = kind_in(&desc.Properties, kind);
        hang(
            &object,
            counted,
            (desc.SizeInBytes, desc.SizeInBytes),
            origin_of(&desc.Properties, true),
            first_use(counted, kind),
            heap.as_raw() as usize,
            super::Shape::default(),
            at,
        );
    }

    /// A resource or heap counted before is of kind `kind` from now on.
    /// Nothing happens to one that was never counted, or that is counted as
    /// mapped card memory (its heap type decided that). One counted as
    /// shared stays shared: `kind` becomes its use ([`shared_use`]), as a
    /// title buffer's copy the card had no room for.
    #[track_caller]
    pub(crate) fn retag(object: &impl Interface, kind: Kind) {
        if !on() {
            return;
        }
        let at = std::panic::Location::caller();
        with_held(object, |notice| {
            let held = &notice.held;
            let now = held.kind();
            if now == Kind::Shared {
                held.set_use(kind as u8);
            } else if mapped(now) == mapped(kind) {
                held.retag(kind);
                super::entry_retagged(notice.key, notice.serial, kind, at, crate::frame::current());
            }
        });
    }

    /// The callers of a counted resource asked for `bytes` of it (a title
    /// buffer's copy rounded up to 64 KiB, a scratch buffer rounded up to its
    /// pool's size): what it takes past that is the card's waste in the
    /// ledger's line of it. Nothing for an object that was never counted.
    pub(crate) fn asked(object: &impl Interface, bytes: u64) {
        if !on() {
            return;
        }
        with_held(object, |notice| notice.held.set_asked(bytes));
    }

    /// A resource counted as shared (memory of the PC) is for `usage`.
    /// Nothing happens to one counted otherwise, or not counted (a buffer
    /// cut from a block: its block counts it).
    pub(crate) fn shared_use(object: &impl Interface, usage: Use) {
        if !on() {
            return;
        }
        with_held(object, |notice| {
            if crate::shadow::burst::enabled() && notice.held.kind() == Kind::Shared {
                tracing::info!(allocation = notice.serial, ?usage, "shadow burst allocation use");
            }
            notice.held.set_use(usage as u8);
        });
    }

    #[cfg(test)]
    pub(crate) fn test_usage(object: &impl Interface) -> Option<u8> {
        let mut usage = None;
        with_held(object, |notice| usage = Some(notice.held.usage.load(Ordering::Relaxed)));
        usage
    }

    /// Runs `f` with the notice `object` carries, if it counts anything.
    fn with_held(object: &impl Interface, f: impl FnOnce(&Notice)) {
        let Ok(object) = object.cast::<ID3D12Object>() else { return };
        let mut size = std::mem::size_of::<*mut c_void>() as u32;
        let mut unknown: *mut c_void = std::ptr::null_mut();
        // SAFETY: the private data under `KEY` is only ever a `Notice` of
        // ours ([`hang`]); the host hands the interface back with a
        // reference added, which `release` takes away again. The object
        // keeps its own reference throughout.
        unsafe {
            if object.GetPrivateData(&KEY, &mut size, Some((&raw mut unknown).cast())).is_err() || unknown.is_null() {
                return;
            }
            f(&*unknown.cast::<Notice>());
            release(unknown);
        }
    }

    /// The swap chain has `buffers` back buffers of this size and format:
    /// counted as what a render target of that description takes, each.
    /// (What a frame-generation proxy keeps beside them is not known here.)
    #[track_caller]
    pub(crate) fn swap_chain(device: &ID3D12Device, width: u32, height: u32, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, buffers: u32) {
        if !on() {
            return;
        }
        let at = std::panic::Location::caller();
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(width),
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        // SAFETY: a plain query.
        let info = unsafe { device.GetResourceAllocationInfo(0, &[desc]) };
        if info.SizeInBytes != u64::MAX {
            super::set(Kind::SwapChain, info.SizeInBytes * u64::from(buffers), u64::from(buffers));
            // One entry for all the back buffers (no object of ours to hang
            // it on): told again, it replaces what was there.
            let mut shape = shape_of(&desc);
            shape.depth = buffers;
            super::enter(SWAP_CHAIN_KEY, Kind::SwapChain, info.SizeInBytes * u64::from(buffers), shape, at, crate::frame::current());
        }
    }

    /// The key of the swap chain's entry: no interface lies at address 1.
    const SWAP_CHAIN_KEY: usize = 1;

    fn shape_of(desc: &D3D12_RESOURCE_DESC) -> super::Shape {
        super::Shape {
            dimension: desc.Dimension.0 as u32,
            width: desc.Width,
            height: desc.Height,
            depth: u32::from(desc.DepthOrArraySize),
            mips: u32::from(desc.MipLevels),
            format: desc.Format.0 as u32,
            samples: desc.SampleDesc.Count,
            flags: desc.Flags.0 as u32,
        }
    }
}

#[cfg(windows)]
pub(crate) use object::{asked, heap, made, retag, shared_use, swap_chain};
#[cfg(all(test, windows))]
pub(crate) use object::test_usage;

/// Of kind `kind`, `plus` bytes more and `minus` fewer are asked for while
/// what the card takes stays: a slot of `crate::pack` cut from, or given
/// back to, a buffer counted whole.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn asked_by(kind: Kind, plus: u64, minus: u64) {
    if on() {
        LEDGER.asked_by(kind, plus, minus);
    }
}

/// Whether [`report`] would log in frame `frame`: asked before the caller
/// asks DXGI for the memory figures.
pub(crate) fn due(frame: u64) -> bool {
    if !on() {
        return false;
    }
    let last = LEDGER.reported.load(Relaxed);
    last == u64::MAX || frame >= last.saturating_add(EVERY)
}

/// Sample the atomic counters even when the frame that is filling memory
/// has not reached Present. Do not query pools or enumerate live resources
/// here, since an allocation can ask for the DXGI budget under a pool lock.
/// Texture bytes not held by placed resources include slack and resting
/// ranges, not just empty blocks; the count is of blocks, not empty blocks.
#[cfg(windows)]
pub(crate) fn report_pressure(frame: u64, memory: [u64; 4]) {
    let [budget, used, ..] = memory;
    if budget == 0 || used < budget - budget / 10 || !on() {
        return;
    }
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::coarse_ms();
    let next = NEXT.load(Relaxed);
    if now < next || NEXT.compare_exchange(next, now.saturating_add(1000), Relaxed, Relaxed).is_err() {
        return;
    }
    for line in lines(frame, &LEDGER.samples(), &LEDGER.shared_samples(), Some(memory), true) {
        tracing::info!(reason = "near DXGI local budget", "{line}");
    }
}

/// Once a frame: every 600 frames the kinds go to the log, largest first,
/// with their sum and, beside it, what DXGI says the process uses.
/// `memory`: the local budget, local use, shared budget and shared use, as
/// `Host::video_memory` returns them.
pub(crate) fn report(frame: u64, memory: Option<[u64; 4]>) {
    if !on() {
        return;
    }
    let last = LEDGER.reported.load(Relaxed);
    if last == u64::MAX {
        // The first call only notes where the count of frames starts.
        let _ = LEDGER.reported.compare_exchange(u64::MAX, frame, Relaxed, Relaxed);
        return;
    }
    if frame < last.saturating_add(EVERY) || LEDGER.reported.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    let mut samples = LEDGER.samples();
    #[cfg(windows)]
    split_spare(&mut samples, crate::pool::empty_texture_blocks());
    for line in lines(frame, &samples, &LEDGER.shared_samples(), memory, false) {
        tracing::info!("{line}");
    }
    tracing::info!("{}", waste_line(&samples, &LEDGER.askeds()));
    #[cfg(windows)]
    for line in crate::pack::lines() {
        tracing::info!("{line}");
    }
    #[cfg(windows)]
    tracing::info!("{}", crate::pool::ledger_line());
    // The largest objects of the kinds past what the console holds, and how
    // long each was not used; then what the title's targets are on the host.
    let entries: Vec<Entry> = objects().as_ref().map(|map| map.values().copied().collect()).unwrap_or_default();
    for line in top_lines(frame, &entries) {
        tracing::info!("{line}");
    }
    #[cfg(windows)]
    for line in crate::resource::card_ledger_targets(frame) {
        tracing::info!("{line}");
    }
}

/// Takes the slack out of the spare texture blocks' figure: of the bytes no
/// texture holds, those of `empty` (blocks, bytes) stay spare, the rest is
/// slack of blocks that hold something.
fn split_spare(samples: &mut [Sample; KINDS], empty: [u64; 2]) {
    let spare = samples[Kind::TextureBlockSpare as usize];
    let kept = empty[1].min(spare.live);
    samples[Kind::TextureBlockSlack as usize] =
        Sample { live: spare.live - kept, count: spare.count.saturating_sub(empty[0]), made: 0, freed: 0 };
    samples[Kind::TextureBlockSpare as usize] = Sample { live: kept, count: empty[0].min(spare.count), ..spare };
}

/// The kinds of layer overhead whose bytes asked for and taken the waste
/// line ([`waste_line`]) tells. Those held for later (made ahead, given back
/// to a pool) were asked for by no one: all they take is waste.
const WASTE: [(Kind, bool); 9] = [
    (Kind::BeforeTwin, true),
    (Kind::BufferCopy, true),
    (Kind::Indirect, true),
    (Kind::Scratch, true),
    (Kind::UavPool, false),
    (Kind::AheadStore, false),
    (Kind::TwinTexture, true),
    (Kind::SwapChain, true),
    (Kind::RtScratch, true),
];

fn mb1(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / (1u64 << 20) as f64)
}

/// One line: for each kind of [`WASTE`], the MB its callers asked for and
/// the MB the card takes for them (and how many objects), then the texture
/// blocks' pieces against the blocks, and what the card takes past what
/// was asked in all of them: what a run with `crate::pack` or the pools'
/// trim (`XORCIST_POOL_TRIM`) gives back shows here.
fn waste_line(samples: &[Sample; KINDS], asked: &[u64; KINDS]) -> String {
    let mut line = String::from("card ledger waste, MB asked / taken on the card (count):");
    let (mut all_asked, mut all_taken) = (0u64, 0u64);
    for (kind, counts) in WASTE {
        let s = samples[kind as usize];
        if s.live == 0 && s.count == 0 {
            continue;
        }
        let a = if counts { asked[kind as usize].min(s.live) } else { 0 };
        all_asked += a;
        all_taken += s.live;
        line.push_str(&format!(" {} {}/{} ({}),", NAMES[kind as usize].1, mb1(a), mb1(s.live), s.count));
    }
    let used = samples[Kind::TextureBlockUsed as usize].live;
    let blocks = used + samples[Kind::TextureBlockSpare as usize].live + samples[Kind::TextureBlockSlack as usize].live;
    if blocks > 0 {
        all_asked += used;
        all_taken += blocks;
        line.push_str(&format!(" tex-blocks {}/{},", mb1(used), mb1(blocks)));
    }
    line.pop();
    line.push_str(&format!("; past what was asked: {} MB", mb(all_taken.saturating_sub(all_asked))));
    line.truncate(LINE - 1);
    line
}

/// The sum of the card's own kinds (every kind but [`Kind::Shared`]).
fn local(samples: &[Sample; KINDS]) -> u64 {
    NAMES.iter().filter(|(kind, _)| *kind != Kind::Shared).map(|(kind, _)| samples[*kind as usize].live).sum()
}

fn mb(bytes: u64) -> u64 {
    (bytes + (1 << 19)) >> 20
}

/// The report: the sums beside DXGI's figures, then the kinds that hold
/// something as "name MB (count)", largest first. Each line is under
/// [`LINE`] characters; kinds that do not fit in two lines are told as how
/// many more there are and what they hold together.
fn lines(frame: u64, samples: &[Sample; KINDS], shared_by: &SharedSamples, memory: Option<[u64; 4]>, unsplit: bool) -> Vec<String> {
    let sum = local(samples);
    let shared = samples[Kind::Shared as usize];
    let (made, freed) = samples.iter().fold((0, 0), |(m, f), s| (m + s.made, f + s.freed));
    let dxgi = match memory {
        Some([budget, used, _, shared_used]) => format!(
            "DXGI local usage {} of budget {} MB, nonlocal usage {} MB; tracked shared-class allocations {} MB ({})",
            mb(used), mb(budget), mb(shared_used), mb(shared.live), shared.count
        ),
        None => format!("DXGI gave no figures; tracked shared-class allocations {} MB ({})", mb(shared.live), shared.count),
    };
    let mut out = vec![format!(
        "card ledger, frame {frame}: tracked local-class allocations {} MB; {dxgi}; made {} MB, freed {} MB since the start",
        mb(sum),
        mb(made),
        mb(freed)
    )];
    let kinds: Vec<(String, u64, u64)> = NAMES
        .iter()
        .filter(|(kind, _)| *kind != Kind::Shared)
        .map(|&(kind, name)| {
            let name = if unsplit && kind == Kind::TextureBlockSpare { "tex-block-unassigned" } else { name };
            (name.to_string(), samples[kind as usize].live, samples[kind as usize].count)
        })
        .filter(|&(_, live, count)| live > 0 || count > 0)
        .collect();
    pack(&mut out, ["card ledger kinds, MB (count):", "card ledger kinds, the rest:"], kinds);
    let mut shared = Vec::new();
    for (o, uses) in shared_by.iter().enumerate() {
        for (u, &(live, count)) in uses.iter().enumerate() {
            if live > 0 || count > 0 {
                shared.push((format!("{}/{}", ORIGIN_NAMES[o], use_name(u)), live, count));
            }
        }
    }
    pack(&mut out, ["card ledger shared by origin/use, MB (count):", "card ledger shared, the rest:"], shared);
    out
}

/// Adds `items` (name, live bytes, count) to `out`, largest first, as
/// "name MB (count)" in at most two lines under [`LINE`] characters that
/// begin with `heads`; what does not fit is told as how many more there are
/// and what they hold together. Nothing for no items.
fn pack(out: &mut Vec<String>, heads: [&str; 2], mut items: Vec<(String, u64, u64)>) {
    items.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    // (Room is left at the end of a line for the words that say what did not fit.)
    const TAIL: usize = 40;
    let mut at = 0;
    for head in heads {
        if at == items.len() {
            break;
        }
        let mut line = String::from(head);
        while let Some((name, live, count)) = items.get(at) {
            let item = format!(" {name} {} ({count}),", mb(*live));
            if line.len() + item.len() + TAIL >= LINE {
                break;
            }
            line.push_str(&item);
            at += 1;
        }
        line.pop();
        out.push(line);
    }
    if at < items.len() {
        let rest: u64 = items[at..].iter().map(|&(_, live, _)| live).sum();
        let line = out.last_mut().expect("a line of items");
        line.push_str(&format!(", and {} more with {} MB", items.len() - at, mb(rest)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    #[test]
    fn the_waste_line_tells_asked_against_taken() {
        let l = Ledger::new();
        // 3 hash buffers of 48 bytes, 64 KiB each; a packed chunk of 4 MiB
        // with 2 slots asked (asked 0 for the chunk itself).
        for _ in 0..3 {
            l.add_asked(Kind::BeforeTwin, 65536, 48);
        }
        l.add_asked(Kind::BeforeTwin, 4 * MIB, 0);
        l.asked_by(Kind::BeforeTwin, 96, 0);
        l.add_asked(Kind::UavPool, MIB, MIB);
        l.add(Kind::TextureBlockUsed, 48 * MIB);
        l.add(Kind::TextureBlockSpare, 16 * MIB);
        let s = l.samples();
        let line = waste_line(&s, &l.askeds());
        assert!(line.starts_with("card ledger waste, MB asked / taken on the card (count):"), "{line}");
        assert!(line.contains(" before-twin 0.0/4.2 (4)"), "{line}");
        // Held for later: asked by no one.
        assert!(line.contains(" uav-pool 0.0/1.0 (1)"), "{line}");
        assert!(line.contains(" tex-blocks 48.0/64.0"), "{line}");
        assert!(line.ends_with("; past what was asked: 21 MB"), "{line}");
        assert!(line.len() < LINE);
        // A slot given back: the asked bytes go, the chunk stays.
        l.asked_by(Kind::BeforeTwin, 0, 96);
        assert_eq!(l.askeds()[Kind::BeforeTwin as usize], 3 * 48);
    }

    #[test]
    fn asked_bytes_move_with_the_kind_and_leave_with_the_holder() {
        let held = Held::new_asked(Kind::AheadStore, 65536, 65536, Origin::Other, UNNAMED);
        let before = LEDGER.askeds();
        held.retag(Kind::BufferCopy);
        held.set_asked(1000);
        let after = LEDGER.askeds();
        assert_eq!(before[Kind::AheadStore as usize] - after[Kind::AheadStore as usize], 65536);
        assert_eq!(after[Kind::BufferCopy as usize] - before[Kind::BufferCopy as usize], 1000);
        drop(held);
        assert_eq!(LEDGER.askeds()[Kind::BufferCopy as usize], before[Kind::BufferCopy as usize]);
        // Never more asked than taken.
        let held = Held::new_asked(Kind::PagedSpare, 10, 99, Origin::Other, UNNAMED);
        assert_eq!(held.asked.load(Relaxed), 10);
    }

    #[test]
    fn names_are_in_the_order_of_the_kinds() {
        for (i, (kind, name)) in NAMES.iter().enumerate() {
            assert_eq!(*kind as usize, i, "{name}");
        }
    }

    #[test]
    fn bytes_made_and_freed_add_up() {
        let l = Ledger::new();
        l.add(Kind::BufferCopy, 3 * MIB);
        l.add(Kind::BufferCopy, 5 * MIB);
        l.sub(Kind::BufferCopy, 3 * MIB);
        assert_eq!(l.samples()[Kind::BufferCopy as usize], Sample { live: 5 * MIB, count: 1, made: 8 * MIB, freed: 3 * MIB });
        // Taken without being added: nothing goes below zero.
        l.sub(Kind::Window, MIB);
        assert_eq!(l.samples()[Kind::Window as usize], Sample { live: 0, count: 0, made: 0, freed: MIB });
    }

    #[test]
    fn a_resource_that_changes_hands_is_counted_once() {
        let l = Ledger::new();
        l.add(Kind::AheadStore, 65536);
        l.moved(Kind::AheadStore, Kind::BufferCopy, 65536);
        l.moved(Kind::BufferCopy, Kind::BufferCopy, 65536);
        let s = l.samples();
        assert_eq!((s[Kind::AheadStore as usize].live, s[Kind::AheadStore as usize].count), (0, 0));
        assert_eq!(s[Kind::BufferCopy as usize], Sample { live: 65536, count: 1, made: 65536, freed: 0 });
        assert_eq!(local(&s), 65536);
    }

    #[test]
    fn pieces_move_between_spare_and_used_and_the_block_stays_whole() {
        let l = Ledger::new();
        let (spare, used) = (Kind::TextureBlockSpare, Kind::TextureBlockUsed);
        l.add(spare, 64 * MIB);
        l.place(spare, used, 4 * MIB);
        l.place(spare, used, 8 * MIB);
        let s = l.samples();
        assert_eq!((s[spare as usize].live, s[spare as usize].count), (52 * MIB, 1));
        assert_eq!((s[used as usize].live, s[used as usize].count), (12 * MIB, 2));
        assert_eq!(local(&s), 64 * MIB);
        l.unplace(spare, used, 4 * MIB);
        l.unplace(spare, used, 8 * MIB);
        l.sub(spare, 64 * MIB);
        let s = l.samples();
        assert_eq!(local(&s), 0);
        assert_eq!(s[used as usize], Sample { live: 0, count: 0, made: 12 * MIB, freed: 12 * MIB });
    }

    #[test]
    fn the_report_tells_empty_blocks_from_slack() {
        let l = Ledger::new();
        let (spare, used) = (Kind::TextureBlockSpare, Kind::TextureBlockUsed);
        for _ in 0..3 {
            l.add(spare, 64 * MIB);
        }
        l.place(spare, used, 40 * MIB);
        let mut s = l.samples();
        // One block holds the texture; two are empty.
        split_spare(&mut s, [2, 128 * MIB]);
        assert_eq!((s[spare as usize].live, s[spare as usize].count), (128 * MIB, 2));
        assert_eq!((s[Kind::TextureBlockSlack as usize].live, s[Kind::TextureBlockSlack as usize].count), (24 * MIB, 1));
        assert_eq!(local(&s), 192 * MIB);
        // The pools said more than the ledger holds (a block made between
        // the two looks): the sum is still the ledger's.
        let mut s = l.samples();
        split_spare(&mut s, [9, 900 * MIB]);
        assert_eq!(local(&s), 192 * MIB);
        assert_eq!(s[Kind::TextureBlockSlack as usize].live, 0);
    }

    #[test]
    fn a_kind_told_whole_replaces_what_it_was() {
        let l = Ledger::new();
        l.set(Kind::SwapChain, 90 * MIB, 3);
        l.set(Kind::SwapChain, 40 * MIB, 3);
        assert_eq!(l.samples()[Kind::SwapChain as usize], Sample { live: 40 * MIB, count: 3, made: 90 * MIB, freed: 50 * MIB });
    }

    #[test]
    fn held_bytes_leave_with_their_holder_under_the_kind_they_have_then() {
        // (The process's ledger, which nothing else writes in tests: the
        // switch is off. This test alone uses these two kinds.)
        let before = LEDGER.samples();
        let held = Held::new(Kind::External, 7 * MIB, Origin::Other, UNNAMED);
        held.retag(Kind::Indirect);
        let now = LEDGER.samples();
        assert_eq!(now[Kind::External as usize].live, before[Kind::External as usize].live);
        assert_eq!(now[Kind::Indirect as usize].live, before[Kind::Indirect as usize].live + 7 * MIB);
        drop(held);
        let now = LEDGER.samples();
        assert_eq!(now[Kind::Indirect as usize].live, before[Kind::Indirect as usize].live);
        assert_eq!(now[Kind::Indirect as usize].count, before[Kind::Indirect as usize].count);
    }

    #[cfg(windows)]
    #[test]
    fn the_heap_type_decides_between_card_and_shared() {
        use windows::Win32::Graphics::Direct3D12::*;
        let of = |kind: D3D12_HEAP_TYPE| D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        assert_eq!(object::kind_in(&of(D3D12_HEAP_TYPE_DEFAULT), Kind::BufferCopy), Kind::BufferCopy);
        assert_eq!(object::kind_in(&of(D3D12_HEAP_TYPE_UPLOAD), Kind::BufferCopy), Kind::Shared);
        assert_eq!(object::kind_in(&of(D3D12_HEAP_TYPE_READBACK), Kind::OtherLocal), Kind::Shared);
        assert_eq!(object::kind_in(&of(D3D12_HEAP_TYPE_GPU_UPLOAD), Kind::OtherLocal), Kind::OtherMapped);
        assert_eq!(object::kind_in(&of(D3D12_HEAP_TYPE_GPU_UPLOAD), Kind::WindowMapped), Kind::WindowMapped);
        assert_eq!(object::kind_in(&of(D3D12_HEAP_TYPE_GPU_UPLOAD), Kind::BufferCopyMapped), Kind::BufferCopyMapped);
        let l0 = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        assert_eq!(object::kind_in(&l0, Kind::RtArena), Kind::Shared);
    }

    #[test]
    fn the_lines_distinguish_tracked_allocations_from_dxgi_usage() {
        let l = Ledger::new();
        l.add(Kind::TextureBlockUsed, 3000 * MIB);
        l.add(Kind::BufferCopy, 1000 * MIB);
        l.add(Kind::BufferCopy, 24 * MIB);
        l.add(Kind::AccelStructure, 400 * MIB);
        l.add(Kind::Shared, 2000 * MIB);
        let out = lines(1200, &l.samples(), &l.shared_samples(), Some([11_200 * MIB, 12_800 * MIB, 16_000 * MIB, 2_500 * MIB]), false);
        assert_eq!(out.len(), 2);
        assert_eq!(
            out[0],
            "card ledger, frame 1200: tracked local-class allocations 4424 MB; DXGI local usage 12800 of budget 11200 MB, nonlocal usage 2500 MB; \
             tracked shared-class allocations 2000 MB (1); made 6424 MB, freed 0 MB since the start"
        );
        // Largest first, shared not among them, kinds with nothing left out.
        assert_eq!(out[1], "card ledger kinds, MB (count): tex-block-used 3000 (1), buffer-copy 1024 (2), accel 400 (1)");
        // Tracked allocation sizes can exceed DXGI usage without implying an error.
        let out = lines(1800, &l.samples(), &l.shared_samples(), Some([11_200 * MIB, 4_000 * MIB, 0, 0]), false);
        assert!(out[0].contains("tracked local-class allocations 4424 MB; DXGI local usage 4000"), "{}", out[0]);
        let out = lines(1800, &l.samples(), &l.shared_samples(), None, false);
        assert!(out[0].contains("DXGI gave no figures"), "{}", out[0]);
    }

    #[test]
    fn pressure_report_does_not_call_partly_used_texture_blocks_spare() {
        let l = Ledger::new();
        l.add(Kind::TextureBlockSpare, 16 * MIB);
        l.place(Kind::TextureBlockSpare, Kind::TextureBlockUsed, 4 * MIB);
        let samples = l.samples();
        let pressure = lines(1, &samples, &l.shared_samples(), None, true);
        assert!(pressure.iter().any(|line| line.contains("tex-block-unassigned 12 (1)")));
        assert!(!pressure.iter().any(|line| line.contains("tex-block-spare")));
        let mut split = samples;
        split_spare(&mut split, [0, 0]);
        let regular = lines(1, &split, &l.shared_samples(), None, false);
        assert!(regular.iter().any(|line| line.contains("tex-block-slack 12 (1)")));
    }

    #[test]
    fn every_line_is_under_400_characters_with_every_kind_at_its_widest() {
        let l = Ledger::new();
        for (i, (kind, _)) in NAMES.iter().enumerate() {
            for _ in 0..3 {
                l.add(*kind, (90_000 + i as u64) * MIB);
            }
            l.set(*kind, (90_000 + i as u64) * MIB, 1_234_567);
        }
        let big = 99_999 * MIB;
        let out = lines(u64::from(u32::MAX), &l.samples(), &l.shared_samples(), Some([big, big, big, big]), false);
        assert!((2..=3).contains(&out.len()), "{out:?}");
        for line in &out {
            assert!(line.len() < LINE, "{} characters: {line}", line.len());
        }
        // What did not fit is told as a count and a sum, so the kinds named
        // and the rest add up to the sum of the first line.
        let last = out.last().unwrap();
        assert!(last.contains(" more with "), "{last}");
        let named = out[1..].iter().map(|line| line.matches(" (1234567)").count()).sum::<usize>();
        let more: usize = last.rsplit(", and ").next().unwrap().split(' ').next().unwrap().parse().unwrap();
        assert_eq!(named + more, KINDS - 1);
    }

    #[track_caller]
    fn entry(serial: u64, kind: Kind, bytes: u64, made: u64, used: u64) -> Entry {
        Entry {
            serial,
            kind,
            bytes,
            shape: Shape { dimension: 3, width: 2560, height: 1440, depth: 1, mips: 1, format: 10, samples: 1, flags: 1 },
            made_at: std::panic::Location::caller(),
            tagged_at: None,
            made,
            used,
        }
    }

    #[test]
    fn the_largest_listed_objects_come_first_with_their_age() {
        let entries = vec![
            entry(1, Kind::RenderTarget, 30 * MIB, 100, 1100),
            entry(2, Kind::TextureBlockUsed, 900 * MIB, 0, 0),
            entry(3, Kind::Scratch, 4 * MIB, 500, 500),
            entry(4, Kind::DepthTarget, 60 * MIB, 0, 1199),
        ];
        let out = top_lines(1200, &entries);
        // Three listed (texture blocks are not), then the line of the unused.
        assert_eq!(out.len(), 4, "{out:?}");
        assert!(out[0].starts_with("card ledger largest 1/3: depth-target 60.0 MB 2d 2560x1440x1 m1 s1 f10 fl0x1, made at cardledger.rs:"), "{}", out[0]);
        assert!(out[0].ends_with(", made 1200 frames ago, unused for 1 frames"), "{}", out[0]);
        assert!(out[1].contains("render-target 30.0 MB") && out[1].ends_with("unused for 100 frames"), "{}", out[1]);
        assert!(out[2].contains("scratch 4.0 MB") && out[2].ends_with("unused for 700 frames"), "{}", out[2]);
        assert_eq!(
            out[3],
            "card ledger unused, MB of kind (count) unused 60+ / 600+ frames: render-target 30 (1) 30 (1) / 0 (0), \
             depth-target 60 (1) 0 (0) / 0 (0), scratch 4 (1) 4 (1) / 4 (1)"
        );
        assert!(top_lines(1200, &[entry(5, Kind::TextureBlockUsed, MIB, 0, 0)]).is_empty());
    }

    #[test]
    fn at_most_25_largest_and_every_line_under_400_characters() {
        let mut entries = Vec::new();
        for i in 0..200u64 {
            let kind = LISTED[(i % LISTED.len() as u64) as usize];
            let mut e = entry(i + 1, kind, (i + 1) * 99_999 * MIB, 0, 0);
            e.shape = Shape {
                dimension: 4,
                width: u64::MAX,
                height: u32::MAX,
                depth: u32::MAX,
                mips: u32::MAX,
                format: u32::MAX,
                samples: u32::MAX,
                flags: u32::MAX,
            };
            e.tagged_at = Some(std::panic::Location::caller());
            entries.push(e);
        }
        let out = top_lines(u64::MAX, &entries);
        assert_eq!(out.len(), LISTED_MOST + 1);
        assert!(out[0].contains(" 1/25: "), "{}", out[0]);
        for line in &out {
            assert!(line.len() < LINE, "{} characters: {line}", line.len());
        }
    }

    #[test]
    fn a_newer_notice_of_one_object_keeps_its_entry() {
        // (A key no interface has, in the process's list, which nothing else
        // in tests writes: the switch is off.)
        let key = 0x10;
        let at = std::panic::Location::caller();
        let old = enter(key, Kind::RenderTarget, MIB, Shape::default(), at, 1);
        let new = enter(key, Kind::RenderTarget, 2 * MIB, Shape::default(), at, 2);
        leave(key, old);
        let bytes = |k| objects().as_ref().and_then(|m| m.get(&k).map(|e| e.bytes));
        assert_eq!(bytes(key), Some(2 * MIB));
        entry_retagged(key, old, Kind::Scratch, at, 3);
        assert_eq!(objects().as_ref().unwrap()[&key].kind, Kind::RenderTarget);
        entry_retagged(key, new, Kind::Scratch, at, 3);
        assert_eq!(objects().as_ref().unwrap()[&key].kind, Kind::Scratch);
        assert_eq!(objects().as_ref().unwrap()[&key].used, 3);
        leave(key, new);
        assert_eq!(bytes(key), None);
    }

    #[test]
    fn uses_are_numbered_after_the_kinds_in_the_order_of_their_names() {
        assert_eq!(Use::TitleCopy as usize, KINDS);
        assert_eq!(Use::PageTile as usize, USES - 1);
        assert_eq!(use_name(Use::ShadowSingle as usize), "shadow-single");
        assert_eq!(use_name(Use::TexBack as usize), "tex-back");
        assert_eq!(use_name(Use::Imported as usize), "imported");
        assert_eq!(use_name(Use::PageTile as usize), "page-tile");
        assert_eq!(use_name(UNNAMED as usize), "unnamed");
        assert_eq!(use_name(Kind::BufferCopy as usize), "buffer-copy");
    }

    #[test]
    fn shared_bytes_are_split_by_origin_and_use_and_move_with_the_use() {
        let l = Ledger::new();
        l.add(Kind::Shared, 8 * MIB);
        l.shared_add(Origin::PcMapped, UNNAMED, 8 * MIB);
        l.add(Kind::Shared, 2 * MIB);
        l.shared_add(Origin::Upload, Use::ListUpload as u8, 2 * MIB);
        // Told what it is for: the bytes move from unnamed to that use.
        l.shared_sub(Origin::PcMapped, UNNAMED, 8 * MIB);
        l.shared_add(Origin::PcMapped, Kind::BufferCopy as u8, 8 * MIB);
        let by = l.shared_samples();
        assert_eq!(by[Origin::PcMapped as usize][UNNAMED as usize], (0, 0));
        assert_eq!(by[Origin::PcMapped as usize][Kind::BufferCopy as usize], (8 * MIB, 1));
        assert_eq!(by[Origin::Upload as usize][Use::ListUpload as usize], (2 * MIB, 1));
        // The split adds up to the shared row.
        let sum: u64 = by.iter().flatten().map(|&(live, _)| live).sum();
        assert_eq!(sum, l.samples()[Kind::Shared as usize].live);
        let out = lines(600, &l.samples(), &by, None, false);
        assert_eq!(out.len(), 2, "{out:?}");
        assert_eq!(out[1], "card ledger shared by origin/use, MB (count): pc-mapped/buffer-copy 8 (1), upload/list-upload 2 (1)");
    }

    #[test]
    fn a_held_shared_resource_leaves_under_the_use_it_has_then() {
        // (The process's ledger; this test alone uses this origin and these uses.)
        let before = LEDGER.shared_samples();
        let held = Held::new(Kind::Shared, 3 * MIB, Origin::Other, UNNAMED);
        held.set_use(Use::RtSpill as u8);
        let now = LEDGER.shared_samples();
        assert_eq!(now[Origin::Other as usize][Use::RtSpill as usize].0, before[Origin::Other as usize][Use::RtSpill as usize].0 + 3 * MIB);
        drop(held);
        assert_eq!(LEDGER.shared_samples()[Origin::Other as usize][Use::RtSpill as usize], before[Origin::Other as usize][Use::RtSpill as usize]);
        // A card kind has no use: telling one changes nothing.
        let card = Held::new(Kind::Window, MIB, Origin::Other, UNNAMED);
        card.set_use(Use::Fetch as u8);
        assert_eq!(LEDGER.shared_samples()[Origin::Other as usize][Use::Fetch as usize], before[Origin::Other as usize][Use::Fetch as usize]);
    }

    #[test]
    fn shared_lines_stay_under_400_characters_with_every_origin_and_use() {
        let l = Ledger::new();
        for o in [Origin::Upload, Origin::ReadBack, Origin::PcMapped, Origin::UploadBlock, Origin::PcBlock, Origin::Other] {
            for u in 0..USES {
                l.shared_add(o, u as u8, 99_999 * MIB);
            }
        }
        let out = lines(600, &l.samples(), &l.shared_samples(), None, false);
        assert_eq!(out.len(), 3, "{out:?}");
        for line in &out {
            assert!(line.len() < LINE, "{} characters: {line}", line.len());
        }
        assert!(out[2].contains(" more with "), "{}", out[2]);
    }

    #[cfg(windows)]
    #[test]
    fn the_heap_type_says_where_shared_memory_was_made() {
        use windows::Win32::Graphics::Direct3D12::*;
        let of = |kind: D3D12_HEAP_TYPE| D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        assert_eq!(object::origin_of(&of(D3D12_HEAP_TYPE_UPLOAD), false), Origin::Upload);
        assert_eq!(object::origin_of(&of(D3D12_HEAP_TYPE_UPLOAD), true), Origin::UploadBlock);
        assert_eq!(object::origin_of(&of(D3D12_HEAP_TYPE_READBACK), false), Origin::ReadBack);
        let l0 = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_CUSTOM, MemoryPoolPreference: D3D12_MEMORY_POOL_L0, ..Default::default() };
        assert_eq!(object::origin_of(&l0, false), Origin::PcMapped);
        assert_eq!(object::origin_of(&l0, true), Origin::PcBlock);
        // A caller's card kind on a heap of the PC is its first use.
        assert_eq!(object::first_use(Kind::Shared, Kind::OtherLocal), Kind::OtherLocal as u8);
        assert_eq!(object::first_use(Kind::Shared, Kind::Shared), UNNAMED);
        assert_eq!(object::first_use(Kind::BufferCopy, Kind::BufferCopy), UNNAMED);
    }

    #[test]
    fn nothing_counted_is_one_line() {
        let out = lines(600, &Ledger::new().samples(), &Ledger::new().shared_samples(), None, false);
        assert_eq!(out, ["card ledger, frame 600: tracked local-class allocations 0 MB; DXGI gave no figures; tracked shared-class allocations 0 MB (0); made 0 MB, freed 0 MB since the start"]);
    }
}
