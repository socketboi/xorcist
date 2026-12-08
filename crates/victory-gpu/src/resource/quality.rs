//! `VICTORY_TEXTURE_QUALITY` = `full` (the default: unchanged) | `high` |
//! `medium`: host copies of large textures the title fills are made without
//! their top level(s), for the whole run, to take less of the card.
//!
//! - `high`: a texture whose top level is 2048 or more on a side loses that
//!   level.
//! - `medium`: one of 1024 or more loses its top level; one of 4096 or more
//!   its top two.
//! - `half`: every one of 256 or more loses its top level (half the
//!   resolution on each side).
//!
//! The sizes are of the level the copy would otherwise begin at: the title
//! streams levels through its views, and a copy already begins at the first
//! level its views show (held levels, `super::hosted_with`); the setting
//! drops one or two more after that one, where a smaller level exists.
//!
//! The cut is the level-offset mechanism the copies made from their small
//! levels use (`super::make_small`, `HostTexture::base`): the copy begins at
//! a later title level, views are remapped onto it
//! (`crate::descriptor::host` `from_base`: first level, level count and
//! min-LOD clamp shifted), uploads and copies into it map title levels to
//! its own (`super::host_target`). Unlike those copies, a cut one is never
//! marked small, never waits to grow, and is not replaced by one with the
//! levels a view asks for: `super::want_level`, `super::make_small` and
//! `super::grow_small_ranked` weigh the levels it has against [`target`] of
//! the level its views ask for, not against that level.
//!
//! Which textures: those whose copy can begin at a later level the host can
//! have as level 0 (`super::base_level`: a single 2D texture, of one plane,
//! one sample, several levels, no XOR layout, whole blocks), placed by the
//! title in its memory and filled by it (no target, depth or unordered
//! access; no clear value), one the texture pool takes (`super::parkable`,
//! the pool on), with held levels on (`super::held_only`), not an alias of a
//! target, and not one the host GPU wrote. Textures of one level (most
//! interface art and fonts), render targets, video planes and
//! levels-on-demand textures are left whole. Arrays and cubes too: the
//! held-levels reading of title memory (`super::read_from`) and its uploads
//! handle one slice only, and a cube's view is not remapped (`from_base`
//! knows 2D and 2D-array views): a cut there would show other texels.
//!
//! Screen art (loading-screen illustrations, menu, HUD and map images) is
//! kept whole whatever the setting ([`screen_art`]): a side that is not a
//! power of two, or uncompressed 8-bit colour.
//!
//! Whether a texture is cut is decided at its first copy and kept for the
//! run ([`super::Hosted::cut`]); every copy of it (a view asking for more
//! levels, park moves, residency) is made cut, the first one included.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{Resource, ResourceDesc, This, base_level, footprint, held_only, parkable};

/// The setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Quality {
    Full,
    High,
    Medium,
    Half,
    /// Every texture of 64 or more at half size, of 512 or more at a quarter.
    Low,
}

impl Quality {
    /// The setting from the variable's value: `high`, `medium`; anything
    /// else (unset, empty, `full`, unknown) is full.
    pub(crate) fn parse(value: Option<&str>) -> Quality {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("high") => Quality::High,
            Some("medium") => Quality::Medium,
            Some("half") => Quality::Half,
            Some("low") => Quality::Low,
            _ => Quality::Full,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Quality::Full => "full",
            Quality::High => "high",
            Quality::Medium => "medium",
            Quality::Half => "half",
            Quality::Low => "low",
        }
    }

    /// How many top levels a texture whose top level is `width` x `height`
    /// loses, by its longer side.
    pub(crate) fn dropped(self, width: u64, height: u32) -> u32 {
        let side = width.max(u64::from(height));
        match self {
            Quality::Full => 0,
            Quality::High => u32::from(side >= 2048),
            Quality::Medium if side >= 4096 => 2,
            Quality::Medium => u32::from(side >= 1024),
            Quality::Half => u32::from(side >= 256),
            Quality::Low if side >= 512 => 2,
            Quality::Low => u32::from(side >= 64),
        }
    }
}

/// The run's setting (read once).
pub(crate) fn mode() -> Quality {
    static MODE: std::sync::OnceLock<Quality> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let q = Quality::parse(std::env::var("VICTORY_TEXTURE_QUALITY").ok().as_deref());
        if q != Quality::Full {
            tracing::info!(
                quality = q.name(),
                "texture quality: large textures' host copies are made without their top level(s) (VICTORY_TEXTURE_QUALITY)"
            );
        }
        q
    })
}

/// The level a host copy of a texture described by `desc` begins at with
/// quality `q`, where without the setting it would begin at `from` (the
/// first level its views show, `super::hosted_with`): `from` if it loses no
/// level. The thresholds are of the level `from` (the copy's own top level,
/// not the resource's: the title streams levels through its views), and
/// the copy begins at a level the host can have as level 0 ([`base_level`];
/// at least one level is always left).
pub(super) fn target_of(desc: &ResourceDesc, q: Quality, from: u32) -> u32 {
    why_not_desc(desc, q, from).unwrap_or(from)
}

/// [`target_of`], with why not: the level to begin at (later than `from`),
/// or the reason it stays at `from`.
pub(super) fn why_not_desc(desc: &ResourceDesc, q: Quality, from: u32) -> Result<u32, Why> {
    const TEXTURE_2D: u32 = 3;
    if q == Quality::Full {
        return Err(Why::Other);
    }
    if desc.dimension != TEXTURE_2D || desc.depth_or_array_size != 1 {
        return Err(Why::ArrayCube3d);
    }
    if desc.sample_count > 1 {
        return Err(Why::ClearOrSamples);
    }
    let levels = u32::from(desc.mip_levels);
    if levels <= 1 {
        return Err(Why::OneLevel);
    }
    let Some(t) = super::texture_layout(desc) else {
        return Err(Why::Other);
    };
    if t.planes.len() != 1 {
        return Err(Why::Other);
    }
    if t.planes[0].layout.desc.swizzle.xor() {
        return Err(Why::Xor);
    }
    let dropped = q.dropped((desc.width >> from.min(63)).max(1), (desc.height >> from.min(31)).max(1));
    if dropped == 0 {
        return Err(Why::UnderThreshold);
    }
    let want = from.saturating_add(dropped);
    if want >= levels {
        return Err(Why::OneLevel);
    }
    let cut = base_level(desc, want);
    if cut <= from {
        return Err(Why::CannotBeginLower);
    }
    // (Asked last: counted only for a texture the setting would cut.)
    screen_art(desc)?;
    Ok(cut)
}

/// Whether a texture described by `desc` looks like screen art (loading
/// screen illustrations, menu, HUD and map images) rather than world art,
/// kept whole whatever the setting:
/// - a side of its top level that is not a power of two (art made for the
///   screen: 1920x1080, 3840x2160, 2048x1152). World textures are powers of
///   two on both sides (their levels halve down to 1x1);
/// - uncompressed 8-bit colour (RGBA8/BGRA8 and their sRGB, typeless and
///   integer forms): interface art is kept uncompressed (block compression
///   smears its edges and text), world colour is block-compressed.
///
/// Both err on the side of full resolution: a world texture that matches
/// is merely not made smaller.
pub(super) fn screen_art(desc: &ResourceDesc) -> Result<(), Why> {
    if !desc.width.is_power_of_two() || !desc.height.is_power_of_two() {
        return Err(Why::ScreenArtSize);
    }
    if uncompressed_colour(super::pc_format(desc.format)) {
        return Err(Why::ScreenArtFormat);
    }
    Ok(())
}

/// DXGI's 8-bit four-channel colour formats: R8G8B8A8 (typeless, UNORM,
/// UNORM_SRGB, UINT, SNORM, SINT), B8G8R8A8 and B8G8R8X8 (UNORM, typeless,
/// UNORM_SRGB).
fn uncompressed_colour(format: u32) -> bool {
    matches!(format, 27..=32 | 87 | 88 | 90..=93)
}

/// Why a host copy of a texture the title fills was not made smaller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// Made smaller.
    Reduced = 0,
    /// The level it begins at is under the setting's size.
    UnderThreshold = 1,
    /// An array, a cube or a 3D texture.
    ArrayCube3d = 2,
    /// One level, or no smaller level after the one it begins at.
    OneLevel = 3,
    /// An XOR layout.
    Xor = 4,
    /// A clear value or several samples.
    ClearOrSamples = 5,
    /// Levels on demand (`crate::tiles`).
    LevelsOnDemand = 6,
    /// Not placed by the title, or the texture pool off.
    NotPoolPlaceable = 7,
    /// An alias of a target, or one the host GPU wrote.
    AliasOrWritten = 8,
    /// Its levels from the next one on cannot be the host's level 0 (they
    /// share the layout's tail with the larger ones, or are not whole
    /// blocks).
    CannotBeginLower = 9,
    /// Held levels off, or anything else.
    Other = 10,
    /// Kept whole as screen art ([`screen_art`]): a side not a power of two.
    ScreenArtSize = 11,
    /// Kept whole as screen art: uncompressed 8-bit colour.
    ScreenArtFormat = 12,
}

const WHYS: usize = 13;

/// The decision kept in [`super::Hosted::cut`]: not taken yet (0), the
/// texture is cut, it is not.
const CUT: u32 = 1;
const NOT_CUT: u32 = 2;

/// Whether texture `r` is of the kind the cut is for, by what is known
/// without the alias table: placed by the title, one the texture pool
/// takes, held levels on, no levels on demand; else why not.
fn kind_why(r: &Resource) -> Result<(), Why> {
    if !held_only() {
        return Err(Why::Other);
    }
    if crate::tiles::wanted() {
        return Err(Why::LevelsOnDemand);
    }
    if !r.host.placed.load(Relaxed) || !crate::pool::on() {
        return Err(Why::NotPoolPlaceable);
    }
    if r.host.clear.is_some() {
        return Err(Why::ClearOrSamples);
    }
    if !parkable(&r.desc, false, false) {
        return Err(Why::NotPoolPlaceable);
    }
    Ok(())
}

/// Whether texture `r` takes the setting's cut: as decided at its first
/// copy, else by what is known now (the alias table aside).
fn eligible(r: &Resource) -> bool {
    match r.host.cut.load(Relaxed) {
        CUT => true,
        NOT_CUT => false,
        _ => {
            mode() != Quality::Full && kind_why(r).is_ok() && !crate::texture::host_wrote(std::ptr::from_ref(r) as usize)
        }
    }
}

/// The level texture `this`'s host copy begins at for the setting where it
/// would begin at `from` without it, or why it stays at `from`. Called where
/// a copy is made (`super::hosted_with`, under the copy's lock); `aliased`:
/// it is an alias of a target. Whether the texture is cut at all is decided
/// at its first copy and kept for the run.
pub(super) fn cut(this: This, r: &Resource, from: u32, aliased: bool) -> Result<u32, Why> {
    let q = mode();
    if q == Quality::Full {
        return Err(Why::Other);
    }
    if r.host.cut.load(Relaxed) == NOT_CUT {
        // (Asked again for the reason alone.)
        kind_why(r)?;
        why_not_desc(&r.desc, q, from)?;
        return Err(Why::AliasOrWritten);
    }
    if r.host.cut.load(Relaxed) != CUT {
        let decided = kind_why(r).and_then(|()| {
            if aliased || crate::texture::host_wrote(this as usize) { Err(Why::AliasOrWritten) } else { Ok(()) }
        });
        r.host.cut.store(if decided.is_ok() { CUT } else { NOT_CUT }, Relaxed);
        decided?;
    }
    why_not_desc(&r.desc, q, from)
}

/// The level a copy of `r` that would begin at `from` begins at for the
/// setting (`from` if it is not cut).
pub(super) fn target(r: &Resource, from: u32) -> u32 {
    if mode() == Quality::Full || !eligible(r) {
        return from;
    }
    target_of(&r.desc, mode(), from)
}

/// The console-layout bytes of a copy of `r` with its levels from 0 on, as
/// the setting keeps them.
pub(super) fn whole_bytes(r: &Resource) -> Option<u64> {
    let cut = target(r, 0);
    footprint(&if cut == 0 { r.desc } else { r.desc.levels_from(cut) }).map(|f| f.size)
}

/// `len` bytes of texture `this` (as the texture pass weighs it), scaled to
/// what of them the setting keeps (by its levels from 0: about the same
/// share from any level).
pub(crate) fn scaled_len(this: This, len: u64) -> u64 {
    if this.is_null() || mode() == Quality::Full {
        return len;
    }
    let r = super::resource(this);
    let cut = target(r, 0);
    if cut == 0 {
        return len;
    }
    match (footprint(&r.desc), footprint(&r.desc.levels_from(cut))) {
        (Some(whole), Some(kept)) if whole.size > 0 => scale(len, kept.size, whole.size),
        _ => len,
    }
}

/// `len` x `kept` / `whole`, at least 1 for a nonzero `len`.
fn scale(len: u64, kept: u64, whole: u64) -> u64 {
    if len == 0 {
        return 0;
    }
    ((u128::from(len) * u128::from(kept.min(whole)) / u128::from(whole.max(1))) as u64).max(1)
}

/// What a copy beginning at `cut` saves against one beginning at `from`
/// (what it would have begun at without the setting), in console-layout
/// bytes.
pub(super) fn saved(desc: &ResourceDesc, from: u32, cut: u32) -> u64 {
    if cut <= from {
        return 0;
    }
    let size = |base: u32| footprint(&if base == 0 { *desc } else { desc.levels_from(base) }).map_or(0, |f| f.size);
    size(from).saturating_sub(size(cut))
}

/// Host copies alive made without their top level(s), and the bytes they
/// save; since the start: such copies made, and their bytes saved; of them,
/// those whose views began past the resource's level 0.
pub(crate) static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Since the start, host copies of textures the title fills made with the
/// setting not full, by [`Why`]: copies, and their bytes on the card.
static CENSUS: [[AtomicU64; 2]; WHYS] = [const { [const { AtomicU64::new(0) }; 2] }; WHYS];

/// A copy of a texture the title fills was made, `bytes` on the card, for
/// `why`.
pub(super) fn census(why: Why, bytes: u64) {
    CENSUS[why as usize][0].fetch_add(1, Relaxed);
    CENSUS[why as usize][1].fetch_add(bytes, Relaxed);
}

/// A cut copy saving `bytes` is made; `from_views`: without the setting it
/// would have begun past level 0 for its views.
pub(super) fn made(bytes: u64, from_views: bool) {
    COUNTS[0].fetch_add(1, Relaxed);
    COUNTS[1].fetch_add(bytes, Relaxed);
    COUNTS[2].fetch_add(1, Relaxed);
    COUNTS[3].fetch_add(bytes, Relaxed);
    COUNTS[4].fetch_add(u64::from(from_views), Relaxed);
}

/// A cut copy kept alive under another texture object (a move): counted
/// alive again, not as made.
pub(super) fn alive(bytes: u64) {
    COUNTS[0].fetch_add(1, Relaxed);
    COUNTS[1].fetch_add(bytes, Relaxed);
}

/// A cut copy saving `bytes` is gone.
pub(super) fn gone(bytes: u64) {
    COUNTS[0].fetch_sub(1, Relaxed);
    COUNTS[1].fetch_sub(bytes, Relaxed);
}

/// Frames between two lines.
const EVERY: u64 = 600;

/// The line every [`EVERY`] frames with the setting not full (texture
/// passes call it).
pub(crate) fn report(frame: u64) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let q = mode();
    if q == Quality::Full {
        return;
    }
    let last = LAST.load(Relaxed);
    if frame < last.saturating_add(EVERY) || LAST.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    let [alive, saved, made, made_saved, from_views] = COUNTS.each_ref().map(|n| n.load(Relaxed));
    let c = CENSUS.each_ref().map(|w| (w[0].load(Relaxed), w[1].load(Relaxed) >> 20));
    tracing::info!(
        "texture quality {} (VICTORY_TEXTURE_QUALITY), frame {frame}: textures reduced now {alive}, {} MB saved versus full; \
         since the start {made} reduced copies made ({from_views} of them begun past level 0 by their views), {} MB saved at \
         their making; copies made since the start (copies, MB on the card): reduced {:?}; not reduced: the level it begins \
         at under the size {:?}, array/cube/3D {:?}, one level or no smaller one {:?}, XOR layout {:?}, clear value or \
         samples {:?}, levels on demand {:?}, not placed or no pool {:?}, alias or host-written {:?}, cannot begin a level \
         lower (layout tail, blocks) {:?}, other {:?}; kept whole as screen art: a side not a power of two {:?},          uncompressed 8-bit colour {:?}",
        q.name(),
        saved >> 20,
        made_saved >> 20,
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6],
        c[7],
        c[8],
        c[9],
        c[10],
        c[11],
        c[12],
    );
}

#[cfg(test)]
mod tests {
    use super::super::tests::texture;
    use super::*;

    /// The cut of a copy of all the levels.
    fn cut_of(desc: &ResourceDesc, q: Quality) -> u32 {
        target_of(desc, q, 0)
    }

    const BC7: u32 = 98;
    const RGBA8: u32 = 28;
    const BC1: u32 = 71;

    #[test]
    fn the_setting_is_read_from_its_value() {
        assert_eq!(Quality::parse(None), Quality::Full);
        assert_eq!(Quality::parse(Some("")), Quality::Full);
        assert_eq!(Quality::parse(Some("full")), Quality::Full);
        assert_eq!(Quality::parse(Some("low")), Quality::Low);
        assert_eq!(Quality::parse(Some("lowest")), Quality::Full);
        assert_eq!(Quality::parse(Some(" HIGH ")), Quality::High);
        assert_eq!(Quality::parse(Some("medium")), Quality::Medium);
        assert_eq!(Quality::parse(Some("Half")), Quality::Half);
    }

    #[test]
    fn levels_dropped_by_the_longer_side() {
        use Quality::*;
        for (w, h, full, high, medium) in [
            (512u64, 512u32, 0, 0, 0),
            (1023, 1023, 0, 0, 0),
            (1024, 1024, 0, 0, 1),
            (1024, 256, 0, 0, 1),
            (256, 1024, 0, 0, 1),
            (2047, 2047, 0, 0, 1),
            (2048, 2048, 0, 1, 1),
            (2048, 64, 0, 1, 1),
            (4095, 4095, 0, 1, 1),
            (4096, 4096, 0, 1, 2),
            (8192, 8192, 0, 1, 2),
        ] {
            assert_eq!((Full.dropped(w, h), High.dropped(w, h), Medium.dropped(w, h)), (full, high, medium), "{w}x{h}");
        }
        for (w, h, half) in [(128u64, 128u32, 0), (255, 255, 0), (256, 256, 1), (256, 16, 1), (16, 256, 1), (8192, 8192, 1)] {
            assert_eq!(Half.dropped(w, h), half, "{w}x{h}");
        }
    }

    #[test]
    fn a_cut_begins_where_the_host_can_begin() {
        // 2048x2048 BC7, 12 levels: high and medium both drop one.
        let desc = texture(2048, 2048, BC7, 12);
        assert_eq!(cut_of(&desc, Quality::Full), 0);
        assert_eq!(cut_of(&desc, Quality::High), 1);
        assert_eq!(cut_of(&desc, Quality::Medium), 1);
        // 4096x4096: medium two levels, high one.
        let big = texture(4096, 4096, BC7, 13);
        assert_eq!(cut_of(&big, Quality::High), 1);
        assert_eq!(cut_of(&big, Quality::Medium), 2);
        assert_eq!(cut_of(&big, Quality::Medium), base_level(&big, 2));
        // 1024 only under medium.
        let mid = texture(1024, 1024, BC1, 11);
        assert_eq!(cut_of(&mid, Quality::High), 0);
        assert_eq!(cut_of(&mid, Quality::Medium), 1);
        // Too small for any but half.
        assert_eq!(cut_of(&texture(512, 512, BC7, 10), Quality::Medium), 0);
        assert_eq!(cut_of(&texture(512, 512, BC7, 10), Quality::Half), 1);
        assert_eq!(cut_of(&texture(256, 256, BC1, 9), Quality::Half), 1);
        assert_eq!(cut_of(&texture(128, 128, BC1, 8), Quality::Half), 0);
        // Half: one level whatever the size.
        assert_eq!(cut_of(&big, Quality::Half), 1);
    }

    #[test]
    fn the_cut_follows_the_level_the_views_begin_at() {
        // 4096 BC7 viewed from level 2 (1024): half and medium drop one
        // more, high none (1024 is under 2048).
        let desc = texture(4096, 4096, BC7, 13);
        assert_eq!(target_of(&desc, Quality::Half, 2), 3);
        assert_eq!(target_of(&desc, Quality::Medium, 2), 3);
        assert_eq!(target_of(&desc, Quality::High, 2), 2);
        assert_eq!(why_not_desc(&desc, Quality::High, 2), Err(Why::UnderThreshold));
        assert_eq!(target_of(&desc, Quality::Full, 2), 2);
        // Viewed from 512 (level 3): half still halves it.
        assert_eq!(target_of(&desc, Quality::Half, 3), 4);
        // Viewed from 128 (level 5): under half's 256.
        assert_eq!(why_not_desc(&desc, Quality::Half, 5), Err(Why::UnderThreshold));
        // The last level: nothing smaller.
        let small = texture(256, 256, BC1, 2);
        assert_eq!(target_of(&small, Quality::Half, 0), 1);
        assert_eq!(why_not_desc(&small, Quality::Half, 1), Err(Why::UnderThreshold));
        let two = texture(512, 512, BC1, 2);
        assert_eq!(why_not_desc(&two, Quality::Half, 1), Err(Why::OneLevel));
        // Always a level the host can begin at, and later than the views'.
        for from in 0..12 {
            let cut = target_of(&desc, Quality::Half, from);
            assert!(cut >= from && cut < 13, "{from} -> {cut}");
            assert_eq!(cut, base_level(&desc, cut).max(from), "{from} -> {cut}");
        }
    }

    #[test]
    fn reasons_by_shape() {
        let array = ResourceDesc { depth_or_array_size: 6, ..texture(2048, 2048, BC7, 12) };
        assert_eq!(why_not_desc(&array, Quality::Half, 0), Err(Why::ArrayCube3d));
        assert_eq!(why_not_desc(&texture(2048, 2048, BC7, 1), Quality::Half, 0), Err(Why::OneLevel));
        let msaa = ResourceDesc { sample_count: 4, ..texture(2048, 2048, RGBA8, 12) };
        assert_eq!(why_not_desc(&msaa, Quality::Half, 0), Err(Why::ClearOrSamples));
        let xor = ResourceDesc { layout: 0x11b, ..texture(2048, 2048, RGBA8, 12) };
        assert_eq!(why_not_desc(&xor, Quality::Half, 0), Err(Why::Xor));
        assert_eq!(why_not_desc(&texture(2048, 2048, BC7, 12), Quality::Half, 0), Ok(1));
    }

    #[test]
    fn screen_art_is_kept_whole() {
        const BGRA8_SRGB: u32 = 91;
        // 16:9 loading art, block-compressed with levels: kept whole in
        // every mode, at every level its views begin at.
        for (w, h) in [(1920u64, 1080u32), (3840, 2160), (2048, 1152), (2560, 1440), (1280, 720)] {
            let art = texture(w, h, BC7, 8);
            for q in [Quality::High, Quality::Medium, Quality::Low, Quality::Half] {
                for from in 0..3 {
                    let why = why_not_desc(&art, q, from);
                    assert!(why.is_err(), "{w}x{h} {q:?} from {from}: {why:?}");
                    assert_ne!(why, Ok(from + 1));
                }
            }
            assert_eq!(why_not_desc(&art, Quality::Half, 0), Err(Why::ScreenArtSize), "{w}x{h}");
        }
        // Uncompressed 8-bit colour with levels (menu, HUD, map images).
        for format in [RGBA8, 29, 87, BGRA8_SRGB] {
            assert_eq!(why_not_desc(&texture(2048, 2048, format, 12), Quality::Half, 0), Err(Why::ScreenArtFormat));
        }
        // World art: square or 2:1 powers of two, block-compressed: cut.
        for (w, h) in [(2048u64, 2048u32), (2048, 1024), (512, 4096), (256, 256)] {
            assert!(why_not_desc(&texture(w, h, BC7, 10), Quality::Half, 0).is_ok(), "{w}x{h}");
        }
        assert!(why_not_desc(&texture(2048, 2048, 71, 12), Quality::Half, 0).is_ok(), "BC1");
        // Screen art the setting would not cut anyway is counted under
        // that reason, not as screen art.
        assert_eq!(why_not_desc(&texture(1920, 1080, BC7, 1), Quality::Half, 0), Err(Why::OneLevel));
    }

    #[test]
    fn textures_left_whole() {
        // One level (interface art, fonts): nothing to drop to.
        assert_eq!(cut_of(&texture(4096, 4096, BC7, 1), Quality::Medium), 0);
        assert_eq!(cut_of(&texture(4096, 4096, BC7, 1), Quality::Half), 0);
        // Two levels at 4096: medium would drop both; left whole.
        assert_eq!(cut_of(&texture(4096, 4096, BC7, 2), Quality::Medium), 0);
        // An array, a cube: never cut.
        let array = ResourceDesc { depth_or_array_size: 6, ..texture(2048, 2048, BC7, 12) };
        assert_eq!(cut_of(&array, Quality::Medium), 0);
        // A render target, depth or unordered access texture: never cut.
        for flags in [1, 2, 4] {
            let target = ResourceDesc { flags, ..texture(2048, 2048, RGBA8, 12) };
            assert_eq!(cut_of(&target, Quality::High), 0, "flags {flags}");
        }
        // Several samples.
        let msaa = ResourceDesc { sample_count: 4, ..texture(2048, 2048, RGBA8, 12) };
        assert_eq!(cut_of(&msaa, Quality::High), 0);
        // A 3D texture.
        let volume = ResourceDesc { dimension: 4, ..texture(2048, 2048, RGBA8, 12) };
        assert_eq!(cut_of(&volume, Quality::High), 0);
    }

    #[test]
    fn the_cut_copy_is_the_smaller_levels() {
        let desc = texture(4096, 4096, BC7, 13);
        let cut = desc.levels_from(cut_of(&desc, Quality::Medium));
        assert_eq!((cut.width, cut.height, cut.mip_levels), (1024, 1024, 11));
        let whole = footprint(&desc).unwrap().size;
        let kept = footprint(&cut).unwrap().size;
        // Two levels of four: about a sixteenth is left.
        assert!(kept * 14 < whole && kept * 18 > whole, "{kept} of {whole}");
        assert_eq!(saved(&desc, 0, 2), whole - kept);
        assert_eq!(saved(&desc, 2, 2), 0);
        assert_eq!(saved(&desc, 3, 2), 0, "a copy begun later saves nothing more");
        // Against a copy begun at 1 by its views, only the second level.
        assert_eq!(saved(&desc, 1, 2), footprint(&desc.levels_from(1)).unwrap().size - kept);
    }

    #[test]
    fn lengths_scale_by_what_is_kept() {
        assert_eq!(scale(0, 1, 4), 0);
        assert_eq!(scale(400, 100, 400), 100);
        assert_eq!(scale(1, 1, 1000), 1);
        assert_eq!(scale(400, 800, 400), 400, "never more than whole");
    }
}
