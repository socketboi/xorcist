//! Gen9 metadata words from Gen9 reference tooling GPU Overview Figures 5–8.
//! The DevPC driver supplies the masked word updates for fast clear and
//! Raw Expanded. These updates describe metadata only. The caller must
//! complete any corresponding sample writes before publishing them.

use crate::texture::{self, Error, PipeConfig, Plane, Texture, TextureDesc};

const MAX_Z: u32 = 0x3fff;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mode {
    DepthOnly,
    Stencil,
    Vrs2,
    Vrs4,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ZRangePrecision {
    MinBase,
    MaxBase,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ZRange {
    pub base: u16,
    /// Encoded delta. Nonzero codes must be kept verbatim.
    pub delta: u8,
}

impl ZRange {
    /// Known quantized bounds in (minimum, maximum) order.
    pub fn bounds(self, precision: ZRangePrecision) -> [Option<u16>; 2] {
        if self.delta == 0 {
            return [Some(self.base); 2];
        }
        match precision {
            ZRangePrecision::MinBase => [Some(self.base), None],
            ZRangePrecision::MaxBase => [None, Some(self.base)],
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StencilAux {
    NoVrs { pretest1: u8, reserved: u8 },
    Vrs2 { pretest1: u8, x: u8, y: u8 },
    Vrs4 { x: u8, y: u8 },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Fields {
    DepthOnly { z_mask: u8, min: u16, max: u16 },
    Stencil { z_mask: u8, range: ZRange, s_mem: u8, pretest0: u8, aux: StencilAux },
}

impl Fields {
    pub fn decode(word: u32, mode: Mode) -> Self {
        let z_mask = (word & 15) as u8;
        let upper = (word >> 18) as u16;
        if mode == Mode::DepthOnly {
            return Self::DepthOnly { z_mask, min: ((word >> 4) & MAX_Z) as u16, max: upper };
        }
        let bits_6_7 = ((word >> 6) & 3) as u8;
        let bits_10_11 = ((word >> 10) & 3) as u8;
        let aux = match mode {
            Mode::DepthOnly | Mode::Stencil => StencilAux::NoVrs { pretest1: bits_6_7, reserved: bits_10_11 },
            Mode::Vrs2 => StencilAux::Vrs2 { pretest1: bits_6_7, x: bits_10_11 & 1, y: bits_10_11 >> 1 },
            Mode::Vrs4 => StencilAux::Vrs4 { x: bits_6_7, y: bits_10_11 },
        };
        Self::Stencil {
            z_mask, range: ZRange { base: upper, delta: ((word >> 12) & 63) as u8 },
            s_mem: ((word >> 8) & 3) as u8, pretest0: ((word >> 4) & 3) as u8, aux,
        }
    }

    pub fn encode(self) -> Option<u32> {
        match self {
            Self::DepthOnly { z_mask, min, max }
                if z_mask <= 15 && u32::from(min) <= MAX_Z && u32::from(max) <= MAX_Z =>
            {
                Some(u32::from(z_mask) | (u32::from(min) << 4) | (u32::from(max) << 18))
            }
            Self::Stencil { z_mask, range, s_mem, pretest0, aux }
                if z_mask <= 15 && u32::from(range.base) <= MAX_Z && range.delta <= 63
                    && s_mem <= 3 && pretest0 <= 3 =>
            {
                let (bits_6_7, bits_10_11) = match aux {
                    StencilAux::NoVrs { pretest1, reserved } => (pretest1, reserved),
                    StencilAux::Vrs2 { pretest1, x, y } if x <= 1 && y <= 1 => (pretest1, x | (y << 1)),
                    StencilAux::Vrs4 { x, y } => (x, y),
                    _ => return None,
                };
                if bits_6_7 > 3 || bits_10_11 > 3 {
                    return None;
                }
                Some(u32::from(z_mask) | (u32::from(pretest0) << 4) | (u32::from(bits_6_7) << 6)
                    | (u32::from(s_mem) << 8) | (u32::from(bits_10_11) << 10)
                    | (u32::from(range.delta) << 12) | (u32::from(range.base) << 18))
            }
            _ => None,
        }
    }
}

/// A metadata update to apply on one word after the operation's sample data
/// are ready. Bits outside `mask` are taken from the old word.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Update {
    pub value: u32,
    pub mask: u32,
}

impl Update {
    pub fn apply(self, old: u32) -> u32 {
        (old & !self.mask) | (self.value & self.mask)
    }

    fn mask(mode: Mode, depth: bool, stencil: bool) -> Option<u32> {
        let (depth_mask, stencil_mask) = match mode {
            Mode::DepthOnly if stencil => return None,
            Mode::DepthOnly => (u32::MAX, 0),
            Mode::Stencil => (0xfffff00f, 0x00000ff0),
            Mode::Vrs2 => (0xfffff00f, 0x000003f0),
            Mode::Vrs4 => (0xfffff00f, 0x00000330),
        };
        Some((if depth { depth_mask } else { 0 }) | (if stencil { stencil_mask } else { 0 }))
    }

    pub fn fast_clear(mode: Mode, depth: Option<f32>, stencil: bool) -> Option<Self> {
        let mask = Self::mask(mode, depth.is_some(), stencil)?;
        let depth = depth.unwrap_or(0.0);
        if !(0.0..=1.0).contains(&depth) {
            return None;
        }
        let quantized = (depth * MAX_Z as f32 + 0.5) as u32;
        let value = if mode == Mode::DepthOnly { (quantized << 18) | (quantized << 4) } else { quantized << 18 };
        Some(Self { value, mask })
    }

    /// HTile update used by the original Raw Expanded transition. This
    /// operation requires already materialized samples for selected planes.
    pub fn raw_expanded(mode: Mode, precision: ZRangePrecision, depth: bool, stencil: bool) -> Option<Self> {
        let mask = Self::mask(mode, depth, stencil)?;
        let value = match (mode, precision) {
            (Mode::DepthOnly, _) => 0xfffc000f,
            (_, ZRangePrecision::MinBase) => 0x0003f30f,
            (_, ZRangePrecision::MaxBase) => 0xfffff30f,
        };
        Some(Self { value, mask })
    }
}

/// A clear value comes from the resource's exact clear state. Fourteen bits
/// in HTile cannot recover an arbitrary float clear value.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClearValues {
    pub depth: Option<f32>,
    pub stencil: Option<u8>,
}

/// CPU reference for expanding one D32S8 tile from a known fast clear.
/// Each selected plane must still be in fast-clear encoding. Plan the
/// individual writes before modifying the allocation, then update HTile
/// after all selected samples. The caller owns the backing exclusively.
pub fn expand_d32s8_fast_clear_tile(
    desc: &TextureDesc, pipes: PipeConfig, mode: Mode, precision: ZRangePrecision,
    backing: &mut [u8], pixel: [u32; 3], clear: ClearValues,
) -> Result<(), Error> {
    if !matches!(desc.format, 19 | 20) || desc.mips != 1 || mode == Mode::DepthOnly
        || !matches!(desc.samples, 2 | 4 | 8)
    {
        return Err(Error::Unsupported);
    }
    if clear.depth.is_none() && clear.stencil.is_none() {
        return Err(Error::Invalid);
    }
    let texture = Texture::resource(desc, texture::ALLOW_DEPTH_STENCIL, pipes)?;
    if texture.size > backing.len() as u64 {
        return Err(Error::TooSmall);
    }
    let [x, y, slice] = pixel;
    let at = texture.htile.ok_or(Error::Unsupported)?.word_offset(x, y, slice).ok_or(Error::Invalid)? as usize;
    let prior = u32::from_le_bytes(backing[at..at + 4].try_into().map_err(|_| Error::TooSmall)?);
    let Fields::Stencil { s_mem, .. } = Fields::decode(prior, mode) else { return Err(Error::Unsupported) };
    if clear.stencil.is_some() && s_mem != 0 {
        return Err(Error::Unsupported);
    }
    if let Some(depth) = clear.depth {
        let expected = Update::fast_clear(mode, Some(depth), false).ok_or(Error::Invalid)?;
        if expected.apply(prior) != prior {
            return Err(Error::Unsupported);
        }
    }

    let offsets = |mut plane: Plane| -> Result<Vec<usize>, Error> {
        plane.layout.configure_xor(pipes);
        let (left, top) = (x & !7, y & !7);
        let mut offsets = Vec::with_capacity((64 * desc.samples) as usize);
        for row in top..(top + 8).min(desc.height) {
            for column in left..(left + 8).min(desc.width) {
                for sample in 0..desc.samples {
                    let offset = plane.offset + plane.layout.sample_offset(0, column, row, slice, sample)?;
                    if offset + u64::from(plane.layout.desc.element_bytes) > backing.len() as u64 {
                        return Err(Error::TooSmall);
                    }
                    offsets.push(offset as usize);
                }
            }
        }
        Ok(offsets)
    };
    let [depth_plane, stencil_plane]: [Plane; 2] = texture.planes.try_into().map_err(|_| Error::Unsupported)?;
    let depth_offsets = clear.depth.map(|_| offsets(depth_plane)).transpose()?;
    let stencil_offsets = clear.stencil.map(|_| offsets(stencil_plane)).transpose()?;
    let expanded = Update::raw_expanded(mode, precision, clear.depth.is_some(), clear.stencil.is_some())
        .ok_or(Error::Unsupported)?;
    if let Some((depth, offsets)) = clear.depth.zip(depth_offsets) {
        let bytes = depth.to_le_bytes();
        for offset in offsets {
            backing[offset..offset + 4].copy_from_slice(&bytes);
        }
    }
    if let Some((stencil, offsets)) = clear.stencil.zip(stencil_offsets) {
        for offset in offsets {
            backing[offset] = stencil;
        }
    }
    backing[at..at + 4].copy_from_slice(&expanded.apply(prior).to_le_bytes());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_round_trip_in_all_four_modes() {
        for mode in [Mode::DepthOnly, Mode::Stencil, Mode::Vrs2, Mode::Vrs4] {
            for bit in 0..32 {
                for word in [1 << bit, !(1 << bit)] {
                    assert_eq!(Fields::decode(word, mode).encode(), Some(word));
                }
            }
        }
        assert_eq!(Fields::decode(0xbffc_0bdb, Mode::Vrs4), Fields::Stencil {
            z_mask: 11, range: ZRange { base: 0x2fff, delta: 0 }, s_mem: 3, pretest0: 1,
            aux: StencilAux::Vrs4 { x: 3, y: 2 },
        });
        assert_eq!(Fields::DepthOnly { z_mask: 16, min: 0, max: 0 }.encode(), None);
        assert_eq!(Fields::Stencil {
            z_mask: 15, range: ZRange { base: 0, delta: 0 }, s_mem: 3, pretest0: 0,
            aux: StencilAux::Vrs2 { pretest1: 0, x: 2, y: 0 },
        }.encode(), None);
    }

    #[test]
    fn raw_updates_match_devpc_without_overwriting_vrs() {
        for (mode, depth_mask, stencil_mask) in [
            (Mode::Stencil, 0xfffff00f, 0x00000ff0),
            (Mode::Vrs2, 0xfffff00f, 0x000003f0),
            (Mode::Vrs4, 0xfffff00f, 0x00000330),
        ] {
            let old = 0x9876_5fed;
            let clear = Update::fast_clear(mode, Some(0.75), false).unwrap();
            assert_eq!(clear, Update { value: 0xbffc0000, mask: depth_mask });
            let stencil = Update::fast_clear(mode, None, true).unwrap();
            assert_eq!(stencil.mask, stencil_mask);
            let after = stencil.apply(clear.apply(old));
            let expanded = Update::raw_expanded(mode, ZRangePrecision::MaxBase, true, true).unwrap();
            assert_eq!(expanded, Update { value: 0xfffff30f, mask: depth_mask | stencil_mask });
            let word = expanded.apply(after);
            assert_eq!(word & !expanded.mask, old & !expanded.mask);
            assert!(matches!(Fields::decode(word, mode), Fields::Stencil { z_mask: 15, s_mem: 3, .. }));
        }
        let depth_only = Update::raw_expanded(Mode::DepthOnly, ZRangePrecision::MinBase, true, false).unwrap();
        assert_eq!(depth_only, Update { value: 0xfffc000f, mask: u32::MAX });
        let depth_stencil = Update::raw_expanded(Mode::Vrs4, ZRangePrecision::MinBase, true, true).unwrap();
        assert_eq!(depth_stencil.value, 0x0003f30f);
        for (depth, value) in [(0.0, 0), (1.0, 0xfffc0000), (0.75, 0xbffc0000), (1.0 / 32768.0, 0)] {
            let clear = Update::fast_clear(Mode::Vrs4, Some(depth), true).unwrap();
            assert_eq!(clear, Update { value, mask: 0xfffff33f });
        }
        assert!(Update::fast_clear(Mode::Vrs4, Some(f32::NAN), false).is_none());
        assert!(Update::fast_clear(Mode::Vrs4, Some(1.001), false).is_none());
        assert!(Update::fast_clear(Mode::DepthOnly, None, true).is_none());
    }

    #[test]
    fn nonzero_delta_does_not_invent_the_other_bound() {
        for delta in [1, 63] {
            let range = ZRange { base: 8192, delta };
            assert_eq!(range.bounds(ZRangePrecision::MinBase), [Some(8192), None]);
            assert_eq!(range.bounds(ZRangePrecision::MaxBase), [None, Some(8192)]);
        }
        let equal = ZRange { base: 8192, delta: 0 };
        assert_eq!(equal.bounds(ZRangePrecision::MinBase), [Some(8192); 2]);
    }

    #[test]
    fn fast_clear_expansion_preserves_padding_other_tiles_and_unselected_planes() {
        const DEPTH: f32 = 0.75001;
        const STENCIL: u8 = 0xa5;
        for pipes in [PipeConfig::Pipes8Packers4, PipeConfig::Pipes32Packers8] {
            for samples in [2, 4, 8] {
                let desc = TextureDesc {
                    dimension: texture::Dimension::Tex2d, width: 15, height: 13, depth_or_array: 2,
                    mips: 1, format: 20, samples, swizzle: texture::Swizzle::SW_64KB_Z_X,
                };
                let mut texture = Texture::resource(&desc, texture::ALLOW_DEPTH_STENCIL, pipes).unwrap();
                let addr = texture.htile.unwrap().word_offset(14, 12, 1).unwrap() as usize;
                let mode = Mode::Vrs4;
                let prior = Update::fast_clear(mode, Some(DEPTH), true).unwrap().apply(0xcafe_abcd);
                let mut image = vec![0x6d; texture.size as usize];
                image[addr..addr + 4].copy_from_slice(&prior.to_le_bytes());
                let mut expected = image.clone();
                let precision = ZRangePrecision::MaxBase;
                let depth = &mut texture.planes[0];
                depth.layout.configure_xor(pipes);
                for y in 8..13 {
                    for x in 8..15 {
                        for sample in 0..samples {
                            let at = (depth.offset + depth.layout.sample_offset(0, x, y, 1, sample).unwrap()) as usize;
                            expected[at..at + 4].copy_from_slice(&DEPTH.to_le_bytes());
                        }
                    }
                }
                // Depth expansion must preserve the fast-cleared stencil and VRS fields.
                let depth_word = 0xffff_f00f | (prior & 0x0000_0ff0);
                expected[addr..addr + 4].copy_from_slice(&depth_word.to_le_bytes());
                let depth_only = ClearValues { depth: Some(DEPTH), stencil: None };
                assert_eq!(expand_d32s8_fast_clear_tile(&desc, pipes, mode, precision, &mut image, [14, 12, 1], depth_only), Ok(()));
                assert_eq!(image, expected);
                // Expanded depth is a different state. Refuse to overwrite any sample.
                assert_eq!(expand_d32s8_fast_clear_tile(&desc, pipes, mode, precision, &mut image, [14, 12, 1], depth_only), Err(Error::Unsupported));
                assert_eq!(image, expected);

                let stencil = &mut texture.planes[1];
                stencil.layout.configure_xor(pipes);
                for y in 8..13 {
                    for x in 8..15 {
                        for sample in 0..samples {
                            let at = (stencil.offset + stencil.layout.sample_offset(0, x, y, 1, sample).unwrap()) as usize;
                            expected[at] = STENCIL;
                        }
                    }
                }
                let word = (depth_word & !0x330) | 0x300;
                expected[addr..addr + 4].copy_from_slice(&word.to_le_bytes());
                let stencil_only = ClearValues { depth: None, stencil: Some(STENCIL) };
                assert_eq!(expand_d32s8_fast_clear_tile(&desc, pipes, mode, precision, &mut image, [8, 8, 1], stencil_only), Ok(()));
                assert_eq!(image, expected);
            }
        }
    }
}
