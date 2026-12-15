//! Instrument an existing pixel shader up to a selected texture read. The
//! result is for a terminal diagnostic replay with colour writes disabled.
//! It has no valid colour output for a lane that reaches the replaced read.

use super::HostShader;
use crate::{Container, FourCC, HwStage, ResourceType, RootType, ShaderError, UsedResource};
use std::cell::Cell;

/// Root UAV register in the translator's root descriptor space. Supply a
/// zeroed buffer of [`PixelTextureProbe::readback_bytes`] bytes. In its first
/// two DWORDs the shader counts the observed and replaced loads. The next
/// eight DWORDs hold the OR of the observed CBV words and the next eight their
/// AND (initialize the AND words to all ones). Records start at byte 80 and
/// each contains the exact Float32 bits of the two channels, in mask order.
pub const SLOT_PIXEL_PROBE: u8 = 249;

#[derive(Clone, Copy)]
pub struct PixelTextureProbe {
    /// Byte offset of an `image_load` with two enabled channels.
    pub observed_load: usize,
    /// Byte offset of a separate `image_load` the replay cannot dereference.
    pub blocked_load: usize,
    /// Root table binding consumed at the replaced load.
    pub blocked_root: u8,
    /// Offset in that table, in DWORDs.
    pub blocked_table_offset: u32,
    /// Byte offset of the original eight-DWORD scalar constant buffer load.
    pub constants_load: usize,
    /// Number of two-DWORD records after the header. The total load counts
    /// remain valid if their records overflow; in that case the samples are
    /// incomplete.
    pub record_capacity: u32,
}

impl PixelTextureProbe {
    pub const DATA_OFFSET: u32 = 80;

    pub fn readback_bytes(self) -> u64 {
        u64::from(Self::DATA_OFFSET) + 8 * u64::from(self.record_capacity)
    }

    pub(super) fn blocked_binding(self, resource: &UsedResource) -> bool {
        resource.kind == ResourceType::Srv && resource.root == RootType::Table
            && resource.slot == self.blocked_root && resource.table_offset_dwords == self.blocked_table_offset
    }
}

std::thread_local! {
    pub(super) static ACTIVE: Cell<Option<PixelTextureProbe>> = const { Cell::new(None) };
}

/// Bypasses the production translation cache and preserves the shader's
/// original decisions, including EXEC at the rejected load. The caller must
/// use its actual VS, geometry, views, and pipeline raster state, and may
/// submit this shader only to a diagnostic pipeline with no guest outputs.
pub fn translate_pixel_texture_probe(container: &[u8], probe: PixelTextureProbe) -> Result<HostShader, ShaderError> {
    use crate::gfx10::Fields;
    let c = Container::parse(container)?;
    let code = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)).ok_or(ShaderError::Malformed("pixel probe container"))?;
    let programs = crate::native_programs(code.data)?;
    let [program] = programs.as_slice() else { return Err(ShaderError::Malformed("pixel probe requires one program")) };
    if program.stage != HwStage::Ps || probe.observed_load == probe.blocked_load
        || probe.record_capacity == 0 || probe.readback_bytes() > u64::from(u32::MAX)
    {
        return Err(ShaderError::Malformed("pixel probe configuration"));
    }
    let instructions = crate::gfx10::decode(&program.patched_code())?;
    let at = |pc| instructions.iter().find(|i| i.offset == pc);
    if !at(probe.observed_load).is_some_and(|i| i.name() == Some("image_load")
        && matches!(i.fields(program.wave64), Fields::Image { dmask, d16: false, .. } if dmask.count_ones() == 2))
        || !at(probe.blocked_load).is_some_and(|i| i.name() == Some("image_load"))
        || !at(probe.constants_load).is_some_and(|i| i.name() == Some("s_buffer_load_dwordx8"))
        || instructions.iter().any(|i| i.name().is_none_or(|name| name.contains("store") || name.contains("atomic") || name.contains("kill")))
    {
        return Err(ShaderError::Malformed("pixel probe instruction selection or side effects"));
    }
    struct Reset(Option<PixelTextureProbe>);
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE.set(self.0);
        }
    }
    let _reset = Reset(ACTIVE.replace(Some(probe)));
    super::translate(container)
}
