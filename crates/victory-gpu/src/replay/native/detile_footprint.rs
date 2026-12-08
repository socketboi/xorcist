//! Physical ByteAddressBuffer accesses of the built-in transfer shaders for
//! an XOR mip entirely contained in one block. The archive must independently
//! match the shader bytecode before these ranges replace conservative bounds.

use std::collections::BTreeSet;
use std::ops::Range;

use anyhow::{Context, Result, ensure};

pub(super) struct Footprint {
    pub element: u32,
    pub ranges: Vec<Range<u64>>,
}

pub(super) fn xor_block(
    constants: &[Option<u32>], groups: [u32; 3], layout: &[u8], offset: u64, bytes: u64, retile: bool,
) -> Result<Option<Footprint>> {
    let constant = |index: usize| constants.get(index).copied().flatten().context("missing detile source constant");
    let (flags, element, width, height, depth) = (constant(0)?, constant(1)?, constant(2)?, constant(3)?, constant(4)?);
    // Other layouts keep the general conservative SRV range. A packed
    // XOR mip fits one block regardless of its position in that block.
    if flags != 2 || depth != 1 { return Ok(None); }
    let (bw, bh, log2, tx, ty) = (constant(10)?, constant(11)?, constant(12)?, constant(13)?, constant(14)?);
    ensure!(bw.is_power_of_two() && bh.is_power_of_two() && (1..=16).contains(&log2)
        && matches!(element, 1 | 2 | 4 | 8 | 16) && width != 0 && height != 0, "invalid captured XOR detile shape");
    if tx.checked_add(width).is_none_or(|end| end > bw) || ty.checked_add(height).is_none_or(|end| end > bh)
        || u64::from(width) * u64::from(height) > (1u64 << log2) / u64::from(element)
    {
        return Ok(None);
    }
    let columns = u32::try_from((u64::from(width) * u64::from(element)).div_ceil(u64::from(element.max(4))))?;
    let launched = if retile { width } else { columns };
    ensure!(constant(19)? == columns && groups == [launched.div_ceil(64), height, 1], "XOR transfer dispatch differs from its captured job");
    let layout_word = |at: usize| -> Result<u32> {
        let word = layout.get(at..at + 4).context("truncated XOR detile layout table")?;
        Ok(u32::from_le_bytes(word.try_into()?))
    };
    let mip = constant(21)?;
    if !retile && mip < 32 && layout_word(constant(20)? as usize)? & (1 << mip) == 0 {
        return Ok(Some(Footprint { element, ranges: Vec::new() }));
    }
    let clip = if retile {
        let (begin, end) = (u64::from(constant(22)?), u64::from(constant(23)?));
        ensure!(begin <= end && begin.is_multiple_of(16) && end.is_multiple_of(16) && offset.is_multiple_of(16),
            "invalid XOR retile write window");
        Some(begin..end)
    } else {
        None
    };
    let (first, slab, slice_size, mip_at, tables) = (constant(5)?, constant(6)?, constant(7)?, constant(8)?, constant(15)? as usize);
    ensure!(slab > 0, "XOR detile has no slice slab");
    let base = u64::from(first / slab) * u64::from(slice_size) + u64::from(mip_at);
    let mut equation = Vec::new();
    for bit in 0..log2 as usize {
        let at = tables + bit * 12;
        equation.push([layout_word(at)?, layout_word(at + 4)?, layout_word(at + 8)?]);
    }
    let mut words = BTreeSet::new();
    for y in ty..ty + height {
        for x in tx..tx + width {
            let local = equation.iter().enumerate().fold(0u64, |address, (bit, m)| {
                let parity = ((m[0] & x) ^ (m[1] & y) ^ (m[2] & first)).count_ones() & 1;
                address | (u64::from(parity) << bit)
            });
            let at = base + local;
            let start = at & !3;
            let len = u64::from(element.max(4));
            ensure!(start + len <= 1u64 << 32, "XOR transfer address overflows its shader operand");
            if clip.as_ref().is_some_and(|window| at < window.start || at >= window.end || u64::from(element) > window.end - at) {
                continue;
            }
            ensure!(at.is_multiple_of(u64::from(element.min(4))), "XOR transfer address is unaligned");
            let start = offset.checked_add(start).context("XOR transfer root offset overflows")?;
            let end = start.checked_add(len).filter(|&end| end <= bytes).context("XOR transfer access exceeds its reservation")?;
            // Stencil and other sub-DWORD elements load or atomically
            // update the aligned word, including its neighbouring bytes.
            words.extend((start..end).step_by(4));
        }
    }
    let mut runs: Vec<Range<u64>> = Vec::new();
    for word in words {
        if let Some(run) = runs.last_mut().filter(|run| run.end == word) {
            run.end += 4;
        } else {
            runs.push(word..word + 4);
        }
    }
    Ok(Some(Footprint { element, ranges: runs }))
}

#[test]
fn xor_stencil_reads_a_full_dword_but_not_unrelated_padding() -> Result<()> {
    let mut constants = [Some(0); crate::gpudetile::CONSTANTS];
    for (index, word) in [(0, 2), (1, 1), (2, 1), (3, 1), (4, 1), (6, 1),
        (10, 4), (11, 4), (12, 4), (13, 1), (14, 2), (15, 16), (19, 1)] {
        constants[index] = Some(word);
    }
    let mut layout = vec![0; 16 + 4 * 12];
    layout[0] = 1;
    for (at, mask) in [(16, 1), (28, 2), (44, 1), (56, 2)] {
        layout[at] = mask;
    }
    let ranges = xor_block(&constants, [1; 3], &layout, 256, 512, false)?.context("missing exact source")?.ranges;
    assert_eq!(ranges.len(), 1);
    assert_eq!(ranges[0], 264..268);
    assert!(xor_block(&constants, [1; 3], &layout, 256, 267, false).is_err());
    layout[0] = 0;
    assert!(xor_block(&constants, [1; 3], &layout, 256, 512, false)?.unwrap().ranges.is_empty());
    constants[23] = Some(16);
    let retile = xor_block(&constants, [1; 3], &layout, 256, 512, true)?.context("missing stencil retile footprint")?;
    assert_eq!(retile.element, 1);
    assert_eq!(retile.ranges, std::iter::once(264..268).collect::<Vec<_>>());
    constants[22] = Some(16);
    constants[23] = Some(32);
    assert!(xor_block(&constants, [1; 3], &layout, 256, 512, true)?.unwrap().ranges.is_empty());
    Ok(())
}

#[test]
fn xor_retile_dword_writes_only_the_clipped_visible_elements() -> Result<()> {
    let mut constants = [Some(0); crate::gpudetile::CONSTANTS];
    for (index, word) in [(0, 2), (1, 4), (2, 1), (3, 2), (4, 1), (6, 1), (10, 4), (11, 4),
        (12, 6), (13, 1), (15, 16), (19, 1), (22, 16), (23, 32)] {
        constants[index] = Some(word);
    }
    let mut layout = vec![0; 16 + 6 * 12];
    layout[40] = 1; // x coordinate contributes to bit 2
    layout[68] = 1; // y coordinate contributes to bit 4
    let retile = xor_block(&constants, [1, 2, 1], &layout, 256, 512, true)?.context("missing depth retile footprint")?;
    assert_eq!(retile.element, 4);
    assert_eq!(retile.ranges, std::iter::once(276..280).collect::<Vec<_>>());
    Ok(())
}
