//! Check and time the existing CPU detiler against DevPC XG-generated R32 fixtures.

use std::fs;
use std::path::Path;
use std::time::Instant;
use xorcist_formats::texture::{Desc, Dimension, Layout, PipeConfig, Swizzle};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let folder = Path::new(args.first().ok_or("expected an XG fixture directory")?);
    let samples = if let Some(value) = args.get(1) {
        value.to_str().ok_or("invalid sample count")?.parse::<usize>()?
    } else {
        1
    };
    if !(1..=1000).contains(&samples) {
        return Err("sample count must be 1..1000".into());
    }
    let tiles = if let Some(value) = args.get(2) {
        value.to_str().ok_or("invalid tile count")?.parse::<usize>()?
    } else {
        1
    };
    if !(1..=64).contains(&tiles) {
        return Err("tile count must be 1..64".into());
    }
    for (name, pipes) in [
        ("series-s", PipeConfig::Pipes8Packers4),
        ("series-x", PipeConfig::Pipes32Packers8),
    ] {
        for (family, side, swizzle) in [
            ("", 32, Swizzle::SW_4KB_S_X),
            ("", 128, Swizzle::SW_64KB_S_X),
            ("-profile", 32, Swizzle::SW_4KB_S),
            ("-profile", 128, Swizzle::SW_64KB_D),
        ] {
            let stem = format!("{name}{family}-{side}");
            let mut layout = Layout::new(&Desc {
                dimension: Dimension::Tex2d, width: side, height: side, depth: 1,
                mips: 1, element_bytes: 4, block: 1, samples: 1, swizzle,
            }).map_err(|error| format!("{stem} layout: {error:?}"))?;
            layout.configure_xor(pipes);
            let source = fs::read(folder.join(format!("{stem}.tiled")))?;
            let reference = fs::read(folder.join(format!("{stem}.linear")))?;
            let map = fs::read(folder.join(format!("{stem}.map")))?;
            let row = (side * 4 + 32) as usize;
            assert_eq!(map.len(), (side * side * 4) as usize);
            assert_eq!(reference.len(), row * side as usize);
            let mut seen = vec![false; source.len() / 4];
            for (i, address) in map.chunks_exact(4).enumerate() {
                let word = u32::from_le_bytes(address.try_into()?) as usize;
                let (x, y) = (i as u32 % side, i as u32 / side);
                let offset = layout.offset(0, x, y, 0).map_err(|error| format!("{stem} offset: {error:?}"))?;
                assert_eq!(offset, 4 * word as u64, "{stem} ({x},{y})");
                assert!(!std::mem::replace(&mut seen[word], true), "repeated word in {stem}");
            }
            assert!(seen.into_iter().all(|word| word), "non-bijective single tile {stem}");

            let active_row = side as usize * 4;
            let sources: Vec<_> = (0..tiles).map(|i| {
                let mask = (i as u32).wrapping_mul(0x9e37_79b9).to_le_bytes();
                source.iter().enumerate().map(|(byte, value)| value ^ mask[byte % 4]).collect::<Vec<_>>()
            }).collect();
            let mut expected = Vec::with_capacity(reference.len() * tiles);
            for i in 0..tiles {
                let mask = (i as u32).wrapping_mul(0x9e37_79b9).to_le_bytes();
                for texels in reference.chunks_exact(row) {
                    expected.extend(texels[..active_row].iter().enumerate().map(|(byte, value)| value ^ mask[byte % 4]));
                    expected.extend_from_slice(&texels[active_row..]);
                }
            }
            let mut output = vec![0xa5; expected.len()];
            let mut timings = Vec::with_capacity(samples);
            for sample in 0..=samples {
                output.fill(0xa5);
                let start = Instant::now();
                for (tile, target) in sources.iter().zip(output.chunks_exact_mut(reference.len())) {
                    layout.detile(tile, 0, 0, target, row, reference.len())
                        .map_err(|error| format!("{stem} detile: {error:?}"))?;
                }
                if sample > 0 {
                    timings.push(start.elapsed().as_secs_f64());
                }
                assert_eq!(output, expected, "{stem}");
            }
            timings.sort_by(f64::total_cmp);
            let median = timings[samples / 2];
            let p95 = timings[(samples * 95).div_ceil(100) - 1];
            println!("{stem} samples={samples} tiles={tiles} input={} output={} p50_ms={:.6} p95_ms={:.6} active_GiB_s={:.3}",
                source.len() * tiles, output.len(), median * 1000.0, p95 * 1000.0,
                (side * side * 4) as f64 * tiles as f64 / (median * (1_u64 << 30) as f64));
        }
    }
    Ok(())
}
