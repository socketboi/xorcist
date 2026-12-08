use super::{LayoutOut, Texture2dDesc, Texture3dDesc, XGCreateTexture2DComputer, XGCreateTexture3DComputer};
use crate::console::{self, Console};

struct Restore(Console);

struct Computer(super::This);

impl Drop for Computer {
    fn drop(&mut self) {
        if !self.0.is_null() {
            super::release(self.0);
        }
    }
}

impl Drop for Restore {
    fn drop(&mut self) {
        console::set(self.0);
    }
}

/// Read measurements from the PC SDK probe. The runtime has no SDK
/// dependency and this test runs in a separate process to set hardware.
#[test]
#[ignore = "requires VICTORY_XG_ORACLE pointing at an offline Gen9 reference tooling probe log"]
fn offline_gen9_layout_differential() {
    let path = std::env::var_os("VICTORY_XG_ORACLE").expect("path to the Gen9 reference tooling probe log");
    let report = std::fs::read_to_string(path).unwrap();
    let _restore = Restore(console::current());
    let mut cases = 0;
    let mut fields = 0;
    let mut differences = 0;
    for case in report.split("input ").skip(1) {
        let mut lines = case.lines();
        let mut input = lines.next().unwrap().split_whitespace();
        let name = input.next().unwrap();
        let values = input.map(|v| v.parse::<u32>().unwrap()).collect::<Vec<_>>();
        let [hardware, dim, width, height, mips, slices, bind, format, swizzle] = values[..] else { panic!("invalid input {name}") };
        set_hardware(hardware.into());
        cases += 1;
        // SAFETY: this ABI structure contains only integer fields.
        let mut out = Box::<LayoutOut>::new(unsafe { std::mem::zeroed() });
        let mut computer = Computer(std::ptr::null_mut());
        let created = match dim {
            2 => XGCreateTexture2DComputer(&Texture2dDesc {
                width, height, mips, array: slices, format, samples: 1, quality: 0,
                usage: 0, bind, cpu_access: 0, misc: 0, swizzle, pitch: 0,
            }, &mut computer.0),
            3 => XGCreateTexture3DComputer(&Texture3dDesc {
                width, height, depth: slices, mips, format, usage: 0, bind,
                cpu_access: 0, misc: 0, swizzle, pitch: 0,
            }, &mut computer.0),
            _ => panic!("invalid texture dimension"),
        };
        let status = if created == 0 { super::layout(computer.0, &mut *out) } else { created };
        let mut compare = |context: &str, field: &str, local: u64, sdk: u64| {
            fields += 1;
            if local != sdk {
                differences += 1;
                eprintln!("{hardware} {name} {context}.{field} runtime={local} sdk={sdk}");
            }
        };
        let head = lines.next().unwrap();
        let expected = u32::from_str_radix(value(head, "hr"), 16).unwrap();
        compare("layout", "HRESULT", status as u32 as u64, u64::from(expected));
        if expected != 0 || status != 0 {
            continue;
        }
        compare("layout", "size", out.size, number(head, "size"));
        compare("layout", "alignment", out.alignment, number(head, "align"));
        compare("layout", "planes", u64::from(out.planes), number(head, "planes"));
        compare("layout", "mips", u64::from(out.mips), number(head, "mips"));
        // Keep plane order as a separate ABI check. A missing metadata plane
        // must not turn a depth test into a stencil test.
        let mut sdk_usages = Vec::new();
        let matches: Vec<_> = lines.clone().map(str::trim_start).filter(|line| line.starts_with("plane="))
            .map(|line| {
                let sdk_index = number(line, "plane") as usize;
                let usage = number(line, "usage") as u32;
                assert_eq!(sdk_index, sdk_usages.len());
                let occurrence = sdk_usages.iter().filter(|&&seen| seen == usage).count();
                sdk_usages.push(usage);
                out.plane[..out.planes as usize].iter().enumerate()
                    .filter(|(_, plane)| plane.usage == usage)
                    .nth(occurrence).map(|(index, _)| index)
            }).collect();
        let mut plane = None;
        for line in lines.filter(|line| !line.trim().is_empty()) {
            if line.trim_start().starts_with("texel ") {
                let [p, m, x, y, z] = ["plane", "mip", "x", "y", "z"].map(|field| number(line, field));
                let usage = sdk_usages[p as usize];
                let context = format!("usage[{usage}].mip[{m}].texel[{x},{y},{z}]");
                if let Some(local) = matches[p as usize] {
                    let mut bit = 0;
                    let offset = super::element_offset(computer.0, local as u32, m as u32, x, y as u32, z as u32, 0, &mut bit);
                    compare(&context, "offset", offset, number(line, "offset"));
                    compare(&context, "bit", u64::from(bit), number(line, "bit"));
                }
                let (mut bp, mut bm, mut bx, mut by, mut bz, mut sample) = (0, 0, 0, 0, 0, 0);
                let expected_status = u32::from_str_radix(value(line, "inverse"), 16).unwrap();
                let status = super::texel_coordinate(computer.0, number(line, "offset"), &mut bp,
                    &mut bm, &mut bx, &mut by, &mut bz, &mut sample) as u32;
                compare(&context, "inverse HRESULT", u64::from(status), u64::from(expected_status));
                if status == 0 && expected_status == 0 {
                    for (field, val) in [
                        ("backplane usage", u64::from(out.plane[bp as usize].usage)), ("backmip", u64::from(bm)), ("backx", bx),
                        ("backy", u64::from(by)), ("backz", u64::from(bz)), ("sample", u64::from(sample)),
                    ] {
                        let sdk = if field == "backplane usage" {
                            u64::from(sdk_usages[number(line, "backplane") as usize])
                        } else {
                            number(line, field)
                        };
                        compare(&context, field, val, sdk);
                    }
                }
            } else if line.trim_start().starts_with("plane=") {
                let index = number(line, "plane") as usize;
                let usage = sdk_usages[index];
                let context = format!("usage[{usage}]");
                plane = matches[index].map(|local| (local, usage));
                compare(&context, "present", u64::from(plane.is_some()), 1);
                let Some((local, _)) = plane else { continue };
                compare(&context, "plane index", local as u64, index as u64);
                let p = &out.plane[local];
                for (field, val) in [
                    ("usage", u64::from(p.usage)), ("base", p.offset), ("slice", p.slice_size),
                    ("standard", u64::from(p.standard_mips)), ("tail", u64::from(p.tail_mips)),
                ] {
                    compare(&context, field, val, number(line, field));
                }
            } else if let Some((plane, usage)) = plane {
                let mip = number(line, "mip") as usize;
                if mip >= out.mips as usize {
                    continue;
                }
                let context = format!("usage[{usage}].mip[{mip}]");
                let m = &out.plane[plane].mips[mip];
                for (field, val) in [
                    ("offset", m.offset), ("row", u64::from(m.pitch_bytes)), ("size", m.size),
                    ("tail", u64::from(m.in_tail)), ("swizzle", u64::from(m.swizzle)),
                ] {
                    compare(&context, field, val, number(line, field));
                }
                let tail = value(line, "tailxyz").split(',').map(|v| v.parse::<u32>().unwrap()).collect::<Vec<_>>();
                assert_eq!(tail.len(), 3);
                compare(&context, "tail-position", u64::from(m.tail_position), u64::from(tail[0] | tail[1] << 11 | tail[2] << 22));
            }
        }
    }
    assert!(cases > 0 && fields > cases, "empty or unusable SDK data");
    eprintln!("SDK differential: {cases} cases, {fields} fields compared, {differences} differences");
    if std::env::var_os("VICTORY_XG_STRICT").is_some() {
        assert_eq!(differences, 0, "Gen9 layout differs from the SDK");
    }
}

/// Microsoft's copy operation is a separate address oracle. It detects a
/// plane base discrepancy even when the SDK forward and inverse functions
/// disagree about a known in-bounds byte on the same address computer.
#[test]
#[ignore = "requires VICTORY_XG_COPY_ORACLE pointing at an offline Gen9 reference tooling copy probe log"]
fn offline_gen9_copy_address_differential() {
    let path = std::env::var_os("VICTORY_XG_COPY_ORACLE").expect("path to the Gen9 reference tooling copy probe log");
    let report = std::fs::read_to_string(path).unwrap();
    let _restore = Restore(console::current());
    let mut compared = 0;
    let mut sdk_inverse_rejections = 0;
    let mut missing_plane_bases = 0;
    let mut relative_address_differences = 0;
    let mut sdk_address_differences = 0;
    for case in report.split("case=").skip(1) {
        let mut lines = case.lines();
        let head = lines.next().unwrap();
        let [hardware, width, height, mips, slices, bind, format, swizzle] =
            ["hw", "width", "height", "mips", "slices", "bind", "format", "swizzle"].map(|field| number(head, field) as u32);
        let volume = head.split_whitespace().any(|field| field == "dim=3");
        set_hardware(hardware.into());
        let mut computer = Computer(std::ptr::null_mut());
        let created = if volume {
            XGCreateTexture3DComputer(&Texture3dDesc {
                width, height, depth: slices, mips, format, usage: 0, bind,
                cpu_access: 0, misc: 0, swizzle, pitch: 0,
            }, &mut computer.0)
        } else {
            XGCreateTexture2DComputer(&Texture2dDesc {
                width, height, mips, array: slices, format, samples: 1, quality: 0,
                usage: 0, bind, cpu_access: 0, misc: 0, swizzle, pitch: 0,
            }, &mut computer.0)
        };
        assert_eq!(created, 0, "{head}");
        // SAFETY: LayoutOut contains only integer fields.
        let mut out = Box::<LayoutOut>::new(unsafe { std::mem::zeroed() });
        assert_eq!(super::layout(computer.0, &mut *out), 0);
        for line in lines.filter(|line| line.starts_with("usage=")) {
            assert_eq!(value(line, "copy"), "00000000/00000000", "{head}: {line}");
            let [usage, mip, slice, x, y, bpe, sdk_address, changed] =
                ["usage", "mip", "slice", "x", "y", "bpe", "changed", "bytes"].map(|field| number(line, field));
            let (plane, p) = out.plane[..out.planes as usize].iter().enumerate()
                .find(|(_, p)| u64::from(p.usage) == usage).expect("data plane present");
            let base = number(line, "base");
            let sdk_forward = number(line, "forward");
            assert_eq!(changed, bpe);
            assert!(sdk_address + bpe <= number(head, "bytes"));
            if sdk_forward + base != sdk_address {
                sdk_address_differences += 1;
                eprintln!("{hardware} {head} SDK forward + plane base disagrees with copy: {line}");
            }
            if value(line, "copy_inverse") == "80070057" {
                sdk_inverse_rejections += 1;
            }
            let local_address = super::element_offset(computer.0, plane as u32, mip as u32, x, y as u32,
                slice as u32, 0, std::ptr::null_mut());
            if local_address.checked_sub(p.offset) != sdk_address.checked_sub(base) {
                relative_address_differences += 1;
                eprintln!("{hardware} {head} usage={usage} runtime={local_address} runtime_base={} sdk_copy={sdk_address} sdk_base={base}", p.offset);
            }
            if p.offset != base {
                missing_plane_bases += 1;
                eprintln!("{hardware} {head} usage={usage} plane base runtime={} sdk={base}", p.offset);
            }
            let level = &p.mips[mip as usize];
            let row = level.elements[0] * p.element_bytes;
            let pitch = row * level.elements[1];
            let (subresource, depths, z) = if volume {
                (mip as u32, level.depth_or_array, slice as usize)
            } else {
                (mip as u32 + slice as u32 * mips, 1, 0)
            };
            let mut linear = vec![0u8; pitch as usize * depths as usize];
            let offset = z * pitch as usize + y as usize * row as usize + (x * bpe) as usize;
            let marker: Vec<u8> = (0..bpe).map(|i| (0xa1 + i) as u8).collect();
            linear[offset..offset + bpe as usize].copy_from_slice(&marker);
            let mut tiled = vec![0u8; out.size as usize];
            assert_eq!(super::copy_into(computer.0, tiled.as_mut_ptr(), plane as u32,
                subresource, linear.as_ptr(), row, pitch), 0);
            let written = tiled.iter().position(|&b| b != 0).expect("copied marker");
            assert_eq!(written as u64, local_address);
            assert_eq!(local_address, sdk_address, "{head}: {line}");
            assert_eq!(&tiled[written..written + bpe as usize], marker);
            assert_eq!(tiled.iter().filter(|&&b| b != 0).count(), bpe as usize);
            let (mut p, mut m, mut rx, mut ry, mut rz) = (0, 0, 0, 0, 0);
            assert_eq!(super::texel_coordinate(computer.0, local_address, &mut p, &mut m, &mut rx, &mut ry,
                &mut rz, std::ptr::null_mut()), 0);
            assert_eq!((p, m, rx, ry, rz), (plane as u32, mip as u32, x, y as u32, slice as u32));
            compared += 1;
        }
    }
    assert!(compared > 0, "empty SDK copy report");
    eprintln!(
        "XG copy oracle: {compared} addresses, {missing_plane_bases} plane-base differences, \
         {relative_address_differences} relative address differences, {sdk_address_differences} SDK forward/copy differences, \
         {sdk_inverse_rejections} SDK inverse rejections of measured in-bounds offsets"
    );
    assert_eq!(relative_address_differences, 0, "Xorcist addressing differs within a data plane");
}

#[test]
#[ignore = "requires VICTORY_XG_HTILE_ORACLE pointing at the offline XG_XS layout CSV"]
fn offline_gen9_htile_differential() {
    let path = std::env::var_os("VICTORY_XG_HTILE_ORACLE").expect("path to the HTile layout CSV");
    let report = std::fs::read_to_string(path).unwrap();
    let _restore = Restore(console::current());
    // SAFETY: LayoutOut contains only integer fields.
    let mut out = Box::<LayoutOut>::new(unsafe { std::mem::zeroed() });
    let mut metadata = 0;
    let mut data = 0;
    let mut mipmapped = 0;
    for line in report.lines() {
        let fields = line.split(',').map(|field| field.parse::<u64>().unwrap()).collect::<Vec<_>>();
        let [hardware, width, height, array, format, mips, samples, usage, base, size, alignment,
            slice, element, standard, tail, ..] = fields.as_slice() else { panic!("{line}") };
        if *mips != 1 && !matches!(*usage, 1 | 7) {
            continue;
        }
        set_hardware(*hardware);
        let mut computer = Computer(std::ptr::null_mut());
        assert_eq!(XGCreateTexture2DComputer(&Texture2dDesc {
            width: *width as u32, height: *height as u32, mips: *mips as u32, array: *array as u32,
            format: *format as u32, samples: *samples as u32, quality: 0, usage: 0, bind: 0x40,
            cpu_access: 0, misc: 0, swizzle: 24, pitch: 0,
        }, &mut computer.0), 0, "{line}");
        assert_eq!(super::layout(computer.0, &mut *out), 0);
        if *mips != 1 {
            assert_ne!(out.plane[0].usage, 4, "{line}");
            mipmapped += 1;
            continue;
        }
        let p = out.plane[..out.planes as usize].iter()
            .find(|p| u64::from(p.usage) == *usage).unwrap_or_else(|| panic!("missing plane for {line}"));
        assert_eq!(p.offset, *base, "{line}");
        if *usage == 4 {
            assert_eq!(p.size, *size, "{line}");
            assert_eq!(p.alignment, *alignment, "{line}");
            assert_eq!(p.slice_size, *slice, "{line}");
            assert_eq!(u64::from(p.element_bytes), *element, "{line}");
            assert_eq!(u64::from(p.standard_mips), *standard, "{line}");
            assert_eq!(u64::from(p.tail_mips), *tail, "{line}");
            assert_eq!(p.mips[0].size, fields[19], "{line}");
            assert_eq!(u64::from(p.mips[0].alignment), fields[22], "{line}");
            metadata += 1;
        } else {
            data += 1;
        }
    }
    assert!(metadata > 0 && data > 0 && mipmapped > 0);
    eprintln!("XG HTile oracle: {metadata} metadata layouts, {data} data plane bases, {mipmapped} mipmapped controls");
}

fn set_hardware(hardware: u64) {
    console::set(match hardware {
        4 => Console::SeriesS,
        5 => Console::SeriesX,
        _ => panic!("invalid Gen9 hardware version"),
    });
}

fn value<'a>(line: &'a str, name: &str) -> &'a str {
    line.split_whitespace().filter_map(|field| field.split_once('='))
        .find_map(|(key, value)| (key == name).then_some(value))
        .unwrap_or_else(|| panic!("missing {name} in {line}"))
}

fn number(line: &str, name: &str) -> u64 {
    value(line, name).parse().unwrap()
}
