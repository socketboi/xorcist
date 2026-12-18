//! Audit offline shader containers without writing guest or host shader bytes.
//! By default report exact adaptive compute plans. Production mode also
//! inventories graphics ISA and reports emission through the runtime translator.

use std::{env, fs, path::Path};

use xorcist_shader::emit::{self, wave_cfg};
use xorcist_shader::gfx10;
use xorcist_shader::native::StageIo;
use xorcist_shader::{Container, FourCC, ShaderError, native_programs, spill};

fn audit(data: &[u8], name: &str) -> Result<(), ShaderError> {
    let container = Container::parse(data)?;
    let part = container.part(FourCC::DXIL).or(container.part(FourCC::ACCC))
        .ok_or(ShaderError::Malformed("missing DXIL and ACCC"))?;
    for (index, native) in native_programs(part.data)?.iter().enumerate() {
        let StageIo::Cs(cs) = native.io else { continue };
        let [x, y, z] = cs.threads;
        let prefix = format!("{name}\t{index}\t{x}x{y}x{z}\t{}\t{}", if native.wave64 { 64 } else { 32 }, cs.lds_bytes());
        if !native.wave64 {
            println!("{prefix}\t-\tSkipped\tguest Wave32\t-\t-\t-\t-\t-");
            continue;
        }
        let program = match spill::build(native) {
            Ok(program) => program,
            Err(error) => {
                println!("{prefix}\t-\tIR error\t{error}\t-\t-\t-\t-\t-");
                continue;
            }
        };
        for (widths, label) in [(&[32, 64][..], "32/64"), (&[32][..], "32")] {
            match wave_cfg::report_adaptive(&container, native, &program, widths) {
                Ok((mode, report)) => {
                    let dep = report.dependencies;
                    println!("{prefix}\t{label}\t{mode:?}\t{} bytes\t{}\t{}\t{}\t{}\t{}",
                        report.shader.dxil.len(), dep.cross_half_exchanges, dep.group_votes,
                        dep.lds_meetings, dep.lane_operations, report.widened.len());
                }
                Err(error) => println!("{prefix}\t{label}\tRefused\t{error}\t-\t-\t-\t-\t-"),
            }
        }
    }
    Ok(())
}

fn production(data: &[u8], name: &str) -> Result<(), ShaderError> {
    let container = Container::parse(data)?;
    let part = container.part(FourCC::DXIL).or(container.part(FourCC::ACCC))
        .ok_or(ShaderError::Malformed("missing DXIL and ACCC"))?;
    for (index, native) in native_programs(part.data)?.iter().enumerate() {
        let stage = native.stage;
        let width = if native.wave64 { 64 } else { 32 };
        let prefix = format!("{name}\t{index}\t{stage:?}\t{width}");
        match gfx10::decode(&native.code) {
            Ok(instructions) => {
                let [mut reads, mut first_reads, mut permutes, mut barriers, mut bvh] = [0; 5];
                for instruction in &instructions {
                    match instruction.name().unwrap_or_default() {
                        "v_readlane_b32" => reads += 1,
                        "v_readfirstlane_b32" => first_reads += 1,
                        op if op.contains("permute") || op.contains("permlane") || op == "ds_swizzle_b32" => permutes += 1,
                        "s_barrier" => barriers += 1,
                        op if op.starts_with("image_bvh") => bvh += 1,
                        _ => {}
                    }
                }
                println!("{prefix}\tISA\treadlane={reads} firstlane={first_reads} permute={permutes} barrier={barriers} bvh={bvh}");
            }
            Err(error) => println!("{prefix}\tISA error\t{error}"),
        }
    }
    match emit::translate(data) {
        Ok(shader) => {
            let features = Container::parse(&shader.dxil)?.part(FourCC::SFI0)
                .and_then(|part| part.data.get(..8))
                .map_or_else(|| "missing".to_owned(), |bytes| {
                    format!("{:#x}", u64::from_le_bytes(bytes.try_into().expect("eight-byte feature mask")))
                });
            println!("{name}\t-\t{:?}\t-\tEmitted\t{} bytes, SFI0={features}", shader.stage, shader.dxil.len());
        }
        Err(error) => println!("{name}\t-\t-\t-\tRefused\t{error}"),
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let (directory, production_width) = match args.as_slice() {
        [directory] => (directory, None),
        [option, width, directory] if option == "--production-width" && (width == "32" || width == "64") => {
            (directory, Some(if width == "32" { 32 } else { 64 }))
        }
        _ => return Err("usage: adaptive_wave_audit [--production-width 32|64] <directory of DXBC containers>".into()),
    };
    let mut entries = fs::read_dir(Path::new(directory))?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(fs::DirEntry::file_name);
    let (inspect, errors): (fn(&[u8], &str) -> Result<(), ShaderError>, _) = if let Some(width) = production_width {
        emit::set_host_max_wave(width);
        println!("file\tprogram\tstage\tguest_wave\tresult\tdetail");
        (production, "\t-\t-\t-")
    } else {
        println!("file\tprogram\tgroup\tguest_wave\tlds_bytes\thost_waves\tresult\tdetail\tcross_half_exchanges\tgroup_votes\tlds_meetings\tlane_operations\twidened_branches");
        (audit, "\t-\t-\t-\t-\t-")
    };
    let tail = if production_width.is_some() { "" } else { "\t-\t-\t-\t-\t-" };
    for entry in entries {
        if !entry.file_type()?.is_file() {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        match fs::read(entry.path()) {
            Ok(data) => {
                if let Err(error) = inspect(&data, &name) {
                    println!("{name}{errors}\tContainer error\t{error}{tail}");
                }
            }
            Err(error) => println!("{name}{errors}\tRead error\t{error}{tail}"),
        }
    }
    Ok(())
}
