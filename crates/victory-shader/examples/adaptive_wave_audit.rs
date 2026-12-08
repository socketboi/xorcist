//! Report exact adaptive Wave64 lowering on offline shader containers.
//! Each input is read once and the report contains no shader bytes.

use std::{env, fs, path::Path};

use victory_shader::emit::wave_cfg;
use victory_shader::native::StageIo;
use victory_shader::{Container, FourCC, ShaderError, native_programs, spill};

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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [directory] = args.as_slice() else {
        return Err("usage: adaptive_wave_audit <directory of DXBC containers>".into());
    };
    let mut entries = fs::read_dir(Path::new(directory))?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(fs::DirEntry::file_name);
    println!("file\tprogram\tgroup\tguest_wave\tlds_bytes\thost_waves\tresult\tdetail\tcross_half_exchanges\tgroup_votes\tlds_meetings\tlane_operations\twidened_branches");
    for entry in entries {
        if !entry.file_type()?.is_file() {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        match fs::read(entry.path()) {
            Ok(data) => {
                if let Err(error) = audit(&data, &name) {
                    println!("{name}\t-\t-\t-\t-\t-\tContainer error\t{error}\t-\t-\t-\t-\t-");
                }
            }
            Err(error) => println!("{name}\t-\t-\t-\t-\t-\tRead error\t{error}\t-\t-\t-\t-\t-"),
        }
    }
    Ok(())
}
