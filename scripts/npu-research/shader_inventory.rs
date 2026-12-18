//! Collect static multiply and disqualifying instruction markers from a local shader book.
//! Link to the repository's hwdev xorcist_shader rlib. Output aggregate counts to stdout.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, Read};
use xorcist_shader::gfx10::{Fields, decode};
use xorcist_shader::{Container, FourCC, native_programs};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os().nth(1).ok_or("expected a local shader book")?;
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut reader = BufReader::new(file);
    let mut remaining = len;
    let mut entries = 0;
    let mut programs = 0;
    let mut unnamed_ops = 0;
    let mut rows = BTreeMap::<_, (usize, [usize; 16])>::new();
    let mut opcodes = BTreeMap::new();
    while remaining > 0 {
        let mut header = [0; 37];
        reader.read_exact(&mut header)?;
        remaining -= header.len() as u64;
        let size = u32::from_le_bytes(header[33..].try_into()?) as usize;
        if size as u64 > remaining || size == 0 {
            return Err("invalid shader book record size".into());
        }
        let mut bytes = vec![0; size];
        reader.read_exact(&mut bytes)?;
        remaining -= size as u64;
        entries += 1;
        let container = Container::parse(&bytes)?;
        let dxil = container.part(FourCC::DXIL).ok_or("missing DXIL part")?;
        let native = native_programs(dxil.data)?;
        if native.is_empty() {
            return Err("missing native program".into());
        }
        for program in native {
            programs += 1;
            let mut features = BTreeSet::new();
            for instruction in decode(&program.patched_code())? {
                if matches!(instruction.fields(program.wave64), Fields::Ds { .. }) {
                    features.insert(7);
                }
                let Some(name) = instruction.name() else {
                    unnamed_ops += 1;
                    features.insert(15);
                    continue;
                };
                let feature = if name.starts_with("v_dot") {
                    Some(if name.contains("_f") { 0 } else { 1 })
                } else if name.starts_with("v_wmma") || name.starts_with("v_mfma") {
                    Some(2)
                } else if name.starts_with("v_pk_") && name.contains("f16") {
                    Some(3)
                } else if name.starts_with("v_fma") || name.starts_with("v_fmac")
                    || name.starts_with("v_mad_f") {
                    Some(4)
                } else {
                    None
                };
                if let Some(feature) = feature {
                    features.insert(feature);
                    *opcodes.entry(name).or_insert(0_u64) += 1;
                }
                if name.starts_with("image_") { features.insert(5); }
                if name.contains("_atomic_") { features.insert(6); }
                if name.starts_with("s_barrier") { features.insert(8); }
                if name.contains("lane") || name.contains("bpermute") { features.insert(9); }
                if name.contains("exec") || name.starts_with("s_cbranch") { features.insert(10); }
                if name.contains("_store") { features.insert(11); }
                if name.starts_with("exp") { features.insert(12); }
                if name.starts_with("image_bvh") { features.insert(13); }
            }
            // Necessary screen only. Scalar paths, aliasing and arithmetic equivalence
            // still require dataflow and a captured dispatch even if a program passes.
            if features.contains(&1) && !(5..=10).any(|feature| features.contains(&feature))
                && !features.contains(&12) && !features.contains(&15) {
                features.insert(14);
            }
            let (total, counts) = rows.entry((header[0], program.wave64)).or_default();
            *total += 1;
            for feature in features {
                counts[feature] += 1;
            }
        }
    }
    println!("bytes={len} containers={entries} programs={programs} unnamed_opcodes={unnamed_ops}");
    println!("stage,wave,total,fp_dot,int_dot,matrix,packed_fp16,fma,image,atomic,lds,barrier,lane,exec_or_branch,store,export,bvh,int_dot_shortlist,unnamed");
    for ((stage, wave64), (total, counts)) in rows {
        print!("{stage},{},{total}", if wave64 { 64 } else { 32 });
        for count in counts {
            print!(",{count}");
        }
        println!();
    }
    for (name, count) in opcodes {
        println!("opcode,{name},{count}");
    }
    Ok(())
}
