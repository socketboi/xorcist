//! Offline translation of the title's hottest programs, for reading what the
//! card runs (`dxc -dumpbin`) beside what the console ran: each
//! `<hash>.<stage>.cdxil` named in `CARD_COST_HASHES` (comma-separated
//! `hash.stage`) is read from `CARD_COST_DIR` (the bench folder by default),
//! translated for a host of 32-lane waves as the runtime does on NVIDIA, and
//! written to `CARD_COST_OUT` as `<hash>.<stage>.dxil`, with a line of
//! counts. Ignored: it needs the bench folder; run it by name.

use super::lower;

#[test]
#[ignore]
fn translate_hot_programs() {
    let dir = std::env::var_os("CARD_COST_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(r"C:\Projects\NovaGPT\projects\VIctory\target\bench\shaders"));
    let Some(out) = std::env::var_os("CARD_COST_OUT").map(std::path::PathBuf::from) else {
        eprintln!("no CARD_COST_OUT; skipped");
        return;
    };
    let hashes = std::env::var("CARD_COST_HASHES").unwrap_or_default();
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let mut validator = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()).ok();
    for name in hashes.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        let Ok(bytes) = std::fs::read(dir.join(format!("{name}.cdxil"))) else {
            eprintln!("{name}: no container");
            continue;
        };
        let c = crate::dxbc::Container::parse(&bytes).expect("container");
        let part = c.part(crate::dxbc::FourCC::DXIL).or(c.part(crate::dxbc::FourCC::ACCC)).expect("part");
        let native = crate::native_programs(part.data).expect("programs");
        let main = native
            .iter()
            .find(|p| {
                matches!(
                    p.stage,
                    crate::HwStage::Vs | crate::HwStage::Ps | crate::HwStage::Cs | crate::HwStage::Ms
                )
            })
            .expect("program");
        let decoded = crate::gfx10::decode(&main.code).unwrap_or_default();
        let insts = decoded.len();
        let asm: String = decoded.iter().map(|i| format!("{:05x}  {}
", i.offset, i.text(main.wave64))).collect();
        std::fs::write(out.join(format!("{name}.s")), asm).unwrap();
        let threads = match &main.io {
            crate::native::StageIo::Cs(cs) => format!("{:?}", cs.threads),
            _ => String::new(),
        };
        match super::bitcode::census::counting(|| super::translate(&bytes)) {
            Ok(host) => {
                std::fs::write(out.join(format!("{name}.dxil")), &host.dxil).unwrap();
                let valid = match validator.as_mut() {
                    Some(v) => match v.validate(&mut host.dxil.clone()) {
                        Ok(()) => "valid".to_string(),
                        Err(e) => format!("INVALID: {e}"),
                    },
                    None => "no validator".to_string(),
                };
                let counts = super::bitcode::census::take(&host.dxil)
                    .map(|c| {
                        super::bitcode::census::KINDS
                            .iter()
                            .zip(c.counts)
                            .filter(|&(_, n)| n > 0)
                            .map(|(k, n)| format!("{k}={n}"))
                            .collect::<Vec<_>>()
                            .join(" ")
                    })
                    .unwrap_or_default();
                eprintln!(
                    "{name}: wave64 {} threads {threads} vgprs {} console {} instructions; {} bytes of DXIL ({valid}); {counts}",
                    main.wave64,
                    main.vgprs,
                    insts,
                    host.dxil.len()
                );
            }
            Err(e) => eprintln!("{name}: wave64 {} console {insts} instructions; refused: {e}", main.wave64),
        }
    }
    lower::TEST_HOST_WAVE.set(was);
}
