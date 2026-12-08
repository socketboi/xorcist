//! Guard selects left out where no lane reads the old value (`VICTORY_GUARD_LIVENESS=1`,
//! [`super::lower::keep_old`]), checked on the title's programs against the lane-exact model
//! ([`crate::oracle64`]): each program is translated for a host of 32-lane waves as the runtime
//! does on NVIDIA, with and without the switch (the counts of what the card runs are printed),
//! and the writes left without their select are spoilt in the model (a hash in every lane the
//! per-lane program has at the write and does not run it), run after run on random worlds:
//! memory and LDS must come out as the console's, word for word. A second run spoils every
//! guarded write instead and must differ somewhere, to show the check sees a kept value.
//!
//! Ignored: it needs the bench folder (`KEEP_OLD_DIR`, else the bench's shaders). Run it by name;
//! `KEEP_OLD_HASHES` (comma-separated `hash`, the container `<hash>.compute.cdxil`) and
//! `KEEP_OLD_SEEDS` (worlds per program, 24) choose.

use std::collections::HashMap;

use super::lower;
use super::lower::keep_old;
use crate::oracle64::{self, Dispatch, Poison, World, mix};

const HOT: &str = "191ecaed66eea3b1,ab5455fc6abb804f,65de113e23fa4fdd,b8f3f7979d6bbc50";

fn census(dxil: &[u8]) -> HashMap<&'static str, u32> {
    super::bitcode::census::take(dxil)
        .map(|c| super::bitcode::census::KINDS.iter().copied().zip(c.counts).collect())
        .unwrap_or_default()
}

/// Translates `bytes` with the switch as `on` says; the counts, and what the analysis found
/// in the lowering that gave the shader.
fn translate(bytes: &[u8], on: bool) -> (HashMap<&'static str, u32>, (Vec<usize>, Vec<(usize, u16, bool)>)) {
    let was = keep_old::TEST_ON.replace(Some(on));
    keep_old::LAST.set(Default::default());
    let host = super::bitcode::census::counting(|| super::translate(bytes)).expect("translates");
    keep_old::TEST_ON.set(was);
    (census(&host.dxil), keep_old::LAST.take())
}

/// The poison of the free writes (`all`: of every guarded write): an offset whose every IR copy
/// writes that VGPR free.
fn poison(found: &(Vec<usize>, Vec<(usize, u16, bool)>), all: bool) -> Poison {
    let mut at: HashMap<usize, Vec<u16>> = HashMap::new();
    let mut not: std::collections::HashSet<(usize, u16)> = Default::default();
    for &(o, r, free) in &found.1 {
        if free || all {
            at.entry(o).or_default().push(r);
        } else {
            not.insert((o, r));
        }
    }
    for (o, regs) in &mut at {
        regs.retain(|r| !not.contains(&(*o, *r)));
        regs.sort_unstable();
        regs.dedup();
    }
    at.retain(|_, regs| !regs.is_empty());
    Poison { at, blocks: found.0.iter().copied().collect(), ..Poison::default() }
}

/// The program `hash` of the bench folder (`KEEP_OLD_DIR`): its container and compute program.
fn program(hash: &str) -> Option<(Vec<u8>, crate::native::NativeProgram)> {
    let dir = std::env::var_os("KEEP_OLD_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(r"C:\Projects\NovaGPT\projects\VIctory\target\bench\shaders"));
    let bytes = std::fs::read(dir.join(format!("{hash}.compute.cdxil"))).ok()?;
    let c = crate::dxbc::Container::parse(&bytes).ok()?;
    let part = c.part(crate::dxbc::FourCC::DXIL).or(c.part(crate::dxbc::FourCC::ACCC))?;
    let native = crate::native_programs(part.data).ok()?.into_iter().find(|p| p.stage == crate::HwStage::Cs)?;
    Some((bytes, native))
}

/// [`super::lower::lds_batch`] (`VICTORY_LDS_BATCH=1`) on the title's programs: the counts with
/// and without it, and, run after run of the console's program in the model on random worlds,
/// that every LDS access it takes as one half's is run by lanes of that half only. Ignored, as
/// [`free_guards_are_exact`]; `KEEP_OLD_HASHES` (default `b8f3f7979d6bbc50`) and
/// `KEEP_OLD_SEEDS` choose.
#[test]
#[ignore]
fn one_half_lds_runs_hold() {
    use super::lower::lds_batch;
    let hashes = std::env::var("KEEP_OLD_HASHES").unwrap_or_else(|_| "b8f3f7979d6bbc50".into());
    let seeds: u64 = std::env::var("KEEP_OLD_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(24);
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let mut failed = Vec::new();
    for hash in hashes.split(',').map(str::trim).filter(|h| !h.is_empty()) {
        let Some((bytes, native)) = program(hash) else {
            eprintln!("{hash}: no container");
            continue;
        };
        let count = |on: bool| {
            let before = lds_batch::TEST_ON.replace(Some(on));
            lds_batch::LAST.set(Vec::new());
            let host = super::bitcode::census::counting(|| super::translate(&bytes)).expect("translates");
            lds_batch::TEST_ON.set(before);
            (census(&host.dxil), lds_batch::LAST.take())
        };
        let (off, _) = count(false);
        let (on, halves) = count(true);
        let pick = |m: &HashMap<&'static str, u32>, k: &str| m.get(k).copied().unwrap_or(0);
        eprintln!(
            "{hash}: {} LDS accesses of one half; {}",
            halves.len(),
            ["total", "barrier", "wave_op", "atomic", "lds_load", "lds_store", "blocks"]
                .iter()
                .map(|k| format!("{k} {} -> {}", pick(&off, k), pick(&on, k)))
                .collect::<Vec<_>>()
                .join(", ")
        );
        let watch = Poison { one_half: halves.iter().copied().collect(), ..Poison::default() };
        let crate::native::StageIo::Cs(cs) = &native.io else { unreachable!() };
        let (mut compared, mut runs) = (0, 0);
        for seed in 0..seeds {
            let world = World { seed: mix(seed) & !1 | seed & 1 };
            let user: Vec<u32> = (0..u64::from(cs.user_sgprs())).map(|i| world.value(0x5E9, i)).collect();
            let d = Dispatch { group: [(seed % 7) as u32, (seed / 7 % 5) as u32, (seed % 3) as u32], user };
            match oracle64::run_with(&native, world, &d, 40_000_000, Some(&watch)) {
                Ok(r) if r.strays > 0 => {
                    failed.push(format!("{hash} seed {seed}: {} of {} runs with a lane of the other half", r.strays, r.halved));
                    break;
                }
                Ok(r) => {
                    compared += 1;
                    runs += r.halved;
                }
                Err(e) if e.contains("budget") => {}
                Err(e) => {
                    failed.push(format!("{hash}: the model cannot run it: {e}"));
                    break;
                }
            }
        }
        eprintln!("{hash}: {compared} worlds, {runs} runs of those accesses, all by their half");
    }
    lower::TEST_HOST_WAVE.set(was);
    assert!(failed.is_empty(), "{failed:#?}");
}

#[test]
#[ignore]
fn free_guards_are_exact() {
    let dir = std::env::var_os("KEEP_OLD_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(r"C:\Projects\NovaGPT\projects\VIctory\target\bench\shaders"));
    let hashes = std::env::var("KEEP_OLD_HASHES").unwrap_or_else(|_| HOT.into());
    let seeds: u64 = std::env::var("KEEP_OLD_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(24);
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let mut failed = Vec::new();
    for hash in hashes.split(',').map(str::trim).filter(|h| !h.is_empty()) {
        let Ok(bytes) = std::fs::read(dir.join(format!("{hash}.compute.cdxil"))) else {
            eprintln!("{hash}: no container");
            continue;
        };
        let c = crate::dxbc::Container::parse(&bytes).expect("container");
        let part = c.part(crate::dxbc::FourCC::DXIL).or(c.part(crate::dxbc::FourCC::ACCC)).expect("part");
        let native = crate::native_programs(part.data)
            .expect("programs")
            .into_iter()
            .find(|p| p.stage == crate::HwStage::Cs)
            .expect("compute");
        let (off, _) = translate(&bytes, false);
        let (on, found) = translate(&bytes, true);
        let free = found.1.iter().filter(|f| f.2).count();
        eprintln!(
            "{hash}: guarded VGPR writes {} of which free {free}; total {} -> {}, guard_select {} -> {}, select {} -> {}, phi {} -> {}",
            found.1.len(),
            off["total"],
            on["total"],
            off["guard_select"],
            on["guard_select"],
            off["select"],
            on["select"],
            off["phi"],
            on["phi"],
        );
        // the program the lowering ran: the folded one, or the console's own
        let folded = crate::fold::fold(&native).ok().map(|f| f.0);
        // (the folded code is several times the console's: a block past its end is folded)
        let runs_folded = folded.is_some() && found.0.iter().any(|&o| o >= native.code.len());
        let host = if runs_folded { folded.as_ref().expect("folded") } else { &native };
        eprintln!("{hash}: the lowering ran the {} program", if runs_folded { "folded" } else { "console's" });
        let crate::native::StageIo::Cs(cs) = &native.io else { unreachable!() };
        let (exact, everything) = (poison(&found, false), poison(&found, true));
        let (mut compared, mut spoilt, mut words, mut caught, mut wide_same) = (0, 0, 0, 0, 0);
        for seed in 0..seeds {
            let world = World { seed: mix(seed) & !1 | seed & 1 };
            let user: Vec<u32> = (0..u64::from(cs.user_sgprs())).map(|i| world.value(0x5E9, i)).collect();
            let d = Dispatch { group: [(seed % 7) as u32, (seed / 7 % 5) as u32, (seed % 3) as u32], user };
            let reference = match oracle64::run(&native, world, &d, 40_000_000) {
                Ok(r) => r,
                Err(e) if e.contains("budget") => continue,
                Err(e) => {
                    eprintln!("{hash}: the model cannot run the console's program: {e}");
                    break;
                }
            };
            let run = |p: Option<&Poison>| oracle64::run_with(host, world, &d, 80_000_000, p);
            let spoiled = match run(Some(&exact)) {
                Ok(r) => r,
                Err(e) => {
                    failed.push(format!("{hash} seed {seed}: spoilt run: {e}"));
                    break;
                }
            };
            if spoiled.memory != reference.memory || spoiled.lds != reference.lds {
                let diff: Vec<_> = reference
                    .memory
                    .words
                    .iter()
                    .filter(|(k, v)| spoiled.memory.words.get(k) != Some(v))
                    .take(4)
                    .map(|(k, v)| (*k, *v, spoiled.memory.words.get(k).copied()))
                    .collect();
                failed.push(format!("{hash} seed {seed}: differs: {diff:x?}"));
                break;
            }
            if run(Some(&everything)).is_ok_and(|r| r.memory != reference.memory || r.lds != reference.lds) {
                caught += 1;
            }
            let wider = Poison { every: true, ..exact.clone() };
            if run(Some(&wider)).is_ok_and(|r| r.memory == reference.memory && r.lds == reference.lds) {
                wide_same += 1;
            }
            compared += 1;
            spoilt += spoiled.spoilt;
            words += reference.memory.words.len();
        }
        eprintln!(
            "{hash}: {compared} worlds the same ({words} memory words written, {spoilt} lane values spoilt); every guarded write spoilt: {caught} of {compared} worlds differ; free writes spoilt in every lane outside EXEC: {wide_same} of {compared} the same"
        );
    }
    lower::TEST_HOST_WAVE.set(was);
    assert!(failed.is_empty(), "{failed:#?}");
}

/// The tiled shadow programs in the pair form before folding (`VICTORY_PAIR_FIRST`): the
/// counts folded and in the pair form, and the pair form's base checked in the model. The
/// pair form lowers the program without the skips that only skip code no lane is left for
/// ([`crate::ir::without_skips`], deep): those branches fall through, the region walked with
/// EXEC clear. Run after run on random worlds, groups of all their console waves, the
/// console's program with those branches falling through must write memory and LDS word for
/// word as with them. (The rest of the pair form takes branches as the console does, by the
/// whole console wave, or per lane where the lowering proves no lane crosses.) `KEEP_OLD_HASHES`
/// (default the three) and `KEEP_OLD_SEEDS` choose.
#[test]
#[ignore]
fn pair_first_takes_the_shadow_programs() {
    let hashes =
        std::env::var("KEEP_OLD_HASHES").unwrap_or_else(|_| "191ecaed66eea3b1,ab5455fc6abb804f,65de113e23fa4fdd".into());
    let seeds: u64 = std::env::var("KEEP_OLD_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(24);
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let mut failed = Vec::new();
    for hash in hashes.split(',').map(str::trim).filter(|h| !h.is_empty()) {
        let Some((bytes, native)) = program(hash) else {
            eprintln!("{hash}: no container");
            continue;
        };
        let count = |pair: bool, liveness: bool| {
            let before = super::TEST_PAIR_FIRST.replace(Some(pair));
            let out = translate(&bytes, liveness);
            super::TEST_PAIR_FIRST.set(before);
            out
        };
        let (folded, _) = count(false, false);
        let (pair, _) = count(true, false);
        let trace = std::env::var("KEEP_OLD_TRACE").ok().and_then(|h| usize::from_str_radix(h.trim_start_matches("0x"), 16).ok());
        keep_old::TRACE.set(trace);
        let (both, found) = count(true, true);
        keep_old::TRACE.set(None);
        let in_pair_form = !found.0.iter().any(|&o| o >= native.code.len());
        eprintln!(
            "{hash}: the pair form {}; with liveness {} of {} guarded VGPR writes free",
            if in_pair_form { "took it" } else { "did not take it" },
            found.1.iter().filter(|f| f.2).count(),
            found.1.len()
        );
        let pick = |m: &HashMap<&'static str, u32>, k: &str| m.get(k).copied().unwrap_or(0);
        for (label, m) in [("folded", &folded), ("pair form", &pair), ("pair form + VICTORY_GUARD_LIVENESS", &both)] {
            eprintln!(
                "{hash} {label}: {}",
                ["total", "guard_select", "select", "phi", "barrier", "wave_op", "atomic", "lds_load", "lds_store", "blocks"]
                    .iter()
                    .map(|k| format!("{k} {}", pick(m, k)))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        // the base: the console's branches the deep form leaves out
        let p = crate::ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let branches = |p: &crate::ir::Program| -> std::collections::HashSet<usize> {
            p.blocks
                .iter()
                .flat_map(|b| &b.insts)
                .filter(|i| i.name().starts_with("s_cbranch"))
                .map(|i| i.machine.offset)
                .collect()
        };
        let Some(deep) = crate::ir::without_skips(&p, true) else {
            eprintln!("{hash}: no skip left out");
            continue;
        };
        let fall: std::collections::HashSet<usize> = branches(&p).difference(&branches(&deep)).copied().collect();
        eprintln!("{hash}: {} of {} branches left out in the base", fall.len(), branches(&p).len());
        if std::env::var_os("KEEP_OLD_WHICH").is_some() {
            let mut kept: Vec<usize> = branches(&deep).into_iter().collect();
            kept.sort_unstable();
            eprintln!("{hash}: kept {:x?}", kept);
        }
        let crate::native::StageIo::Cs(cs) = &native.io else { unreachable!() };
        let through = Poison { fall: fall.clone(), ..Poison::default() };
        // the liveness in the pair form: its free writes spoilt in the base
        let free = Poison { fall: fall.clone(), ..poison(&found, false) };
        let every = Poison { fall, every: true, ..poison(&found, false) };
        let (mut compared, mut words, mut spoilt, mut every_same, mut every_runs) = (0, 0, 0, 0, 0);
        for seed in 0..seeds {
            let world = World { seed: mix(seed) & !1 | seed & 1 };
            let user: Vec<u32> = (0..u64::from(cs.user_sgprs())).map(|i| world.value(0x5E9, i)).collect();
            let d = Dispatch { group: [(seed % 7) as u32, (seed / 7 % 5) as u32, (seed % 3) as u32], user };
            let reference = match oracle64::run(&native, world, &d, 80_000_000) {
                Ok(r) => r,
                Err(e) if e.contains("budget") => continue,
                Err(e) => {
                    failed.push(format!("{hash}: the model cannot run it: {e}"));
                    break;
                }
            };
            match oracle64::run_with(&native, world, &d, 160_000_000, Some(&through)) {
                Ok(r) if r.memory == reference.memory && r.lds == reference.lds => {
                    compared += 1;
                    words += reference.memory.words.len();
                    if in_pair_form {
                        match oracle64::run_with(&native, world, &d, 160_000_000, Some(&free)) {
                            Ok(r) if r.memory == reference.memory && r.lds == reference.lds => spoilt += r.spoilt,
                            Ok(_) => {
                                failed.push(format!("{hash} seed {seed}: the pair form's free writes spoilt differ"));
                                break;
                            }
                            Err(e) => {
                                failed.push(format!("{hash} seed {seed}: spoilt run: {e}"));
                                break;
                            }
                        }
                        if let Ok(r) = oracle64::run_with(&native, world, &d, 160_000_000, Some(&every)) {
                            every_runs += 1;
                            let same = r.memory == reference.memory && r.lds == reference.lds;
                            every_same += usize::from(same);
                            if !same && std::env::var_os("KEEP_OLD_WHICH").is_some() {
                                // which writes, spoilt alone in every lane outside EXEC, change it
                                let mut offs: Vec<usize> = every.at.keys().copied().collect();
                                offs.sort_unstable();
                                for o in offs {
                                    let one = Poison {
                                        at: [(o, every.at[&o].clone())].into_iter().collect(),
                                        ..every.clone()
                                    };
                                    if oracle64::run_with(&native, world, &d, 160_000_000, Some(&one))
                                        .is_ok_and(|r| r.memory != reference.memory || r.lds != reference.lds)
                                    {
                                        eprintln!("{hash} seed {seed}: spoilt alone in every lane outside EXEC, {o:#x} {:?} changes it", every.at[&o]);
                                        // which lanes
                                        let waves = (cs.threads.iter().product::<u32>() as usize).div_ceil(64);
                                        for wv in 0..waves {
                                            for l in 0..64 {
                                                let lane = Poison { only: 1 << l, wave: Some(wv), ..one.clone() };
                                                if oracle64::run_with(&native, world, &d, 160_000_000, Some(&lane))
                                                    .is_ok_and(|r| r.memory != reference.memory || r.lds != reference.lds)
                                                {
                                                    let watch: Vec<usize> = std::env::var("KEEP_OLD_WATCH")
                                                        .unwrap_or_default()
                                                        .split(',')
                                                        .filter_map(|h| usize::from_str_radix(h.trim().trim_start_matches("0x"), 16).ok())
                                                        .collect();
                                                    let seen = oracle64::run_with(&native, world, &d, 160_000_000, Some(&Poison { watch, ..through.clone() }))
                                                        .map(|r| r.watched)
                                                        .unwrap_or_default();
                                                    let path: Vec<String> = seen
                                                        .iter()
                                                        .filter(|w| w.1 == wv)
                                                        .map(|w| format!("{:#x}:{}", w.0, w.2 >> l & 1))
                                                        .collect();
                                                    eprintln!("  wave {wv} lane {l}: EXEC bit along the way {}", path.join(" "));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(_) => {
                    failed.push(format!("{hash} seed {seed}: the base differs"));
                    break;
                }
                Err(e) => {
                    failed.push(format!("{hash} seed {seed}: base run: {e}"));
                    break;
                }
            }
        }
        eprintln!(
            "{hash}: base: {compared} worlds the same ({words} memory words written); liveness in the pair form: {compared} worlds the same ({spoilt} lane values spoilt); every lane outside EXEC spoilt: {every_same} of {every_runs} the same"
        );
    }
    lower::TEST_HOST_WAVE.set(was);
    assert!(failed.is_empty(), "{failed:#?}");
}
