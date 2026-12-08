//! Offline inspection and component replays over the recorder's own wire format.

use super::{play, wire::*};
use anyhow::{Context, Result, ensure};
use std::collections::{BTreeSet, HashMap};
use std::hint::black_box;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

fn load(folder: &Path) -> Result<Frame> {
    Frame::read(&play::find(folder)?.join("frame.bin"))
}

fn visits(cmd: &Cmd, reads: &mut BTreeSet<u32>, writes: &mut BTreeSet<u32>) {
    let location = |loc: &Loc| match loc {
        Loc::Sub { res, .. } | Loc::Placed { res, .. } => *res,
    };
    match cmd {
        Cmd::CopyBuffer { dst, src, .. }
        | Cmd::CopyResource { dst, src }
        | Cmd::Resolve { dst, src, .. }
        | Cmd::ResolveRegion { dst, src, .. } => {
            reads.insert(*src);
            writes.insert(*dst);
        }
        Cmd::CopyTexture { dst, src, .. } => {
            reads.insert(location(src));
            writes.insert(location(dst));
        }
        Cmd::ResolveQuery { dst, .. } | Cmd::Discard { res: dst, .. } => {
            writes.insert(*dst);
        }
        Cmd::ClearDepth { view, .. }
        | Cmd::ClearTarget { view, .. }
        | Cmd::ClearUavFloat { view, .. }
        | Cmd::ClearUavUint { view, .. } => {
            writes.insert(view.res);
        }
        Cmd::Indirect { args, count, .. } => {
            reads.extend([*args, *count]);
        }
        Cmd::IndexBuffer {
            view: Some((Va::At { res, .. }, _, _)),
        } => {
            reads.insert(*res);
        }
        Cmd::RootView {
            va: Va::At { res, .. },
            kind,
            ..
        } if *kind != slot::UAV => {
            reads.insert(*res);
        }
        Cmd::VertexBuffers {
            views: Some(views), ..
        } => {
            reads.extend(views.iter().filter_map(|(va, _, _)| match va {
                Va::At { res, .. } => Some(*res),
                _ => None,
            }));
        }
        _ => {}
    }
}

pub fn workload(folder: &Path, out: &mut impl Write) -> Result<()> {
    let frame = load(folder)?;
    writeln!(out, "victory-workload\t1")?;
    for (name, count) in [
        ("resources", frame.resources.len()),
        ("descriptor_heaps", frame.descriptor_heaps.len()),
        ("pipelines", frame.pipelines.len()),
        ("shader_blobs", frame.codes.len()),
        ("submissions", frame.submits.len()),
        ("presents", frame.presents.len()),
    ] {
        writeln!(out, "count\t{name}\t{count}")?;
    }
    for resource in &frame.resources {
        writeln!(
            out,
            "resource\t{}\t{}\t{}",
            resource.id, resource.desc.dimension, resource.desc.width
        )?;
    }
    for heap in &frame.descriptor_heaps {
        writeln!(
            out,
            "heap\t{}\t{}\t{}",
            heap.id,
            heap.count,
            heap.runs.len()
        )?;
    }
    for (n, submit) in frame.submits.iter().enumerate() {
        writeln!(
            out,
            "submit\t{n}\t{}\t{}\t{}",
            submit.frame,
            submit.lists.len(),
            submit.views.len()
        )?;
        for delta in &submit.deltas {
            writeln!(
                out,
                "delta\t{n}\t{}\t{}\t{}\t{}",
                delta.res, delta.at, delta.len, delta.file
            )?;
        }
        for (heap, index, slot) in &submit.views {
            writeln!(
                out,
                "view\t{n}\t{heap}\t{index}\t{}\t{}",
                slot.kind, slot.res
            )?;
        }
        for (ordinal, &list) in submit.lists.iter().enumerate() {
            if list == MISSING {
                writeln!(out, "missing\t{n}\t{ordinal}")?;
                continue;
            }
            let list = frame
                .lists
                .get(list as usize)
                .context("recorded list index")?;
            let cmds = Cmd::all(&list.commands.0)?;
            let (mut reads, mut writes) = (BTreeSet::new(), BTreeSet::new());
            writeln!(out, "list\t{n}\t{ordinal}\t{}\t{}", list.kind, cmds.len())?;
            for cmd in &cmds {
                visits(cmd, &mut reads, &mut writes);
                match cmd {
                    Cmd::Pipeline { pso } => writeln!(out, "pso\t{n}\t{ordinal}\t{pso}")?,
                    Cmd::Table { heap, slot, .. } => {
                        writeln!(out, "table\t{n}\t{ordinal}\t{heap}\t{slot}")?
                    }
                    _ => {}
                }
            }
            for (access, resources) in [("read", reads), ("write", writes)] {
                for resource in resources.into_iter().filter(|&id| id != NONE) {
                    writeln!(out, "access\t{n}\t{ordinal}\t{access}\t{resource}")?;
                }
            }
        }
    }
    Ok(())
}

fn plan(input: &[Delta], output: &mut Vec<Delta>, merge: bool) {
    output.clear();
    for d in input {
        if merge
            && let Some(last) = output.last_mut()
            && last.res == d.res
            && last.at.checked_add(last.len) == Some(d.at)
            && last.file.checked_add(last.len) == Some(d.file)
            && let Some(len) = last.len.checked_add(d.len)
        {
            last.len = len;
        } else {
            output.push(d.clone());
        }
    }
}

fn equivalent(input: &[Delta], output: &[Delta]) -> bool {
    let mut remaining = input;
    for d in output {
        let mut consumed = 0u64;
        loop {
            let Some((next, rest)) = remaining.split_first() else {
                return false;
            };
            if next.res != d.res
                || d.at.checked_add(consumed) != Some(next.at)
                || d.file.checked_add(consumed) != Some(next.file)
            {
                return false;
            }
            let Some(total) = consumed
                .checked_add(next.len)
                .filter(|&total| total <= d.len)
            else {
                return false;
            };
            consumed = total;
            remaining = rest;
            if consumed == d.len {
                break;
            }
        }
    }
    remaining.is_empty()
}

fn pair(
    out: &mut impl Write,
    name: &str,
    pairs: u32,
    repeats: u32,
    control: bool,
    mut run: impl FnMut(bool),
) -> Result<()> {
    for candidate in [false, true] {
        for _ in 0..repeats {
            run(candidate && !control);
        }
    }
    for index in 0..pairs {
        let mut times = [0.0; 2];
        let first = index % 2 == 1;
        for candidate in [first, !first] {
            let start = Instant::now();
            for _ in 0..repeats {
                run(candidate && !control);
            }
            times[usize::from(candidate)] = start.elapsed().as_nanos() as f64 / f64::from(repeats);
        }
        writeln!(
            out,
            "pair\t{name}\t{index}\t{:.1}\t{:.1}",
            times[0], times[1]
        )?;
    }
    Ok(())
}

pub fn component_bench(
    folder: &Path,
    pairs: u32,
    repeats: u32,
    control: bool,
    out: &mut impl Write,
) -> Result<()> {
    ensure!(
        pairs > 0 && repeats > 0,
        "positive pairs and repetitions required"
    );
    let frame = load(folder)?;
    writeln!(out, "victory-component\t1")?;
    writeln!(out, "mode\t{}", if control { "AA" } else { "AB" })?;
    let mut queries = Vec::new();
    let mut accesses = (BTreeSet::new(), BTreeSet::new());
    let mut list_cache = Vec::new();
    for submit in &frame.submits {
        queries.extend(submit.views.iter().map(|(_, _, slot)| slot.res));
        queries.extend(submit.deltas.iter().map(|d| d.res));
        for &index in submit.lists.iter().filter(|&&index| index != MISSING) {
            let list = frame
                .lists
                .get(index as usize)
                .context("recorded list index")?;
            let commands = Cmd::all(&list.commands.0)?;
            for cmd in &commands {
                visits(cmd, &mut accesses.0, &mut accesses.1);
                queries.extend(std::mem::take(&mut accesses.0));
                queries.extend(std::mem::take(&mut accesses.1));
            }
            list_cache.push((&list.commands.0, commands));
        }
    }
    queries.retain(|&id| id != NONE);
    let index: HashMap<u32, usize> = frame
        .resources
        .iter()
        .enumerate()
        .map(|(i, r)| (r.id, i))
        .collect();
    let max = index.keys().copied().max().unwrap_or(0) as usize;
    writeln!(out, "count\tresource_queries\t{}", queries.len())?;
    if !queries.is_empty() && max < 1_048_576 {
        let mut dense = vec![None; max + 1];
        for (&id, &entry) in &index {
            dense[id as usize] = Some(entry);
        }
        let lookup = |id, candidate| {
            if candidate {
                dense.get(id as usize).copied().flatten()
            } else {
                index.get(&id).copied()
            }
        };
        ensure!(
            queries
                .iter()
                .all(|&id| lookup(id, false) == lookup(id, true)),
            "resource lookup mismatch"
        );
        pair(
            out,
            "resource_lookup",
            pairs,
            repeats,
            control,
            |candidate| {
                for &id in black_box(&queries) {
                    black_box(lookup(id, candidate));
                }
            },
        )?;
    }
    let mut output = Vec::new();
    let (mut input_count, mut merged_count, mut bytes) = (0, 0, 0u128);
    for submit in &frame.submits {
        plan(&submit.deltas, &mut output, true);
        ensure!(
            equivalent(&submit.deltas, &output),
            "transfer ranges changed"
        );
        input_count += submit.deltas.len();
        merged_count += output.len();
        bytes += submit
            .deltas
            .iter()
            .map(|d| u128::from(d.len))
            .sum::<u128>();
    }
    writeln!(
        out,
        "count\tdelta_ranges\t{input_count}\ncount\tmerged_ranges\t{merged_count}\ncount\tdelta_bytes\t{bytes}"
    )?;
    if input_count > 0 {
        pair(
            out,
            "transfer_planning",
            pairs,
            repeats,
            control,
            |candidate| {
                for submit in black_box(&frame.submits) {
                    plan(&submit.deltas, &mut output, candidate);
                    black_box(&output);
                }
            },
        )?;
    }
    if !list_cache.is_empty() {
        let commands = list_cache.iter().map(|(_, cmds)| cmds.len()).sum::<usize>();
        writeln!(out, "count\tdecoded_commands\t{commands}")?;
        pair(
            out,
            "command_decode",
            pairs,
            repeats.min(3),
            control,
            |candidate| {
                for (input, cached) in black_box(&list_cache) {
                    if candidate {
                        black_box(cached.as_slice());
                    } else {
                        // This exact snapshot was decoded during setup.
                        black_box(Cmd::all(input).expect("validated commands"));
                    }
                }
            },
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transfer_plan_keeps_file_order_and_resource_boundaries() {
        let delta = |res, at, file| Delta {
            res,
            at,
            file,
            len: 8,
        };
        let input = [
            delta(1, 0, 10),
            delta(1, 8, 18),
            delta(1, 16, 50),
            delta(2, 24, 58),
        ];
        let mut output = Vec::new();
        plan(&input, &mut output, true);
        assert_eq!(output.iter().map(|d| d.len).collect::<Vec<_>>(), [16, 8, 8]);
        assert!(equivalent(&input, &output));
        output[0].file += 1;
        assert!(!equivalent(&input, &output));
    }
}
