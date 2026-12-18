//! Static selector programs for integer RAW address chains. A recording
//! specialises their view indices and first byte offsets, and the submitter
//! supplies the exact views before GPU execution.

use super::{HeapIndex, HeapRead, IndexOp, RawSelectorInput, RecordWordGuard, raw_record_span};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RawChainAddress {
    pub input_mask: u32,
    pub excluded: Option<u32>,
    pub scale: u32,
    pub add: u32,
    pub output_mask: u32,
    pub add_after_mask: u32,
}

impl RawChainAddress {
    pub fn offset(self, value: u32) -> Option<u32> {
        let value = value & self.input_mask;
        (self.excluded != Some(value)).then(|| {
            (value.wrapping_mul(self.scale).wrapping_add(self.add) & self.output_mask).wrapping_add(self.add_after_mask)
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RawChainBound {
    pub bias: u32,
    pub limit: u32,
    pub tail: u32,
}

impl RawChainBound {
    pub fn maximum(self) -> u32 { self.limit + self.tail }

    pub fn count(self, value: u32) -> u32 { value.wrapping_add(self.bias).min(self.limit) + self.tail }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawChain {
    pub first: u32,
    pub second: u32,
    pub offsets: Vec<u32>,
    pub address: RawChainAddress,
    pub bound: Option<RawChainBound>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RawPathStep {
    pub view: u32,
    pub address: RawChainAddress,
    pub bound: Option<RawChainBound>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawPath {
    pub first: u32,
    pub offsets: Vec<u32>,
    pub steps: Vec<RawPathStep>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawRecordScan {
    pub view: u32,
    pub field: u32,
    pub stride: u32,
    pub guards: Vec<RecordWordGuard>,
    pub records: Option<u32>,
}

impl RawRecordScan {
    pub fn record_count(&self, bytes: u32) -> Option<u32> {
        raw_record_span(self.field, self.stride, self.records, bytes).map(|(inside, _)| inside)
    }
}

/// One immutable analysis for an emitted stage or a linked raster pair.
pub struct HeapPlan {
    reads: Vec<HeapRead>,
    programs: Vec<ReadPrograms>,
}

struct ReadPrograms {
    index: Vec<Program>,
    condition: Vec<Program>,
    gpu_condition: Vec<Program>,
    scans: Vec<RecordProgram>,
}

#[derive(PartialEq, Eq)]
struct RecordProgram {
    view: HeapIndex,
    origin: HeapIndex,
    stride: u32,
    records: Option<u32>,
    guards: Vec<RecordWordGuard>,
}

#[derive(PartialEq, Eq)]
struct Program {
    first: HeapIndex,
    offset: HeapIndex,
    steps: Vec<Step>,
}

#[derive(Clone, PartialEq, Eq)]
struct Step {
    view: HeapIndex,
    address: RawChainAddress,
    bound: Option<RawChainBound>,
}

// Each lane runs a bounded amount of work. Paths above this length still
// contribute bounded fragments, each admitted against its actual first input.
const MAX_HOPS: usize = 8;

impl HeapPlan {
    pub fn new(reads: Vec<HeapRead>) -> Self {
        let programs = reads.iter().map(|read| {
            let compile = |test: Option<&(HeapIndex, bool)>| test.map_or_else(Vec::new, |(test, _)| test.programs());
            let mut scans = Vec::new();
            read.index.collect_record_programs(&mut scans);
            for (test, _) in read.condition.iter().chain(&read.gpu_condition) {
                test.collect_record_programs(&mut scans);
            }
            ReadPrograms {
                index: read.index.programs(),
                condition: compile(read.condition.as_ref()),
                gpu_condition: compile(read.gpu_condition.as_ref()),
                scans,
            }
        }).collect();
        Self { reads, programs }
    }

    pub fn reads(&self) -> &[HeapRead] { &self.reads }

    /// Gather fields of a ready, statically bounded RAW view. The consumer
    /// still runs ordinary selector admission with the actual branch inputs.
    pub fn raw_record_scans(&self, user: &[u32], gpu: bool, mut fetch: impl FnMut(RawSelectorInput) -> Option<u32>) -> Vec<RawRecordScan> {
        let mut scans = Vec::new();
        for (read, programs) in self.reads.iter().zip(&self.programs) {
            if read.is_used_with(user, gpu, &mut fetch) == Some(false) { continue }
            for program in &programs.scans {
                let Some(view) = program.view.evaluate_inner(user, &mut fetch) else { continue };
                let Some(field) = program.origin.evaluate_inner(user, &mut fetch).and_then(|origin| origin.checked_rem(program.stride)) else { continue };
                if !field.is_multiple_of(4) { continue }
                let scan = RawRecordScan { view, field, stride: program.stride, guards: program.guards.clone(), records: program.records };
                if !scans.contains(&scan) { scans.push(scan); }
            }
        }
        scans
    }

    pub fn raw_paths(
        &self, user: &[u32], gpu: bool, mut fetch: impl FnMut(RawSelectorInput) -> Option<u32>,
    ) -> Vec<RawPath> {
        let mut paths = Vec::new();
        for (read, programs) in self.reads.iter().zip(&self.programs) {
            let programs = match read.is_used_with(user, gpu, &mut fetch) {
                Some(true) => &programs.index,
                Some(false) => continue,
                None if read.condition.is_some() => &programs.condition,
                None if gpu => &programs.gpu_condition,
                None => continue,
            };
            for program in programs {
                if let Some(path) = program.bind(user, &mut fetch, false)
                    && !paths.contains(&path)
                {
                    paths.push(path);
                }
            }
        }
        paths
    }

    /// Bind index paths behind an unresolved GPU condition. The caller must
    /// confine these extra reads to separately retained, already prepared
    /// read-only views. The result is a candidate observation until the
    /// ordinary condition and exact source have been established.
    pub fn conditional_raw_paths(
        &self, user: &[u32], gpu: bool, mut fetch: impl FnMut(RawSelectorInput) -> Option<u32>,
    ) -> Vec<RawPath> {
        let mut paths = Vec::new();
        for (read, programs) in self.reads.iter().zip(&self.programs) {
            if read.is_used_with(user, gpu, &mut fetch).is_some() { continue; }
            for program in &programs.index {
                if let Some(path) = program.bind(user, &mut fetch, true)
                    && !paths.contains(&path)
                {
                    paths.push(path);
                }
            }
        }
        paths
    }
}

impl Program {
    fn bind(&self, user: &[u32], fetch: &mut dyn FnMut(RawSelectorInput) -> Option<u32>, direct: bool) -> Option<RawPath> {
        if self.steps.is_empty() && !direct { return None; }
        let first = self.first.evaluate_inner(user, fetch)?;
        let offsets = starting_offsets(&self.offset, first, user, fetch)?;
        let mut steps = Vec::with_capacity(self.steps.len());
        // A terminal view may itself depend on CPU data that is not ready.
        // The preceding steps are still useful and have their own leases.
        for step in &self.steps {
            let Some(view) = step.view.evaluate_inner(user, fetch) else { break; };
            steps.push(RawPathStep { view, address: step.address, bound: step.bound });
        }
        (!steps.is_empty() || self.steps.is_empty()).then_some(RawPath { first, offsets, steps })
    }
}

impl HeapRead {
    /// Return chains whose descriptor indices and first byte offsets are
    /// already proven. Later reads still go through the normal admission
    /// evaluator, including conditions and candidate budgets.
    pub fn raw_chains(
        &self, user: &[u32], gpu: bool, mut fetch: impl FnMut(RawSelectorInput) -> Option<u32>,
        out: &mut Vec<RawChain>,
    ) {
        if self.selector_rounds(gpu) >= 2 && self.is_used_with(user, gpu, &mut fetch) != Some(false) {
            self.index.collect_chains(user, &mut fetch, out);
        }
    }
}

impl HeapIndex {
    fn collect_record_programs(&self, out: &mut Vec<RecordProgram>) {
        use IndexOp::*;
        for op in &self.0 {
            match op {
                RawDword { descriptor, byte_offset, constant, guard } => {
                    if !constant && let [RawViewOffset { origin, stride, records, guards }] = byte_offset.0.as_slice() {
                        let scan = RecordProgram { view: (**descriptor).clone(), origin: (**origin).clone(),
                            stride: *stride, records: *records, guards: guards.clone() };
                        if !out.contains(&scan) { out.push(scan); }
                    }
                    descriptor.collect_record_programs(out);
                    byte_offset.collect_record_programs(out);
                    if let Some((test, _)) = guard { test.collect_record_programs(out); }
                }
                Choice { test, yes, no } => {
                    for part in [test, yes, no] { part.collect_record_programs(out); }
                }
                MayTake { test, .. } | RawViewOffset { origin: test, .. } => test.collect_record_programs(out),
                _ => {}
            }
        }
    }

    fn programs(&self) -> Vec<Program> {
        let mut programs = Vec::new();
        self.collect_programs(&mut programs);
        programs
    }

    fn collect_programs(&self, out: &mut Vec<Program>) {
        use IndexOp::*;
        for op in &self.0 {
            match op {
                RawDword { descriptor, byte_offset, constant: false, guard: None } => {
                    let direct = Program { first: (**descriptor).clone(), offset: (**byte_offset).clone(), steps: Vec::new() };
                    if !out.contains(&direct) { out.push(direct); }
                    let mut view = descriptor.as_ref();
                    let mut address = byte_offset.as_ref();
                    let mut steps = Vec::new();
                    while let Some((first, offset, arithmetic, bound)) = address.address_step() {
                        // Only the terminal step may fan out or exclude its
                        // input. A predecessor must produce a single DWORD.
                        if !steps.is_empty() && (bound.is_some() || arithmetic.excluded.is_some()) { break; }
                        steps.push(Step { view: view.clone(), address: arithmetic, bound });
                        let program = Program {
                            first: first.clone(), offset: offset.clone(), steps: steps.iter().rev().cloned().collect(),
                        };
                        if !out.contains(&program) { out.push(program); }
                        if steps.len() == MAX_HOPS { break; }
                        view = first;
                        address = offset;
                    }
                    descriptor.collect_programs(out);
                    byte_offset.collect_programs(out);
                }
                RawDword { descriptor, byte_offset, guard, .. } => {
                    descriptor.collect_programs(out);
                    byte_offset.collect_programs(out);
                    if let Some((test, _)) = guard { test.collect_programs(out); }
                }
                Choice { test, yes, no } => {
                    test.collect_programs(out);
                    yes.collect_programs(out);
                    no.collect_programs(out);
                }
                MayTake { test, .. } => test.collect_programs(out),
                _ => {}
            }
        }
    }

    fn collect_chains(
        &self, user: &[u32], fetch: &mut dyn FnMut(RawSelectorInput) -> Option<u32>, out: &mut Vec<RawChain>,
    ) {
        use IndexOp::*;
        for op in &self.0 {
            match op {
                RawDword { descriptor, byte_offset, constant: false, guard: None } => {
                    if let Some(chain) = byte_offset.chain(descriptor, user, fetch) {
                        if !out.contains(&chain) { out.push(chain); }
                    } else {
                        byte_offset.collect_chains(user, fetch, out);
                    }
                }
                Choice { test, yes, no } => {
                    if let Some((zero, nonzero)) = test.possible_edges(user, fetch) {
                        if nonzero { yes.collect_chains(user, fetch, out); }
                        if zero { no.collect_chains(user, fetch, out); }
                    }
                }
                _ => {}
            }
        }
    }

    fn chain(
        &self, second: &HeapIndex, user: &[u32], fetch: &mut dyn FnMut(RawSelectorInput) -> Option<u32>,
    ) -> Option<RawChain> {
        let (descriptor, byte_offset, address, bound) = self.address_step()?;
        let first = descriptor.evaluate_inner(user, fetch)?;
        let second = second.evaluate_inner(user, fetch)?;
        let offsets = starting_offsets(byte_offset, first, user, fetch)?;
        Some(RawChain { first, second, offsets, address, bound })
    }

    fn address_step(&self) -> Option<(&HeapIndex, &HeapIndex, RawChainAddress, Option<RawChainBound>)> {
        use IndexOp::*;
        let (load, input_mask, rest) = match &self.0[..] {
            [Constant(mask), load @ RawDword { .. }, And, rest @ ..]
            | [load @ RawDword { .. }, Constant(mask), And, rest @ ..] => (load, *mask, rest),
            [load @ RawDword { .. }, rest @ ..] => (load, u32::MAX, rest),
            _ => return None,
        };
        let RawDword { descriptor, byte_offset, constant: false, guard: None } = load else { return None };
        let (bound, rest) = match rest {
            [Constant(bias), Add, Constant(limit), UMin, Constant(tail), Add, Below, rest @ ..] if input_mask == u32::MAX => {
                let maximum = limit.checked_add(*tail)?;
                if maximum == 0 || maximum > 256 { return None; }
                (Some(RawChainBound { bias: *bias, limit: *limit, tail: *tail }), rest)
            }
            _ => (None, rest),
        };
        let (excluded, rest) = match rest {
            [Exclude(value), rest @ ..] => (Some(*value), rest),
            _ => (None, rest),
        };
        let (scale, rest) = match rest {
            [Constant(scale), Mul, rest @ ..] => (*scale, rest),
            [Constant(shift), Shl, rest @ ..] => (1u32.checked_shl(*shift)?, rest),
            _ => (1, rest),
        };
        let (add, rest) = match rest {
            [Constant(add), Add, rest @ ..] => (*add, rest),
            [Constant(sub), Sub, rest @ ..] => (sub.wrapping_neg(), rest),
            _ => (0, rest),
        };
        let (output_mask, add_after_mask) = match rest {
            [] => (u32::MAX, 0),
            [Constant(mask), And] => (*mask, 0),
            [Constant(mask), And, Constant(tail), Add] => (*mask, *tail),
            _ => return None,
        };
        if add_after_mask & 3 != 0 || output_mask & 3 != 0 && (scale | add) & 3 != 0 { return None; }
        Some((descriptor, byte_offset,
            RawChainAddress { input_mask, excluded, scale, add, output_mask, add_after_mask }, bound))
    }
}

fn starting_offsets(
    index: &HeapIndex, first: u32, user: &[u32], fetch: &mut dyn FnMut(RawSelectorInput) -> Option<u32>,
) -> Option<Vec<u32>> {
    let offsets = if let [IndexOp::RawViewOffset { stride, records, guards, .. }] = index.0.as_slice() {
        let bytes = fetch(RawSelectorInput::raw_view_bytes(first))?;
        if *stride == 0 || !guards.is_empty()
            || u64::from(bytes.div_ceil(*stride).min(records.unwrap_or(u32::MAX))) > super::MAX_RAW_SELECTOR_WORDS
        {
            return None;
        }
        index.selector_offsets(first, user, fetch)?
    } else {
        vec![index.evaluate_inner(user, fetch)?]
    };
    (!offsets.is_empty() && offsets.iter().all(|offset| offset.is_multiple_of(4))).then_some(offsets)
}

#[test]
fn unresolved_gpu_condition_exposes_independent_raw_programs() {
    let dword = |view, offset| IndexOp::RawDword {
        descriptor: Box::new(HeapIndex(vec![IndexOp::Constant(view)])),
        byte_offset: Box::new(HeapIndex(offset)),
        constant: false,
        guard: None,
    };
    let first = dword(10, vec![IndexOp::Constant(20)]);
    let second = dword(11, vec![first, IndexOp::Constant(4), IndexOp::Mul]);
    let condition = HeapIndex(vec![dword(1, vec![IndexOp::Constant(0)])]);
    let plan = HeapPlan::new(vec![HeapRead {
        kind: super::HeapReadKind::Texture { dimension: 2 },
        index: HeapIndex(vec![second]),
        sparse: true,
        condition: None,
        gpu_condition: Some((condition, true)),
        table_entry: None,
    }]);
    assert!(plan.raw_paths(&[], true, |_| None).is_empty());
    let candidates = plan.conditional_raw_paths(&[], true, |_| None);
    assert!(candidates.iter().any(|path| path.first == 10 && path.offsets == [20]
        && path.steps.len() == 1 && path.steps[0].view == 11 && path.steps[0].address.offset(3) == Some(12)));
    let known = |input: RawSelectorInput| (input.descriptor_index == 1).then_some(0);
    assert!(plan.conditional_raw_paths(&[], true, known).is_empty());
    assert!(plan.raw_paths(&[], true, known).is_empty());
}

#[cfg(test)]
#[test]
#[ignore = "archived pixel container in XORCIST_ARCHIVED_COMPUTE_FIXTURE"]
fn archived_material_uses_fused_raw_addresses() {
    let path = std::env::var_os("XORCIST_ARCHIVED_COMPUTE_FIXTURE").expect("archive directory");
    let guest = std::fs::read(std::path::Path::new(&path).join("7933d968ca095766.cdxil")).expect("material pixel shader");
    let prior = super::super::shader::view_heap_limit();
    super::super::shader::set_view_heap_limit(999_999);
    let raw = super::super::shader::RAW_VIEWS_HERE.replace(Some(0));
    let host = super::super::translate(&guest).expect("translate the original pixel shader");
    let reads = super::prove_with_bounds(&guest, &host, true).expect("bound sparse reads");
    super::super::shader::set_view_heap_limit(prior);
    super::super::shader::RAW_VIEWS_HERE.set(raw);
    let mut user = vec![0; host.user_data_dwords() as usize];
    user[8] = 100 * 32;
    user[9] = 200 * 32;
    let extent = RawSelectorInput::raw_view_bytes(200);
    let fetch = |input| (input == extent).then_some(2 * 84);
    let mut plans = Vec::new();
    for read in &reads { read.raw_chains(&user, true, fetch, &mut plans); }
    assert!(!plans.is_empty());
    assert!(plans.iter().all(|plan| plan.first == 200 && plan.second == 202 && plan.offsets == [68, 152, 236]));
    let mut next: Vec<_> = plans.iter().map(|plan| plan.address.offset(3).expect("material address")).collect();
    next.sort_unstable();
    assert_eq!(next, [96, 100, 104, 108, 112, 116, 120, 124]);
    assert!(plans.iter().all(|plan| plan.address.offset(0x000f_ffff).is_none()));
}

#[test]
#[ignore = "archived mesh container in XORCIST_ARCHIVED_COMPUTE_FIXTURE"]
fn archived_mesh_compiles_three_raw_reads_in_one_program() {
    let path = std::env::var_os("XORCIST_ARCHIVED_COMPUTE_FIXTURE").expect("archive directory");
    let guest = std::fs::read(std::path::Path::new(&path).join("adc5c689b0552cc2.cdxil")).expect("original mesh shader");
    let prior = super::super::shader::view_heap_limit();
    super::super::shader::set_view_heap_limit(999_999);
    let raw = super::super::shader::RAW_VIEWS_HERE.replace(Some(0));
    let host = super::super::translate(&guest).expect("translation");
    let reads = super::prove_with_bounds(&guest, &host, true).expect("bound mesh reads");
    super::super::shader::set_view_heap_limit(prior);
    super::super::shader::RAW_VIEWS_HERE.set(raw);
    let plan = HeapPlan::new(reads);
    let mut user = vec![0; host.user_data_dwords() as usize];
    user[8] = 128 * 32;
    user[9] = 256 * 32;
    let paths = plan.raw_paths(&user, true, |_| None);
    assert!(paths.iter().any(|path| path.first == 259 && path.offsets.contains(&20)
        && path.steps.len() >= 2 && path.steps[0].view == 217 && path.steps[0].address.offset(3) == Some(180)
        && path.steps[1].view == 153 && path.steps[1].address.offset(0x10002) == Some(224)), "{paths:#?}");
}
