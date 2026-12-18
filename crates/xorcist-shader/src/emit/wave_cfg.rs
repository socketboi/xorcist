//! Exact lowering for logical Wave64 compute groups.
//! The paired scheduler uses the translator's structured EXEC SSA and the
//! lowerer's cross-half demands to prove participation at rendezvous sites.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};

use crate::dxbc::{Container, FourCC, u32_at};
use crate::gfx10::{Dpp, Fields, Operand};
use crate::ir::{self, EXEC, Exit, Program, Reg, Value};
use crate::native::{HwStage, NativeProgram, StageIo};
use crate::{ShaderError, io, resource, structure};

use super::{HostShader, emit_program_plain, lower, safe_single_wave_widen};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Native,
    #[cfg(any(test, feature = "diagnostics"))]
    PairedBaseline,
    PairedSelective,
}

#[cfg(any(test, feature = "diagnostics"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Execution {
    Independent,
    NativeWave64,
    PairedWave32,
    FoldedWave32,
}

#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
#[derive(Debug)]
pub struct Report {
    pub shader: HostShader,
    pub width: u32,
    /// Blocks for which the DXIL lowerer requested a common path.
    pub exchange_blocks: Vec<usize>,
    /// Widened guest branches and their immediate postdominators.
    pub widened: Vec<(usize, usize)>,
    pub retired_exchange_fences: usize,
    /// Static lowering sites before DXIL optimisation, independent of dispatch size.
    pub dependencies: Dependencies,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dependencies {
    pub cross_half_exchanges: usize,
    pub group_votes: usize,
    pub lds_meetings: usize,
    pub lane_operations: usize,
}

#[derive(Clone, Copy)]
pub(super) enum Dependency {
    CrossHalfExchange,
    GroupVote,
    LdsMeeting,
    LaneOperation,
}

#[derive(Clone, Copy)]
struct Experiment {
    width: u32,
    adaptive: bool,
    selective: bool,
    single_use: bool,
    elided: usize,
    group_schedule: bool,
    independent_lds: bool,
    dependencies: Dependencies,
}

thread_local! {
    static ACTIVE: Cell<Option<Experiment>> = const { Cell::new(None) };
    static SHARED_WRITES: RefCell<HashMap<Value, bool>> = RefCell::new(HashMap::new());
}

pub(super) fn uses_shared_vgprs() -> bool {
    SHARED_WRITES.with_borrow(|writes| !writes.is_empty())
}

pub(super) fn shared_write_half(value: Value) -> Option<bool> {
    SHARED_WRITES.with_borrow(|writes| writes.get(&value).copied())
}

/// Assign each shared VGPR write to exactly one physical half. Each
/// instruction in this region runs with all host invocations present.
fn shared_writes(
    container: &Container<'_>, native: &NativeProgram, p: &Program, group: u32,
) -> Result<HashMap<Value, bool>, ShaderError> {
    let fspx = container.part(FourCC::DXIL).or(container.part(FourCC::ACCC))
        .filter(|part| part.data.starts_with(b"FSPX"));
    let Some(fspx) = fspx else { return Ok(HashMap::new()) };
    let shared = |reg| matches!(reg, Reg::V(index) if index >= native.vgprs);
    let touched = |inst: &ir::Inst| inst.reads.iter().chain(&inst.writes).any(|&(reg, _)| shared(reg));
    if !p.blocks.iter().flat_map(|b| &b.insts).any(touched) {
        return Ok(HashMap::new());
    }
    if !crate::native::fspx_has_shared_vgprs(fspx.data)? {
        return Err(refused("a VGPR outside the FSPX private allocation"));
    }
    if p.blocks.iter().flat_map(|b| &b.insts).any(|inst| {
        inst.reads.iter().chain(&inst.writes)
            .any(|&(reg, _)| matches!(reg, Reg::V(index) if index >= native.vgprs.saturating_add(8)))
    }) {
        return Err(refused("a VGPR beyond the first shared allocation block"));
    }
    let [block] = p.blocks.as_slice() else { return Err(refused("shared VGPRs outside a straight-line region")); };
    if group != 64 || crate::spill::is_spilled(native) {
        return Err(refused("shared VGPRs require one uncounted Wave64 group"));
    }
    let mut exec_half = None;
    let mut writes = HashMap::new();
    for inst in &block.insts {
        if inst.write(Reg::S(EXEC)).is_some() || inst.write(Reg::S(EXEC + 1)).is_some() {
            exec_half = match &inst.fields {
                Fields::Sop { src, .. } if inst.name() == "s_bfm_b64" => match src.as_slice() {
                    [Operand::Const(160), Operand::Const(128)] => Some(false),
                    [Operand::Const(160), Operand::Const(160)] => Some(true),
                    _ => None,
                },
                _ => None,
            };
        }
        if touched(inst) && !matches!(inst.name(), "v_mov_b32" | "ds_bpermute_b32") {
            return Err(refused("an unproved operation on a shared VGPR"));
        }
        for &(reg, value) in &inst.writes {
            if !shared(reg) { continue; }
            let dpp_half = match &inst.fields {
                Fields::Valu(v) => match v.dpp {
                    Some(Dpp::Row { row_mask: 1..=3, .. }) => Some(false),
                    Some(Dpp::Row { row_mask: 4 | 8 | 12, .. }) => Some(true),
                    _ => None,
                },
                _ => None,
            };
            let upper = dpp_half.or(exec_half).ok_or_else(|| refused("a shared VGPR write may overlap both halves"))?;
            writes.insert(value, upper);
        }
    }
    if writes.is_empty() {
        return Err(refused("no definition of a shared VGPR"));
    }
    Ok(writes)
}

pub(super) fn host_width() -> Option<u32> {
    ACTIVE.get().map(|experiment| experiment.width)
}

pub(super) fn adaptive() -> bool {
    ACTIVE.get().is_some_and(|experiment| experiment.adaptive)
}

pub(super) fn group_schedule() -> bool {
    ACTIVE.get().is_some_and(|experiment| experiment.group_schedule)
}

pub(super) fn independent_lds() -> bool {
    ACTIVE.get().is_some_and(|experiment| experiment.independent_lds)
}

pub(super) fn selective_group_vote() -> bool {
    ACTIVE.get().is_some_and(|experiment| experiment.selective && experiment.group_schedule)
}

pub(super) fn record_dependency(kind: Dependency) {
    if let Some(mut experiment) = ACTIVE.get() {
        let dependencies = &mut experiment.dependencies;
        *match kind {
            Dependency::CrossHalfExchange => &mut dependencies.cross_half_exchanges,
            Dependency::GroupVote => &mut dependencies.group_votes,
            Dependency::LdsMeeting => &mut dependencies.lds_meetings,
            Dependency::LaneOperation => &mut dependencies.lane_operations,
        } += 1;
        ACTIVE.set(Some(experiment));
    }
}

/// Called only after a store/read exchange in uniquely allocated LDS.
pub(super) fn retire_single_use_exchange() -> bool {
    let Some(mut experiment) = ACTIVE.get() else { return false };
    if !experiment.single_use {
        return false;
    }
    experiment.elided += 1;
    ACTIVE.set(Some(experiment));
    true
}

fn refused(what: &'static str) -> ShaderError {
    ShaderError::Unsupported { offset: 0, what }
}

/// An SGPR or SCC written by a nonempty guest EXEC region is visible to
/// the whole wave afterwards. Per-lane phis at the join would otherwise
/// give lanes that skipped the region a stale scalar.
fn scalar_escapes(program: &Program, region: &[bool]) -> bool {
    let scalar = |reg| matches!(reg, Reg::S(0..106) | Reg::Scc);
    let mut defined = HashSet::new();
    for (block, inside) in program.blocks.iter().zip(region) {
        if *inside {
            defined.extend(block.phis.iter().filter(|phi| scalar(phi.reg)).map(|phi| phi.value));
            defined.extend(block.insts.iter().flat_map(|inst| inst.writes.iter())
                .filter(|&&(reg, _)| scalar(reg)).map(|&(_, value)| value));
        }
    }
    program.blocks.iter().zip(region).any(|(block, inside)| {
        !inside && (block.phis.iter().flat_map(|phi| &phi.args).any(|val| defined.contains(val))
            || block.insts.iter().flat_map(|inst| &inst.reads).any(|(_, val)| defined.contains(val)))
    })
}

/// The resource proof identifies a set of matching lanes and an exact retry
/// mask. If the rest of the block has no other effects, a per-lane descriptor
/// makes that match true for every lane that entered. The removed edge has
/// no PHI input. SSA identities, including the descriptor sites, stay stable.
fn descriptor_retries(
    p: &Program,
    st: &structure::Structured,
    res: &resource::Resources,
) -> Vec<(usize, usize, Vec<Value>)> {
    let mask = |inst: &ir::Inst| st.mask_bits(inst.read(Reg::S(EXEC))?, inst.read(Reg::S(EXEC + 1)));
    let mut out = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        let compares: Vec<_> = res.waterfall.compares.iter()
            .filter_map(|&(block, index)| (b == block).then_some(index)).collect();
        if compares.is_empty() {
            continue;
        }
        let Exit::Branch { taken, not_taken } = block.exit else { continue };
        let [entry, retry] = block.preds.as_slice() else { continue };
        let (entry, retry) = if *entry == b { (*retry, *entry) } else { (*entry, *retry) };
        if taken != b || retry != b || !matches!(p.blocks[entry].exit, Exit::Jump(t) if t == b) {
            continue;
        }
        let offset_load = if let [read, compare, load, fetch, subtract, branch] = block.insts.as_slice() {
            compares.as_slice() == [1] && read.name() == "v_readfirstlane_b32"
            && read.writes.iter().any(|&(_, v)| res.waterfall.reads.contains(&v))
            && compare.name().starts_with("v_cmpx_eq_")
            && load.name() == "s_load_dwordx4" && res.waterfall.loads.contains(&(b, 2))
            && fetch.name().starts_with("buffer_load_")
            && matches!(fetch.fields, Fields::Buffer { lds: false, .. })
            && res.descriptors.iter().any(|d| d.site == (b, 3)
                && matches!(d.source, resource::Source::Loaded { load: (l, 2), .. } if l == b))
            && subtract.name() == "s_andn2_wrexec_b64" && branch.name() == "s_cbranch_execnz"
        } else {
            false
        };
        if !offset_load && !descriptor_sample_retry(p, b, &compares, res) {
            continue;
        }
        // The parent restores its incoming EXEC using a saved mask. Capture
        // it in the sole forward predecessor. This also excludes uses of the
        // physical retry mask between the read and parent restoration.
        let successor = &p.blocks[not_taken];
        let (restore_block, restore_pred) = if let Exit::Jump(join) = successor.exit
            && successor.insts.iter().all(|i| matches!(i.name(), "s_branch" | "s_nop"))
        {
            (join, not_taken)
        } else {
            (not_taken, b)
        };
        let restore_block = &p.blocks[restore_block];
        let Some(restore) = restore_block.insts.first() else { continue };
        if restore.name() != "s_mov_b64" || restore.write(Reg::S(EXEC)).is_none() {
            continue;
        }
        let Some(edge) = restore_block.preds.iter().position(|&pred| pred == restore_pred) else { continue };
        let restored = |reg| {
            let value = restore.read(reg)?;
            Some(restore_block.phis.iter().find(|phi| phi.value == value).map_or(value, |phi| phi.args[edge]))
        };
        let Some(save) = p.blocks[entry].insts.iter().rev()
            .take_while(|i| i.write(Reg::S(EXEC)).is_none())
            .find(|i| i.name() == "s_mov_b64" && i.read(Reg::S(EXEC)).is_some()
                && i.writes.iter().all(|&(reg, value)| restored(reg) == Some(value)))
        else { continue };
        // A live scalar could expose the final cohort's descriptor or SCC.
        // Follow PHI forwarding and refuse such observations everywhere.
        let scalar = |reg| !matches!(reg, Reg::V(_) | Reg::S(EXEC | 127));
        let mut locals: HashSet<_> = block.insts.iter().flat_map(|i| &i.writes)
            .filter_map(|&(reg, value)| scalar(reg).then_some(value)).collect();
        loop {
            let count = locals.len();
            for phi in p.blocks.iter().flat_map(|block| &block.phis) {
                if phi.args.iter().any(|arg| locals.contains(arg)) {
                    locals.insert(phi.value);
                }
            }
            if locals.len() == count { break; }
        }
        if p.blocks.iter().enumerate().any(|(n, other)| n != b && other.insts.iter()
            .any(|i| i.reads.iter().any(|(_, v)| locals.contains(v)))) {
            continue;
        }
        // Only the retry operation may consume a scalar recurrence. Both
        // descriptor address and resource operands must come from this pass.
        let recurs: HashSet<_> = block.phis.iter().filter(|phi| scalar(phi.reg)
            && phi.args.iter().any(|arg| locals.contains(arg))).map(|phi| phi.value).collect();
        if block.insts.iter().any(|i| i.name() != "s_andn2_wrexec_b64"
            && i.reads.iter().any(|(_, v)| recurs.contains(v))) {
            continue;
        }
        let masks: Vec<_> = compares.iter().filter_map(|&i| {
            let inst = &block.insts[i];
            if inst.name().starts_with("v_cmpx_") {
                inst.write(Reg::S(EXEC))
            } else if let Fields::Valu(valu) = &inst.fields
                && let Some(Operand::Scalar { code, .. }) = valu.dst
            {
                inst.write(Reg::S(code))
            } else {
                None
            }
        }).collect();
        if masks.len() == compares.len() && mask(save).is_some() {
            out.push((b, not_taken, masks));
        }
    }
    out
}

/// A texture sample and its guarded register moves each execute once for a
/// lane. The rest of the block exists only to select and retire the cohort.
fn descriptor_sample_retry(p: &Program, b: usize, compares: &[usize], res: &resource::Resources) -> bool {
    let block = &p.blocks[b];
    let [body @ .., retry, branch] = block.insts.as_slice() else { return false };
    if retry.name() != "s_xor_b64" || retry.write(Reg::S(EXEC)).is_none()
        || branch.name() != "s_cbranch_execnz"
    {
        return false;
    }
    let Some((sample_index, sample)) = body.iter().enumerate().find(|(_, inst)| inst.name().starts_with("image_sample")) else {
        return false;
    };
    if !res.descriptors.iter().any(|desc| {
        desc.site == (b, sample_index) && desc.role == resource::Role::Resource
    }) {
        return false;
    }
    let exec = |inst: &ir::Inst| (inst.read(Reg::S(EXEC)), inst.read(Reg::S(EXEC + 1)));
    let vector_writes: HashSet<_> = body.iter().flat_map(|inst| inst.writes.iter())
        .filter_map(|&(reg, _)| matches!(reg, Reg::V(_)).then_some(reg)).collect();
    body.iter().enumerate().all(|(i, inst)| {
        i == sample_index || compares.contains(&i) || match inst.name() {
            "v_readfirstlane_b32" => inst.writes.iter().any(|&(_, v)| res.waterfall.reads.contains(&v))
                && inst.reads.iter().all(|(reg, _)| !vector_writes.contains(reg)),
            "s_and_b64" | "s_and_saveexec_b64" | "s_waitcnt" | "s_nop" => true,
            "v_mov_b32" => exec(inst) == exec(sample)
                && inst.reads.iter().all(|&(reg, _)| matches!(reg, Reg::V(_)) || [Reg::S(EXEC), Reg::S(EXEC + 1)].contains(&reg)),
            _ => false,
        }
    })
}

/// Emit with the normal DXIL lowerer. The caller must establish the requested
/// wave width on the test device. A refusal here intentionally has no
/// approximate or production fallback.
#[cfg(any(test, feature = "diagnostics"))]
pub fn emit(
    container: &Container<'_>,
    native: &NativeProgram,
    program: &Program,
    mode: Mode,
) -> Result<Report, ShaderError> {
    emit_impl(container, native, program, mode, false, &[]).map(|(report, _)| report)
}

/// Qualify the separate two-logical-lanes-per-thread Wave32 path with
/// ordered LDS. Its resource layout and thread count come from folding.
#[cfg(any(test, feature = "diagnostics"))]
pub fn emit_folded_wave32(
    container: &Container<'_>, native: &NativeProgram,
) -> Result<HostShader, ShaderError> {
    super::check_folded_allocation(container)?;
    let (folded, info) = crate::fold::fold_with_relative_moves(native)
        .map_err(|(offset, what)| ShaderError::Unsupported { offset, what })?;
    lower::with_exact_lds(|| super::lower_folded(container, native, folded, info, false, super::FoldedBarriers::Unchecked))
}

/// Choose an exact execution plan for a compute group. Test for width
/// independence before scheduling paired synchronisation. A fixed-width
/// result is usable only if the device supports that width.
/// Other group layouts can also use folded banks for complete guest waves.
/// This policy is for offline qualification and does not change runtime caches.
#[cfg(any(test, feature = "diagnostics"))]
pub fn emit_adaptive(
    container: &Container<'_>,
    native: &NativeProgram,
    program: &Program,
    supported_waves: &[u32],
) -> Result<(Execution, HostShader), ShaderError> {
    report_adaptive(container, native, program, supported_waves)
        .map(|(execution, report)| (execution, report.shader))
}

/// Report the selected plan and sites that required wave-specific lowering.
#[cfg(any(test, feature = "diagnostics"))]
pub fn report_adaptive(
    container: &Container<'_>,
    native: &NativeProgram,
    program: &Program,
    supported_waves: &[u32],
) -> Result<(Execution, Report), ShaderError> {
    let mut last_refusal = refused("no supported wave width for exact compute lowering");
    let folded = || {
        if !supported_waves.contains(&32) { return None; }
        let shader = super::fold_proved_compute(container, native, program).map_err(|error| {
            if std::env::var_os("XORCIST_WAVE_WHY").is_some() {
                eprintln!("WAVE64-FOLD: {error}");
            }
            error
        }).ok()?;
        Some((Execution::FoldedWave32, Report {
            shader, width: 32, exchange_blocks: Vec::new(), widened: Vec::new(),
            retired_exchange_fences: 0, dependencies: Dependencies::default(),
        }))
    };
    if matches!(native.io, StageIo::Cs(cs) if group_size(cs.threads).is_some_and(|size| size != 64))
        && supported_waves.iter().any(|&width| matches!(width, 32 | 64))
    {
        return match emit_impl(container, native, program, Mode::Native, true, &[]) {
            Ok((report, _)) => Ok((Execution::Independent, report)),
            Err(error @ ShaderError::Unsupported { .. }) => folded().ok_or(error),
            Err(error) => Err(error),
        };
    }
    for (width, mode, execution) in [
        (64, Mode::Native, Execution::NativeWave64),
        (32, Mode::PairedSelective, Execution::PairedWave32),
    ] {
        let supported = supported_waves.contains(&width);
        // Native lowering can prove independence even for a Wave32-only target.
        if !supported && !(mode == Mode::Native && supported_waves.contains(&32)) {
            continue;
        }
        match emit_impl(container, native, program, mode, true, &[]) {
            Ok((_, false)) if !supported => continue,
            Ok((report, independent)) => {
                let execution = if independent { Execution::Independent } else { execution };
                return Ok((execution, report));
            }
            Err(error @ ShaderError::Unsupported { .. }) => last_refusal = error,
            Err(error) => return Err(error),
        }
    }
    folded().ok_or(last_refusal)
}

/// Schedule one complete logical wave across two native waves. The ray
/// traversal lifter has separate participation proofs and qualification.
pub(super) fn paired_compute(
    container: &Container<'_>, native: &NativeProgram, program: &Program, texture_view_loads: &[(usize, u32)],
) -> Result<Option<HostShader>, ShaderError> {
    if !matches!(native.io, StageIo::Cs(cs) if group_size(cs.threads) == Some(64))
        || program.blocks.iter().flat_map(|block| &block.insts).any(|inst| inst.name().contains("bvh"))
    {
        return Ok(None);
    }
    match emit_impl(container, native, program, Mode::PairedSelective, false, texture_view_loads) {
        Ok((report, _)) => Ok(Some(report.shader)),
        Err(ShaderError::Unsupported { .. }) => Ok(None),
        Err(error) => Err(error),
    }
}

fn group_size([x, y, z]: [u32; 3]) -> Option<u32> {
    if !(1..=1024).contains(&x) || !(1..=1024).contains(&y) || !(1..=64).contains(&z) {
        return None;
    }
    let size = x * y * z;
    (size <= 1024).then_some(size)
}

fn emit_impl(
    container: &Container<'_>,
    native: &NativeProgram,
    program: &Program,
    mode: Mode,
    allow_independent: bool,
    texture_view_loads: &[(usize, u32)],
) -> Result<(Report, bool), ShaderError> {
    struct Restore(Option<Experiment>, Vec<usize>, HashMap<Value, bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE.set(self.0);
            lower::set_needs(std::mem::take(&mut self.1));
            SHARED_WRITES.replace(std::mem::take(&mut self.2));
        }
    }

    let StageIo::Cs(cs) = native.io else {
        return Err(refused("wave CFG requires Wave64 compute"));
    };
    if !native.wave64 || !program.wave64 || native.stage != HwStage::Cs {
        return Err(refused("wave CFG requires Wave64 compute"));
    }
    let group = group_size(cs.threads).ok_or_else(|| refused("invalid compute group dimensions"))?;
    let shared_writes = shared_writes(container, native, program, group)?;
    let independence_only = group != 64;
    if independence_only && !(allow_independent && mode == Mode::Native) {
        return Err(refused("wave CFG requires one Wave64 compute group"));
    }
    if independence_only && crate::spill::is_spilled(native) {
        return Err(refused("width-independent lowering requires uncounted workgroups"));
    }

    let width = if mode == Mode::Native { 64 } else { 32 };
    if width == 32 && super::group_sync() == 0 {
        return Err(refused("paired wave CFG requires thread-group synchronisation"));
    }
    if width == 32 && crate::spill::is_spilled(native) {
        return Err(refused("paired wave CFG requires uncounted workgroups"));
    }
    let original = program;
    let original_st = structure::structure(original)?;
    let traversal = original.blocks.iter().any(|block| {
        block.insts.iter().any(|inst| inst.name().contains("bvh"))
    });
    if independence_only && traversal {
        return Err(refused("width-independent lowering requires traversal-free code"));
    }
    let tracked = if traversal && super::hw_rt() {
        Some(resource::track(original, &native.layout, native.stage, Some(&original_st))?)
    } else {
        None
    };
    // Software traversal uses the same per-lane descriptor proof as the
    // lifter. Keeping a proved retry would carry the descriptor result over
    // a dead back edge and put a full group vote after the callback load.
    // Track the original graph to prove the retry before removing its edge.
    // Descriptor sources are then checked with the actual widened guards.
    let paired_resources = if tracked.is_none() {
        resource::track(original, &native.layout, native.stage, Some(&original_st)).ok()
    } else {
        None
    };
    let original_resources = tracked.as_ref().or(paired_resources.as_ref());
    let retries = original_resources
        .map_or_else(Vec::new, |res| descriptor_retries(original, &original_st, res));
    let compares: HashSet<_> = retries.iter().flat_map(|(_, _, masks)| masks.iter().copied()).collect();
    let projected: HashSet<_> = retries.iter().map(|(block, _, _)| *block).collect();
    let projected_reads: HashSet<_> = projected.iter()
        .flat_map(|&block| original.blocks[block].insts.iter())
        .filter(|inst| inst.name() == "v_readfirstlane_b32")
        .flat_map(|inst| inst.writes.iter().map(|&(_, value)| value))
        .collect();
    let mut projection = original_resources.map_or_else(resource::Waterfall::default, |res| res.waterfall.clone());
    projection.compares.retain(|&(block, _)| projected.contains(&block));
    projection.loads.retain(|&(block, _)| projected.contains(&block));
    projection.reads.retain(|value| projected_reads.contains(value));
    let mut program = Cow::Borrowed(original);
    for (b, exit, _) in &retries {
        let block = &mut program.to_mut().blocks[*b];
        let retry = block.preds.iter().position(|pred| pred == b).expect("proved retry predecessor");
        block.preds.remove(retry);
        for phi in &mut block.phis {
            phi.args.remove(retry);
        }
        block.exit = Exit::Jump(*exit);
    }
    let program = program.as_ref();
    let structure_wide = |wide: &HashSet<usize>| structure::structure_projected(program, wide, &HashSet::new(), &compares);
    let mut st = if retries.is_empty() { original_st } else { structure_wide(&HashSet::new())? };
    let reachable = ir::reverse_postorder(&program.blocks);
    let joins = lower::reconvergence(&st, &reachable)
        .ok_or_else(|| refused("wave CFG cannot prove an exit from every reachable region"))?;
    let mut rpo = vec![usize::MAX; program.blocks.len()];
    for (index, &block) in reachable.iter().enumerate() {
        rpo[block] = index;
    }
    let cyclic = reachable.iter().any(|&block| match program.blocks[block].exit {
        Exit::Jump(target) => rpo[target] <= rpo[block],
        Exit::Branch { taken, not_taken } => rpo[taken].min(rpo[not_taken]) <= rpo[block],
        Exit::End | Exit::Indirect => false,
    });
    // Ray lifting rewrites the traversed graph after this pass. It cannot
    // inherit an acyclic-site guarantee from the guest CFG.
    let single_use = mode == Mode::PairedSelective && !cyclic && !traversal;
    let _restore = Restore(
        ACTIVE.replace(Some(Experiment { width, adaptive: allow_independent, selective: mode == Mode::PairedSelective,
            single_use, elided: 0, group_schedule: false, independent_lds: false, dependencies: Dependencies::default() })),
        lower::take_needs(),
        SHARED_WRITES.replace(shared_writes),
    );
    let io = io::raise(program, native)?;
    // The lifter replaces traversal branches and builds its own per-lane
    // callback entry. Widening those guest branches can change their EXEC
    // guards before the lifter checks the callback's independence.
    #[cfg(any(test, feature = "diagnostics"))]
    let lifted = if let Some(res) = tracked.as_ref() {
        lower::ray_traversal_blocks(&lower::Parts {
            native, p: program, st: &st, io: &io, res,
            inputs: Vec::new(), outputs: Vec::new(), prims: Vec::new(), mesh_stride: 0,
        })
    } else {
        HashSet::new()
    };
    #[cfg(not(any(test, feature = "diagnostics")))]
    let lifted = HashSet::<usize>::new();
    let mut wide = HashSet::new();
    let mut exchanges = Vec::new();
    for (branch, region) in lower::lane_regions(&st)
        .ok_or_else(|| refused("wave CFG cannot classify EXEC regions"))?
    {
        if !lifted.contains(&branch) && scalar_escapes(program, &region) {
            if joins[branch].is_none() || st.wave_any[branch].is_none() {
                return Err(refused("wave CFG cannot preserve a scalar live-out at reconvergence"));
            }
            wide.insert(branch);
        }
    }
    if independence_only && !wide.is_empty() {
        return Err(refused("width-independent lowering requires independent scalar state"));
    }
    let scalar_branches: Vec<_> = wide.iter().copied().collect();
    let why = std::env::var_os("XORCIST_WAVE_WHY").is_some();
    let mut group_schedule = (width == 32 || !wide.is_empty())
        && !safe_single_wave_widen(program, &st, &rpo, &reachable, &scalar_branches, why);
    if group_schedule && tracked.is_some() {
        return Err(refused("wave CFG cannot prove uniform loop exits and back edges"));
    }
    if group_schedule {
        // Every mask exit, including those within a loop, now makes the
        // original logical-wave decision. The DXIL lowerer must validate the
        // final control graph before this alternative can return a shader.
        wide.extend(reachable.iter().copied().filter(|&b| st.wave_any[b].is_some()));
    }
    #[cfg(any(test, feature = "diagnostics"))]
    if !group_schedule && mode == Mode::PairedBaseline {
        wide.extend(reachable.iter().copied().filter(|&block| {
            !lifted.contains(&block) && joins[block].is_some() && st.wave_any[block].is_some()
                && matches!(st.exits[block], structure::LaneExit::Branch { taken, not_taken, .. }
                    if rpo[taken].min(rpo[not_taken]) > rpo[block])
        }));
    }
    if !wide.is_empty() {
        st = structure_wide(&wide)?;
    }
    loop {
        let mut res = resource::track_projected(program, &native.layout, native.stage, Some(&st), projection.clone())?;
        // The schedule preserves the Gen9 instruction offsets used by FSSM.
        res.texture_view_loads = texture_view_loads.to_vec();
        // Per-lane descriptor selection also replaces v_readfirstlane and
        // the EXEC compare. Leaving those substitutions on a surviving
        // retry makes its first cohort cover every lane, including when a
        // scalar live-out requires the guest's last cohort.
        res.waterfall.compares.retain(|&(block, _)| projected.contains(&block));
        res.waterfall.loads.retain(|&(block, _)| projected.contains(&block));
        res.waterfall.reads.retain(|value| projected_reads.contains(value));
        let mut independent_lds = false;
        if allow_independent && width == 64 && cs.lds_bytes() != 0 && !traversal && !crate::spill::is_spilled(native) {
            let all = lower::all_lane_blocks(&st)
                .ok_or_else(|| refused("multi-wave adaptive lowering cannot classify LDS control flow"));
            let proof = all.and_then(|all| {
                super::lds::independent_group_lds(program, &st, &io, &res, cs, &all)
                    .map_err(|(offset, what)| ShaderError::Unsupported { offset, what })
            });
            if independence_only {
                proof?;
                independent_lds = true;
            } else {
                independent_lds = proof.is_ok();
            }
        }
        lower::take_needs();
        ACTIVE.set(Some(Experiment { width, adaptive: allow_independent, selective: mode == Mode::PairedSelective,
            single_use: single_use && !group_schedule, elided: 0, group_schedule, independent_lds, dependencies: Dependencies::default() }));
        let emitted = emit_program_plain(container, native, program, &st, &io, &res);
        let needs = lower::take_needs();
        if needs.is_empty() {
            let (shader, actual) = emitted?;
            // SFI0 bit 14 (D3D_SHADER_REQUIRES_WAVE_OPS) survives the final
            // DXIL optimisation pass and covers otherwise implicit wave use.
            let independent = if allow_independent && actual.is_none() {
                let dxil = Container::parse(&shader.dxil)?;
                let sfi = dxil.part(FourCC::SFI0).ok_or(ShaderError::Malformed("missing SFI0"))?;
                u32_at(sfi.data, 0)? & 0x4000 == 0
            } else {
                false
            };
            if independence_only && !independent {
                return Err(refused("compute group requires a fixed physical wave layout"));
            }
            if actual != Some(width) && !independent {
                return Err(refused("wave CFG did not emit the requested width"));
            }
            let mut barriers = reachable.iter().copied().filter(|&block| {
                program.blocks[block].insts.iter().any(|inst| inst.name() == "s_barrier")
            });
            let all = lower::all_lane_blocks(&st)
                .ok_or_else(|| refused("wave CFG cannot prove guest barrier participation"))?;
            if barriers.any(|block| !all[block]) {
                return Err(refused("wave CFG cannot prove guest barrier participation"));
            }
            let widened = reachable.iter().copied().filter(|block| wide.contains(block))
                .filter_map(|block| joins[block].map(|join| (block, join))).collect();
            exchanges.sort_unstable();
            exchanges.dedup();
            let experiment = ACTIVE.get().expect("active experiment");
            return Ok((Report {
                shader, width, exchange_blocks: exchanges, widened,
                retired_exchange_fences: experiment.elided,
                dependencies: experiment.dependencies,
            }, independent));
        }
        if group_schedule || independence_only {
            return Err(refused("wave CFG could not schedule the wave operation"));
        }
        let more = lower::branches_around(&st, &needs);
        let safe = more.as_ref().is_some_and(|more| !more.is_empty() && more.iter().all(|&block| {
            joins[block].is_some() && !wide.contains(&block) && !lifted.contains(&block)
        }) && safe_single_wave_widen(program, &st, &rpo, &needs, more, why));
        if !safe {
            if width == 64 && tracked.is_none() {
                // A native indexed register read can require lanes outside a
                // cyclic guest EXEC region. Retry with the checked schedule
                // used for paired loops and validate the final DXIL frontier.
                let prior = wide.len();
                wide.extend(reachable.iter().copied().filter(|&b| st.wave_any[b].is_some()));
                if wide.len() != prior {
                    group_schedule = true;
                    exchanges.extend(needs);
                    st = structure_wide(&wide)?;
                    continue;
                }
            }
            if more.is_none() {
                return Err(refused("wave CFG does not know the branch's wave-wide EXEC meaning"));
            }
            return Err(refused("wave CFG cannot prove a common path to the exchange"));
        }
        exchanges.extend(needs);
        wide.extend(more.expect("proved forward wave branches"));
        st = structure_wide(&wide)?;
    }
}
