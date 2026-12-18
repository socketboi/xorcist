//! A draw-time proof of resource heap accesses, from the final emitted shader.
//! The proof uses the same user data and checked selector arithmetic as DXIL.

use super::HostShader;
use crate::{Container, DxilProgram, FourCC};
use std::cell::RefCell;

mod chains;
mod closed;
pub use chains::{HeapPlan, RawChain, RawChainAddress, RawChainBound, RawPath, RawPathStep, RawRecordScan};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeapReadKind {
    Raw,
    RawUav,
    UintTexture2DUav,
    ByteOrTexture2DUav,
    Uint64Texture2DUav,
    FloatTexture2DUav,
    /// A Texture2D store whose type comes from the selected UAV.
    FormattedTexture2DUavStore,
    UintTexture2D,
    Typed(TypedComponent),
    /// A typed buffer UAV (`RWBuffer<T>`): loads, stores and integer atomics.
    TypedUav { component: TypedComponent, components: u8 },
    /// A formatted store whose numeric type and width come from the retained view.
    FormattedUavStore,
    Texture { dimension: u8 },
    Constant,
}

impl HeapReadKind {
    /// Whether the shader may write through the descriptor.
    pub fn is_uav(self) -> bool {
        matches!(self, Self::RawUav | Self::TypedUav { .. } | Self::FormattedUavStore) || self.is_texture_uav()
    }

    pub fn is_texture_uav(self) -> bool {
        matches!(self, Self::UintTexture2DUav | Self::ByteOrTexture2DUav | Self::Uint64Texture2DUav
            | Self::FloatTexture2DUav | Self::FormattedTexture2DUavStore)
    }
}

/// The numeric interpretation required by the shader's typed buffer load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedComponent {
    Float,
    Signed,
    Unsigned,
    /// The shader selects the numeric interpretation from the native slot's view word.
    FromView,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeapRead {
    pub kind: HeapReadKind,
    pub index: HeapIndex,
    /// The index is in guest space and the emitted shader searches the sparse table.
    pub sparse: bool,
    pub(super) condition: Option<(HeapIndex, bool)>,
    pub(super) gpu_condition: Option<(HeapIndex, bool)>,
    /// The user dword and descriptor offset when every use of that dword
    /// permits rebasing the table as a unit.
    pub table_entry: Option<(u32, u32)>,
}

impl HeapRead {
    pub fn needs_raster_bound(&self) -> bool {
        self.sparse && self.index.needs_narrowing(super::view_heap_limit().max(1))
    }

    pub fn selector_rounds(&self, gpu: bool) -> usize {
        self.condition(gpu).map_or(0, |(test, _)| test.selector_rounds()) + self.index.selector_rounds()
    }

    /// Every reachable index with the shader left in control of GPU-loaded
    /// DWORDs. Unknown root words include values the runtime may rebase.
    pub fn closed_candidates(&self, user: &[Option<u32>], limit: usize) -> Option<Vec<u32>> {
        if self.selector_rounds(true) > 1 { return None }
        if let Some((test, taken)) = self.condition(true)
            && !closed::domain(test, user, limit)?.allows(*taken)
        {
            return Some(Vec::new());
        }
        closed::domain(&self.index, user, limit)?.values()
    }

    /// Resolve every required selector location of a closed proof after
    /// table rebasing. The caller validates its native view and backing
    /// without sampling the DWORD.
    pub fn closed_sources(&self, user: &[u32]) -> Option<Vec<RawSelectorInput>> {
        if self.selector_rounds(true) > 1 { return None }
        let mut sources = Vec::new();
        if let Some((test, _)) = self.condition(true) {
            let used = self.is_used_with(user, true, |_| None);
            if used == Some(false) { return Some(sources) }
            closed::sources(test, user, &mut sources)?;
            if used.is_none() { return (!sources.is_empty()).then_some(sources) }
        }
        closed::sources(&self.index, user, &mut sources)?;
        Some(sources)
    }

    /// False when the bound user data proves that this handle is not used.
    pub fn is_used(&self, user: &[u32]) -> Option<bool> {
        self.is_used_with(user, false, |_| None)
    }

    fn condition(&self, gpu: bool) -> Option<&(HeapIndex, bool)> {
        self.condition.as_ref().or(if gpu { self.gpu_condition.as_ref() } else { None })
    }

    pub fn is_used_with(
        &self, user: &[u32], gpu: bool, fetch: impl FnMut(RawSelectorInput) -> Option<u32>,
    ) -> Option<bool> {
        self.condition(gpu).map_or(Some(true), |(test, taken)| {
            Some((test.evaluate_with(user, fetch)? != 0) == *taken)
        })
    }

    pub fn pending_selectors(
        &self, user: &[u32], gpu: bool, mut fetch: impl FnMut(RawSelectorInput) -> Option<u32>,
    ) -> Option<Vec<RawSelectorInput>> {
        match self.is_used_with(user, gpu, &mut fetch) {
            Some(false) => Some(Vec::new()),
            Some(true) => Some(self.index.ready_raw_inputs(user, fetch)),
            None => {
                let pending = self.condition(gpu)?.0.ready_raw_inputs(user, fetch);
                (!pending.is_empty()).then_some(pending)
            }
        }
    }

    pub fn uses_constant_selector(&self, gpu: bool) -> bool {
        self.index.uses_constant_selector()
            || self.condition(gpu).is_some_and(|(test, _)| test.uses_constant_selector())
    }

    /// Table entries from which the admission proof samples GPU data.
    pub fn selector_table_entries(&self, gpu: bool, out: &mut Vec<(u32, u32, bool)>) {
        self.index.selector_table_entries(out);
        if let Some((test, _)) = self.condition(gpu) {
            test.selector_table_entries(out);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeapIndex(pub(super) Vec<IndexOp>);

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum IndexOp {
    Constant(u32),
    User(u32),
    Add,
    Sub,
    Mul,
    Shl,
    LShr,
    And,
    Or,
    UMin,
    UMax,
    SMax,
    UintToFloat,
    FloatToUint,
    FloatAdd,
    FloatMin,
    FloatMax,
    FloatMedian,
    FloatEq,
    Eq,
    Ne,
    ULt,
    UGe,
    ULe,
    UGt,
    SLt,
    SGe,
    SLe,
    SGt,
    RawDword {
        descriptor: Box<HeapIndex>, byte_offset: Box<HeapIndex>, constant: bool,
        guard: Option<(Box<HeapIndex>, bool)>,
    },
    Choice { test: Box<HeapIndex>, yes: Box<HeapIndex>, no: Box<HeapIndex> },
    /// An edge can be excluded only if every proven value takes the other edge.
    MayTake { test: Box<HeapIndex>, taken: bool },
    /// An unresolved operand may only occur on an unreachable branch.
    Unproven,
    VaryingBits(u32),
    VaryingRange(u32),
    RasterField(u32),
    /// A DWORD at a uniform offset within each record of a bounded raw view.
    RawViewOffset { origin: Box<HeapIndex>, stride: u32, records: Option<u32>, guards: Vec<RecordWordGuard> },
    Exclude(u32),
    Below,
    Alternatives,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordWordGuard {
    pub offset: u32,
    pub shift: u32,
    pub value: u32,
    pub equal: bool,
}

fn raw_record_span(first: u32, stride: u32, records: Option<u32>, bytes: u32) -> Option<(u32, bool)> {
    let (first, stride) = (u64::from(first), u64::from(stride));
    let records = records.map_or(u64::MAX, u64::from);
    let inside = u64::from(bytes).saturating_sub(first + 3).div_ceil(stride).min(records);
    // All congruent addresses beyond the view return the same zero.
    let outside = inside < records && first + inside * stride <= u64::from(u32::MAX);
    (inside + u64::from(outside) <= MAX_RAW_SELECTOR_WORDS).then_some((inside as u32, outside))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RawSelectorInput {
    pub descriptor_index: u32,
    pub byte_offset: u32,
    pub constant: bool,
}

// Bound the retained snapshot independently of the size of the deduplicated
// descriptor set. A 16-byte record contributes one sampled DWORD, plus at
// most one out-of-view value for the entire view.
/// Maximum number of words in one bounded RAW selector domain.
pub const MAX_RAW_SELECTOR_WORDS: u64 = 512 * 1024;

impl RawSelectorInput {
    fn dword(descriptor_index: u32, byte_offset: u32, constant: bool) -> Option<Self> {
        byte_offset.is_multiple_of(4).then_some(Self { descriptor_index, byte_offset, constant })
    }

    // A byte count query is separate from any aligned DWORD address.
    pub fn queries_raw_view_bytes(self) -> bool {
        !self.constant && self.byte_offset == u32::MAX
    }

    fn raw_view_bytes(descriptor_index: u32) -> Self {
        Self { descriptor_index, byte_offset: u32::MAX, constant: false }
    }
}

#[derive(Default)]
struct PendingSelectors {
    ordered: Vec<RawSelectorInput>,
    seen: std::collections::HashSet<RawSelectorInput>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum IndexDependency {
    Static,
    RootData,
    GpuUniform,
    BoundedVarying,
}

impl HeapIndex {
    pub(super) fn needs_narrowing(&self, limit: u32) -> bool {
        self.0.iter().any(|op| match op {
            IndexOp::VaryingBits(bits) => 1u32.checked_shl(bits.count_ones()).is_none_or(|count| count > limit),
            IndexOp::VaryingRange(last) => *last >= limit,
            IndexOp::RasterField(count) => *count > limit,
            IndexOp::RawViewOffset { .. } => true,
            IndexOp::RawDword { byte_offset, .. } => byte_offset.needs_narrowing(64),
            IndexOp::Choice { yes, no, .. } => yes.needs_narrowing(limit) || no.needs_narrowing(limit),
            _ => false,
        })
    }

    fn selector_rounds(&self) -> usize {
        self.0.iter().filter_map(|op| match op {
            IndexOp::RawDword { descriptor, byte_offset, guard, .. } =>
                Some(1 + descriptor.selector_rounds().max(byte_offset.selector_rounds())
                    + guard.as_ref().map_or(0, |(test, _)| test.selector_rounds())),
            IndexOp::Choice { test, yes, no } => Some(test.selector_rounds() + yes.selector_rounds().max(no.selector_rounds())),
            IndexOp::MayTake { test, .. } => Some(test.selector_rounds()),
            IndexOp::RawViewOffset { origin, guards, .. } =>
                Some(1 + origin.selector_rounds() + usize::from(!guards.is_empty())),
            _ => None,
        }).max().unwrap_or(0)
    }

    pub fn uses_constant_selector(&self) -> bool {
        self.0.iter().any(|op| match op {
            IndexOp::RawDword { descriptor, byte_offset, constant, guard } =>
                *constant || descriptor.uses_constant_selector() || byte_offset.uses_constant_selector()
                    || guard.as_ref().is_some_and(|(test, _)| test.uses_constant_selector()),
            IndexOp::Choice { test, yes, no } => [test, yes, no].iter().any(|term| term.uses_constant_selector()),
            IndexOp::MayTake { test, .. } => test.uses_constant_selector(),
            IndexOp::RawViewOffset { origin, .. } => origin.uses_constant_selector(),
            _ => false,
        })
    }

    pub(super) fn affine_table_entry(&self) -> Option<(u32, u32)> {
        Self::table_entry(&self.0)
    }

    fn table_entry(ops: &[IndexOp]) -> Option<(u32, u32)> {
        use IndexOp::*;
        let [User(word), rest @ ..] = ops else { return None };
        let (offset, rest) = match rest {
            [Constant(bytes), Add, rest @ ..] if bytes.is_multiple_of(32) => (bytes / 32, rest),
            _ => (0, rest),
        };
        match rest {
            [Constant(5), LShr] => Some((*word, offset)),
            [Constant(5), LShr, Constant(limit), UMin]
                if *limit == super::view_heap_limit() => Some((*word, offset)),
            _ => None,
        }
    }

    fn selector_table_entries(&self, out: &mut Vec<(u32, u32, bool)>) {
        for op in &self.0 {
            match op {
                IndexOp::RawDword { descriptor, byte_offset, constant, guard } => {
                    use IndexOp::*;
                    let ops = match descriptor.0.as_slice() {
                        [parent @ .., Constant(last), UMin, Constant(first), Or]
                            if !constant && first.is_power_of_two() && last.checked_add(1) == Some(*first) => parent,
                        ops => ops,
                    };
                    if let Some((word, offset)) = Self::table_entry(ops) {
                        out.push((word, offset, *constant));
                    }
                    descriptor.selector_table_entries(out);
                    byte_offset.selector_table_entries(out);
                    if let Some((test, _)) = guard { test.selector_table_entries(out); }
                }
                IndexOp::Choice { test, yes, no } => {
                    for term in [test, yes, no] { term.selector_table_entries(out); }
                }
                IndexOp::MayTake { test, .. } => test.selector_table_entries(out),
                IndexOp::RawViewOffset { origin, .. } => origin.selector_table_entries(out),
                _ => {}
            }
        }
    }

    pub fn dependency(&self) -> IndexDependency {
        self.0.iter().map(|op| match op {
            IndexOp::User(_) => IndexDependency::RootData,
            IndexOp::RawDword { guard: Some(_), .. } => IndexDependency::BoundedVarying,
            IndexOp::RawDword { byte_offset, .. } => IndexDependency::GpuUniform.max(byte_offset.dependency()),
            IndexOp::Choice { test, yes, no } => test.dependency().max(yes.dependency()).max(no.dependency()),
            IndexOp::MayTake { .. } => IndexDependency::GpuUniform,
            IndexOp::VaryingBits(_) | IndexOp::VaryingRange(_) | IndexOp::RasterField(_) | IndexOp::Exclude(_)
                | IndexOp::RawViewOffset { .. }
                | IndexOp::Below | IndexOp::Alternatives
                | IndexOp::Unproven => IndexDependency::BoundedVarying,
            _ => IndexDependency::Static,
        }).max().unwrap_or(IndexDependency::Static)
    }

    /// Evaluate with the actual words bound to user-data CB0 for this draw.
    /// Raw-twin indices include the twin bit when the shader sets it.
    pub fn evaluate(&self, user: &[u32]) -> Option<u32> {
        self.evaluate_with(user, |_| None)
    }

    /// Fetch draw-uniform selectors from the same raw buffer bytes the
    /// original shader will see. An unavailable snapshot is not a value.
    pub fn evaluate_with(&self, user: &[u32], mut fetch: impl FnMut(RawSelectorInput) -> Option<u32>) -> Option<u32> {
        self.evaluate_inner(user, &mut fetch)
    }

    fn evaluate_inner(&self, user: &[u32], fetch: &mut dyn FnMut(RawSelectorInput) -> Option<u32>) -> Option<u32> {
        let mut stack = [0u32; 32];
        let mut len = 0usize;
        for op in &self.0 {
            let value = match op {
                IndexOp::Constant(n) => *n,
                IndexOp::User(n) => *user.get(*n as usize)?,
                IndexOp::RawDword { descriptor, byte_offset, constant, guard } => {
                    if let Some((test, taken)) = guard && (test.evaluate_inner(user, fetch)? != 0) != *taken {
                        return None;
                    }
                    let descriptor_index = descriptor.evaluate_inner(user, fetch)?;
                    let byte_offset = byte_offset.evaluate_inner(user, fetch)?;
                    fetch(RawSelectorInput::dword(descriptor_index, byte_offset, *constant)?)?
                }
                IndexOp::Choice { test, yes, no } => test.choose(user, fetch, yes, no)?.evaluate_inner(user, fetch)?,
                IndexOp::MayTake { test, taken } => u32::from(test.may_take(*taken, user, fetch)?),
                IndexOp::UintToFloat | IndexOp::FloatToUint | IndexOp::FloatMedian => {
                    let start = len.checked_sub(op.float_arity())?;
                    let value = op.float_value(&stack[start..len])?;
                    len = start;
                    value
                }
                IndexOp::VaryingBits(_) | IndexOp::VaryingRange(_) | IndexOp::RasterField(_) | IndexOp::Exclude(_)
                    | IndexOp::RawViewOffset { .. }
                    | IndexOp::Below | IndexOp::Alternatives
                    | IndexOp::Unproven => return None,
                other => {
                    len = len.checked_sub(2)?;
                    let &[a, b] = stack.get(len..len + 2)? else { return None };
                    other.binary(a, b)?
                }
            };
            *stack.get_mut(len)? = value;
            len += 1;
        }
        (len == 1).then_some(stack[0])
    }

    /// Enumerate a conservative finite domain for lane-varying reads. A
    /// dynamic operation that exceeds the caller's budget still needs
    /// another resolution path. No selector value is substituted.
    pub fn bounded_candidates(&self, user: &[u32], limit: usize) -> Option<Vec<u32>> {
        self.bounded_candidates_with(user, limit, |_| None)
    }

    /// Keep a uniform GPU load as a singleton in the finite lane domain.
    /// A lane-varying address within the load still has no uniform value.
    pub fn bounded_candidates_with(
        &self, user: &[u32], limit: usize, mut fetch: impl FnMut(RawSelectorInput) -> Option<u32>,
    ) -> Option<Vec<u32>> {
        self.candidates(user, limit, &mut fetch)
    }

    fn candidates(
        &self, user: &[u32], limit: usize, fetch: &mut dyn FnMut(RawSelectorInput) -> Option<u32>,
    ) -> Option<Vec<u32>> {
        let mut stack: Vec<Vec<u32>> = Vec::new();
        for op in &self.0 {
            let values = match op {
                IndexOp::Constant(n) => vec![*n],
                IndexOp::User(n) => vec![*user.get(*n as usize)?],
                IndexOp::RawDword { descriptor, byte_offset, constant, guard } => {
                    if let Some((test, taken)) = guard && (test.evaluate_inner(user, fetch)? != 0) != *taken {
                        stack.push(Vec::new());
                        continue;
                    }
                    let descriptor_index = descriptor.evaluate_inner(user, fetch)?;
                    let mut values = byte_offset.selector_offsets(descriptor_index, user, fetch)?.into_iter().map(|byte_offset|
                        fetch(RawSelectorInput::dword(descriptor_index, byte_offset, *constant)?))
                        .collect::<Option<Vec<_>>>()?;
                    values.sort_unstable();
                    values.dedup();
                    values
                }
                IndexOp::Choice { test, yes, no } => {
                    let (zero, nonzero) = test.possible_edges(user, fetch)?;
                    let mut values = if zero { no.candidates(user, limit, fetch)? } else { Vec::new() };
                    if nonzero {
                        values.extend(yes.candidates(user, limit, fetch)?);
                        values.sort_unstable();
                        values.dedup();
                    }
                    values
                }
                IndexOp::MayTake { test, taken } => vec![u32::from(test.may_take(*taken, user, fetch)?)],
                IndexOp::UintToFloat | IndexOp::FloatToUint | IndexOp::FloatMedian => {
                    let start = stack.len().checked_sub(op.float_arity())?;
                    let args = stack.drain(start..).map(|values| {
                        if let [value] = values.as_slice() { Some(*value) } else { None }
                    }).collect::<Option<Vec<_>>>()?;
                    vec![op.float_value(&args)?]
                }
                IndexOp::Unproven | IndexOp::RawViewOffset { .. } => return None,
                IndexOp::VaryingBits(mask) => {
                    if 1usize.checked_shl(mask.count_ones())? > limit { return None }
                    let mut values = vec![0];
                    let mut bits = *mask;
                    while bits != 0 {
                        let bit = 1 << bits.trailing_zeros();
                        let len = values.len();
                        values.extend_from_within(..);
                        for item in &mut values[len..] { *item |= bit }
                        bits &= !bit;
                    }
                    values
                }
                IndexOp::VaryingRange(last) => {
                    if u64::from(*last) >= limit as u64 { return None }
                    (0..=*last).collect()
                }
                IndexOp::RasterField(count) => {
                    if *count as usize > limit { return None }
                    (0..*count).collect()
                }
                IndexOp::Exclude(excluded) => {
                    let mut values = stack.pop()?;
                    values.retain(|value| value != excluded);
                    values
                }
                IndexOp::Below => {
                    let bounds = stack.pop()?;
                    let end = bounds.into_iter().max()?;
                    if u64::from(end) > limit as u64 { return None }
                    (0..end).collect()
                }
                IndexOp::Alternatives => {
                    let rhs = stack.pop()?;
                    let mut lhs = stack.pop()?;
                    lhs.extend(rhs);
                    lhs.sort_unstable();
                    lhs.dedup();
                    lhs
                }
                other => {
                    let rhs = stack.pop()?;
                    let lhs = stack.pop()?;
                    if lhs.len().checked_mul(rhs.len())? > limit { return None }
                    let mut values = Vec::new();
                    for a in lhs {
                        for &b in &rhs { values.push(other.binary(a, b)?) }
                    }
                    values.sort_unstable();
                    values.dedup();
                    values
                }
            };
            if values.len() > limit { return None }
            stack.push(values);
        }
        stack.pop()
    }

    fn selector_offsets(
        &self, descriptor_index: u32, user: &[u32], fetch: &mut dyn FnMut(RawSelectorInput) -> Option<u32>,
    ) -> Option<Vec<u32>> {
        if let [IndexOp::RawViewOffset { origin, stride, records, guards }] = self.0.as_slice() {
            let first = origin.evaluate_inner(user, fetch)?.checked_rem(*stride)?;
            if !first.is_multiple_of(4) { return None }
            let bytes = fetch(RawSelectorInput::raw_view_bytes(descriptor_index))?;
            let (inside, outside) = raw_record_span(first, *stride, *records, bytes)?;
            let mut offsets = Vec::new();
            let mut missing = false;
            for record in 0..inside {
                let base = record.checked_mul(*stride)?;
                let allowed = guards.iter().all(|guard| {
                    let Some(offset) = base.checked_add(guard.offset) else { return true };
                    match fetch(RawSelectorInput { descriptor_index, byte_offset: offset, constant: false }) {
                        Some(word) => ((word >> guard.shift) == guard.value) == guard.equal,
                        None => { missing = true; true }
                    }
                });
                if allowed { offsets.push(first.checked_add(base)?); }
            }
            if outside { offsets.push(first.checked_add(inside.checked_mul(*stride)?)?); }
            return (!missing).then_some(offsets);
        }
        if self.dependency() == IndexDependency::BoundedVarying {
            // These are exact proven offsets, not guessed heap indices. A
            // nested record lookup uses the same word budget as its view.
            let limit = if self.uses_view_extent() { MAX_RAW_SELECTOR_WORDS as usize }
                else { self.raster_field_size().max(256) };
            self.has_offset_bound().then(|| self.candidates(user, limit, fetch)).flatten()
        } else {
            self.evaluate_inner(user, fetch).map(|offset| vec![offset])
        }
    }

    fn uses_view_extent(&self) -> bool {
        self.0.iter().any(|op| match op {
            IndexOp::RawViewOffset { .. } => true,
            IndexOp::RawDword { byte_offset, .. } => byte_offset.uses_view_extent(),
            IndexOp::Choice { yes, no, .. } => yes.uses_view_extent() || no.uses_view_extent(),
            _ => false,
        })
    }

    pub(super) fn raster_field_size(&self) -> usize {
        self.0.iter().map(|op| match op {
            IndexOp::RasterField(count) => *count as usize,
            IndexOp::RawDword { byte_offset, .. } => byte_offset.raster_field_size(),
            IndexOp::Choice { yes, no, .. } => yes.raster_field_size().max(no.raster_field_size()),
            _ => 0,
        }).max().unwrap_or(0)
    }

    pub(super) fn has_offset_bound(&self) -> bool {
        self.0.iter().any(|op| match op {
            IndexOp::Below | IndexOp::RasterField(_) | IndexOp::RawViewOffset { .. } => true,
            IndexOp::RawDword { byte_offset, .. } => byte_offset.raster_field_size() != 0 || byte_offset.uses_view_extent(),
            IndexOp::Choice { yes, no, .. } => [yes, no].into_iter().all(|arm|
                arm.dependency() <= IndexDependency::GpuUniform || arm.has_offset_bound()),
            _ => false,
        })
    }

    fn choose<'a>(
        &self, user: &[u32], fetch: &mut dyn FnMut(RawSelectorInput) -> Option<u32>,
        yes: &'a Self, no: &'a Self,
    ) -> Option<&'a Self> {
        Some(if self.evaluate_inner(user, fetch)? == 0 { no } else { yes })
    }

    fn may_take(&self, taken: bool, user: &[u32], fetch: &mut dyn FnMut(RawSelectorInput) -> Option<u32>) -> Option<bool> {
        if let Some((zero, nonzero)) = self.possible_edges(user, fetch) {
            return Some(if taken { nonzero } else { zero });
        }
        // An edge remains possible unless the proof excludes it. Wait for
        // available GPU operands before deciding that the domain is unknown.
        let mut pending = PendingSelectors::default();
        self.collect_ready_inputs(user, fetch, &mut pending);
        pending.ordered.is_empty().then_some(true)
    }

    fn possible_edges(
        &self, user: &[u32], fetch: &mut dyn FnMut(RawSelectorInput) -> Option<u32>,
    ) -> Option<(bool, bool)> {
        if self.dependency() <= IndexDependency::GpuUniform {
            let value = self.evaluate_inner(user, fetch)?;
            return Some((value == 0, value != 0));
        }
        let values = self.candidates(user, self.raster_field_size().max(64), fetch)?;
        Some((values.contains(&0), values.into_iter().any(|value| value != 0)))
    }

    /// Return the next required GPU words using already captured inputs.
    /// A dependent address becomes available only after its producer is read.
    pub fn ready_raw_inputs(&self, user: &[u32], mut fetch: impl FnMut(RawSelectorInput) -> Option<u32>) -> Vec<RawSelectorInput> {
        let mut pending = PendingSelectors::default();
        self.collect_ready_inputs(user, &mut fetch, &mut pending);
        pending.ordered
    }

    fn collect_ready_inputs(
        &self, user: &[u32], fetch: &mut dyn FnMut(RawSelectorInput) -> Option<u32>,
        pending: &mut PendingSelectors,
    ) {
        for op in &self.0 {
            if let IndexOp::Choice { test, yes, no } = op {
                if let Some((zero, nonzero)) = test.possible_edges(user, fetch) {
                    if zero { no.collect_ready_inputs(user, fetch, pending); }
                    if nonzero { yes.collect_ready_inputs(user, fetch, pending); }
                } else {
                    test.collect_ready_inputs(user, fetch, pending);
                }
                continue;
            }
            if let IndexOp::MayTake { test, .. } = op {
                test.collect_ready_inputs(user, fetch, pending);
                continue;
            }
            if let IndexOp::RawViewOffset { origin, .. } = op {
                origin.collect_ready_inputs(user, fetch, pending);
                continue;
            }
            let IndexOp::RawDword { descriptor, byte_offset, constant, guard } = op else { continue };
            if let Some((test, taken)) = guard {
                match test.evaluate_inner(user, fetch) {
                    Some(value) if (value != 0) == *taken => {}
                    Some(_) => continue,
                    None => {
                        test.collect_ready_inputs(user, fetch, pending);
                        continue;
                    }
                }
            }
            let index = descriptor.evaluate_inner(user, fetch);
            let offsets = index.and_then(|index| {
                if matches!(byte_offset.0.as_slice(), [IndexOp::RawViewOffset { .. }]) {
                    byte_offset.selector_offsets(index, user, &mut |input| {
                        let value = fetch(input);
                        if value.is_none() && pending.seen.insert(input) { pending.ordered.push(input); }
                        value
                    })
                } else {
                    byte_offset.selector_offsets(index, user, fetch)
                }
            });
            match (index, offsets) {
                (Some(descriptor_index), Some(offsets)) => {
                    for byte_offset in offsets {
                        if let Some(input) = RawSelectorInput::dword(descriptor_index, byte_offset, *constant)
                            && fetch(input).is_none() && pending.seen.insert(input)
                        {
                            pending.ordered.push(input);
                        }
                    }
                }
                (index, offset) => {
                    if index.is_none() { descriptor.collect_ready_inputs(user, fetch, pending) }
                    if offset.is_none() { byte_offset.collect_ready_inputs(user, fetch, pending) }
                }
            }
        }
    }
}

impl IndexOp {
    fn float_arity(&self) -> usize {
        if *self == Self::FloatMedian { 3 } else { 1 }
    }

    fn float_value(&self, args: &[u32]) -> Option<u32> {
        // The proof may cross hosts with different FP32 denormal handling.
        // Refuse ambiguous operands and results; the shader still owns the
        // actual arithmetic. Float bits here only feed another float op or
        // a checked conversion, so the sign of a zero is immaterial.
        let float = |bits| {
            let value = f32::from_bits(bits);
            (!value.is_subnormal()).then_some(value)
        };
        let result = match (self, args) {
            (Self::UintToFloat, &[a]) => a as f32,
            (Self::FloatToUint, &[a]) => {
                let a = float(a)?;
                return (0.0..4_294_967_296.0).contains(&a).then_some(a as u32);
            }
            (Self::FloatAdd, &[a, b]) => float(a)? + float(b)?,
            (Self::FloatMin, &[a, b]) => float(a)?.min(float(b)?),
            (Self::FloatMax, &[a, b]) => float(a)?.max(float(b)?),
            (Self::FloatEq, &[a, b]) => return Some(u32::from(float(a)? == float(b)?)),
            (Self::FloatMedian, &[a, b, c]) => {
                let (a, b, c) = (float(a)?, float(b)?, float(c)?);
                let lo = a.min(b);
                if a.is_nan() || b.is_nan() || c.is_nan() { lo.min(c) } else { lo.max(a.max(b).min(c)) }
            }
            _ => return None,
        };
        (!result.is_subnormal()).then(|| result.to_bits())
    }

    fn binary(&self, a: u32, b: u32) -> Option<u32> {
        Some(match self {
            Self::Add => a.wrapping_add(b),
            Self::Sub => a.wrapping_sub(b),
            Self::Mul => a.wrapping_mul(b),
            Self::Shl => a.checked_shl(b)?,
            Self::LShr => a.checked_shr(b)?,
            Self::And => a & b,
            Self::Or => a | b,
            Self::UMin => a.min(b),
            Self::UMax => a.max(b),
            Self::SMax => (a as i32).max(b as i32) as u32,
            Self::FloatAdd | Self::FloatMin | Self::FloatMax | Self::FloatEq => return self.float_value(&[a, b]),
            Self::Eq => u32::from(a == b),
            Self::Ne => u32::from(a != b),
            Self::ULt => u32::from(a < b),
            Self::UGe => u32::from(a >= b),
            Self::ULe => u32::from(a <= b),
            Self::UGt => u32::from(a > b),
            Self::SLt => u32::from((a as i32) < b as i32),
            Self::SGe => u32::from((a as i32) >= b as i32),
            Self::SLe => u32::from((a as i32) <= b as i32),
            Self::SGt => u32::from((a as i32) > b as i32),
            _ => return None,
        })
    }
}

#[cfg(test)]
#[test]
fn selector_branch_keeps_only_reachable_gpu_dependencies() {
    let word = |descriptor_index| HeapIndex(vec![IndexOp::RawDword {
        descriptor: Box::new(HeapIndex(vec![IndexOp::Constant(descriptor_index)])),
        byte_offset: Box::new(HeapIndex(vec![IndexOp::Constant(0)])),
        constant: false, guard: None,
    }]);
    let input = |descriptor_index| RawSelectorInput { descriptor_index, byte_offset: 0, constant: false };
    let choice = HeapIndex(vec![IndexOp::Choice {
        test: Box::new(word(5)), yes: Box::new(word(6)), no: Box::new(word(7)),
    }]);
    assert_eq!(choice.ready_raw_inputs(&[], |_| None), vec![input(5)]);
    assert_eq!(choice.ready_raw_inputs(&[], |key| (key == input(5)).then_some(1)), vec![input(6)]);
    assert_eq!(choice.ready_raw_inputs(&[], |key| (key == input(5)).then_some(0)), vec![input(7)]);
    let mut test = word(5);
    test.0.extend([IndexOp::VaryingBits(1), IndexOp::And]);
    let partial = HeapIndex(vec![IndexOp::Choice {
        test: Box::new(test), yes: Box::new(HeapIndex(vec![IndexOp::Unproven])), no: Box::new(word(7)),
    }]);
    let value = |test| move |key: RawSelectorInput| match key.descriptor_index {
        5 => Some(test),
        7 => Some(19),
        _ => None,
    };
    assert_eq!(partial.bounded_candidates_with(&[], 64, value(0)), Some(vec![19]));
    assert_eq!(partial.bounded_candidates_with(&[], 64, value(1)), None);
    let guard = HeapIndex(vec![IndexOp::MayTake { test: Box::new(partial), taken: false }]);
    assert_eq!(guard.evaluate_with(&[], |_| None), None);
    assert_eq!(guard.evaluate_with(&[], value(0)), Some(0));
    assert_eq!(guard.evaluate_with(&[], value(1)), Some(1));

    let possible = |a, b| HeapIndex(vec![IndexOp::MayTake {
        test: Box::new(HeapIndex(vec![IndexOp::Constant(a), IndexOp::Constant(b), IndexOp::Alternatives])),
        taken: true,
    }]);
    assert_eq!(possible(0, 0).evaluate(&[]), Some(0));
    assert_eq!(possible(0, 1).evaluate(&[]), Some(1));
    let pixel_gate = |known| HeapIndex(vec![IndexOp::MayTake {
        test: Box::new(HeapIndex(vec![IndexOp::Constant(known), IndexOp::VaryingBits(1), IndexOp::And])),
        taken: true,
    }]);
    assert_eq!(pixel_gate(0).evaluate(&[]), Some(0));
    assert_eq!(pixel_gate(1).evaluate(&[]), Some(1));
}

#[cfg(test)]
#[test]
fn guarded_raw_selector_never_reads_the_negative_record() {
    let constant = |value| Box::new(HeapIndex(vec![IndexOp::Constant(value)]));
    let record = IndexOp::RawDword { descriptor: constant(12), byte_offset: constant(4), constant: false, guard: None };
    let key = HeapIndex(vec![IndexOp::RawDword {
        descriptor: constant(24),
        byte_offset: Box::new(HeapIndex(vec![record.clone(), IndexOp::Constant(100), IndexOp::Mul])),
        constant: false,
        guard: Some((Box::new(HeapIndex(vec![record, IndexOp::Constant(0), IndexOp::SGe])), true)),
    }]);
    let first = RawSelectorInput { descriptor_index: 12, byte_offset: 4, constant: false };
    let second = RawSelectorInput { descriptor_index: 24, byte_offset: 900, constant: false };
    assert_eq!(key.ready_raw_inputs(&[], |_| None), vec![first]);
    let inactive = |input| (input == first).then_some(u32::MAX);
    assert!(key.ready_raw_inputs(&[], inactive).is_empty());
    assert_eq!(key.bounded_candidates_with(&[], 64, inactive), Some(Vec::new()));
    assert_eq!(key.ready_raw_inputs(&[], |input| (input == first).then_some(9)), vec![second]);
    assert_eq!(key.bounded_candidates_with(&[], 64, |input| {
        if input == first { Some(9) } else { (input == second).then_some(39) }
    }), Some(vec![39]));
}

#[cfg(test)]
#[test]
fn bounded_domain_uses_dependent_uniform_words_without_admitting_varying_addresses() {
    let constant = |value| Box::new(HeapIndex(vec![IndexOp::Constant(value)]));
    let first = IndexOp::RawDword { descriptor: constant(12), byte_offset: constant(4), constant: false, guard: None };
    let second = IndexOp::RawDword {
        descriptor: constant(15),
        byte_offset: Box::new(HeapIndex(vec![first, IndexOp::Constant(4), IndexOp::Mul])),
        constant: false, guard: None,
    };
    let index = HeapIndex(vec![second, IndexOp::VaryingBits(3), IndexOp::Add]);
    let raw = |descriptor_index, byte_offset| RawSelectorInput { descriptor_index, byte_offset, constant: false };
    let first = raw(12, 4);
    let second = raw(15, 20);
    let fetch = |input| match input {
        input if input == first => Some(5),
        input if input == second => Some(100),
        _ => None,
    };
    assert_eq!(index.dependency(), IndexDependency::BoundedVarying);
    assert_eq!(index.ready_raw_inputs(&[], |_| None), vec![first]);
    assert_eq!(index.ready_raw_inputs(&[], |input| (input == first).then_some(5)), vec![second]);
    assert!(index.ready_raw_inputs(&[], fetch).is_empty());
    assert_eq!(index.bounded_candidates_with(&[], 4, fetch), Some(vec![100, 101, 102, 103]));
    assert_eq!(index.bounded_candidates_with(&[], 3, fetch), None);
    assert_eq!(index.bounded_candidates_with(&[], 4, |_| None), None);
    let unsupported = HeapIndex(vec![IndexOp::RawDword {
        descriptor: constant(15),
        byte_offset: Box::new(HeapIndex(vec![IndexOp::VaryingBits(4)])),
        constant: false, guard: None,
    }]);
    assert_eq!(unsupported.bounded_candidates_with(&[], 64, |_| Some(1)), None);

    let address = HeapIndex(vec![IndexOp::RawDword {
        descriptor: constant(15),
        byte_offset: Box::new(HeapIndex(vec![IndexOp::Choice {
            test: Box::new(HeapIndex(vec![IndexOp::VaryingBits(1)])),
            yes: constant(20),
            no: constant(24),
        }])),
        constant: false,
        guard: None,
    }]);
    let other = raw(15, 24);
    assert_eq!(address.ready_raw_inputs(&[], |_| None), vec![second, other]);
    assert_eq!(address.bounded_candidates_with(&[], 64, |input| match input.byte_offset {
        20 => Some(12),
        24 => Some(19),
        _ => None,
    }), Some(vec![12, 19]));
}

#[cfg(test)]
#[test]
fn packed_raster_selector_preserves_its_record_count_through_a_second_load() {
    let constant = |value| Box::new(HeapIndex(vec![IndexOp::Constant(value)]));
    let field = IndexOp::RawDword {
        descriptor: constant(7),
        byte_offset: Box::new(HeapIndex(vec![IndexOp::RasterField(256), IndexOp::Constant(16), IndexOp::Mul])),
        constant: false,
        guard: None,
    };
    let index = HeapIndex(vec![IndexOp::RawDword {
        descriptor: constant(8),
        byte_offset: Box::new(HeapIndex(vec![field, IndexOp::Exclude(0), IndexOp::Constant(64), IndexOp::Mul])),
        constant: false,
        guard: None,
    }]);
    let first = index.ready_raw_inputs(&[], |_| None);
    assert_eq!(first.len(), 256);
    assert_eq!(first.last().map(|input| input.byte_offset), Some(255 * 16));
    let fetch_first = |input: RawSelectorInput| (input.descriptor_index == 7).then_some(input.byte_offset / 16);
    let second = index.ready_raw_inputs(&[], fetch_first);
    assert_eq!(second.len(), 255);
    assert_eq!(second.first().map(|input| input.byte_offset), Some(64));
    assert_eq!(second.last().map(|input| input.byte_offset), Some(255 * 64));
    assert_eq!(index.bounded_candidates_with(&[], 256, |input| {
        fetch_first(input).or_else(|| (input.descriptor_index == 8).then_some(90))
    }), Some(vec![90]));
}

struct Capture {
    gpu_bounds: bool,
    expected: Vec<u8>,
    reads: Option<Vec<HeapRead>>,
    linked: Vec<OutputBound>,
    output_bounds: Option<Vec<OutputBound>>,
}

/// Unsigned flat varying bounded by the actual raster producer's DXIL.
#[derive(Debug, Clone)]
pub struct OutputBound {
    pub(super) name: String,
    pub(super) semantic: u32,
    pub(super) component: u8,
    /// The producer encoded an exactly representable unsigned integer in
    /// an f32 component. Only flat f32 inputs may consume this fact.
    pub(super) float_uint: bool,
    pub(super) last: Option<u32>,
    pub(super) fields: Vec<(u32, HeapIndex)>,
    pub(super) user: Vec<super::UserData>,
}

impl OutputBound {
    /// Keep a numeric bound when the draw could write the selector's source.
    pub fn without_selector_reads(mut self) -> Option<Self> {
        self.fields.clear();
        self.last.map(|_| self)
    }
}

#[derive(Default)]
pub(super) struct RasterBounds {
    pub(super) upper: std::collections::HashMap<(u32, u8), u32>,
    pub(super) fields: std::collections::HashMap<(u32, u8, u32), HeapIndex>,
    pub(super) float_uint: std::collections::HashMap<(u32, u8), (u32, Option<HeapIndex>)>,
}

impl HeapIndex {
    fn remap_user(&mut self, from: &[super::UserData], to: &[super::UserData]) -> Option<()> {
        for op in &mut self.0 {
            match op {
                IndexOp::User(index) => {
                    let source = from.iter().find(|word| word.index == *index)?;
                    *index = to.iter().find(|word| (word.slot, word.root, word.dword)
                        == (source.slot, source.root, source.dword))?.index;
                }
                IndexOp::RawDword { descriptor, byte_offset, guard, .. } => {
                    descriptor.remap_user(from, to)?;
                    byte_offset.remap_user(from, to)?;
                    if let Some((test, _)) = guard { test.remap_user(from, to)?; }
                }
                IndexOp::Choice { test, yes, no } => {
                    test.remap_user(from, to)?;
                    yes.remap_user(from, to)?;
                    no.remap_user(from, to)?;
                }
                IndexOp::MayTake { test, .. } => test.remap_user(from, to)?,
                IndexOp::RawViewOffset { origin, .. } => origin.remap_user(from, to)?,
                _ => {}
            }
        }
        Some(())
    }
}

thread_local! {
    static CAPTURE: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

fn bitcode(dxil: &[u8]) -> Option<&[u8]> {
    let container = Container::parse(dxil).ok()?;
    let program = DxilProgram::parse(container.part(FourCC::DXIL)?.data).ok()?;
    Some(program.bitcode)
}

/// Uses resource heap indexing independently of the synthetic stride SRV.
pub fn uses_resource_heap(host: &HostShader) -> Option<bool> {
    let container = Container::parse(&host.dxil).ok()?;
    let features = u64::from_le_bytes(container.part(FourCC::SFI0)?.data.try_into().ok()?);
    Some(features & 0x200_0000 != 0)
}

/// Prove all direct reads from the resource heap of this host shader. On a
/// cached shader we recover the emitter IR once and check that it produces
/// identical bitcode. No proof is stored in the DXIL or the shader cache.
pub fn prove(container: &[u8], host: &HostShader) -> Option<Vec<HeapRead>> {
    prove_with_bounds(container, host, false)
}

/// Include GPU-uniform branch conditions and the read offsets they bound.
pub fn prove_with_bounds(container: &[u8], host: &HostShader, gpu_bounds: bool) -> Option<Vec<HeapRead>> {
    prove_linked(container, host, gpu_bounds, Vec::new())
}

pub fn prove_linked(
    container: &[u8], host: &HostShader, gpu_bounds: bool, mut linked: Vec<OutputBound>,
) -> Option<Vec<HeapRead>> {
    if host.root_srvs.contains(&super::SLOT_MEMORY) {
        return None;
    }
    for bound in &mut linked {
        bound.fields.retain_mut(|(_, field)| field.remap_user(&bound.user, &host.user_data).is_some());
    }
    capture(container, host, gpu_bounds, linked, false)?.reads
}

pub fn raster_output_bounds(container: &[u8], host: &HostShader) -> Option<Vec<OutputBound>> {
    if !matches!(host.stage, super::HwStage::Vs | super::HwStage::Ms) { return None }
    let mut bounds = capture(container, host, true, Vec::new(), true)?.output_bounds?;
    for bound in &mut bounds { bound.user.clone_from(&host.user_data); }
    Some(bounds)
}

fn capture(
    container: &[u8], host: &HostShader, gpu_bounds: bool, linked: Vec<OutputBound>, output: bool,
) -> Option<Capture> {
    let code = bitcode(&host.dxil)?;
    CAPTURE.with(|capture| {
        struct Clear<'a>(&'a RefCell<Option<Capture>>);
        impl Drop for Clear<'_> {
            fn drop(&mut self) {
                self.0.take();
            }
        }
        if capture.borrow().is_some() {
            return None;
        }
        let _clear = Clear(capture);
        capture.replace(Some(Capture {
            gpu_bounds, expected: code.to_vec(), reads: None, linked, output_bounds: output.then(Vec::new),
        }));
        let rebuilt = super::translate(container).ok()?;
        if bitcode(&rebuilt.dxil)? != code || rebuilt.user_data != host.user_data {
            return None;
        }
        capture.borrow_mut().take()
    })
}

pub(super) fn note(
    module: &super::bitcode::Module, bitcode: &[u8],
    inputs: &[super::container::SigElement], outputs: &[super::container::SigElement],
) {
    CAPTURE.with(|slot| {
        if let Some(capture) = slot.borrow_mut().as_mut()
            && bitcode == capture.expected
        {
            if let Some(bounds) = &mut capture.output_bounds {
                *bounds = module.raster_output_bounds(outputs);
            } else {
                let mut raster = RasterBounds::default();
                for (id, input) in inputs.iter().enumerate().filter(|(_, s)| s.kind == 0 && matches!(s.comp, 5 | 9) && s.interp == 1) {
                    for bound in &capture.linked {
                        if input.index == bound.semantic && input.name.eq_ignore_ascii_case(&bound.name)
                            && bound.component < input.cols
                        {
                            if bound.float_uint {
                                if input.comp == 9 && let Some(last) = bound.last {
                                    raster.float_uint.insert((id as u32, bound.component),
                                        (last, bound.fields.first().map(|(_, field)| field.clone())));
                                }
                                continue;
                            }
                            if input.comp != 5 { continue }
                            if let Some(last) = bound.last { raster.upper.insert((id as u32, bound.component), last); }
                            for (shift, field) in &bound.fields {
                                raster.fields.insert((id as u32, bound.component, *shift), field.clone());
                            }
                        }
                    }
                }
                capture.reads = module.linked_bindless_reads(capture.gpu_bounds, &raster);
            }
        }
    });
}

#[cfg(test)]
#[test]
#[ignore = "archived mesh container in XORCIST_ARCHIVED_COMPUTE_FIXTURE"]
fn archived_mesh_proves_all_heap_reads_from_two_root_words() {
    let path = std::env::var_os("XORCIST_ARCHIVED_COMPUTE_FIXTURE").expect("archive directory");
    let guest = std::fs::read(std::path::Path::new(&path).join("4c8d9b5bcc24f746.bin"))
        .expect("archived mesh shader");
    assert_eq!(&blake3::hash(&guest).to_hex()[..16], "4c8d9b5bcc24f746");
    let was = super::shader::RAW_VIEWS_HERE.replace(Some(1 << 21));
    let host = super::translate(&guest).expect("translated mesh shader");
    let reads = prove(&guest, &host);
    super::shader::RAW_VIEWS_HERE.set(was);
    let reads = reads.expect("complete bounded heap reads");
    let mut user = vec![0; host.user_data_dwords() as usize];
    user[9] = 320;
    for (command, absolute_branch) in [(0, false), (0x1000_0237, true)] {
        user[13] = command;
        let mut actual = Vec::new();
        for read in &reads {
            if read.is_used(&user).expect("draw uniform condition") {
                actual.push((read.index.evaluate(&user).expect("heap index"), read.kind));
            }
        }
        actual.sort_by_key(|r| r.0);
        actual.dedup();
        let mut expected = vec![(15, HeapReadKind::Constant), ((1 << 21) | 12, HeapReadKind::Raw),
            ((1 << 21) | 14, HeapReadKind::Raw)];
        if absolute_branch {
            expected.insert(1, (0x237, HeapReadKind::Typed(TypedComponent::FromView)));
        }
        assert_eq!(actual, expected);
    }
}

#[cfg(test)]
#[test]
#[ignore = "archived mesh and pixel containers in XORCIST_ARCHIVED_COMPUTE_FIXTURE"]
fn archived_graphics_retains_sources_for_gpu_selected_textures() {
    let path = std::env::var_os("XORCIST_ARCHIVED_COMPUTE_FIXTURE").expect("archive directory");
    for (hash, sparse) in [("b7a81f5b96f4ca93", false), ("43e24028d4a1faef", true)] {
        let guest = std::fs::read(std::path::Path::new(&path).join(format!("{hash}.cdxil")))
            .expect("archived shader");
        assert_eq!(&blake3::hash(&guest).to_hex()[..16], hash);
        let was = super::shader::RAW_VIEWS_HERE.replace(Some(1 << 21));
        let host = super::translate(&guest).expect("translated shader");
        let reads = prove(&guest, &host);
        super::shader::RAW_VIEWS_HERE.set(was);
        let reads = reads.expect("uniform graphics selector proof");
        let mut user = vec![0; host.user_data_dwords() as usize];
        user[8] = 320;
        user[14] = 64;
        let mut inputs: Vec<_> = reads.iter().flat_map(|read| read.index.ready_raw_inputs(&user, |_| None)).collect();
        inputs.sort_by_key(|input| input.byte_offset);
        inputs.dedup();
        let source = (1 << 21) | 96;
        assert!(reads.iter().any(|read| read.kind == HeapReadKind::Raw && read.index.evaluate(&user) == Some(source)));
        assert_eq!(host.root_srvs.contains(&super::SLOT_SPARSE_TEXTURES), sparse);
        assert_eq!(reads.iter().any(|read| read.sparse), sparse);
        let offsets: &[u32] = if sparse { &[64, 68, 76, 80, 84] } else { &[72] };
        assert_eq!(inputs, offsets.iter().map(|&byte_offset| RawSelectorInput {
            descriptor_index: source, byte_offset, constant: false,
        }).collect::<Vec<_>>(), "{hash}");
    }
}

#[cfg(test)]
#[test]
#[ignore = "archived pixel container in XORCIST_ARCHIVED_COMPUTE_FIXTURE"]
fn archived_pixel_proves_gpu_record_offsets_from_the_loop_bounds() {
    let path = std::env::var_os("XORCIST_ARCHIVED_COMPUTE_FIXTURE").expect("archive directory");
    let guest = std::fs::read(std::path::Path::new(&path).join("c0a7fe77b1862e10.pixel.cdxil"))
        .expect("archived pixel shader");
    let view_limit = super::shader::view_heap_limit();
    super::shader::set_view_heap_limit(999_999);
    let was = super::shader::RAW_VIEWS_HERE.replace(Some(0));
    let host = super::translate(&guest).expect("translated pixel shader");
    let reads = prove_with_bounds(&guest, &host, true).expect("sparse reads");
    let without_gpu_bounds = prove_with_bounds(&guest, &host, false).expect("unrefined sparse reads");
    super::shader::set_view_heap_limit(view_limit);
    super::shader::RAW_VIEWS_HERE.set(was);
    let mut user = vec![0; host.user_data_dwords() as usize];
    user[9] = 128 * 32;
    let cbv = |input: RawSelectorInput| match (input.descriptor_index, input.byte_offset, input.constant) {
        (131, 0 | 124, true) => Some(4),
        (131, 32, true) => Some(32),
        (131, 120, true) => Some(0),
        _ => None,
    };
    let offsets = reads.iter().filter(|read| read.sparse && read.index.dependency() == IndexDependency::BoundedVarying)
        .flat_map(|read| {
            let pending = read.pending_selectors(&user, true, cbv).expect("loop bounds");
            assert!(!pending.is_empty(), "{read:?}");
            pending
        }).map(|word| (word.descriptor_index, word.byte_offset, word.constant))
        .collect::<std::collections::BTreeSet<_>>();
    // Both checks have the same guest and DXIL bindings. The unrefined
    // index crosses the intermediate candidate budget before clamping.
    let limit = (1 << super::SPARSE_TEXTURE_BITS) - 1;
    assert!(without_gpu_bounds.iter().filter(|read| read.sparse).any(|read| {
        read.index.dependency() == IndexDependency::BoundedVarying
            && read.index.bounded_candidates_with(&user, limit, cbv).is_none()
    }));
    // Both raw selector loads in the archived DXIL use 304 * record + 80.
    assert_eq!(offsets, [80, 384, 688, 992].map(|byte_offset|
        (128, byte_offset, false)).into_iter().collect());
}

#[cfg(test)]
#[test]
#[ignore = "archived mesh and pixel containers in XORCIST_ARCHIVED_COMPUTE_FIXTURE"]
fn archived_graphics_keeps_dependent_texture_selectors_on_the_gpu() {
    let path = std::env::var_os("XORCIST_ARCHIVED_COMPUTE_FIXTURE").expect("archive directory");
    let input = |slot: u32, byte_offset| RawSelectorInput { descriptor_index: (1 << 21) | slot, byte_offset, constant: false };
    for (hash, sparse) in [("38399c460697b9ae", false), ("68cf7088c42fc83f", true)] {
        let guest = std::fs::read(std::path::Path::new(&path).join(format!("{hash}.cdxil")))
            .expect("archived graphics shader");
        assert_eq!(&blake3::hash(&guest).to_hex()[..16], hash);
        let was = super::shader::RAW_VIEWS_HERE.replace(Some(1 << 21));
        let host = super::translate(&guest).expect("translated shader");
        let reads = prove(&guest, &host);
        super::shader::RAW_VIEWS_HERE.set(was);
        let reads = reads.expect("proof for the original graphics shader");
        let mut user = vec![0; host.user_data_dwords() as usize];
        user[8] = 320;
        user[14] = 64;
        let mut pending: Vec<_> = reads.iter().flat_map(|read| read.index.ready_raw_inputs(&user, |_| None)).collect();
        pending.sort_by_key(|word| (word.descriptor_index, word.byte_offset));
        pending.dedup();
        assert_eq!(host.root_srvs.contains(&super::SLOT_SPARSE_TEXTURES), sparse);
        assert_eq!(reads.iter().any(|read| read.sparse), sparse);
        if sparse {
            assert_eq!(pending, [input(1, 20), input(96, 64), input(96, 68), input(96, 76),
                input(96, 80), input(96, 84), input(96, 88)]);
        } else {
            assert!(pending.contains(&input(96, 72)));
        }
    }
}

#[cfg(test)]
#[test]
#[ignore = "archived mesh and pixel containers in XORCIST_ARCHIVED_COMPUTE_FIXTURE"]
fn archived_pixel_retains_uniform_material_record_selectors() {
    let path = std::env::var_os("XORCIST_ARCHIVED_COMPUTE_FIXTURE").expect("archive directory");
    let guest = std::fs::read(std::path::Path::new(&path).join("769ba9fabad0ed7a.cdxil"))
        .expect("archived pixel shader");
    assert_eq!(&blake3::hash(&guest).to_hex()[..16], "769ba9fabad0ed7a");
    let view_limit = super::shader::view_heap_limit();
    super::shader::set_view_heap_limit(999_999);
    let was = super::shader::RAW_VIEWS_HERE.replace(Some(0));
    let host = super::translate(&guest).expect("translated pixel shader");
    let reads = prove_with_bounds(&guest, &host, true).expect("sparse reads");
    super::shader::set_view_heap_limit(view_limit);
    super::shader::RAW_VIEWS_HERE.set(was);
    let samples = reads.iter().filter(|read| read.sparse).collect::<Vec<_>>();
    assert_eq!(samples.len(), 4);
    let mut user = vec![0; host.user_data_dwords() as usize];
    user[8..=10].copy_from_slice(&[100 * 32, 200 * 32, 300 * 32]);
    user[14] = 36;
    let input = |descriptor_index, byte_offset, constant| RawSelectorInput { descriptor_index, byte_offset, constant };
    let values = std::collections::HashMap::from([
        (input(300, 64, true), 1.0f32.to_bits()),
        (input(186, 36, false), 74),
        (input(300, 60, true), 12.75f32.to_bits()),
        (input(201, 20, false), 2),
        (input(189, 140, false), 0x1234_0003),
        (input(130, 36, false), 10),
        (input(130, 40, false), 20),
        (input(206, 1060, false), 71),
        (input(206, 1064, false), 72),
        (input(206, 1068, false), 73),
    ]);
    let mut indices = Vec::new();
    for read in samples {
        assert_eq!(read.index.dependency(), IndexDependency::GpuUniform, "{read:?}");
        let mut captured = std::collections::HashMap::new();
        for _ in 0..read.selector_rounds(true) {
            let pending = read.pending_selectors(&user, true, |input| captured.get(&input).copied()).unwrap();
            assert!(!pending.is_empty(), "{read:?}");
            for input in pending {
                captured.insert(input, values[&input]);
            }
        }
        let fetch = |input| captured.get(&input).copied();
        assert_eq!(read.is_used_with(&user, true, fetch), Some(true));
        assert_eq!(read.pending_selectors(&user, true, fetch), Some(vec![]));
        indices.push(read.index.evaluate_with(&user, fetch).unwrap());
    }
    indices.sort_unstable();
    assert_eq!(indices, [71, 72, 73, 74]);
}

#[cfg(test)]
#[test]
#[ignore = "archived vertex container in XORCIST_ARCHIVED_COMPUTE_FIXTURE"]
fn archived_vertex_bounds_record_offsets_with_the_loop_exit_counter() {
    let path = std::env::var_os("XORCIST_ARCHIVED_COMPUTE_FIXTURE").expect("archive directory");
    let guest = std::fs::read(std::path::Path::new(&path).join("4e35b816f2f91d68.vertex.cdxil"))
        .expect("archived vertex shader");
    let view_limit = super::shader::view_heap_limit();
    super::shader::set_view_heap_limit(999_999);
    let was = super::shader::RAW_VIEWS_HERE.replace(Some(0));
    let host = super::translate(&guest).expect("translated vertex shader");
    let reads = prove_with_bounds(&guest, &host, true).expect("sparse reads");
    super::shader::set_view_heap_limit(view_limit);
    super::shader::RAW_VIEWS_HERE.set(was);
    let mut user = vec![0; host.user_data_dwords() as usize];
    user[8] = 482_748 * 32;
    let record_count = RawSelectorInput { descriptor_index: 482_776, byte_offset: 0, constant: false };
    let read = reads.iter().find(|read| read.sparse).expect("record-indexed texture");
    assert_eq!(read.pending_selectors(&user, true, |_| None), Some(vec![record_count]));
    let fetch = |input| (input == record_count).then_some(4);
    let expected = [140, 284, 428, 572].map(|byte_offset|
        RawSelectorInput { descriptor_index: 482_831, byte_offset, constant: false });
    assert_eq!(read.pending_selectors(&user, true, fetch), Some(expected.to_vec()));
}

/// Every heap-indexing title compute shader in `XORCIST_TITLE_COMPUTE`
/// (`<hash>.bin`) proves, and what its heap index depends on: a read the
/// proof cannot evaluate from root data keeps the whole-heap preparation.
#[cfg(test)]
#[test]
#[ignore = "a measurement over title compute containers in XORCIST_TITLE_COMPUTE"]
fn title_compute_heap_reads_prove() {
    let dir = std::env::var_os("XORCIST_TITLE_COMPUTE").expect("compute container directory");
    let (mut heap, mut proven, mut root_data) = (0, 0, 0);
    let mut entries: Vec<_> = std::fs::read_dir(&dir).expect("directory").filter_map(Result::ok)
        .map(|entry| entry.path()).filter(|path| path.extension().is_some_and(|e| e == "bin")).collect();
    entries.sort();
    for path in entries {
        let guest = std::fs::read(&path).expect("container");
        let Ok(host) = super::translate(&guest) else { continue };
        if !host.root_srvs.contains(&super::SLOT_STRIDES) { continue }
        heap += 1;
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        let Some(reads) = prove(&guest, &host) else {
            println!("{name}: unproven, root_srvs={:?}", host.root_srvs);
            continue;
        };
        proven += 1;
        let worst = reads.iter().map(|read| read.index.dependency()).max().unwrap_or(IndexDependency::Static);
        root_data += usize::from(worst <= IndexDependency::RootData);
        println!("{name}: {} reads, worst {worst:?}: {:?}", reads.len(),
            reads.iter().map(|read| (read.kind, read.index.dependency())).collect::<Vec<_>>());
    }
    println!("heap-indexing: {heap}, proven: {proven}, all indices from root data: {root_data}");
}
