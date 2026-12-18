//! Finite descriptor domains independent of shader-loaded selector values.
//! A DWORD load contributes the entire u32 domain. No approximation of its
//! value reaches the shader or the native index that the shader selects.

use super::{HeapIndex, IndexDependency, IndexOp, RawSelectorInput};

pub(super) enum Domain {
    Values(Vec<u32>),
    Any,
}

impl Domain {
    pub(super) fn values(self) -> Option<Vec<u32>> {
        match self { Self::Values(values) => Some(values), Self::Any => None }
    }

    pub(super) fn allows(&self, taken: bool) -> bool {
        match self {
            Self::Values(values) => values.iter().any(|&value| (value != 0) == taken),
            Self::Any => true,
        }
    }

    fn union(self, rhs: Self, limit: usize) -> Self {
        match (self, rhs) {
            (Self::Values(mut lhs), Self::Values(rhs)) => {
                lhs.extend(rhs);
                Self::bounded(lhs, limit)
            }
            _ => Self::Any,
        }
    }

    fn bounded(mut values: Vec<u32>, limit: usize) -> Self {
        values.sort_unstable();
        values.dedup();
        if values.len() <= limit { Self::Values(values) } else { Self::Any }
    }

    fn range(last: u32, limit: usize) -> Self {
        if u64::from(last) < limit as u64 { Self::Values((0..=last).collect()) } else { Self::Any }
    }

    fn bits(mask: u32, limit: usize) -> Self {
        if 1u64 << mask.count_ones() > limit as u64 { return Self::Any }
        let mut values = Vec::new();
        let mut subset = mask;
        loop {
            values.push(subset);
            if subset == 0 { break }
            subset = subset.wrapping_sub(1) & mask;
        }
        values.reverse();
        Self::Values(values)
    }

    fn binary(self, rhs: Self, op: &IndexOp, limit: usize) -> Option<Self> {
        if let (Self::Values(lhs), Self::Values(rhs)) = (&self, &rhs)
            && lhs.len().saturating_mul(rhs.len()) <= limit
        {
            let mut out = Vec::new();
            for &a in lhs {
                for &b in rhs { out.push(op.binary(a, b)?) }
            }
            return Some(Self::bounded(out, limit));
        }
        let edge = |subset: fn(u32, usize) -> Self| {
            let values = match (&self, &rhs) {
                (Self::Values(values), _) | (_, Self::Values(values)) => values,
                _ => return Self::Any,
            };
            values.iter().fold(Self::Values(Vec::new()), |result, &value|
                result.union(subset(value, limit), limit))
        };
        Some(match op {
            IndexOp::And => edge(Self::bits),
            IndexOp::UMin => edge(Self::range),
            IndexOp::LShr => match rhs {
                Self::Values(values) if *values.last()? < u32::BITS =>
                    Self::range(u32::MAX >> values[0], limit),
                Self::Values(_) => return None,
                Self::Any => Self::Any,
            },
            IndexOp::Eq | IndexOp::Ne | IndexOp::ULt | IndexOp::UGe | IndexOp::ULe
            | IndexOp::UGt | IndexOp::SLt | IndexOp::SGe | IndexOp::SLe | IndexOp::SGt
            | IndexOp::FloatEq => Self::range(1, limit),
            _ => Self::Any,
        })
    }
}

pub(super) fn domain(index: &HeapIndex, user: &[Option<u32>], limit: usize) -> Option<Domain> {
    let mut stack = Vec::<Domain>::new();
    for op in &index.0 {
        let value = match op {
            IndexOp::Constant(n) => Domain::Values(vec![*n]),
            IndexOp::User(n) => user.get(*n as usize)?.map_or(Domain::Any, |n| Domain::Values(vec![n])),
            IndexOp::RawDword { descriptor, byte_offset, guard, .. }
                if descriptor.dependency() <= IndexDependency::RootData
                    && byte_offset.dependency() <= IndexDependency::RootData
                    && guard.as_ref().is_none_or(|(test, _)| test.dependency() <= IndexDependency::RootData) =>
                Domain::Any,
            IndexOp::RawDword { .. } | IndexOp::RawViewOffset { .. } => return None,
            IndexOp::VaryingBits(bits) => Domain::bits(*bits, limit),
            IndexOp::VaryingRange(last) => Domain::range(*last, limit),
            IndexOp::RasterField(count) => count.checked_sub(1).map_or_else(
                || Domain::Values(Vec::new()), |last| Domain::range(last, limit)),
            IndexOp::Choice { test, yes, no } => {
                if test.dependency() > IndexDependency::RootData
                    && (yes.selector_rounds() != 0 || no.selector_rounds() != 0)
                {
                    return None;
                }
                let edges = domain(test, user, limit)?;
                let mut out = Domain::Values(Vec::new());
                if edges.allows(true) { out = domain(yes, user, limit)? }
                if edges.allows(false) { out = out.union(domain(no, user, limit)?, limit) }
                out
            }
            IndexOp::MayTake { test, .. } => {
                domain(test, user, limit)?;
                Domain::range(1, limit)
            }
            IndexOp::Exclude(excluded) => match stack.pop()? {
                Domain::Values(mut values) => {
                    values.retain(|value| value != excluded);
                    Domain::Values(values)
                }
                Domain::Any => Domain::Any,
            },
            IndexOp::Below => match stack.pop()? {
                Domain::Values(values) => values.into_iter().max().and_then(|n| n.checked_sub(1)).map_or_else(
                    || Domain::Values(Vec::new()), |last| Domain::range(last, limit)),
                Domain::Any => Domain::Any,
            },
            IndexOp::Alternatives => {
                let rhs = stack.pop()?;
                stack.pop()?.union(rhs, limit)
            }
            IndexOp::Unproven | IndexOp::UintToFloat | IndexOp::FloatToUint | IndexOp::FloatMedian => return None,
            binary => {
                let rhs = stack.pop()?;
                stack.pop()?.binary(rhs, binary, limit)?
            }
        };
        stack.push(value);
    }
    (stack.len() == 1).then(|| stack.pop()).flatten()
}

pub(super) fn sources(index: &HeapIndex, user: &[u32], out: &mut Vec<RawSelectorInput>) -> Option<()> {
    for op in &index.0 {
        match op {
            IndexOp::RawDword { descriptor, byte_offset, constant, guard } => {
                if let Some((test, taken)) = guard && (test.evaluate(user)? != 0) != *taken { continue }
                let source = RawSelectorInput::dword(descriptor.evaluate(user)?, byte_offset.evaluate(user)?, *constant)?;
                if !out.contains(&source) { out.push(source) }
            }
            IndexOp::RawViewOffset { .. } => return None,
            IndexOp::Choice { test, yes, no } => {
                if test.selector_rounds() == 0 && (yes.selector_rounds() != 0 || no.selector_rounds() != 0) {
                    sources(test.choose(user, &mut |_| None, yes, no)?, user, out)?;
                } else {
                    sources(test, user, out)?;
                }
            }
            IndexOp::MayTake { test, .. } => sources(test, user, out)?,
            _ => {}
        }
    }
    Some(())
}

#[test]
fn closed_domain_covers_gpu_words_and_unknown_root_rebases() {
    let raw = HeapIndex(vec![IndexOp::RawDword {
        descriptor: Box::new(HeapIndex(vec![IndexOp::Constant(1)])),
        byte_offset: Box::new(HeapIndex(vec![IndexOp::Constant(0)])),
        constant: false, guard: None,
    }]);
    let mut masked = raw.clone();
    masked.0.extend([IndexOp::Constant(5), IndexOp::And, IndexOp::User(0), IndexOp::Add]);
    assert_eq!(domain(&masked, &[Some(10)], 8).and_then(Domain::values), Some(vec![10, 11, 14, 15]));
    assert!(domain(&masked, &[None], 8).and_then(Domain::values).is_none());
    let otherwise = HeapIndex(vec![IndexOp::Constant(40)]);
    let dependent = HeapIndex(vec![IndexOp::Choice {
        test: Box::new(raw), yes: Box::new(masked.clone()), no: Box::new(otherwise.clone()),
    }]);
    assert!(domain(&dependent, &[Some(10)], 8).is_none());
    let choice = HeapIndex(vec![IndexOp::Choice {
        test: Box::new(HeapIndex(vec![IndexOp::User(1)])), yes: Box::new(masked), no: Box::new(otherwise),
    }]);
    assert_eq!(domain(&choice, &[Some(10), None], 8).and_then(Domain::values), Some(vec![10, 11, 14, 15, 40]));
    assert!(domain(&choice, &[Some(10), None], 4).and_then(Domain::values).is_none());
}

#[test]
fn closed_domain_does_not_narrow_undefined_shifts() {
    let shift = HeapIndex(vec![
        IndexOp::User(0), IndexOp::Constant(31), IndexOp::Constant(33), IndexOp::Alternatives, IndexOp::LShr,
    ]);
    assert!(domain(&shift, &[None], 8).is_none());
}

#[test]
fn closed_sources_use_bound_descriptor_and_byte_offset() {
    let word = IndexOp::RawDword {
        descriptor: Box::new(HeapIndex(vec![IndexOp::User(0), IndexOp::Constant(5), IndexOp::LShr])),
        byte_offset: Box::new(HeapIndex(vec![IndexOp::User(1)])),
        constant: false, guard: None,
    };
    let read = super::HeapRead {
        index: HeapIndex(vec![word, IndexOp::Constant(1), IndexOp::And]),
        kind: super::HeapReadKind::Texture { dimension: 2 },
        sparse: true, condition: None, gpu_condition: None, table_entry: None,
    };
    assert_eq!(read.closed_candidates(&[None, Some(12)], 8), Some(vec![0, 1]));
    assert_eq!(read.closed_sources(&[320, 12]), Some(vec![RawSelectorInput {
        descriptor_index: 10, byte_offset: 12, constant: false,
    }]));
    assert!(read.closed_sources(&[320, 13]).is_none());
}
