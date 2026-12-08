use super::{Bin, Cast, Const, Module, Op, Tag, Term, TypeDef, V, opt::map_operands, pred};
use crate::emit::bindless::{HeapIndex, HeapRead, HeapReadKind, IndexDependency, IndexOp, OutputBound, RasterBounds, TypedComponent};
use crate::emit::container::SigElement;
use std::collections::{HashMap, HashSet};

struct IndexBounds<'a> {
    tree: super::opt::Tree,
    blocks: Vec<usize>,
    raster: &'a RasterBounds,
}

#[derive(Clone, Copy)]
struct IndexContext<'a> {
    bounds: &'a IndexBounds<'a>,
    offset_block: Option<usize>,
    use_block: Option<usize>,
    guard_loads: bool,
}

#[derive(Clone, Copy)]
struct LoopBlocks {
    head: usize,
    entry: usize,
    back: usize,
}

fn integer_comparison(op: u8) -> Option<IndexOp> {
    Some(match op {
        pred::EQ => IndexOp::Eq,
        pred::NE => IndexOp::Ne,
        pred::IULT => IndexOp::ULt,
        pred::IUGE => IndexOp::UGe,
        pred::IULE => IndexOp::ULe,
        pred::IUGT => IndexOp::UGt,
        pred::SLT => IndexOp::SLt,
        pred::SGE => IndexOp::SGe,
        pred::SLE => IndexOp::SLe,
        pred::SGT => IndexOp::SGt,
        _ => return None,
    })
}

impl Module {
    pub(in crate::emit) fn sparse_texture_handles(&self) -> Vec<(usize, u32, V, u32)> {
        let mut handles = Vec::new();
        let mut seen = HashSet::new();
        for (block, body) in self.blocks.iter().enumerate() {
            for &id in &body.body {
                let Op::Call(function, args) = &self.insts[id as usize].op else { continue };
                let [_, V::Inst(handle), properties] = args.as_slice() else { continue };
                if self.funcs[*function as usize].name != "dx.op.annotateHandle" { continue }
                let kind = match self.bindless_aggregate(*properties).as_deref() {
                    Some(&[kind @ (2 | 7), 1033]) => kind as u32,
                    _ => continue,
                };
                let Some(index) = self.resource_heap_index(*handle) else { continue };
                if !body.body.contains(handle) || !seen.insert(*handle) { continue }
                let cbv = self.index_reads_heap_cbv(index, 12);
                let (raw, root_base) = self.sparse_selector_inputs(index);
                let wide = !root_base && self.bindless_index(index, true).is_some_and(|index|
                    index.dependency() == IndexDependency::BoundedVarying
                        && index.bounded_candidates(&[], 64).is_none());
                if !root_base && (raw || cbv || wide) {
                    handles.push((block, *handle, index, kind));
                }
            }
        }
        handles
    }

    /// GPU buffer values name guest heap slots. Arithmetic and control-flow
    /// joins can carry those values without making the selector CPU-readable.
    fn sparse_selector_inputs(&self, index: V) -> (bool, bool) {
        let mut pending = vec![index];
        let mut seen = HashSet::new();
        let mut raw = false;
        let mut root_base = false;
        while let Some(value) = pending.pop() {
            let V::Inst(id) = value else { continue };
            if !seen.insert(id) { continue }
            if self.bindless_raw_dword(V::Inst(id), false).is_some() {
                raw = true;
                continue;
            }
            match &self.insts[id as usize].op {
                Op::Bin(_, a, b) | Op::Select(_, a, b) => pending.extend([*a, *b]),
                Op::Cast(_, value) => pending.push(*value),
                Op::Phi(incoming) => pending.extend(incoming.iter().map(|&(value, _)| value)),
                Op::Extract(V::Inst(load), _) => {
                    if let Op::Call(function, args) = &self.insts[*load as usize].op
                        && self.funcs[*function as usize].name == "dx.op.cbufferLoadLegacy.i32"
                        && args.get(1).is_some_and(|&handle| self.is_user_handle(handle))
                    {
                        root_base = true;
                    }
                }
                Op::Call(function, args) if self.funcs[*function as usize].name == "dx.op.binary.i32" =>
                    pending.extend(args.iter().skip(1).copied()),
                _ => {}
            }
        }
        (raw, root_base)
    }

    fn resource_heap_index(&self, id: u32) -> Option<V> {
        let Op::Call(function, args) = &self.insts[id as usize].op else { return None };
        let [opcode, index, sampler, _] = args.as_slice() else { return None };
        (self.funcs[*function as usize].name == "dx.op.createHandleFromHeap"
            && self.int_value(*opcode) == Some(218) && self.int_value(*sampler) == Some(0)).then_some(*index)
    }

    fn index_reads_heap_cbv(&self, value: V, depth: u8) -> bool {
        let V::Inst(id) = value else { return false };
        let Some(depth) = depth.checked_sub(1) else { return false };
        match &self.insts[id as usize].op {
            Op::Bin(_, a, b) => self.index_reads_heap_cbv(*a, depth) || self.index_reads_heap_cbv(*b, depth),
            Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.binary.i32" =>
                args[1..].iter().any(|&v| self.index_reads_heap_cbv(v, depth)),
            Op::Extract(..) => self.bindless_cbv_dword(value).is_some(),
            _ => false,
        }
    }

    pub(in crate::emit) fn move_new_instructions(&mut self, block: usize, first: usize, before: Option<u32>) {
        let body = &mut self.blocks[block].body;
        let pos = before.and_then(|id| body.iter().position(|&i| i == id)).unwrap_or(0);
        let appended = body.len() - first;
        body[pos..].rotate_right(appended);
    }

    pub(in crate::emit) fn block_length(&self, block: usize) -> usize {
        self.blocks[block].body.len()
    }

    pub(in crate::emit) fn set_sparse_texture_index(&mut self, id: u32, index: V) {
        let nonuniform = self.bool(true);
        let Op::Call(_, args) = &mut self.insts[id as usize].op else { unreachable!() };
        let guest_index = args[1];
        args[1] = index;
        args[3] = nonuniform;
        self.tags.insert(id, Tag::SparseTexture(guest_index));
    }

    #[cfg(test)]
    fn bindless_reads(&self) -> Option<Vec<HeapRead>> {
        self.bindless_reads_with_bounds(false)
    }

    #[cfg(test)]
    fn bindless_reads_with_bounds(&self, gpu_bounds: bool) -> Option<Vec<HeapRead>> {
        self.linked_bindless_reads(gpu_bounds, &RasterBounds::default())
    }

    pub(in crate::emit) fn linked_bindless_reads(
        &self, gpu_bounds: bool, raster: &RasterBounds,
    ) -> Option<Vec<HeapRead>> {
        let instructions = self.blocks.iter().enumerate().flat_map(|(block, body)| {
            body.phis.iter().chain(&body.body).map(move |&id| (block, id))
        });
        let mut handles = HashMap::new();
        let mut annotations = HashMap::new();
        let mut reads = Vec::new();
        let sparse_guard = gpu_bounds.then(|| self.entry_guard(true)).flatten();
        let mut block_guards = HashMap::new();
        let mut typed_guard = None;

        for (block, id) in instructions.clone() {
            let Op::Call(function, args) = &self.insts[id as usize].op else { continue };
            if self.funcs[*function as usize].name == "dx.op.createHandleFromHeap" {
                let [opcode, index, sampler, _] = args.as_slice() else { return None };
                match (self.int_value(*opcode), self.int_value(*sampler)) {
                    (Some(218), Some(0)) => {
                        let (index, sparse) = match self.tags.get(&id) {
                            Some(&Tag::SparseTexture(guest)) => (guest, true),
                            _ => (*index, false),
                        };
                        handles.insert(V::Inst(id), (index, block, sparse));
                    }
                    (Some(218), Some(-1) | Some(1)) => continue,
                    _ => return None,
                }
            }
        }
        for (_, id) in instructions.clone() {
            let Op::Call(function, args) = &self.insts[id as usize].op else { continue };
            if self.funcs[*function as usize].name == "dx.op.annotateHandle"
                && let [opcode, handle, properties] = args.as_slice()
                && handles.contains_key(handle)
            {
                let [kind, component] = self.bindless_aggregate(*properties)?.as_slice().try_into().ok()?;
                let kind = match (self.int_value(*opcode), kind) {
                    (Some(216), 1..=9) => HeapReadKind::Texture { dimension: kind as u8 },
                    (Some(216), 10) => HeapReadKind::Typed(match component & 0xff {
                        8 | 9 | 11..=14 => TypedComponent::Float,
                        2 | 4 => TypedComponent::Signed,
                        3 | 5 => TypedComponent::Unsigned,
                        _ => return None,
                    }),
                    (Some(216), 11) => HeapReadKind::Raw,
                    (Some(216), 0x100b | 0x500b) => HeapReadKind::RawUav,
                    (Some(216), 0x1002) if component == 0x105 => HeapReadKind::UintTexture2DUav,
                    (Some(216), 0x1002) if component == 0x409 => HeapReadKind::FloatTexture2DUav,
                    (Some(216), 13) => HeapReadKind::Constant,
                    _ => return None,
                };
                annotations.insert(V::Inst(id), (*handle, kind));
            }
        }
        let bounds = (gpu_bounds && (handles.values().any(|&(_, _, sparse)| sparse)
            || self.tags.values().any(|tag| *tag == Tag::TypedByView))).then(|| {
            let mut blocks = vec![0; self.insts.len()];
            for (block, id) in instructions.clone() {
                blocks[id as usize] = block;
            }
            IndexBounds { tree: self.dominator_tree(), blocks, raster }
        });
        let mut read_handles = HashSet::new();
        for (_, id) in instructions.clone() {
            let inst = &self.insts[id as usize];
            let mut operands = inst.op.clone();
            let mut handle_uses = 0;
            let mut annotation_uses = 0;
            map_operands(&mut operands, |value| {
                handle_uses += usize::from(handles.contains_key(&value));
                annotation_uses += usize::from(annotations.contains_key(&value));
                value
            });
            if handle_uses == 0 && annotation_uses == 0 {
                continue;
            }
            if handle_uses == 1 && annotation_uses == 0 && annotations.contains_key(&V::Inst(id)) {
                continue;
            }
            let Op::Call(function, args) = &inst.op else { return None };
            let &(handle, kind) = annotations.get(args.get(1)?)?;
            let name = &self.funcs[*function as usize].name;
            let opcode = self.int_value(args[0])?;
            let read = match kind {
                HeapReadKind::Raw => (opcode == 139 && name.starts_with("dx.op.rawBufferLoad."))
                    || (opcode == 72 && name == "dx.op.getDimensions"),
                HeapReadKind::RawUav => match opcode {
                    78 => name == "dx.op.atomicBinOp.i32",
                    79 => name == "dx.op.atomicCompareExchange.i32",
                    139 => name.starts_with("dx.op.rawBufferLoad."),
                    140 => name.starts_with("dx.op.rawBufferStore."),
                    _ => false,
                },
                HeapReadKind::UintTexture2DUav => match opcode {
                    78 => name == "dx.op.atomicBinOp.i32",
                    79 => name == "dx.op.atomicCompareExchange.i32",
                    _ => false,
                },
                HeapReadKind::FloatTexture2DUav => match opcode {
                    66 => name == "dx.op.textureLoad.f32",
                    67 => name == "dx.op.textureStore.f32",
                    _ => false,
                },
                HeapReadKind::Typed(component) => opcode == 68 && match component {
                    TypedComponent::Float => matches!(name.as_str(), "dx.op.bufferLoad.f16" | "dx.op.bufferLoad.f32"),
                    _ => matches!(name.as_str(), "dx.op.bufferLoad.i16" | "dx.op.bufferLoad.i32"),
                },
                HeapReadKind::Texture { .. } => {
                    let intrinsic = match opcode {
                        60 => "dx.op.sample.",
                        61 => "dx.op.sampleBias.",
                        62 => "dx.op.sampleLevel.",
                        63 => "dx.op.sampleGrad.",
                        64 => "dx.op.sampleCmp.",
                        65 => "dx.op.sampleCmpLevelZero.",
                        66 => "dx.op.textureLoad.",
                        72 => "dx.op.getDimensions",
                        73 => "dx.op.textureGather.",
                        74 => "dx.op.textureGatherCmp.",
                        81 => "dx.op.calculateLOD.",
                        _ => return None,
                    };
                    name.starts_with(intrinsic)
                }
                HeapReadKind::Constant => (opcode == 58 && name.starts_with("dx.op.cbufferLoad."))
                    || (opcode == 59 && name.starts_with("dx.op.cbufferLoadLegacy.")),
            };
            if !read || handle_uses != 0 || annotation_uses != 1 {
                return None;
            }
            let (index, block, sparse) = handles[&handle];
            let typed_by_view = self.tags.get(&id) == Some(&Tag::TypedByView)
                && matches!(kind, HeapReadKind::Typed(_));
            let index = if let Some(bounds) = bounds.as_ref().filter(|_| sparse || typed_by_view) {
                self.linked_selector_index(index, bounds, Some(block))?
            } else {
                self.bindless_index(index, true)?
            };
            if matches!(kind, HeapReadKind::RawUav | HeapReadKind::UintTexture2DUav | HeapReadKind::FloatTexture2DUav)
                && index.dependency() > IndexDependency::RootData
            {
                return None;
            }
            let condition = self.bindless_condition(block).or_else(|| {
                if !typed_by_view { return None }
                let (test, side) = typed_guard.get_or_insert_with(|| self.entry_guard(false)).as_ref()?;
                Some((test.clone(), side[block]?))
            });
            let gpu_condition = if (sparse || typed_by_view && index.dependency() > IndexDependency::RootData)
                && condition.is_none()
            {
                bounds.as_ref().and_then(|bounds| block_guards.entry(block).or_insert_with(||
                    self.sparse_block_guard(block, bounds)).clone())
                    .or_else(|| sparse_guard.as_ref().and_then(|(test, side)| Some((test.clone(), side[block]?))))
            } else {
                None
            };
            let kind = if typed_by_view {
                HeapReadKind::Typed(TypedComponent::FromView)
            } else {
                kind
            };
            let read = HeapRead { kind, index, sparse, condition, gpu_condition, table_entry: None };
            if !reads.contains(&read) {
                reads.push(read);
            }
            read_handles.insert(handle);
        }
        if read_handles.len() != handles.len() {
            return None;
        }
        let words: HashSet<_> = reads.iter().filter(|read| matches!(read.kind, HeapReadKind::Typed(_)))
            .filter_map(|read| read.index.affine_table_entry().map(|(word, _)| word))
            .collect();
        for word in words {
            let mut edges = HashSet::new();
            for (&handle, &(index, _, sparse)) in &handles {
                if !sparse && self.bindless_index(index, false).and_then(|index| index.affine_table_entry())
                    .is_some_and(|(source, _)| source == word)
                {
                    let mut edge = (index, handle);
                    loop {
                        edges.insert(edge);
                        let V::Inst(id) = edge.0 else { break };
                        let parent = match &self.insts[id as usize].op {
                            Op::Bin(_, source, _) => *source,
                            Op::Call(_, args) => args[1],
                            Op::Extract(..) => break,
                            _ => break,
                        };
                        edge = (parent, edge.0);
                    }
                }
            }
            let values: HashSet<_> = edges.iter().map(|&(source, _)| source).collect();
            let mut safe = !edges.is_empty();
            for (_, id) in instructions.clone() {
                let mut op = self.insts[id as usize].op.clone();
                let extract = matches!(op, Op::Extract(..));
                map_operands(&mut op, |source| {
                    if values.contains(&source) || self.user_dword(source) == Some(word) {
                        safe &= edges.contains(&(source, V::Inst(id)));
                    }
                    if !extract && self.user_row(source) == Some(word / 4) {
                        safe = false;
                    }
                    source
                });
            }
            for block in &self.blocks {
                if let Some(Term::CondBr(source, ..)) = block.term {
                    safe &= !values.contains(&source) && self.user_dword(source) != Some(word);
                }
            }
            if safe {
                for read in &mut reads {
                    read.table_entry = read.table_entry.or_else(|| read.index.affine_table_entry()
                        .filter(|&(source, _)| source == word));
                }
            }
        }
        Some(reads)
    }

    fn bindless_aggregate(&self, value: V) -> Option<Vec<i64>> {
        let V::Const(i) = value else { return None };
        let Const::Aggregate(elements) = &self.consts[i as usize].1 else { return None };
        elements.iter().map(|&i| self.int_value(V::Const(i))).collect()
    }

    fn bindless_condition(&self, block: usize) -> Option<(HeapIndex, bool)> {
        if block == 0 {
            return None;
        }
        // Guard the handle's creation itself. A guarded load is insufficient
        // when the descriptor still has a handle on the other branch.
        let Some(Term::CondBr(test, yes, no)) = self.blocks[0].term else { return None };
        if (yes == block) == (no == block) {
            return None;
        }
        if self.blocks.iter().skip(1).any(|b| match b.term {
            Some(Term::Br(to)) => to == block,
            Some(Term::CondBr(_, yes, no)) => yes == block || no == block,
            _ => false,
        }) {
            return None;
        }
        Some((self.bindless_index(test, false)?, yes == block))
    }

    /// A Draw-uniform entry branch can guard every handle creation in its
    /// exclusive subgraph, including blocks inside loops. If both sides
    /// can reach a block, its handles need unconditional admission.
    fn entry_guard(&self, gpu: bool) -> Option<(HeapIndex, Vec<Option<bool>>)> {
        let Some(Term::CondBr(test, yes, no)) = self.blocks.first()?.term else { return None };
        let test = self.bindless_index(test, gpu)?;
        if gpu && test.dependency() != IndexDependency::GpuUniform { return None }
        let reach = self.reached_from(yes).into_iter().zip(self.reached_from(no))
            .map(|(yes, no)| (yes != no).then_some(yes)).collect();
        Some((test, reach))
    }

    fn bindless_index(&self, value: V, allow_dynamic: bool) -> Option<HeapIndex> {
        let mut ops = Vec::new();
        self.push_index(value, &mut ops, 0, &mut 128, allow_dynamic, None)?;
        Some(HeapIndex(ops))
    }

    fn linked_selector_index(&self, value: V, bounds: &IndexBounds<'_>, use_block: Option<usize>) -> Option<HeapIndex> {
        let context = Some(IndexContext { bounds, offset_block: None, use_block, guard_loads: true });
        let mut ops = Vec::new();
        self.push_index(value, &mut ops, 0, &mut 128, true, context)?;
        Some(HeapIndex(ops))
    }

    fn guard_operand(&self, value: V, bounds: &IndexBounds<'_>) -> Option<HeapIndex> {
        // The guard can load a DWORD from a vector or follow an aligned
        // address using the same index proof as the guarded read. Avoid
        // recursively discovering load guards while building the condition.
        let context = Some(IndexContext { bounds, offset_block: None, use_block: None, guard_loads: false });
        let mut ops = Vec::new();
        self.push_index(value, &mut ops, 0, &mut 128, true, context)?;
        Some(HeapIndex(ops))
    }

    fn uniform_guard_operand(&self, value: V, bounds: &IndexBounds<'_>) -> Option<HeapIndex> {
        self.guard_operand(value, bounds).filter(|index| index.dependency() <= IndexDependency::GpuUniform)
    }

    /// Two incoming values at a join can be correlated with an exact
    /// condition when their paths are reached through separate branch edges.
    fn phi_choice(&self, id: u32, incoming: &[(V, usize)], bounds: &IndexBounds<'_>) -> Option<(V, V, V)> {
        let &[(first, a), (second, b)] = incoming else { return None };
        let join = bounds.blocks[id as usize];
        let entry = *bounds.tree.idom.get(join)?;
        let Some(Term::CondBr(test, yes, no)) = self.blocks.get(entry)?.term else { return None };
        if yes == no || entry == join { return None }
        let through = |target: usize, pred: usize| {
            if target == join { pred == entry }
            else { bounds.tree.preds[target][..] == [entry] && super::opt::dominates(&bounds.tree.idom, target, pred) }
        };
        match (through(yes, a), through(no, a), through(yes, b), through(no, b)) {
            (true, false, false, true) => Some((test, first, second)),
            (false, true, true, false) => Some((test, second, first)),
            _ => None,
        }
    }

    fn sparse_guard_index(&self, value: V, bounds: &IndexBounds<'_>, depth: u8) -> Option<HeapIndex> {
        self.masked_sparse_guard_index(value, u32::MAX, bounds, depth)
    }

    fn masked_sparse_guard_index(
        &self, value: V, mask: u32, bounds: &IndexBounds<'_>, depth: u8,
    ) -> Option<HeapIndex> {
        let depth = depth.checked_sub(1)?;
        let masked = |mut index: HeapIndex| {
            if mask != u32::MAX { index.0.extend([IndexOp::Constant(mask), IndexOp::And]); }
            index
        };
        let source = self.wave_value(value, 6);
        if source != value {
            return self.masked_sparse_guard_index(source, mask, bounds, depth)
                .filter(|index| index.dependency() <= IndexDependency::GpuUniform);
        }
        if self.types[self.type_of(value).0 as usize] == TypeDef::Int(1)
            && let Some(value) = self.int_value(value)
        {
            return Some(HeapIndex(vec![IndexOp::Constant(u32::from(value != 0) & mask)]));
        }
        if let Some(field) = self.raster_field(value, bounds) {
            return Some(masked(field));
        }
        if let Some(index) = self.guard_operand(value, bounds)
            && (index.dependency() <= IndexDependency::GpuUniform
                || matches!(index.0.as_slice(), [IndexOp::VaryingBits(mask)] if mask.count_ones() <= 6)
                || matches!(index.0.as_slice(), [IndexOp::RawDword { byte_offset, .. }] if byte_offset.has_offset_bound()))
        {
            return Some(masked(index));
        }
        let V::Inst(id) = value else { return None };
        let inst = &self.insts[id as usize];
        let operand = |value, mask| self.masked_sparse_guard_index(value, mask, bounds, depth).or_else(|| {
            let mask = if self.types[self.type_of(value).0 as usize] == TypeDef::Int(1) { mask & 1 } else { mask };
            (mask.count_ones() <= 6).then(|| HeapIndex(vec![IndexOp::VaryingBits(mask)]))
        });
        let choice = |test, yes, no| {
            Some(HeapIndex(vec![IndexOp::Choice {
                test: Box::new(operand(test, u32::MAX)?), yes: Box::new(operand(yes, mask)?), no: Box::new(operand(no, mask)?),
            }]))
        };
        let (op, a, b) = match &inst.op {
            Op::Select(test, yes, no) => return choice(*test, *yes, *no),
            Op::Phi(incoming) => {
                if let Some((test, yes, no)) = self.phi_choice(id, incoming, bounds)
                    && let Some(index) = choice(test, yes, no)
                {
                    return Some(index);
                }
                let values = self.phi_values(value);
                let (&first, rest) = values.split_first()?;
                let mut index = operand(first, mask)?;
                for &value in rest {
                    index.0.extend(operand(value, mask)?.0);
                    index.0.push(IndexOp::Alternatives);
                }
                return Some(index);
            }
            // A small flag field stays bounded even when one Phi input is
            // unknown. Carry the mask to each input before choosing the edge.
            Op::Bin(Bin::And, a, b) if self.types[inst.ty.0 as usize] == TypeDef::Int(32) => {
                if let Some(bits) = self.int_value(*a) { return operand(*b, mask & bits as u32); }
                if let Some(bits) = self.int_value(*b) { return operand(*a, mask & bits as u32); }
                (IndexOp::And, *a, *b)
            }
            Op::Bin(op, a, b) if matches!(self.types[inst.ty.0 as usize], TypeDef::Int(1 | 32)) => (
                match op {
                    Bin::And => IndexOp::And,
                    Bin::Or => IndexOp::Or,
                    Bin::Add if self.types[inst.ty.0 as usize] == TypeDef::Int(32) => IndexOp::Add,
                    Bin::Mul if self.types[inst.ty.0 as usize] == TypeDef::Int(32) => IndexOp::Mul,
                    Bin::Shl if self.types[inst.ty.0 as usize] == TypeDef::Int(32) => IndexOp::Shl,
                    Bin::LShr if self.types[inst.ty.0 as usize] == TypeDef::Int(32) => IndexOp::LShr,
                    _ => return None,
                }, *a, *b,
            ),
            Op::Cmp(op, a, b) if self.types[self.type_of(*a).0 as usize] == TypeDef::Int(32)
                || self.types[self.type_of(*a).0 as usize] == TypeDef::Int(1) && matches!(*op, pred::EQ | pred::NE) =>
                (integer_comparison(*op)?, *a, *b),
            _ => return None,
        };
        let mut left = operand(a, u32::MAX)?;
        left.0.extend(operand(b, u32::MAX)?.0);
        left.0.push(op);
        Some(masked(left))
    }

    fn sparse_zero_predicate(&self, value: V, bounds: &IndexBounds<'_>, depth: u8) -> Option<HeapIndex> {
        let depth = depth.checked_sub(1)?;
        let V::Inst(id) = value else { return None };
        let varying = || HeapIndex(vec![IndexOp::VaryingBits(1)]);
        match self.insts[id as usize].op {
            Op::Cmp(pred::EQ | pred::NE, a, b) if self.int_value(a) == Some(0) || self.int_value(b) == Some(0) => {
                self.linked_selector_index(value, bounds, None).filter(|test| !test.needs_narrowing(64))
            }
            Op::Select(test, yes, no) if self.types[self.type_of(value).0 as usize] == TypeDef::Int(1) => {
                let arm = |value| self.sparse_zero_predicate(value, bounds, depth)
                    .or_else(|| self.sparse_guard_index(value, bounds, 12));
                let test = arm(test);
                let yes = arm(yes);
                let no = arm(no);
                if yes.is_none() && no.is_none() { return None }
                Some(HeapIndex(vec![IndexOp::Choice {
                    test: Box::new(test.unwrap_or_else(varying)),
                    yes: Box::new(yes.unwrap_or_else(varying)),
                    no: Box::new(no.unwrap_or_else(varying)),
                }]))
            }
            Op::Cmp(pred::OLT, V::Const(zero), V::Inst(cast))
                if matches!(self.consts[zero as usize].1, Const::Float(0 | 0x80000000)) =>
            {
                let Op::Cast(Cast::Bitcast, V::Inst(phi)) = self.insts[cast as usize].op else { return None };
                let Op::Phi(incoming) = &self.insts[phi as usize].op else { return None };
                let join = bounds.blocks[phi as usize];
                let entry = *bounds.tree.idom.get(join)?;
                let Some(Term::CondBr(test, yes, no)) = self.blocks.get(entry)?.term else { return None };
                if yes == no { return None }
                // A direct edge through the zero predecessor makes the
                // ordered comparison false. The other paths may use a pixel value.
                let is_zero_edge = |from: usize| {
                    bounds.tree.preds[from][..] == [entry]
                        && matches!(self.blocks[from].term, Some(Term::Br(to)) if to == join)
                        && incoming.iter().any(|&(value, pred)| pred == from
                            && matches!(self.int_value(value), Some(0 | -2147483648)))
                };
                let false_value = || HeapIndex(vec![IndexOp::Constant(0)]);
                let (yes, no) = match (is_zero_edge(yes), is_zero_edge(no)) {
                    (true, false) => (false_value(), varying()),
                    (false, true) => (varying(), false_value()),
                    _ => return None,
                };
                let test = self.sparse_zero_predicate(test, bounds, depth)?;
                Some(HeapIndex(vec![IndexOp::Choice { test: Box::new(test), yes: Box::new(yes), no: Box::new(no) }]))
            }
            _ => None,
        }
    }

    fn dominating_conditions<'a>(
        &'a self, block: usize, bounds: &'a IndexBounds<'_>,
    ) -> impl Iterator<Item = (V, bool)> + 'a {
        let valid = |block| block != 0 && block != usize::MAX;
        std::iter::successors(valid(block).then_some(block), move |&block| {
            let parent = bounds.tree.idom[block];
            valid(parent).then_some(parent)
        }).filter_map(move |block| {
            let [parent] = bounds.tree.preds[block][..] else { return None };
            let Some(Term::CondBr(test, yes, no)) = self.blocks[parent].term else { return None };
            (yes != no).then_some((test, block == yes))
        })
    }

    fn sparse_block_guard(&self, block: usize, bounds: &IndexBounds<'_>) -> Option<(HeapIndex, bool)> {
        let mut tests = Vec::new();
        for (test, taken) in self.dominating_conditions(block, bounds) {
            let ordinary = self.sparse_guard_index(test, bounds, 12);
            if ordinary.as_ref().is_none_or(|guard| guard.dependency() == IndexDependency::BoundedVarying)
                && let Some(predicate) = self.sparse_zero_predicate(test, bounds, 8)
                && ordinary.as_ref() != Some(&predicate)
            {
                tests.push((predicate, taken));
            }
            if let Some(ordinary) = ordinary {
                tests.push((ordinary, taken));
            }
        }
        let mut guard = None::<HeapIndex>;
        for (test, taken) in tests.into_iter().rev() {
            let test = if test.dependency() == IndexDependency::BoundedVarying {
                HeapIndex(vec![IndexOp::MayTake { test: Box::new(test), taken }])
            } else if taken {
                test
            } else {
                let mut test = test;
                test.0.extend([IndexOp::Constant(0), IndexOp::Eq]);
                test
            };
            guard = Some(match guard {
                Some(outer) => HeapIndex(vec![IndexOp::Choice {
                    test: Box::new(outer), yes: Box::new(test), no: Box::new(HeapIndex(vec![IndexOp::Constant(0)])),
                }]),
                None => test,
            });
        }
        guard.map(|test| (test, true))
    }

    pub(in crate::emit) fn raster_output_bounds(&self, outputs: &[SigElement]) -> Vec<OutputBound> {
        let mut writes = HashMap::<(u32, u8), Vec<Option<V>>>::new();
        for &id in self.blocks.iter().flat_map(|block| &block.body) {
            let Op::Call(function, args) = &self.insts[id as usize].op else { continue };
            let name = &self.funcs[*function as usize].name;
            if !name.starts_with("dx.op.storeOutput.") && !name.starts_with("dx.op.storeVertexOutput.") { continue }
            let [_, sig, row, col, value, ..] = args.as_slice() else { return Vec::new() };
            let Some(sig) = self.int_value(*sig).and_then(|n| u32::try_from(n).ok()) else { return Vec::new() };
            let Some(col) = self.int_value(*col).and_then(|n| u8::try_from(n).ok()) else { return Vec::new() };
            let value = (self.int_value(*row) == Some(0) && matches!(name.as_str(),
                "dx.op.storeOutput.i32" | "dx.op.storeVertexOutput.i32"))
                .then_some(*value);
            writes.entry((sig, col)).or_default().push(value);
        }
        writes.into_iter().filter_map(|((id, component), values)| {
            let output = outputs.get(id as usize)?;
            if output.kind != 0 || output.comp != 5 || component >= output.cols { return None }
            let values = values.into_iter().collect::<Option<Vec<_>>>()?;
            let last = values.iter().try_fold(0, |last, &value|
                Some(last.max(self.static_upper(value, &HashMap::new(), 16)?)));
            let fields = if last.is_none() {
                [16, 24].into_iter().filter_map(|shift| {
                    let mut field = Vec::new();
                    let mut budget = 128;
                    for (i, &value) in values.iter().enumerate() {
                        self.project_output(value, 255 << shift, &mut field, &mut budget)?;
                        if i != 0 { field.push(IndexOp::Alternatives); }
                    }
                    field.extend([IndexOp::Constant(shift), IndexOp::LShr]);
                    Some((shift, HeapIndex(field)))
                }).collect::<Vec<_>>()
            } else { Vec::new() };
            (last.is_some() || !fields.is_empty()).then(|| OutputBound {
                name: output.name.clone(), semantic: output.index, component, last, fields, user: Vec::new(),
            })
        }).collect()
    }

    /// Project a packed output before tracing its raw selectors. Bits outside
    /// the field can depend on unrelated vertex data and on different loads.
    fn project_output(&self, value: V, mask: u32, out: &mut Vec<IndexOp>, budget: &mut u8) -> Option<()> {
        *budget = budget.checked_sub(1)?;
        let constant = |value| self.int_value(value).map(|value| value as u32);
        if mask == 0 || self.static_upper(value, &HashMap::new(), 8)
            .is_some_and(|last| last < (1 << mask.trailing_zeros()))
        {
            out.push(IndexOp::Constant(0));
            return Some(());
        }
        if let Some(value) = constant(value) {
            out.push(IndexOp::Constant(value & mask));
            return Some(());
        }
        let V::Inst(id) = value else { return None };
        match &self.insts[id as usize].op {
            Op::Phi(incoming) => {
                for (i, &(value, _)) in incoming.iter().enumerate() {
                    self.project_output(value, mask, out, budget)?;
                    if i != 0 { out.push(IndexOp::Alternatives); }
                }
            }
            &Op::Select(_, yes, no) => {
                self.project_output(yes, mask, out, budget)?;
                self.project_output(no, mask, out, budget)?;
                out.push(IndexOp::Alternatives);
            }
            &Op::Bin(Bin::And, a, b) => {
                let (other, bits) = constant(a).map(|c| (b, c)).or_else(|| Some((a, constant(b)?)))?;
                self.project_output(other, mask & bits, out, budget)?;
            }
            &Op::Bin(Bin::Shl, a, b) => {
                let shift = constant(b)?;
                self.project_output(a, mask.checked_shr(shift)?, out, budget)?;
                out.extend([IndexOp::Constant(shift), IndexOp::Shl]);
            }
            &Op::Bin(Bin::Or, a, b) => {
                self.project_output(a, mask, out, budget)?;
                self.project_output(b, mask, out, budget)?;
                out.push(IndexOp::Or);
            }
            &Op::Bin(Bin::Add, a, b) => {
                let low = mask & mask.wrapping_neg();
                let (low_mask, needs_mask) = if [a, b].into_iter().all(|value| self.zero_low_bits(value, low - 1)) {
                    ((!0u32) << mask.trailing_zeros(), true)
                } else {
                    (u32::MAX, mask != u32::MAX)
                };
                self.project_output(a, low_mask, out, budget)?;
                self.project_output(b, low_mask, out, budget)?;
                out.push(IndexOp::Add);
                if needs_mask { out.extend([IndexOp::Constant(mask), IndexOp::And]); }
            }
            Op::Cast(Cast::FpToUi, _) => {
                let count = self.bounded_float_to_uint(value)? + 1;
                if mask & (u32::from(count).next_power_of_two() - 1) == 0 {
                    out.push(IndexOp::Constant(0));
                } else {
                    out.extend([IndexOp::RasterField(count), IndexOp::Constant(mask), IndexOp::And]);
                }
            }
            _ => {
                let (descriptor, offset, _, component) = self.bindless_raw_dword(value, true)?;
                let descriptor = self.bindless_index(descriptor, false)?;
                let mut bytes = Vec::new();
                self.project_output(offset, u32::MAX, &mut bytes, budget)?;
                if component != 0 { bytes.extend([IndexOp::Constant(component * 4), IndexOp::Add]); }
                let byte_offset = HeapIndex(bytes);
                if !byte_offset.has_offset_bound() { return None }
                out.push(IndexOp::RawDword {
                    descriptor: Box::new(descriptor), byte_offset: Box::new(byte_offset), constant: false, guard: None,
                });
                out.extend([IndexOp::Constant(mask), IndexOp::And]);
            }
        }
        Some(())
    }

    fn zero_low_bits(&self, value: V, mask: u32) -> bool {
        if mask == 0 { return true }
        if let Some(value) = self.int_value(value) { return value as u32 & mask == 0 }
        let V::Inst(id) = value else { return false };
        match self.insts[id as usize].op {
            Op::Bin(Bin::Shl, _, b) => self.int_value(b).is_some_and(|shift| shift >= i64::from(mask.count_ones())),
            Op::Bin(Bin::And, a, b) => [a, b].into_iter().any(|value|
                self.int_value(value).is_some_and(|value| value as u32 & mask == 0)),
            _ => false,
        }
    }

    /// Bound a small f32-to-i32 selector by evaluating its pure slice for
    /// every value of a masked input. Keep repeated uses of that input equal.
    fn bounded_float_to_uint(&self, value: V) -> Option<u16> {
        let mut pending = vec![value];
        let mut seen = HashSet::new();
        while let Some(value) = pending.pop() {
            let V::Inst(id) = value else { continue };
            if !seen.insert(id) { continue }
            if seen.len() > 64 { return None }
            let op = &self.insts[id as usize].op;
            if let &Op::Bin(Bin::And, a, b) = op
                && let Some(mask) = self.int_value(a).or_else(|| self.int_value(b)).filter(|n| (0..=255).contains(n))
                && let Some(last) = (0..=mask as u32).try_fold(0, |last, input| {
                    let result = self.eval_output_slice(value, V::Inst(id), input, &mut HashMap::new(), 32)?;
                    Some(last.max(u16::try_from(result).ok().filter(|&n| n <= 255)?))
                })
            {
                return Some(last);
            }
            let mut op = op.clone();
            if matches!(op, Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..)) {
                map_operands(&mut op, |operand| { pending.push(operand); operand });
            }
        }
        None
    }

    fn eval_output_slice(&self, value: V, leaf: V, input: u32, memo: &mut HashMap<u32, u32>, depth: u8) -> Option<u32> {
        let depth = depth.checked_sub(1)?;
        if value == leaf { return Some(input) }
        if let V::Const(id) = value {
            return match self.consts[id as usize].1 {
                Const::Float(bits) => Some(bits),
                Const::Int(value) => Some(value as u32),
                _ => None,
            };
        }
        let V::Inst(id) = value else { return None };
        if let Some(&known) = memo.get(&id) { return Some(known) }
        let mut eval = |value| self.eval_output_slice(value, leaf, input, memo, depth);
        let inst = &self.insts[id as usize];
        let result = match inst.op {
            Op::Bin(Bin::Mul, a, b) if self.types[inst.ty.0 as usize] == TypeDef::Float => {
                (f32::from_bits(eval(a)?) * f32::from_bits(eval(b)?)).to_bits()
            }
            Op::Bin(bin, a, b) if self.types[inst.ty.0 as usize] == TypeDef::Int(32) => {
                let (a, b) = (eval(a)?, eval(b)?);
                match bin {
                    Bin::Add => a.wrapping_add(b),
                    Bin::Sub => a.wrapping_sub(b),
                    Bin::Mul => a.wrapping_mul(b),
                    Bin::And => a & b,
                    Bin::Shl => a.checked_shl(b)?,
                    Bin::LShr => a.checked_shr(b)?,
                    _ => return None,
                }
            }
            Op::Cast(Cast::Bitcast, value) => eval(value)?,
            Op::Cast(Cast::UiToFp, value) => (eval(value)? as f32).to_bits(),
            Op::Cast(Cast::FpToUi, value) => {
                let value = f32::from_bits(eval(value)?);
                if !(0.0..256.0).contains(&value) { return None }
                value as u32
            }
            Op::Cmp(op, a, b) => {
                let (a, b) = (eval(a)?, eval(b)?);
                u32::from(match op {
                    pred::EQ => a == b,
                    pred::IULT => a < b,
                    pred::OEQ => f32::from_bits(a) == f32::from_bits(b),
                    _ => return None,
                })
            }
            Op::Select(test, yes, no) => if eval(test)? != 0 { eval(yes)? } else { eval(no)? },
            _ => return None,
        };
        memo.insert(id, result);
        Some(result)
    }

    /// Inclusive unsigned range from a clamped value or a union of clamped values.
    fn static_upper(&self, value: V, raster: &HashMap<(u32, u8), u32>, depth: u8) -> Option<u32> {
        let depth = depth.checked_sub(1)?;
        let constant = |value| u32::try_from(self.int_value(value)?).ok();
        if let Some(last) = constant(value) { return Some(last) }
        let V::Inst(id) = value else { return None };
        let upper = |value| self.static_upper(value, raster, depth);
        match &self.insts[id as usize].op {
            Op::Call(function, args) if self.funcs[*function as usize].name == "dx.op.loadInput.i32" => {
                let [op, sig, row, col, ..] = args.as_slice() else { return None };
                if self.int_value(*op) != Some(4) || self.int_value(*row) != Some(0) { return None }
                raster.get(&(constant(*sig)?, u8::try_from(constant(*col)?).ok()?)).copied()
            }
            Op::Select(test, yes, no) => {
                if let V::Inst(i) = *test && let Op::Cmp(op, a, b) = self.insts[i as usize].op {
                    if op == pred::IULT && *yes == a && *no == b { return constant(a) }
                    if op == pred::IUGT && *yes == b && *no == a { return constant(b) }
                    if op == pred::IULT && *yes == a { return Some(constant(b)?.checked_sub(1)?.max(upper(*no)?)); }
                    if op == pred::IUGT && *yes == b { return Some(constant(a)?.checked_sub(1)?.max(upper(*no)?)); }
                }
                Some(upper(*yes)?.max(upper(*no)?))
            }
            Op::Phi(incoming) => incoming.iter().try_fold(0, |last, &(value, _)| Some(last.max(upper(value)?))),
            Op::Bin(Bin::And, a, b) => constant(*a).or_else(|| constant(*b)),
            Op::Bin(Bin::Shl, a, b) => {
                let factor = 1u32.checked_shl(constant(*b)?)?;
                upper(*a)?.checked_mul(factor)
            }
            _ => None,
        }
    }

    fn raster_field(&self, candidate: V, bounds: &IndexBounds<'_>) -> Option<HeapIndex> {
        let V::Inst(candidate) = candidate else { return None };
        let (source, mask) = match self.insts[candidate as usize].op {
            Op::Bin(Bin::And, a, b) => self.int_value(b).map(|mask| (a, mask as u32))
                .or_else(|| Some((b, self.int_value(a)? as u32)))?,
            _ => (V::Inst(candidate), u32::MAX),
        };
        let V::Inst(source) = source else { return None };
        let (source, right) = match self.insts[source as usize].op {
            Op::Bin(Bin::LShr, V::Inst(input), shift) => (input, u32::try_from(self.int_value(shift)?).ok()?),
            _ => (source, 0),
        };
        let (id, left) = match self.insts[source as usize].op {
            Op::Bin(Bin::Shl, V::Inst(input), shift) => (input, u32::try_from(self.int_value(shift)?).ok()?),
            _ => (source, 0),
        };
        let Op::Call(function, args) = &self.insts[id as usize].op else { return None };
        let possible = mask & u32::MAX.checked_shl(left)?.checked_shr(right)?;
        let count = u16::try_from(possible).ok()?.checked_add(1)?;
        if !count.is_power_of_two() || count > 256 { return None }
        if self.funcs[*function as usize].name != "dx.op.loadInput.i32" { return None }
        let [op, sig, row, col, ..] = args.as_slice() else { return None };
        if self.int_value(*op) != Some(4) || self.int_value(*row) != Some(0) { return None }
        if count == 256 && let Some(shift) = right.checked_sub(left)
            && let Some(field) = bounds.raster.fields.get(&(
                u32::try_from(self.int_value(*sig)?).ok()?, u8::try_from(self.int_value(*col)?).ok()?, shift,
            ))
        {
            return Some(field.clone());
        }
        let last = self.static_upper(V::Inst(id), &bounds.raster.upper, 1)
            .and_then(|last| u32::try_from(u64::from(last) << left).ok())
            .unwrap_or(u32::MAX).checked_shr(right)?;
        let count = u32::from(count).min(last.saturating_add(1)) as u16;
        Some(HeapIndex(vec![IndexOp::RasterField(count)]))
    }

    fn constrain_selector_operand(&self, value: V, context: Option<IndexContext<'_>>, out: &mut Vec<IndexOp>, remaining: &mut u8) -> Option<()> {
        let Some(IndexContext { bounds, offset_block, use_block, guard_loads: true }) = context else { return Some(()) };
        let Some(block) = offset_block.or(use_block) else { return Some(()) };
        for (test, taken) in self.dominating_conditions(block, bounds) {
            let V::Inst(cmp) = test else { continue };
            let Op::Cmp(op, left, right) = self.insts[cmp as usize].op else { continue };
            if !matches!((op, taken), (pred::NE, true) | (pred::EQ, false)) { continue }
            let constant = if left == value { self.int_value(right) }
                else if right == value { self.int_value(left) } else { None };
            if let Some(constant) = constant {
                *remaining = remaining.checked_sub(1)?;
                out.push(IndexOp::Exclude(constant as u32));
            }
        }
        Some(())
    }

    /// Strict unsigned upper bound for a value at a dominating edge. A
    /// backedge can carry a lane-first value from lanes on the same side of
    /// a Draw-uniform bound, or select the original helper lane's value.
    fn raw_offset_bound(&self, value: V, at: usize, bounds: &IndexBounds<'_>, depth: u8) -> Option<HeapIndex> {
        if depth == 0 { return None }
        for (test, taken) in self.dominating_conditions(at, bounds) {
            if let V::Inst(cmp) = test
                && let Op::Cmp(op, left, right) = self.insts[cmp as usize].op
            {
                let upper = match (op, taken) {
                    (pred::IULT, true) | (pred::IUGE, false) if left == value => Some(right),
                    (pred::IUGT, true) | (pred::IULE, false) if right == value => Some(left),
                    _ => None,
                };
                if let Some(upper) = upper.and_then(|upper| self.bindless_index(upper, true))
                    && upper.dependency() <= IndexDependency::GpuUniform
                {
                    return Some(upper);
                }
            }
        }
        let V::Inst(id) = value else { return None };
        let known = |value, at| self.raw_offset_bound(value, at, bounds, depth - 1);
        match &self.insts[id as usize].op {
            Op::Phi(incoming) => {
                if let Some(upper) = self.counted_loop_bound(value, incoming, bounds) {
                    return Some(upper);
                }
                let (&(first, from), rest) = incoming.split_first()?;
                let upper = known(first, from)?;
                rest.iter().all(|&(value, from)| known(value, from).as_ref() == Some(&upper)).then_some(upper)
            }
            Op::Select(_, yes, no) => {
                let upper = known(*yes, at)?;
                (known(*no, at).as_ref() == Some(&upper)).then_some(upper)
            }
            Op::Call(function, args) if self.funcs[*function as usize].name == "dx.op.waveReadLaneFirst.i32" => {
                let &[opcode, value] = args.as_slice() else { return None };
                if self.int_value(opcode) != Some(118) { return None }
                known(value, bounds.blocks[id as usize])
            }
            _ => None,
        }
    }

    fn signed_load_guard(&self, block: usize, bounds: &IndexBounds<'_>) -> Option<(Box<HeapIndex>, bool)> {
        for (test, taken) in self.dominating_conditions(block, bounds) {
            if let V::Inst(cmp) = test
                && let Op::Cmp(op, a, b) = self.insts[cmp as usize].op
                && self.types[self.type_of(a).0 as usize] == TypeDef::Int(32)
                && matches!(op, pred::SLT | pred::SLE | pred::SGT | pred::SGE)
                && let Some(op) = integer_comparison(op)
                && let Some(mut left) = self.uniform_guard_operand(a, bounds)
                && let Some(right) = self.uniform_guard_operand(b, bounds)
            {
                left.0.extend(right.0);
                left.0.push(op);
                return Some((Box::new(left), taken));
            }
        }
        None
    }

    fn loop_recurrence(&self, value: V, incoming: &[(V, usize)], bounds: &IndexBounds<'_>) -> Option<(LoopBlocks, V, V)> {
        let V::Inst(id) = value else { return None };
        let head = bounds.blocks[id as usize];
        let &[(mut initial, mut entry), (mut next, mut back)] = incoming else { return None };
        if super::opt::dominates(&bounds.tree.idom, head, entry) {
            std::mem::swap(&mut initial, &mut next);
            std::mem::swap(&mut entry, &mut back);
        }
        if !super::opt::dominates(&bounds.tree.idom, head, back)
            || super::opt::dominates(&bounds.tree.idom, head, entry)
        {
            return None;
        }
        Some((LoopBlocks { head, entry, back }, initial, next))
    }

    /// Two zero-initialised counters sharing an increment and back edge
    /// count the same iterations. Recover both the guest exit and emitted cap.
    fn counted_loop_bound(&self, value: V, incoming: &[(V, usize)], bounds: &IndexBounds<'_>) -> Option<HeapIndex> {
        let (blocks, initial, next) = self.loop_recurrence(value, incoming, bounds)?;
        if self.int_value(initial) != Some(0) || self.increment_source(next) != Some(value) { return None }
        self.loop_extent(blocks, bounds)
    }

    fn loop_invariant(&self, value: V, head: usize, bounds: &IndexBounds<'_>) -> bool {
        let V::Inst(id) = value else { return true };
        let block = bounds.blocks[id as usize];
        block != head && super::opt::dominates(&bounds.tree.idom, block, head)
    }

    fn loop_extent(&self, LoopBlocks { head, entry, back }: LoopBlocks, bounds: &IndexBounds<'_>) -> Option<HeapIndex> {
        let exit = |block: usize, continue_to| match self.blocks[block].term {
            Some(Term::CondBr(V::Inst(test), yes, no)) if yes != no && (yes == continue_to || no == continue_to) =>
                Some((test, no == continue_to)),
            _ => None,
        };
        let (test, taken) = exit(back, head)?;
        let mut tests = [Some((test, taken)), None];
        if taken && let Op::Bin(Bin::Or, V::Inst(a), V::Inst(b)) = self.insts[test as usize].op {
            tests = [Some((a, true)), Some((b, true))];
        } else if let [parent] = bounds.tree.preds[back][..]
            && super::opt::dominates(&bounds.tree.idom, head, parent)
        {
            tests[1] = exit(parent, back);
        }
        let same_increment = |next| {
            let Some(V::Inst(counter)) = self.increment_source(next) else { return false };
            bounds.blocks[counter as usize] == head
                && matches!(&self.insts[counter as usize].op, Op::Phi(incoming)
                    if incoming.len() == 2 && incoming.contains(&(next, back))
                        && incoming.iter().any(|&(v, from)| from == entry && self.int_value(v) == Some(0)))
        };
        let mut cap = None;
        let mut count = None;
        for (condition, taken) in tests.into_iter().flatten() {
            let Op::Cmp(op, a, b) = self.insts[condition as usize].op else { continue };
            if matches!((op, taken), (pred::EQ, true) | (pred::NE, false)) {
                count = if same_increment(a) { Some((b, true)) } else if same_increment(b) { Some((a, true)) } else { count };
            }
            if matches!((op, taken), (pred::IUGE, true) | (pred::IULT, false)) && same_increment(a) {
                if let Some(limit) = self.int_value(b).and_then(|n| u32::try_from(n).ok()) {
                    let limit = limit.max(1);
                    cap = Some(cap.map_or(limit, |previous: u32| previous.min(limit)));
                } else {
                    count = Some((b, false));
                }
            }
        }
        let cap = cap?;
        let Some((count, equal)) = count else { return Some(HeapIndex(vec![IndexOp::Constant(cap)])) };
        if !self.loop_invariant(count, head, bounds) {
            return Some(HeapIndex(vec![IndexOp::Constant(cap)]));
        }
        let mut count = self.uniform_guard_operand(count, bounds)?;
        if equal {
            count.0.extend([IndexOp::Constant(u32::MAX), IndexOp::Add, IndexOp::Constant(cap - 1),
                IndexOp::UMin, IndexOp::Constant(1), IndexOp::Add]);
        } else {
            count.0.extend([IndexOp::Constant(1), IndexOp::UMax, IndexOp::Constant(cap), IndexOp::UMin]);
        }
        Some(count)
    }

    fn affine_loop_offset(&self, value: V, bounds: &IndexBounds<'_>) -> Option<HeapIndex> {
        let V::Inst(id) = value else { return None };
        let Op::Phi(incoming) = &self.insts[id as usize].op else { return None };
        let (blocks, initial, V::Inst(next)) = self.loop_recurrence(value, incoming, bounds)? else { return None };
        let Op::Bin(Bin::Add, a, b) = self.insts[next as usize].op else { return None };
        let stride = if a == value { b } else if b == value { a } else { return None };
        if !self.loop_invariant(stride, blocks.head, bounds) { return None }
        let stride = self.uniform_guard_operand(stride, bounds)?;
        let initial = self.uniform_guard_operand(initial, bounds)?;
        let mut offset = self.loop_extent(blocks, bounds)?;
        offset.0.push(IndexOp::Below);
        offset.0.extend(stride.0);
        offset.0.push(IndexOp::Mul);
        offset.0.extend(initial.0);
        offset.0.push(IndexOp::Add);
        Some(offset)
    }

    fn increment_source(&self, next: V) -> Option<V> {
        let V::Inst(next) = next else { return None };
        let Op::Bin(Bin::Add, a, b) = self.insts[next as usize].op else { return None };
        if self.int_value(a) == Some(1) { Some(b) }
        else if self.int_value(b) == Some(1) { Some(a) }
        else { None }
    }

    fn wave_value(&self, value: V, depth: u8) -> V {
        let V::Inst(id) = value else { return value };
        if depth == 0 { return value }
        match &self.insts[id as usize].op {
            Op::Call(function, args) => match (self.funcs[*function as usize].name.as_str(), args.as_slice()) {
                ("dx.op.waveReadLaneFirst.i32", [op, source]) if self.int_value(*op) == Some(118) => *source,
                ("dx.op.waveReadLaneAt.i32", [op, source, _]) if self.int_value(*op) == Some(117)
                    && self.tags.get(&id) == Some(&Tag::ActiveLaneRead) => *source,
                _ => value,
            },
            Op::Select(_, yes, no) => {
                let source = self.wave_value(*yes, depth - 1);
                if source == self.wave_value(*no, depth - 1) { source } else { value }
            }
            _ => value,
        }
    }

    fn phi_values(&self, root: V) -> Vec<V> {
        let mut pending = vec![root];
        let mut seen = HashSet::new();
        let mut values = Vec::new();
        while let Some(value) = pending.pop() {
            if !seen.insert(value) { continue }
            if let V::Inst(id) = value && let Op::Phi(incoming) = &self.insts[id as usize].op {
                pending.extend(incoming.iter().rev().map(|&(value, _)| value));
            } else {
                values.push(value);
            }
        }
        values
    }

    fn push_index(
        &self, value: V, out: &mut Vec<IndexOp>, depth: u8, remaining: &mut u8,
        allow_dynamic: bool, context: Option<IndexContext<'_>>,
    ) -> Option<()> {
        if depth >= 24 {
            return None;
        }
        *remaining = remaining.checked_sub(1)?;
        if let Some(value) = self.int_value(value) {
            out.push(IndexOp::Constant(value as u32));
            return Some(());
        }
        let V::Inst(i) = value else { return None };
        let inst = &self.insts[i as usize];
        if !matches!(self.types[inst.ty.0 as usize], TypeDef::Int(1 | 32)) {
            return None;
        }
        if allow_dynamic && let Some(ctx) = context.filter(|ctx| ctx.guard_loads) {
            let choice = match &inst.op {
                Op::Phi(incoming) => self.phi_choice(i, incoming, ctx.bounds),
                Op::Select(test, yes, no) => Some((*test, *yes, *no)),
                _ => None,
            };
            if let Some((test, yes, no)) = choice
                && let Some(test) = self.sparse_guard_index(test, ctx.bounds, 12)
            {
                let keep_partial = ctx.offset_block.is_none();
                let reserved = u8::from(keep_partial);
                let mut available = remaining.saturating_sub(reserved);
                let [yes, no] = [yes, no].map(|value| {
                    let mut arm = Vec::new();
                    let mut budget = available;
                    let context = context.map(|ctx| {
                        if ctx.offset_block.is_some()
                            && let Op::Phi(incoming) = &inst.op
                            && let &[(a, first), (b, second)] = incoming.as_slice()
                            && a != b
                        {
                            IndexContext { offset_block: Some(if value == a { first } else { second }), ..ctx }
                        } else { ctx }
                    });
                    self.push_index(value, &mut arm, depth + 1, &mut budget, true, context)?;
                    available = budget;
                    Some(HeapIndex(arm))
                });
                let complete = yes.is_some() && no.is_some();
                if complete || keep_partial && (yes.is_some() || no.is_some()) {
                    *remaining = available + if complete { reserved } else { 0 };
                    let arm = |value: Option<HeapIndex>| Box::new(value.unwrap_or_else(|| HeapIndex(vec![IndexOp::Unproven])));
                    out.push(IndexOp::Choice { test: Box::new(test), yes: arm(yes), no: arm(no) });
                    return Some(());
                }
            }
        }
        if allow_dynamic && let Some(ctx) = context {
            // Wave selection and helper-lane retention both take values
            // from the original lane domain. Prove that domain at its
            // producer rather than constraining it by the consumer lane.
            let source = self.wave_value(value, 6);
            if source != value {
                let producer = |block| match source {
                    V::Inst(source) => ctx.bounds.blocks[source as usize],
                    _ => block,
                };
                let offset_block = ctx.offset_block.map(producer);
                let use_block = ctx.use_block.map(producer);
                return self.push_index(source, out, depth + 1, remaining, allow_dynamic,
                    Some(IndexContext { offset_block, use_block, ..ctx }));
            }
        }
        if let Some(IndexContext { bounds, offset_block: Some(block), .. }) = context
            && let Some(bound) = self.raw_offset_bound(value, block, bounds, 12)
        {
            *remaining = remaining.checked_sub(u8::try_from(bound.0.len()).ok()?)?;
            out.extend(bound.0);
            out.push(IndexOp::Below);
            return Some(());
        }
        if let Some(IndexContext { bounds, offset_block: Some(_), guard_loads: true, .. }) = context
            && let Some(offset) = self.affine_loop_offset(value, bounds)
        {
            *remaining = remaining.checked_sub(u8::try_from(offset.0.len()).ok()?)?;
            out.extend(offset.0);
            return Some(());
        }
        if allow_dynamic && let Some(IndexContext { bounds, offset_block: Some(_), .. }) = context
            && matches!(inst.op, Op::Call(..) | Op::Select(..))
            && let Some(last) = self.static_upper(value, &bounds.raster.upper, 16).filter(|&last| last < 64)
        {
            out.extend([IndexOp::Constant(last + 1), IndexOp::Below]);
            return Some(());
        }
        if allow_dynamic && let Some(IndexContext { bounds, offset_block: Some(_), .. }) = context
            && let Some(field) = self.raster_field(value, bounds)
        {
            *remaining = remaining.checked_sub(u8::try_from(field.0.len().saturating_sub(1)).ok()?)?;
            out.extend(field.0);
            return self.constrain_selector_operand(value, context, out, remaining);
        }
        if allow_dynamic && self.types[inst.ty.0 as usize] == TypeDef::Int(32)
            && let Some((descriptor, byte_offset, constant)) = self.bindless_raw_dword(value, context.is_some())
                .map(|(slot, offset, load, component)| (slot, Some((offset, load, component)), None))
                .or_else(|| self.bindless_cbv_dword(value)
                    .map(|(slot, offset)| (slot, None, Some(offset))))
        {
            let (mut slot, mut bytes) = (Vec::new(), Vec::new());
            self.push_index(descriptor, &mut slot, depth + 1, remaining, allow_dynamic, None)?;
            let guard = if let Some((byte_offset, load, component)) = byte_offset {
                let address = context.map(|ctx| IndexContext {
                    offset_block: Some(ctx.bounds.blocks[load as usize]), ..ctx
                });
                let uniform = address.and_then(|_| self.bindless_index(byte_offset, allow_dynamic))
                    .filter(|offset| offset.dependency() <= IndexDependency::GpuUniform);
                if let Some(exact) = uniform {
                    *remaining = remaining.checked_sub(u8::try_from(exact.0.len()).ok()?)?;
                    bytes = exact.0;
                } else {
                    // Keep the address at the load site so its dominating
                    // predicates constrain each candidate before readback.
                    let mut budget = *remaining;
                    let offset = self.push_index(byte_offset, &mut bytes, depth + 1, &mut budget, allow_dynamic, address)
                        .map(|()| HeapIndex(bytes));
                    if let Some(offset) = offset.filter(|offset|
                        offset.dependency() <= IndexDependency::GpuUniform || offset.has_offset_bound())
                    {
                        *remaining = budget;
                        bytes = offset.0;
                    } else {
                        let ctx = address.filter(|ctx| ctx.guard_loads)?;
                        let offset = self.sparse_guard_index(byte_offset, ctx.bounds, 12)?;
                        *remaining = remaining.checked_sub(u8::try_from(offset.0.len()).ok()?)?;
                        bytes = offset.0;
                    }
                }
                if component != 0 {
                    *remaining = remaining.checked_sub(2)?;
                    bytes.extend([IndexOp::Constant(4 * component), IndexOp::Add]);
                }
                address.filter(|ctx| ctx.guard_loads).and_then(|ctx| self.signed_load_guard(ctx.offset_block?, ctx.bounds))
            } else {
                bytes.push(IndexOp::Constant(constant?));
                None
            };
            let (descriptor, byte_offset) = (HeapIndex(slot), HeapIndex(bytes));
            use crate::emit::bindless::IndexDependency::BoundedVarying;
            if descriptor.dependency() == BoundedVarying
                || byte_offset.dependency() == BoundedVarying && (constant.is_some() || !byte_offset.has_offset_bound())
            {
                return None;
            }
            let raster_offset = byte_offset.raster_field_size() != 0;
            out.push(IndexOp::RawDword {
                descriptor: Box::new(descriptor), byte_offset: Box::new(byte_offset), constant: constant.is_some(), guard,
            });
            return if raster_offset { self.constrain_selector_operand(value, context, out, remaining) } else { Some(()) };
        }
        if allow_dynamic && self.types[inst.ty.0 as usize] == TypeDef::Int(32)
            && let Op::Select(_, yes, no) = inst.op
        {
            // The GPU chooses the arm. Retain the union of the two domains
            // without reading the condition or substituting either index.
            self.push_index(yes, out, depth + 1, remaining, context.is_some(), context)?;
            self.push_index(no, out, depth + 1, remaining, context.is_some(), context)?;
            out.push(IndexOp::Alternatives);
            return Some(());
        }
        if allow_dynamic && self.types[inst.ty.0 as usize] == TypeDef::Int(32)
            && let Op::Phi(incoming) = &inst.op
        {
            // A sparse read can retain the union of the incoming addresses.
            if context.is_some_and(|ctx| ctx.offset_block.is_none()) {
                // A source can reach many edges of nested Phi nodes. Keep
                // each source once, without borrowing an edge-specific bound.
                let values = self.phi_values(value);
                let (&first, rest) = values.split_first()?;
                self.push_index(first, out, depth + 1, remaining, allow_dynamic, context)?;
                for &value in rest {
                    self.push_index(value, out, depth + 1, remaining, allow_dynamic, context)?;
                    out.push(IndexOp::Alternatives);
                }
                return Some(());
            }
            let incoming_context = |from| context.map(|ctx| IndexContext {
                offset_block: ctx.offset_block.map(|_| from), ..ctx
            });
            let (&(first, from), rest) = incoming.split_first()?;
            self.push_index(first, out, depth + 1, remaining, context.is_some(), incoming_context(from))?;
            for &(value, from) in rest {
                self.push_index(value, out, depth + 1, remaining, context.is_some(), incoming_context(from))?;
                out.push(IndexOp::Alternatives);
            }
            return Some(());
        }
        let (op, a, b) = match &inst.op {
            Op::Bin(op, a, b) if self.types[inst.ty.0 as usize] == TypeDef::Int(32) => {
                let op = match op {
                    Bin::Add => IndexOp::Add,
                    Bin::Mul => IndexOp::Mul,
                    Bin::Shl => IndexOp::Shl,
                    Bin::LShr => IndexOp::LShr,
                    Bin::And => IndexOp::And,
                    Bin::Or => IndexOp::Or,
                    _ => return None,
                };
                (op, *a, *b)
            }
            Op::Cmp(op, a, b) if self.types[self.type_of(*a).0 as usize] == TypeDef::Int(32) => {
                if !matches!(*op, pred::EQ..=pred::IULE) { return None }
                (integer_comparison(*op)?, *a, *b)
            }
            Op::Call(function, args) if self.funcs[*function as usize].name == "dx.op.binary.i32" => {
                let [op, a, b] = args.as_slice() else { return None };
                if self.int_value(*op) != Some(40) {
                    return None;
                }
                (IndexOp::UMin, *a, *b)
            }
            Op::Extract(..) => {
                out.push(IndexOp::User(self.user_dword(value)?));
                return Some(());
            }
            _ => return None,
        };
        let start = out.len();
        let available = *remaining;
        let folded = if let Some(constant) = self.int_value(b) {
            // A large left-hand proof cannot consume the slot reserved for
            // its immediate. The emitted order still follows the operation.
            remaining.checked_sub(1).and_then(|budget| {
                *remaining = budget;
                self.push_index(a, out, depth + 1, remaining, allow_dynamic, context)?;
                out.push(IndexOp::Constant(constant as u32));
                Some(())
            })
        } else {
            self.push_index(a, out, depth + 1, remaining, allow_dynamic, context)
                .and_then(|_| self.push_index(b, out, depth + 1, remaining, allow_dynamic, context))
        };
        if folded.is_none() {
            if !allow_dynamic { return None }
            let constant = || self.int_value(a).or_else(|| self.int_value(b)).map(|n| n as u32);
            let shift = || self.int_value(b).map(|n| n as u32);
            let domain = match op {
                IndexOp::And => IndexOp::VaryingBits(constant()?),
                IndexOp::UMin => IndexOp::VaryingRange(constant()?),
                IndexOp::Shl => IndexOp::VaryingBits(u32::MAX.checked_shl(shift()?)?),
                IndexOp::LShr => IndexOp::VaryingRange(u32::MAX.checked_shr(shift()?)?),
                _ => return None,
            };
            out.truncate(start);
            *remaining = available;
            out.push(domain);
            return Some(());
        }
        out.push(op);
        if matches!(inst.op, Op::Bin(Bin::And, ..)) {
            return self.constrain_selector_operand(value, context, out, remaining);
        }
        Some(())
    }

    fn bindless_raw_dword(&self, value: V, vector: bool) -> Option<(V, V, u32, u32)> {
        let V::Inst(extract) = value else { return None };
        let extract = match self.insts[extract as usize].op {
            Op::Cast(Cast::Bitcast, V::Inst(source)) => source,
            _ => extract,
        };
        let Op::Extract(V::Inst(load), component @ 0..=3) = self.insts[extract as usize].op else { return None };
        let Op::Call(function, args) = &self.insts[load as usize].op else { return None };
        let [opcode, V::Inst(annotation), byte_offset, V::Const(element_offset), mask, alignment] = args.as_slice()
            else { return None };
        let mask = self.int_value(*mask)?;
        if !matches!(self.funcs[*function as usize].name.as_str(), "dx.op.rawBufferLoad.f32" | "dx.op.rawBufferLoad.i32")
            || self.int_value(*opcode)? != 139 || mask & (1 << component) == 0 || !vector && mask != 1
            || self.int_value(*alignment)? != 4 || !matches!(self.consts[*element_offset as usize].1, Const::Undef)
        {
            return None;
        }
        let Op::Call(function, args) = &self.insts[*annotation as usize].op else { return None };
        let [opcode, V::Inst(handle), properties] = args.as_slice() else { return None };
        if self.funcs[*function as usize].name != "dx.op.annotateHandle"
            || self.int_value(*opcode)? != 216 || self.bindless_aggregate(*properties)? != [11, 0]
        {
            return None;
        }
        let Op::Call(function, args) = &self.insts[*handle as usize].op else { return None };
        let [opcode, index, sampler, _] = args.as_slice() else { return None };
        (self.funcs[*function as usize].name == "dx.op.createHandleFromHeap"
            && self.int_value(*opcode)? == 218 && self.int_value(*sampler)? == 0).then_some((*index, *byte_offset, load, component))
    }

    fn bindless_cbv_dword(&self, value: V) -> Option<(V, u32)> {
        let V::Inst(extract) = value else { return None };
        let Op::Extract(V::Inst(load), lane) = self.insts[extract as usize].op else { return None };
        let Op::Call(function, args) = &self.insts[load as usize].op else { return None };
        let [opcode, V::Inst(annotation), row] = args.as_slice() else { return None };
        if self.funcs[*function as usize].name != "dx.op.cbufferLoadLegacy.i32" || self.int_value(*opcode)? != 59 || lane >= 4 {
            return None;
        }
        let row = u32::try_from(self.int_value(*row)?).ok()?;
        let Op::Call(function, args) = &self.insts[*annotation as usize].op else { return None };
        let [opcode, V::Inst(handle), properties] = args.as_slice() else { return None };
        if self.funcs[*function as usize].name != "dx.op.annotateHandle"
            || self.int_value(*opcode)? != 216 || self.bindless_aggregate(*properties)?.first() != Some(&13)
        {
            return None;
        }
        Some((self.resource_heap_index(*handle)?, row.checked_mul(16)?.checked_add(lane * 4)?))
    }

    fn is_user_handle(&self, handle: V) -> bool {
        let qualify = || {
            let V::Inst(id) = handle else { return None };
            let Op::Call(function, args) = &self.insts[id as usize].op else { return None };
            let [opcode, V::Inst(id), _] = args.as_slice() else { return None };
            if self.funcs[*function as usize].name != "dx.op.annotateHandle" || self.int_value(*opcode)? != 216 {
                return None;
            }
            let Op::Call(function, args) = &self.insts[*id as usize].op else { return None };
            let [opcode, binding, index, _] = args.as_slice() else { return None };
            Some(self.funcs[*function as usize].name == "dx.op.createHandleFromBinding"
                && self.int_value(*opcode)? == 217 && self.int_value(*index)? == 0
                && self.bindless_aggregate(*binding)? == [0, 0, 0, 2])
        };
        qualify() == Some(true)
    }

    fn user_row(&self, value: V) -> Option<u32> {
        let V::Inst(id) = value else { return None };
        let Op::Call(function, args) = &self.insts[id as usize].op else { return None };
        let [opcode, handle, row] = args.as_slice() else { return None };
        if self.funcs[*function as usize].name != "dx.op.cbufferLoadLegacy.i32"
            || self.int_value(*opcode) != Some(59) || !self.is_user_handle(*handle)
        {
            return None;
        }
        u32::try_from(self.int_value(*row)?).ok()
    }

    fn user_dword(&self, value: V) -> Option<u32> {
        let V::Inst(id) = value else { return None };
        let Op::Extract(source, dword @ 0..=3) = self.insts[id as usize].op else { return None };
        self.user_row(source)?.checked_mul(4)?.checked_add(dword)
    }
}

#[cfg(test)]
#[test]
fn bindless_proof_requires_exact_indices_for_raw_buffer_access() {
    use super::Attr;
    use crate::emit::shader::Shader;

    for (writes, per_thread) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let offset = s.m.i32(0);
        let index = if per_thread {
            s.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[])
        } else {
            s.m.i32(7)
        };
        let kind = if writes { 11 | 0x1000 } else { 11 };
        let handle = s.heap_handle_at(entry, index, false, false, (kind, 0), true);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        let undef = s.m.undef(s.t.i32);
        if writes {
            s.op(entry, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140,
                &[handle, offset, undef, offset, undef, undef, undef, mask, align]);
        } else {
            s.op(entry, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139,
                &[handle, offset, undef, mask, align]);
        }
        let reads = s.m.bindless_reads();
        if per_thread {
            assert!(reads.is_none());
        } else {
            let reads = reads.expect("bounded SRV");
            let [read] = reads.as_slice() else { panic!("expected one SRV"); };
            assert_eq!(read.index.evaluate(&[]), Some(7));
            assert_eq!(read.kind, if writes { HeapReadKind::RawUav } else { HeapReadKind::Raw });
        }
    }
}

#[cfg(test)]
#[test]
fn bindless_proof_accepts_raw_buffer_dimensions() {
    use super::Attr;
    use crate::emit::shader::Shader;

    let mut shader = Shader::new(false);
    let entry = shader.entry;
    let index = shader.m.i32(7);
    let mip = shader.m.i32(0);
    let handle = shader.heap_handle_at(entry, index, false, false, (11, 0), true);
    let dimensions = shader.m.named_struct("dx.types.Dimensions", vec![shader.t.i32; 4]);
    shader.op(entry, "getDimensions", Attr::ReadOnly, dimensions, 72, &[handle, mip]);
    let reads = shader.m.bindless_reads().expect("bounded raw SRV dimensions");
    let [read] = reads.as_slice() else { panic!("expected one SRV"); };
    assert_eq!(read.index.evaluate(&[]), Some(7));
    assert_eq!(read.kind, HeapReadKind::Raw);
}

#[cfg(test)]
#[test]
fn bindless_proof_accepts_bounded_texture_reads() {
    use super::Attr;
    use crate::emit::shader::Shader;

    let mut shader = Shader::new(false);
    let entry = shader.entry;
    let index = shader.m.i32(7);
    let mip = shader.m.i32(0);
    let handle = shader.heap_handle_at(entry, index, false, false, (2, 1033), true);
    let dimensions = shader.m.named_struct("dx.types.Dimensions", vec![shader.t.i32; 4]);
    shader.op(entry, "getDimensions", Attr::ReadOnly, dimensions, 72, &[handle, mip]);
    let reads = shader.m.bindless_reads().expect("bounded Texture2D SRV");
    let [read] = reads.as_slice() else { panic!("expected one SRV"); };
    assert_eq!(read.index.evaluate(&[]), Some(7));
    assert_eq!(read.kind, HeapReadKind::Texture { dimension: 2 });
    assert_eq!(read.index.dependency(), crate::emit::bindless::IndexDependency::Static);
}

#[cfg(test)]
#[test]
fn heap_cbv_selector_routes_float_texture_reads_through_sparse_root() {
    use super::Attr;
    use crate::emit::{SLOT_SPARSE_TEXTURES, shader::Shader};

    let mut shader = Shader::new(true);
    let entry = shader.entry;
    let cbv_slot = shader.m.i32(7);
    let cbv = shader.heap_handle_at(entry, cbv_slot, false, false, (13, 144), true);
    let row = shader.m.i32(2);
    let cbv_row = shader.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly,
        shader.t.cbuf_ret, 59, &[cbv, row]);
    let index = shader.m.extract(entry, cbv_row, 0);
    let texture = shader.heap_handle_at(entry, index, false, false, (2, 1033), true);
    let mip = shader.m.i32(0);
    let dimensions = shader.m.named_struct("dx.types.Dimensions", vec![shader.t.i32; 4]);
    shader.op(entry, "getDimensions", Attr::ReadOnly, dimensions, 72, &[texture, mip]);

    shader.prepare_sparse_textures();
    assert!(shader.root_srvs.iter().any(|&(slot, _)| slot == SLOT_SPARSE_TEXTURES));
    let reads = shader.m.bindless_reads().expect("proof of the CBV and selected texture");
    let [read, texture] = reads.as_slice() else { panic!("expected both descriptor accesses") };
    assert_eq!(read.kind, HeapReadKind::Constant);
    assert_eq!(read.index.evaluate(&[]), Some(7));
    assert!(texture.sparse);
    assert_eq!(texture.index.ready_raw_inputs(&[], |_| None), vec![crate::emit::bindless::RawSelectorInput {
        descriptor_index: 7, byte_offset: 32, constant: true,
    }]);
    assert!(shader.m.call_args("dx.op.createHandleFromHeap")
        .any(|args| shader.m.int_value(args[3]) == Some(-1)));
}

#[cfg(test)]
#[test]
fn gpu_uniform_entry_branch_guards_sparse_handles_until_the_join() {
    use super::Attr;
    use crate::emit::{bindless::RawSelectorInput, shader::Shader};

    let mut shader = Shader::new(true);
    let entry = shader.entry;
    let (active, inactive, inner, join) = (
        shader.m.new_block(), shader.m.new_block(), shader.m.new_block(), shader.m.new_block(),
    );
    let cbv_slot = shader.m.i32(7);
    let cbv = shader.heap_handle_at(entry, cbv_slot, false, false, (13, 144), true);
    let row = shader.m.i32(2);
    let words = shader.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, shader.t.cbuf_ret, 59, &[cbv, row]);
    let start = shader.m.extract(entry, words, 0);
    let end = shader.m.extract(entry, words, 1);
    let first = shader.op(entry, "waveReadLaneFirst.i32", Attr::NoUnwind, shader.t.i32, 118, &[start]);
    let helper = shader.op(entry, "isHelperLane.i1", Attr::ReadOnly, shader.t.i1, 221, &[]);
    let start = shader.m.select(entry, helper, start, first);
    let empty = shader.m.cmp(entry, pred::IUGE, start, end);
    shader.m.terminate(entry, Term::CondBr(empty, inactive, active));
    shader.m.terminate(active, Term::Br(inner));
    shader.m.terminate(inner, Term::Br(join));
    shader.m.terminate(inactive, Term::Br(join));
    let index = shader.m.extract(entry, words, 2);
    let mip = shader.m.i32(0);
    let dimensions = shader.m.named_struct("dx.types.Dimensions", vec![shader.t.i32; 4]);
    for (block, kind) in [(inner, 2), (join, 7)] {
        let texture = shader.heap_handle_at(block, index, false, false, (kind, 1033), true);
        shader.op(block, "getDimensions", Attr::ReadOnly, dimensions, 72, &[texture, mip]);
    }
    shader.m.terminate(join, Term::Ret);
    shader.prepare_sparse_textures();
    let reads = shader.m.bindless_reads_with_bounds(true).expect("sparse reads");
    let [_, guarded, joined] = reads.as_slice() else { panic!("expected CBV and two sparse reads") };
    let selector = |byte_offset| RawSelectorInput { descriptor_index: 7, byte_offset, constant: true };
    assert_eq!(guarded.pending_selectors(&[], true, |_| None), Some(vec![selector(32), selector(36)]));
    assert_eq!(guarded.pending_selectors(&[], true, |input| (input.byte_offset < 40).then_some(2)), Some(Vec::new()));
    assert_eq!(guarded.pending_selectors(&[], true, |input|
        (input.byte_offset < 40).then_some(input.byte_offset)), Some(vec![selector(40)]));
    assert_eq!(joined.pending_selectors(&[], true, |_| None), Some(vec![selector(40)]));
}

#[cfg(test)]
#[test]
fn sparse_selector_bound_uses_the_exit_of_a_parallel_counter() {
    use super::Attr;
    use crate::emit::shader::Shader;

    for (initial, comparison, expected) in [(0, pred::EQ, 128), (0, pred::IUGE, 1), (1, pred::IUGE, 128)] {
        let mut shader = Shader::new(true);
        let entry = shader.entry;
        let cbv_slot = shader.m.i32(7);
        let cbv = shader.heap_handle_at(entry, cbv_slot, false, false, (13, 144), true);
        let row = shader.m.i32(0);
        let words = shader.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, shader.t.cbuf_ret, 59, &[cbv, row]);
        let count = shader.m.extract(entry, words, 0);
        let m = &mut shader.m;
        let (head, back, exit) = (m.new_block(), m.new_block(), m.new_block());
        let zero = m.i32(0);
        let one = m.i32(1);
        let guest_initial = m.i32(initial);
        let limit = m.i32(128);
        m.terminate(entry, Term::Br(head));
        let counter = m.phi(head, shader.t.i32);
        let guest = m.phi(head, shader.t.i32);
        m.terminate(head, Term::Br(back));
        let next = m.bin(back, Bin::Add, counter, one);
        let guest_next = m.bin(back, Bin::Add, guest, one);
        m.set_phi(counter, vec![(zero, entry), (next, back)]);
        m.set_phi(guest, vec![(guest_initial, entry), (guest_next, back)]);
        let guest_exit = m.cmp(back, comparison, guest_next, count);
        let cap = m.cmp(back, pred::IUGE, next, limit);
        let done = m.bin(back, Bin::Or, guest_exit, cap);
        m.terminate(back, Term::CondBr(done, exit, head));
        m.terminate(exit, Term::Ret);

        let mut blocks = vec![0; m.insts.len()];
        for (block, instructions) in m.blocks.iter().enumerate() {
            for &id in instructions.phis.iter().chain(&instructions.body) { blocks[id as usize] = block; }
        }
        let bounds = IndexBounds { tree: m.dominator_tree(), blocks, raster: &RasterBounds::default() };
        let upper = m.raw_offset_bound(counter, head, &bounds, 12).expect("bounded loop");
        assert_eq!(upper.evaluate_with(&[], |_| Some(0)), Some(expected));
        assert_eq!(upper.evaluate_with(&[], |_| Some(3)), Some(if initial == 0 { 3 } else { 128 }));
        assert_eq!(upper.evaluate_with(&[], |_| Some(150)), Some(128));
    }
}

#[cfg(test)]
#[test]
fn sparse_selector_addresses_follow_an_affine_loop_with_an_early_exit() {
    use super::Attr;
    use crate::emit::shader::Shader;

    let mut shader = Shader::new(true);
    let entry = shader.entry;
    let cbv_slot = shader.m.i32(7);
    let cbv = shader.heap_handle_at(entry, cbv_slot, false, false, (13, 144), true);
    let zero = shader.m.i32(0);
    let words = shader.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, shader.t.cbuf_ret, 59, &[cbv, zero]);
    let count = shader.m.extract(entry, words, 0);
    let base = shader.m.extract(entry, words, 1);
    let stride = shader.m.extract(entry, words, 2);
    let m = &mut shader.m;
    let (head, back, exit) = (m.new_block(), m.new_block(), m.new_block());
    m.terminate(entry, Term::Br(head));
    let cap_counter = m.phi(head, shader.t.i32);
    let guest_counter = m.phi(head, shader.t.i32);
    let cursor = m.phi(head, shader.t.i32);
    let one = m.i32(1);
    let limit = m.i32(128);
    let guest_next = m.bin(head, Bin::Add, guest_counter, one);
    let guest_exit = m.cmp(head, pred::EQ, guest_next, count);
    m.terminate(head, Term::CondBr(guest_exit, exit, back));
    let next = m.bin(back, Bin::Add, cap_counter, one);
    let next_cursor = m.bin(back, Bin::Add, cursor, stride);
    let cap = m.cmp(back, pred::IULT, next, limit);
    m.terminate(back, Term::CondBr(cap, head, exit));
    m.set_phi(cap_counter, vec![(zero, entry), (next, back)]);
    m.set_phi(guest_counter, vec![(zero, entry), (guest_next, back)]);
    m.set_phi(cursor, vec![(base, entry), (next_cursor, back)]);
    m.terminate(exit, Term::Ret);

    let mut blocks = vec![0; m.insts.len()];
    for (block, instructions) in m.blocks.iter().enumerate() {
        for &id in instructions.phis.iter().chain(&instructions.body) { blocks[id as usize] = block; }
    }
    let bounds = IndexBounds { tree: m.dominator_tree(), blocks, raster: &RasterBounds::default() };
    let addresses = m.affine_loop_offset(cursor, &bounds).expect("bounded affine addresses");
    assert!(addresses.has_offset_bound());
    let data = [3, 36, 12];
    assert_eq!(addresses.bounded_candidates_with(&[], 64, |input| data.get(input.byte_offset as usize / 4).copied()),
        Some(vec![36, 48, 60]));
}

#[cfg(test)]
#[test]
fn sparse_texture_guard_preserves_material_flag_at_phi() {
    use super::Attr;
    use crate::emit::{bindless::RawSelectorInput, shader::Shader};

    let mut shader = Shader::new(true);
    let entry = shader.entry;
    let (active, inactive, join, texture_path, exit) = (
        shader.m.new_block(), shader.m.new_block(), shader.m.new_block(), shader.m.new_block(), shader.m.new_block(),
    );
    let cbv_slot = shader.m.i32(7);
    let cbv = shader.heap_handle_at(entry, cbv_slot, false, false, (13, 144), true);
    let row = shader.m.i32(2);
    let words = shader.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, shader.t.cbuf_ret, 59, &[cbv, row]);
    let uses_material = shader.m.extract(entry, words, 0);
    let zero = shader.m.i32(0);
    let has_material = shader.m.cmp(entry, pred::NE, uses_material, zero);
    shader.m.terminate(entry, Term::CondBr(has_material, active, inactive));
    let flags = shader.m.extract(active, words, 2);
    shader.m.terminate(active, Term::Br(join));
    let loc = shader.m.i8(0);
    let undef = shader.m.undef(shader.t.i32);
    let pixel = shader.op(inactive, "loadInput.i32", Attr::ReadOnly, shader.t.i32, 4, &[zero, zero, loc, undef]);
    let high_bits = shader.m.i32(30);
    let pixel = shader.m.bin(inactive, Bin::Shl, pixel, high_bits);
    shader.m.terminate(inactive, Term::Br(join));
    let merged_flags = shader.m.phi(join, shader.t.i32);
    shader.m.set_phi(merged_flags, vec![(flags, active), (pixel, inactive)]);
    let flag_mask = shader.m.i32(1 << 22);
    let flag = shader.m.bin(join, Bin::And, merged_flags, flag_mask);
    let is_texture = shader.m.cmp(join, pred::EQ, flag, zero);
    let selector_exists = shader.m.cmp(join, pred::NE, merged_flags, zero);
    let is_texture = shader.m.bin(join, Bin::And, is_texture, selector_exists);
    shader.m.terminate(join, Term::CondBr(is_texture, texture_path, exit));
    let index = shader.m.extract(entry, words, 1);
    let handle = shader.heap_handle_at(texture_path, index, false, false, (2, 1033), true);
    let dimensions = shader.m.named_struct("dx.types.Dimensions", vec![shader.t.i32; 4]);
    shader.op(texture_path, "getDimensions", Attr::ReadOnly, dimensions, 72, &[handle, zero]);
    shader.m.terminate(texture_path, Term::Br(exit));
    shader.m.terminate(exit, Term::Ret);
    shader.prepare_sparse_textures();
    let reads = shader.m.bindless_reads_with_bounds(true).expect("sparse reads");
    let read = reads.iter().find(|read| read.sparse).expect("texture read");
    let input = |byte_offset| RawSelectorInput { descriptor_index: 7, byte_offset, constant: true };
    assert_eq!(read.pending_selectors(&[], true, |_| None), Some(vec![input(32)]));
    assert_eq!(read.pending_selectors(&[], true, |key| (key == input(32)).then_some(1)), Some(vec![input(40)]));
    let material_words = |key: RawSelectorInput, flag| match key.byte_offset {
        32 => Some(1),
        40 => Some(flag),
        _ => None,
    };
    assert_eq!(read.is_used_with(&[], true, |key| material_words(key, 1 << 22)), Some(false));
    assert_eq!(read.is_used_with(&[], true, |key| material_words(key, 0)), Some(false));
    assert_eq!(read.is_used_with(&[], true, |key| material_words(key, 1)), Some(true));
    assert_eq!(read.is_used_with(&[], true, |key| (key == input(32)).then_some(0)), Some(true));
}

#[cfg(test)]
#[test]
fn packed_mesh_byte_uses_the_producer_words_and_preserves_the_sentinel() {
    use super::Attr;
    use crate::emit::{bindless::RawSelectorInput, shader::Shader};

    let mut shader = Shader::new(false);
    let entry = shader.entry;
    let lane = shader.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, shader.t.i32, 96, &[]);
    let byte = shader.m.i32(255);
    let masked = shader.m.bin(entry, Bin::And, lane, byte);
    let as_float = shader.m.cast(entry, Cast::UiToFp, masked, shader.t.f32);
    let record = shader.m.cast(entry, Cast::FpToUi, as_float, shader.t.i32);
    let four = shader.m.i32(4);
    let stride = shader.m.bin(entry, Bin::Shl, record, four);
    let twelve = shader.m.i32(12);
    let address = shader.m.bin(entry, Bin::Add, stride, twelve);
    let slot = shader.m.i32(7);
    let buffer = shader.heap_handle_at(entry, slot, false, false, (11, 0), true);
    let mask = shader.m.i8(1);
    let undef = shader.m.undef(shader.t.i32);
    let loaded = shader.op(entry, "rawBufferLoad.f32", Attr::ReadOnly, shader.t.res_ret, 139,
        &[buffer, address, undef, mask, four]);
    let word = shader.m.extract(entry, loaded, 0);
    let word = shader.m.cast(entry, Cast::Bitcast, word, shader.t.i32);
    let high = shader.m.i32(24);
    let packed = shader.m.bin(entry, Bin::Shl, word, high);
    let sentinel = shader.m.i32(0xff00_0000);
    let shifted = shader.m.bin(entry, Bin::Add, packed, sentinel);
    let unknown_low = shader.m.bin(entry, Bin::And, lane, byte);
    let output = shader.m.bin(entry, Bin::Or, shifted, unknown_low);

    let mut ops = Vec::new();
    shader.m.project_output(output, 0xff00_0000, &mut ops, &mut 128).unwrap();
    ops.extend([IndexOp::Constant(24), IndexOp::LShr]);
    let field = HeapIndex(ops);
    let reads = field.ready_raw_inputs(&[], |_| None);
    assert_eq!(reads.len(), 256);
    assert_eq!(reads[255], RawSelectorInput { descriptor_index: 7, byte_offset: 4092, constant: false });
    let words = |input: RawSelectorInput| Some(if input.byte_offset == 28 { 0x121 } else { 0 });
    assert_eq!(field.bounded_candidates_with(&[], 256, words), Some(vec![32, 255]));
    assert_eq!(field.bounded_candidates_with(&[], 256, |input| {
        if input.byte_offset == 4092 { Some(255) } else { words(input) }
    }), Some(vec![32, 254, 255]));
}

#[cfg(test)]
#[test]
fn flat_mesh_varying_bounds_raw_texture_selectors_across_wave_selection() {
    use super::Attr;
    use crate::emit::{bindless::RawSelectorInput, shader::Shader};

    let mut shader = Shader::new(true);
    let entry = shader.entry;
    let zero = shader.m.i32(0);
    let semantic = shader.m.i32(2);
    let col = shader.m.i8(0);
    let undef = shader.m.undef(shader.t.i32);
    let flat = shader.op(entry, "loadInput.i32", Attr::ReadOnly, shader.t.i32, 4,
        &[semantic, zero, col, undef]);
    let stride_bits = shader.m.i32(4);
    let stride = shader.m.bin(entry, Bin::Shl, flat, stride_bits);
    let base = shader.m.i32(1936);
    let address = shader.m.bin(entry, Bin::Add, base, stride);
    let raw = shader.m.i32(7);
    let buffer = shader.heap_handle_at(entry, raw, false, false, (11, 0), true);
    let mask = shader.m.i8(7);
    let align = shader.m.i32(4);
    let result = shader.op(entry, "rawBufferLoad.f32", Attr::ReadOnly, shader.t.res_ret, 139,
        &[buffer, address, undef, mask, align]);
    let value = shader.m.extract(entry, result, 2);
    let key = shader.m.cast(entry, Cast::Bitcast, value, shader.t.i32);
    let first = shader.op(entry, "waveReadLaneFirst.i32", Attr::NoUnwind, shader.t.i32, 118, &[key]);
    let other = shader.op(entry, "waveReadLaneAt.i32", Attr::NoUnwind, shader.t.i32, 117, &[key, flat]);
    shader.m.tag(other, Tag::ActiveLaneRead);
    let equal = shader.m.cmp(entry, pred::EQ, flat, zero);
    let key = shader.m.select(entry, equal, first, other);
    let texture = shader.heap_handle_at(entry, key, false, false, (2, 1033), true);
    let dimensions = shader.m.named_struct("dx.types.Dimensions", vec![shader.t.i32; 4]);
    shader.op(entry, "getDimensions", Attr::ReadOnly, dimensions, 72, &[texture, zero]);
    shader.m.terminate(entry, Term::Ret);
    let V::Inst(texture) = texture else { panic!("expected annotated heap handle") };
    let Op::Call(_, annotation) = &shader.m.insts[texture as usize].op else { panic!("expected annotation") };
    let V::Inst(handle) = annotation[1] else { panic!("expected heap handle") };
    shader.m.set_sparse_texture_index(handle, zero);

    let raster = RasterBounds { upper: HashMap::from([((2, 0), 7)]), ..Default::default() };
    let reads = shader.m.linked_bindless_reads(true, &raster).unwrap();
    let texture = reads.iter().find(|read| read.sparse).unwrap();
    let inputs: Vec<_> = (0..8).map(|i| RawSelectorInput {
        descriptor_index: 7, byte_offset: 1944 + 16 * i, constant: false,
    }).collect();
    assert_eq!(texture.pending_selectors(&[], true, |_| None), Some(inputs.clone()));
    assert_eq!(texture.index.bounded_candidates_with(&[], 64, |input| {
        inputs.iter().position(|&slot| slot == input).map(|i| 100 + i as u32)
    }), Some((100..108).collect()));
}

#[cfg(test)]
#[test]
fn bindless_proof_identifies_the_raw_dword_needed_for_a_texture() {
    use super::Attr;
    use crate::emit::{bindless::RawSelectorInput, shader::Shader};

    let mut shader = Shader::new(true);
    let entry = shader.entry;
    let buffer_index = shader.m.i32(7);
    let buffer = shader.heap_handle_at(entry, buffer_index, false, false, (11, 0), true);
    let offset = shader.m.i32(20);
    let undef = shader.m.undef(shader.t.i32);
    let mask = shader.m.i8(1);
    let alignment = shader.m.i32(4);
    let load = shader.op(entry, "rawBufferLoad.f32", Attr::ReadOnly, shader.t.res_ret, 139,
        &[buffer, offset, undef, mask, alignment]);
    let value = shader.m.extract(entry, load, 0);
    let index = shader.m.cast(entry, Cast::Bitcast, value, shader.t.i32);
    let texture = shader.heap_handle_at(entry, index, false, false, (2, 1033), true);
    let mip = shader.m.i32(0);
    let dimensions = shader.m.named_struct("dx.types.Dimensions", vec![shader.t.i32; 4]);
    shader.op(entry, "getDimensions", Attr::ReadOnly, dimensions, 72, &[texture, mip]);
    let array = shader.heap_handle_at(entry, index, false, false, (7, 1033), true);
    shader.op(entry, "getDimensions", Attr::ReadOnly, dimensions, 72, &[array, mip]);
    let static_slot = shader.m.i32(11);
    let static_texture = shader.heap_handle_at(entry, static_slot, false, false, (2, 1033), true);
    shader.op(entry, "getDimensions", Attr::ReadOnly, dimensions, 72, &[static_texture, mip]);

    let reads = shader.m.bindless_reads().expect("bounded GPU selector");
    let selector = RawSelectorInput { descriptor_index: 7, byte_offset: 20, constant: false };
    let read = reads.iter().find(|read| matches!(read.kind, HeapReadKind::Texture { .. })).expect("texture SRV");
    assert_eq!(read.index.dependency(), crate::emit::bindless::IndexDependency::GpuUniform);
    assert_eq!(read.index.ready_raw_inputs(&[], |_| None), vec![selector]);
    assert_eq!(read.index.evaluate(&[]), None);
    assert_eq!(read.index.evaluate_with(&[], |input| (input == selector).then_some(202)), Some(202));
    shader.prepare_sparse_textures();
    let reads = shader.m.bindless_reads().expect("proof of sparse guest indices and native inputs");
    let [source, texture, array, static_texture] = reads.as_slice() else { panic!("expected the selector and three texture reads") };
    assert_eq!(source.kind, HeapReadKind::Raw);
    assert_eq!(source.index.evaluate(&[]), Some(7));
    for read in [texture, array] {
        assert!(read.sparse);
        assert_eq!(read.index.ready_raw_inputs(&[], |_| None), vec![selector]);
    }
    assert_eq!(static_texture.kind, HeapReadKind::Texture { dimension: 2 });
    assert_eq!(static_texture.index.evaluate(&[]), Some(11));
}

#[cfg(test)]
#[test]
fn wide_varying_guest_slots_use_sparse_lookup_but_rebased_tables_do_not() {
    use super::Attr;
    use crate::emit::shader::Shader;

    let mut shader = Shader::new(false);
    let entry = shader.entry;
    let lane = shader.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, shader.t.i32, 96, &[]);
    let last = shader.m.i32(999999);
    let wide = shader.op(entry, "binary.i32", Attr::ReadNone, shader.t.i32, 40, &[lane, last]);
    let user = shader.user_data_handle();
    let zero = shader.m.i32(0);
    let row = shader.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, shader.t.cbuf_ret, 59, &[user, zero]);
    let base = shader.m.extract(entry, row, 0);
    let rebased = shader.m.bin(entry, Bin::Add, base, wide);
    let dimensions = shader.m.named_struct("dx.types.Dimensions", vec![shader.t.i32; 4]);
    for (index, kind) in [(wide, 7), (rebased, 2)] {
        let texture = shader.heap_handle_at(entry, index, false, true, (kind, 1033), true);
        shader.op(entry, "getDimensions", Attr::ReadOnly, dimensions, 72, &[texture, zero]);
    }

    shader.prepare_sparse_textures();
    let reads = shader.m.bindless_reads().expect("proof of the sparse and rebased table accesses");
    let [sparse, table] = reads.as_slice() else { panic!("expected two descriptor reads") };
    assert!(sparse.sparse);
    assert_eq!(sparse.kind, HeapReadKind::Texture { dimension: 7 });
    assert!(!table.sparse);
    assert_eq!(table.kind, HeapReadKind::Texture { dimension: 2 });
    assert_eq!(table.index.dependency(), IndexDependency::BoundedVarying);
}

#[cfg(test)]
#[test]
fn bindless_proof_enumerates_divergent_indices() {
    use super::Attr;
    use crate::emit::shader::Shader;

    let mut shader = Shader::new(false);
    let entry = shader.entry;
    let lane = shader.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, shader.t.i32, 96, &[]);
    let mask = shader.m.i32(0b1010);
    let last = shader.m.i32(2);
    let shift = shader.m.i32(30);
    let sparse = shader.m.bin(entry, Bin::And, lane, mask);
    let clamped = shader.op(entry, "binary.i32", Attr::ReadNone, shader.t.i32, 40, &[lane, last]);
    let upper_bits = shader.m.bin(entry, Bin::LShr, lane, shift);
    let low_bits = shader.m.bin(entry, Bin::Shl, lane, shift);
    let mip = shader.m.i32(0);
    let dimensions = shader.m.named_struct("dx.types.Dimensions", vec![shader.t.i32; 4]);
    let base = shader.m.i32(100);
    for bounded in [sparse, clamped, upper_bits, low_bits] {
        let index = shader.m.bin(entry, Bin::Add, base, bounded);
        let texture = shader.heap_handle_at(entry, index, false, true, (2, 1033), true);
        shader.op(entry, "getDimensions", Attr::ReadOnly, dimensions, 72, &[texture, mip]);
    }

    let reads = shader.m.bindless_reads().expect("bounded divergent selectors");
    let expected = [vec![100, 102, 108, 110], vec![100, 101, 102], vec![100, 101, 102, 103],
        vec![100, 100 + (1 << 30), 100 + (2 << 30), 100 + (3 << 30)]];
    assert_eq!(reads.len(), expected.len());
    for (read, candidates) in reads.iter().zip(expected) {
        let count = candidates.len();
        assert_eq!(read.index.evaluate(&[]), None);
        assert_eq!(read.index.dependency(), crate::emit::bindless::IndexDependency::BoundedVarying);
        assert_eq!(read.index.bounded_candidates(&[], count), Some(candidates));
        assert_eq!(read.index.bounded_candidates(&[], count - 1), None);
    }
}

#[cfg(test)]
#[test]
fn bindless_proof_keeps_both_heap_indices_at_a_branch_merge() {
    use super::Attr;
    use crate::emit::{bindless::IndexDependency, shader::Shader};

    let mut shader = Shader::new(false);
    let entry = shader.entry;
    let (near, far, join) = (shader.m.new_block(), shader.m.new_block(), shader.m.new_block());
    let lane = shader.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, shader.t.i32, 96, &[]);
    let zero = shader.m.i32(0);
    let branch = shader.m.cmp(entry, pred::EQ, lane, zero);
    shader.m.terminate(entry, Term::CondBr(branch, near, far));
    shader.m.terminate(near, Term::Br(join));
    shader.m.terminate(far, Term::Br(join));
    let index = shader.m.phi(join, shader.t.i32);
    let first = shader.m.i32(123);
    let second = shader.m.i32(184);
    shader.m.set_phi(index, vec![(first, near), (second, far)]);
    let texture = shader.heap_handle_at(join, index, false, true, (4, 1033), true);
    let dimensions = shader.m.named_struct("dx.types.Dimensions", vec![shader.t.i32; 4]);
    shader.op(join, "getDimensions", Attr::ReadOnly, dimensions, 72, &[texture, zero]);

    let reads = shader.m.bindless_reads().expect("bounded branch merge");
    let [read] = reads.as_slice() else { panic!("expected a texture read"); };
    assert_eq!(read.kind, HeapReadKind::Texture { dimension: 4 });
    assert_eq!(read.index.dependency(), IndexDependency::BoundedVarying);
    assert_eq!(read.index.evaluate(&[]), None);
    assert_eq!(read.index.bounded_candidates(&[], 2), Some(vec![123, 184]));
    assert_eq!(read.index.bounded_candidates(&[], 1), None);

    shader.m.set_phi(index, vec![(first, near), (lane, far)]);
    assert!(shader.m.bindless_reads().is_none());
}

#[cfg(test)]
#[test]
fn bindless_proof_accepts_uint_texture_atomics_at_a_proven_index() {
    use super::Attr;
    use crate::emit::shader::Shader;
    let mut shader = Shader::new(false);
    let entry = shader.entry;
    let index = shader.m.i32(23);
    let zero = shader.m.i32(0);
    let one = shader.m.i32(1);
    let texture = shader.heap_handle_at(entry, index, false, false, (0x1002, 0x105), true);
    let missing = shader.m.undef(shader.t.i32);
    shader.op(entry, "atomicBinOp.i32", Attr::NoDuplicate, shader.t.i32, 78,
        &[texture, zero, zero, zero, missing, one]);
    let reads = shader.m.bindless_reads().expect("proven texture atomic");
    let [read] = reads.as_slice() else { panic!("expected exactly the texture UAV") };
    assert_eq!(read.kind, HeapReadKind::UintTexture2DUav);
    assert_eq!(read.index.evaluate(&[]), Some(23));
}

#[cfg(test)]
#[test]
fn bindless_table_base_can_only_be_rebased_when_all_uses_are_descriptor_addresses() {
    use super::Attr;
    use crate::emit::shader::Shader;
    let mut shader = Shader::new(false);
    let entry = shader.entry;
    let user = shader.user_data_handle();
    let zero = shader.m.i32(0);
    let row = shader.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, shader.t.cbuf_ret, 59, &[user, zero]);
    let base = shader.m.extract(entry, row, 0);
    let shift = shader.m.i32(5);
    let sibling = shader.m.i32(96);
    let sibling_base = shader.m.bin(entry, Bin::Add, base, sibling);
    let typed_index = shader.m.bin(entry, Bin::LShr, base, shift);
    let cbv_index = shader.m.bin(entry, Bin::LShr, sibling_base, shift);
    let typed = shader.heap_handle_at(entry, typed_index, false, false, (10, 1033), true);
    let cbv = shader.heap_handle_at(entry, cbv_index, false, false, (13, 0), true);
    shader.op(entry, "bufferLoad.f32", Attr::ReadOnly, shader.t.res_ret, 68, &[typed, zero, zero]);
    shader.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, shader.t.cbuf_ret, 59, &[cbv, zero]);
    let reads = shader.m.bindless_reads().expect("two descriptor accesses");
    assert_eq!(reads.iter().map(|read| read.table_entry).collect::<Vec<_>>(), [Some((0, 0)), Some((0, 3))]);
    assert_eq!(reads[1].index.evaluate(&[623_379 * 32]), Some(623_382));
    assert_eq!(reads[1].index.evaluate(&[475_711 * 32]), Some(475_714));

    shader.m.bin(entry, Bin::Add, base, typed_index);
    let reads = shader.m.bindless_reads().expect("two descriptor accesses");
    assert!(reads.iter().all(|read| read.table_entry.is_none()));
}

#[cfg(test)]
#[test]
fn bindless_proof_retains_both_typed_views_for_a_gpu_select() {
    use super::Attr;
    use crate::emit::{bindless::IndexDependency, shader::Shader};

    let mut shader = Shader::new(false);
    let entry = shader.entry;
    let lane = shader.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, shader.t.i32, 96, &[]);
    let zero = shader.m.i32(0);
    let test = shader.m.cmp(entry, pred::EQ, lane, zero);
    let yes = shader.m.i32(100);
    let no = shader.m.i32(105);
    let selected = shader.m.select(entry, test, yes, no);
    let ceiling = shader.m.i32(999_999);
    let index = shader.op(entry, "binary.i32", Attr::ReadNone, shader.t.i32, 40, &[selected, ceiling]);
    let texture = shader.heap_handle_at(entry, index, false, true, (2, 1033), true);
    let dimensions = shader.m.named_struct("dx.types.Dimensions", vec![shader.t.i32; 4]);
    shader.op(entry, "getDimensions", Attr::ReadOnly, dimensions, 72, &[texture, zero]);

    let reads = shader.m.bindless_reads().expect("typed select proof");
    let [read] = reads.as_slice() else { panic!("expected a texture read"); };
    assert_eq!(read.kind, HeapReadKind::Texture { dimension: 2 });
    assert_eq!(read.index.dependency(), IndexDependency::BoundedVarying);
    assert_eq!(read.index.evaluate(&[]), None);
    assert_eq!(read.index.bounded_candidates(&[], 2), Some(vec![100, 105]));
    assert_eq!(read.index.bounded_candidates(&[], 1), None);
}
