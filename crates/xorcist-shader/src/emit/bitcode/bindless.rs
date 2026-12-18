use super::{Attr, Bin, Cast, Const, Module, Op, Tag, Term, TypeDef, V, opt::map_operands, pred};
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

enum LoopExit {
    Equal { end: V, start: V },
    AtLeast { end: V, signed: bool },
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
    /// Gen9 image loads return the raw bits of integer texels. The three
    /// fields of the packed material word cover its low 16 bits.
    pub(in crate::emit) fn type_packed_sparse_texture_loads(&mut self, handles: &mut [(usize, u32, V, u32)]) {
        if handles.is_empty() { return }
        let mut uses = HashMap::<V, Vec<u32>>::new();
        for &id in self.blocks.iter().flat_map(|block| block.phis.iter().chain(&block.body)) {
            let mut op = self.insts[id as usize].op.clone();
            map_operands(&mut op, |value| {
                if matches!(value, V::Inst(_)) { uses.entry(value).or_default().push(id); }
                value
            });
        }
        let sole_user = |id| match uses.get(&V::Inst(id))?.as_slice() {
            &[one] => Some(one),
            _ => None,
        };
        for (_, handle, index, kind) in handles {
            if *kind != crate::emit::SPARSE_TEXTURE_KIND || !self.index_reads_heap_cbv(*index, 12) { continue }
            let Some(annotation) = sole_user(*handle) else { continue };
            let Some(load) = sole_user(annotation) else { continue };
            let Some(extract) = sole_user(load) else { continue };
            let Some(word) = sole_user(extract) else { continue };
            let Op::Call(function, args) = &self.insts[load as usize].op else { continue };
            if self.funcs[*function as usize].name != "dx.op.textureLoad.f32"
                || !matches!(self.insts[extract as usize].op, Op::Extract(V::Inst(source), 0) if source == load)
                || !matches!(self.insts[word as usize].op, Op::Cast(Cast::Bitcast, V::Inst(source)) if source == extract)
                || self.types[self.insts[word as usize].ty.0 as usize] != TypeDef::Int(32)
            {
                continue;
            }
            let masked = |value, mask| uses.get(&value).is_some_and(|ids| ids.iter().any(|&id| {
                matches!(self.insts[id as usize].op, Op::Bin(Bin::And, a, b)
                    if a == value && self.int_value(b) == Some(mask) || b == value && self.int_value(a) == Some(mask))
            }));
            let shifted = |bits| uses.get(&V::Inst(word)).is_some_and(|ids| ids.iter().any(|&id| {
                matches!(self.insts[id as usize].op, Op::Bin(Bin::LShr, V::Inst(source), shift)
                    if source == word && self.int_value(shift) == Some(bits) && masked(V::Inst(id), 63))
            }));
            if !masked(V::Inst(word), 15) || !shifted(4) || !shifted(10) { continue }

            let args = args.clone();
            let Op::Call(_, annotation_args) = &self.insts[annotation as usize].op else { continue };
            let Some(&properties) = annotation_args.get(2) else { continue };
            let properties_type = self.type_of(properties);
            let i32t = self.int(32);
            let ret = self.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
            let function_type = self.func_ty(ret, args.iter().map(|&arg| self.type_of(arg)).collect());
            self.ptr(function_type);
            let V::Func(function) = self.function("dx.op.textureLoad.i32", function_type, Some(Attr::ReadOnly), false)
                else { unreachable!("DXIL intrinsic is a function") };
            let props = [self.i32(2), self.i32(0x405)];
            let props = self.aggregate(properties_type, &props);
            let Op::Call(_, annotation_args) = &mut self.insts[annotation as usize].op else { unreachable!() };
            annotation_args[2] = props;
            self.insts[load as usize].op = Op::Call(function, args);
            self.insts[load as usize].ty = ret;
            self.insts[extract as usize].ty = i32t;
            let zero = self.i32(0);
            self.insts[word as usize].op = Op::Bin(Bin::Or, V::Inst(extract), zero);
            *kind |= crate::emit::SPARSE_TEXTURE_UINT;
        }
    }

    pub(in crate::emit) fn sparse_texture_handles(&self, pixel: bool) -> Vec<(usize, u32, V, u32)> {
        let mut handles = Vec::new();
        let mut seen = HashSet::new();
        for (block, body) in self.blocks.iter().enumerate() {
            for &id in &body.body {
                let Op::Call(function, args) = &self.insts[id as usize].op else { continue };
                let [_, V::Inst(handle), properties] = args.as_slice() else { continue };
                if self.funcs[*function as usize].name != "dx.op.annotateHandle" { continue }
                let kind = match self.bindless_aggregate(*properties).as_deref() {
                    Some(&[kind @ (2 | 7), 1033]) => kind as u32,
                    Some(&[5, 1033]) if pixel => 5,
                    _ => continue,
                };
                let Some(index) = self.resource_heap_index(*handle) else { continue };
                let Some(position) = body.body.iter().position(|id| id == handle) else { continue };
                if !seen.insert(*handle) { continue }
                let cbv = self.index_reads_heap_cbv(index, 12);
                let (raw, root_base) = self.sparse_selector_inputs(index);
                if kind == 5 && (!raw || self.blocks.iter().flat_map(|body| &body.body).any(|&user| {
                    matches!(&self.insts[user as usize].op, Op::Call(function, args)
                        if args.contains(&V::Inst(id)) && self.funcs[*function as usize].name != "dx.op.sampleLevel.f32")
                })) { continue }
                let wide = !root_base && self.bindless_index(index, true).is_some_and(|index|
                    index.dependency() == IndexDependency::BoundedVarying
                        && index.bounded_candidates(&[], 64).is_none());
                if !root_base && (raw || cbv || wide) {
                    handles.push((position, (block, *handle, index, kind)));
                }
            }
        }
        handles.sort_unstable_by_key(|(position, entry)| (entry.0, *position));
        handles.into_iter().map(|(_, entry)| entry).collect()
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
                // DXIL resource properties: the low byte of the component
                // word is the element's ComponentType.
                let typed = || Some(match component & 0xff {
                    8 | 9 | 11..=14 => TypedComponent::Float,
                    2 | 4 => TypedComponent::Signed,
                    3 | 5 => TypedComponent::Unsigned,
                    _ => return None,
                });
                let kind = match (self.int_value(*opcode), kind) {
                    (Some(216), 2) if component == 0x405 => HeapReadKind::UintTexture2D,
                    (Some(216), 1..=9) => HeapReadKind::Texture { dimension: kind as u8 },
                    (Some(216), 10) => HeapReadKind::Typed(typed()?),
                    // Bit 12 is UAV, bit 14 globally coherent.
                    (Some(216), 0x100a | 0x500a) => {
                        let components = ((component >> 8) & 0xff) as u8;
                        if !(1..=4).contains(&components) { return None }
                        HeapReadKind::TypedUav { component: typed()?, components }
                    }
                    (Some(216), 11) => HeapReadKind::Raw,
                    (Some(216), 0x100b | 0x500b) => HeapReadKind::RawUav,
                    (Some(216), 0x1002) if matches!(component, 0x105 | 0x405) => HeapReadKind::UintTexture2DUav,
                    (Some(216), 0x1002) if component == 0x107 => HeapReadKind::Uint64Texture2DUav,
                    (Some(216), 0x1002) if component == 0x409 => HeapReadKind::FloatTexture2DUav,
                    (Some(216), 0x1002) if (1..=4).contains(&(component >> 8))
                        && matches!(component & 0xff, 4 | 5 | 9) => HeapReadKind::FormattedTexture2DUavStore,
                    (Some(216), 13) => HeapReadKind::Constant,
                    _ => return None,
                };
                annotations.insert(V::Inst(id), (*handle, kind));
            }
        }
        let bounds = (gpu_bounds && (handles.values().any(|&(_, _, sparse)| sparse)
            || self.tags.values().any(|tag| *tag == Tag::TypedByView)
            || annotations.values().any(|(_, kind)| matches!(kind, HeapReadKind::Texture { .. })))).then(|| {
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
                    67 => name == "dx.op.textureStore.i32",
                    78 => matches!(name.as_str(), "dx.op.atomicBinOp.i32" | "dx.op.atomicBinOp.i64"),
                    79 => matches!(name.as_str(), "dx.op.atomicCompareExchange.i32" | "dx.op.atomicCompareExchange.i64"),
                    _ => false,
                },
                HeapReadKind::ByteOrTexture2DUav => return None,
                HeapReadKind::Uint64Texture2DUav => match opcode {
                    78 => name == "dx.op.atomicBinOp.i64",
                    79 => name == "dx.op.atomicCompareExchange.i64",
                    _ => false,
                },
                HeapReadKind::FloatTexture2DUav => match opcode {
                    66 => name == "dx.op.textureLoad.f32",
                    67 => name == "dx.op.textureStore.f32",
                    _ => false,
                },
                HeapReadKind::FormattedTexture2DUavStore => opcode == 67
                    && self.tags.get(&id) == Some(&Tag::TypedByView)
                    && matches!(name.as_str(), "dx.op.textureStore.f32" | "dx.op.textureStore.i32"),
                HeapReadKind::UintTexture2D => opcode == 66 && name == "dx.op.textureLoad.i32",
                HeapReadKind::Typed(component) => opcode == 68 && match component {
                    TypedComponent::Float => matches!(name.as_str(), "dx.op.bufferLoad.f16" | "dx.op.bufferLoad.f32"),
                    _ => matches!(name.as_str(), "dx.op.bufferLoad.i16" | "dx.op.bufferLoad.i32"),
                },
                HeapReadKind::TypedUav { component, .. } => {
                    let float = component == TypedComponent::Float;
                    let element = |op: &str| name.strip_prefix(op).is_some_and(|suffix|
                        if float { matches!(suffix, ".f16" | ".f32") } else { matches!(suffix, ".i16" | ".i32") });
                    match opcode {
                        68 => element("dx.op.bufferLoad"),
                        69 => element("dx.op.bufferStore"),
                        72 => name == "dx.op.getDimensions",
                        78 => !float && name == "dx.op.atomicBinOp.i32",
                        79 => !float && name == "dx.op.atomicCompareExchange.i32",
                        _ => false,
                    }
                }
                HeapReadKind::FormattedUavStore => return None,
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
            let typed_by_view = self.tags.get(&id) == Some(&Tag::TypedByView);
            let formatted_store = typed_by_view && opcode == 69 && matches!(kind, HeapReadKind::TypedUav { .. });
            let mut native_selector = false;
            let index = if let Some(bounds) = bounds.as_ref().filter(|_| sparse || typed_by_view) {
                self.linked_selector_index(index, bounds, Some(block))?
            } else {
                let direct = self.bindless_index(index, true);
                let for_texture = bounds.as_ref().filter(|_| matches!(kind, HeapReadKind::Texture { .. })
                    && direct.as_ref().is_none_or(|proof| proof.needs_narrowing(64)));
                // Native cube views can follow the same ordered material
                // buffer loads as sparse 2D views. Retain the selector value
                // without changing the shader's native descriptor lookup.
                let linked = for_texture.and_then(|bounds| self.linked_selector_index(index, bounds, Some(block)));
                native_selector = linked.is_some();
                linked.or(direct)?
            };
            let uniform_texture_uav = gpu_bounds && kind.is_texture_uav()
                && index.dependency() == IndexDependency::GpuUniform;
            if kind.is_uav() && index.dependency() > IndexDependency::RootData && !uniform_texture_uav {
                return None;
            }
            let condition = self.bindless_condition(block).or_else(|| {
                if !typed_by_view { return None }
                let (test, side) = typed_guard.get_or_insert_with(|| self.entry_guard(false)).as_ref()?;
                Some((test.clone(), side[block]?))
            });
            let gpu_condition = if (sparse || native_selector || uniform_texture_uav
                || typed_by_view && index.dependency() > IndexDependency::RootData)
                && condition.is_none()
            {
                bounds.as_ref().and_then(|bounds| block_guards.entry(block).or_insert_with(||
                    self.sparse_block_guard(block, bounds)).clone())
                    .or_else(|| sparse_guard.as_ref().and_then(|(test, side)| Some((test.clone(), side[block]?))))
            } else {
                None
            };
            let kind = if kind == HeapReadKind::UintTexture2DUav && name.ends_with(".i64") {
                // Windows DXC annotates R32G32_UINT atomics as U32 and
                // expresses their 64-bit width in the intrinsic signature.
                HeapReadKind::Uint64Texture2DUav
            } else if kind == HeapReadKind::UintTexture2DUav && opcode == 78
                && self.int_value(args[2]) == Some(2)
                && self.static_upper(*args.get(6)?, &HashMap::new(), 16).is_some_and(|last| last <= 255)
            {
                HeapReadKind::ByteOrTexture2DUav
            } else if formatted_store {
                HeapReadKind::FormattedUavStore
            } else if typed_by_view && opcode == 67 && kind.is_texture_uav() {
                HeapReadKind::FormattedTexture2DUavStore
            } else if typed_by_view {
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
        // An entire material selection can share a RAW table and CBV base
        // across several arms. Their independent address proofs all count
        // here. Descriptor enumeration still has its own runtime bound.
        self.push_index(value, &mut ops, 0, &mut 224, true, context)?;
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
                let values = self.phi_values(value, |_| true);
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
            Op::Cmp(cmp @ (pred::OLT | pred::UGE), limit, value)
                if self.float_k(limit).is_some_and(|limit| limit > 0.0 && limit.is_finite()) =>
            {
                // A draw-uniform zero weight can make this comparison
                // exact even when the contributing colour values vary.
                let zero = self.float_zero_when(value, bounds, 24)?;
                Some(HeapIndex(vec![IndexOp::Choice {
                    test: Box::new(zero),
                    yes: Box::new(HeapIndex(vec![IndexOp::Constant(u32::from(cmp == pred::UGE))])),
                    no: Box::new(varying()),
                }]))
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

    /// A sufficient condition for a float to be either signed zero.
    /// Unknown operands retain all possibilities in the enclosing guard.
    fn float_zero_when(&self, value: V, bounds: &IndexBounds<'_>, depth: u8) -> Option<HeapIndex> {
        fn and(mut a: HeapIndex, b: HeapIndex) -> HeapIndex {
            if a.0 == [IndexOp::Constant(1)] { return b }
            if a == b || b.0 == [IndexOp::Constant(1)] { return a }
            a.0.extend(b.0);
            a.0.push(IndexOp::And);
            a
        }
        fn either(a: Option<HeapIndex>, b: Option<HeapIndex>) -> Option<HeapIndex> {
            match (a, b) {
                (Some(mut a), Some(b)) if a != b => {
                    a.0.extend(b.0);
                    a.0.push(IndexOp::Or);
                    Some(a)
                }
                (a, b) => a.or(b),
            }
        }
        fn zero_test(module: &Module, test: V, bounds: &IndexBounds<'_>, depth: u8) -> Option<HeapIndex> {
            let depth = depth.checked_sub(1)?;
            let V::Inst(id) = test else { return None };
            match module.insts[id as usize].op {
                // The optimizer can expand min(abs(a), abs(b)) == 0 into
                // separate zero comparisons. Either one still proves zero.
                Op::Bin(Bin::Or, a, b) => either(zero_test(module, a, bounds, depth), zero_test(module, b, bounds, depth)),
                Op::Cmp(pred::OEQ, a, b) if module.float_k(a) == Some(0.0) => module.float_zero_when(b, bounds, depth),
                Op::Cmp(pred::OEQ, a, b) if module.float_k(b) == Some(0.0) => module.float_zero_when(a, bounds, depth),
                _ => None,
            }
        }

        let depth = depth.checked_sub(1)?;
        if let Some(constant) = self.float_k(value) {
            return (constant == 0.0).then(|| HeapIndex(vec![IndexOp::Constant(1)]));
        }
        let V::Inst(id) = value else { return None };
        let zero = |value| self.float_zero_when(value, bounds, depth);
        let finite = |value| self.float_k(value).is_some_and(f32::is_finite)
            || self.float_intrinsic(value, "dx.op.unary.f32", 7).is_some(); // Saturate
        let product = |a, b| either(finite(a).then(|| zero(b)).flatten(), finite(b).then(|| zero(a)).flatten());
        match self.insts[id as usize].op {
            Op::Bin(Bin::Mul, a, b) if self.types[self.type_of(value).0 as usize] == TypeDef::Float => product(a, b),
            Op::Select(test, yes, no) => match (zero(yes), zero(no)) {
                (Some(a), Some(b)) => Some(and(a, b)),
                (None, None) => None,
                (yes, no) => {
                    let taken = yes.is_some();
                    let when = if taken && let Some(when) = zero_test(self, test, bounds, depth) {
                        when
                    } else {
                        let mut test = self.sparse_guard_index(test, bounds, depth)?;
                        if test.dependency() >= IndexDependency::BoundedVarying {
                            test = HeapIndex(vec![IndexOp::MayTake { test: Box::new(test), taken: !taken },
                                IndexOp::Constant(0), IndexOp::Eq]);
                        } else if !taken {
                            test.0.extend([IndexOp::Constant(0), IndexOp::Eq]);
                        }
                        test
                    };
                    Some(and(yes.or(no)?, when))
                }
            },
            Op::Call(..) => {
                if let Some(&[arg]) = self.float_intrinsic(value, "dx.op.unary.f32", 6) {
                    return zero(arg);
                }
                if let Some(&[a, b, sum]) = self.float_intrinsic(value, "dx.op.tertiary.f32", 46) {
                    return Some(and(product(a, b)?, zero(sum)?));
                }
                if let Some(&[a, b]) = self.float_intrinsic(value, "dx.op.binary.f32", 36)
                    && let Some(&[a]) = self.float_intrinsic(a, "dx.op.unary.f32", 6)
                    && let Some(&[b]) = self.float_intrinsic(b, "dx.op.unary.f32", 6)
                {
                    // DXIL FMin selects the numeric input when only one
                    // operand is NaN. Both absolute values are non-negative.
                    return either(zero(a), zero(b));
                }
                None
            }
            _ => None,
        }
    }

    fn float_intrinsic(&self, value: V, name: &str, opcode: i64) -> Option<&[V]> {
        let V::Inst(id) = value else { return None };
        let Op::Call(function, args) = &self.insts[id as usize].op else { return None };
        let (&first, args) = args.split_first()?;
        (self.funcs[*function as usize].name == name && self.int_value(first) == Some(opcode)).then_some(args)
    }

    /// Recover the three source values of the lowered median, including the
    /// original integer NaN tests. Each source enters the selector proof once.
    fn selector_median(&self, value: V) -> Option<[V; 3]> {
        let V::Inst(id) = value else { return None };
        let Op::Select(nan, least, median) = self.insts[id as usize].op else { return None };
        let min = |v| self.float_intrinsic(v, "dx.op.binary.f32", 36);
        let max = |v| self.float_intrinsic(v, "dx.op.binary.f32", 35);
        let &[lo, c] = min(least)? else { return None };
        let &[a, b] = min(lo)? else { return None };
        let &[low, cap] = max(median)? else { return None };
        let &[high, third] = min(cap)? else { return None };
        if low != lo || third != c || ![[a, b], [b, a]].iter().any(|pair| max(high) == Some(pair)) { return None }

        let values = [a, b, c];
        let bitcast = |value, input| matches!(value, V::Inst(id)
            if matches!(self.insts[id as usize].op, Op::Cast(Cast::Bitcast, source) if source == input));
        let mut checked = [false; 3];
        let mut tests = vec![nan];
        for _ in 0..5 {
            let Some(test) = tests.pop() else { break };
            if self.int_value(test) == Some(0) { continue }
            let V::Inst(test) = test else { return None };
            match self.insts[test as usize].op {
                Op::Bin(Bin::Or, x, y) => tests.extend([x, y]),
                Op::Cmp(pred::IUGT, V::Inst(abs), inf) if self.int_value(inf) == Some(0x7f80_0000) => {
                    let Op::Bin(Bin::And, bits, mask) = self.insts[abs as usize].op else { return None };
                    if self.int_value(mask) != Some(0x7fff_ffff) { return None }
                    let matches = values.map(|v| bitcast(bits, v) || bitcast(v, bits));
                    if !matches.contains(&true) { return None }
                    checked = std::array::from_fn(|i| checked[i] || matches[i]);
                }
                _ => return None,
            }
        }
        (tests.is_empty() && values.iter().zip(checked).all(|(&v, seen)| seen || self.float_k(v).is_some_and(|k| !k.is_nan())))
            .then_some(values)
    }

    fn push_selector_float(
        &self, value: V, out: &mut Vec<IndexOp>, depth: u8, remaining: &mut u8, context: Option<IndexContext<'_>>,
    ) -> Option<()> {
        if depth >= 24 || self.types[self.type_of(value).0 as usize] != TypeDef::Float { return None }
        *remaining = remaining.checked_sub(1)?;
        if let Some(value) = self.float_k(value) {
            out.push(IndexOp::Constant(value.to_bits()));
            return Some(());
        }
        let V::Inst(id) = value else { return None };
        let (op, first, second, third) = match self.insts[id as usize].op {
            Op::Cast(cast @ (Cast::Bitcast | Cast::UiToFp), source) if self.types[self.type_of(source).0 as usize] == TypeDef::Int(32) => {
                self.push_index(source, out, depth + 1, remaining, true, context)?;
                if cast == Cast::UiToFp { out.push(IndexOp::UintToFloat); }
                return Some(());
            }
            Op::Bin(Bin::Add, a, b) => (IndexOp::FloatAdd, a, b, None),
            Op::Select(..) => {
                let [a, b, c] = self.selector_median(value)?;
                (IndexOp::FloatMedian, a, b, Some(c))
            }
            Op::Call(..) => {
                if let Some(&[a, b]) = self.float_intrinsic(value, "dx.op.binary.f32", 35) {
                    (IndexOp::FloatMax, a, b, None)
                } else {
                    let &[a, b] = self.float_intrinsic(value, "dx.op.binary.f32", 36)? else { return None };
                    (IndexOp::FloatMin, a, b, None)
                }
            }
            _ => return None,
        };
        for arg in [first, second].into_iter().chain(third) {
            self.push_selector_float(arg, out, depth + 1, remaining, context)?;
        }
        out.push(op);
        Some(())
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
                "dx.op.storeOutput.i32" | "dx.op.storeVertexOutput.i32"
                | "dx.op.storeOutput.f32" | "dx.op.storeVertexOutput.f32"))
                .then_some(*value);
            writes.entry((sig, col)).or_default().push(value);
        }
        writes.into_iter().filter_map(|((id, component), values)| {
            let output = outputs.get(id as usize)?;
            if output.kind != 0 || !matches!(output.comp, 5 | 9) || component >= output.cols { return None }
            let values = values.into_iter().collect::<Option<Vec<_>>>()?;
            if output.comp == 9 {
                let mut field = Vec::new();
                let mut budget = 128;
                let mut last = 0;
                for (i, &value) in values.iter().enumerate() {
                    if self.types[self.type_of(value).0 as usize] != TypeDef::Float { return None }
                    last = last.max(self.project_float_uint(value, &mut field, &mut budget)?);
                    if i != 0 { field.push(IndexOp::Alternatives); }
                }
                return Some(OutputBound {
                    name: output.name.clone(), semantic: output.index, component, float_uint: true,
                    last: Some(last), fields: vec![(0, HeapIndex(field))], user: Vec::new(),
                });
            }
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
                name: output.name.clone(), semantic: output.index, component, float_uint: false,
                last, fields, user: Vec::new(),
            })
        }).collect()
    }

    /// Project a packed output before tracing its raw selectors. Bits outside
    /// the field can depend on unrelated vertex data and on different loads.
    fn project_output(&self, value: V, mask: u32, out: &mut Vec<IndexOp>, budget: &mut u8) -> Option<()> {
        self.project_field(value, mask, out, budget, false)
    }

    fn project_field(&self, value: V, mask: u32, out: &mut Vec<IndexOp>, budget: &mut u8, finite_hull: bool) -> Option<()> {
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
                    self.project_field(value, mask, out, budget, finite_hull)?;
                    if i != 0 { out.push(IndexOp::Alternatives); }
                }
            }
            &Op::Select(_, yes, no) => {
                self.project_field(yes, mask, out, budget, finite_hull)?;
                self.project_field(no, mask, out, budget, finite_hull)?;
                out.push(IndexOp::Alternatives);
            }
            &Op::Bin(Bin::And, a, b) => {
                let (other, bits) = constant(a).map(|c| (b, c)).or_else(|| Some((a, constant(b)?)))?;
                let mask = mask & bits;
                let mut branch = Vec::new();
                let mut left = *budget;
                if self.project_field(other, mask, &mut branch, &mut left, finite_hull).is_some() {
                    out.extend(branch);
                    *budget = left;
                } else if finite_hull && u16::try_from(mask).is_ok() {
                    // This field alone bounds every source offset even if
                    // the earlier producer address is unresolved.
                    out.extend([IndexOp::RasterField(mask + 1), IndexOp::Constant(mask), IndexOp::And]);
                } else {
                    return None;
                }
            }
            &Op::Bin(Bin::Shl, a, b) => {
                let shift = constant(b)?;
                self.project_field(a, mask.checked_shr(shift)?, out, budget, finite_hull)?;
                out.extend([IndexOp::Constant(shift), IndexOp::Shl]);
            }
            &Op::Bin(Bin::LShr, a, b) => {
                let shift = constant(b)?;
                self.project_field(a, mask.checked_shl(shift)?, out, budget, finite_hull)?;
                out.extend([IndexOp::Constant(shift), IndexOp::LShr]);
            }
            &Op::Bin(Bin::Or, a, b) => {
                self.project_field(a, mask, out, budget, finite_hull)?;
                self.project_field(b, mask, out, budget, finite_hull)?;
                out.push(IndexOp::Or);
            }
            &Op::Bin(Bin::Add, a, b) => {
                let low = mask & mask.wrapping_neg();
                let (low_mask, needs_mask) = if [a, b].into_iter().all(|value| self.zero_low_bits(value, low - 1)) {
                    ((!0u32) << mask.trailing_zeros(), true)
                } else {
                    (u32::MAX, mask != u32::MAX)
                };
                self.project_field(a, low_mask, out, budget, finite_hull)?;
                self.project_field(b, low_mask, out, budget, finite_hull)?;
                out.push(IndexOp::Add);
                if needs_mask { out.extend([IndexOp::Constant(mask), IndexOp::And]); }
            }
            Op::Cast(Cast::FpToUi, _) => {
                let count = self.bounded_float_to_uint(value)? + 1;
                if mask & (u32::from(count).next_power_of_two() - 1) == 0 {
                    out.push(IndexOp::Constant(0));
                } else {
                    out.extend([IndexOp::RasterField(u32::from(count)), IndexOp::Constant(mask), IndexOp::And]);
                }
            }
            _ => {
                let (descriptor, offset, _, component) = self.bindless_raw_dword(value, true)?;
                let descriptor = self.bindless_index(descriptor, false)?;
                let mut bytes = Vec::new();
                self.project_field(offset, u32::MAX, &mut bytes, budget, finite_hull)?;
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

    /// Integer values carried through a flat f32 output. Bitcasts are
    /// treated as transport for the float encoding, including Phi inputs.
    fn project_float_uint(&self, value: V, out: &mut Vec<IndexOp>, budget: &mut u8) -> Option<u32> {
        *budget = budget.checked_sub(1)?;
        if let V::Const(id) = value {
            let bits = match self.consts[id as usize].1 {
                Const::Float(bits) => bits,
                Const::Int(bits) => bits as u32,
                _ => return None,
            };
            let float = f32::from_bits(bits);
            let integer = float as u32;
            if float != integer as f32 || integer > u16::MAX as u32 { return None }
            out.push(IndexOp::Constant(integer));
            return Some(integer);
        }
        let V::Inst(id) = value else { return None };
        match &self.insts[id as usize].op {
            &Op::Cast(Cast::UiToFp, input) => {
                if self.types[self.type_of(input).0 as usize] != TypeDef::Int(32) { return None }
                let last = self.static_upper(input, &HashMap::new(), 16)?;
                if last > u16::MAX as u32 { return None }
                self.project_field(input, u32::MAX, out, budget, true)?;
                Some(last)
            }
            &Op::Cast(Cast::Bitcast, input) => self.project_float_uint(input, out, budget),
            Op::Phi(incoming) => {
                let mut last = 0;
                for (i, &(value, _)) in incoming.iter().enumerate() {
                    last = last.max(self.project_float_uint(value, out, budget)?);
                    if i != 0 { out.push(IndexOp::Alternatives); }
                }
                Some(last)
            }
            &Op::Select(_, yes, no) => {
                let yes = self.project_float_uint(yes, out, budget)?;
                let no = self.project_float_uint(no, out, budget)?;
                out.push(IndexOp::Alternatives);
                Some(yes.max(no))
            }
            _ => None,
        }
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
            Op::Cast(Cast::FpToUi, value) if self.types[self.type_of(*value).0 as usize] == TypeDef::Float => {
                self.rounded_mad_uint_upper(*value, depth)
            }
            Op::Phi(incoming) => incoming.iter().try_fold(0, |last, &(value, _)| Some(last.max(upper(value)?))),
            Op::Bin(Bin::And, a, b) => constant(*a).or_else(|| constant(*b)),
            Op::Bin(Bin::Shl, a, b) => {
                let factor = 1u32.checked_shl(constant(*b)?)?;
                upper(*a)?.checked_mul(factor)
            }
            Op::Bin(Bin::LShr, a, b) if self.types[self.insts[id as usize].ty.0 as usize] == TypeDef::Int(32) =>
                upper(*a).unwrap_or(u32::MAX).checked_shr(constant(*b)?),
            _ => None,
        }
    }

    /// Bounds of finite FP32 values in the native clamp and merge idiom.
    /// Gen9 VGPRs carry raw bits, so a float may pass through an integer
    /// PHI before the next instruction interprets it as a float again.
    fn finite_float_bounds(&self, value: V, depth: u8) -> Option<(f32, f32)> {
        let depth = depth.checked_sub(1)?;
        let ty = &self.types[self.type_of(value).0 as usize];
        if !matches!(ty, TypeDef::Float | TypeDef::Int(32)) { return None }
        let bounds = |value| self.finite_float_bounds(value, depth);
        let union = |(min, max): (f32, f32), (other_min, other_max)| {
            (min.min(other_min), max.max(other_max))
        };
        match value {
            V::Const(id) => {
                let bits = match (ty, &self.consts[id as usize].1) {
                    (TypeDef::Float, Const::Float(bits)) => *bits,
                    (TypeDef::Int(32), _) => self.int_value(value)? as u32,
                    _ => return None,
                };
                let number = f32::from_bits(bits);
                number.is_finite().then_some((number, number))
            }
            V::Inst(id) => match &self.insts[id as usize].op {
                Op::Cast(Cast::Bitcast, value) => bounds(*value),
                Op::Bin(Bin::And, a, b) if *ty == TypeDef::Int(32) => {
                    // The magnitude bits of nonnegative finite FP32 values
                    // are ordered as unsigned integers. Intersecting two
                    // encodings cannot increase either magnitude. A sign
                    // on zero still represents zero after the intersection.
                    let (a_min, a_max) = bounds(*a)?;
                    let (b_min, b_max) = bounds(*b)?;
                    (a_min >= 0.0 && b_min >= 0.0).then_some((0.0, a_max.min(b_max)))
                }
                Op::Select(_, yes, no) => Some(union(bounds(*yes)?, bounds(*no)?)),
                Op::Phi(incoming) => {
                    let (&(first, _), rest) = incoming.split_first()?;
                    rest.iter().try_fold(bounds(first)?, |range, &(value, _)| Some(union(range, bounds(value)?)))
                }
                Op::Call(function, args) => match (self.funcs[*function as usize].name.as_str(), args.as_slice()) {
                    ("dx.op.unary.f32", [opcode, _]) if self.int_value(*opcode) == Some(7) => Some((0.0, 1.0)),
                    ("dx.op.binary.f32", [opcode, a, b]) if self.int_value(*opcode) == Some(35) => {
                        let (a_min, a_max) = bounds(*a)?;
                        let (b_min, b_max) = bounds(*b)?;
                        Some((a_min.max(b_min), a_max.max(b_max)))
                    }
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        }
    }

    /// Bound a rounded nonnegative affine function of a proven FP32 range.
    /// Accept either single- or double-rounded FMad. Round_ne adds at most one.
    fn rounded_mad_uint_upper(&self, value: V, depth: u8) -> Option<u32> {
        let call = |value, name: &str, opcode| {
            let V::Inst(id) = value else { return None };
            let Op::Call(function, args) = &self.insts[id as usize].op else { return None };
            (self.funcs[*function as usize].name == name && self.int_value(*args.first()?) == Some(opcode))
                .then_some(&args[1..])
        };
        let constant = |value| {
            let V::Const(id) = value else { return None };
            let Const::Float(bits) = self.consts[id as usize].1 else { return None };
            let number = f32::from_bits(bits);
            (number.is_finite() && number >= 0.0).then_some(number)
        };
        let &[value] = call(value, "dx.op.unary.f32", 26)? else { return None };
        let &[input, scale, bias] = call(value, "dx.op.tertiary.f32", 46)? else { return None };
        let (scale, input) = if let Some(scale) = constant(scale) { (scale, input) }
            else { (constant(input)?, scale) };
        let (min, max) = self.finite_float_bounds(input, depth)?;
        if min < 0.0 { return None }
        let bias = constant(bias)?;
        let maximum = max.mul_add(scale, bias).max(max * scale + bias);
        (maximum < 255.0).then(|| maximum.ceil() as u32 + 1)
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
        Some(HeapIndex(vec![IndexOp::RasterField(u32::from(count))]))
    }

    /// Integer transport across flat FP32 values and exact integral
    /// multiplications. All products fit in the integer precision of f32.
    fn raster_float_integer(&self, value: V, bounds: &RasterBounds, depth: u8) -> Option<(u32, HeapIndex)> {
        let depth = depth.checked_sub(1)?;
        let integral = |value| {
            let V::Const(id) = value else { return None };
            let Const::Float(bits) = self.consts[id as usize].1 else { return None };
            let value = f32::from_bits(bits);
            let integer = value as u32;
            (value == integer as f32 && integer <= 1 << 24).then_some(integer)
        };
        if let Some(integer) = integral(value) {
            return Some((integer, HeapIndex(vec![IndexOp::Constant(integer)])));
        }
        let V::Inst(id) = value else { return None };
        let inst = &self.insts[id as usize];
        if self.types[inst.ty.0 as usize] != TypeDef::Float { return None }
        match &inst.op {
            Op::Call(function, args) if self.funcs[*function as usize].name == "dx.op.loadInput.f32" => {
                let [op, sig, row, col, ..] = args.as_slice() else { return None };
                if self.int_value(*op) != Some(4) || self.int_value(*row) != Some(0) { return None }
                let key = (u32::try_from(self.int_value(*sig)?).ok()?, u8::try_from(self.int_value(*col)?).ok()?);
                let (last, field) = bounds.float_uint.get(&key)?;
                Some((*last, field.clone().unwrap_or_else(|| HeapIndex(vec![IndexOp::RasterField(last + 1)]))))
            }
            &Op::Bin(Bin::Mul, a, b) => {
                let (input, factor) = integral(a).map(|factor| (b, factor)).or_else(|| Some((a, integral(b)?)))?;
                let (last, mut field) = self.raster_float_integer(input, bounds, depth)?;
                let last = last.checked_mul(factor).filter(|&value| value <= 1 << 24)?;
                field.0.extend([IndexOp::Constant(factor), IndexOp::Mul]);
                Some((last, field))
            }
            &Op::Select(_, yes, no) => {
                let (yes_last, mut yes) = self.raster_float_integer(yes, bounds, depth)?;
                let (no_last, no) = self.raster_float_integer(no, bounds, depth)?;
                yes.0.extend(no.0);
                yes.0.push(IndexOp::Alternatives);
                Some((yes_last.max(no_last), yes))
            }
            _ => None,
        }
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
        if let Some(last) = self.guarded_float_to_uint(value, at, bounds) {
            return Some(HeapIndex(vec![IndexOp::Constant(last + 1)]));
        }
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

    /// An ordered, dominating interval makes truncation of the lane's
    /// coordinate finite. A false `select(cond, test, true)` proves both
    /// `cond` and `!test`; unordered comparisons keep NaNs out of the proof.
    fn guarded_float_to_uint(&self, value: V, at: usize, bounds: &IndexBounds<'_>) -> Option<u32> {
        let V::Inst(cast) = value else { return None };
        let Op::Cast(Cast::FpToUi, value) = self.insts[cast as usize].op else { return None };
        if self.types[self.type_of(value).0 as usize] != TypeDef::Float { return None }
        let mut pending = self.dominating_conditions(at, bounds).collect::<Vec<_>>();
        let mut seen = HashSet::new();
        let mut nonnegative = false;
        let mut upper: Option<u32> = None;
        while let Some((condition, taken)) = pending.pop() {
            let V::Inst(id) = condition else { continue };
            if !seen.insert((id, taken)) { continue }
            match self.insts[id as usize].op {
                Op::Select(test, yes, no) => {
                    for (edge, arm, other) in [(true, yes, no), (false, no, yes)] {
                        if self.int_value(other).is_some_and(|other| (other != 0) != taken) {
                            pending.extend([(test, edge), (arm, taken)]);
                        }
                    }
                }
                Op::Bin(Bin::And, a, b) if taken => pending.extend([(a, true), (b, true)]),
                Op::Bin(Bin::Or, a, b) if !taken => pending.extend([(a, false), (b, false)]),
                Op::Cmp(op, a, b) if op <= pred::TRUE => {
                    let op = if taken { op } else { pred::TRUE ^ op };
                    let (constant, op) = if a == value { (b, op) } else if b == value {
                        (a, match op {
                            pred::OGT => pred::OLT, pred::OGE => pred::OLE,
                            pred::OLT => pred::OGT, pred::OLE => pred::OGE,
                            _ => continue,
                        })
                    } else { continue };
                    let V::Const(constant) = constant else { continue };
                    let Const::Float(bits) = self.consts[constant as usize].1 else { continue };
                    let bound = f32::from_bits(bits);
                    if matches!(op, pred::OGT | pred::OGE) && bound.is_finite() && bound >= 0.0 {
                        nonnegative = true;
                    }
                    if !(0.0..f64::from(u32::MAX)).contains(&f64::from(bound)) { continue }
                    let last = match op {
                        pred::OLT if bound > 0.0 => bound.ceil() as u32 - 1,
                        pred::OLE => bound.floor() as u32,
                        _ => continue,
                    };
                    upper = Some(upper.map_or(last, |known| known.min(last)));
                }
                _ => {}
            }
        }
        upper.filter(|_| nonnegative)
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

    /// Recover the guest exit and emitted cap for a zero-based iteration index.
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
        let increment_initial = |next| {
            let V::Inst(counter) = self.increment_source(next)? else { return None };
            let phi = &self.insts[counter as usize];
            let Op::Phi(incoming) = &phi.op else { return None };
            if bounds.blocks[counter as usize] != head || self.types[phi.ty.0 as usize] != TypeDef::Int(32)
                || incoming.len() != 2 || !incoming.contains(&(next, back))
            {
                return None;
            }
            incoming.iter().find_map(|&(value, from)| (from == entry).then_some(value))
        };
        let mut cap = None;
        let mut count = None;
        for (condition, taken) in tests.into_iter().flatten() {
            let Op::Cmp(op, a, b) = self.insts[condition as usize].op else { continue };
            if matches!((op, taken), (pred::EQ, true) | (pred::NE, false)) {
                for (next, limit) in [(a, b), (b, a)] {
                    if let Some(initial) = increment_initial(next)
                        && self.loop_invariant(initial, head, bounds) && self.loop_invariant(limit, head, bounds)
                    {
                        count = Some(LoopExit::Equal { end: limit, start: initial });
                        break;
                    }
                }
            }
            if matches!((op, taken), (pred::IUGE, true) | (pred::IULT, false))
                && increment_initial(a).is_some_and(|initial| self.int_value(initial) == Some(0))
            {
                if let Some(limit) = self.int_value(b).and_then(|n| u32::try_from(n).ok()) {
                    let limit = limit.max(1);
                    cap = Some(cap.map_or(limit, |previous: u32| previous.min(limit)));
                } else {
                    count = Some(LoopExit::AtLeast { end: b, signed: false });
                }
            } else if matches!((op, taken), (pred::SGE, true) | (pred::SLT, false))
                && increment_initial(a).is_some_and(|initial| self.int_value(initial) == Some(0))
            {
                count = Some(LoopExit::AtLeast { end: b, signed: true });
            }
        }
        let cap = cap?;
        let capped = || HeapIndex(vec![IndexOp::Constant(cap)]);
        let operand = |value| {
            self.loop_invariant(value, head, bounds).then(|| self.uniform_guard_operand(value, bounds)).flatten()
        };
        match count {
            Some(LoopExit::Equal { end, start }) => {
                let Some(mut count) = operand(end) else { return Some(capped()) };
                // A post-increment equality exits after the modular distance
                // from its start. Distance zero takes a full wrap.
                if self.int_value(start) != Some(0) {
                    let Some(start) = operand(start) else { return Some(capped()) };
                    count.0.extend(start.0);
                    count.0.push(IndexOp::Sub);
                }
                count.0.extend([IndexOp::Constant(u32::MAX), IndexOp::Add, IndexOp::Constant(cap - 1),
                    IndexOp::UMin, IndexOp::Constant(1), IndexOp::Add]);
                Some(count)
            }
            Some(LoopExit::AtLeast { end, signed }) if !signed || cap <= i32::MAX as u32 => {
                let Some(mut count) = operand(end) else { return Some(capped()) };
                let max = if signed { IndexOp::SMax } else { IndexOp::UMax };
                count.0.extend([IndexOp::Constant(1), max, IndexOp::Constant(cap), IndexOp::UMin]);
                Some(count)
            }
            _ => Some(capped()),
        }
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
                ("dx.op.waveActiveOp.i32", [_, V::Inst(candidate), _, _])
                    if self.tags.get(&id) == Some(&Tag::PartitionedTextureIndex) => {
                    if let Op::Select(_, source, ignored) = self.insts[*candidate as usize].op
                        && self.int_value(ignored) == Some(-1)
                    {
                        source
                    } else {
                        value
                    }
                }
                _ => value,
            },
            Op::Select(_, yes, no) => {
                let source = self.wave_value(*yes, depth - 1);
                if source == self.wave_value(*no, depth - 1) { source } else { value }
            }
            _ => value,
        }
    }

    fn phi_values(&self, root: V, mut admits_edge: impl FnMut(usize) -> bool) -> Vec<V> {
        let mut pending = vec![root];
        let mut seen = HashSet::new();
        let mut values = Vec::new();
        while let Some(value) = pending.pop() {
            if !seen.insert(value) { continue }
            if let V::Inst(id) = value && let Op::Phi(incoming) = &self.insts[id as usize].op {
                pending.extend(incoming.iter().rev().filter_map(|&(value, from)| admits_edge(from).then_some(value)));
            } else {
                values.push(value);
            }
        }
        values
    }

    // Dominating edges of a Phi predecessor and a sampler can disagree on
    // one SSA predicate. They can only carry different evaluations when
    // control can return to the block that defines the predicate.
    fn condition_runs_once(&self, test: V, bounds: &IndexBounds<'_>) -> bool {
        let V::Inst(id) = test else { return false };
        let Some(&block) = bounds.blocks.get(id as usize).filter(|&&block| block < self.blocks.len()) else { return false };
        let mut pending = self.successors(block).to_vec();
        let mut seen = HashSet::new();
        while let Some(next) = pending.pop() {
            if next == block { return false }
            if seen.insert(next) { pending.extend(self.successors(next).iter().copied()) }
        }
        true
    }

    /// Record the low bits of a raw view address. Retain the base expression
    /// when the suffix arithmetic stays within the same record.
    fn raw_record_offset(&self, value: V, depth: u8) -> Option<(u32, u32, Option<V>)> {
        let depth = depth.checked_sub(1)?;
        let V::Inst(id) = value else { return None };
        let inst = &self.insts[id as usize];
        if self.types[inst.ty.0 as usize] != TypeDef::Int(32) { return None }
        let immediate = |value| self.int_value(value).map(|value| value as u32);
        match inst.op {
            Op::Bin(Bin::Shl, _, shift) => Some((0, 1u32.checked_shl(immediate(shift)?)?, Some(value))),
            Op::Bin(op @ (Bin::Add | Bin::Or), a, b) => {
                let (base, add) = immediate(a).map(|add| (b, add))
                    .or_else(|| immediate(b).map(|add| (a, add)))?;
                let (first, stride, record) = self.raw_record_offset(base, depth)?;
                let same_record = if op == Bin::Add { first.checked_add(add).is_some_and(|offset| offset < stride) }
                    else { add < stride };
                let first = if op == Bin::Add { first.wrapping_add(add) } else { first | add };
                Some((first & (stride - 1), stride, record.filter(|_| same_record)))
            }
            Op::Bin(Bin::And, a, b) => {
                let (base, mask) = immediate(a).map(|mask| (b, mask))
                    .or_else(|| immediate(b).map(|mask| (a, mask)))?;
                let alignment = 1u32.checked_shl(mask.trailing_zeros())?;
                if mask != !(alignment - 1) { return None }
                let (first, stride, record) = self.raw_record_offset(base, depth)?;
                Some((first & mask, stride.max(alignment), record.filter(|_| alignment <= stride)))
            }
            _ => None,
        }
    }

    /// Recover a record stride expressed as a multiply only when the index
    /// bound proves that the 32-bit multiply and field addition cannot wrap.
    /// Include the selected DWORD of a vector load after aligning its base.
    fn bounded_raw_record_offset(&self, value: V, component: u32, raster: &RasterBounds) -> Option<(u32, u32, u32)> {
        let constant = |value| self.int_value(value).map(|value| value as u32);
        let with_constant = |a, b| constant(a).map(|n| (b, n)).or_else(|| constant(b).map(|n| (a, n)));
        let bin = |value| match value {
            V::Inst(id) if self.types[self.insts[id as usize].ty.0 as usize] == TypeDef::Int(32) => {
                match self.insts[id as usize].op { Op::Bin(op, a, b) => Some((op, a, b)), _ => None }
            }
            _ => None,
        };
        let (op, a, b) = bin(value)?;
        let value = if op == Bin::And {
            let (base, mask) = with_constant(a, b)?;
            if mask != !3 { return None }
            base
        } else { value };
        let (op, a, b) = bin(value)?;
        let (record, first) = if op == Bin::Add { with_constant(a, b)? } else { (value, 0) };
        let (Bin::Mul, a, b) = bin(record)? else { return None };
        let (index, stride) = with_constant(a, b)?;
        let first = first.checked_add(component * 4)?;
        if first >= stride || !first.is_multiple_of(4) || !stride.is_multiple_of(4) { return None }
        let last = self.static_upper(index, &raster.upper, 12)?;
        last.checked_mul(stride)?.checked_add(first)?;
        Some((first, stride, last.checked_add(1)?))
    }

    /// Recover the uniform low bits of an aligned address with a varying
    /// record number. The power-of-two factor of a shift or multiply still
    /// divides the product after 32-bit wraparound.
    fn raw_record_residue(&self, value: V, depth: u8, available: u8) -> Option<(HeapIndex, u32)> {
        let depth = depth.checked_sub(1)?;
        let V::Inst(id) = value else { return None };
        let inst = &self.insts[id as usize];
        if self.types[inst.ty.0 as usize] != TypeDef::Int(32) { return None }
        let immediate = |value| self.int_value(value).map(|value| value as u32);
        match inst.op {
            Op::Bin(Bin::Shl, _, shift) if available != 0 =>
                Some((HeapIndex(vec![IndexOp::Constant(0)]), 1u32.checked_shl(immediate(shift)?)?)),
            Op::Bin(Bin::Mul, a, b) if available != 0 => {
                let stride = 1u32.checked_shl(immediate(a).or_else(|| immediate(b))?.trailing_zeros())?;
                Some((HeapIndex(vec![IndexOp::Constant(0)]), stride))
            }
            Op::Bin(Bin::Add, a, b) => [(a, b), (b, a)].into_iter().find_map(|(records, base)| {
                let (mut origin, stride) = self.raw_record_residue(records, depth, available)?;
                let used = u8::try_from(origin.0.len()).ok()?.checked_add(1)?;
                let mut uniform = HeapIndex(Vec::new());
                self.push_index(base, &mut uniform.0, 0, &mut available.checked_sub(used)?, true, None)?;
                if uniform.dependency() > IndexDependency::GpuUniform { return None }
                origin.0.extend(uniform.0);
                origin.0.push(IndexOp::Add);
                Some((origin, stride))
            }),
            Op::Bin(Bin::And, a, b) => {
                let (base, mask) = immediate(a).map(|mask| (b, mask))
                    .or_else(|| immediate(b).map(|mask| (a, mask)))?;
                let alignment = 1u32.checked_shl(mask.trailing_zeros())?;
                if mask != !(alignment - 1) { return None }
                let (mut origin, stride) = self.raw_record_residue(base, depth, available.checked_sub(2)?)?;
                origin.0.extend([IndexOp::Constant(mask), IndexOp::And]);
                Some((origin, stride.max(alignment)))
            }
            _ => None,
        }
    }

    fn raw_record_guards(&self, descriptor: V, record: V, stride: u32, ctx: IndexContext<'_>)
        -> Vec<crate::emit::bindless::RecordWordGuard>
    {
        let Some(block) = ctx.use_block else { return Vec::new() };
        self.dominating_conditions(block, ctx.bounds).filter_map(|(test, taken)| {
            let V::Inst(cmp) = test else { return None };
            let Op::Cmp(op @ (pred::EQ | pred::NE), lhs, rhs) = self.insts[cmp as usize].op else { return None };
            let (field, value) = self.int_value(lhs).map(|value| (rhs, value as u32))
                .or_else(|| self.int_value(rhs).map(|value| (lhs, value as u32)))?;
            let V::Inst(field_id) = field else { return None };
            let (field, shift) = match self.insts[field_id as usize].op {
                Op::Bin(Bin::LShr, word, shift) => (word, u32::try_from(self.int_value(shift)?).ok().filter(|&shift| shift < 32)?),
                _ => (field, 0),
            };
            let (slot, address, _, component) = self.bindless_raw_dword(field, true)?;
            let (offset, field_stride, base) = self.raw_record_offset(address, 8)?;
            (slot == descriptor && component == 0 && base == Some(record) && field_stride == stride
                && offset.is_multiple_of(4) && offset.checked_add(4)? <= stride)
                .then_some(crate::emit::bindless::RecordWordGuard { offset, shift, value, equal: (op == pred::EQ) == taken })
        }).collect()
    }

    /// A varying unsigned minimum can use its uniform arm as an inclusive
    /// address bound, even when the other arm cannot be enumerated.
    fn uniform_minimum_bound(&self, select: &Op, bounds: &IndexBounds<'_>) -> Option<HeapIndex> {
        let Op::Select(V::Inst(test), yes, no) = *select else { return None };
        let Op::Cmp(op, a, b) = self.insts[test as usize].op else { return None };
        match op {
            pred::IULT | pred::IULE if (yes, no) == (a, b) => (),
            pred::IUGT | pred::IUGE if (yes, no) == (b, a) => (),
            _ => return None,
        }
        let mut bound = self.uniform_guard_operand(a, bounds).or_else(|| self.uniform_guard_operand(b, bounds))?;
        // The largest possible input still exceeds the enumeration budget.
        // Clamping before the addition prevents it wrapping to an empty range.
        bound.0.extend([IndexOp::Constant(u32::MAX - 1), IndexOp::UMin, IndexOp::Constant(1), IndexOp::Add, IndexOp::Below]);
        Some(bound)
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
        if allow_dynamic && context.is_none() && self.tags.get(&i) == Some(&Tag::PartitionedTextureIndex) {
            let source = self.wave_value(value, 1);
            if source != value {
                return self.push_index(source, out, depth + 1, remaining, allow_dynamic, context);
            }
        }
        if allow_dynamic && let Some(IndexContext { bounds, offset_block: Some(_), guard_loads: true, .. }) = context
            && let Some(bound) = self.uniform_minimum_bound(&inst.op, bounds)
        {
            *remaining = remaining.checked_sub(u8::try_from(bound.0.len()).ok()?)?;
            out.extend(bound.0);
            return Some(());
        }
        if allow_dynamic && let Some(ctx) = context.filter(|ctx| ctx.guard_loads) {
            let choice = match &inst.op {
                Op::Phi(incoming) => self.phi_choice(i, incoming, ctx.bounds),
                Op::Select(test, yes, no) => Some((*test, *yes, *no)),
                _ => None,
            };
            if let Some((test, yes, no)) = choice
                && ctx.offset_block.is_none()
                && let Some(use_block) = ctx.use_block
                && let Some((_, taken)) = self.dominating_conditions(use_block, ctx.bounds).find(|&(edge, _)| edge == test)
                && self.condition_runs_once(test, ctx.bounds)
            {
                return self.push_index(if taken { yes } else { no }, out, depth + 1, remaining, allow_dynamic, context);
            }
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
        if let Some(IndexContext { bounds, offset_block: Some(_), guard_loads: true, .. }) = context
            && let Op::Cast(Cast::FpToSi | Cast::FpToUi, input) = inst.op
            && let Some((_, field)) = self.raster_float_integer(input, bounds.raster, 8)
        {
            *remaining = remaining.checked_sub(u8::try_from(field.0.len()).ok()?)?;
            out.extend(field.0);
            return Some(());
        }
        let float = match inst.op {
            Op::Cast(Cast::FpToUi, source) if self.types[inst.ty.0 as usize] == TypeDef::Int(32) =>
                Some((IndexOp::FloatToUint, source, None)),
            Op::Cmp(pred::OEQ, a, b) if self.types[self.type_of(a).0 as usize] == TypeDef::Float =>
                Some((IndexOp::FloatEq, a, Some(b))),
            _ => None,
        };
        if allow_dynamic && let Some((op, first, second)) = float {
            let start = out.len();
            let mut budget = *remaining;
            let proved = [first].into_iter().chain(second)
                .all(|arg| self.push_selector_float(arg, out, depth + 1, &mut budget, context).is_some());
            if proved && HeapIndex(out[start..].to_vec()).dependency() <= IndexDependency::GpuUniform {
                out.push(op);
                *remaining = budget;
                return Some(());
            }
            out.truncate(start);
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
            let guard = if let Some((byte_offset, load, mut component)) = byte_offset {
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
                        let offset = self.sparse_guard_index(byte_offset, ctx.bounds, 12).filter(|offset|
                            offset.dependency() <= IndexDependency::GpuUniform || offset.has_offset_bound());
                        let offset = if let Some(offset) = offset { offset } else {
                            let (origin, stride, records, guards) = if component == 0
                                && let Some((first, stride, record)) = self.raw_record_offset(byte_offset, 8)
                            {
                                let guards = record.map_or_else(Vec::new, |base| self.raw_record_guards(descriptor, base, stride, ctx));
                                (HeapIndex(vec![IndexOp::Constant(first)]), stride, None, guards)
                            } else if let Some((first, stride, records)) = self.bounded_raw_record_offset(byte_offset, component, ctx.bounds.raster) {
                                component = 0;
                                (HeapIndex(vec![IndexOp::Constant(first)]), stride, Some(records), Vec::new())
                            } else {
                                let (mut origin, stride) = self.raw_record_residue(byte_offset, 8, remaining.checked_sub(1)?)?;
                                if component != 0 {
                                    origin.0.extend([IndexOp::Constant(4 * component), IndexOp::Add]);
                                    component = 0;
                                }
                                *remaining = remaining.checked_sub(u8::try_from(origin.0.len()).ok()?)?;
                                (origin, stride, None, Vec::new())
                            };
                            if stride < 4 { return None }
                            HeapIndex(vec![IndexOp::RawViewOffset { origin: Box::new(origin), stride, records, guards }])
                        };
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
            let bounded_offset = byte_offset.has_offset_bound();
            out.push(IndexOp::RawDword {
                descriptor: Box::new(descriptor), byte_offset: Box::new(byte_offset), constant: constant.is_some(), guard,
            });
            return if bounded_offset { self.constrain_selector_operand(value, context, out, remaining) } else { Some(()) };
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
            if let Some(ctx) = context.filter(|ctx| ctx.offset_block.is_none()) {
                let at_use: HashMap<_, _> = ctx.use_block.into_iter()
                    .flat_map(|block| self.dominating_conditions(block, ctx.bounds)).collect();
                let mut once = HashMap::new();
                let values = self.phi_values(value, |from| {
                    !self.dominating_conditions(from, ctx.bounds).any(|(test, taken)| {
                        at_use.get(&test).is_some_and(|&wanted| taken != wanted)
                            && *once.entry(test).or_insert_with(|| self.condition_runs_once(test, ctx.bounds))
                    })
                });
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
        if allow_dynamic && op == IndexOp::And && context.is_some_and(|ctx| ctx.offset_block.is_some())
            && let Some(count) = self.int_value(a).or_else(|| self.int_value(b)).map(|mask| mask as u32)
                .and_then(|mask| mask.checked_add(1)).filter(|count| count.is_power_of_two() && *count <= 512)
        {
            let operands = HeapIndex(out[start..].to_vec());
            if folded.is_none() || operands.dependency() > IndexDependency::GpuUniform && !operands.has_offset_bound() {
                // The field bounds the record number even if the earlier
                // value cannot be proven. Keep any guard on the masked result.
                out.truncate(start);
                *remaining = available;
                out.push(IndexOp::RasterField(count));
                return self.constrain_selector_operand(value, context, out, remaining);
            }
        }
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
    shader.m.terminate(entry, Term::Ret);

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
    let blocks = shader.m.blocks.len();
    shader.prepare_sparse_textures();
    assert_eq!(shader.m.blocks.len(), blocks);
    let reports = shader.m.call_args("dx.op.atomicBinOp.i32").collect::<Vec<_>>();
    assert_eq!(reports.len(), 2);
    for args in reports {
        assert_eq!(shader.m.int_value(args[2]), Some(7));
        let V::Inst(candidate) = args[6] else { panic!("expected a selected status word") };
        let Op::Select(_, _, neutral) = shader.m.insts[candidate as usize].op else {
            panic!("expected a neutral value for resolved lookups");
        };
        assert_eq!(shader.m.int_value(neutral), Some(0));
    }
    let reads = shader.m.bindless_reads_with_bounds(true).expect("sparse reads");
    assert_eq!(reads.len(), 3);
    let texture = |dimension| reads.iter().find(|read| read.kind == HeapReadKind::Texture { dimension }).expect("sparse texture read");
    let (guarded, joined) = (texture(2), texture(7));
    let selector = |byte_offset| RawSelectorInput { descriptor_index: 7, byte_offset, constant: true };
    assert_eq!(guarded.pending_selectors(&[], true, |_| None), Some(vec![selector(32), selector(36)]));
    assert_eq!(guarded.pending_selectors(&[], true, |input| (input.byte_offset < 40).then_some(2)), Some(Vec::new()));
    assert_eq!(guarded.pending_selectors(&[], true, |input|
        (input.byte_offset < 40).then_some(input.byte_offset)), Some(vec![selector(40)]));
    assert_eq!(joined.pending_selectors(&[], true, |_| None), Some(vec![selector(40)]));
}

#[cfg(test)]
#[test]
fn sparse_selector_offsets_use_both_ordered_coordinate_guards() {
    use super::Term;
    use crate::emit::shader::Shader;

    let mut shader = Shader::new(false);
    let entry = shader.entry;
    let check_upper = shader.m.new_block();
    let load = shader.m.new_block();
    let exit = shader.m.new_block();
    let zero = shader.m.f32(0);
    let two = shader.m.f32(2.0f32.to_bits());
    let failed = shader.m.bool(true);
    let x = shader.m.undef(shader.t.f32);
    let y = shader.m.bin(entry, Bin::Add, x, two);
    let x_lo = shader.m.cmp(entry, pred::OLE, zero, x);
    let y_lo_failed = shader.m.cmp(entry, pred::UGT, zero, y);
    let lower_failed = shader.m.select(entry, x_lo, y_lo_failed, failed);
    shader.m.terminate(entry, Term::CondBr(lower_failed, exit, check_upper));
    let x_hi = shader.m.cmp(check_upper, pred::OGT, two, x);
    let y_hi_failed = shader.m.cmp(check_upper, pred::ULE, two, y);
    let upper_failed = shader.m.select(check_upper, x_hi, y_hi_failed, failed);
    shader.m.terminate(check_upper, Term::CondBr(upper_failed, exit, load));
    let x = shader.m.cast(load, Cast::FpToUi, x, shader.t.i32);
    let y = shader.m.cast(load, Cast::FpToUi, y, shader.t.i32);
    shader.m.terminate(load, Term::Br(exit));
    shader.m.terminate(exit, Term::Ret);
    let bounds = IndexBounds { tree: shader.m.dominator_tree(), blocks: Vec::new(), raster: &Default::default() };
    assert_eq!(shader.m.guarded_float_to_uint(x, load, &bounds), Some(1));
    assert_eq!(shader.m.guarded_float_to_uint(y, load, &bounds), Some(1));
    assert_eq!(shader.m.guarded_float_to_uint(x, check_upper, &bounds), None);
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
    let start = shader.m.extract(entry, words, 3);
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
    m.set_phi(guest_counter, vec![(start, entry), (guest_next, back)]);
    m.set_phi(cursor, vec![(base, entry), (next_cursor, back)]);
    m.terminate(exit, Term::Ret);

    let mut blocks = vec![0; m.insts.len()];
    for (block, instructions) in m.blocks.iter().enumerate() {
        for &id in instructions.phis.iter().chain(&instructions.body) { blocks[id as usize] = block; }
    }
    let bounds = IndexBounds { tree: m.dominator_tree(), blocks, raster: &RasterBounds::default() };
    let addresses = m.affine_loop_offset(cursor, &bounds).expect("bounded affine addresses");
    assert!(addresses.has_offset_bound());
    let candidates = |end, start| {
        let data = [end, 36, 12, start];
        addresses.bounded_candidates_with(&[], 128, |input| data.get(input.byte_offset as usize / 4).copied())
    };
    assert_eq!(candidates(3, 0), Some(vec![36, 48, 60]));
    assert_eq!(candidates(5, 2), Some(vec![36, 48, 60]));
    assert_eq!(candidates(1, u32::MAX), Some(vec![36, 48]));
    let capped = (0..128).map(|iteration| 36 + 12 * iteration).collect::<Vec<_>>();
    assert_eq!(candidates(2, 2), Some(capped.clone()));
    assert_eq!(candidates(2, 3), Some(capped));
}

#[cfg(test)]
#[test]
fn sparse_candidates_follow_a_signed_loop_exit_and_their_own_branch() {
    use super::Attr;
    use crate::emit::{bindless::RawSelectorInput, shader::Shader};

    let mut shader = Shader::new(true);
    let entry = shader.entry;
    let (head, use_selector, back, exit) = (
        shader.m.new_block(), shader.m.new_block(), shader.m.new_block(), shader.m.new_block(),
    );
    let zero = shader.m.i32(0);
    let one = shader.m.i32(1);
    let four = shader.m.i32(4);
    let cap = shader.m.i32(128);
    let slot = shader.m.i32(7);
    let cbv = shader.heap_handle_at(entry, slot, false, false, (13, 144), true);
    let words = shader.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, shader.t.cbuf_ret, 59, &[cbv, zero]);
    let count = shader.m.extract(entry, words, 0);
    let data_slot = shader.m.i32(8);
    let raw = shader.heap_handle_at(entry, data_slot, false, false, (11, 0), true);
    shader.m.terminate(entry, Term::Br(head));
    let watchdog = shader.m.phi(head, shader.t.i32);
    let iteration = shader.m.phi(head, shader.t.i32);
    let address = shader.m.bin(head, Bin::Mul, iteration, four);
    let mask = shader.m.i8(1);
    let undef = shader.m.undef(shader.t.i32);
    let word = shader.op(head, "rawBufferLoad.f32", Attr::ReadOnly, shader.t.res_ret, 139,
        &[raw, address, undef, mask, four]);
    let word = shader.m.extract(head, word, 0);
    let selector = shader.m.cast(head, Cast::Bitcast, word, shader.t.i32);
    let absent = shader.m.cmp(head, pred::EQ, selector, zero);
    shader.m.terminate(head, Term::CondBr(absent, back, use_selector));
    let shift = shader.m.i32(5);
    let byte_index = shader.m.bin(use_selector, Bin::Shl, selector, shift);
    let index = shader.m.bin(use_selector, Bin::LShr, byte_index, shift);
    shader.m.terminate(use_selector, Term::Br(back));
    let next = shader.m.bin(back, Bin::Add, iteration, one);
    let next_watchdog = shader.m.bin(back, Bin::Add, watchdog, one);
    let guest_exit = shader.m.cmp(back, pred::SGE, next, count);
    let watchdog_exit = shader.m.cmp(back, pred::IUGE, next_watchdog, cap);
    let stop = shader.m.bin(back, Bin::Or, guest_exit, watchdog_exit);
    shader.m.terminate(back, Term::CondBr(stop, exit, head));
    shader.m.set_phi(iteration, vec![(zero, entry), (next, back)]);
    shader.m.set_phi(watchdog, vec![(zero, entry), (next_watchdog, back)]);
    shader.m.terminate(exit, Term::Ret);

    let m = &shader.m;
    let mut blocks = vec![0; m.insts.len()];
    for (block, instructions) in m.blocks.iter().enumerate() {
        for &id in instructions.phis.iter().chain(&instructions.body) { blocks[id as usize] = block; }
    }
    let bounds = IndexBounds { tree: m.dominator_tree(), blocks, raster: &RasterBounds::default() };
    let index = m.linked_selector_index(index, &bounds, Some(use_selector)).expect("guarded loop selector");
    let candidates = |count, records: &[u32]| {
        index.bounded_candidates_with(&[], 64, |word: RawSelectorInput| match word.descriptor_index {
            7 if word.byte_offset == 0 => Some(count),
            8 => records.get(word.byte_offset as usize / 4).copied(),
            _ => None,
        })
    };
    assert_eq!(candidates(3, &[0, 7, 0]), Some(vec![7]));
    assert_eq!(candidates(1, &[0]), Some(vec![]));
    assert_eq!(candidates(u32::MAX, &[9]), Some(vec![9]));
    // Test the branch before shifting. A nonzero selector can wrap to index zero.
    assert_eq!(candidates(2, &[0, 1 << 27]), Some(vec![0]));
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
fn flat_float_material_addresses_follow_the_producer_words() {
    use super::Attr;
    use crate::emit::{bindless::RawSelectorInput, shader::Shader};

    let mut producer = Shader::new(false);
    let block = producer.entry;
    let lane = producer.op(block, "flattenedThreadIdInGroup.i32", Attr::ReadNone, producer.t.i32, 96, &[]);
    let mask = producer.m.i32(7);
    let record = producer.m.bin(block, Bin::And, lane, mask);
    let four = producer.m.i32(4);
    let twelve = producer.m.i32(12);
    let stride = producer.m.bin(block, Bin::Shl, record, four);
    let at = producer.m.bin(block, Bin::Add, stride, twelve);
    let slot = producer.m.i32(7);
    let view = producer.heap_handle_at(block, slot, false, false, (11, 0), true);
    let mask = producer.m.i8(1);
    let undef = producer.m.undef(producer.t.i32);
    let raw = producer.op(block, "rawBufferLoad.f32", Attr::ReadOnly, producer.t.res_ret, 139,
        &[view, at, undef, mask, four]);
    let bits = producer.m.extract(block, raw, 0);
    let bits = producer.m.cast(block, Cast::Bitcast, bits, producer.t.i32);
    let width = producer.m.i32(16);
    let material = producer.m.bin(block, Bin::LShr, bits, width);
    let float = producer.m.cast(block, Cast::UiToFp, material, producer.t.f32);
    let mut field = Vec::new();
    let last = producer.m.project_float_uint(float, &mut field, &mut 128).expect("exact flat float encoding");
    assert_eq!(last, 65535);
    let raster = RasterBounds { float_uint: HashMap::from([((3, 0), (last, Some(HeapIndex(field))))]), ..Default::default() };

    let mut pixel = Shader::new(true);
    let block = pixel.entry;
    let row = pixel.m.i32(0);
    let sig = pixel.m.i32(3);
    let col = pixel.m.i8(0);
    let undef = pixel.m.undef(pixel.t.i32);
    let flat = pixel.op(block, "loadInput.f32", Attr::ReadOnly, pixel.t.f32, 4, &[sig, row, col, undef]);
    let five = pixel.m.f32(5.0f32.to_bits());
    let product = pixel.m.bin(block, Bin::Mul, flat, five);
    let zero = pixel.m.f32(0);
    let is_zero = pixel.m.cmp(block, pred::OEQ, flat, zero);
    let product = pixel.m.select(block, is_zero, zero, product);
    let (last, index) = pixel.m.raster_float_integer(product, &raster, 8).expect("exact integer multiplication");
    assert_eq!(last, 327675);
    let words: Vec<_> = (0..8).map(|record| RawSelectorInput {
        descriptor_index: 7, byte_offset: record * 16 + 12, constant: false,
    }).collect();
    assert_eq!(index.ready_raw_inputs(&[], |_| None), words);
    assert_eq!(index.bounded_candidates_with(&[], 64, |word| Some(match word.byte_offset {
        12 => 4 << 16 | 19,
        44 => 16 << 16 | 1,
        _ => 0,
    })), Some(vec![0, 20, 80]));
    assert!(pixel.m.raster_float_integer(product, &RasterBounds::default(), 8).is_none());
    let fraction = pixel.m.f32(0.5f32.to_bits());
    let fractional = pixel.m.bin(block, Bin::Mul, flat, fraction);
    assert!(pixel.m.raster_float_integer(fractional, &raster, 8).is_none());
}

#[cfg(test)]
#[test]
fn varying_material_reads_only_congruent_dwords_of_the_bound_raw_view() {
    use super::Attr;
    use crate::emit::{bindless::RawSelectorInput, shader::Shader};

    let mut shader = Shader::new(false);
    let block = shader.entry;
    let lane = shader.op(block, "flattenedThreadIdInGroup.i32", Attr::ReadNone, shader.t.i32, 96, &[]);
    let shift = shader.m.i32(7);
    let stride = shader.m.bin(block, Bin::Shl, lane, shift);
    let add = shader.m.i32(123);
    let at = shader.m.bin(block, Bin::Add, stride, add);
    let alignment = shader.m.i32(!3);
    let at = shader.m.bin(block, Bin::And, at, alignment);
    let slot = shader.m.i32(7);
    let view = shader.heap_handle_at(block, slot, false, false, (11, 0), true);
    let mask = shader.m.i8(1);
    let undef = shader.m.undef(shader.t.i32);
    let four = shader.m.i32(4);
    let loaded = shader.op(block, "rawBufferLoad.f32", Attr::ReadOnly, shader.t.res_ret, 139,
        &[view, at, undef, mask, four]);
    let bits = shader.m.extract(block, loaded, 0);
    let bits = shader.m.cast(block, Cast::Bitcast, bits, shader.t.i32);
    let blocks = vec![block; shader.m.insts.len()];
    let bounds = IndexBounds { tree: shader.m.dominator_tree(), blocks, raster: &RasterBounds::default() };
    let index = shader.m.linked_selector_index(bits, &bounds, None).expect("material selector");
    let queries = index.ready_raw_inputs(&[], |_| None);
    assert_eq!(queries.len(), 1);
    assert!(queries[0].queries_raw_view_bytes());
    let input = |byte_offset| RawSelectorInput { descriptor_index: 7, byte_offset, constant: false };
    let extent = |query| (query == queries[0]).then_some(364);
    assert_eq!(index.ready_raw_inputs(&[], extent), [input(120), input(248), input(376)]);
    assert_eq!(index.bounded_candidates_with(&[], 64, |request| extent(request).or(match request.byte_offset {
        120 => Some(43),
        248 => Some(71),
        376 => Some(0),
        _ => None,
    })), Some(vec![0, 43, 71]));
    assert_eq!(index.bounded_candidates_with(&[], 64, |_| None), None);
}

#[cfg(test)]
#[test]
fn a_material_type_guard_filters_its_own_record_only() {
    use super::{Attr, Term};
    use crate::emit::{bindless::RawSelectorInput, shader::Shader};

    let mut shader = Shader::new(false);
    let entry = shader.entry;
    let cube = shader.m.new_block();
    let other = shader.m.new_block();
    let lane = shader.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, shader.t.i32, 96, &[]);
    let shift = shader.m.i32(7);
    let base = shader.m.bin(entry, Bin::Shl, lane, shift);
    let slot = shader.m.i32(7);
    let view = shader.heap_handle_at(entry, slot, false, false, (11, 0), true);
    let mask = shader.m.i8(1);
    let undef = shader.m.undef(shader.t.i32);
    let four = shader.m.i32(4);
    let load = |shader: &mut Shader, block, offset| {
        let offset = shader.m.i32(offset);
        let offset = shader.m.bin(block, Bin::Add, base, offset);
        let word = shader.op(block, "rawBufferLoad.f32", Attr::ReadOnly, shader.t.res_ret, 139, &[view, offset, undef, mask, four]);
        let word = shader.m.extract(block, word, 0);
        shader.m.cast(block, Cast::Bitcast, word, shader.t.i32)
    };
    let flag = load(&mut shader, entry, 24);
    let shift = shader.m.i32(30);
    let flag = shader.m.bin(entry, Bin::LShr, flag, shift);
    let one = shader.m.i32(1);
    let flat = shader.m.cmp(entry, pred::EQ, flag, one);
    shader.m.terminate(entry, Term::CondBr(flat, other, cube));
    let selected = load(&mut shader, cube, 48);
    let next_record = load(&mut shader, cube, 128 + 48);
    shader.m.terminate(cube, Term::Ret);
    shader.m.terminate(other, Term::Ret);
    let mut blocks = vec![entry; shader.m.insts.len()];
    for &instruction in &shader.m.blocks[cube].body { blocks[instruction as usize] = cube; }
    let bounds = IndexBounds { tree: shader.m.dominator_tree(), blocks, raster: &RasterBounds::default() };
    let index = shader.m.linked_selector_index(selected, &bounds, Some(cube)).expect("guarded material selector");
    let queries = index.ready_raw_inputs(&[], |_| None);
    assert_eq!(queries.len(), 1);
    assert!(queries[0].queries_raw_view_bytes());
    let extent = |query| (query == queries[0]).then_some(300);
    let input = |byte_offset| RawSelectorInput { descriptor_index: 7, byte_offset, constant: false };
    assert_eq!(index.ready_raw_inputs(&[], extent), [input(24), input(152)]);
    let labels = |request: RawSelectorInput| extent(request).or(match request.byte_offset {
        24 => Some(1 << 30), 152 => Some(2 << 30), _ => None,
    });
    assert_eq!(index.ready_raw_inputs(&[], labels), [input(176), input(304)]);
    assert_eq!(index.bounded_candidates_with(&[], 64, |request| labels(request).or(match request.byte_offset {
        176 => Some(22), 304 => Some(0), _ => None,
    })), Some(vec![0, 22]));
    let next_record = shader.m.linked_selector_index(next_record, &bounds, Some(cube)).expect("adjacent material selector");
    assert_eq!(next_record.ready_raw_inputs(&[], extent), [input(48), input(176), input(304)]);
}

#[cfg(test)]
#[test]
fn a_bounded_record_stride_preserves_the_field_offsets() {
    use super::{Attr, Term};
    use crate::emit::{bindless::RawSelectorInput, shader::Shader};

    let mut shader = Shader::new(false);
    let block = shader.entry;
    let slot = shader.m.i32(7);
    let view = shader.heap_handle_at(block, slot, false, false, (11, 0), true);
    let lane = shader.op(block, "flattenedThreadIdInGroup.i32", Attr::ReadNone, shader.t.i32, 96, &[]);
    let last = shader.m.i32(1023);
    let stride = shader.m.i32(84);
    let field = shader.m.i32(52);
    let aligned = shader.m.i32(!3u32);
    let index = shader.m.bin(block, Bin::And, lane, last);
    let record = shader.m.bin(block, Bin::Mul, index, stride);
    let offset = shader.m.bin(block, Bin::Add, record, field);
    let offset = shader.m.bin(block, Bin::And, offset, aligned);
    let unknown = shader.m.bin(block, Bin::Mul, lane, stride);
    let mask = shader.m.i8(1);
    let undef = shader.m.undef(shader.t.i32);
    let four = shader.m.i32(4);
    let vector_mask = shader.m.i8(15);
    let vector = shader.op(block, "rawBufferLoad.f32", Attr::ReadOnly, shader.t.res_ret, 139,
        &[view, offset, undef, vector_mask, four]);
    let word = shader.m.extract(block, vector, 0);
    let word = shader.m.cast(block, Cast::Bitcast, word, shader.t.i32);
    let second = shader.m.extract(block, vector, 1);
    let second = shader.m.cast(block, Cast::Bitcast, second, shader.t.i32);
    let wrapping_stride = shader.m.i32(152);
    let wrapping_field = shader.m.i32(36);
    let wrapping = shader.m.bin(block, Bin::Mul, lane, wrapping_stride);
    let wrapping = shader.m.bin(block, Bin::Add, wrapping, wrapping_field);
    let wrapping = shader.m.bin(block, Bin::And, wrapping, aligned);
    let two_words = shader.op(block, "rawBufferLoad.f32", Attr::ReadOnly, shader.t.res_ret, 139,
        &[view, wrapping, undef, vector_mask, four]);
    let wrapped = [0, 1].map(|component| {
        let word = shader.m.extract(block, two_words, component);
        shader.m.cast(block, Cast::Bitcast, word, shader.t.i32)
    });
    let next_slot = shader.m.i32(11);
    let next_view = shader.heap_handle_at(block, next_slot, false, false, (11, 0), true);
    let next_record = shader.m.bin(block, Bin::Mul, word, stride);
    let next_offset = shader.m.bin(block, Bin::Add, next_record, field);
    let next_word = shader.op(block, "rawBufferLoad.f32", Attr::ReadOnly, shader.t.res_ret, 139,
        &[next_view, next_offset, undef, mask, four]);
    let next_word = shader.m.extract(block, next_word, 0);
    let next_word = shader.m.cast(block, Cast::Bitcast, next_word, shader.t.i32);
    shader.m.terminate(block, Term::Ret);
    let raster = RasterBounds::default();
    let bounds = IndexBounds { tree: shader.m.dominator_tree(), blocks: vec![block; shader.m.insts.len()], raster: &raster };
    assert!(shader.m.bounded_raw_record_offset(unknown, 0, &raster).is_none());
    let index = shader.m.linked_selector_index(word, &bounds, Some(block)).expect("finite record selector");
    let query = RawSelectorInput { descriptor_index: 7, byte_offset: u32::MAX, constant: false };
    assert_eq!(index.ready_raw_inputs(&[], |_| None), [query]);
    let offsets = |bytes| index.ready_raw_inputs(&[], |input| (input == query).then_some(bytes))
        .into_iter().map(|input| input.byte_offset).collect::<Vec<_>>();
    assert_eq!(offsets(256), [52, 136, 220, 304]);
    assert_eq!(offsets(100_000), (0..1024).map(|i| 52 + i * 84).collect::<Vec<_>>());

    let second = shader.m.linked_selector_index(second, &bounds, Some(block)).expect("second DWORD of a finite record");
    assert_eq!(second.ready_raw_inputs(&[], |_| None), [query]);
    let offsets = |bytes| second.ready_raw_inputs(&[], |input| (input == query).then_some(bytes))
        .into_iter().map(|input| input.byte_offset).collect::<Vec<_>>();
    assert_eq!(offsets(224), [56, 140, 224]); // The last vector starts inside the view.
    assert_eq!(offsets(100_000), (0..1024).map(|i| 56 + i * 84).collect::<Vec<_>>());

    let wrapped_offsets = wrapped.map(|word| {
        let index = shader.m.linked_selector_index(word, &bounds, Some(block)).expect("wrapping record selector");
        index.ready_raw_inputs(&[], |input| (input == query).then_some(20))
            .into_iter().map(|input| input.byte_offset).collect::<Vec<_>>()
    });
    assert_eq!(wrapped_offsets, [vec![4, 12, 20], vec![0, 8, 16, 24]]);

    let nested = shader.m.linked_selector_index(next_word, &bounds, Some(block)).expect("nested record selector");
    let next = nested.ready_raw_inputs(&[], |input| {
        if input == query { return Some(100_000) }
        if input.descriptor_index != 7 { return None }
        if input.byte_offset == 52 { return Some(u32::MAX) }
        Some((input.byte_offset - 52) / 84)
    });
    assert!(next.iter().all(|input| input.descriptor_index == 11));
    assert_eq!(next.iter().map(|input| input.byte_offset).collect::<Vec<_>>(),
        (1..1024).map(|i| 52 + i * 84).chain([0xffff_ffe0]).collect::<Vec<_>>());
}

#[cfg(test)]
#[test]
fn a_repeated_branch_filters_phi_arms_only_for_one_evaluation() {
    use crate::emit::shader::Shader;

    for cyclic in [false, true] {
        let mut shader = Shader::new(true);
        let entry = shader.entry;
        let [gate, chosen, other, join, sample, end] = std::array::from_fn(|_| shader.m.new_block());
        shader.m.terminate(entry, Term::Br(gate));
        let test = shader.op(gate, "isHelperLane.i1", Attr::ReadOnly, shader.t.i1, 221, &[]);
        shader.m.terminate(gate, Term::CondBr(test, chosen, other));
        shader.m.terminate(chosen, Term::Br(join));
        shader.m.terminate(other, Term::Br(join));
        let selected = shader.m.i32(7);
        let inactive = shader.m.i32(9);
        let merged = shader.m.phi(join, shader.t.i32);
        shader.m.set_phi(merged, vec![(selected, chosen), (inactive, other)]);
        shader.m.terminate(join, Term::CondBr(test, sample, end));
        shader.m.terminate(sample, if cyclic { Term::Br(gate) } else { Term::Ret });
        shader.m.terminate(end, Term::Ret);

        let mut blocks = vec![entry; shader.m.insts.len()];
        for (block, instructions) in shader.m.blocks.iter().enumerate() {
            for &id in instructions.phis.iter().chain(&instructions.body) { blocks[id as usize] = block; }
        }
        let bounds = IndexBounds { tree: shader.m.dominator_tree(), blocks, raster: &RasterBounds::default() };
        let proof = shader.m.linked_selector_index(merged, &bounds, Some(sample)).expect("reachable Phi operands");
        assert_eq!(proof.bounded_candidates_with(&[], 64, |_| None), Some(if cyclic { vec![7, 9] } else { vec![7] }));
    }
}

#[cfg(test)]
#[test]
fn varying_records_preserve_the_uniform_byte_offset_through_address_wrap() {
    use super::{Attr, Term};
    use crate::emit::{bindless::RawSelectorInput, shader::Shader};

    let mut shader = Shader::new(false);
    let block = shader.entry;
    let raw = shader.m.i32(7);
    let cbv = shader.m.i32(8);
    let view = shader.heap_handle_at(block, raw, false, false, (11, 0), true);
    let constants = shader.heap_handle_at(block, cbv, false, false, (13, 65_536), true);
    let one = shader.m.i32(1);
    let base = shader.op(block, "cbufferLoadLegacy.i32", Attr::ReadOnly, shader.t.cbuf_ret, 59, &[constants, one]);
    let base = shader.m.extract(block, base, 3);
    let lane = shader.op(block, "flattenedThreadIdInGroup.i32", Attr::ReadNone, shader.t.i32, 96, &[]);
    let four = shader.m.i32(4);
    let record = shader.m.bin(block, Bin::Shl, lane, four);
    let member = shader.m.i32(1936);
    let offset = shader.m.bin(block, Bin::Add, record, base);
    let offset = shader.m.bin(block, Bin::Add, offset, member);
    let aligned = shader.m.i32(u32::MAX - 3);
    let offset = shader.m.bin(block, Bin::And, offset, aligned);
    let mask = shader.m.i8(1);
    let undef = shader.m.undef(shader.t.i32);
    let word = shader.op(block, "rawBufferLoad.f32", Attr::ReadOnly, shader.t.res_ret, 139,
        &[view, offset, undef, mask, four]);
    let word = shader.m.extract(block, word, 0);
    let word = shader.m.cast(block, Cast::Bitcast, word, shader.t.i32);
    shader.m.terminate(block, Term::Ret);
    let bounds = IndexBounds {
        tree: shader.m.dominator_tree(), blocks: vec![block; shader.m.insts.len()], raster: &RasterBounds::default(),
    };
    let index = shader.m.linked_selector_index(word, &bounds, Some(block)).expect("strided selector");
    let constant = RawSelectorInput { descriptor_index: 8, byte_offset: 28, constant: true };
    assert_eq!(index.ready_raw_inputs(&[], |_| None), [constant]);
    let base = |input| (input == constant).then_some(u32::MAX - 1);
    let queries = index.ready_raw_inputs(&[], base);
    assert_eq!(queries.len(), 1);
    assert!(queries[0].queries_raw_view_bytes());
    let fetch = |input| base(input).or_else(|| (input == queries[0]).then_some(44));
    let words = index.ready_raw_inputs(&[], fetch);
    assert_eq!(words.iter().map(|word| word.byte_offset).collect::<Vec<_>>(), [12, 28, 44]);
    assert_eq!(index.bounded_candidates_with(&[], 3, |input| fetch(input).or(match input.byte_offset {
        12 => Some(501), 28 => Some(709), 44 => Some(0), _ => None,
    })), Some(vec![0, 501, 709]));

    let bytes = 307_200 * 16;
    let fetch = |input| base(input).or_else(|| (input == queries[0]).then_some(bytes));
    let words = index.ready_raw_inputs(&[], fetch);
    assert_eq!(words.len(), 307_201);
    assert_eq!(words[307_199].byte_offset, bytes - 4);
    assert_eq!(words[307_200].byte_offset, bytes + 12);
    let values = |input: RawSelectorInput| fetch(input).or_else(|| {
        (input.descriptor_index == 7 && input.byte_offset % 16 == 12).then_some(match input.byte_offset {
            at if at > bytes => 0,
            at if at == bytes - 4 => 709,
            _ => 501,
        })
    });
    assert_eq!(index.bounded_candidates_with(&[], 3, values), Some(vec![0, 501, 709]));
    assert_eq!(index.bounded_candidates_with(&[], 2, values), None);
}

#[cfg(test)]
#[test]
fn masked_record_number_bounds_a_non_power_of_two_selector_stride() {
    use super::{Attr, Term};
    use crate::emit::{bindless::RawSelectorInput, shader::Shader};

    let mut shader = Shader::new(false);
    let entry = shader.entry;
    let read = shader.m.new_block();
    let skip = shader.m.new_block();
    let lane = shader.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, shader.t.i32, 96, &[]);
    let field = shader.m.i32(511);
    let record = shader.m.bin(entry, Bin::And, lane, field);
    let present = shader.m.cmp(entry, pred::NE, record, field);
    shader.m.terminate(entry, Term::CondBr(present, read, skip));
    let stride = shader.m.i32(136);
    let base = shader.m.bin(read, Bin::Mul, record, stride);
    let four = shader.m.i32(4);
    let offset = shader.m.bin(read, Bin::Add, base, four);
    let slot = shader.m.i32(7);
    let view = shader.heap_handle_at(read, slot, false, false, (11, 0), true);
    let mask = shader.m.i8(1);
    let undef = shader.m.undef(shader.t.i32);
    let word = shader.op(read, "rawBufferLoad.f32", Attr::ReadOnly, shader.t.res_ret, 139,
        &[view, offset, undef, mask, four]);
    let word = shader.m.extract(read, word, 0);
    let word = shader.m.cast(read, Cast::Bitcast, word, shader.t.i32);
    shader.m.terminate(read, Term::Ret);
    shader.m.terminate(skip, Term::Ret);
    let mut blocks = vec![entry; shader.m.insts.len()];
    for &instruction in &shader.m.blocks[read].body {
        blocks[instruction as usize] = read;
    }
    let bounds = IndexBounds { tree: shader.m.dominator_tree(), blocks, raster: &RasterBounds::default() };
    let index = shader.m.linked_selector_index(word, &bounds, Some(read)).expect("masked record selector");

    let inputs: Vec<_> = (0..511).map(|record| RawSelectorInput {
        descriptor_index: 7, byte_offset: record * 136 + 4, constant: false,
    }).collect();
    assert_eq!(index.ready_raw_inputs(&[], |_| None), inputs);
    let fetch = |input: RawSelectorInput| (input.descriptor_index == 7 && input.byte_offset % 136 == 4)
        .then_some(1 + input.byte_offset / 136 % 5);
    assert_eq!(index.bounded_candidates_with(&[], 512, fetch), Some(vec![1, 2, 3, 4, 5]));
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
fn raw_material_table_keeps_its_uniform_inclusive_bound() {
    use super::Attr;
    use crate::emit::{bindless::RawSelectorInput, shader::Shader};

    let mut shader = Shader::new(true);
    let block = shader.entry;
    let slot = shader.m.i32(7);
    let raw = shader.heap_handle_at(block, slot, false, false, (11, 0), true);
    let undef = shader.m.undef(shader.t.i32);
    let mask = shader.m.i8(1);
    let four = shader.m.i32(4);
    let load = |shader: &mut Shader, offset| {
        let words = shader.op(block, "rawBufferLoad.f32", Attr::ReadOnly, shader.t.res_ret, 139, &[raw, offset, undef, mask, four]);
        let word = shader.m.extract(block, words, 0);
        shader.m.cast(block, Cast::Bitcast, word, shader.t.i32)
    };
    let count_offset = shader.m.i32(360);
    let count = load(&mut shader, count_offset);
    let lane = shader.op(block, "flattenedThreadIdInGroup.i32", Attr::ReadNone, shader.t.i32, 96, &[]);
    let less = shader.m.cmp(block, pred::IULT, count, lane);
    let clamped = shader.m.select(block, less, count, lane);
    let first = shader.m.i32(64);
    let shift = shader.m.i32(2);
    let bytes = shader.m.bin(block, Bin::Shl, clamped, shift);
    let offset = shader.m.bin(block, Bin::Add, first, bytes);
    let value = load(&mut shader, offset);
    let bounds = IndexBounds { tree: shader.m.dominator_tree(), blocks: vec![block; shader.m.insts.len()], raster: &RasterBounds::default() };
    let index = shader.m.linked_selector_index(value, &bounds, Some(block)).expect("bounded table read");
    let limit_word = RawSelectorInput { descriptor_index: 7, byte_offset: 360, constant: false };
    let metadata = |count, input| (input == limit_word).then_some(count);
    assert_eq!(index.ready_raw_inputs(&[], |_| None), [limit_word]);
    assert_eq!(index.ready_raw_inputs(&[], |input| metadata(15, input)),
        (64..128).step_by(4).map(|byte_offset| RawSelectorInput { descriptor_index: 7, byte_offset, constant: false }).collect::<Vec<_>>());
    let read = |count| index.bounded_candidates_with(&[], 64, |request| {
        metadata(count, request).or_else(||
            (request.descriptor_index == 7 && (64..128).contains(&request.byte_offset)).then_some(9000 + request.byte_offset / 4))
    });
    assert_eq!(read(15), Some((9016..9032).collect()));
    assert_eq!(read(0), Some(vec![9016]));
    assert_eq!(read(u32::MAX), None);
}

#[cfg(test)]
#[test]
fn linked_texture_proof_keeps_each_material_arm() {
    use super::Attr;
    use crate::emit::{bindless::RawSelectorInput, shader::Shader};

    let mut shader = Shader::new(true);
    let block = shader.entry;
    let cbv_slot = shader.m.i32(7);
    let cbv = shader.heap_handle_at(block, cbv_slot, false, false, (13, 64), true);
    let row = shader.m.i32(1);
    let values = shader.op(block, "cbufferLoadLegacy.i32", Attr::ReadOnly, shader.t.cbuf_ret, 59, &[cbv, row]);
    let base = shader.m.extract(block, values, 3);
    let increment = shader.m.i32(32);
    let raw_index = shader.m.bin(block, Bin::Add, base, increment);
    let shift = shader.m.i32(5);
    let raw_index = shader.m.bin(block, Bin::LShr, raw_index, shift);
    let buffer = shader.heap_handle_at(block, raw_index, false, false, (11, 0), true);
    let lane = shader.op(block, "flattenedThreadIdInGroup.i32", Attr::ReadNone, shader.t.i32, 96, &[]);
    let undef = shader.m.undef(shader.t.i32);
    let mask = shader.m.i8(1);
    let four = shader.m.i32(4);
    let align = shader.m.i32(!3u32);
    let mut index = shader.m.i32(0);
    for arm in 0..9 {
        let offset = shader.m.i32(4 * arm);
        let offset = shader.m.bin(block, Bin::Add, base, offset);
        let offset = shader.m.bin(block, Bin::And, offset, align);
        let load = shader.op(block, "rawBufferLoad.f32", Attr::ReadOnly, shader.t.res_ret, 139,
            &[buffer, offset, undef, mask, four]);
        let word = shader.m.extract(block, load, 0);
        let word = shader.m.cast(block, Cast::Bitcast, word, shader.t.i32);
        let tag = shader.m.i32(arm);
        let take = shader.m.cmp(block, pred::EQ, lane, tag);
        index = shader.m.select(block, take, word, index);
    }
    let blocks = vec![block; shader.m.insts.len()];
    let bounds = IndexBounds { tree: shader.m.dominator_tree(), blocks, raster: &RasterBounds::default() };
    let index = shader.m.linked_selector_index(index, &bounds, Some(block)).expect("the material arms have exact addresses");
    let cbv_word = RawSelectorInput { descriptor_index: 7, byte_offset: 28, constant: true };
    assert_eq!(index.ready_raw_inputs(&[], |_| None), [cbv_word]);
    let inputs = |request: RawSelectorInput| {
        if request == cbv_word { Some(4096) }
        else if request.descriptor_index == 129 && !request.constant && (4096..4132).contains(&request.byte_offset) {
            Some(11 + (request.byte_offset - 4096) / 4)
        } else { None }
    };
    assert_eq!(index.bounded_candidates_with(&[], 64, inputs), Some([0].into_iter().chain(11..20).collect()));
}

#[cfg(test)]
#[test]
fn zero_feedback_weight_proves_the_store_branch_is_inactive() {
    use super::Attr;
    use crate::emit::{bindless::RawSelectorInput, shader::Shader};

    let mut shader = Shader::new(true);
    let block = shader.entry;
    let slot = shader.m.i32(7);
    let cbv = shader.heap_handle_at(block, slot, false, false, (13, 64), true);
    let row = shader.m.i32(1);
    let values = shader.op(block, "cbufferLoadLegacy.i32", Attr::ReadOnly, shader.t.cbuf_ret, 59, &[cbv, row]);
    let flag = shader.m.extract(block, values, 2);
    let zero_bits = shader.m.i32(0);
    let enabled = shader.m.cmp(block, pred::NE, flag, zero_bits);
    let one = shader.m.f32(1.0f32.to_bits());
    let zero = shader.m.f32(0);
    let weight = shader.m.select(block, enabled, one, zero);

    let lane = shader.op(block, "flattenedThreadIdInGroup.i32", Attr::ReadNone, shader.t.i32, 96, &[]);
    let colour = shader.m.cast(block, Cast::Bitcast, lane, shader.t.f32);
    let scale = shader.op(block, "unary.f32", Attr::ReadNone, shader.t.f32, 7, &[colour]);
    let abs_colour = shader.op(block, "unary.f32", Attr::ReadNone, shader.t.f32, 6, &[colour]);
    let abs_weight = shader.op(block, "unary.f32", Attr::ReadNone, shader.t.f32, 6, &[weight]);
    let min = shader.op(block, "binary.f32", Attr::ReadNone, shader.t.f32, 36, &[abs_colour, abs_weight]);
    let multiply_zero = shader.m.cmp(block, pred::OEQ, min, zero);
    let product = shader.m.bin(block, Bin::Mul, colour, weight);
    let legacy_product = shader.m.select(block, multiply_zero, zero, product);
    let colour_zero = shader.m.cmp(block, pred::OEQ, abs_colour, zero);
    let weight_zero = shader.m.cmp(block, pred::OEQ, abs_weight, zero);
    let either_zero = shader.m.bin(block, Bin::Or, colour_zero, weight_zero);
    let expanded_product = shader.m.select(block, either_zero, zero, product);
    let sum = shader.op(block, "tertiary.f32", Attr::ReadNone, shader.t.f32, 46, &[scale, legacy_product, expanded_product]);
    let limit = shader.m.f32(0.01f32.to_bits());
    let skip = shader.m.cmp(block, pred::UGE, limit, sum);
    let bounds = IndexBounds { tree: shader.m.dominator_tree(), blocks: vec![block; shader.m.insts.len()], raster: &RasterBounds::default() };
    let proof = shader.m.sparse_zero_predicate(skip, &bounds, 8).expect("zero feedback determines the comparison");
    let request = RawSelectorInput { descriptor_index: 7, byte_offset: 24, constant: true };
    assert_eq!(proof.bounded_candidates_with(&[], 2, |input| (input == request).then_some(0)), Some(vec![1]));
    assert_eq!(proof.bounded_candidates_with(&[], 2, |input| (input == request).then_some(1)), Some(vec![0, 1]));
}

#[cfg(test)]
#[test]
fn packed_sparse_texture_reads_use_unsigned_mip_loads() {
    use crate::emit::{bindless::RawSelectorInput, shader::Shader};

    let mut shader = Shader::new(true);
    let entry = shader.entry;
    let slot = shader.m.i32(7);
    let cbv = shader.heap_handle_at(entry, slot, false, false, (13, 64), true);
    let zero = shader.m.i32(0);
    let values = shader.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, shader.t.cbuf_ret, 59, &[cbv, zero]);
    let index = shader.m.extract(entry, values, 3);
    let texture = shader.heap_handle_at(entry, index, false, false, (2, 1033), true);
    let undef = shader.m.undef(shader.t.i32);
    let result = shader.op(entry, "textureLoad.f32", Attr::ReadOnly, shader.t.res_ret, 66,
        &[texture, zero, zero, zero, undef, undef, undef, undef]);
    let channel = shader.m.extract(entry, result, 0);
    let word = shader.m.cast(entry, Cast::Bitcast, channel, shader.t.i32);
    let low = shader.m.i32(15);
    let field = shader.m.i32(63);
    shader.m.bin(entry, Bin::And, word, low);
    for shift in [4, 10] {
        let shift = shader.m.i32(shift);
        let bits = shader.m.bin(entry, Bin::LShr, word, shift);
        shader.m.bin(entry, Bin::And, bits, field);
    }
    shader.m.terminate(entry, Term::Ret);

    shader.prepare_sparse_textures();
    let reads = shader.m.bindless_reads_with_bounds(true).expect("packed texture proof");
    let packed = reads.iter().find(|read| read.kind == HeapReadKind::UintTexture2D).expect("unsigned Texture2D load");
    assert!(packed.sparse);
    assert_eq!(packed.index.ready_raw_inputs(&[], |_| None), [RawSelectorInput { descriptor_index: 7, byte_offset: 12, constant: true }]);
    let V::Inst(result) = result else { panic!("expected a texture load") };
    let Op::Call(function, _) = shader.m.insts[result as usize].op else { panic!("expected a DXIL intrinsic") };
    assert_eq!(shader.m.funcs[function as usize].name, "dx.op.textureLoad.i32");
}

#[cfg(test)]
#[test]
fn partitioned_texture_dimensions_retain_the_original_descriptor_domain() {
    use super::Attr;
    use crate::emit::shader::Shader;

    let mut shader = Shader::new(false);
    let entry = shader.entry;
    let zero = shader.m.i32(0);
    let lane = shader.op(entry, "threadIdInGroup.i32", Attr::ReadNone, shader.t.i32, 95, &[zero]);
    let one = shader.m.i32(1);
    let relative = shader.m.bin(entry, Bin::And, lane, one);
    let base = shader.m.i32(60);
    let original = shader.m.bin(entry, Bin::Add, base, relative);
    let pending = shader.m.cmp(entry, pred::EQ, lane, zero);
    let ignored = shader.m.i32(u32::MAX);
    let candidate = shader.m.select(entry, pending, original, ignored);
    let min = shader.m.i8(2);
    let unsigned = shader.m.i8(1);
    let selected = shader.op(entry, "waveActiveOp.i32", Attr::NoUnwind, shader.t.i32, 119, &[candidate, min, unsigned]);
    let texture = shader.heap_handle_at(entry, selected, false, false, (9, 1033), true);
    let dimensions = shader.m.named_struct("dx.types.Dimensions", vec![shader.t.i32; 4]);
    shader.op(entry, "getDimensions", Attr::ReadOnly, dimensions, 72, &[texture, zero]);
    shader.m.terminate(entry, Term::Ret);

    assert!(shader.m.linked_bindless_reads(true, &RasterBounds::default()).is_none());
    shader.m.tag(selected, Tag::PartitionedTextureIndex);
    let reads = shader.m.linked_bindless_reads(true, &RasterBounds::default()).unwrap();
    assert_eq!(reads[0].kind, HeapReadKind::Texture { dimension: 9 });
    assert_eq!(reads[0].index.bounded_candidates(&[], 2), Some(vec![60, 61]));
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
    shader.m.terminate(entry, Term::Ret);

    let reads = shader.m.bindless_reads().expect("bounded GPU selector");
    let selector = RawSelectorInput { descriptor_index: 7, byte_offset: 20, constant: false };
    let read = reads.iter().find(|read| matches!(read.kind, HeapReadKind::Texture { .. })).expect("texture SRV");
    assert_eq!(read.index.dependency(), crate::emit::bindless::IndexDependency::GpuUniform);
    assert_eq!(read.index.ready_raw_inputs(&[], |_| None), vec![selector]);
    assert_eq!(read.index.evaluate(&[]), None);
    assert_eq!(read.index.evaluate_with(&[], |input| (input == selector).then_some(202)), Some(202));
    shader.prepare_sparse_textures();
    let reads = shader.m.bindless_reads().expect("proof of sparse guest indices and native inputs");
    assert_eq!(reads.len(), 4);
    let source = reads.iter().find(|read| read.kind == HeapReadKind::Raw).expect("raw selector");
    assert_eq!(source.kind, HeapReadKind::Raw);
    assert_eq!(source.index.evaluate(&[]), Some(7));
    for dimension in [2, 7] {
        let read = reads.iter().find(|read| read.sparse && read.kind == HeapReadKind::Texture { dimension }).expect("sparse read");
        assert_eq!(read.index.ready_raw_inputs(&[], |_| None), vec![selector]);
    }
    let static_texture = reads.iter().find(|read| !read.sparse && read.kind == HeapReadKind::Texture { dimension: 2 }).expect("static texture read");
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
fn bindless_proof_accepts_only_byte_valued_or_for_narrow_texture_atomics() {
    use super::Attr;
    use crate::emit::shader::Shader;
    for (operation, scale, other, expected) in [
        (2, 1.7f32, None, true),
        (2, 1.26, Some(-1.0f32), true),
        (2, 1.26, Some(256.0), false),
        (2, 1.26, Some(f32::NAN), false),
        (2, 256.0, None, false),
        (0, 1.7, None, false),
    ] {
        let mut shader = Shader::new(false);
        let entry = shader.entry;
        let index = shader.m.i32(23);
        let zero = shader.m.i32(0);
        let float = shader.m.float();
        let unread = shader.m.f32(f32::NAN.to_bits());
        let input = shader.op(entry, "unary.f32", Attr::ReadNone, float, 7, &[unread]);
        let (block, input) = if let Some(other) = other {
            let bounded = shader.m.new_block();
            let alternate = shader.m.new_block();
            let join = shader.m.new_block();
            let test = shader.m.bool(true);
            shader.m.terminate(entry, Term::CondBr(test, bounded, alternate));
            let bits = shader.m.cast(bounded, Cast::Bitcast, input, shader.t.i32);
            let other = shader.m.i32(other.to_bits());
            shader.m.terminate(bounded, Term::Br(join));
            shader.m.terminate(alternate, Term::Br(join));
            let merged = shader.m.phi(join, shader.t.i32);
            shader.m.set_phi(merged, vec![(bits, bounded), (other, alternate)]);
            let merged = shader.m.cast(join, Cast::Bitcast, merged, float);
            let fp_zero = shader.m.f32(0);
            let lower = shader.op(join, "binary.f32", Attr::ReadNone, float, 35, &[fp_zero, merged]);
            let maximum = shader.op(join, "binary.f32", Attr::ReadNone, float, 35, &[input, lower]);
            let a = shader.m.cast(join, Cast::Bitcast, input, shader.t.i32);
            let b = shader.m.cast(join, Cast::Bitcast, lower, shader.t.i32);
            let either = shader.m.bin(join, Bin::Or, a, b);
            let magnitude = shader.m.i32(0x7fff_ffff);
            let either = shader.m.bin(join, Bin::And, either, magnitude);
            let both_zero = shader.m.cmp(join, pred::EQ, either, zero);
            let bits = shader.m.bin(join, Bin::And, a, b);
            let zero = shader.m.cast(join, Cast::Bitcast, bits, float);
            (join, shader.m.select(join, both_zero, zero, maximum))
        } else {
            (entry, input)
        };
        let scale = shader.m.f32(scale.to_bits());
        let bias = shader.m.f32(0.3f32.to_bits());
        let mad = shader.op(block, "tertiary.f32", Attr::ReadNone, float, 46, &[input, scale, bias]);
        let rounded = shader.op(block, "unary.f32", Attr::ReadNone, float, 26, &[mad]);
        let value = shader.m.cast(block, Cast::FpToUi, rounded, shader.t.i32);
        let texture = shader.heap_handle_at(block, index, false, false, (0x1002, 0x105), true);
        let missing = shader.m.undef(shader.t.i32);
        let operation = shader.m.i32(operation);
        shader.op(block, "atomicBinOp.i32", Attr::NoDuplicate, shader.t.i32, 78,
            &[texture, operation, zero, zero, missing, value]);
        shader.m.terminate(block, Term::Ret);
        let reads = shader.m.bindless_reads().expect("proven texture atomic");
        assert_eq!(reads[0].kind == HeapReadKind::ByteOrTexture2DUav, expected);
    }
}

#[cfg(test)]
#[test]
fn bindless_proof_distinguishes_wide_texture_atomics_from_uint32() {
    use super::Attr;
    use crate::emit::shader::Shader;
    for component in [0x105, 0x107] {
        let mut shader = Shader::new(false);
        let entry = shader.entry;
        let index = shader.m.i32(23);
        let zero = shader.m.i32(0);
        let word = shader.m.int(64);
        let value = shader.m.int_const(word, 0x1_8000_0001);
        let texture = shader.heap_handle_at(entry, index, false, false, (0x1002, component), true);
        let missing = shader.m.undef(shader.t.i32);
        shader.op(entry, "atomicBinOp.i64", Attr::NoDuplicate, word, 78,
            &[texture, zero, zero, zero, missing, value]);
        let reads = shader.m.bindless_reads().expect("proven wide texture atomic");
        let [read] = reads.as_slice() else { panic!("expected one texture UAV") };
        assert_eq!(read.kind, HeapReadKind::Uint64Texture2DUav);
        assert_eq!(read.index.evaluate(&[]), Some(23));
    }
}

#[cfg(test)]
#[test]
fn bindless_proof_identifies_the_cbv_word_for_a_uniform_texture_store() {
    use super::Attr;
    use crate::emit::shader::Shader;
    use crate::emit::bindless::RawSelectorInput;
    for (component, kind, intrinsic) in [
        (0x409, HeapReadKind::FloatTexture2DUav, "textureStore.f32"),
        (0x405, HeapReadKind::UintTexture2DUav, "textureStore.i32"),
    ] {
        let mut shader = Shader::new(false);
        let entry = shader.entry;
        let slot = shader.m.i32(7);
        let row = shader.m.i32(1);
        let cbv = shader.heap_handle_at(entry, slot, false, false, (13, 64), true);
        let values = shader.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, shader.t.cbuf_ret, 59, &[cbv, row]);
        let index = shader.m.extract(entry, values, 0);
        let texture = shader.heap_handle_at(entry, index, false, false, (0x1002, component), true);
        let zero = shader.m.i32(0);
        let unused = shader.m.undef(shader.t.i32);
        let value = if kind == HeapReadKind::UintTexture2DUav { shader.m.i32(0x7f80_0001) } else { shader.m.f32(1.0f32.to_bits()) };
        let mask_type = shader.m.int(8);
        let mask = shader.m.int_const(mask_type, 15);
        let void = shader.m.void();
        shader.op(entry, intrinsic, Attr::NoDuplicate, void, 67,
            &[texture, zero, zero, unused, value, value, value, value, mask]);
        assert!(shader.m.bindless_reads_with_bounds(false).is_none());
        let reads = shader.m.bindless_reads_with_bounds(true).expect("uniform texture UAV");
        let [_, output] = reads.as_slice() else { panic!("expected one selector and one output") };
        assert_eq!(output.kind, kind);
        assert_eq!(output.pending_selectors(&[], true, |_| None), Some(vec![
            RawSelectorInput { descriptor_index: 7, byte_offset: 16, constant: true },
        ]));
    }
}

#[cfg(test)]
#[test]
fn bindless_proof_accepts_typed_buffer_uav_loads_stores_and_integer_atomics() {
    use super::Attr;
    use crate::emit::shader::Shader;
    // (component word, element suffix, atomics allowed)
    for (component, suffix, atomics) in [(0x409, "f32", false), (0x105, "i32", true), (0x104, "i32", true)] {
        for (op, opcode) in [("bufferLoad", 68), ("bufferStore", 69), ("atomicBinOp", 78)] {
            let mut s = Shader::new(false);
            let entry = s.entry;
            let (zero, one) = (s.m.i32(0), s.m.i32(1));
            let index = s.m.i32(11);
            let handle = s.heap_handle_at(entry, index, false, false, (0x100a, component), true);
            let undef = s.m.undef(s.t.i32);
            match opcode {
                68 => { s.op(entry, &format!("bufferLoad.{suffix}"), Attr::ReadOnly, s.t.res_ret, 68, &[handle, zero, undef]); }
                69 => {
                    let mask = s.m.i8(15);
                    let value = if suffix == "f32" { s.m.undef(s.t.f32) } else { undef };
                    s.op(entry, &format!("bufferStore.{suffix}"), Attr::NoUnwind, s.t.void, 69,
                        &[handle, zero, undef, value, value, value, value, mask]);
                }
                _ => { s.op(entry, "atomicBinOp.i32", Attr::NoDuplicate, s.t.i32, 78, &[handle, zero, zero, undef, undef, one]); }
            }
            let reads = s.m.bindless_reads();
            if opcode == 78 && !atomics {
                assert!(reads.is_none(), "{op} on a float typed UAV");
                continue;
            }
            let reads = reads.unwrap_or_else(|| panic!("{op}.{suffix} on a typed UAV"));
            let [read] = reads.as_slice() else { panic!("expected exactly the typed UAV") };
            assert!(read.kind.is_uav());
            assert!(matches!(read.kind, HeapReadKind::TypedUav { components, .. } if u32::from(components) == component >> 8));
            assert_eq!(read.index.evaluate(&[]), Some(11));
        }
    }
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
