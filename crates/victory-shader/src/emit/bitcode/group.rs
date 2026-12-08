//! Verify the control actually emitted for a single logical wave's schedule.
//! The guest CFG is insufficient because lowering can split blocks for effects.

use super::{Const, Module, Op, Term, V, pred};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScheduleRefusal {
    VaryingGroupSplit,
    UnprovedFrontier,
    DifferentFrontiers,
}

impl ScheduleRefusal {
    pub(crate) fn reason(self) -> &'static str {
        match self {
            Self::VaryingGroupSplit => "DXIL group split predicate is not proved uniform",
            Self::UnprovedFrontier => "DXIL branch arm has no proved common continuation",
            Self::DifferentFrontiers => "DXIL branch arms reach different collective frontiers",
        }
    }
}

impl Module {
    /// A value read by every thread after the same ordered group exchange.
    /// The control audit independently checks participation at the exchange.
    pub(crate) fn group_value(&mut self, value: V) {
        self.group_values.insert(value);
    }

    /// Require reconvergence before a group decision with a different
    /// collective sequence on each arm. The predicate must still be proved
    /// uniform by the final control audit.
    pub(crate) fn group_split(&mut self, predicate: V) {
        self.group_split_values.insert(predicate);
    }

    pub(crate) fn check_group_schedule(&self, guest_frontiers: impl IntoIterator<Item = usize>) -> Result<(), (usize, ScheduleRefusal)> {
        let mut common = vec![false; self.blocks.len()];
        for block in guest_frontiers {
            common[block] = true;
        }
        for (block, body) in self.blocks.iter().enumerate() {
            common[block] |= matches!(body.term, Some(Term::Ret))
                || matches!(body.term, Some(Term::CondBr(predicate, _, _)) if self.group_split_values.contains(&predicate))
                || body.body.iter().any(|&i| {
                let Op::Call(function, _) = &self.insts[i as usize].op else { return false };
                let name = &self.funcs[*function as usize].name;
                name.starts_with("dx.op.barrier") || name.starts_with("dx.op.wave") || name.starts_with("dx.op.quad")
            });
        }

        let immutable_words: Vec<_> = self.globals.iter().map(|global| {
            let init = global.init?;
            let Const::Aggregate(elements) = &self.consts[init as usize].1 else { return None };
            elements.iter().all(|&id| matches!(self.consts[id as usize].1, Const::Int(_)))
                .then_some(elements.len())
        }).collect();
        // Prove the loop invariant by eliminating unknown inputs, including
        // control edges. A cyclic scalar recurrence can stay uniform if its
        // entry value is uniform and an already converged group takes each
        // update edge together. A local diamond can still feed different
        // values to one phi even if both values are uniform individually.
        let mut uniform = vec![true; self.insts.len()];
        loop {
            let mut changed = false;
            for (id, inst) in self.insts.iter().enumerate() {
                if !uniform[id] { continue; }
                let same = |value| self.known_group_value(value, &uniform);
                let proven = self.group_values.contains(&V::Inst(id as u32))
                    || match &inst.op {
                        Op::Bin(_, a, b) | Op::Cmp(_, a, b) => same(*a) && same(*b),
                        Op::Cast(_, value) | Op::Extract(value, _) => same(*value),
                        Op::Call(function, args) => match self.funcs[*function as usize].name.as_str() {
                            // SV_GroupID is shared by the whole thread group. Its component
                            // selection must also agree.
                            "dx.op.groupId.i32" | "dx.op.unaryBits.i32" | "dx.op.unary.i32" => args.iter().copied().all(same),
                            // Reading the first lane preserves existing group agreement.
                            "dx.op.waveReadLaneFirst.i32" => args.iter().copied().all(same),
                            // Ceil is lane-local. The unary family also contains derivatives.
                            "dx.op.unary.f32" => args.first().and_then(|&arg| self.group_int(arg)) == Some(28)
                                && args.iter().copied().all(same),
                            _ => false,
                        },
                        Op::Load(pointer) => self.group_constant_load(*pointer, &immutable_words, same),
                        Op::Select(test, a, b) => same(*test) && same(*a) && same(*b),
                        Op::Phi(edges) => edges.first().is_some_and(|(first, _)| {
                            same(*first) && (edges.iter().all(|(value, _)| value == first)
                                || edges.iter().all(|&(value, pred)| {
                                    same(value) && common[pred]
                                        && match self.blocks[pred].term {
                                            Some(Term::Br(_)) => true,
                                            Some(Term::CondBr(test, _, _)) => same(test),
                                            _ => false,
                                        }
                                }))
                        }),
                        _ => false,
                    };
                if !proven {
                    uniform[id] = false;
                    changed = true;
                }
            }
            if !changed { break; }
        }

        // Lane-local lowering (for example a predicated store) may branch.
        // Both paths must rejoin at the same first common block, without
        // crossing a group operation or taking a potentially divergent cycle.
        let frontier = self.group_frontiers(&common);
        for (block, code) in self.blocks.iter().enumerate() {
            if let Some(Term::CondBr(condition, yes, no)) = code.term
                && !self.known_group_value(condition, &uniform)
            {
                if self.group_split_values.contains(&condition) {
                    return Err((block, ScheduleRefusal::VaryingGroupSplit));
                }
                let (first, second) = (frontier[yes], frontier[no]);
                if first.is_none() || first != second {
                    if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                        let op = match condition { V::Inst(i) => Some(&self.insts[i as usize].op), _ => None };
                        eprintln!("WAVE64 group branch block {block}: {condition:?} {op:?}, successors {yes}/{no}, common frontiers {first:?}/{second:?}");
                        self.report_group_inputs(condition, &uniform);
                    }
                    let reason = if first.is_none() || second.is_none() {
                        ScheduleRefusal::UnprovedFrontier
                    } else {
                        ScheduleRefusal::DifferentFrontiers
                    };
                    return Err((block, reason));
                }
            }
        }
        Ok(())
    }

    fn report_group_inputs(&self, value: V, uniform: &[bool]) {
        let mut pending = vec![(value, 0)];
        let mut seen = std::collections::HashSet::new();
        while let Some((value, depth)) = pending.pop() {
            let V::Inst(id) = value else { continue };
            if depth > 5 || seen.len() >= 24 || uniform[id as usize] || !seen.insert(id) {
                continue;
            }
            let op = &self.insts[id as usize].op;
            let mut add = |input| pending.push((input, depth + 1));
            match op {
                Op::Call(function, args) => {
                    eprintln!("  {id}: {}", self.funcs[*function as usize].name);
                    args.iter().copied().for_each(add);
                }
                _ => {
                    eprintln!("  {id}: {op:?}");
                    match op {
                        Op::Bin(_, a, b) | Op::Cmp(_, a, b) => {
                            add(*a);
                            add(*b);
                        }
                        Op::Cast(_, value) | Op::Extract(value, _) => add(*value),
                        Op::Select(test, a, b) => {
                            add(*test);
                            add(*a);
                            add(*b);
                        }
                        Op::Phi(edges) => edges.iter().map(|&(input, _)| input).for_each(add),
                        _ => {}
                    }
                }
            }
        }
    }

    fn group_int(&self, value: V) -> Option<i64> {
        let V::Const(id) = value else { return None };
        let Const::Int(value) = self.consts[id as usize].1 else { return None };
        Some(value)
    }

    /// The compiler's embedded code table is immutable. A coherent,
    /// in-bounds index therefore yields the same value in every invocation.
    fn group_constant_load(
        &self, pointer: V, immutable_words: &[Option<usize>], same: impl Fn(V) -> bool,
    ) -> bool {
        let V::Inst(pointer) = pointer else { return false };
        let Op::Gep(_, V::Global(global), indices) = &self.insts[pointer as usize].op else { return false };
        let Some(length) = immutable_words[*global as usize] else { return false };
        let [base, index] = indices.as_slice() else { return false };
        if self.group_int(*base) != Some(0) || !same(*index) {
            return false;
        }
        let in_bounds = |index| self.group_int(index).and_then(|value| usize::try_from(value).ok())
            .is_some_and(|index| index < length);
        let V::Inst(index) = *index else { return in_bounds(*index) };
        // This is the unsigned upper clamp emitted by code_dword.
        let Op::Select(V::Inst(compare), limit, raw) = self.insts[index as usize].op else { return false };
        matches!(self.insts[compare as usize].op, Op::Cmp(pred::IUGT, a, b) if a == raw && b == limit)
            && in_bounds(limit)
    }

    fn known_group_value(&self, value: V, uniform: &[bool]) -> bool {
        match value {
            V::Const(id) => !matches!(self.consts[id as usize].1, Const::Undef),
            V::Inst(id) => uniform[id as usize],
            V::Func(_) | V::Global(_) => false,
        }
    }

    fn group_frontiers(&self, common: &[bool]) -> Vec<Option<usize>> {
        let mut predecessors = vec![Vec::new(); self.blocks.len()];
        let mut remaining = vec![0; self.blocks.len()];
        let mut ready = Vec::new();
        let mut frontier = vec![None; self.blocks.len()];
        for (block, code) in self.blocks.iter().enumerate() {
            if common[block] {
                frontier[block] = Some(block);
            } else {
                let mut edge = |target: usize| {
                    predecessors[target].push(block);
                    remaining[block] += 1;
                };
                match code.term {
                    Some(Term::Br(target)) => edge(target),
                    Some(Term::CondBr(_, a, b)) => { edge(a); edge(b); }
                    Some(Term::Ret) | None => {}
                }
            }
            if remaining[block] == 0 { ready.push(block); }
        }
        // Reverse topological order, with common blocks as sinks. A cycle
        // before any common block never resolves, nor do paths into it.
        while let Some(block) = ready.pop() {
            for &from in &predecessors[block] {
                remaining[from] -= 1;
                if remaining[from] == 0 {
                    frontier[from] = match self.blocks[from].term {
                        Some(Term::Br(target)) => frontier[target],
                        Some(Term::CondBr(_, a, b)) => frontier[a].filter(|_| frontier[a] == frontier[b]),
                        _ => None,
                    };
                    ready.push(from);
                }
            }
        }
        frontier
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_control_refuses_early_exit_and_local_cycle() {
        let mut module = Module::default();
        let head = module.new_block();
        let local = module.new_block();
        let join = module.new_block();
        let other_exit = module.new_block();
        let bit = module.int(1);
        let varying = module.undef(bit);
        module.terminate(head, Term::CondBr(varying, local, join));
        module.terminate(join, Term::Ret);
        module.terminate(other_exit, Term::Ret);
        module.terminate(local, Term::Br(join));
        assert_eq!(module.check_group_schedule([head]), Ok(()));
        module.terminate(local, Term::Br(other_exit));
        assert_eq!(module.check_group_schedule([head]), Err((head, ScheduleRefusal::DifferentFrontiers)));
        module.terminate(local, Term::Br(local));
        assert_eq!(module.check_group_schedule([head]), Err((head, ScheduleRefusal::UnprovedFrontier)));
    }

    #[test]
    fn group_split_requires_a_common_point_and_a_uniform_predicate() {
        let mut module = Module::default();
        let entry = module.new_block();
        let local = module.new_block();
        let join = module.new_block();
        let yes = module.new_block();
        let no = module.new_block();
        let bit = module.int(1);
        let varying = module.undef(bit);
        let uniform = module.bool(true);
        module.terminate(entry, Term::CondBr(varying, local, join));
        module.terminate(local, Term::Br(join));
        module.terminate(join, Term::CondBr(uniform, yes, no));
        module.terminate(yes, Term::Ret);
        module.terminate(no, Term::Ret);
        assert_eq!(module.check_group_schedule([entry]), Err((entry, ScheduleRefusal::UnprovedFrontier)));

        module.group_split(uniform);
        assert_eq!(module.check_group_schedule([entry]), Ok(()));
        module.group_split(varying);
        assert_eq!(module.check_group_schedule([entry]), Err((entry, ScheduleRefusal::VaryingGroupSplit)));
    }

    #[test]
    fn integer_unary_ops_distinguish_group_and_lane_ids() {
        let mut module = Module::default();
        let entry = module.new_block();
        let yes = module.new_block();
        let no = module.new_block();
        let i32t = module.int(32);
        let ty = module.func_ty(i32t, vec![i32t, i32t]);
        let bits = module.function("dx.op.unaryBits.i32", ty, Some(super::super::Attr::ReadNone), false);
        let unary = module.function("dx.op.unary.i32", ty, Some(super::super::Attr::ReadNone), false);
        let group = module.function("dx.op.groupId.i32", ty, Some(super::super::Attr::ReadNone), false);
        let group_opcode = module.i32(94);
        let zero = module.i32(0);
        let uniform = module.call(entry, group, vec![group_opcode, zero]);
        let lane_ty = module.func_ty(i32t, vec![i32t]);
        let lane = module.function("dx.op.waveGetLaneIndex", lane_ty, None, false);
        let lane_opcode = module.i32(111);
        let lane_value = module.call(entry, lane, vec![lane_opcode]);
        module.terminate(yes, Term::Ret);
        module.terminate(no, Term::Ret);
        for (function, opcode) in [(bits, 31), (unary, 30)] { // Countbits, IAbs
            let opcode = module.i32(opcode);
            for (input, expected) in [(uniform, Ok(())), (lane_value, Err((entry, ScheduleRefusal::DifferentFrontiers)))] {
                let result = module.call(entry, function, vec![opcode, input]);
                let test = module.cmp(entry, super::super::pred::EQ, result, zero);
                module.terminate(entry, Term::CondBr(test, yes, no));
                assert_eq!(module.check_group_schedule([entry]), expected);
            }
        }
    }

    #[test]
    fn float_ceil_and_first_lane_preserve_existing_group_agreement() {
        use super::super::{Attr, Cast};

        let mut module = Module::default();
        let entry = module.new_block();
        let yes = module.new_block();
        let no = module.new_block();
        let i32t = module.int(32);
        let zero = module.i32(0);
        let fzero = module.f32(0);
        let f32t = module.type_of(fzero);
        let unary_ty = module.func_ty(f32t, vec![i32t, f32t]);
        let unary = module.function("dx.op.unary.f32", unary_ty, Some(Attr::ReadNone), false);
        let first_ty = module.func_ty(i32t, vec![i32t, i32t]);
        let first = module.function("dx.op.waveReadLaneFirst.i32", first_ty, Some(Attr::NoUnwind), false);
        let first_opcode = module.i32(118);
        let ceil = module.i32(28);
        let coarse_dx = module.i32(83);
        let varying = module.undef(f32t);
        module.terminate(yes, Term::Ret);
        module.terminate(no, Term::Ret);
        for (opcode, value, expected) in [(ceil, fzero, Ok(())),
            (ceil, varying, Err((entry, ScheduleRefusal::DifferentFrontiers))),
            (coarse_dx, fzero, Err((entry, ScheduleRefusal::DifferentFrontiers))),
        ] {
            let rounded = module.call(entry, unary, vec![opcode, value]);
            let bits = module.cast(entry, Cast::Bitcast, rounded, i32t);
            let read = module.call(entry, first, vec![first_opcode, bits]);
            let test = module.cmp(entry, pred::EQ, read, zero);
            module.terminate(entry, Term::CondBr(test, yes, no));
            assert_eq!(module.check_group_schedule([entry]), expected);
        }
    }

    #[test]
    fn code_table_load_needs_an_immutable_table_and_a_proved_in_bounds_group_index() {
        let mut module = Module::default();
        let entry = module.new_block();
        let yes = module.new_block();
        let no = module.new_block();
        let i32t = module.int(32);
        let zero = module.i32(0);
        let one = module.i32(1);
        let two = module.i32(2);
        let ty = module.func_ty(i32t, vec![i32t, i32t]);
        let id = module.function("dx.op.groupId.i32", ty, None, false);
        let opcode = module.i32(94);
        let group = module.call(entry, id, vec![opcode, zero]);
        let over = module.cmp(entry, pred::IUGT, group, one);
        let clamped = module.select(entry, over, one, group);
        let varying = module.undef(i32t);
        let over = module.cmp(entry, pred::IUGT, varying, one);
        let clamped_varying = module.select(entry, over, one, varying);
        let array = module.array(2, i32t);
        let init = module.aggregate(array, &[zero, one]);
        let table = module.constant_global("code", init);
        let init = module.aggregate(array, &[zero, varying]);
        let undefined_table = module.constant_global("undefined", init);
        let shared = module.global("shared", array, 3);
        module.terminate(yes, Term::Ret);
        module.terminate(no, Term::Ret);
        let refused = Err((entry, ScheduleRefusal::DifferentFrontiers));
        for (base, index, expect) in [(table, zero, Ok(())), (table, clamped, Ok(())),
            (table, two, refused), (table, group, refused), (table, clamped_varying, refused),
            (undefined_table, zero, refused), (shared, clamped, refused),
        ] {
            let pointer = module.element(entry, base, index);
            let data = module.load(entry, pointer);
            let test = module.cmp(entry, pred::EQ, data, zero);
            module.terminate(entry, Term::CondBr(test, yes, no));
            assert_eq!(module.check_group_schedule([entry]), expect);
        }
    }

    #[test]
    fn a_group_loop_carries_scalar_values_only_from_common_edges() {
        let mut module = Module::default();
        let entry = module.new_block();
        let loop_head = module.new_block();
        let exit = module.new_block();
        let i32t = module.int(32);
        let start = module.i32(0);
        let one = module.i32(1);
        let four = module.i32(4);
        let counter = module.phi(loop_head, i32t);
        let next = module.bin(loop_head, super::super::Bin::Add, counter, one);
        let more = module.cmp(loop_head, super::super::pred::IULT, next, four);
        module.set_phi(counter, vec![(start, entry), (next, loop_head)]);
        module.terminate(entry, Term::Br(loop_head));
        module.terminate(loop_head, Term::CondBr(more, loop_head, exit));
        module.terminate(exit, Term::Ret);
        let heads = [entry, loop_head, exit];
        assert_eq!(module.check_group_schedule(heads), Ok(()));

        let unknown = module.undef(i32t);
        module.set_phi(counter, vec![(unknown, entry), (next, loop_head)]);
        assert_eq!(module.check_group_schedule(heads), Err((loop_head, ScheduleRefusal::DifferentFrontiers)));

        let local = module.new_block();
        let bit = module.int(1);
        let varying = module.undef(bit);
        module.terminate(entry, Term::CondBr(varying, local, loop_head));
        module.terminate(local, Term::Br(loop_head));
        module.set_phi(counter, vec![(start, entry), (one, local), (next, loop_head)]);
        assert_eq!(module.check_group_schedule(heads), Err((loop_head, ScheduleRefusal::DifferentFrontiers)));
    }

    #[test]
    fn scalar_loop_phi_accepts_a_reconverged_emitted_edge() {
        let mut module = Module::default();
        let entry = module.new_block();
        let guarded = module.new_block();
        let tail = module.new_block();
        let edge = module.new_block();
        let loop_head = module.new_block();
        let exit = module.new_block();
        let i32t = module.int(32);
        let start = module.i32(0);
        let one = module.i32(1);
        let four = module.i32(4);
        let counter = module.phi(loop_head, i32t);
        let next = module.bin(loop_head, super::super::Bin::Add, counter, one);
        let more = module.cmp(loop_head, super::super::pred::IULT, next, four);
        let i1 = module.int(1);
        let varying = module.undef(i1);
        module.terminate(entry, Term::CondBr(varying, guarded, tail));
        module.terminate(guarded, Term::Br(tail));
        module.terminate(tail, Term::Br(edge));
        module.terminate(edge, Term::Br(loop_head));
        module.set_phi(counter, vec![(start, edge), (next, loop_head)]);
        module.terminate(loop_head, Term::CondBr(more, loop_head, exit));
        module.terminate(exit, Term::Ret);
        let frontiers = [entry, tail, edge, loop_head, exit];
        assert_eq!(module.check_group_schedule(frontiers), Ok(()));

        module.terminate(guarded, Term::Br(loop_head));
        module.set_phi(counter, vec![(one, guarded), (start, edge), (next, loop_head)]);
        assert_eq!(module.check_group_schedule(frontiers), Err((entry, ScheduleRefusal::DifferentFrontiers)));
    }
}
