//! Address diagnostics for the standalone Gen9 traversal fixture.
//! An invalid address is redirected to an allocated sink for diagnosis. The
//! harness checks this record before accepting the normal traversal result.

use super::{Attr, Bin, Lower, V, pred};
use crate::emit::shader::{MEMORY_FAULTS, MEMORY_PAGES, SLOT_FAULTS, SLOT_MEMORY};
use std::cell::Cell;

pub(in crate::emit) const WORDS: usize = 9;
pub(in crate::emit) const CUT_INPUT: u32 = MEMORY_PAGES * 8 - 4;
pub(in crate::emit) const CUT_OUTPUT: u32 = MEMORY_FAULTS * 4;

thread_local! {
    pub(in crate::emit) static GEN9: Cell<bool> = const { Cell::new(false) };
    pub(in crate::emit) static NESTED: Cell<bool> = const { Cell::new(false) };
    pub(in crate::emit) static CUT: Cell<bool> = const { Cell::new(false) };
}

impl Lower<'_> {
    pub(super) fn audit_cut(&mut self, ordinal: usize) {
        if !CUT.get() { return; }
        let c = self.cur;
        let i32t = self.s.t.i32;
        let directory = self.s.root_srv_handle(SLOT_MEMORY);
        let at = self.s.m.i32(CUT_INPUT);
        let unused = self.s.m.undef(i32t);
        let one = self.s.m.i8(1);
        let align = self.s.m.i32(4);
        let result = self.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, self.s.t.res_ret, 139,
                               &[directory, at, unused, one, align]);
        let word = self.s.m.extract(c, result, 0);
        let word = self.as_int(word);
        // The entire dispatch reads the same immutable directory dword.
        self.s.m.group_value(word);
        let ordinal = self.s.m.i32(ordinal as u32 + 1);
        let cut = self.s.m.cmp(c, pred::EQ, word, ordinal);
        let (stop, go) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, super::Term::CondBr(cut, stop, go));
        self.cur = stop;
        let lane = self.console_lane();
        let zero = self.s.m.i32(0);
        let leader = self.s.m.cmp(stop, pred::EQ, lane, zero);
        let publish = self.begin_guarded(Some(leader));
        let handle = self.s.root_uav_handle(SLOT_FAULTS);
        let offset = self.s.m.i32(CUT_OUTPUT);
        self.s.op(self.cur, "rawBufferStore.i32", Attr::NoUnwind, self.s.t.void, 140,
                  &[handle, offset, unused, ordinal, unused, unused, unused, one, align]);
        self.end_guarded(publish, &[]);
        self.s.m.terminate(self.cur, super::Term::Ret);
        self.cur = go;
    }

    fn guest_high_in_range(&mut self, hi: V) -> V {
        let high_limit = self.s.m.i32(MEMORY_PAGES >> 16);
        self.s.m.cmp(self.cur, pred::IULT, hi, high_limit)
    }

    pub(super) fn audit_guest_near(&mut self, near: V, hi: V) -> V {
        if !GEN9.get() { return near; }
        // The cached page number discards high address bits. Let an invalid
        // address take the directory path so its full address is recorded.
        let valid = self.guest_high_in_range(hi);
        self.s.m.bin(self.cur, Bin::And, near, valid)
    }

    pub(super) fn audit_guest_view(&mut self, (lo, hi): (V, V), guard: Option<V>, copy: V, start: V) -> (V, V) {
        if !GEN9.get() { return (copy, start); }
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let valid = self.guest_high_in_range(hi);
        let yes = self.s.m.bool(true);
        let bad_address = self.s.m.bin(c, Bin::Xor, valid, yes);
        // The fixture uses exactly one mapped page at offset zero in raw
        // view 1, plus the 64 KiB zero backing at view 0. Its descriptor
        // table can also contain output and callback resources of other types.
        let scene = self.s.m.i32(1);
        let bad_slot = self.s.m.cmp(c, pred::NE, copy, scene);
        let bad_start = self.s.m.cmp(c, pred::NE, start, zero);
        let bad_mapping = self.s.m.bin(c, Bin::Or, bad_slot, bad_start);
        let invalid = self.s.m.bin(c, Bin::Or, bad_address, bad_mapping);
        self.record_bad_address(1, guard, invalid, [lo, hi, copy, start]);
        let c = self.cur;
        (self.s.m.select(c, invalid, zero, copy), self.s.m.select(c, invalid, zero, start))
    }

    pub(super) fn audit_lds(&mut self, guard: Option<V>, byte: V, inside: V, limit: u32) {
        if !GEN9.get() { return; }
        let c = self.cur;
        let yes = self.s.m.bool(true);
        let invalid = self.s.m.bin(c, Bin::Xor, inside, yes);
        let zero = self.s.m.i32(0);
        let limit = self.s.m.i32(limit * 4);
        self.record_bad_address(2, guard, invalid, [byte, zero, limit, zero]);
    }

    fn record_bad_address(&mut self, kind: u32, guard: Option<V>, invalid: V, detail: [V; 4]) {
        let c = self.cur;
        let live = guard.unwrap_or_else(|| self.s.m.bool(true));
        let failure = self.s.m.bin(c, Bin::And, live, invalid);
        let gate = self.begin_guarded(Some(failure));
        let c = self.cur;
        let handle = self.s.root_uav_handle(SLOT_FAULTS);
        let first = self.s.m.i32(MEMORY_FAULTS * 4);
        let zero = self.s.m.i32(0);
        let kind = self.s.m.i32(kind);
        let i32t = self.s.t.i32;
        let unused = self.s.m.undef(i32t);
        let old = self.s.op(c, "atomicCompareExchange.i32", Attr::NoUnwind, i32t, 79,
                            &[handle, first, unused, unused, zero, kind]);
        let empty = self.s.m.cmp(c, pred::EQ, old, zero);
        let writer = self.begin_guarded(Some(empty));
        let c = self.cur;
        let lane = self.console_lane();
        let pc = self.s.m.i32(self.audit_pc);
        let depth = if NESTED.get() {
            // The authored nested fixture has two inlined BVH call sites. At
            // other PCs (such as shared instance loads) depth is unknown.
            self.x.p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name().contains("bvh"))
                .position(|i| i.machine.offset as u32 == self.audit_pc).map_or(u32::MAX, |n| n as u32)
        } else { 0 };
        let depth = self.s.m.i32(depth);
        let active = self.s.m.cast(c, super::Cast::ZExt, live, i32t);
        let align = self.s.m.i32(4);
        let one = self.s.m.i8(1);
        let void = self.s.t.void;
        for (i, value) in [pc, lane, active, depth, detail[0], detail[1], detail[2], detail[3]].into_iter().enumerate() {
            let offset = self.s.m.i32((MEMORY_FAULTS + 1 + i as u32) * 4);
            self.s.op(c, "rawBufferStore.i32", Attr::NoUnwind, void, 140,
                      &[handle, offset, unused, value, unused, unused, unused, one, align]);
        }
        self.end_guarded(writer, &[]);
        self.end_guarded(gate, &[]);
    }
}
