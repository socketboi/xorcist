//! Capture the descriptor leases of retired guarded commands for offline
//! residency replay. The existing guard supplies retirement and provenance.
//! This capture neither adds a GPU command nor changes its admission rules.

use super::Guard;
use std::cell::RefCell;
use xorcist_shader::emit::bindless::{HeapRead, IndexDependency};

#[derive(Default)]
pub(super) struct Capture {
    tables: Vec<Table>,
    stages: Vec<[usize; 6]>,
}

pub(crate) struct Table {
    pub(crate) heap: u64,
    pub(crate) requested: usize,
    pub(crate) rows: Vec<[u64; 10]>,
    pub(crate) source: &'static str,
    pub(crate) publish_ns: u64,
    pub(crate) observed: bool,
    pub(crate) native_hits: usize,
}

impl Capture {
    pub(super) fn requested() -> Option<RefCell<Self>> {
        crate::asked_for!("XORCIST_BINDLESS_RESIDENCY_TRACE").then(RefCell::default)
    }

    fn stage(&mut self, reads: Option<&[HeapRead]>, effects: bool) {
        // Missing plan, selector operands, non-sparse operands, varying
        // indices, longest selector chain, and writes or undeclared access.
        let mut stage = [0, 0, 0, 0, 0, usize::from(effects)];
        if let Some(reads) = reads {
            for read in reads.iter().filter(|read| read.selector_rounds(true) > 0) {
                stage[1] += 1;
                stage[2] += usize::from(!read.sparse);
                stage[3] += usize::from(read.index.dependency() == IndexDependency::BoundedVarying);
                stage[4] = stage[4].max(read.selector_rounds(true));
            }
        } else {
            stage[0] = 1;
        }
        self.stages.push(stage);
    }
}

impl Guard {
    pub(crate) fn captures_residency(&self) -> bool { self.residency.is_some() }

    pub(crate) fn capture_residency_stage(&self, reads: Option<&[HeapRead]>, effects: bool) {
        if let Some(capture) = &self.residency { capture.borrow_mut().stage(reads, effects); }
    }

    pub(crate) fn capture_residency_table(&self, table: Table) {
        if let Some(capture) = &self.residency { capture.borrow_mut().tables.push(table); }
    }

    pub(crate) fn report_residency(&self, prefix: u64) {
        let Some(capture) = &self.residency else { return };
        let capture = capture.borrow();
        let frame = crate::frame::current();
        let native_hits = capture.tables.iter().map(|table| table.native_hits).sum::<usize>();
        tracing::info!(target: "xorcist_gpu::bindless_residency", prefix, frame,
            stages = ?capture.stages, table_count = capture.tables.len(), native_hits, "retired descriptor demand");
        for (ordinal, table) in capture.tables.iter().enumerate() {
            tracing::info!(target: "xorcist_gpu::bindless_residency", prefix, ordinal, heap = table.heap,
                requested = table.requested, source = table.source, publish_ns = table.publish_ns,
                observed = table.observed, native_hits = table.native_hits, rows = ?table.rows, "retained descriptor rows");
        }
    }
}
