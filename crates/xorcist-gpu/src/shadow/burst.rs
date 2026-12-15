//! Allocation provenance for a loading burst (`XORCIST_SHADOW_BURST=1`).
//! The card ledger owns the allocation IDs and their lifetimes. Shadow
//! records describe guest coverage, including aliases in different views.

use std::cell::Cell;
use windows::core::Interface;

#[derive(Clone, Copy, Default)]
pub(crate) struct Source {
    pub(crate) operation: &'static str,
    pub(crate) owner: &'static str,
    pub(crate) address: u64,
    pub(crate) bytes: u64,
}

thread_local! {
    static SOURCE: Cell<Source> = const { Cell::new(Source {
        operation: "other", owner: "", address: 0, bytes: 0,
    }) };
}

pub(crate) fn enabled() -> bool {
    crate::asked_for!("XORCIST_SHADOW_BURST")
}

pub(crate) fn source() -> Source {
    SOURCE.get()
}

pub(crate) struct Scope(Option<Source>);

impl Drop for Scope {
    fn drop(&mut self) {
        if let Some(previous) = self.0 {
            SOURCE.set(previous);
        }
    }
}

pub(crate) fn operation(operation: &'static str) -> Scope {
    Scope(enabled().then(|| SOURCE.replace(Source { operation, ..source() })))
}

pub(super) fn request(owner: &'static str, address: u64, bytes: u64) -> Scope {
    Scope(enabled().then(|| SOURCE.replace(Source { owner, address, bytes, ..source() })))
}

pub(super) fn view(shadow: &super::Shadow, caller: &'static std::panic::Location<'static>) {
    if !enabled() {
        return;
    }
    let Source { operation, owner, address, bytes } = source();
    let id = shadow.id;
    let resource = shadow.buffer.as_raw() as usize;
    let frame = crate::frame::current();
    let (start, span) = shadow.span();
    let sections = crate::inplace::shader_section_runs(start as usize, span as usize);
    tracing::info!(frame, id, resource, operation, owner, request_start = address, request_bytes = bytes,
        start, span, width = shadow.width(), section_map_known = sections.is_some(), %caller, "shadow burst view");
    for (offset, section, physical, bytes) in sections.into_iter().flatten() {
        tracing::info!(id, offset, generation = section.generation(), physical, bytes, "shadow burst section");
    }
    for backing in &shadow.private_backing {
        tracing::info!(id, start = backing.start, end = backing.end, generation = backing.generation, "shadow burst private");
    }
}
