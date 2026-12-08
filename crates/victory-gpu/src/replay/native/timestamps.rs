use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use anyhow::{Context, Result, ensure};
use windows::Win32::Graphics::Direct3D12::*;

use crate::replay::queue_trace::{Op, Trace};
use crate::replay::wire::{Cmd, QueryHeap};

pub(super) struct TimestampPlan {
    heaps: BTreeMap<u32, u32>,
    pub sinks: BTreeMap<u32, Vec<Span>>,
}

pub(super) struct Span {
    pub queue: u32,
    pub bytes: Range<u64>,
}

impl TimestampPlan {
    /// Archive entry has no initialized query slots. Keep each slot and
    /// output range on its issuing queue so FIFO proves the clock domain.
    pub fn new(
        declarations: &[QueryHeap],
        trace: &Trace,
        batches: &[Vec<Vec<Cmd>>],
    ) -> Result<Self> {
        let declared = declarations.iter().map(|heap| (heap.id, heap)).collect::<BTreeMap<_, _>>();
        ensure!(declared.len() == declarations.len(), "duplicate native query heap identity");
        let mut plan = Self { heaps: BTreeMap::new(), sinks: BTreeMap::new() };
        let mut issued = BTreeMap::<(u32, u32), u32>::new();
        for event in &trace.events {
            let Op::Execute { batch: Some(batch), .. } = event.op else { continue };
            let lists = batches.get(batch as usize).context("missing native timestamp batch")?;
            for command in lists.iter().flatten() {
                let (heap, first, count) = match *command {
                    Cmd::EndQuery { heap, index, .. } => (heap, index, 1),
                    Cmd::ResolveQuery { heap, first, count, .. } => (heap, first, count),
                    _ => continue,
                };
                let declaration = declared.get(&heap).with_context(|| format!("missing query heap {heap}"))?;
                ensure!(declaration.kind == D3D12_QUERY_HEAP_TYPE_TIMESTAMP.0
                    && count != 0 && first.checked_add(count).is_some_and(|end| end <= declaration.count),
                    "invalid timestamp heap or slot range in heap {heap}");
                plan.heaps.insert(heap, declaration.count);
                if matches!(command, Cmd::EndQuery { .. }) {
                    ensure!(issued.insert((heap, first), event.queue).is_none_or(|queue| queue == event.queue),
                        "timestamp slot {heap}:{first} was issued on different queues");
                    continue;
                }
                ensure!(issued.range((heap, first)..(heap, first + count))
                    .filter(|&(_, &queue)| queue == event.queue).count() == count as usize,
                    "timestamp resolve uses unissued or foreign-queue slots in heap {heap}, range {first}..{}", first + count);
                let Cmd::ResolveQuery { dst, at, .. } = *command else { unreachable!() };
                let end = at.checked_add(8 * u64::from(count)).context("timestamp resolve range overflows")?;
                plan.sinks.entry(dst).or_default().push(Span { queue: event.queue, bytes: at..end });
            }
        }
        for (&id, spans) in &mut plan.sinks {
            spans.sort_unstable_by_key(|span| span.bytes.start);
            let mut merged: Vec<Span> = Vec::new();
            for span in spans.drain(..) {
                if let Some(last) = merged.last_mut()
                    && last.bytes.end >= span.bytes.start
                {
                    if last.queue == span.queue {
                        last.bytes.end = last.bytes.end.max(span.bytes.end);
                        continue;
                    }
                    ensure!(last.bytes.end == span.bytes.start,
                        "timestamp readback {id} has overlapping queue clock domains");
                }
                merged.push(span);
            }
            *spans = merged;
        }
        Ok(plan)
    }

    pub fn queues(&self) -> BTreeSet<u32> {
        self.sinks.values().flatten().map(|span| span.queue).collect()
    }

    pub fn materialize(&self, device: &ID3D12Device) -> Result<BTreeMap<u32, ID3D12QueryHeap>> {
        self.heaps.iter().map(|(&id, &count)| {
            let mut heap = None;
            // SAFETY: native validation proved the TIMESTAMP heap type and all referenced slot ranges.
            unsafe {
                device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: count, NodeMask: 0,
                }, &mut heap)?;
            }
            Ok((id, heap.context("D3D12 returned no timestamp query heap")?))
        }).collect()
    }
}
