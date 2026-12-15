//! Queue order and fence dependencies for closed, independently replayable workloads.
//!
//! D3D12 queue Wait enqueues a GPU-side predicate. Its producer may be issued
//! later by the CPU on a different queue. Never replace it with a CPU wait.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::gpu::Worker;

use super::wire::{Bad, Dec, Wire};

const MAGIC: [u8; 8] = *b"VICQUE01";
pub(super) const FILE: &str = "queues.bin";
const HOST_QUEUE: u32 = u32::MAX;
const HOST_KIND: i32 = -1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Event {
    pub queue: u32,
    pub kind: i32,
    pub op: Op,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Op {
    Execute { batch: Option<u32>, lists: u32 },
    Wait { fence: u32, value: u64 },
    /// The issuer had already observed this completion before a CPU queue call.
    ObservedCompletion { fence: u32, value: u64 },
    Signal { fence: u32, value: u64 },
    HostSignal { fence: u32, value: u64 },
    UpdateTiles {
        resource: u32,
        heap: u32,
        regions: u32,
        starts: Option<Vec<[u32; 4]>>,
        sizes: Option<Vec<[u32; 5]>>,
        ranges: u32,
        range_flags: Option<Vec<i32>>,
        offsets: Option<Vec<u32>>,
        counts: Option<Vec<u32>>,
        flags: i32,
    },
    CopyTiles {
        dst: u32,
        dst_start: [u32; 4],
        src: u32,
        src_start: [u32; 4],
        size: [u32; 5],
        flags: i32,
    },
}

impl Op {
    pub(super) fn maps_tiles(&self) -> bool {
        matches!(self, Self::UpdateTiles { .. } | Self::CopyTiles { .. })
    }
}

impl Event {
    pub(super) fn host_signal(fence: u32, value: u64) -> Self {
        Self { queue: HOST_QUEUE, kind: HOST_KIND, op: Op::HostSignal { fence, value } }
    }
}

impl Wire for Event {
    fn put(&self, out: &mut Vec<u8>) {
        self.queue.put(out);
        self.kind.put(out);
        match &self.op {
            Op::Execute { batch, lists } => {
                0u8.put(out);
                batch.put(out);
                lists.put(out);
            }
            Op::Wait { fence, value } | Op::Signal { fence, value } | Op::HostSignal { fence, value }
            | Op::ObservedCompletion { fence, value } => {
                let tag: u8 = match self.op {
                    Op::Wait { .. } => 1,
                    Op::Signal { .. } => 2,
                    Op::HostSignal { .. } => 3,
                    Op::ObservedCompletion { .. } => 6,
                    _ => unreachable!(),
                };
                tag.put(out);
                fence.put(out);
                value.put(out);
            }
            Op::UpdateTiles { resource, heap, regions, starts, sizes, ranges, range_flags, offsets, counts, flags } => {
                4u8.put(out);
                resource.put(out);
                heap.put(out);
                regions.put(out);
                starts.put(out);
                sizes.put(out);
                ranges.put(out);
                range_flags.put(out);
                offsets.put(out);
                counts.put(out);
                flags.put(out);
            }
            Op::CopyTiles { dst, dst_start, src, src_start, size, flags } => {
                5u8.put(out);
                dst.put(out);
                dst_start.put(out);
                src.put(out);
                src_start.put(out);
                size.put(out);
                flags.put(out);
            }
        }
    }

    fn get(from: &mut Dec) -> Result<Self, Bad> {
        let queue = u32::get(from)?;
        let kind = i32::get(from)?;
        let op = match u8::get(from)? {
            0 => Op::Execute {
                batch: Option::get(from)?,
                lists: u32::get(from)?,
            },
            tag @ (1..=3 | 6) => {
                let fence = u32::get(from)?;
                let value = u64::get(from)?;
                match tag {
                    1 => Op::Wait { fence, value },
                    2 => Op::Signal { fence, value },
                    3 => Op::HostSignal { fence, value },
                    _ => Op::ObservedCompletion { fence, value },
                }
            }
            4 => Op::UpdateTiles {
                resource: u32::get(from)?, heap: u32::get(from)?, regions: u32::get(from)?,
                starts: Option::get(from)?, sizes: Option::get(from)?, ranges: u32::get(from)?,
                range_flags: Option::get(from)?, offsets: Option::get(from)?, counts: Option::get(from)?,
                flags: i32::get(from)?,
            },
            5 => Op::CopyTiles {
                dst: u32::get(from)?, dst_start: <[u32; 4]>::get(from)?,
                src: u32::get(from)?, src_start: <[u32; 4]>::get(from)?,
                size: <[u32; 5]>::get(from)?, flags: i32::get(from)?,
            },
            _ => return Err(Bad("unknown queue operation")),
        };
        Ok(Self { queue, kind, op })
    }
}

/// A capture can retain facts even where batch contents or fence starting
/// state were not captured. Only a validated closed graph permits replay.
#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct Trace {
    pub frame_hash: Option<[u8; 32]>,
    pub events: Vec<Event>,
    pub initial_fences: Vec<(u32, u64)>,
    pub gaps: Vec<String>,
    /// Reservation id, resource tile, physical heap id, heap tile.
    pub initial_tiles: Vec<[u32; 4]>,
    /// Expected outputs of recorded split-backing mirrors, by readback id.
    pub mirror_hashes: Vec<(u32, [u8; 32])>,
    /// Execute batch, private UPLOAD resource, and its exact bytes at submission.
    pub detile_metadata: Vec<(u32, u32, Vec<u8>)>,
    /// Device-local scratch owned by a captured detile recording.
    pub detile_scratch: Vec<u32>,
    /// Texture representations whose initial texels must come from recorded detile.
    pub detile_textures: Vec<u32>,
    /// Immutable detile layout upload, consuming recorded pipeline, and payload digest.
    pub immutable_layouts: Vec<(u32, u32, [u8; 32])>,
    /// Scratch resource, immutable layout resource and whether this is a retile input.
    pub layout_scratch: Vec<(u32, u32, bool)>,
}

impl Trace {
    pub fn write(&self, folder: &Path) -> std::io::Result<()> {
        let mut bytes = MAGIC.to_vec();
        self.frame_hash.put(&mut bytes);
        self.events.put(&mut bytes);
        self.initial_fences.put(&mut bytes);
        self.gaps.put(&mut bytes);
        let layouts = !self.immutable_layouts.is_empty() || !self.layout_scratch.is_empty();
        let detile = !self.detile_metadata.is_empty() || !self.detile_scratch.is_empty() || !self.detile_textures.is_empty() || layouts;
        if !self.initial_tiles.is_empty() || !self.mirror_hashes.is_empty() || detile {
            self.initial_tiles.put(&mut bytes);
        }
        if !self.mirror_hashes.is_empty() || detile {
            self.mirror_hashes.put(&mut bytes);
        }
        if detile {
            self.detile_metadata.put(&mut bytes);
        }
        if !self.detile_scratch.is_empty() || !self.detile_textures.is_empty() || layouts {
            self.detile_scratch.put(&mut bytes);
        }
        if !self.detile_textures.is_empty() || layouts {
            self.detile_textures.put(&mut bytes);
        }
        if layouts {
            self.immutable_layouts.put(&mut bytes);
        }
        if !self.layout_scratch.is_empty() {
            self.layout_scratch.put(&mut bytes);
        }
        std::fs::write(folder.join(FILE), bytes)
    }

    pub fn read(folder: &Path) -> Result<Self> {
        let bytes = std::fs::read(folder.join(FILE))?;
        let mut from = Dec::new(&bytes);
        ensure!(from.take(8)? == MAGIC, "unrecognized queue trace");
        let trace = Self {
            frame_hash: Option::get(&mut from)?,
            events: Vec::get(&mut from)?,
            initial_fences: Vec::get(&mut from)?,
            gaps: Vec::get(&mut from)?,
            initial_tiles: if from.remaining() == 0 { Vec::new() } else { Vec::get(&mut from)? },
            mirror_hashes: if from.remaining() == 0 { Vec::new() } else { Vec::get(&mut from)? },
            detile_metadata: if from.remaining() == 0 { Vec::new() } else { Vec::get(&mut from)? },
            detile_scratch: if from.remaining() == 0 { Vec::new() } else { Vec::get(&mut from)? },
            detile_textures: if from.remaining() == 0 { Vec::new() } else { Vec::get(&mut from)? },
            immutable_layouts: if from.remaining() == 0 { Vec::new() } else { Vec::get(&mut from)? },
            layout_scratch: if from.remaining() == 0 { Vec::new() } else { Vec::get(&mut from)? },
        };
        ensure!(from.remaining() == 0, "bytes after queue trace");
        Ok(trace)
    }

    pub fn bind_frame(&self, hash: [u8; 32]) -> Result<()> {
        ensure!(
            self.frame_hash == Some(hash),
            "queue trace belongs to another frame payload"
        );
        Ok(())
    }

    /// Build predecessor edges once. The supported fence model has known
    /// initial values and one monotone CPU or GPU producer per fence. Other legal
    /// D3D12 timelines need more observations before their waits can be resolved.
    pub fn validate(&self, batches: &[usize]) -> Result<Vec<Vec<usize>>> {
        ensure!(
            self.gaps.is_empty(),
            "capture coverage gaps: {}",
            self.gaps.join("; ")
        );
        let initial: BTreeMap<_, _> = self.initial_fences.iter().copied().collect();
        ensure!(
            initial.len() == self.initial_fences.len(),
            "duplicate initial fence identity"
        );
        let mut prev = BTreeMap::new();
        let mut signals: BTreeMap<u32, (u32, Vec<(u64, usize)>)> = BTreeMap::new();
        let mut seen_batches = BTreeSet::new();
        let mut mapping_observations = BTreeSet::new();
        let mut edges = vec![Vec::new(); self.events.len()];
        for (i, event) in self.events.iter().enumerate() {
            if matches!(event.op, Op::HostSignal { .. }) {
                ensure!(event.queue == HOST_QUEUE && event.kind == HOST_KIND,
                    "CPU fence signal has a GPU queue identity");
            } else {
                ensure!(event.queue != HOST_QUEUE && event.kind != HOST_KIND,
                    "GPU operation has a CPU fence identity");
            }
            if let Some((kind, predecessor)) = prev.insert(event.queue, (event.kind, i)) {
                ensure!(kind == event.kind, "queue {} changed type", event.queue);
                edges[i].push(predecessor);
            }
            if matches!(event.op, Op::ObservedCompletion { .. }) {
                mapping_observations.insert(event.queue);
            } else if event.op.maps_tiles() {
                mapping_observations.remove(&event.queue);
            } else if !matches!(event.op, Op::Wait { .. }) {
                ensure!(!mapping_observations.contains(&event.queue),
                    "observed completion on queue {} did not precede a mapping", event.queue);
            }
            match event.op {
                Op::Execute {
                    batch: Some(batch),
                    lists,
                } => {
                    let batch = batch as usize;
                    ensure!(
                        batches.get(batch).copied() == Some(lists as usize),
                        "recorded batch {batch} does not match its Execute"
                    );
                    ensure!(
                        seen_batches.insert(batch),
                        "duplicate Execute for batch {batch}"
                    );
                }
                Op::Execute { batch: None, .. } => {
                    bail!("queue {} has an uncaptured Execute", event.queue)
                }
                Op::Signal { fence, value } | Op::HostSignal { fence, value } => {
                    let start = initial
                        .get(&fence)
                        .ok_or_else(|| anyhow::anyhow!("unknown initial fence {fence}"))?;
                    let (owner, points) = signals
                        .entry(fence)
                        .or_insert_with(|| (event.queue, Vec::new()));
                    ensure!(
                        *owner == event.queue,
                        "fence {fence} has multiple producers"
                    );
                    let prior = points.last().map_or(*start, |&(v, _)| v);
                    ensure!(value >= prior, "non-monotone fence {fence}");
                    points.push((value, i));
                }
                Op::Wait { .. } | Op::ObservedCompletion { .. } | Op::CopyTiles { .. } => {}
                Op::UpdateTiles { regions, ref starts, ref sizes, ranges, ref range_flags, ref offsets, ref counts, .. } => {
                    ensure!(starts.as_ref().is_none_or(|v| v.len() == regions as usize)
                        && sizes.as_ref().is_none_or(|v| v.len() == regions as usize)
                        && range_flags.as_ref().is_none_or(|v| v.len() == ranges as usize)
                        && offsets.as_ref().is_none_or(|v| v.len() == ranges as usize)
                        && counts.as_ref().is_none_or(|v| v.len() == ranges as usize),
                        "tile mapping arrays do not match their recorded counts");
                }
            }
        }
        ensure!(mapping_observations.is_empty(), "observed completion has no captured mapping");
        ensure!(
            seen_batches.len() == batches.len(),
            "submission without a recorded queue"
        );
        for (i, event) in self.events.iter().enumerate() {
            if let Op::Wait { fence, value } | Op::ObservedCompletion { fence, value } = event.op {
                let start = initial
                    .get(&fence)
                    .ok_or_else(|| anyhow::anyhow!("unknown initial fence {fence}"))?;
                if value > *start {
                    let (published, producer) = signals
                        .get(&fence)
                        .and_then(|(_, points)| {
                            points.get(points.partition_point(|&(v, _)| v < value))
                        })
                        .copied()
                        .ok_or_else(|| {
                            anyhow::anyhow!("fence {fence} lacks a producer for value {value}")
                        })?;
                    if matches!(event.op, Op::ObservedCompletion { .. }) {
                        ensure!(published == value && producer < i && self.events[producer].queue != HOST_QUEUE,
                            "observed completion requires its exact prior GPU signal for fence {fence} value {value}");
                    }
                    if !edges[i].contains(&producer) {
                        edges[i].push(producer);
                    }
                }
            }
        }
        topological_order(&edges)?;
        Ok(edges)
    }

    /// Validate the queue graph once before compiling native lists.
    pub(super) fn schedule<'a>(&'a self, list_counts: Vec<usize>) -> Result<NativeSchedule<'a>> {
        ensure!(self.initial_fences.iter().all(|&(_, value)| value != u64::MAX)
            && self.events.iter().all(|event| !matches!(event.op, Op::Wait { value: u64::MAX, .. }
                | Op::ObservedCompletion { value: u64::MAX, .. }
                | Op::Signal { value: u64::MAX, .. } | Op::HostSignal { value: u64::MAX, .. })),
            "native fence value uses the D3D12 device-removed sentinel");
        let edges = self.validate(&list_counts)?;
        let mut kinds = vec![D3D12_COMMAND_LIST_TYPE_DIRECT; list_counts.len()];
        for event in &self.events {
            if matches!(event.op, Op::HostSignal { .. }) {
                continue;
            }
            let kind = D3D12_COMMAND_LIST_TYPE(event.kind);
            ensure!(matches!(kind, D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE | D3D12_COMMAND_LIST_TYPE_COPY),
                "unsupported native queue type {}", kind.0);
            if let Op::Execute { batch: Some(batch), .. } = event.op {
                kinds[batch as usize] = kind;
            }
        }
        Ok(NativeSchedule { trace: self, edges, kinds, list_counts })
    }

    /// Enqueue only after validating the whole graph. The original issue order
    /// is retained, including Wait calls before their producer is issued.
    #[cfg(test)]
    pub fn enqueue(
        &self,
        batches: &[usize],
        mut emit: impl FnMut(Event) -> Result<()>,
    ) -> Result<()> {
        self.validate(batches)?;
        for event in &self.events {
            emit(event.clone())?;
        }
        Ok(())
    }
}

/// Recorded fence predicates that the debug layer must see completed before
/// it validates a mapping call on another queue.
pub(super) type MappingCompletions = BTreeMap<usize, BTreeMap<u32, u64>>;

pub(super) struct NativeSchedule<'a> {
    trace: &'a Trace,
    pub edges: Vec<Vec<usize>>,
    pub kinds: Vec<D3D12_COMMAND_LIST_TYPE>,
    list_counts: Vec<usize>,
}

impl NativeSchedule<'_> {
    fn issue_order(
        &self,
        mapping_completions: &MappingCompletions,
        mut completed: impl FnMut(u32, u64) -> Result<bool>,
        mut wait_completion: impl FnMut(&BTreeMap<u32, u64>) -> Result<()>,
        mut issue: impl FnMut(usize, &Event) -> Result<()>,
    ) -> Result<()> {
        let events = &self.trace.events;
        let mut completions = mapping_completions.clone();
        for (index, event) in events.iter().enumerate() {
            if let Op::ObservedCompletion { fence, value } = event.op {
                completions.entry(index).or_default().insert(fence, value);
            }
        }
        if completions.is_empty() {
            for (index, event) in events.iter().enumerate() {
                issue(index, event)?;
            }
            return Ok(());
        }

        let topological = topological_order(&self.edges)?;
        let mut issued = vec![false; events.len()];
        let mut pending = (0..events.len()).collect::<Vec<_>>();
        while !pending.is_empty() {
            let mut blocked = BTreeSet::new();
            let mut deferred = Vec::new();
            for &index in &pending {
                let event = &events[index];
                if blocked.contains(&event.queue) {
                    deferred.push(index);
                    continue;
                }
                let mut ready = true;
                if let Some(points) = completions.get(&index) {
                    for (&fence, &value) in points {
                        ready &= completed(fence, value)?;
                    }
                }
                if !ready {
                    blocked.insert(event.queue);
                    deferred.push(index);
                    continue;
                }
                if !matches!(event.op, Op::ObservedCompletion { .. }) {
                    issue(index, event)?;
                }
                issued[index] = true;
            }
            if deferred.len() == pending.len() {
                // Include only gates whose transitive producers have been
                // enqueued. A GPU Wait may precede its CPU-side producer.
                let mut enqueued = vec![false; events.len()];
                let mut ready = BTreeMap::<u32, u64>::new();
                let mut newly_ready = false;
                for &index in &topological {
                    if self.edges[index].iter().all(|&parent| enqueued[parent]) {
                        if issued[index] {
                            enqueued[index] = true;
                        } else if let Some(points) = completions.get(&index) {
                            let mut pending = false;
                            for (&fence, &value) in points {
                                if !completed(fence, value)? {
                                    ready.entry(fence).and_modify(|prior| *prior = (*prior).min(value)).or_insert(value);
                                    pending = true;
                                }
                            }
                            newly_ready |= !pending;
                        }
                    }
                }
                if !newly_ready {
                    ensure!(!ready.is_empty(), "blocked replay queue has no reachable completion");
                    wait_completion(&ready)?;
                }
            }
            pending = deferred;
        }
        Ok(())
    }

    /// Native execution of a fully validated, closed workload. Each recorded
    /// queue gets its own host queue even when their types are equal.
    pub(super) fn run(
        &self,
        device: &ID3D12Device,
        batches: &[Vec<Option<ID3D12CommandList>>],
        timestamp_queues: &BTreeSet<u32>,
        debug: bool,
        mapping_completions: &MappingCompletions,
        issue_mapping: impl Fn(usize, &ID3D12CommandQueue),
    ) -> Result<NativeTime> {
        ensure!(batches.iter().map(Vec::len).eq(self.list_counts.iter().copied()),
            "native batch list counts differ from the recording");
        for (batch, &kind) in batches.iter().zip(&self.kinds) {
            for list in batch {
                // SAFETY: this is a live list owned by the caller.
                ensure!(list.as_ref().is_some_and(|list| unsafe { list.GetType() } == kind),
                    "command list type does not match the recorded queue");
            }
        }

        let mut queues = BTreeMap::new();
        let mut fences = BTreeMap::new();
        // SAFETY: all objects belong to this replay device. List payloads and
        // allocators are retained by the caller until all queues have drained.
        unsafe {
            for event in self.trace.events.iter().filter(|event| event.queue != HOST_QUEUE) {
                if let std::collections::btree_map::Entry::Vacant(slot) = queues.entry(event.queue) {
                    let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE(event.kind), ..Default::default()
                    })?;
                    if debug {
                        queue.SetName(&windows::core::HSTRING::from(format!("replay queue {} type {}", event.queue, event.kind)))?;
                    }
                    slot.insert(Worker::new(device, &queue)?);
                }
            }
            for &(id, start) in &self.trace.initial_fences {
                let fence: ID3D12Fence = device.CreateFence(start, D3D12_FENCE_FLAG_NONE)?;
                fences.insert(id, fence);
            }
            let mut timestamp_frequencies = BTreeMap::new();
            for &id in timestamp_queues {
                let frequency = queues[&id].queue.GetTimestampFrequency()?;
                ensure!(frequency != 0, "timestamp frequency for recorded queue {id} is zero");
                timestamp_frequencies.insert(id, frequency);
            }
            let began = std::time::Instant::now();
            let completed = |id, value| {
                let done = fences[&id].GetCompletedValue();
                ensure!(done != u64::MAX, "device removed before replay fence {id} reached {value}");
                Ok(done >= value)
            };
            let no_mapping_completions = MappingCompletions::new();
            let mapping_completions = if debug { mapping_completions } else { &no_mapping_completions };
            self.issue_order(mapping_completions, completed, |ready| {
                if ready.len() == 1 {
                    let (&id, &value) = ready.first_key_value().context("missing replay fence")?;
                    fences[&id].SetEventOnCompletion(value, Default::default())?;
                } else {
                    let device: ID3D12Device1 = device.cast()?;
                    let handles: Vec<_> = ready.keys().map(|id| Some(fences[id].clone())).collect();
                    let values: Vec<_> = ready.values().copied().collect();
                    device.SetEventOnMultipleFenceCompletion(handles.as_ptr(), values.as_ptr(),
                        handles.len().try_into()?, D3D12_MULTIPLE_FENCE_WAIT_FLAG_ANY, Default::default())?;
                }
                for (&id, &value) in ready {
                    if completed(id, value)? { return Ok(()); }
                }
                bail!("replay fence wait returned without a completion")
            }, |index, event| {
                if let Op::HostSignal { fence, value } = event.op {
                    fences[&fence].Signal(value)?;
                    return Ok(());
                }
                let queue = &queues[&event.queue].queue;
                match event.op {
                    Op::Execute { batch: Some(batch), .. } => {
                        let lists = &batches[batch as usize];
                        if !lists.is_empty() {
                            queue.ExecuteCommandLists(lists);
                        }
                    }
                    Op::Wait { fence, value } => queue.Wait(&fences[&fence], value)?,
                    Op::Signal { fence, value } => queue.Signal(&fences[&fence], value)?,
                    Op::HostSignal { .. } => unreachable!("CPU signal was issued without a queue"),
                    Op::ObservedCompletion { .. } => unreachable!("observations are handled at issue admission"),
                    Op::Execute { batch: None, .. } => unreachable!("validated native queue trace"),
                    Op::UpdateTiles { .. } | Op::CopyTiles { .. } => issue_mapping(index, queue),
                }
                Ok(())
            })?;
            let issued = began.elapsed();
            // All producer and consumer commands have been issued already.
            // The drain is for readback and lifetime only, never a guest wait.
            for queue in queues.values_mut() {
                queue.idle()?;
            }
            Ok(NativeTime { queues: queues.len(), issued, completed: began.elapsed(), timestamp_frequencies })
        }
    }

}

pub(super) struct NativeTime {
    pub queues: usize,
    pub issued: std::time::Duration,
    pub completed: std::time::Duration,
    pub timestamp_frequencies: BTreeMap<u32, u64>,
}

pub(super) fn topological_order(edges: &[Vec<usize>]) -> Result<Vec<usize>> {
    let mut successors = vec![Vec::new(); edges.len()];
    let mut remaining: Vec<usize> = edges.iter().map(Vec::len).collect();
    let mut ready = VecDeque::new();
    for (node, predecessors) in edges.iter().enumerate() {
        if predecessors.is_empty() {
            ready.push_back(node);
        }
        for &prior in predecessors {
            successors[prior].push(node);
        }
    }
    let mut order = Vec::with_capacity(edges.len());
    while let Some(node) = ready.pop_front() {
        order.push(node);
        for &next in &successors[node] {
            remaining[next] -= 1;
            if remaining[next] == 0 {
                ready.push_back(next);
            }
        }
    }
    ensure!(order.len() == edges.len(), "cyclic queue/fence dependencies");
    Ok(order)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(queue: u32, op: Op) -> Event {
        Event {
            queue,
            kind: if queue == 1 { 0 } else { 3 },
            op,
        }
    }

    fn mapping(queue: u32) -> Event {
        event(queue, Op::CopyTiles { dst: 1, dst_start: [0; 4], src: 2, src_start: [0; 4], size: [1, 0, 0, 0, 0], flags: 0 })
    }

    #[test]
    fn observed_mapping_completion_holds_only_its_lane() -> Result<()> {
        let trace = Trace {
            initial_fences: vec![(7, 0), (8, 0), (9, 0)],
            events: vec![
                event(3, Op::Wait { fence: 9, value: 1 }),
                event(3, Op::Signal { fence: 7, value: 1 }),
                event(2, Op::ObservedCompletion { fence: 7, value: 1 }),
                mapping(2),
                event(2, Op::Signal { fence: 8, value: 1 }),
                event(1, Op::ObservedCompletion { fence: 8, value: 1 }),
                mapping(1),
                event(4, Op::Signal { fence: 9, value: 1 }),
                event(5, Op::ObservedCompletion { fence: 9, value: 1 }),
                mapping(5),
            ],
            ..Trace::default()
        };
        let path = tempfile::tempdir()?;
        trace.write(path.path())?;
        let trace = Trace::read(path.path())?;
        let mut issue_order = Vec::new();
        let reached = std::cell::RefCell::new(BTreeSet::new());
        let mut waits = Vec::new();
        trace.schedule(vec![])?.issue_order(&MappingCompletions::new(), |fence, _| Ok(reached.borrow().contains(&fence)), |ready| {
            let (&fence, _) = ready.last_key_value().unwrap();
            if waits.is_empty() {
                assert_eq!(ready.keys().copied().collect::<Vec<_>>(), [7, 9]);
            }
            waits.push(fence);
            reached.borrow_mut().insert(fence);
            Ok(())
        }, |index, _| {
            issue_order.push(index);
            Ok(())
        })?;
        assert_eq!(issue_order, [0, 1, 7, 9, 3, 4, 6]);
        assert_eq!(waits, [9, 7, 8]);
        Ok(())
    }

    #[test]
    fn remap_validation_gate_keeps_gpu_waits_and_independent_lanes() -> Result<()> {
        let independent = |queue, kind: D3D12_COMMAND_LIST_TYPE, dst| Event {
            queue,
            kind: kind.0,
            op: Op::CopyTiles { dst, dst_start: [0; 4], src: 2, src_start: [0; 4], size: [1, 0, 0, 0, 0], flags: 0 },
        };
        let trace = Trace {
            initial_fences: vec![(7, 0), (8, 0)],
            events: vec![
                event(2, Op::Wait { fence: 7, value: 1 }),
                mapping(2),
                event(2, Op::Signal { fence: 8, value: 1 }),
                independent(3, D3D12_COMMAND_LIST_TYPE_COMPUTE, 3),
                event(1, Op::Signal { fence: 7, value: 1 }),
                independent(1, D3D12_COMMAND_LIST_TYPE_DIRECT, 4),
            ],
            ..Trace::default()
        };
        let gates = MappingCompletions::from([(1, BTreeMap::from([(7, 1)]))]);
        let reached = std::cell::Cell::new(false);
        let mut issued = Vec::new();
        trace.schedule(vec![])?.issue_order(&gates, |fence, value| {
            assert_eq!((fence, value), (7, 1));
            Ok(reached.get())
        }, |ready| {
            assert_eq!(ready, &BTreeMap::from([(7, 1)]));
            reached.set(true);
            Ok(())
        }, |index, _| {
            assert!(reached.get() || !matches!(index, 1 | 2));
            issued.push(index);
            Ok(())
        })?;
        assert_eq!(issued, [0, 3, 4, 5, 1, 2]);
        Ok(())
    }

    #[test]
    fn observed_mapping_completion_requires_its_prior_signal_and_mapping() {
        let mut trace = Trace {
            initial_fences: vec![(7, 0)],
            events: vec![event(3, Op::Signal { fence: 7, value: 1 }),
                event(2, Op::ObservedCompletion { fence: 7, value: 1 }), mapping(2)],
            ..Trace::default()
        };
        assert_eq!(trace.validate(&[]).unwrap()[2], [1]);
        trace.events[0].op = Op::Signal { fence: 7, value: 2 };
        assert!(trace.validate(&[]).unwrap_err().to_string().contains("exact prior GPU signal"));
        trace.events.swap(0, 1);
        trace.events[1].op = Op::Signal { fence: 7, value: 1 };
        assert!(trace.validate(&[]).unwrap_err().to_string().contains("exact prior GPU signal"));
        trace.events.pop();
        assert!(trace.validate(&[]).unwrap_err().to_string().contains("no captured mapping"));
    }

    #[test]
    fn wait_can_precede_producer_on_cpu_without_reordering_either_queue() {
        let trace = Trace {
            initial_fences: vec![(3, 0)],
            events: vec![
                event(1, Op::Wait { fence: 3, value: 1 }),
                event(
                    1,
                    Op::Execute {
                        batch: Some(0),
                        lists: 1,
                    },
                ),
                event(
                    2,
                    Op::Execute {
                        batch: Some(1),
                        lists: 1,
                    },
                ),
                event(2, Op::Signal { fence: 3, value: 1 }),
            ],
            ..Trace::default()
        };
        assert_eq!(
            trace.validate(&[1, 1]).unwrap(),
            vec![vec![3], vec![0], vec![], vec![2]]
        );
        let mut emitted = Vec::new();
        trace
            .enqueue(&[1, 1], |e| {
                emitted.push(e);
                Ok(())
            })
            .unwrap();
        assert_eq!(emitted, trace.events);
        let folder = tempfile::tempdir().unwrap();
        trace.write(folder.path()).unwrap();
        assert_eq!(Trace::read(folder.path()).unwrap(), trace);
        let bound = Trace {
            frame_hash: Some([32; 32]),
            ..trace
        };
        bound.write(folder.path()).unwrap();
        let recovered = Trace::read(folder.path()).unwrap();
        recovered.bind_frame([32; 32]).unwrap();
        assert!(recovered.bind_frame([33; 32]).is_err());
    }

    #[test]
    fn cycle_missing_batches_and_unknown_fences_fail_before_submission() {
        let mut trace = Trace {
            initial_fences: vec![(3, 0)],
            events: vec![
                event(1, Op::Wait { fence: 3, value: 1 }),
                event(1, Op::Signal { fence: 3, value: 1 }),
            ],
            ..Trace::default()
        };
        let never = |_| panic!("invalid graph called the GPU");
        assert!(
            trace
                .enqueue(&[], never)
                .unwrap_err()
                .to_string()
                .contains("cyclic")
        );
        trace.events.pop();
        assert!(
            trace
                .enqueue(&[], never)
                .unwrap_err()
                .to_string()
                .contains("lacks a producer")
        );
        trace.initial_fences.clear();
        assert!(
            trace
                .enqueue(&[], never)
                .unwrap_err()
                .to_string()
                .contains("unknown initial")
        );
        trace.events = vec![event(
            1,
            Op::Execute {
                batch: None,
                lists: 1,
            },
        )];
        assert!(
            trace
                .enqueue(&[], never)
                .unwrap_err()
                .to_string()
                .contains("uncaptured")
        );
        trace.events.clear();
        assert!(
            trace
                .enqueue(&[1], never)
                .unwrap_err()
                .to_string()
                .contains("without a recorded queue")
        );
    }

    #[test]
    fn cpu_signal_replays_after_issued_wait_and_has_no_gpu_predecessor() {
        let mut trace = Trace {
            initial_fences: vec![(3, 4)],
            events: vec![
                event(1, Op::Wait { fence: 3, value: 5 }),
                event(1, Op::Execute { batch: Some(0), lists: 1 }),
                Event::host_signal(3, 5),
            ],
            ..Trace::default()
        };
        assert_eq!(trace.validate(&[1]).unwrap(), vec![vec![2], vec![0], vec![]]);
        let folder = tempfile::tempdir().unwrap();
        trace.write(folder.path()).unwrap();
        assert_eq!(Trace::read(folder.path()).unwrap(), trace);

        trace.events[2] = Event::host_signal(3, 4);
        assert!(trace.validate(&[1]).unwrap_err().to_string().contains("lacks a producer"));
        trace.events[2] = Event::host_signal(3, 3);
        assert!(trace.validate(&[1]).unwrap_err().to_string().contains("non-monotone"));
        trace.events[2] = Event::host_signal(3, 5);
        trace.events.push(event(2, Op::Signal { fence: 3, value: 6 }));
        assert!(trace.validate(&[1]).unwrap_err().to_string().contains("multiple producers"));
    }

    #[test]
    #[cfg(windows)]
    fn native_copy_queue_satisfies_wait_enqueued_on_direct_queue() -> Result<()> {
        use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
        use windows::core::Interface;

        // SAFETY: local D3D12 resources and command lists retained until the
        // final fence. Queue waits are issued without blocking the CPU.
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                eprintln!("no D3D12 adapter: skipped");
                return Ok(());
            }
            let device = device.unwrap();
            let make_queue = |kind| {
                device.CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC {
                    Type: kind,
                    ..Default::default()
                })
            };
            let direct = make_queue(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let copy = make_queue(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let data = [73u8; 256];
            let (upload, src) = super::super::gpu::buffer(
                &device,
                D3D12_HEAP_TYPE_UPLOAD,
                256,
                D3D12_RESOURCE_FLAG_NONE,
            )?;
            let (middle, _) = super::super::gpu::buffer(
                &device,
                D3D12_HEAP_TYPE_DEFAULT,
                256,
                D3D12_RESOURCE_FLAG_NONE,
            )?;
            let (readback, dst) = super::super::gpu::buffer(
                &device,
                D3D12_HEAP_TYPE_READBACK,
                256,
                D3D12_RESOURCE_FLAG_NONE,
            )?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), src, data.len());
            let to_gpu: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let from_gpu: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let upload_list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &to_gpu, None)?;
            upload_list.CopyBufferRegion(&middle, 0, &upload, 0, 256);
            upload_list.Close()?;
            let back_list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &from_gpu, None)?;
            back_list.CopyBufferRegion(&readback, 0, &middle, 0, 256);
            back_list.Close()?;
            let native_lists: [ID3D12CommandList; 2] = [back_list.cast()?, upload_list.cast()?];
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let done: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let trace = Trace {
                initial_fences: vec![(3, 0)],
                events: vec![
                    event(1, Op::Wait { fence: 3, value: 1 }),
                    event(
                        1,
                        Op::Execute {
                            batch: Some(0),
                            lists: 1,
                        },
                    ),
                    event(
                        2,
                        Op::Execute {
                            batch: Some(1),
                            lists: 1,
                        },
                    ),
                    event(2, Op::Signal { fence: 3, value: 1 }),
                ],
                ..Trace::default()
            };
            trace.enqueue(&[1, 1], |e| {
                let queue = if e.queue == 1 { &direct } else { &copy };
                match e.op {
                    Op::Execute {
                        batch: Some(batch), ..
                    } => queue.ExecuteCommandLists(&[Some(native_lists[batch as usize].clone())]),
                    Op::Wait { value, .. } => queue.Wait(&fence, value)?,
                    Op::Signal { value, .. } => queue.Signal(&fence, value)?,
                    Op::HostSignal { value, .. } => fence.Signal(value)?,
                    Op::ObservedCompletion { .. } => unreachable!("fixture has no CPU completion observations"),
                    Op::Execute { batch: None, .. } => unreachable!("validated queue trace"),
                    Op::UpdateTiles { .. } | Op::CopyTiles { .. } => unreachable!("fixture has no tile mappings"),
                }
                Ok(())
            })?;
            let completed = CreateEventW(None, false, false, None)?;
            let wait: Result<()> = (|| {
                direct.Signal(&done, 1)?;
                done.SetEventOnCompletion(1, completed)?;
                ensure!(
                    WaitForSingleObject(completed, 5000) == WAIT_OBJECT_0,
                    "queue trace did not complete"
                );
                Ok(())
            })();
            let _ = CloseHandle(completed);
            wait?;
            assert_eq!(std::slice::from_raw_parts(dst, data.len()), data);
        }
        Ok(())
    }

    #[test]
    fn incompatible_fence_histories_are_explicit() {
        let mut trace = Trace {
            initial_fences: vec![(3, 1)],
            events: vec![
                event(1, Op::Signal { fence: 3, value: 2 }),
                event(2, Op::Signal { fence: 3, value: 3 }),
            ],
            ..Trace::default()
        };
        assert!(
            trace
                .validate(&[])
                .unwrap_err()
                .to_string()
                .contains("multiple producers")
        );
        trace.events[1] = event(1, Op::Signal { fence: 3, value: 0 });
        assert!(
            trace
                .validate(&[])
                .unwrap_err()
                .to_string()
                .contains("non-monotone")
        );
    }
}
