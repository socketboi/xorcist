//! Independent guest GPU mappings for explicitly provisioned native buffers.
//! CPU mappings live with their backing and never change when the GPU VA does.
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use crate::memory_content::HtileWrite;

#[cfg(test)]
pub(crate) mod measurements {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    pub(super) static UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);
    pub(super) static MIRROR_BYTES: AtomicU64 = AtomicU64::new(0);
    pub(super) static COPIES: AtomicU64 = AtomicU64::new(0);
    pub(super) static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
    pub(super) static PREPARATION_NS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static HOST_FENCE_WAITS: AtomicU64 = AtomicU64::new(0);
    pub(super) static COMPUTE_PREPARE_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static COMPUTE_BINDINGS_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static COMPUTE_WAIT_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static COMPUTE_REFRESH_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static COMPUTE_UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);
    pub(super) static COMPUTE_MIRROR_BYTES: AtomicU64 = AtomicU64::new(0);
    pub(crate) static COMPUTE_RECORDING_WAITS: AtomicU64 = AtomicU64::new(0);

    pub(crate) fn snapshot() -> [u64; 6] {
        [&UPLOAD_BYTES, &MIRROR_BYTES, &COPIES, &ALLOCATIONS, &PREPARATION_NS, &HOST_FENCE_WAITS]
            .map(|counter| counter.load(Relaxed))
    }

    pub(crate) fn compute_snapshot() -> [u64; 6] {
        [&COMPUTE_PREPARE_NS, &COMPUTE_BINDINGS_NS, &COMPUTE_WAIT_NS, &COMPUTE_REFRESH_NS,
            &COMPUTE_UPLOAD_BYTES, &COMPUTE_MIRROR_BYTES].map(|counter| counter.load(Relaxed))
    }
}
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

use crate::object::{E_INVALIDARG, HRESULT};
use crate::pagebuf::TILE;
use crate::resource::{PageMapping, PageSource};

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// One storage allocation. CPU writes through its permanent view and GPU
/// mappings can refer to the same storage. A remap never advances content.
pub(crate) struct Backing {
    _residency: Option<crate::residency::trace::Hold>,
    generation: u64,
    content: Arc<crate::memory_content::Content>,
    heap: ID3D12Heap,
    cpu: Option<(ID3D12Resource, usize)>,
    producers: Mutex<VecDeque<(ProducerFence, std::ops::Range<u64>)>>,
    tiles: Arc<PhysicalOrders>,
    ordinary: Option<OrdinaryPage>,
}

struct OrdinaryPage {
    section: crate::inplace::SectionIdentity,
    offset: u64,
    aliases_generation: Arc<AtomicU64>,
    source: crate::inplace::Placed,
    sent: Mutex<Option<OrdinaryStamp>>,
}

struct OrdinaryStamp {
    aliases_generation: u64,
    content: u64,
    observed: Vec<(usize, u64)>,
}

impl Backing {
    fn external_writes(&self) -> u64 {
        self.ordinary.as_ref().and_then(|page| self.tiles.get(page.offset))
            .map_or(0, |order| lock(&order).external_writes)
    }

    fn note_external_write(&self) {
        if let Some(page) = &self.ordinary {
            let tile = self.tiles.at(page.offset);
            let mut order = lock(&tile);
            order.external_writes = order.external_writes.checked_add(1)
                .expect("section producer generation exhausted");
        }
    }

    fn tile_offset(&self, index: u32) -> u64 {
        self.ordinary.as_ref().map_or_else(|| u64::from(index) * TILE, |page| page.offset)
    }

    fn refreshing(&self, index: u32) -> bool {
        self.ordinary.is_some() && self.tiles.get(self.tile_offset(index)).is_some_and(|order| lock(&order).refreshing)
    }

    pub(crate) fn ordinary(
        device: &ID3D12Device,
        section: crate::inplace::SectionIdentity,
        offset: u64,
        content: Arc<crate::memory_content::Content>,
        aliases_generation: Arc<AtomicU64>,
        tiles: Arc<PhysicalOrders>,
        source: crate::inplace::Placed,
    ) -> windows::core::Result<Arc<Self>> {
        // One heap of 64 KiB for the page. A device-local one costs 250 KB of video memory
        // on a Radeon 780M, a heap in the PC's memory its own 64 KiB (1,000 of each:
        // `pagebuf::tests::small_heaps_cost_more_video_memory_than_their_size`), and where the
        // card and the CPU share one memory pool the card's memory is the PC's memory anyway.
        // The native capture fixture owns a device without a runtime Host.
        // Initialising the Host here could enable the debug layer after
        // device creation, removing the caller's live device.
        let (unified, _) = crate::host::query_memory_architecture(device)?;
        let heap = crate::pagebuf::tile_heap(device, !unified, TILE)?;
        crate::cardledger::heap(&heap, crate::cardledger::Kind::Shared);
        crate::cardledger::shared_use(&heap, crate::cardledger::Use::PageTile);
        #[cfg(test)]
        measurements::ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        Ok(Arc::new(Self {
            _residency: crate::residency::trace::ORDINARY_BACKING.hold(TILE),
            generation: section.generation(),
            content,
            heap,
            cpu: None,
            producers: Mutex::default(),
            tiles,
            ordinary: Some(OrdinaryPage { section, offset, aliases_generation, source, sent: Mutex::default() }),
        }))
    }

    fn publish_finished(&self, producers: &mut VecDeque<(ProducerFence, std::ops::Range<u64>)>) {
        if self.ordinary.is_some() {
            return;
        }
        let (_, finished) = crate::host::submissions();
        publish_completed_ranges(producers, |fence| fence.complete(finished), |range| {
            self.content.publish(range, true).expect("GPU producer writes inside the backing");
        });
    }

    fn tile_generation(&self, index: u32) -> u64 {
        let mut producers = lock(&self.producers);
        self.publish_finished(&mut producers);
        let first = self.tile_offset(index);
        self.content.latest(first..first + TILE).expect("mapped tile is inside its backing").generation
    }

    fn publish_split(&self, completed: impl FnOnce(&VecDeque<(ProducerFence, std::ops::Range<u64>)>) -> usize) {
        let ordinary = self.ordinary.as_ref().expect("split publication needs an imported RAM backing");
        let mut producers = lock(&self.producers);
        let count = completed(&producers);
        // Keep the journal locked until both the content stamp and alias
        // observation are visible to a publisher on another queue.
        for (fence, range) in producers.drain(..count) {
            let htile = match fence { ProducerFence::Direct(_, value) => value, _ => None };
            let generation = self.content.publish_write(range.clone(), true, htile).expect("GPU copy lies within the physical section");
            let spans = crate::inplace::views_of_section(ordinary.section, range.start, (range.end - range.start) as usize);
            let mut pages: Vec<_> = spans.iter().flat_map(|&(at, bytes)| (at >> 12)..(at + bytes).div_ceil(4096)).collect();
            pages.sort_unstable();
            pages.dedup();
            let (notice, previous) = crate::watch::landed_beside(&pages, &spans);
            if let Some(sent) = lock(&ordinary.sent).as_mut() {
                let (_, changes) = self.content.changes(ordinary.offset..ordinary.offset + TILE, sent.content);
                if changes.iter().all(|change| range.start <= change.start && change.end <= range.end) {
                    sent.content = sent.content.max(generation);
                }
                for (alias, observed) in &mut sent.observed {
                    let block = *alias / TILE as usize;
                    if let Ok(index) = previous.binary_search_by_key(&block, |&(block, _)| block)
                        && previous[index].1 <= *observed
                    {
                        *observed = (*observed).max(notice);
                    }
                }
            }
        }
    }

    fn refresh_ranges(&self, page: &OrdinaryPage) -> Vec<std::ops::Range<u64>> {
        let mut sent = lock(&page.sent);
        let aliases_generation = page.aliases_generation.load(Ordering::Acquire);
        let mut aliases = crate::inplace::cpu_aliases_for_page(page.section, page.offset);
        aliases.sort_unstable();
        let previous = sent.as_ref();
        let mut whole_tile = previous.is_none_or(|old| old.aliases_generation != aliases_generation);
        let mut observed = Vec::with_capacity(aliases.len());
        let mut raw = false;
        for alias in aliases {
            let known = previous.and_then(|old| old.observed.binary_search_by_key(&alias, |&(address, _)| address)
                .ok().map(|i| old.observed[i].1)).unwrap_or(0);
            if let Some((epoch, changed)) = crate::watch::writes_since(alias, alias + TILE as usize, true, known) {
                raw |= changed;
                observed.push((alias, epoch));
            } else {
                whole_tile = true;
            }
        }
        let physical = page.offset..page.offset + TILE;
        // A new alias topology or an unavailable write journal makes
        // even an apparently unchanged physical range unverified.
        if raw || (whole_tile && previous.is_some()) {
            self.content.publish(physical.clone(), false).unwrap();
        }
        let (content, mut ranges) = self.content.changes(physical.clone(), previous.map_or(0, |old| old.content));
        if whole_tile {
            ranges.clear();
            ranges.push(physical);
        }
        *sent = Some(OrdinaryStamp { aliases_generation, content, observed });
        ranges
    }
}

/// Publish completed producers in physical-range order. An unfinished
/// producer delays only overlaps, including dependencies through an
/// intervening producer that is itself waiting to publish.
fn publish_completed_ranges<T>(
    pending: &mut VecDeque<(T, std::ops::Range<u64>)>,
    mut completed: impl FnMut(&T) -> bool,
    mut publish: impl FnMut(std::ops::Range<u64>),
) {
    while pending.front().is_some_and(|(fence, _)| completed(fence)) {
        let (_, range) = pending.pop_front().unwrap();
        publish(range);
    }
    if pending.len() < 2 {
        return;
    }
    let mut blocked = BTreeMap::<u64, u64>::new();
    pending.retain(|(fence, range)| {
        let overlaps = blocked.range(..range.end).next_back().is_some_and(|(_, &end)| end > range.start);
        if !blocked.is_empty() && !overlaps && completed(fence) {
            publish(range.clone());
            return false;
        }
        let start = blocked.range(..=range.start).next_back()
            .filter(|&(_, &end)| end >= range.start).map_or(range.start, |(&start, _)| start);
        let end = blocked.range(start..=range.end).next_back().map_or(range.end, |(_, &end)| range.end.max(end));
        while let Some((&key, _)) = blocked.range(start..=range.end).next() {
            blocked.remove(&key);
        }
        blocked.insert(start, end);
        true
    });
}

impl Drop for Backing {
    fn drop(&mut self) {
        // SAFETY: this resource's mapping was made once at pool creation.
        if let Some((view, _)) = &self.cpu {
            unsafe { view.Unmap(0, None) };
        }
    }
}

#[derive(Clone)]
struct Page {
    backing: Arc<Backing>,
    index: u32,
}

#[derive(Clone, Default)]
struct Mapping {
    generation: u64,
    page: Option<Page>,
    /// Visibility of this tile mapping, independently of later uses of the reservation.
    ready: Option<Arc<QueuePoint>>,
}

enum Storage {
    Pool(Arc<Backing>),
    PrivateShadow {
        shadow: Arc<crate::shadow::Shadow>,
        registration: Box<u8>,
    },
    Buffer {
        native: ID3D12Resource,
        mappings: Arc<Mutex<Vec<Mapping>>>,
        unordered: bool,
        ordinary: AtomicBool,
    },
}

pub struct Region {
    address: u64,
    size: u64,
    storage: Storage,
    order: Mutex<BindingOrder>,
    /// X1 over an ordinary CPU mapping names the physical run it was
    /// placed on. Independent GPU VA reservations select pages separately.
    section: Option<Vec<(crate::inplace::SectionIdentity, u64, usize)>>,
}

#[derive(Debug, Default)]
pub(crate) struct BindingOrder {
    preparing_direct: bool,
    /// The reserved Compute producer is examining CPU dirty ranges for
    /// this physical tile. Later consumers must take their snapshots after it.
    refreshing: bool,
    last: Option<QueuePoint>,
    /// A later read or remap may replace `last` without restoring an
    /// earlier Direct DSV after a native Compute or Copy write.
    external_writes: u64,
}

pub(crate) fn texture_ordered_on(texture: &crate::resource::HostTexture, queue: &ID3D12CommandQueue) -> bool {
    lock(&texture.queue_order).last.as_ref().is_none_or(|point| point.queue.as_raw() == queue.as_raw())
}

#[derive(Clone, Debug)]
struct QueuePoint {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: u64,
}

/// Submission order for each physical page in an XMem section or GPU pool.
/// Texture representations and ordinary tiles (device-local, or the PC's memory where the card shares it) can share these entries.
#[derive(Debug, Default)]
pub(crate) struct PhysicalOrders(Mutex<BTreeMap<u64, Arc<Mutex<BindingOrder>>>>);

impl PhysicalOrders {
    fn get(&self, offset: u64) -> Option<Arc<Mutex<BindingOrder>>> {
        lock(&self.0).get(&offset).cloned()
    }

    pub(crate) fn at(&self, offset: u64) -> Arc<Mutex<BindingOrder>> {
        lock(&self.0).entry(offset).or_default().clone()
    }
}

/// A native AS has fixed backing for its recording, but another Execute
/// can rewrite that backing. Readers can overlap each other. Only a later
/// writer waits for the readers of this exact generation.
#[derive(Default)]
pub(crate) struct AccelerationOrder {
    preparing: bool,
    producer: Option<QueuePoint>,
    readers: BTreeMap<usize, QueuePoint>,
}

/// Last native execution of one immutable command list. D3D12 validates
/// concurrent Execute on the CPU, so this is separate from backing hazards.
#[derive(Default)]
pub(crate) struct ComputeRecordingOrder(Mutex<Option<QueuePoint>>);

#[derive(Clone)]
enum ProducerFence {
    Direct(u64, Option<HtileWrite>),
    Native(QueuePoint),
}

impl ProducerFence {
    fn complete(&self, direct: u64) -> bool {
        match self {
            Self::Direct(submission, _) => *submission <= direct,
            Self::Native(point) => point.complete(),
        }
    }
}

pub(crate) struct DirectUses {
    regions: Vec<Arc<Region>>,
    textures: BTreeMap<u64, Arc<crate::resource::HostTexture>>,
    aliases: AliasOrders,
    tiles: PhysicalTiles,
    accelerations: BTreeMap<usize, DirectAcceleration>,
    acceleration_waits: BTreeMap<usize, Vec<QueuePoint>>,
    waited: BTreeMap<usize, u64>,
    reserved: bool,
}

struct DirectAcceleration {
    generation: Arc<crate::hwrt::HostAs>,
    read: bool,
    write: bool,
}

pub(crate) type AliasOrders = BTreeMap<usize, Arc<Mutex<BindingOrder>>>;

impl DirectUses {
    pub(crate) fn texture_aliases(textures: &[Arc<crate::resource::HostTexture>]) -> AliasOrders {
        textures.iter().filter_map(|texture| texture.aliased_rt.as_ref()).flat_map(crate::alias_rt::queue_bindings)
            .map(|order| (Arc::as_ptr(&order) as usize, order)).collect()
    }

    /// Resolve all resource ranges together before mutable submit work. A
    /// failed admission has no ownership or queue side effects.
    pub(crate) fn try_reserve(
        reads: &[&GpuRead],
        accelerations: &[&Arc<crate::hwrt::HostAs>],
        textures: &[Arc<crate::resource::HostTexture>],
        aliases: &AliasOrders,
    ) -> Option<Self> {
        let mut uses = Self {
            regions: Vec::new(), textures: BTreeMap::new(), aliases: AliasOrders::new(),
            tiles: PhysicalTiles::new(), accelerations: BTreeMap::new(), acceleration_waits: BTreeMap::new(),
            waited: BTreeMap::new(), reserved: false,
        };
        if reads.is_empty() && accelerations.is_empty() && textures.is_empty() {
            uses.reserved = true;
            return Some(uses);
        }
        let _publication = lock(&BINDINGS);
        if accelerations.iter().any(|generation| lock(&generation.order).preparing)
            || aliases.values().any(|order| lock(order).refreshing)
        {
            return None;
        }
        for read in reads {
            if !uses.regions.iter().any(|region| Arc::ptr_eq(region, &read.target)) {
                uses.regions.push(read.target.clone());
            }
            let Storage::Buffer { mappings, .. } = &read.target.storage else { continue };
            for page in lock(mappings)[read.tiles()].iter().filter_map(|mapping| mapping.page.as_ref()) {
                let offset = page.backing.tile_offset(page.index);
                let key = (Arc::as_ptr(&page.backing) as usize, offset);
                if let std::collections::btree_map::Entry::Vacant(slot) = uses.tiles.entry(key) {
                    if page.backing.refreshing(page.index) {
                        return None;
                    }
                    slot.insert(page.backing.clone());
                }
            }
        }
        for region in &uses.regions {
            let mut order = lock(&region.order);
            assert!(!order.preparing_direct, "concurrent preparation on Direct");
            order.preparing_direct = true;
        }
        for (&(_, offset), backing) in &uses.tiles {
            lock(&backing.tiles.at(offset)).preparing_direct = true;
        }
        for texture in textures {
            lock(&texture.queue_order).preparing_direct = true;
            uses.textures.insert(texture.serial, texture.clone());
        }
        for order in aliases.values() {
            lock(order).preparing_direct = true;
        }
        uses.aliases.clone_from(aliases);
        for &generation in accelerations {
            if let std::collections::btree_map::Entry::Vacant(slot) = uses.accelerations.entry(Arc::as_ptr(generation) as usize) {
                lock(&generation.order).preparing = true;
                slot.insert(DirectAcceleration { generation: generation.clone(), read: false, write: false });
            }
        }
        uses.reserved = true;
        Some(uses)
    }

    /// Wait without either the Host commit or a partial ledger reservation.
    pub(crate) fn wait_for_resources(reads: &[&GpuRead], accelerations: &[&Arc<crate::hwrt::HostAs>], aliases: &AliasOrders) {
        let mut publication = lock(&BINDINGS);
        while reads.iter().any(|read| {
            let Storage::Buffer { mappings, .. } = &read.target.storage else { return false };
            lock(mappings)[read.tiles()].iter().any(|mapping| {
                mapping.page.as_ref().is_some_and(|page| page.backing.refreshing(page.index))
            })
        }) || accelerations.iter().any(|generation| lock(&generation.order).preparing)
            || aliases.values().any(|order| lock(order).refreshing)
        {
            #[cfg(test)]
            DIRECT_READ_WAIT.with(|slot| {
                if let Some(notify) = slot.take() {
                    let _ = notify.send(());
                }
            });
            publication = BINDINGS_CHANGED.wait(publication).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Issue native dependencies at the normal submission boundary. The
    /// reservation keeps their mapping and backing identity stable.
    pub(crate) fn order_buffers(&mut self, queue: &ID3D12CommandQueue) -> windows::core::Result<()> {
        for region in &self.regions {
            let last = lock(&region.order).last.clone();
            QueuePoint::wait_once(last.as_ref(), queue, &mut self.waited)?;
        }
        for (&(_, offset), backing) in &self.tiles {
            let last = backing.tiles.get(offset).and_then(|order| lock(&order).last.clone());
            QueuePoint::wait_once(last.as_ref(), queue, &mut self.waited)?;
        }
        Ok(())
    }

    /// Stage the dependencies of a native list that will run. A reused
    /// BLAS never reaches this method and leaves its existing points intact.
    pub(crate) fn plan_acceleration_accesses(&mut self, index: usize, reads: &[Arc<crate::hwrt::HostAs>], writes: &[Arc<crate::hwrt::HostAs>]) {
        for generation in reads {
            let access = self.accelerations.get_mut(&(Arc::as_ptr(generation) as usize)).expect("reserved AS read");
            if !access.read {
                let order = lock(&generation.order);
                let Some(producer) = order.producer.as_ref() else {
                    crate::host::fail(format_args!("native Direct references a Compute TLAS before its producer is issued"));
                };
                self.acceleration_waits.entry(index).or_default().push(producer.clone());
                access.read = true;
            }
        }
        for generation in writes {
            let access = self.accelerations.get_mut(&(Arc::as_ptr(generation) as usize)).expect("reserved AS write");
            if !access.write {
                let order = lock(&generation.order);
                if !order.readers.is_empty() {
                    self.acceleration_waits.entry(index).or_default().extend(order.readers.values().cloned());
                }
                access.write = true;
            }
        }
    }

    /// Wait at the existing Execute boundary of the first batch that uses
    /// the AS. An extra Execute could change implicit state decay for other
    /// resources. `prefix` counts stamps added after this plan was made.
    pub(crate) fn issue_lists(
        &mut self, queue: &ID3D12CommandQueue, lists: &[Option<ID3D12CommandList>],
        range: std::ops::Range<usize>, prefix: usize,
    ) -> windows::core::Result<()> {
        for (&index, points) in self.acceleration_waits.range(range.start.saturating_sub(prefix)..range.end.saturating_sub(prefix)) {
            if !points.iter().any(|point| point.needs_wait(queue, &self.waited)) {
                continue;
            }
            debug_assert!(range.contains(&(index + prefix)));
            #[cfg(all(test, feature = "diagnostics"))]
            DIRECT_AS_BOUNDARY.with(|signal| {
                if let Some(signal) = signal.take() {
                    // SAFETY: the observer retains the test fence until the prefix retires.
                    unsafe { queue.Signal(&signal, 1).unwrap() };
                }
            });
            for point in points {
                QueuePoint::wait_once(Some(point), queue, &mut self.waited)?;
            }
        }
        if !range.is_empty() {
            crate::host::before_send(queue);
            // SAFETY: this is the original batch of live, closed Direct lists.
            unsafe { queue.ExecuteCommandLists(&lists[range]) };
        }
        Ok(())
    }

    pub(crate) fn order_textures(&mut self, queue: &ID3D12CommandQueue) -> windows::core::Result<()> {
        for texture in self.textures.values() {
            crate::alias_rt::register_texture(texture);
            let last = lock(&texture.queue_order).last.clone();
            QueuePoint::wait_once(last.as_ref(), queue, &mut self.waited)?;
        }
        for order in self.aliases.values() {
            let last = lock(order).last.clone();
            QueuePoint::wait_once(last.as_ref(), queue, &mut self.waited)?;
        }
        Ok(())
    }
}

impl Drop for DirectUses {
    fn drop(&mut self) {
        self.release(None);
    }
}

// Only GPU VA ownership and mapping publication need a common transaction.
// The queues signal and consume their own fences.
static BINDINGS: Mutex<()> = Mutex::new(());
static BINDINGS_CHANGED: std::sync::Condvar = std::sync::Condvar::new();
static NEXT_MAPPING: AtomicU64 = AtomicU64::new(0);

/// A diagnostic boundary retains the published bindings while the recorder
/// drains the native queues and reads their contents.
#[cfg(feature = "diagnostics")]
pub(crate) struct CaptureBindings {
    _publication: std::sync::MutexGuard<'static, ()>,
    regions: Vec<Arc<Region>>,
}

#[cfg(feature = "diagnostics")]
pub(crate) struct CaptureTile {
    pub tile: u32,
    pub heap: ID3D12Heap,
    pub index: u32,
    pub imported_source: Option<usize>,
}

#[cfg(feature = "diagnostics")]
pub(crate) fn capture_bindings() -> anyhow::Result<CaptureBindings> {
    // The recorder holds its issue lock. Mapping publication may already
    // hold BINDINGS while trying to enter the recorder, so never wait here.
    let publication = BINDINGS.try_lock()
        .map_err(|_| anyhow::anyhow!("GPU binding publication is active at the capture boundary"))?;
    let regions = lock(&LEDGER).regions.values().filter_map(|entry| entry.region.upgrade())
        .filter(|region| region.buffer().is_some()).collect();
    Ok(CaptureBindings { _publication: publication, regions })
}

#[cfg(feature = "diagnostics")]
impl CaptureBindings {
    pub(crate) fn tiles(
        &self, resource: &ID3D12Resource,
    ) -> anyhow::Result<Option<Vec<CaptureTile>>> {
        let Some(region) = self.regions.iter().find(|region| region.buffer() == Some(resource)) else {
            return Ok(None);
        };
        let settled = |order: &BindingOrder| {
            !order.preparing_direct && !order.refreshing && order.last.as_ref().is_none_or(|point| {
                // SAFETY: the published point retains the live fence. A
                // dependency may be published before its marker is issued.
                let done = unsafe { point.fence.GetCompletedValue() };
                done != u64::MAX && done >= point.value
            })
        };
        anyhow::ensure!(settled(&lock(&region.order)), "GPU reservation has unfinished work at the capture boundary");
        let Storage::Buffer { mappings, .. } = &region.storage else { unreachable!() };
        let mappings = mappings.try_lock()
            .map_err(|_| anyhow::anyhow!("GPU reservation is being prepared at the capture boundary"))?;
        mappings.iter().enumerate().filter_map(|(tile, mapping)| {
            mapping.page.as_ref().map(|page| (tile, page))
        }).map(|(tile, page)| {
            anyhow::ensure!(page.backing.tiles.get(page.backing.tile_offset(page.index)).is_none_or(|order| settled(&lock(&order))),
                "physical tile has unfinished work at the capture boundary");
            anyhow::ensure!(page.backing.ordinary.as_ref().is_none_or(|ordinary| lock(&ordinary.sent).is_some()),
                "XMem tile was never synchronized to its GPU backing");
            Ok(CaptureTile {
                tile: u32::try_from(tile)?, heap: page.backing.heap.clone(), index: page.index,
                imported_source: page.backing.ordinary.as_ref().map(|ordinary| ordinary.source.buffer.as_raw() as usize),
            })
        }).collect::<anyhow::Result<_>>().map(Some)
    }
}

fn mapping_generation() -> u64 {
    NEXT_MAPPING.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| value.checked_add(1))
        .expect("GPU mapping generations exhausted") + 1
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuVaGeneration {
    pub mapping: u64,
    pub backing: u64,
    pub content: u64,
}

impl Region {
    pub(crate) fn address(&self) -> u64 {
        self.address
    }

    pub(crate) fn size(&self) -> u64 {
        self.size
    }

    fn section_is_current(&self) -> bool {
        self.section.as_deref().is_none_or(|expected| {
            crate::inplace::section_runs(self.address as usize, self.size as usize).as_deref() == Some(expected)
        })
    }

    fn validate_section(&self) -> windows::core::Result<()> {
        if !self.section_is_current() {
            tracing::error!(address = self.address, bytes = self.size, "XMem texture section changed after placement");
            return Err(windows::core::Error::from_hresult(windows::core::HRESULT(E_INVALIDARG)));
        }
        Ok(())
    }

    pub(crate) fn buffer(&self) -> Option<&ID3D12Resource> {
        match &self.storage {
            Storage::Buffer { native, .. } => Some(native),
            Storage::PrivateShadow { shadow, .. } => Some(&shadow.buffer),
            Storage::Pool(_) => None,
        }
    }

    pub(crate) fn unordered(&self) -> bool {
        matches!(&self.storage, Storage::Buffer { unordered: true, .. } | Storage::PrivateShadow { .. })
    }

    pub(crate) fn is_section_texture(&self) -> bool {
        self.section.is_some()
    }

    pub(crate) fn disjoint_section(&self, runs: &[(crate::inplace::SectionIdentity, u64, usize)]) -> bool {
        self.disjoint_section_range(0, self.size, runs)
    }

    pub(crate) fn disjoint_section_range(&self, offset: u64, bytes: u64, runs: &[(crate::inplace::SectionIdentity, u64, usize)]) -> bool {
        let Some(end) = offset.checked_add(bytes).filter(|&end| end <= self.size) else { return false };
        self.private_shadow().is_some() || self.section.as_ref().is_some_and(|target| {
            let mut cursor = 0;
            target.iter().all(|&(identity, first, len)| {
                let base = cursor;
                cursor += len as u64;
                let start = offset.max(base);
                let stop = end.min(cursor);
                start >= stop || runs.iter().all(|&(section, at, len)| {
                    section != identity || at + len as u64 <= first + start - base || first + stop - base <= at
                })
            })
        })
    }

    pub(crate) fn private_shadow(&self) -> Option<&Arc<crate::shadow::Shadow>> {
        match &self.storage {
            Storage::PrivateShadow { shadow, .. } => Some(shadow),
            _ => None,
        }
    }

    /// State of a bound tile at the latest native submission. A consumer
    /// on a different native queue still needs the guest dependency.
    pub fn generation_at(&self, offset: u64) -> Option<GpuVaGeneration> {
        let Storage::Buffer { mappings, .. } = &self.storage else { return None };
        // A batch publishes all mapping stamps on either native timeline.
        let _published = lock(&BINDINGS);
        let mappings = lock(mappings);
        let mapping = mappings.get(usize::try_from(offset / TILE).ok()?)?;
        let page = mapping.page.as_ref()?;
        Some(GpuVaGeneration {
            mapping: mapping.generation,
            backing: page.backing.generation,
            content: page.backing.tile_generation(page.index),
        })
    }

    /// Publish bytes into a CPU-visible page pool ahead of GPU use.
    /// The caller orders this write after earlier GPU accesses to these bytes.
    ///
    /// # Safety
    /// The caller orders this write after earlier GPU accesses and prevents
    /// concurrent writers to the affected range.
    pub unsafe fn write_pool(&self, offset: usize, bytes: &[u8]) -> Option<u64> {
        let Storage::Pool(backing) = &self.storage else { return None };
        let (_, cpu) = backing.cpu.as_ref()?;
        let end = offset.checked_add(bytes.len())?;
        if end as u64 > self.size {
            return None;
        }
        // SAFETY: the live placed mapping covers the checked byte range;
        // the caller owns the affected bytes on the CPU timeline.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (cpu + offset) as *mut u8, bytes.len()) };
        let mut producers = lock(&backing.producers);
        backing.publish_finished(&mut producers);
        backing.content.publish(offset as u64..end as u64, false)
    }
}

#[derive(Default)]
struct Ledger {
    regions: BTreeMap<u64, Registration>,
}

struct Registration {
    end: u64,
    region: Weak<Region>,
}

static LEDGER: std::sync::LazyLock<Mutex<Ledger>> = std::sync::LazyLock::new(Default::default);
static FIRST: AtomicU64 = AtomicU64::new(u64::MAX);
static END: AtomicU64 = AtomicU64::new(0);

/// CPU mappings have a separate lock from GPU binding publication. A Win32
/// free updates this table atomically with respect to a CPU backing lookup,
/// without holding the GPU binding lock or waiting for a GPU fence.
static PRIVATE_XMEM: std::sync::RwLock<BTreeMap<u64, PrivateXmem>> = std::sync::RwLock::new(BTreeMap::new());
static PRIVATE_CHANGE: AtomicU64 = AtomicU64::new(0);
static PRIVATE_FIRST: AtomicU64 = AtomicU64::new(u64::MAX);
static PRIVATE_END: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
struct PrivateXmem {
    end: u64,
    reservation: u64,
    generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrivateBacking {
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) generation: u64,
}

/// Exact XMem commitment covers every byte, with no gaps requiring a
/// separate host query. Its generations are checked again at execution.
pub(crate) fn private_backing_covers(start: u64, end: u64, backings: &[PrivateBacking]) -> bool {
    backings.iter().try_fold(start, |next, span| (span.start == next).then_some(span.end)) == Some(end)
}

#[cfg(test)]
#[test]
fn sparse_private_backing_requires_every_byte() {
    let left = PrivateBacking { start: 0x1000, end: 0x2000, generation: 1 };
    let right = PrivateBacking { start: 0x2000, end: 0x4000, generation: 2 };
    assert!(private_backing_covers(0x1000, 0x4000, &[left, right]));
    assert!(!private_backing_covers(0x1000, 0x4000, &[right]));
    assert!(!private_backing_covers(0x1000, 0x4000, &[left]));
    let separated = PrivateBacking { start: 0x3000, ..right };
    assert!(!private_backing_covers(0x1000, 0x4000, &[left, separated]));
}

const CPU_PAGE: u64 = 4096;

fn private_range(at: usize, len: usize) -> Option<(u64, u64)> {
    let start = at as u64;
    let end = start.checked_add(len as u64)?.checked_next_multiple_of(CPU_PAGE)?;
    (len != 0).then_some((start / CPU_PAGE * CPU_PAGE, end))
}

fn private_overlaps(
    ranges: &BTreeMap<u64, PrivateXmem>, start: u64, end: u64,
) -> impl Iterator<Item = (u64, PrivateXmem)> + '_ {
    let first = ranges.range(..=start).next_back().filter(|(_, span)| span.end > start).map_or(start, |(&lo, _)| lo);
    ranges.range(first..end).map(|(&lo, &span)| (lo, span))
}

/// Register successful XMemVirtualAlloc commits. Another MEM_COMMIT of an
/// already committed page preserves its bytes and therefore its identity.
pub(crate) fn private_xmem_committed(at: usize, len: usize) {
    use crate::memcalls::sys as mem;
    let Some((start, end)) = private_range(at, len) else { return };
    let mut ranges = PRIVATE_XMEM.write().unwrap_or_else(|e| e.into_inner());
    // SAFETY: plain output storage and the address returned by the allocation.
    let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let queried = unsafe { mem::VirtualQuery(at as *const _, &mut info, std::mem::size_of_val(&info)) };
    if queried == 0 || info.State != mem::MEM_COMMIT || info.Type != mem::MEM_PRIVATE {
        return;
    }
    let reservation = info.AllocationBase as u64;
    let mut uncovered = Vec::new();
    let mut next = start;
    for (lo, span) in private_overlaps(&ranges, start, end) {
        if next < lo {
            uncovered.push(next..lo);
        }
        next = span.end.min(end);
    }
    if next < end {
        uncovered.push(next..end);
    }
    if uncovered.is_empty() {
        return;
    }
    let generation = mapping_generation();
    for gap in uncovered {
        ranges.insert(gap.start, PrivateXmem { end: gap.end, reservation, generation });
    }
    PRIVATE_FIRST.fetch_min(start, Ordering::Release);
    PRIVATE_END.fetch_max(end, Ordering::Release);
    PRIVATE_CHANGE.fetch_add(1, Ordering::Release);
}

/// Failed frees leave existing leases intact. A decommit invalidates only
/// its pages; the two neighboring fragments keep their current generation.
pub(crate) fn private_xmem_free_with(at: usize, len: usize, release: bool, free: impl FnOnce() -> bool) -> bool {
    let mut ranges = PRIVATE_XMEM.write().unwrap_or_else(|e| e.into_inner());
    if !free() {
        return false;
    }
    if release || len == 0 {
        let reservation = at as u64;
        let removed: Vec<_> = ranges.range(reservation..).take_while(|(_, span)| span.reservation == reservation)
            .map(|(&start, _)| start).collect();
        if !removed.is_empty() {
            for start in removed {
                ranges.remove(&start);
            }
            PRIVATE_CHANGE.fetch_add(1, Ordering::Release);
        }
    } else if let Some((start, end)) = private_range(at, len) {
        let removed: Vec<_> = private_overlaps(&ranges, start, end).collect();
        if !removed.is_empty() {
            for (lo, span) in removed {
                ranges.remove(&lo);
                if lo < start {
                    ranges.insert(lo, PrivateXmem { end: start, ..span });
                }
                if end < span.end {
                    ranges.insert(end, span);
                }
            }
            PRIVATE_CHANGE.fetch_add(1, Ordering::Release);
        }
    }
    true
}

pub(crate) fn private_xmem_change() -> u64 {
    PRIVATE_CHANGE.load(Ordering::Acquire)
}

fn private_backings(
    ranges: &BTreeMap<u64, PrivateXmem>, start: u64, end: u64,
) -> impl Iterator<Item = PrivateBacking> + '_ {
    private_overlaps(ranges, start, end)
        .map(move |(lo, span)| PrivateBacking { start: lo.max(start), end: span.end.min(end), generation: span.generation })
}

pub(crate) fn private_xmem_snapshot(start: u64, len: u64) -> (u64, Box<[PrivateBacking]>) {
    let ranges = PRIVATE_XMEM.read().unwrap_or_else(|e| e.into_inner());
    let spans = private_backings(&ranges, start, start + len).collect();
    (private_xmem_change(), spans)
}

/// Whether private XMem could occupy any part of this guest range.
/// A negative answer is useful on publication paths for section memory.
pub(crate) fn may_be_private_xmem(start: u64, end: u64) -> bool {
    start < PRIVATE_END.load(Ordering::Acquire) && end > PRIVATE_FIRST.load(Ordering::Acquire)
}

pub(crate) fn private_xmem_matches(start: u64, len: u64, spans: &[PrivateBacking]) -> Option<u64> {
    let ranges = PRIVATE_XMEM.read().unwrap_or_else(|e| e.into_inner());
    private_backings(&ranges, start, start + len).eq(spans.iter().copied())
        .then(private_xmem_change)
}

pub(crate) fn is_private_xmem(address: u64) -> bool {
    may_be_private_xmem(address, address.saturating_add(1))
        && PRIVATE_XMEM.read().unwrap_or_else(|e| e.into_inner()).range(..=address)
            .next_back().is_some_and(|(_, range)| address < range.end)
}

/// Bind a texture footprint to the normal writable Shadow for its private
/// CPU allocation. This is separate from the independent GPU VA lookup:
/// existing CPU and GPU root-buffer access uses the same Shadow registry.
pub(crate) fn private_texture(address: u64, size: u64) -> Option<Arc<Region>> {
    let end = address.checked_add(size)?;
    let (_, spans) = private_xmem_snapshot(address, size);
    if spans.first()?.start != address || spans.last()?.end != end
        || spans.windows(2).any(|pair| pair[0].end != pair[1].start)
    {
        return None;
    }
    let mut placements = PRIVATE_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    placements.retain(|_, entry| entry.region.upgrade()
        .and_then(|region| region.private_shadow().map(|shadow| shadow.current_private_backing()))
        .unwrap_or(false));
    if let Some((&start, entry)) = placements.range(..end).next_back().filter(|(_, entry)| entry.end > address) {
        let region = entry.region.upgrade()?;
        return (start == address && entry.end == end && region.private_shadow()?.current_private_backing()).then_some(region);
    }
    // Keep an ordinary Shadow registration alive for as long as a texture
    // or a recorded list holds the Region. Never pin the private CPU pages.
    let registration = Box::new(0u8);
    let key = std::ptr::from_ref(&*registration) as usize;
    crate::shadow::register(key, address, size);
    let make = || {
        let shadow = crate::shadow::find(address, size)?;
        if shadow.span() != (address, size) || shadow.in_place() || !shadow.current_private_backing()
            || private_xmem_matches(address, size, &spans).is_none()
        {
            return None;
        }
        // SAFETY: the retained resource is a live D3D12 buffer.
        if !unsafe { shadow.buffer.GetDesc() }.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
            return None;
        }
        Some(Arc::new(Region { address, size, storage: Storage::PrivateShadow { shadow, registration },
            order: Mutex::default(), section: None }))
    };
    let Some(region) = make() else {
        crate::shadow::unregister(key, address);
        return None;
    };
    placements.insert(address, Registration { end, region: Arc::downgrade(&region) });
    Some(region)
}

static PRIVATE_TEXTURES: Mutex<BTreeMap<u64, Registration>> = Mutex::new(BTreeMap::new());

impl Drop for Region {
    fn drop(&mut self) {
        if let Storage::PrivateShadow { registration, .. } = &self.storage {
            crate::shadow::unregister(std::ptr::from_ref(&**registration) as usize, self.address);
        }
    }
}

/// Run a CPU landing only on parts whose physical identity still matches the
/// recording. Hold the CPU map lease for the store, not for the GPU flight.
pub(crate) fn with_private_xmem_landing(
    address: usize, len: usize, original: &[PrivateBacking], mut put: impl FnMut(usize, usize) -> usize,
) -> usize {
    let start = address as u64;
    let end = start + len as u64;
    if original.is_empty() && !may_be_private_xmem(start, end) {
        return put(0, len);
    }
    let ranges = PRIVATE_XMEM.read().unwrap_or_else(|e| e.into_inner());
    let mut current = private_backings(&ranges, start, end).peekable();
    let mut original = original.iter().skip_while(|span| span.end <= start).peekable();
    let mut at = start;
    let mut written = 0;
    while at < end {
        let current_span = current.peek();
        let old_span = original.peek();
        let boundary = |span: Option<&PrivateBacking>| span.map_or(end, |span| {
            if span.start > at { span.start } else { span.end }
        });
        let generation = |span: Option<&PrivateBacking>| span.filter(|span| span.start <= at).map(|span| span.generation);
        let next = boundary(current_span).min(boundary(old_span.copied())).min(end);
        if generation(current_span) == generation(old_span.copied()) {
            written += put((at - start) as usize, (next - start) as usize);
        }
        at = next;
        if current_span.is_some_and(|span| span.end == at) {
            current.next();
        }
        if old_span.is_some_and(|span| span.end == at) {
            original.next();
        }
    }
    written
}

fn in_registry_bounds(address: u64, end: u64) -> bool {
    address < END.load(Ordering::Acquire) && end > FIRST.load(Ordering::Acquire)
}

fn size_in_pages(address: u64, size: u64) -> Option<u32> {
    if address == 0 || !address.is_multiple_of(TILE) || size == 0 || !size.is_multiple_of(TILE) {
        return None;
    }
    address.checked_add(size)?;
    u32::try_from(size / TILE).ok()
}

fn insert(region: Region) -> Option<Arc<Region>> {
    let mut ledger = lock(&LEDGER);
    ledger.regions.retain(|_, entry| entry.region.strong_count() > 0);
    let end = region.address + region.size;
    if intersects_region(&ledger, region.address, end) {
        return None;
    }
    let region = Arc::new(region);
    ledger.regions.insert(region.address, Registration { end, region: Arc::downgrade(&region) });
    FIRST.fetch_min(region.address, Ordering::Release);
    END.fetch_max(end, Ordering::Release);
    Some(region)
}

fn find(ledger: &Ledger, address: u64, size: u64) -> Option<Arc<Region>> {
    let end = address.checked_add(size)?;
    let (_, entry) = ledger.regions.range(..=address).next_back()?;
    if end > entry.end {
        return None;
    }
    entry.region.upgrade()
}

/// Resolve the stable native resource and offset. The returned lease may be
/// held by a command list; it doesn't freeze the later GPU page mappings.
pub(crate) fn resolve(address: u64, size: u64) -> Option<(Arc<Region>, u64)> {
    if !in_registry_bounds(address, address.saturating_add(size.max(1))) {
        return None;
    }
    let region = find(&lock(&LEDGER), address, size.max(1))?;
    region.buffer()?;
    let offset = address - region.address;
    Some((region, offset))
}

pub(crate) fn is_mapped_domain(address: u64) -> bool {
    in_registry_bounds(address, address.saturating_add(1)) && find(&lock(&LEDGER), address, 1).is_some()
}

/// Whether an independent GPU reservation overlaps any bytes in the range.
pub(crate) fn mapped_domain_overlaps(start: u64, end: u64) -> bool {
    start < end && in_registry_bounds(start, end) && intersects_region(&lock(&LEDGER), start, end)
}

/// Remove the registration with its guest reservation. Command lists and
/// mapping fences retain their own leases to the displaced native objects.
pub(crate) fn unregister_sparse_range(start: usize, end: usize) {
    let (start, end) = (start as u64, end as u64);
    let mut ledger = lock(&LEDGER);
    let mut registrations = Vec::new();
    ledger.regions.retain(|&address, entry| {
        if entry.region.strong_count() == 0 {
            return false;
        }
        if address < end && entry.end > start {
            if address < start {
                registrations.push((address, Registration { end: start, region: entry.region.clone() }));
            }
            if end < entry.end {
                registrations.push((end, Registration { end: entry.end, region: entry.region.clone() }));
            }
            return false;
        }
        true
    });
    ledger.regions.extend(registrations);
}

pub(super) fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    }
}

/// A native representation may be created without a CPU VA.
pub fn reserve_gpu_buffer(address: u64, size: u64) -> Option<Arc<Region>> {
    reserve_buffer(address, size, false)
}

/// Reserve a linear GPU VA range that may be bound for unordered access.
pub fn reserve_gpu_uav_buffer(address: u64, size: u64) -> Option<Arc<Region>> {
    reserve_buffer(address, size, true)
}

fn reserve_buffer(address: u64, size: u64, unordered: bool) -> Option<Arc<Region>> {
    let device = &crate::host::host()?.device;
    reserve_buffer_on(device, address, size, unordered)
}

pub(crate) fn reserve_buffer_on(device: &ID3D12Device, address: u64, size: u64, unordered: bool) -> Option<Arc<Region>> {
    insert(compile_buffer(device, address, size, unordered)?)
}

pub(crate) fn reserve_sparse_buffer(address: u64, size: u64, unordered: bool, reservation: u64) -> Option<Arc<Region>> {
    let device = &crate::host::host()?.device;
    let region = compile_buffer(device, address, size, unordered)?;
    crate::watch::publish_sparse_graphics(address as usize, size as usize, reservation, || insert(region))
}

fn compile_buffer(device: &ID3D12Device, address: u64, size: u64, unordered: bool) -> Option<Region> {
    let pages = size_in_pages(address, size)?;
    if crate::pagebuf::tier(device) < 2 {
        return None;
    }
    let mut desc = buffer_desc(size);
    if unordered {
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    }
    let mut native = None;
    // SAFETY: a valid reserved buffer description and caller-owned output.
    unsafe { device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut native) }.ok()?;
    let native = native?;
    let mappings = Arc::new(Mutex::new(vec![Mapping::default(); pages as usize]));
    crate::pagebuf::held::hang(&native, mappings.clone()).ok()?;
    Some(Region { address, size, storage: Storage::Buffer { native, mappings, unordered, ordinary: AtomicBool::new(false) },
        order: Mutex::default(), section: None })
}

/// Bind an already committed XMem section in the ordinary-page ledger.
/// Do not register an independent GPU reservation over its CPU views.
pub(crate) fn section_texture(address: u64, size: u64) -> Option<Arc<Region>> {
    let start = usize::try_from(address).ok()?;
    let bytes = usize::try_from(size).ok()?;
    let section = crate::inplace::section_runs(start, bytes)?;
    let host = crate::host::host()?;
    let mut target = compile_buffer(&host.device, address, size, true)?;
    target.section = Some(section);
    let target = Arc::new(target);
    let tiles = size_in_pages(address, size)?;
    let mut mappings = Vec::with_capacity(tiles as usize);
    {
        let _retain = crate::watch::title_memory_reading_of(start, bytes);
        for first in 0..tiles {
            let backing = crate::inplace::native_buffer_tile(&host.device, address + u64::from(first) * TILE).ok()?;
            mappings.push(Update { target: target.clone(), first, count: 1,
                source: MappingSource::Physical(Some(Page { backing, index: 0 })), repeated: false });
        }
        target.validate_section().ok()?;
    }
    host.remap_gpu_va(0, Batch(mappings)).ok()?;
    target.validate_section().ok()?;
    Some(target)
}

/// Authoritative backing stored in a CPU-visible D3D12 heap. This is the
/// same placed-view / reserved-buffer representation used by pagebuf.
pub fn allocate_gpu_page_pool(address: u64, size: u64) -> Option<Arc<Region>> {
    allocate_page_pool(address, size, false)
}

/// Allocate a physical page pool in the device's default memory segment.
/// Its contents are produced and consumed through GPU commands.
pub fn allocate_vram_page_pool(address: u64, size: u64) -> Option<Arc<Region>> {
    allocate_page_pool(address, size, true)
}

fn allocate_page_pool(address: u64, size: u64, local: bool) -> Option<Arc<Region>> {
    let device = &crate::host::host()?.device;
    size_in_pages(address, size)?;
    let heap = crate::pagebuf::tile_heap(device, local, size).ok()?;
    let cpu = if local {
        None
    } else {
        let (view, address) = crate::pagebuf::placed_over_bytes(device, &heap, size)?;
        Some((view, address as usize))
    };
    let telemetry = if local { &crate::residency::trace::LOCAL_POOL } else { &crate::residency::trace::CPU_POOL };
    let backing = Arc::new(Backing {
        _residency: telemetry.hold(size),
        generation: crate::inplace::next_backing_generation(),
        content: Arc::new(crate::memory_content::Content::new(size)),
        heap,
        cpu,
        producers: Mutex::default(),
        tiles: Arc::default(),
        ordinary: None,
    });
    insert(Region { address, size, storage: Storage::Pool(backing), order: Mutex::default(), section: None })
}

pub(crate) struct GpuWrite {
    pub(crate) target: Arc<Region>,
    pub(crate) offset: u64,
    pub(crate) bytes: u64,
    /// Actual stores within the access footprint, relative to its start.
    /// The complete footprint is still used for read admission and ordering.
    pub(crate) stores: Option<Arc<[std::ops::Range<u64>]>>,
    pub(crate) htile: Option<HtileWrite>,
}

impl GpuWrite {
    pub(crate) fn same_range(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.target, &other.target) && self.offset == other.offset && self.bytes == other.bytes
            && match (&self.stores, &other.stores) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
    }

    pub(crate) fn relative_stores(&self) -> impl Iterator<Item = std::ops::Range<u64>> + '_ {
        self.stores.iter().flat_map(|ranges| ranges.iter().cloned())
            .chain(self.stores.is_none().then_some(0..self.bytes))
    }

    /// Resolve exactly the physical pages selected at submission, under the
    /// same Direct ordering lock as the remap. A later remap cannot redirect
    /// this producer to a different generation.
    pub(crate) fn submit(&self, device: &ID3D12Device, submission: u64, writeback: &mut Option<MappingUpload>) -> windows::core::Result<()> {
        self.target.validate_section()?;
        #[cfg(feature = "diagnostics")]
        tracing::trace!(target: "xorcist_gpu::memory_writes",
            address = format_args!("{:#x}", self.target.address + self.offset), bytes = self.bytes,
            submission, "native write submitted");
        if let Some(shadow) = self.target.private_shadow() {
            // Recording declared the exact stores on this same Shadow.
            // The ordinary Direct handback runs after its producer fence.
            // A stale recording must fail before it uses old physical data.
            return validate_private_shadow(shadow);
        }
        #[cfg(test)]
        let started = std::time::Instant::now();
        let Storage::Buffer { native, mappings, .. } = &self.target.storage else { unreachable!() };
        let mappings = lock(mappings);
        let producer = ProducerFence::Direct(submission, self.htile);
        let end = self.offset + self.bytes;
        let first = self.offset / TILE;
        // A write to a NULL tile has different semantics on Xbox and Windows.
        // Validate the entire destination before registering any producer.
        let pages = &mappings[first as usize..end.div_ceil(TILE) as usize];
        if pages.iter().any(|mapping| mapping.page.is_none()) {
            crate::host::fail(format_args!("native GPU write has an unmapped guest destination"));
        }
        let mut stores = self.relative_stores();
        let mut store = stores.next();
        let mut ranges = Vec::new();
        for (i, mapping) in pages.iter().enumerate() {
            let page = mapping.page.as_ref().unwrap();
            let tile = (first + i as u64) * TILE;
            let base = page.backing.tile_offset(page.index);
            if self.stores.is_none() {
                let range = base + self.offset.saturating_sub(tile)..base + (end - tile).min(TILE);
                Self::submit_ranges(device, &producer, writeback, native, page, tile, std::slice::from_ref(&range))?;
                continue;
            }
            while let Some(bytes) = store.as_mut() {
                let start = self.offset + bytes.start;
                let end = self.offset + bytes.end;
                if start >= tile + TILE {
                    break;
                }
                let range = base + start.max(tile) - tile..base + end.min(tile + TILE) - tile;
                ranges.push(range);
                if end > tile + TILE {
                    bytes.start = tile + TILE - self.offset;
                    break;
                }
                store = stores.next();
            }
            if !ranges.is_empty() {
                Self::submit_ranges(device, &producer, writeback, native, page, tile, &ranges)?;
                ranges.clear();
            }
        }
        #[cfg(test)]
        measurements::PREPARATION_NS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn submit_ranges(
        device: &ID3D12Device, producer: &ProducerFence, writeback: &mut Option<MappingUpload>,
        native: &ID3D12Resource, page: &Page, tile: u64, ranges: &[std::ops::Range<u64>],
    ) -> windows::core::Result<()> {
        if let Some(ordinary) = &page.backing.ordinary {
            if writeback.is_none() {
                *writeback = Some(MappingUpload::new(device)?);
            }
            let mirror = writeback.as_mut().unwrap();
            mirror.retained.push((page.backing.clone(), native.clone()));
            // SAFETY: the ranges were validated above. The mirror runs
            // after the producing list, before the submission fence.
            unsafe {
                crate::list::native_copy_barrier(&mirror.commands, native, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
            }
            for range in ranges {
                mirror.cpu_writes.extend(
                    crate::inplace::views_of_section(ordinary.section, range.start, (range.end - range.start) as usize)
                        .into_iter().map(|(at, len)| (at, at + len)),
                );
                let within = range.start - ordinary.offset;
                #[cfg(feature = "diagnostics")]
                let observed = if crate::replay::record::on() {
                    mirror.capture.reserve(device, &ordinary.source.buffer, range.end - range.start,
                        crate::replay::record::refresh::Direction::Mirror)?
                } else {
                    None
                };
                #[cfg(test)]
                {
                    measurements::MIRROR_BYTES.fetch_add(range.end - range.start, Ordering::Relaxed);
                    measurements::COPIES.fetch_add(1, Ordering::Relaxed);
                }
                // SAFETY: both buffers are live and cover the copy range.
                unsafe {
                    {
                        #[cfg(feature = "diagnostics")]
                        let _hidden_import = observed.as_ref().map(|_| crate::replay::record::unrecorded());
                        crate::list::native_copy_barrier(&mirror.commands, &ordinary.source.buffer, D3D12_BARRIER_ACCESS_COPY_DEST, false);
                        mirror.commands.CopyBufferRegion(&ordinary.source.buffer, ordinary.source.bias + within,
                            native, tile + within, range.end - range.start);
                        crate::list::native_copy_barrier(&mirror.commands, &ordinary.source.buffer, D3D12_BARRIER_ACCESS_COPY_DEST, true);
                    }
                    #[cfg(feature = "diagnostics")]
                    if let Some(snapshot) = observed {
                        snapshot.observe_mirror(&mirror.commands, native, tile + within, range.end - range.start);
                    }
                }
            }
            // SAFETY: all copies from the native buffer are recorded.
            unsafe {
                crate::list::native_copy_barrier(&mirror.commands, native, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
            }
        }
        let mut producers = lock(&page.backing.producers);
        page.backing.publish_finished(&mut producers);
        producers.extend(ranges.iter().cloned().map(|range| (producer.clone(), range)));
        Ok(())
    }
}

fn validate_private_shadow(shadow: &crate::shadow::Shadow) -> windows::core::Result<()> {
    if !shadow.current_private_backing() {
        tracing::error!(address = shadow.span().0, "private XMem texture backing changed after recording");
        return Err(windows::core::Error::from_hresult(windows::core::HRESULT(E_INVALIDARG)));
    }
    Ok(())
}
#[derive(Clone)]
enum MappingSource {
    Physical(Option<Page>),
    Virtual { region: Arc<Region>, first: u32 },
    Copied { page: Page, ready: Option<Arc<QueuePoint>> },
}

impl MappingSource {
    fn page(&self) -> Option<&Page> {
        match self {
            Self::Physical(page) => page.as_ref(),
            Self::Copied { page, .. } => Some(page),
            Self::Virtual { .. } => unreachable!("resolve GPU VA sources before issuing mappings"),
        }
    }

    fn ordinary_import(&self) -> Option<&Page> {
        match self {
            Self::Physical(Some(page)) if page.backing.ordinary.is_some() => Some(page),
            _ => None,
        }
    }

    fn ready(&self) -> Option<&QueuePoint> {
        match self {
            Self::Copied { ready, .. } => ready.as_deref(),
            _ => None,
        }
    }
}

/// Map a contiguous run in a single native heap, or unmap its destination.
fn issue_tile_update(queue: &ID3D12CommandQueue, native: &ID3D12Resource, first: u32, count: u32,
    source: Option<&Page>, repeated: bool,
) {
    let region = D3D12_TILED_RESOURCE_COORDINATE { X: first, ..Default::default() };
    let size = D3D12_TILE_REGION_SIZE { NumTiles: count, ..Default::default() };
    let flag = match source {
        None => D3D12_TILE_RANGE_FLAG_NULL,
        Some(_) if repeated => D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE,
        Some(_) => D3D12_TILE_RANGE_FLAG_NONE,
    };
    let index = source.map_or(0, |source| source.index);
    let heap = source.map(|source| &source.backing.heap);
    // SAFETY: callers derive the range from validated reservations and
    // physical mappings, and retain every referenced heap through retirement.
    unsafe {
        queue.UpdateTileMappings(native, 1, Some(&region), Some(&size), heap,
            1, Some(&flag), Some(&index), Some(&count), D3D12_TILE_MAPPING_FLAG_NONE);
    }
}

#[derive(Clone)]
struct Update {
    target: Arc<Region>,
    first: u32,
    count: u32,
    source: MappingSource,
    repeated: bool,
}

impl Update {
    fn apply(&self, queue: &ID3D12CommandQueue, generation: u64, ready: Option<&Arc<QueuePoint>>, pending: &mut Pending) {
        self.issue(queue);
        self.publish(generation, ready, pending);
    }

    fn issue(&self, queue: &ID3D12CommandQueue) {
        let native = self.target.buffer().expect("preflight validated a native reservation");
        issue_tile_update(queue, native, self.first, self.count, self.source.page(), self.repeated);
    }

    fn publish(&self, generation: u64, ready: Option<&Arc<QueuePoint>>, pending: &mut Pending) {
        let Storage::Buffer { mappings, ordinary, .. } = &self.target.storage else { unreachable!() };
        let source = self.source.page();
        if source.is_some_and(|page| page.backing.ordinary.is_some()) {
            ordinary.store(true, Ordering::Release);
        }
        let mut mappings = lock(mappings);
        let first = self.first as usize;
        for (i, slot) in mappings[first..first + self.count as usize].iter_mut().enumerate() {
            let page = source.map(|source| Page {
                backing: source.backing.clone(),
                index: source.index + if self.repeated { 0 } else { i as u32 },
            });
            let ready = page.as_ref().and(ready).cloned();
            if let Some(old) = std::mem::replace(slot, Mapping { generation, page, ready }).page {
                pending._old.push(old);
            }
        }
        pending._targets.push(self.target.clone());
    }
}

pub(crate) struct Batch(Vec<Update>);

/// Validate the whole batch before it enters the guest queue. An
/// intersection with a native destination never falls back to CPU remaps.
pub(crate) fn prepare(plan: &[PageMapping]) -> Option<Result<Batch, HRESULT>> {
    if !plan.iter().any(|mapping| in_registry_bounds(mapping.to, mapping.to + mapping.len)) {
        return None;
    }
    let ledger = lock(&LEDGER);
    let touches_native = plan.iter().any(|mapping| intersects_region(&ledger, mapping.to, mapping.to + mapping.len));
    if !touches_native {
        return None;
    }
    drop(ledger);
    Some(prepare_native(plan).map(Batch))
}

fn intersects_region(ledger: &Ledger, start: u64, end: u64) -> bool {
    ledger.regions.range(..end).rev().find(|(_, entry)| entry.region.strong_count() > 0)
        .is_some_and(|(_, entry)| entry.end > start)
}

fn prepare_native(plan: &[PageMapping]) -> Result<Vec<Update>, HRESULT> {
    let mut updates = Vec::with_capacity(plan.len());
    for mapping in plan {
        let target = find(&lock(&LEDGER), mapping.to, mapping.len).ok_or(E_INVALIDARG)?;
        target.buffer().ok_or(E_INVALIDARG)?;
        let first = ((mapping.to - target.address) / TILE) as u32;
        let count = u32::try_from(mapping.len / TILE).map_err(|_| E_INVALIDARG)?;
        let repeated = matches!(mapping.source, PageSource::Repeated(_));
        let at = match mapping.source {
            PageSource::Unmap => {
                updates.push(Update { target, first, count, source: MappingSource::Physical(None), repeated });
                continue;
            }
            PageSource::Consecutive(at) | PageSource::Repeated(at) => at,
        };
        let bytes = if repeated { TILE } else { mapping.len };
        let region = {
            let ledger = lock(&LEDGER);
            let region = find(&ledger, at, bytes);
            if region.is_none() && intersects_region(&ledger, at, at.checked_add(bytes).ok_or(E_INVALIDARG)?) {
                return Err(E_INVALIDARG);
            }
            region
        };
        if let Some(region) = region {
            let index = ((at - region.address) / TILE) as u32;
            let source = match &region.storage {
                Storage::Pool(backing) => MappingSource::Physical(Some(Page { backing: backing.clone(), index })),
                Storage::Buffer { .. } => MappingSource::Virtual { region, first: index },
                Storage::PrivateShadow { .. } => return Err(E_INVALIDARG),
            };
            updates.push(Update { target, first, count, source, repeated });
            continue;
        }
        let host = crate::host::host().ok_or(E_INVALIDARG)?;
        let _retain = crate::watch::title_memory_reading();
        for offset in 0..if repeated { 1 } else { count } {
            let backing = crate::inplace::native_buffer_tile(&host.device, at + u64::from(offset) * TILE)
                .map_err(|_| E_INVALIDARG)?;
            updates.push(Update {
                target: target.clone(), first: first + offset,
                count: if repeated { count } else { 1 },
                source: MappingSource::Physical(Some(Page { backing, index: 0 })), repeated,
            });
        }
    }
    if updates.iter().any(|update| matches!(update.source, MappingSource::Virtual { .. })) {
        validate_copy_destinations(&updates)?;
    }
    Ok(updates)
}

/// Source/destination overlap or duplicate destination ranges would need
/// defined in-batch forwarding. The documented native source pool contract
/// requires established source mappings, so only independent ranges enter.
fn validate_copy_destinations(updates: &[Update]) -> Result<(), HRESULT> {
    let mut destinations = BTreeMap::<u64, u64>::new();
    for update in updates {
        let first = update.target.address + u64::from(update.first) * TILE;
        let end = first + u64::from(update.count) * TILE;
        if destinations.range(..end).next_back().is_some_and(|(_, &last)| first < last) {
            return Err(E_INVALIDARG);
        }
        destinations.insert(first, end);
    }
    for update in updates {
        if let MappingSource::Virtual { region, first } = &update.source {
            let start = region.address + u64::from(*first) * TILE;
            let count = if update.repeated { 1 } else { update.count };
            let end = start + u64::from(count) * TILE;
            if destinations.range(..end).next_back().is_some_and(|(_, &last)| start < last) {
                return Err(E_INVALIDARG);
            }
        }
    }
    Ok(())
}

/// The exact source spans represented in one sealed recording's private
/// linear footprint. Resource Ledger generations remain authoritative.
#[derive(Default)]
pub(crate) struct DetileCache(Mutex<Option<(Vec<TextureSourceSpan>, QueuePoint)>>);

#[derive(PartialEq, Eq)]
struct TextureSourceSpan {
    generation: GpuVaGeneration,
    physical: std::ops::Range<u64>,
}

fn ready_detile_content<T>(
    content: &crate::memory_content::Content,
    pending: &VecDeque<(T, std::ops::Range<u64>)>,
    physical: std::ops::Range<u64>,
) -> Option<u64> {
    if pending.iter().any(|(_, range)| range.start < physical.end && physical.start < range.end) {
        return None;
    }
    Some(content.latest(physical)?.generation)
}

/// Fixed host GPU address for a sealed texture transfer. Only tile bindings change
/// between executions; the ledger still owns all physical content.
pub(crate) struct DetileAlias {
    pub(crate) buffer: ID3D12Resource,
    mappings: Mutex<Vec<Mapping>>,
    pub(crate) offset: u64,
    pub(crate) writable: bool,
}

impl DetileAlias {
    pub(crate) fn new(device: &ID3D12Device, source: &GpuRead, writable: bool) -> Option<Arc<Self>> {
        let offset = source.offset % TILE;
        let size = (offset + source.bytes).checked_next_multiple_of(TILE)?;
        let mut buffer = None;
        if writable && !source.target.unordered() {
            return None;
        }
        let desc = D3D12_RESOURCE_DESC {
            Flags: if writable { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            ..buffer_desc(size)
        };
        // SAFETY: this is a row-major buffer, with no committed backing.
        unsafe { device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer) }.ok()?;
        Some(Arc::new(Self {
            buffer: buffer?, offset, writable, mappings: Mutex::new(vec![Mapping::default(); (size / TILE) as usize]),
        }))
    }

    pub(crate) fn matches_origin(&self, source: &GpuRead) -> bool {
        source.offset % TILE == self.offset && (!self.writable || source.target.unordered())
    }

    fn bind(&self, queue: &ID3D12CommandQueue, first: usize, snapshot: &[Mapping], old: &mut Vec<Page>) {
        let mut mappings = lock(&self.mappings);
        let slots = &mut mappings[first..first + snapshot.len()];
        // One BatchX generation can cover unrelated physical pages.
        // Skip the native mapping update only when the tile bindings match.
        if slots.iter().zip(snapshot).all(|(a, b)| match (&a.page, &b.page) {
            (Some(a), Some(b)) => Arc::ptr_eq(&a.backing, &b.backing) && a.index == b.index,
            (None, None) => true,
            _ => false,
        }) {
            return;
        }
        // The ledger snapshot records the actual heap and index for this
        // submission. CopyTileMappings can retain the previous tile on Radeon
        // 780M when the source starts at a nonzero tile in a reserved buffer.
        let mut at = first as u32;
        for run in snapshot.chunk_by(|a, b| match (&a.page, &b.page) {
            (Some(a), Some(b)) => Arc::ptr_eq(&a.backing, &b.backing) && a.index.checked_add(1) == Some(b.index),
            (None, None) => true,
            _ => false,
        }) {
            let count = run.len() as u32;
            issue_tile_update(queue, &self.buffer, at, count, run[0].page.as_ref(), false);
            at += count;
        }
        for (slot, mapping) in slots.iter_mut().zip(snapshot) {
            if let Some(page) = std::mem::replace(slot, mapping.clone()).page {
                old.push(page);
            }
        }
    }
}

/// A predicate stored with the immutable recording. The native Compute
/// scheduler permits mutation only once the previous Execute has retired.
pub(crate) struct DetileUse {
    pub(crate) sources: Vec<GpuRead>,
    pub(crate) alias: Option<Arc<DetileAlias>>,
    pub(crate) source_base: u64,
    /// Actual texel byte intervals for an access including packed mips.
    /// The wider source ranges still govern transfer and fence lifetime.
    pub(crate) packed_texels: Option<PackedTextureCoverage>,
    pub(crate) cache: DetileCache,
    #[cfg(test)]
    pub(crate) subresources: Vec<u32>,
    pub(crate) predicate: Option<usize>,
    #[cfg(feature = "diagnostics")]
    pub(crate) captured_metadata: Option<(ID3D12Resource, usize)>,
    #[cfg(test)]
    pub(crate) scratch: ID3D12Resource,
    #[cfg(test)]
    pub(crate) witness: u64,
    #[cfg(test)]
    pub(crate) reuses: Arc<AtomicU64>,
}

struct DetileRange {
    read: GpuRead,
    alias_offset: u64,
    mappings: Vec<Mapping>,
}

/// A live detile decision awaiting the native Execute hook. The recording
/// reservation excludes another execution from replacing the upload latch.
#[cfg(feature = "diagnostics")]
pub(crate) struct DetileDecision<'a> {
    pub(crate) upload: &'a ID3D12Resource,
    layout: &'a [u8],
    latch: *mut u64,
    hit: bool,
    #[cfg(test)]
    reuses: &'a AtomicU64,
}

#[cfg(feature = "diagnostics")]
impl DetileDecision<'_> {
    pub(crate) fn snapshot(&self, first: bool) -> Vec<u8> {
        if first && self.hit {
            // SAFETY: this is the same exclusively reserved latch as in
            // prepare. The first captured Execute has no archived scratch
            // producer. Its admitted source spans still hold the same bytes.
            unsafe { self.latch.write_volatile(0) };
            #[cfg(test)]
            self.reuses.fetch_sub(1, Ordering::Relaxed);
        }
        let mut bytes = self.layout.to_vec();
        bytes.extend_from_slice(&u64::from(self.hit && !first).to_le_bytes());
        bytes
    }
}

impl DetileUse {
    fn reads_at_execute(&self, views: Option<&crate::descriptor::NativeDescriptorSnapshot>) -> Vec<DetileRange> {
        let replacement = self.alias.as_ref().map(|alias| {
            views.and_then(|views| views.iter().find_map(|view| view.detile_source(alias)))
                .unwrap_or_else(|| crate::host::fail(format_args!("volatile detile has no source in its Compute snapshot")))
        });
        self.sources.iter().map(|source| {
            let alias_offset = source.offset - self.source_base;
            let read = replacement.as_ref().map_or_else(|| source.clone(), |replacement| GpuRead {
                target: replacement.target.clone(), offset: replacement.offset + alias_offset, bytes: source.bytes,
            });
            DetileRange { read, alias_offset, mappings: Vec::new() }
        }).collect()
    }

    fn prepare(&self, ranges: &[DetileRange], point: &QueuePoint) -> Option<bool> {
        let predicate = self.predicate?;
        // The resolved transfer includes every byte its swizzle can read,
        // including padding and packed mip blocks. Bindings and refresh
        // still operate at guest page granularity.
        let spans = ranges.iter().flat_map(|source| {
            let read = &source.read;
            (read.offset / TILE..).zip(&source.mappings).map(move |(index, mapping)|
                (read.offset..read.offset + read.bytes, index, mapping))
        }).map(|(range, index, mapping)| {
            let page = mapping.page.as_ref()?;
            let backing = &page.backing;
            let physical = physical_span(backing.tile_offset(page.index), index * TILE, &range);
            let mut pending = lock(&backing.producers);
            backing.publish_finished(&mut pending);
            let generation = GpuVaGeneration {
                mapping: mapping.generation,
                backing: backing.generation,
                content: ready_detile_content(&backing.content, &pending, physical.clone())?,
            };
            Some(TextureSourceSpan { generation, physical })
        }).collect::<Option<Vec<_>>>();
        let mut cache = lock(&self.cache.0);
        let hit = cache.as_ref().is_some_and(|(previous, ready)| {
            spans.as_ref() == Some(previous) && ready.complete()
        });
        if !hit {
            *cache = spans.map(|spans| (spans, point.clone()));
        }
        // SAFETY: the upload buffer is owned by the recording, which is not
        // in flight, and the detiler appends this aligned u64 to its metadata.
        unsafe { (predicate as *mut u64).write_volatile(u64::from(hit)) };
        #[cfg(test)]
        if hit {
            self.reuses.fetch_add(1, Ordering::Relaxed);
        }
        Some(hit)
    }

    #[cfg(feature = "diagnostics")]
    fn capture_metadata(&self, hit: bool) -> Option<DetileDecision<'_>> {
        let (upload, offset) = self.captured_metadata.as_ref()?;
        let latch = self.predicate? as *mut u64;
        // SAFETY: the upload is retained and the initialized layout ends
        // immediately before the exclusive latch.
        let layout = unsafe { std::slice::from_raw_parts(latch.cast::<u8>().sub(*offset), *offset) };
        Some(DetileDecision {
            upload, layout, latch, hit,
            #[cfg(test)]
            reuses: &self.reuses,
        })
    }
}

/// Immutable description of the bytes touched in packed mips. The
/// recording computes these intervals only when padded spans collide.
pub(crate) struct PackedTextureCoverage {
    layout: xorcist_formats::texture::Layout,
    subresources: Box<[u32]>,
    ranges: OnceLock<Option<Vec<std::ops::Range<u64>>>>,
}

impl PackedTextureCoverage {
    pub(crate) fn new(layout: &xorcist_formats::texture::Layout, subresources: &[u32], plane_base: u32) -> Option<Self> {
        let mips = layout.desc.mips;
        (layout.desc.dimension == xorcist_formats::texture::Dimension::Tex2d
            && layout.addressable() && layout.first_tail_mip < mips
            && subresources.iter().any(|index| (index - plane_base) % mips >= layout.first_tail_mip))
            .then(|| Self {
                layout: layout.clone(), subresources: subresources.iter().map(|index| index - plane_base).collect(),
                ranges: OnceLock::new(),
            })
    }

    fn prepare(&self) {
        self.ranges.get_or_init(|| packed_texel_ranges(&self.layout, self.subresources.iter().copied()));
    }
}

/// Enumerate the same Gen9 element addresses used by the transfer shader.
/// Standard mips retain their conservative spans.
fn packed_texel_ranges(
    layout: &xorcist_formats::texture::Layout,
    subresources: impl Iterator<Item = u32>,
) -> Option<Vec<std::ops::Range<u64>>> {
    let mips = layout.desc.mips;
    let bytes = u64::from(layout.desc.element_bytes);
    let mut ranges = Vec::new();
    for subresource in subresources {
        let (mip, slice) = (subresource % mips, subresource / mips);
        let shape = layout.mips.get(mip as usize)?;
        if shape.tail.is_none() {
            ranges.push(crate::gpudetile::mapped_mip_span(layout, mip, slice)?);
            continue;
        }
        for y in 0..shape.height {
            for x in 0..shape.width {
                let at = layout.offset(mip, x, y, slice).ok()?;
                let end = at.checked_add(bytes).filter(|&end| end <= layout.size)?;
                ranges.push(at..end);
            }
        }
    }
    ranges.sort_unstable_by_key(|range| range.start);
    let mut runs: Vec<std::ops::Range<u64>> = Vec::new();
    for range in ranges {
        if let Some(last) = runs.last_mut().filter(|last| range.start <= last.end) {
            last.end = last.end.max(range.end);
        } else {
            runs.push(range);
        }
    }
    Some(runs)
}

#[derive(Clone)]
pub(crate) struct GpuRead {
    pub(crate) target: Arc<Region>,
    pub(crate) offset: u64,
    pub(crate) bytes: u64,
}

#[derive(Clone)]
pub(crate) struct TextureAccess {
    pub(crate) read: GpuRead,
    pub(crate) writable: bool,
    packed: Option<(u64, Arc<PackedTextureCoverage>)>,
}

impl TextureAccess {
    pub(crate) fn new(read: GpuRead, writable: bool, base: u64, coverage: Option<Arc<PackedTextureCoverage>>) -> Self {
        Self { read, writable, packed: coverage.map(|coverage| (base, coverage)) }
    }

    pub(crate) fn same_range(&self, other: &Self) -> bool {
        self.writable == other.writable && self.read.same_range(&other.read) && match (&self.packed, &other.packed) {
            (None, None) => true,
            (Some((base, a)), Some((other_base, b))) => base == other_base
                && (Arc::ptr_eq(a, b) || a.subresources == b.subresources && a.layout == b.layout),
            _ => false,
        }
    }

    pub(crate) fn prepare_coverage(&self) {
        if let Some((_, coverage)) = &self.packed {
            coverage.prepare();
        }
    }

    fn resolved(&self) -> ResolvedTextureAccess<'_> {
        (&self.read, self.writable, self.packed.as_ref().map(|(base, coverage)| (*base, coverage.as_ref())))
    }
}

#[derive(PartialEq, Eq)]
pub(crate) struct PoolRangeVersion {
    backing: u64,
    mapping: u64,
    range: std::ops::Range<u64>,
    content: u64,
}

/// Snapshot the exact physical intervals of already prepared Direct reads.
/// The caller must retain DirectUses until it issues the build or the reuse.
/// Imported ordinary XMem can still have unpublished legacy Shadow writers.
pub(crate) fn finished_pool_versions(reads: &[GpuRead]) -> Option<Vec<PoolRangeVersion>> {
    if reads.is_empty() {
        return None;
    }
    let _publication = lock(&BINDINGS);
    let mut versions = Vec::new();
    for read in reads {
        let Storage::Buffer { mappings, .. } = &read.target.storage else { return None };
        let end = read.offset.checked_add(read.bytes)?;
        let mappings = lock(mappings);
        for tile in read.offset / TILE..end.div_ceil(TILE) {
            let mapping = mappings.get(tile as usize)?;
            let page = mapping.page.as_ref()?;
            let backing = &page.backing;
            if backing.ordinary.is_some() {
                return None;
            }
            let base = backing.tile_offset(page.index);
            let virtual_offset = tile * TILE;
            let range = base + read.offset.saturating_sub(virtual_offset)..base + (end - virtual_offset).min(TILE);
            let mut producers = lock(&backing.producers);
            backing.publish_finished(&mut producers);
            if producers.iter().any(|(_, pending)| pending.start < range.end && range.start < pending.end) {
                return None;
            }
            versions.push(PoolRangeVersion {
                backing: backing.generation,
                mapping: mapping.generation,
                content: backing.content.latest(range.clone())?.generation,
                range,
            });
        }
    }
    Some(versions)
}

pub(crate) struct MappingUpload {
    _allocator: ID3D12CommandAllocator,
    commands: ID3D12GraphicsCommandList7,
    retained: Vec<(Arc<Backing>, ID3D12Resource)>,
    cpu_writes: Vec<(usize, usize)>,
    #[cfg(feature = "diagnostics")]
    capture: crate::replay::record::refresh::RefreshPages,
}

impl MappingUpload {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        // SAFETY: this upload owns its allocator and Direct command list.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let commands: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            #[cfg(feature = "diagnostics")]
            tracing::debug!(target: "xorcist_gpu::recording", list = ?commands.as_raw(),
                allocator = ?allocator.as_raw(), "ordinary mapping transfer created");
            #[cfg(test)]
            measurements::ALLOCATIONS.fetch_add(2, Ordering::Relaxed);
            Ok(Self {
                _allocator: allocator, commands: commands.cast()?, retained: Vec::new(),
                cpu_writes: Vec::new(),
                #[cfg(feature = "diagnostics")]
                capture: Default::default(),
            })
        }
    }

    pub(crate) fn close(&self) -> windows::core::Result<ID3D12CommandList> {
        // SAFETY: only the preparation thread records into this fresh list.
        unsafe { self.commands.Close()? };
        self.commands.cast()
    }

    pub(crate) fn cpu_writes(&self) -> &[(usize, usize)] {
        &self.cpu_writes
    }

    pub(crate) fn publish_writes(&self, through: u64) {
        for (backing, _) in &self.retained {
            backing.publish_split(|producers| producers.iter().take_while(|(fence, _)| fence.complete(through)).count());
        }
    }
}

pub(crate) struct SectionDepthVersion {
    mapping: u64,
    backing: u64,
    content: u64,
    external_writes: u64,
}

impl GpuRead {
    fn section_depth_pages<R>(
        &self, with: impl FnOnce(std::slice::Iter<'_, Mapping>, u64) -> R,
    ) -> Option<R> {
        if !self.target.is_section_texture() || !self.target.section_is_current() {
            return None;
        }
        let Storage::Buffer { mappings, .. } = &self.target.storage else { return None };
        let tiles = self.tiles();
        Some(with(lock(mappings).get(tiles.clone())?.iter(), tiles.start as u64))
    }

    pub(crate) fn section_depth_versions(&self) -> Option<Vec<SectionDepthVersion>> {
        self.section_depth_pages(|pages, first| pages.enumerate().map(|(index, mapping)| {
            let page = mapping.page.as_ref()?;
            let start = page.backing.tile_offset(page.index);
            let tile = (first + index as u64) * TILE;
            let range = physical_span(start, tile, &(self.offset..self.offset + self.bytes));
            Some(SectionDepthVersion { mapping: mapping.generation, backing: page.backing.generation,
                content: page.backing.content.latest(range)?.generation,
                external_writes: page.backing.external_writes() })
        }).collect())?
    }

    pub(crate) fn section_depth_current(&self, versions: &[SectionDepthVersion]) -> bool {
        self.section_depth_pages(|pages, first| pages.len() == versions.len()
            && pages.zip(versions).enumerate().all(|(index, (mapping, version))| {
                let Some(page) = &mapping.page else { return false };
                let start = page.backing.tile_offset(page.index);
                let tile = (first + index as u64) * TILE;
                let range = physical_span(start, tile, &(self.offset..self.offset + self.bytes));
                mapping.generation == version.mapping && page.backing.generation == version.backing
                    && page.backing.external_writes() == version.external_writes
                    && !page.backing.content.cpu_write_since(range, version.content)
            })).unwrap_or(false)
    }

    pub(crate) fn overlaps_section_write(&self, write: &GpuWrite) -> bool {
        let Storage::Buffer { ordinary, .. } = &write.target.storage else { return false };
        self.target.is_section_texture() && ordinary.load(Ordering::Acquire) && write.relative_stores().any(|store| {
            dma_ranges(&write.target, write.offset + store.start, store.end - store.start).into_iter().any(|range| {
                range.backing.ordinary.as_ref().is_some_and(|page| !self.target.disjoint_section_range(
                    self.offset, self.bytes, &[(page.section, range.physical.start, (range.physical.end - range.physical.start) as usize)]))
            })
        })
    }

    pub(crate) fn validate_backing(&self) -> windows::core::Result<()> {
        self.target.validate_section()?;
        if let Some(shadow) = self.target.private_shadow() {
            validate_private_shadow(shadow)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn published_stencil_clear(&self) -> Option<u8> {
        let HtileWrite::Clear { stencil, .. } = self.published_htile_write()? else { return None };
        stencil
    }

    pub(crate) fn published_htile_write(&self) -> Option<HtileWrite> {
        let Storage::Buffer { mappings, .. } = &self.target.storage else { return None };
        let mappings = lock(mappings);
        let page = mappings.get((self.offset / TILE) as usize)?.page.as_ref()?;
        if self.offset % TILE + self.bytes > TILE {
            return None;
        }
        let offset = page.backing.tile_offset(page.index) + self.offset % TILE;
        page.backing.content.covering_htile_write(offset..offset + self.bytes)
    }

    fn tiles(&self) -> std::ops::Range<usize> {
        (self.offset / TILE) as usize..(self.offset + self.bytes).div_ceil(TILE) as usize
    }

    pub(crate) fn same_range(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.target, &other.target) && self.offset == other.offset && self.bytes == other.bytes
    }

    pub(crate) fn refresh(&self, device: &ID3D12Device, upload: &mut Option<MappingUpload>) -> windows::core::Result<()> {
        self.validate_backing()?;
        if self.target.private_shadow().is_some() {
            return Ok(());
        }
        let Storage::Buffer { native, mappings, ordinary, .. } = &self.target.storage else { unreachable!() };
        if !ordinary.load(Ordering::Acquire) {
            return Ok(());
        }
        #[cfg(test)]
        let started = std::time::Instant::now();
        let first = self.offset / TILE;
        let end = (self.offset + self.bytes).div_ceil(TILE);
        let mappings = lock(mappings);
        for (i, mapping) in mappings[first as usize..end as usize].iter().enumerate() {
            let Some(backing) = mapping.page.as_ref().map(|page| &page.backing) else { continue };
            let Some(page) = &backing.ordinary else { continue };
            let ranges = backing.refresh_ranges(page);
            if ranges.is_empty() {
                continue;
            }
            if upload.is_none() {
                *upload = Some(MappingUpload::new(device)?);
            }
            let list = upload.as_mut().unwrap();
            list.retained.push((backing.clone(), native.clone()));
            let offset = (first + i as u64) * TILE;
            #[cfg(feature = "diagnostics")]
            let mut observed = if crate::replay::record::on() {
                let bytes = ranges.iter().map(|range| range.end - range.start).sum();
                list.capture.reserve(device, &page.source.buffer, bytes,
                    crate::replay::record::refresh::Direction::Refresh)?
            } else {
                None
            };
            // SAFETY: the retained imported source covers one committed tile.
            // The destination is a buffer already mapped on the Direct queue.
            unsafe {
                list.commands.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(native)]);
                crate::list::native_copy_barrier(&list.commands, native, D3D12_BARRIER_ACCESS_COPY_DEST, false);
                {
                    // The Player uses a private immutable upload source for
                    // this refresh. Keep the actual imported source on GPU.
                    #[cfg(feature = "diagnostics")]
                    let _hidden_source = observed.as_ref().map(|_| crate::replay::record::unrecorded());
                    crate::list::native_copy_barrier(&list.commands, &page.source.buffer, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
                    for range in &ranges {
                        let within_tile = range.start - page.offset;
                        #[cfg(test)]
                        {
                            measurements::UPLOAD_BYTES.fetch_add(range.end - range.start, Ordering::Relaxed);
                            measurements::COPIES.fetch_add(1, Ordering::Relaxed);
                        }
                        list.commands.CopyBufferRegion(native, offset + within_tile,
                            &page.source.buffer, page.source.bias + within_tile, range.end - range.start);
                    }
                    crate::list::native_copy_barrier(&list.commands, &page.source.buffer, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
                }
                #[cfg(feature = "diagnostics")]
                if let Some(snapshot) = observed.as_mut() {
                    for range in &ranges {
                        snapshot.copy(&list.commands, native, offset + range.start - page.offset, range.end - range.start);
                    }
                }
                crate::list::native_copy_barrier(&list.commands, native, D3D12_BARRIER_ACCESS_COPY_DEST, true);
            }
            #[cfg(feature = "diagnostics")]
            if let Some(snapshot) = observed {
                snapshot.observe(&list.commands, native,
                    ranges.iter().map(|range| (offset + range.start - page.offset, range.end - range.start)));
            }
        }
        #[cfg(test)]
        measurements::PREPARATION_NS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(())
    }
}

struct Pending {
    _residency: Option<crate::residency::trace::Hold>,
    value: u64,
    // Both the reserved resource and all displaced physical tiles are live
    // until the queue reaches the mapping fence.
    _targets: Vec<Arc<Region>>,
    _old: Vec<Page>,
    _upload: Option<MappingUpload>,
    dma: Option<DmaResources>,
    compute: Option<ComputeRetirement>,
}

type DmaCommands = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

struct DmaResources {
    commands: DmaCommands,
    _backings: Vec<Arc<Backing>>,
    mirrors: Vec<Arc<Backing>>,
    #[cfg(feature = "diagnostics")]
    _capture: crate::replay::record::refresh::RefreshPages,
}

struct ComputeRetirement {
    _accelerations: Vec<Arc<crate::hwrt::HostAs>>,
    _flight: ComputeFlight,
    _backings: PhysicalTiles,
    copies: Vec<DmaCommands>,
    depth_packets: Vec<DmaCommands>,
    _depth_sources: Vec<Arc<crate::resource::HostTexture>>,
    _depth_scratch: Vec<ID3D12Resource>,
    mirrors: Vec<Arc<Backing>>,
    #[cfg(feature = "diagnostics")]
    _capture: crate::replay::record::refresh::RefreshPages,
}

struct Timeline {
    fence: ID3D12Fence,
    next: u64,
    pending: VecDeque<Pending>,
    guests: BTreeMap<usize, u64>,
}

static DIRECT: Mutex<Option<Timeline>> = Mutex::new(None);
static PENDING: AtomicBool = AtomicBool::new(false);

struct MappingLane {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// Keeps reservation order and D3D12 issue order identical on this queue.
    commit: Mutex<()>,
    pending: Mutex<(u64, VecDeque<Pending>)>,
    published: AtomicU64,
    completion: std::sync::mpsc::Sender<(Arc<MappingLane>, u64)>,
    worker: std::sync::OnceLock<Option<std::sync::mpsc::Sender<NativeWork>>>,
    preparing: AtomicUsize,
    idle_dma: Mutex<Vec<DmaCommands>>,
    idle_compute: Mutex<Vec<DmaCommands>>,
    depth_lane: std::sync::OnceLock<windows::core::Result<DepthLane>>,
    idle_depth: Mutex<Vec<DmaCommands>>,
}

static MAPPING_LANES: std::sync::LazyLock<Mutex<BTreeMap<usize, Arc<MappingLane>>>> =
    std::sync::LazyLock::new(Mutex::default);

fn mapping_lane(
    device: &ID3D12Device, guest: usize, kind: D3D12_COMMAND_LIST_TYPE, priority: i32,
) -> windows::core::Result<Arc<MappingLane>> {
    if let Some(lane) = lock(&MAPPING_LANES).get(&guest).cloned() {
        return Ok(lane);
    }
    // SAFETY: the queue and completion fence belong to the live adapter.
    let (queue, fence) = unsafe {
        (device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: kind,
            Priority: priority,
            ..Default::default()
        })?, device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?)
    };
    let (completion, pending) = std::sync::mpsc::channel::<(Arc<MappingLane>, u64)>();
    std::thread::Builder::new().name(format!("xorcist-gpu-mapping-{guest}")).spawn(move || {
        while let Ok((lane, value)) = pending.recv() {
            if let Err(error) = unsafe { lane.fence.SetEventOnCompletion(value, Default::default()) } {
                crate::host::fail(format_args!("waiting for the guest native mapping failed: {error}"));
            }
            let done = unsafe { lane.fence.GetCompletedValue() };
            if done == u64::MAX {
                crate::host::fail(format_args!("device removed during a guest native mapping"));
            }
            let completed: Vec<_> = {
                let mut pending = lock(&lane.pending);
                let count = pending.1.iter().take_while(|entry| entry.value <= done).count();
                pending.1.drain(..count).collect()
            };
            for entry in completed {
                if let Some(resources) = entry.dma {
                    for backing in resources.mirrors {
                        lane.publish_split(&backing, entry.value);
                    }
                    let mut idle = lock(&lane.idle_dma);
                    if idle.len() < 8 {
                        idle.push(resources.commands);
                    }
                }
                if let Some(resources) = entry.compute {
                    for backing in resources.mirrors {
                        lane.publish_split(&backing, entry.value);
                    }
                    if !resources.depth_packets.is_empty() {
                        let mut idle = lock(&lane.idle_depth);
                        let room = 8usize.saturating_sub(idle.len());
                        idle.extend(resources.depth_packets.into_iter().take(room));
                    }
                    let mut idle = lock(&lane.idle_compute);
                    let room = 8usize.saturating_sub(idle.len());
                    idle.extend(resources.copies.into_iter().take(room));
                }
                lane.published.store(entry.value, Ordering::Release);
            }
            crate::queue::release_held();
        }
    }).map_err(|_| windows::core::Error::empty())?;
    let lane = Arc::new(MappingLane {
        queue, fence, commit: Mutex::default(), pending: Mutex::default(), published: AtomicU64::new(0),
        completion, worker: Default::default(), preparing: AtomicUsize::new(0),
        idle_dma: Mutex::default(), idle_compute: Mutex::default(),
        depth_lane: Default::default(), idle_depth: Mutex::default(),
    });
    Ok(lock(&MAPPING_LANES).entry(guest).or_insert(lane).clone())
}

#[cfg(all(test, feature = "diagnostics"))]
pub(crate) fn copy_queue_for_capture_fixture(device: &ID3D12Device, guest: usize) -> windows::core::Result<ID3D12CommandQueue> {
    Ok(mapping_lane(device, guest, D3D12_COMMAND_LIST_TYPE_COPY, 0)?.queue.clone())
}

#[cfg(all(test, feature = "diagnostics"))]
pub(crate) fn compute_queue_for_capture_fixture(device: &ID3D12Device, guest: usize) -> windows::core::Result<ID3D12CommandQueue> {
    Ok(mapping_lane(device, guest, D3D12_COMMAND_LIST_TYPE_COMPUTE, 0)?.queue.clone())
}

#[cfg(all(test, feature = "diagnostics"))]
pub(crate) fn acceleration_point_fixture(acceleration: &crate::hwrt::HostAs) -> Option<(ID3D12Fence, u64)> {
    let order = lock(&acceleration.order);
    order.producer.as_ref().map(|point| (point.fence.clone(), point.value))
}

#[cfg(all(test, feature = "diagnostics"))]
pub(crate) fn acceleration_read_point_fixture(acceleration: &crate::hwrt::HostAs) -> Option<(ID3D12Fence, u64)> {
    let order = lock(&acceleration.order);
    order.readers.values().next().map(|point| (point.fence.clone(), point.value))
}

#[cfg(all(test, feature = "diagnostics"))]
thread_local! {
    static DIRECT_AS_BOUNDARY: std::cell::Cell<Option<ID3D12Fence>> = const { std::cell::Cell::new(None) };
}

#[cfg(all(test, feature = "diagnostics"))]
pub(crate) fn observe_direct_acceleration_boundary(fence: ID3D12Fence) {
    DIRECT_AS_BOUNDARY.with(|signal| assert!(signal.replace(Some(fence)).is_none()));
}

pub(crate) fn mapping_ready(guest: usize) -> bool {
    let Some(lane) = lock(&MAPPING_LANES).get(&guest).cloned() else { return true };
    if lane.preparing.load(Ordering::Acquire) != 0 {
        return false;
    }
    let issued = lock(&lane.pending).0;
    let done = unsafe { lane.fence.GetCompletedValue() };
    if done == u64::MAX {
        crate::host::fail(format_args!("device removed during a guest native mapping"));
    }
    done >= issued && lane.published.load(Ordering::Acquire) >= issued
}

pub(crate) fn native_committed(guest: usize) -> bool {
    lock(&MAPPING_LANES).get(&guest).is_none_or(|lane| lane.preparing.load(Ordering::Acquire) == 0)
}

#[derive(Clone)]
pub(crate) struct DmaCopy {
    pub(crate) source: Arc<Region>,
    pub(crate) destination: Arc<Region>,
    pub(crate) source_offset: u64,
    pub(crate) destination_offset: u64,
    pub(crate) bytes: u64,
}

pub(crate) type DmaRecording = Arc<[DmaCopy]>;

struct DmaFlight {
    lane: Arc<MappingLane>,
    lists: Vec<DmaRecording>,
}

enum NativeWork {
    Dma(DmaFlight),
    Compute(Arc<MappingLane>, ComputeFlight),
    Remap(Arc<MappingLane>, Batch),
}

struct ComputeFlight(Vec<crate::list::Detached>);

// SAFETY: like the Direct queue's Job::Run, this transports sealed recordings.
// The worker reads immutable plans under their locks and owns the lease until
// the D3D12 fence. No recording is reset or modified on the worker.
unsafe impl Send for ComputeFlight {}

#[cfg(test)]
static DMA_ALLOCATED: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static DMA_REUSED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
pub(crate) fn dma_allocations() -> (u64, u64) {
    (DMA_ALLOCATED.load(Ordering::Relaxed), DMA_REUSED.load(Ordering::Relaxed))
}

#[cfg(test)]
pub(crate) fn gate_dma_fixture(guest: usize, fence: &ID3D12Fence) -> windows::core::Result<u64> {
    let lane = lock(&MAPPING_LANES).get(&guest).cloned().ok_or_else(windows::core::Error::empty)?;
    unsafe { lane.queue.Wait(fence, 1)? };
    Ok(lock(&lane.pending).0)
}

#[cfg(test)]
pub(crate) fn dma_marker_fixture(guest: usize) -> u64 {
    lock(&MAPPING_LANES).get(&guest).map_or(0, |lane| lock(&lane.pending).0)
}

#[cfg(test)]
pub(crate) fn native_work_count(guest: usize) -> usize {
    lock(&MAPPING_LANES).get(&guest).map_or(0, |lane| lane.preparing.load(Ordering::Acquire))
}

pub(crate) fn submit_dma(
    device: &ID3D12Device, guest: usize, priority: i32, lists: Vec<DmaRecording>,
) -> windows::core::Result<()> {
    let lane = mapping_lane(device, guest, D3D12_COMMAND_LIST_TYPE_COPY, priority)?;
    enqueue_native(device, guest, &lane, NativeWork::Dma(DmaFlight { lane: lane.clone(), lists }))
}

pub(crate) fn submit_compute(
    device: &ID3D12Device, guest: usize, priority: i32, lists: Vec<crate::list::Detached>,
) -> windows::core::Result<()> {
    let lane = mapping_lane(device, guest, D3D12_COMMAND_LIST_TYPE_COMPUTE, priority)?;
    enqueue_native(device, guest, &lane, NativeWork::Compute(lane.clone(), ComputeFlight(lists)))
}

pub(crate) fn submit_remap(
    device: &ID3D12Device, guest: usize, kind: D3D12_COMMAND_LIST_TYPE, priority: i32, batch: Batch,
) -> windows::core::Result<()> {
    let lane = mapping_lane(device, guest, kind, priority)?;
    enqueue_native(device, guest, &lane, NativeWork::Remap(lane.clone(), batch))
}

fn enqueue_native(device: &ID3D12Device, guest: usize, lane: &Arc<MappingLane>, work: NativeWork) -> windows::core::Result<()> {
    let worker = lane.worker.get_or_init(|| {
        let (sender, receiver) = std::sync::mpsc::channel::<NativeWork>();
        let device = device.clone();
        std::thread::Builder::new().name(format!("xorcist-native-queue-{guest}")).spawn(move || {
            while let Ok(work) = receiver.recv() {
                let (lane, result) = match work {
                    NativeWork::Dma(flight) => (flight.lane.clone(), flight.commit(&device)),
                    NativeWork::Compute(lane, lists) => {
                        let result = lane.commit_compute(&device, lists);
                        (lane, result)
                    }
                    NativeWork::Remap(lane, batch) => {
                        let result = batch.issue_native(&device, &lane);
                        (lane, result)
                    }
                };
                if let Err(error) = result {
                    crate::host::fail(format_args!("guest native queue flight failed: {error}"));
                }
                if lane.preparing.fetch_sub(1, Ordering::Release) == 1 {
                    crate::queue::release_held();
                }
            }
        }).ok()?;
        Some(sender)
    }).as_ref().ok_or_else(windows::core::Error::empty)?;
    lane.preparing.fetch_add(1, Ordering::AcqRel);
    if worker.send(work).is_err() {
        crate::host::fail(format_args!("guest native queue worker stopped"));
    }
    Ok(())
}

struct DmaRange {
    backing: Arc<Backing>,
    physical: std::ops::Range<u64>,
    virtual_offset: u64,
}

type PhysicalTiles = BTreeMap<(usize, u64), Arc<Backing>>;

fn physical_span(base: u64, tile: u64, range: &std::ops::Range<u64>) -> std::ops::Range<u64> {
    base + range.start.saturating_sub(tile)..base + (range.end - tile).min(TILE)
}

fn dma_ranges(region: &Region, offset: u64, bytes: u64) -> Vec<DmaRange> {
    let Storage::Buffer { mappings, .. } = &region.storage else { unreachable!() };
    let end = offset + bytes;
    let mappings = lock(mappings);
    (offset / TILE..end.div_ceil(TILE)).map(|index| {
        let page = mappings[index as usize].page.as_ref()
            .unwrap_or_else(|| crate::host::fail(format_args!("DMA touches an unmapped guest tile")));
        let tile = index * TILE;
        let base = page.backing.tile_offset(page.index);
        DmaRange {
            backing: page.backing.clone(),
            physical: physical_span(base, tile, &(offset..end)),
            virtual_offset: offset.max(tile),
        }
    }).collect()
}

/// Call inside the same binding transaction that publishes the accesses.
/// Different VAs may map a shared backing, or even repeat one physical page.
fn mapped_texture_conflict<'a>(ranges: impl Iterator<Item = (&'a GpuRead, bool)>) -> Option<&'static str> {
    let mut ranges = ranges.peekable();
    let first = ranges.next()?;
    // A single interval contained within one tile cannot overlap itself.
    if ranges.peek().is_none() && first.0.offset % TILE + first.0.bytes <= TILE {
        return None;
    }
    let mut physical = Vec::new();
    for (read, write) in std::iter::once(first).chain(ranges) {
        if read.target.private_shadow().is_some() {
            // Private CPU addresses cannot alias one another. A second
            // view of the same placement reuses its guest address.
            let start = read.target.address() + read.offset;
            physical.push((0, start, start + read.bytes, write));
        } else {
            physical.extend(dma_ranges(&read.target, read.offset, read.bytes).into_iter().map(|range|
                (Arc::as_ptr(&range.backing) as usize, range.physical.start, range.physical.end, write)));
        }
    }
    physical_texture_conflict(physical)
}

/// Retile operates on texels, not the padding in each transfer span. Check
/// exact packed-mip bytes if coarse resolution finds a physical collision.
type ResolvedTextureAccess<'a> = (&'a GpuRead, bool, Option<(u64, &'a PackedTextureCoverage)>);

fn texture_access_check<'a>(accesses: impl Iterator<Item = ResolvedTextureAccess<'a>> + Clone) -> Result<(), TextureAccessError> {
    if !accesses.clone().any(|(_, write, _)| write) {
        return Ok(());
    }
    let Some(coarse_conflict) = mapped_texture_conflict(accesses.clone().map(|(read, write, _)| (read, write))) else { return Ok(()) };
    if !accesses.clone().any(|(_, _, packed)| packed.is_some()) {
        return Err(TextureAccessError::Conflict(coarse_conflict));
    }
    if accesses.clone().any(|(_, _, packed)| packed.is_some_and(|(_, packed)| packed.ranges.get().is_none())) {
        return Err(TextureAccessError::RequiresCoverage);
    }
    let mut exact = Vec::new();
    for (read, writable, packed) in accesses {
        if read.target.private_shadow().is_some() {
            let start = read.target.address() + read.offset;
            exact.push((0, start, start + read.bytes, writable));
            continue;
        }
        let ranges = packed.and_then(|(base, packed)|
            packed.ranges.get().expect("prepared packed texture ranges").as_ref().map(|bytes| (base, bytes)));
        if let Some((base, bytes)) = ranges {
            let Storage::Buffer { mappings, .. } = &read.target.storage else { unreachable!() };
            let mappings = lock(mappings);
            for range in bytes {
                let range = (base + range.start).max(read.offset)..(base + range.end).min(read.offset + read.bytes);
                if range.is_empty() {
                    continue;
                }
                for index in range.start / TILE..range.end.div_ceil(TILE) {
                    let page = mappings[index as usize].page.as_ref()
                        .unwrap_or_else(|| crate::host::fail(format_args!("packed texture touches an unmapped guest tile")));
                    let physical = physical_span(page.backing.tile_offset(page.index), index * TILE, &range);
                    exact.push((Arc::as_ptr(&page.backing) as usize, physical.start, physical.end, writable));
                }
            }
        } else {
            exact.extend(dma_ranges(&read.target, read.offset, read.bytes).into_iter().map(|span|
                (Arc::as_ptr(&span.backing) as usize, span.physical.start, span.physical.end, writable)));
        }
    }
    match physical_texture_conflict(exact) {
        Some(conflict) => Err(TextureAccessError::Conflict(conflict)),
        None => Ok(()),
    }
}

enum TextureAccessError {
    RequiresCoverage,
    Conflict(&'static str),
}

fn physical_texture_conflict(mut physical: Vec<(usize, u64, u64, bool)>) -> Option<&'static str> {
    physical.sort_unstable();
    let (mut backing, mut read_end, mut write_end) = (0, 0, 0);
    for (owner, start, end, write) in physical {
        if owner != backing {
            (backing, read_end, write_end) = (owner, 0, 0);
        }
        if write && start < write_end {
            return Some("volatile texture UAV writes overlap in physical memory within a Dispatch");
        }
        if write && start < read_end || !write && start < write_end {
            return Some("volatile texture SRV and UAV overlap in physical memory within a Dispatch");
        }
        if write {
            write_end = end;
        } else {
            read_end = read_end.max(end);
        }
    }
    None
}

#[cfg(test)]
#[test]
fn mapped_attachment_alias_checks_compare_intervals_in_the_same_backing() {
    // Two colour attachments and one shader read. The first and second
    // writes use disjoint byte ranges on the same physical backing.
    let mut accesses = vec![(1, 0, 64, true), (1, 64, 128, true), (2, 32, 96, false)];
    assert!(physical_texture_conflict(accesses.clone()).is_none());
    // The same shader view has been remapped onto the colour backing.
    accesses[2].0 = 1;
    assert!(physical_texture_conflict(accesses.clone()).unwrap().contains("SRV and UAV overlap"));
    // Two writable views overlap by just one byte after remapping.
    accesses.remove(2);
    accesses[1].1 -= 1;
    assert!(physical_texture_conflict(accesses).unwrap().contains("UAV writes overlap"));
}

#[cfg(test)]
#[test]
fn mapped_depth_alias_checks_respect_read_only_planes() {
    let conflicts = |flags| {
        let desc = D3D12_DEPTH_STENCIL_VIEW_DESC { Flags: flags, ..Default::default() };
        let writes = crate::host::depth_twin::dsv_writable_planes(&desc, 2);
        let depth_read = (1, 16, 48, false);
        let stencil_read = (1, 144, 176, false);
        let planes = [(1, 0, 64, writes & 1 != 0), (1, 128, 192, writes & 2 != 0)];
        (physical_texture_conflict([planes[0], planes[1], depth_read].to_vec()).is_some(),
            physical_texture_conflict([planes[0], planes[1], stencil_read].to_vec()).is_some())
    };
    assert_eq!(conflicts(D3D12_DSV_FLAG_NONE), (true, true));
    assert_eq!(conflicts(D3D12_DSV_FLAG_READ_ONLY_DEPTH), (false, true));
    assert_eq!(conflicts(D3D12_DSV_FLAG_READ_ONLY_STENCIL), (true, false));
    assert_eq!(conflicts(D3D12_DSV_FLAG_READ_ONLY_DEPTH | D3D12_DSV_FLAG_READ_ONLY_STENCIL), (false, false));
}

/// Direct resource reservations are held by preparation before this check,
/// so the mapping cannot change between validation and execution.
pub(crate) fn check_graphics_aliases(groups: &[Vec<TextureAccess>]) -> Option<&[TextureAccess]> {
    if groups.is_empty() {
        return None;
    }
    let _publication = lock(&BINDINGS);
    for accesses in groups {
        match texture_access_check(accesses.iter().map(TextureAccess::resolved)) {
            Ok(()) => {}
            Err(TextureAccessError::RequiresCoverage) => return Some(accesses),
            Err(TextureAccessError::Conflict(_)) =>
                crate::host::fail(format_args!("mapped graphics: attachment and resource accesses overlap in physical memory")),
        }
    }
    None
}

fn dma_transfer(
    commands: &ID3D12GraphicsCommandList, destination: &ID3D12Resource, dst: u64,
    source: &ID3D12Resource, src: u64, bytes: u64,
) {
    let common = D3D12_RESOURCE_STATE_COMMON;
    let copy_source = D3D12_RESOURCE_STATE_COPY_SOURCE;
    let copy_dest = D3D12_RESOURCE_STATE_COPY_DEST;
    // SAFETY: the snapshot holds both buffer resources and all touched pages.
    unsafe {
        commands.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(source), crate::alias_rt::aliasing_barrier(destination)]);
        commands.ResourceBarrier(&[crate::host::transition(source, common, copy_source), crate::host::transition(destination, common, copy_dest)]);
        commands.CopyBufferRegion(destination, dst, source, src, bytes);
        commands.ResourceBarrier(&[crate::host::transition(source, copy_source, common), crate::host::transition(destination, copy_dest, common)]);
    }
}

fn record_split_transfer(
    commands: &ID3D12GraphicsCommandList, native: (&ID3D12Resource, u64), ram: (&ID3D12Resource, u64),
    bytes: u64, upload: bool,
    #[cfg(feature = "diagnostics")] device: &ID3D12Device,
    #[cfg(feature = "diagnostics")] capture: &mut crate::replay::record::refresh::RefreshPages,
) {
    #[cfg(feature = "diagnostics")]
    let observed = {
        use crate::replay::record::refresh::Direction;
        capture.reserve_transfer(device, ram.0, bytes, if upload { Direction::Refresh } else { Direction::Mirror })
    };
    {
        #[cfg(feature = "diagnostics")]
        let _hidden_import = observed.as_ref().map(|_| crate::replay::record::unrecorded());
        let (destination, source) = if upload { (native, ram) } else { (ram, native) };
        dma_transfer(commands, destination.0, destination.1, source.0, source.1, bytes);
    }
    #[cfg(feature = "diagnostics")]
    if let Some(snapshot) = observed {
        snapshot.observe_transfer(commands, native.0, native.1, bytes);
    }
}

fn record_dma(
    commands: &ID3D12GraphicsCommandList, copy: &DmaCopy, sources: &[DmaRange], destinations: &[DmaRange],
    #[cfg(feature = "diagnostics")] device: &ID3D12Device,
    #[cfg(feature = "diagnostics")] capture: &mut crate::replay::record::refresh::RefreshPages,
) {
    let source = copy.source.buffer().unwrap();
    let destination = copy.destination.buffer().unwrap();
    if sources.iter().all(|span| span.backing.ordinary.is_none()) {
        dma_transfer(commands, destination, copy.destination_offset, source, copy.source_offset, copy.bytes);
    } else {
        for span in sources {
            let dst = copy.destination_offset + span.virtual_offset - copy.source_offset;
            let bytes = span.physical.end - span.physical.start;
            if let Some(page) = &span.backing.ordinary {
                // The preceding producer already mirrors GPU writes to RAM.
                // Copy can source the exact bytes there without a hydration.
                record_split_transfer(commands, (destination, dst),
                    (&page.source.buffer, page.source.bias + span.physical.start - page.offset), bytes, true,
                    #[cfg(feature = "diagnostics")] device,
                    #[cfg(feature = "diagnostics")] capture,
                );
            } else {
                dma_transfer(commands, destination, dst, source, span.virtual_offset, bytes);
            }
        }
    }
    for span in destinations {
        if let Some(page) = &span.backing.ordinary {
            let bytes = span.physical.end - span.physical.start;
            record_split_transfer(commands, (destination, span.virtual_offset),
                (&page.source.buffer, page.source.bias + span.physical.start - page.offset), bytes, false,
                #[cfg(feature = "diagnostics")] device,
                #[cfg(feature = "diagnostics")] capture,
            );
            #[cfg(test)]
            {
                measurements::MIRROR_BYTES.fetch_add(bytes, Ordering::Relaxed);
                measurements::COPIES.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

impl DmaFlight {
    fn commit(&self, device: &ID3D12Device) -> windows::core::Result<()> {
        let copies: Vec<_> = self.lists.iter().flat_map(|list| list.iter()).collect();
        if copies.is_empty() {
            return Ok(());
        }
        let mut targets = Vec::new();
        let idle = lock(&self.lane.idle_dma).pop();
        let (allocator, commands) = if let Some((allocator, commands)) = idle {
            // SAFETY: this pair was returned after its own queue fence.
            unsafe {
                allocator.Reset()?;
                commands.Reset(&allocator, None)?;
            }
            #[cfg(test)]
            DMA_REUSED.fetch_add(1, Ordering::Relaxed);
            (allocator, commands)
        } else {
            let allocator: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)? };
            let commands: ID3D12GraphicsCommandList =
                unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)? };
            #[cfg(test)]
            DMA_ALLOCATED.fetch_add(1, Ordering::Relaxed);
            (allocator, commands)
        };
        for copy in &copies {
            for region in [&copy.source, &copy.destination] {
                if !targets.iter().any(|target| Arc::ptr_eq(target, region)) {
                    targets.push(region.clone());
                }
            }
        }
        let _commit = lock(&self.lane.commit);
        let mut publication = lock(&BINDINGS);
        let (tiles, resolved) = loop {
            let mut tiles = PhysicalTiles::new();
            let mut resolved = Vec::with_capacity(copies.len());
            for copy in &copies {
                let sources = dma_ranges(&copy.source, copy.source_offset, copy.bytes);
                let destinations = dma_ranges(&copy.destination, copy.destination_offset, copy.bytes);
                if sources.iter().any(|src| destinations.iter().any(|dst| {
                    Arc::ptr_eq(&src.backing, &dst.backing)
                        && src.physical.start < dst.physical.end && dst.physical.start < src.physical.end
                })) {
                    crate::host::fail(format_args!("DMA source and destination overlap in physical memory"));
                }
                for span in sources.iter().chain(&destinations) {
                    let offset = span.physical.start / TILE * TILE;
                    tiles.entry((Arc::as_ptr(&span.backing) as usize, offset)).or_insert_with(|| span.backing.clone());
                }
                resolved.push((sources, destinations));
            }
            if targets.iter().all(|target| !lock(&target.order).preparing_direct)
                && tiles.iter().all(|(&(_, offset), backing)| {
                    backing.tiles.get(offset).is_none_or(|order| !lock(&order).preparing_direct)
                })
            {
                break (tiles, resolved);
            }
            // This waits only on preparation touching these reservations
            // or physical backings. Other guest queues have their own workers.
            publication = BINDINGS_CHANGED.wait(publication).unwrap_or_else(|e| e.into_inner());
        };
        let mut pending = lock(&self.lane.pending);
        let value = pending.0.checked_add(1).filter(|&value| value != u64::MAX).expect("native DMA fence exhausted");
        let point = QueuePoint { queue: self.lane.queue.clone(), fence: self.lane.fence.clone(), value };
        let mut waits = BTreeMap::new();
        let mut collect = |order: &BindingOrder| {
            if let Some(last) = &order.last
                && last.queue.as_raw() != self.lane.queue.as_raw()
            {
                let key = last.fence.as_raw() as usize;
                let point = waits.entry(key).or_insert_with(|| last.clone());
                if last.value > point.value {
                    point.value = last.value;
                }
            }
        };
        for target in &targets {
            collect(&lock(&target.order));
        }
        for (&(_, offset), backing) in &tiles {
            if let Some(order) = backing.tiles.get(offset) {
                collect(&lock(&order));
            }
        }
        for target in &targets {
            lock(&target.order).last = Some(point.clone());
        }
        for (&(_, offset), backing) in &tiles {
            lock(&backing.tiles.at(offset)).last = Some(point.clone());
        }
        let mut mirrors = BTreeMap::new();
        for span in resolved.iter().flat_map(|(_, destinations)| destinations) {
            span.backing.note_external_write();
            let mut producers = lock(&span.backing.producers);
            span.backing.publish_finished(&mut producers);
            producers.push_back((ProducerFence::Native(point.clone()), span.physical.clone()));
            if span.backing.ordinary.is_some() {
                mirrors.entry(Arc::as_ptr(&span.backing) as usize).or_insert_with(|| span.backing.clone());
            }
        }
        pending.0 = value;
        pending.1.push_back(Pending {
            _residency: crate::residency::trace::NATIVE_PENDING.hold(0),
            value, _targets: targets, _old: Vec::new(), _upload: None, compute: None,
            dma: Some(DmaResources {
                commands: (allocator, commands.clone()), _backings: tiles.into_values().collect(), mirrors: mirrors.into_values().collect(),
                #[cfg(feature = "diagnostics")]
                _capture: Default::default(),
            }),
        });
        drop(pending);
        drop(publication);
        // Other queues can now wait on the reserved marker. All driver
        // calls execute outside the common binding publication lock.
        #[cfg(feature = "diagnostics")]
        let mut capture = crate::replay::record::refresh::RefreshPages::default();
        for (copy, (sources, destinations)) in copies.into_iter().zip(&resolved) {
            record_dma(&commands, copy, sources, destinations,
                #[cfg(feature = "diagnostics")]
                device,
                #[cfg(feature = "diagnostics")]
                &mut capture,
            );
        }
        #[cfg(feature = "diagnostics")]
        if !capture.is_empty() {
            // The queue's commit lock prevents a later flight from being
            // appended here. This flight's fence has not been submitted yet.
            let mut pending = lock(&self.lane.pending);
            let Some(dma) = pending.1.back_mut().filter(|entry| entry.value == value)
                .and_then(|entry| entry.dma.as_mut()) else {
                crate::host::fail(format_args!("native DMA lost its observation resources before submission"));
            };
            dma._capture = capture;
        }
        let submitted = unsafe { commands.Close() }.and_then(|()| commands.cast::<ID3D12CommandList>())
            .unwrap_or_else(|error| crate::host::fail(format_args!("native DMA was published but the list could not be closed: {error}")));
        for wait in waits.into_values() {
            if let Err(error) = wait.wait(&self.lane.queue) {
                crate::host::fail(format_args!("native DMA dependency was published but its Wait failed: {error}"));
            }
        }
        unsafe {
            self.lane.queue.ExecuteCommandLists(&[Some(submitted)]);
            if let Err(error) = self.lane.queue.Signal(&self.lane.fence, value) {
                crate::host::fail(format_args!("native DMA was published but its Signal failed: {error}"));
            }
        }
        if self.lane.completion.send((self.lane.clone(), value)).is_err() {
            crate::host::fail(format_args!("native DMA completion worker stopped"));
        }
        Ok(())
    }
}

pub(crate) struct DepthWrite {
    pub(crate) depth: Arc<crate::resource::HostTexture>,
    pub(crate) twin: Arc<crate::resource::Twin>,
    pub(crate) views: Vec<DepthView>,
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct DepthView {
    pub(crate) mip: u32,
    pub(crate) slices: std::ops::Range<u32>,
    pub(crate) stencil: bool,
}

#[derive(Default)]
struct DepthStep<'a> {
    inheritance: Vec<DepthInheritance>,
    barriers: Vec<D3D12_RESOURCE_BARRIER>,
    seeds: Vec<DepthCopy<'a>>,
    publishes: Vec<DepthCopy<'a>>,
}

struct DepthInheritance {
    source: Arc<crate::resource::HostTexture>,
    target: Arc<crate::resource::HostTexture>,
    source_state: D3D12_RESOURCE_STATES,
    target_state: D3D12_RESOURCE_STATES,
}

impl DepthInheritance {
    fn record(&self, device: &ID3D12Device, list: &ID3D12GraphicsCommandList) -> windows::core::Result<ID3D12Resource> {
        let source = &self.source.texture;
        let target = &self.target.texture;
        let src = D3D12_RESOURCE_STATE_COPY_SOURCE;
        let dst = D3D12_RESOURCE_STATE_COPY_DEST;
        // SAFETY: the source belongs to this flight.
        let desc = unsafe { source.GetDesc() };
        let count = u32::from(desc.MipLevels) * u32::from(desc.DepthOrArraySize);
        let mut single = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default()];
        let mut multiple;
        let footprints: &mut [_] = if count == 1 {
            &mut single
        } else {
            multiple = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
            &mut multiple
        };
        let mut bytes = 0;
        let mut scratch: Option<ID3D12Resource> = None;
        // SAFETY: layouts were matched against the active owner. The single
        // D32 plane has one footprint for each mip and array slice.
        unsafe {
            device.GetCopyableFootprints(&desc, 0, count, 0,
                Some(footprints.as_mut_ptr()), None, None, Some(&mut bytes));
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE, &buffer_desc(bytes), dst, None, &mut scratch,
            )?;
        }
        let scratch = scratch.ok_or_else(windows::core::Error::empty)?;
        let at = |resource: &ID3D12Resource, index| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed lifetime is covered by the flight.
            pResource: unsafe { std::mem::transmute_copy(resource) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: index },
        };
        let buffer = |footprint| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: scratch is returned to the submission's retirement record.
            pResource: unsafe { std::mem::transmute_copy(&scratch) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let move_to = |resource, before, after| {
            if before != after {
                unsafe { list.ResourceBarrier(&[crate::host::transition(resource, before, after)]) };
            }
        };
        // The source is still active until its bytes are captured. Activate
        // the destination only after every source subresource was captured.
        // Initializing a DSV alias must preserve all of its subresources.
        unsafe {
            move_to(source, self.source_state, src);
            for (index, &footprint) in footprints.iter().enumerate() {
                list.CopyTextureRegion(&buffer(footprint), 0, 0, 0, &at(source, index as u32), None);
            }
            move_to(source, src, self.source_state);
            list.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(target)]);
            move_to(&scratch, dst, src);
            move_to(target, self.target_state, dst);
            for (index, &footprint) in footprints.iter().enumerate() {
                list.CopyTextureRegion(&at(target, index as u32), 0, 0, 0, &buffer(footprint), None);
            }
            move_to(target, dst, self.target_state);
        }
        Ok(scratch)
    }
}

struct DepthCopy<'a> {
    write: &'a DepthWrite,
    depth_state: D3D12_RESOURCE_STATES,
    colour_state: D3D12_RESOURCE_STATES,
    plane_state: D3D12_RESOURCE_STATES,
    inherit_seed: Option<DepthInheritance>,
    seed_views: Vec<DepthView>,
    activate: bool,
}

impl DepthCopy<'_> {
    fn record(&self, list: &ID3D12GraphicsCommandList, seed: bool) -> windows::core::Result<()> {
        use crate::host::depth_twin::{ClearScope, record_plane_pass, record_twin_copy, seed_scoped, seed_twins};
        let twin = &self.write.twin;
        let (depth, depth_state) = self.inherit_seed.as_ref().map_or(
            (&self.write.depth.texture, self.depth_state),
            |inherit| (&inherit.source.texture, inherit.source_state),
        );
        let colour = &twin.colour.texture;
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let src = D3D12_RESOURCE_STATE_COPY_SOURCE;
        let dst = D3D12_RESOURCE_STATE_COPY_DEST;
        let move_to = |resource, before, after| {
            if before != after {
                // SAFETY: this flight retains the live resource and owns the Direct list.
                unsafe { list.ResourceBarrier(&[crate::host::transition(resource, before, after)]) };
            }
        };
        if seed {
            move_to(depth, depth_state, src);
            let copies_colour = twin.plane.is_none() || self.seed_views.is_empty()
                || self.seed_views.iter().any(|view| view.stencil);
            let colour_state = if copies_colour { dst } else { uav };
            move_to(colour, self.colour_state, colour_state);
            if let Some(plane) = &twin.plane {
                move_to(&plane.texture, self.plane_state, uav);
            }
            if self.seed_views.is_empty() {
                seed_twins(list, depth, twin)?;
            } else {
                seed_scoped(list, depth, twin, &self.seed_views)?;
            }
            move_to(colour, colour_state, uav);
            move_to(depth, src, depth_state);
        } else if let Some(plane) = &twin.plane {
            let depth_write = D3D12_RESOURCE_STATE_DEPTH_WRITE;
            let pixel_read = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
            let has_stencil = self.write.views.iter().any(|view| view.stencil);
            let has_depth = self.write.views.iter().any(|view| !view.stencil);
            if has_stencil {
                move_to(depth, self.depth_state, dst);
                move_to(colour, uav, src);
                for view in self.write.views.iter().filter(|view| view.stencil) {
                    let scope = ClearScope { mip: view.mip, slices: view.slices.clone(), rects: &[] };
                    record_twin_copy(list, depth, twin, false, Some(&scope));
                }
                move_to(colour, src, uav);
            }
            if has_depth {
                let before = if has_stencil { dst } else { self.depth_state };
                move_to(depth, before, depth_write);
                move_to(&plane.texture, uav, pixel_read);
                for view in self.write.views.iter().filter(|view| !view.stencil) {
                    let scope = ClearScope { mip: view.mip, slices: view.slices.clone(), rects: &[] };
                    record_plane_pass(list, depth, &plane.texture, &twin.plane_views, Some(&scope))?;
                }
                move_to(&plane.texture, pixel_read, uav);
            }
            move_to(depth, if has_depth { depth_write } else { dst }, self.depth_state);
        } else {
            if self.activate {
                // A compatible alias seeds the UAV directly from the old DSV.
                // This full copy is the new DSV's first use after activation.
                unsafe { list.ResourceBarrier(&[crate::alias_rt::aliasing_barrier(depth)]) };
            }
            move_to(depth, self.depth_state, dst);
            move_to(colour, uav, src);
            if self.activate {
                record_twin_copy(list, depth, twin, false, None);
            } else {
                for view in &self.write.views {
                    let scope = ClearScope { mip: view.mip, slices: view.slices.clone(), rects: &[] };
                    record_twin_copy(list, depth, twin, false, Some(&scope));
                }
            }
            move_to(colour, src, uav);
            move_to(depth, dst, self.depth_state);
        }
        Ok(())
    }
}

struct DepthLane {
    queue: ID3D12CommandQueue,
    direct_done: ID3D12Fence,
    compute_done: ID3D12Fence,
    next: AtomicU64,
}

#[cfg(test)]
pub(crate) static DEPTH_HANDOFFS: AtomicU64 = AtomicU64::new(0);

impl MappingLane {
    fn publish_split(&self, backing: &Backing, value: u64) {
        backing.publish_split(|producers| {
            producers.iter().rposition(|(fence, _)| matches!(fence,
                ProducerFence::Native(point) if point.fence.as_raw() == self.fence.as_raw() && point.value == value
            )).map_or(0, |index| index + 1)
        });
    }

    fn transfer_commands(
        device: &ID3D12Device, idle: &Mutex<Vec<DmaCommands>>, kind: D3D12_COMMAND_LIST_TYPE,
    ) -> windows::core::Result<DmaCommands> {
        let pair = lock(idle).pop();
        // SAFETY: pooled pairs retired on their queue and match its type.
        unsafe {
            if let Some((allocator, commands)) = pair {
                allocator.Reset()?;
                commands.Reset(&allocator, None)?;
                Ok((allocator, commands))
            } else {
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
                let commands = device.CreateCommandList(0, kind, &allocator, None)?;
                Ok((allocator, commands))
            }
        }
    }

    fn issue_depth_packet(
        &self, device: &ID3D12Device, step: &DepthStep<'_>, waits: impl IntoIterator<Item = QueuePoint>,
        publish: bool, after_compute: bool, scratch: &mut Vec<ID3D12Resource>,
    ) -> windows::core::Result<DmaCommands> {
        let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
        // SAFETY: queue-local fences protected by the Compute lane's commit.
        let lane = self.depth_lane.get_or_init(|| unsafe {
            Ok(DepthLane {
                queue: device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() })?,
                direct_done: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                compute_done: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                next: AtomicU64::new(0),
            })
        }).as_ref().map_err(Clone::clone)?;
        let value = lane.next.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
            value.checked_add(1).filter(|&value| value != u64::MAX)
        }).expect("depth handoff fence exhausted") + 1;
        let pair = Self::transfer_commands(device, &self.idle_depth, kind)?;
        // SAFETY: the flight owns the recorded pairs and all textures until
        // the Compute completion fence, which follows the last Direct wait.
        unsafe {
            if publish {
                for copy in &step.publishes {
                    copy.record(&pair.1, false)?;
                }
            } else {
                for inherit in &step.inheritance {
                    scratch.push(inherit.record(device, &pair.1)?);
                }
                if !step.barriers.is_empty() {
                    pair.1.ResourceBarrier(&step.barriers);
                }
                for copy in &step.seeds {
                    copy.record(&pair.1, true)?;
                }
            }
            pair.1.Close()?;
            let commands = pair.1.cast()?;
            for wait in waits {
                wait.wait(&lane.queue)?;
            }
            if after_compute {
                self.queue.Signal(&lane.compute_done, value)?;
                lane.queue.Wait(&lane.compute_done, value)?;
            }
            lane.queue.ExecuteCommandLists(&[Some(commands)]);
            lane.queue.Signal(&lane.direct_done, value)?;
            self.queue.Wait(&lane.direct_done, value)?;
        }
        #[cfg(test)]
        DEPTH_HANDOFFS.fetch_add(1, Ordering::Relaxed);
        Ok(pair)
    }

    fn commit_compute(self: &Arc<Self>, device: &ID3D12Device, flight: ComputeFlight) -> windows::core::Result<()> {
        #[cfg(test)]
        let started = std::time::Instant::now();
        let packets = flight.0.iter().map(|list| list.host().compute_packet()).collect::<windows::core::Result<Vec<_>>>()?;
        if packets.is_empty() {
            return Ok(());
        }
        let mut commands = Vec::with_capacity(packets.len());
        let mut recording_order = BTreeMap::new();
        let mut regions = BTreeMap::new();
        let mut access = Vec::new();
        let mut ordering = Vec::new();
        let mut detiles = Vec::new();
        #[cfg(feature = "diagnostics")]
        let mut captured_detiles = crate::replay::record::on().then(|| (0..packets.len()).map(|_| Vec::new()).collect::<Vec<_>>());
        #[cfg(feature = "diagnostics")]
        let mut detile_owners = Vec::new();
        let mut late_texture_dispatches = Vec::new();
        let mut depths = BTreeMap::new();
        let mut acceleration_reads = BTreeMap::new();
        let mut acceleration_writes = BTreeMap::new();
        let mut preceding_acceleration_writes = Vec::new();
        for (index, (command, plan)) in packets.iter().enumerate() {
            if recording_order.insert(command.as_raw() as usize, &flight.0[index].host().compute_order).is_some() {
                return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_INVALIDARG));
            }
            commands.push(command.clone());
            if let Some(plan) = plan {
                for generation in &plan.acceleration_writes {
                    if !generation.built_on_compute() {
                        crate::host::fail(format_args!("native Compute AS builds and copies require submission-time geometry preparation"));
                    }
                    acceleration_writes.insert(Arc::as_ptr(generation) as usize, generation.clone());
                }
                for view in &plan.acceleration_reads {
                    let id = Arc::as_ptr(view) as usize;
                    if !acceleration_writes.contains_key(&id) {
                        acceleration_reads.entry(id).or_insert_with(|| view.clone());
                    }
                }
                depths.extend(plan.depth_reads.iter().map(|view| (view.serial, view.clone())));
                depths.extend(plan.depth_writes.iter().map(|view| (view.depth.serial, view.depth.clone())));
                let snapshot = flight.0[index].descriptor_snapshot();
                for view in snapshot.into_iter().flat_map(|snapshot| snapshot.iter()) {
                    if let crate::descriptor::CapturedView::Acceleration(binding) = view {
                        let generation = binding.resolve(&preceding_acceleration_writes).unwrap_or_else(|| {
                            crate::host::fail(format_args!("native Compute AS table has no issued or preceding-list producer"))
                        });
                        let id = Arc::as_ptr(generation) as usize;
                        if !acceleration_writes.contains_key(&id) {
                            acceleration_reads.entry(id).or_insert_with(|| generation.clone());
                        }
                    }
                }
                preceding_acceleration_writes.extend(plan.acceleration_writes.iter().cloned());
                let first = detiles.len();
                detiles.extend(plan.detiles.iter().map(|detile| (detile, detile.reads_at_execute(snapshot))));
                #[cfg(feature = "diagnostics")]
                if captured_detiles.is_some() {
                    detile_owners.resize(detiles.len(), index);
                }
                late_texture_dispatches.extend(plan.late_texture_dispatches.iter().map(|range| first + range.start..first + range.end));
                let late_accesses = snapshot.into_iter()
                    .flat_map(|views| views.iter().filter_map(crate::descriptor::CapturedView::buffer_access));
                for (target, offset, bytes, write) in plan.reads.iter()
                    .map(|read| (&read.target, read.offset, read.bytes, false))
                    .chain(plan.writes.iter().flat_map(|write| write.relative_stores().map(|range|
                        (&write.target, write.offset + range.start, range.end - range.start, true))))
                    .chain(late_accesses)
                {
                    regions.entry(Arc::as_ptr(target) as usize).or_insert_with(|| target.clone());
                    access.push((index, target.clone(), offset, bytes, write));
                }
                let mut mapped_writes = Vec::<&GpuRead>::new();
                for (detile, reads) in &detiles[first..] {
                    if let Some(alias) = &detile.alias {
                        for read in reads.iter().map(|range| &range.read) {
                            if alias.writable {
                                if mapped_writes.iter().any(|other| other.same_range(read)) {
                                    continue;
                                }
                                mapped_writes.push(read);
                            }
                            regions.entry(Arc::as_ptr(&read.target) as usize).or_insert_with(|| read.target.clone());
                            access.push((index, read.target.clone(), read.offset, read.bytes, alias.writable));
                        }
                    }
                }
                for range in &plan.ordering {
                    regions.entry(Arc::as_ptr(&range.target) as usize).or_insert_with(|| range.target.clone());
                    ordering.push(range);
                }
            }
        }
        // The worker may wait only for these recordings. Acquire the locks
        // by identity, before touching the binding ledger or reserving a
        // queue fence, to avoid lock-order and GPU dependency cycles.
        let mut recordings = loop {
            let held: Vec<_> = recording_order.values().map(|order| lock(&order.0)).collect();
            let busy = held.iter().filter_map(|order| order.as_ref()).find(|point| !point.complete()).cloned();
            let Some(busy) = busy else { break held };
            // This worker may wait for its own FIFO. Other workers can
            // reserve unrelated recordings from this batch during the wait.
            drop(held);
            #[cfg(test)]
            measurements::COMPUTE_RECORDING_WAITS.fetch_add(1, Ordering::Release);
            unsafe { busy.fence.SetEventOnCompletion(busy.value, Default::default())? };
            assert!(busy.complete(), "previous Compute recording did not retire");
        };
        let _commit = lock(&self.commit);
        for ((_, plan), recording) in packets.iter().zip(&flight.0) {
            if let Some(plan) = plan {
                crate::descriptor::check_native_records(&plan.descriptors, recording.descriptor_snapshot());
            }
        }
        #[cfg(test)]
        let awaiting = std::time::Instant::now();
        let mut publication = lock(&BINDINGS);
        let mut physical_aliases = AliasOrders::new();
        for depth in depths.values() {
            if let Some(fp) = &depth.aliased_rt {
                physical_aliases.extend(crate::alias_rt::queue_bindings(fp).into_iter().map(|order| (Arc::as_ptr(&order) as usize, order)));
            }
        }
        #[cfg(test)]
        let mut locked = {
            measurements::COMPUTE_WAIT_NS.fetch_add(awaiting.elapsed().as_nanos() as u64, Ordering::Relaxed);
            std::time::Instant::now()
        };
        let (mut tiles, ordering_tiles, writes, split, accelerations) = 'admission: loop {
            // Validate the captured view's physical ranges after resolving
            // queue-ordered mappings, before reserving any producer fences.
            for range in &late_texture_dispatches {
                let uses = &detiles[range.clone()];
                let accesses = uses.iter().flat_map(|(detile, reads)| detile.alias.iter().flat_map(move |alias|
                    reads.iter().map(move |range| (&range.read, alias.writable,
                        detile.packed_texels.as_ref().map(|packed| (range.read.offset - range.alias_offset, packed))))));
                match texture_access_check(accesses) {
                    Ok(()) => {}
                    Err(TextureAccessError::Conflict(conflict)) =>
                        return Err(windows::core::Error::new(windows::Win32::Foundation::E_INVALIDARG, conflict)),
                    Err(TextureAccessError::RequiresCoverage) => {
                        // Only the immutable layouts survive this unlock.
                        // Recheck all current mappings before reserving them.
                        drop(publication);
                        #[cfg(test)]
                        measurements::COMPUTE_BINDINGS_NS.fetch_add(locked.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        for (detile, _) in uses {
                            if let Some(packed) = &detile.packed_texels {
                                packed.prepare();
                            }
                        }
                        publication = lock(&BINDINGS);
                        #[cfg(test)]
                        { locked = std::time::Instant::now(); }
                        continue 'admission;
                    }
                }
            }
            let mut tiles = PhysicalTiles::new();
            let mut writes = BTreeMap::<usize, (Arc<Backing>, Vec<std::ops::Range<u64>>)>::new();
            let mut split: Vec<Vec<_>> = (0..packets.len()).map(|_| Vec::new()).collect();
            for (index, target, offset, bytes, write) in &access {
                if *bytes == 0 {
                    continue;
                }
                for span in dma_ranges(target, *offset, *bytes) {
                    let tile = span.physical.start / TILE * TILE;
                    tiles.entry((Arc::as_ptr(&span.backing) as usize, tile)).or_insert_with(|| span.backing.clone());
                    if *write {
                        writes.entry(Arc::as_ptr(&span.backing) as usize)
                            .or_insert_with(|| (span.backing.clone(), Vec::new())).1.push(span.physical.clone());
                    }
                    if span.backing.ordinary.is_some() {
                        split[*index].push((target.buffer().unwrap().clone(), span, *write));
                    }
                }
            }
            // A barrier may name a partially mapped resource. Only its
            // currently mapped pages participate in physical ordering.
            let mut ordering_tiles = PhysicalTiles::new();
            for range in &ordering {
                let Storage::Buffer { mappings, .. } = &range.target.storage else { unreachable!() };
                let first = (range.offset / TILE) as usize;
                let end = (range.offset + range.bytes).div_ceil(TILE) as usize;
                for page in lock(mappings)[first..end].iter().filter_map(|mapping| mapping.page.as_ref()) {
                    let tile = page.backing.tile_offset(page.index);
                    let key = (Arc::as_ptr(&page.backing) as usize, tile);
                    if !tiles.contains_key(&key) {
                        ordering_tiles.entry(key).or_insert_with(|| page.backing.clone());
                    }
                }
            }
            let mut accelerations = acceleration_writes.clone();
            let as_ready = acceleration_reads.values().all(|view| {
                let order = lock(&view.order);
                if order.preparing {
                    return false;
                }
                if order.producer.is_none() {
                    crate::host::fail(format_args!("native Compute references a TLAS before its producer is issued"));
                }
                accelerations.insert(Arc::as_ptr(view) as usize, view.clone());
                view.for_each_blas(|blas| { accelerations.insert(Arc::as_ptr(blas) as usize, blas.clone()); });
                true
            }) && accelerations.values().all(|acceleration| !lock(&acceleration.order).preparing);
            if as_ready && physical_aliases.values().all(|order| !lock(order).preparing_direct)
                && depths.values().all(|depth| !lock(&depth.queue_order).preparing_direct)
                && regions.values().all(|region| !lock(&region.order).preparing_direct)
                && tiles.iter().chain(&ordering_tiles).all(|(&(_, tile), backing)| backing.tiles.get(tile)
                    .is_none_or(|order| {
                        let order = lock(&order);
                        !order.preparing_direct && !order.refreshing
                    }))
            {
                break (tiles, ordering_tiles, writes, split, accelerations);
            }
            #[cfg(test)]
            let awaiting = {
                measurements::COMPUTE_BINDINGS_NS.fetch_add(locked.elapsed().as_nanos() as u64, Ordering::Relaxed);
                std::time::Instant::now()
            };
            publication = BINDINGS_CHANGED.wait(publication).unwrap_or_else(|e| e.into_inner());
            #[cfg(test)]
            {
                measurements::COMPUTE_WAIT_NS.fetch_add(awaiting.elapsed().as_nanos() as u64, Ordering::Relaxed);
                locked = std::time::Instant::now();
            }
        };
        let mut timeline = lock(&self.pending);
        let value = timeline.0.checked_add(1).filter(|&value| value != u64::MAX).expect("native Compute fence exhausted");
        let point = QueuePoint { queue: self.queue.clone(), fence: self.fence.clone(), value };
        // Capture the exact physical pages ordered for this submission.
        // Another queue can publish a later mapping before this work runs.
        for (_, sources) in &mut detiles {
            for source in sources {
                let read = &source.read;
                let Storage::Buffer { mappings, .. } = &read.target.storage else { unreachable!() };
                source.mappings.extend_from_slice(&lock(mappings)[read.tiles()]);
            }
        }
        let mut inherited = BTreeMap::new();
        let mut sources = BTreeMap::new();
        for depth in depths.values() {
            if let Some(fp) = &depth.aliased_rt && crate::alias_rt::owner_generation(fp, depth.serial).is_none() {
                let source = crate::alias_rt::depth_inheritance_source(depth)
                    .unwrap_or_else(|| crate::host::fail(format_args!("native depth alias {} has no compatible DSV producer", depth.serial)));
                if depths.contains_key(&source.serial) || sources.insert(source.serial, source.clone()).is_some() {
                    crate::host::fail(format_args!("multiple native depth accesses to one inherited alias in the same submission"));
                }
                inherited.insert(depth.serial, source);
            }
        }
        let mut inherit_once = |depth: &Arc<crate::resource::HostTexture>| {
            let source = inherited.remove(&depth.serial)?;
            crate::alias_rt::register_texture(depth);
            crate::alias_rt::publish_native_owner(depth.aliased_rt.as_ref().unwrap(), depth.serial, true);
            Some(DepthInheritance {
                source_state: D3D12_RESOURCE_STATES(source.state.load(Ordering::Acquire) as i32),
                target_state: D3D12_RESOURCE_STATES(depth.state.load(Ordering::Acquire) as i32),
                source, target: depth.clone(),
            })
        };
        // Plan the texture states in guest list order. Copies happen on
        // the auxiliary Direct lane between (never inside) these lists.
        let shader_state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let mut depth_waits = BTreeMap::<usize, QueuePoint>::new();
        let mut depth_steps = Vec::new();
        if !depths.is_empty() {
            depth_steps.reserve(packets.len());
            for (_, plan) in &packets {
                let mut step = DepthStep::default();
                if let Some(plan) = plan {
                    for depth in &plan.depth_reads {
                        step.inheritance.extend(inherit_once(depth));
                        let state = D3D12_RESOURCE_STATES(depth.state.load(Ordering::Acquire) as i32);
                        if !state.contains(shader_state) {
                            step.barriers.push(crate::host::transition(&depth.texture, state, shader_state));
                            depth.state.store(shader_state.0 as u32, Ordering::Release);
                        }
                    }
                    for write in &plan.depth_writes {
                        let depth = &write.depth;
                        let inherit_seed = inherit_once(depth);
                        let activate = inherit_seed.is_some();
                        let twin = &write.twin;
                        let depth_state = D3D12_RESOURCE_STATES(depth.state.load(Ordering::Acquire) as i32);
                        let colour_state = D3D12_RESOURCE_STATES(twin.colour.state.load(Ordering::Acquire) as i32);
                        let plane_state = twin.plane.as_ref().map_or(uav, |plane|
                            D3D12_RESOURCE_STATES(plane.state.load(Ordering::Acquire) as i32));
                        let alias = depth.aliased_rt.as_ref().map(|fp|
                            crate::alias_rt::owner_generation(fp, depth.serial).expect("preflight verified active depth owner"));
                        let mut versions = lock(&twin.subresources);
                        let alias_changed = alias.is_some_and(|generation|
                            twin.alias_generation.load(Ordering::Acquire) != generation);
                        let scoped_d32 = twin.plane.is_none() && versions.has_multiple_subresources();
                        // The DSV has the new contents after a read-side alias
                        // activation. Its sibling UAV mips are stale, but only
                        // selected mips need preparing for this Dispatch.
                        if scoped_d32 && alias_changed && !activate {
                            versions.invalidate(None);
                        }
                        let full_seed = activate || !scoped_d32 && (alias_changed
                            || twin.plane.is_none() && twin.behind.load(Ordering::Acquire) & 2 != 0);
                        let seed_views = if !full_seed && (twin.plane.is_some() || scoped_d32) {
                            versions.stale(&write.views)
                        } else {
                            Vec::new()
                        };
                        if full_seed || !seed_views.is_empty() {
                            if full_seed {
                                versions.sync_all();
                            }
                            step.seeds.push(DepthCopy {
                                write, depth_state, colour_state, plane_state, inherit_seed, seed_views, activate: false,
                            });
                        } else {
                            if colour_state != uav {
                                step.barriers.push(crate::host::transition(&twin.colour.texture, colour_state, uav));
                            }
                            if let Some(plane) = &twin.plane && plane_state != uav {
                                step.barriers.push(crate::host::transition(&plane.texture, plane_state, uav));
                            }
                        }
                        step.publishes.push(DepthCopy {
                            write, depth_state, colour_state: uav, plane_state: uav, inherit_seed: None, seed_views: Vec::new(), activate,
                        });
                        twin.colour.state.store(uav.0 as u32, Ordering::Release);
                        if let Some(plane) = &twin.plane {
                            plane.state.store(uav.0 as u32, Ordering::Release);
                        }
                        if let Some(fp) = &depth.aliased_rt {
                            let next = crate::alias_rt::publish_native_owner(fp, depth.serial, false);
                            twin.alias_generation.store(next, Ordering::Release);
                        }
                        versions.publish(&write.views);
                        twin.behind.store(u32::from(versions.has_stale()) << 1, Ordering::Release);
                    }
                }
                depth_steps.push(step);
            }
        }
        if depth_steps.iter().any(|step| !step.barriers.is_empty() || !step.seeds.is_empty() || !step.inheritance.is_empty()) {
            for depth in depths.values() {
                if let Some(last) = &lock(&depth.queue_order).last {
                    let wait = depth_waits.entry(last.fence.as_raw() as usize).or_insert_with(|| last.clone());
                    wait.value = wait.value.max(last.value);
                }
            }
        }
        if !depth_waits.is_empty() || depth_steps.iter().any(|step| !step.barriers.is_empty() || !step.seeds.is_empty() || !step.inheritance.is_empty()) {
            for order in physical_aliases.values() {
                if let Some(last) = &lock(order).last {
                    let wait = depth_waits.entry(last.fence.as_raw() as usize).or_insert_with(|| last.clone());
                    wait.value = wait.value.max(last.value);
                }
            }
        }
        let mut waits: BTreeMap<usize, QueuePoint> = BTreeMap::new();
        let mut publish = |order: &mut BindingOrder| {
            if let Some(last) = &order.last && last.queue.as_raw() != self.queue.as_raw() {
                let wait = waits.entry(last.fence.as_raw() as usize).or_insert_with(|| last.clone());
                wait.value = wait.value.max(last.value);
            }
            order.last = Some(point.clone());
        };
        // Establish all predecessor edges before leaving the same ledger
        // transaction. Edges lead only to earlier reservations.
        for order in physical_aliases.values() {
            publish(&mut lock(order));
        }
        for depth in depths.values() {
            publish(&mut lock(&depth.queue_order));
        }
        for region in regions.values() {
            publish(&mut lock(&region.order));
        }
        for (&(_, tile), backing) in &tiles {
            let entry = backing.tiles.at(tile);
            let mut order = lock(&entry);
            publish(&mut order);
            order.refreshing = backing.ordinary.is_some();
        }
        // Ordering-only pages publish the same queue dependency without
        // marking a refresh or reserving any copies on split backing.
        for (&(_, tile), backing) in &ordering_tiles {
            publish(&mut lock(&backing.tiles.at(tile)));
        }
        let mut reader_completions = BTreeMap::new();
        for (&id, acceleration) in &accelerations {
            let mut order = lock(&acceleration.order);
            let write = acceleration_writes.contains_key(&id);
            let mut wait_for = |point: &QueuePoint| {
                if point.queue.as_raw() != self.queue.as_raw() {
                    let wait = waits.entry(point.fence.as_raw() as usize).or_insert_with(|| point.clone());
                    wait.value = wait.value.max(point.value);
                }
            };
            if let Some(producer) = &order.producer {
                wait_for(producer);
            } else if !write {
                crate::host::fail(format_args!("native Compute references a BLAS before its producer is issued"));
            }
            if write {
                // An in-flight writer is not discoverable as ready until
                // Execute and Signal succeeded. No consumer may reserve it
                // between examining the previous readers and publication.
                order.readers.values().for_each(wait_for);
                order.preparing = true;
                continue;
            }
            // One fence query per previously used Compute queue, not per
            // acceleration structure or possible instance reference.
            order.readers.retain(|key, reader| {
                *reader_completions.entry(*key).or_insert_with(|| reader.completed_value()) < reader.value
            });
            order.readers.insert(self.fence.as_raw() as usize, point.clone());
        }
        tiles.extend(ordering_tiles);
        let mut mirrors = BTreeMap::new();
        for (backing, ranges) in writes.into_values() {
            backing.note_external_write();
            let mut producers = lock(&backing.producers);
            backing.publish_finished(&mut producers);
            producers.extend(ranges.into_iter().map(|range| (ProducerFence::Native(point.clone()), range)));
            if backing.ordinary.is_some() {
                mirrors.entry(Arc::as_ptr(&backing) as usize).or_insert_with(|| backing.clone());
            }
        }
        timeline.0 = value;
        for recording in &mut recordings {
            **recording = Some(point.clone());
        }
        drop(timeline);
        drop(publication);
        drop(recordings);
        #[cfg(test)]
        let refresh_started = {
            measurements::COMPUTE_BINDINGS_NS.fetch_add(locked.elapsed().as_nanos() as u64, Ordering::Relaxed);
            std::time::Instant::now()
        };
        // The ledger reserves this flight before unlocking. Only another
        // consumer of the same physical page waits for dirty admission.
        let mut transfers = Vec::new();
        let mut refreshed = std::collections::BTreeSet::new();
        for spans in split {
            let mut up = Vec::new();
            let mut down = Vec::new();
            for (native, span, write) in spans {
                let ram = span.backing.ordinary.as_ref().unwrap();
                if refreshed.insert((Arc::as_ptr(&span.backing) as usize, ram.offset)) {
                    let tile = span.virtual_offset / TILE * TILE;
                    for range in span.backing.refresh_ranges(ram) {
                        #[cfg(test)]
                        measurements::COMPUTE_UPLOAD_BYTES.fetch_add(range.end - range.start, Ordering::Relaxed);
                        let offset = range.start - ram.offset;
                        up.push((native.clone(), tile + offset, ram.source.buffer.clone(),
                            ram.source.bias + offset, range.end - range.start));
                    }
                }
                if write {
                    #[cfg(test)]
                    measurements::COMPUTE_MIRROR_BYTES.fetch_add(span.physical.end - span.physical.start, Ordering::Relaxed);
                    down.push((native, span.virtual_offset, ram.source.buffer.clone(),
                        ram.source.bias + span.physical.start - ram.offset, span.physical.end - span.physical.start));
                }
            }
            transfers.push((up, down));
        }
        // Refresh scans observe raw CPU alias writes and publish content
        // generations before a predicate may reuse the representation.
        #[cfg(feature = "diagnostics")]
        let mut detile_owners = detile_owners.into_iter();
        for (detile, sources) in &detiles {
            let _hit = detile.prepare(sources, &point);
            #[cfg(feature = "diagnostics")]
            if let Some(captured) = captured_detiles.as_mut() {
                let index = detile_owners.next().expect("each captured detile belongs to a compute packet");
                if let Some(metadata) = _hit.and_then(|hit| (*detile).capture_metadata(hit)) {
                    captured[index].push(metadata);
                }
            }
        }
        #[cfg(test)]
        measurements::COMPUTE_REFRESH_NS.fetch_add(refresh_started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if !refreshed.is_empty() {
            let _publication = lock(&BINDINGS);
            for &(backing, offset) in &refreshed {
                let backing = &tiles[&(backing, offset)];
                lock(&backing.tiles.get(offset).expect("reserved refresh page")).refreshing = false;
            }
            BINDINGS_CHANGED.notify_all();
        }
        let mut copies = Vec::new();
        #[cfg(feature = "diagnostics")]
        let mut capture = crate::replay::record::refresh::RefreshPages::default();
        let mut record_copies = |tranches: Vec<(ID3D12Resource, u64, ID3D12Resource, u64, u64)>, upload|
                                 -> windows::core::Result<Option<ID3D12CommandList>> {
            if tranches.is_empty() {
                return Ok(None);
            }
            let pair = Self::transfer_commands(device, &self.idle_compute, D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
            for (native, at, ram, offset, bytes) in tranches {
                record_split_transfer(&pair.1, (&native, at), (&ram, offset), bytes, upload,
                    #[cfg(feature = "diagnostics")] device,
                    #[cfg(feature = "diagnostics")] &mut capture,
                );
            }
            unsafe { pair.1.Close()? };
            let command = pair.1.cast()?;
            copies.push(pair);
            Ok(Some(command))
        };
        let mut stages = Vec::with_capacity(commands.len());
        for (command, (up, down)) in commands.into_iter().zip(transfers) {
            let mut record = |work, upload| record_copies(work, upload).unwrap_or_else(|error| {
                let side = if upload { "upload" } else { "writeback" };
                crate::host::fail(format_args!("native Compute {side} failed after reservation: {error}"))
            });
            stages.push((record(up, true), command, record(down, false)));
        }
        for wait in waits.into_values() {
            if let Err(error) = wait.wait(&self.queue) {
                crate::host::fail(format_args!("native Compute dependency was published but its Wait failed: {error}"));
            }
        }
        let mut old = Vec::new();
        for (detile, sources) in detiles {
            if let Some(alias) = &detile.alias {
                for source in sources {
                    let first = ((alias.offset + source.alias_offset) / TILE) as usize;
                    alias.bind(&self.queue, first, &source.mappings, &mut old);
                }
            }
        }
        let mut depth_packets = Vec::new();
        let mut depth_scratch = Vec::new();
        let mut depth_waits = Some(depth_waits);
        for (index, (upload, command, writeback)) in stages.into_iter().enumerate() {
            let step = depth_steps.get(index);
            if let Some(step) = step && (!step.barriers.is_empty() || !step.seeds.is_empty() || !step.inheritance.is_empty()) {
                let waits = depth_waits.take().into_iter().flat_map(BTreeMap::into_values);
                depth_packets.push(self.issue_depth_packet(device, step, waits, false, index > 0, &mut depth_scratch)
                    .unwrap_or_else(|error| crate::host::fail(format_args!("could not seed the native Compute depth input: {error}"))));
            }
            // SAFETY: immutable, type-matched lists retained by this flight.
            // Separate boundaries permit D3D12 implicit buffer decay.
            if let Some(upload) = upload {
                unsafe { self.queue.ExecuteCommandLists(&[Some(upload)]) };
            }
            #[cfg(feature = "diagnostics")]
            crate::replay::record::execute_detile(
                &self.queue, command, captured_detiles.as_ref().map_or(&[], |capture| capture[index].as_slice()),
            );
            #[cfg(not(feature = "diagnostics"))]
            unsafe { self.queue.ExecuteCommandLists(&[Some(command)]) };
            if let Some(writeback) = writeback {
                unsafe { self.queue.ExecuteCommandLists(&[Some(writeback)]) };
            }
            if let Some(step) = step && !step.publishes.is_empty() {
                depth_packets.push(self.issue_depth_packet(device, step, [], true, true, &mut depth_scratch)
                    .unwrap_or_else(|error| crate::host::fail(format_args!("could not publish the native Compute depth output: {error}"))));
            }
        }
        lock(&self.pending).1.push_back(Pending {
            _residency: crate::residency::trace::NATIVE_PENDING.hold(0),
            value, _targets: regions.into_values().collect(), _old: old, _upload: None, dma: None,
            compute: Some(ComputeRetirement {
                _flight: flight, _backings: tiles, copies, depth_packets, mirrors: mirrors.into_values().collect(),
                _depth_sources: sources.into_values().collect(), _depth_scratch: depth_scratch,
                _accelerations: accelerations.into_values().collect(),
                #[cfg(feature = "diagnostics")]
                _capture: capture,
            }),
        });
        #[cfg(test)]
        measurements::COMPUTE_PREPARE_NS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if let Err(error) = unsafe { self.queue.Signal(&self.fence, value) } {
            crate::host::fail(format_args!("native Compute was issued but its Signal failed: {error}"));
        }
        if !acceleration_writes.is_empty() {
            let _publication = lock(&BINDINGS);
            for acceleration in acceleration_writes.values() {
                let mut order = lock(&acceleration.order);
                order.producer = Some(point.clone());
                order.readers.clear();
                acceleration.note_native_issue();
                order.preparing = false;
            }
            BINDINGS_CHANGED.notify_all();
        }
        if self.completion.send((self.clone(), value)).is_err() {
            crate::host::fail(format_args!("native Compute completion worker stopped"));
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) fn alias_uses_queue(fp: &crate::alias_rt::AliasFootprint, kind: D3D12_COMMAND_LIST_TYPE) -> bool {
    let orders = crate::alias_rt::queue_bindings(fp);
    !orders.is_empty() && orders.iter().all(|order| {
        lock(order).last.as_ref().is_some_and(|point| {
            // SAFETY: the published point owns the native command queue.
            unsafe { point.queue.GetDesc() }.Type == kind
        })
    })
}

#[cfg(test)]
pub(crate) fn check_shared_ordinary_alias_order(
    texture: Arc<crate::resource::HostTexture>, ordinary: &Backing, offset: u64,
) -> anyhow::Result<()> {
    use anyhow::ensure;
    let textures = [texture];
    let aliases = DirectUses::texture_aliases(&textures);
    let page = ordinary.tiles.at(offset);
    ensure!(aliases.contains_key(&(Arc::as_ptr(&page) as usize)), "legacy texture has a different physical page order");
    {
        let _publication = lock(&BINDINGS);
        lock(&page).refreshing = true;
    }
    let rejected = DirectUses::try_reserve(&[], &[], &textures, &aliases).is_none();
    {
        let _publication = lock(&BINDINGS);
        lock(&page).refreshing = false;
        BINDINGS_CHANGED.notify_all();
    }
    ensure!(rejected, "Direct admitted a legacy texture while its ordinary backing refresh was pending");
    ensure!(!lock(&page).preparing_direct, "failed admission left a partial texture reservation");
    let uses = DirectUses::try_reserve(&[], &[], &textures, &aliases)
        .ok_or_else(|| anyhow::anyhow!("Direct did not admit the settled physical page"))?;
    ensure!(lock(&page).preparing_direct, "an ordinary reader could race the legacy Direct decision");
    drop(uses);
    ensure!(!lock(&page).preparing_direct, "Direct did not release its physical reservation");
    Ok(())
}

/// If this guest has to use Direct, preserve its own previously issued
/// native mappings even when they targeted different reservations.
pub(crate) fn order_direct_remap_after_guest(
    guest: usize, queue: &ID3D12CommandQueue,
) -> windows::core::Result<()> {
    let Some(lane) = lock(&MAPPING_LANES).get(&guest).cloned() else { return Ok(()) };
    let value = lock(&lane.pending).0;
    QueuePoint { queue: lane.queue.clone(), fence: lane.fence.clone(), value }.wait(queue)
}

pub(crate) fn retire_mapping_lane(guest: usize) {
    // Each pending marker is retained by the completion worker independently.
    lock(&MAPPING_LANES).remove(&guest);
}

impl BindingOrder {
    fn wait_for_other_queue(&self, queue: &ID3D12CommandQueue) -> windows::core::Result<()> {
        if let Some(last) = &self.last
            && last.queue.as_raw() != queue.as_raw()
        {
            last.wait(queue)?;
        }
        Ok(())
    }
}

impl QueuePoint {
    fn needs_wait(&self, queue: &ID3D12CommandQueue, waited: &BTreeMap<usize, u64>) -> bool {
        self.queue.as_raw() != queue.as_raw()
            && waited.get(&(self.fence.as_raw() as usize)).copied().unwrap_or(0) < self.value
    }

    fn wait_once(point: Option<&Self>, queue: &ID3D12CommandQueue, waited: &mut BTreeMap<usize, u64>) -> windows::core::Result<()> {
        if let Some(point) = point
            && point.needs_wait(queue, waited)
        {
            point.wait(queue)?;
            waited.insert(point.fence.as_raw() as usize, point.value);
        }
        Ok(())
    }

    fn completed_value(&self) -> u64 {
        let completed = unsafe { self.fence.GetCompletedValue() };
        if completed == u64::MAX {
            crate::host::fail(format_args!("device removed during a guest GPU dependency"));
        }
        completed
    }

    fn complete(&self) -> bool {
        self.completed_value() >= self.value
    }

    fn wait(&self, queue: &ID3D12CommandQueue) -> windows::core::Result<()> {
        self.wait_before(queue, false)
    }

    fn wait_before(&self, queue: &ID3D12CommandQueue, mapping: bool) -> windows::core::Result<()> {
        if !self.complete() {
            unsafe { queue.Wait(&self.fence, self.value)? };
        } else {
            // Replay may run faster than this producer did. Keep the logical
            // dependency even when the live queue needs no native Wait.
            #[cfg(feature = "diagnostics")]
            crate::replay::record::completed_wait(&self.queue, queue, &self.fence, self.value, mapping);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = mapping;
        Ok(())
    }
}

#[cfg(all(test, feature = "diagnostics"))]
pub(crate) fn wait_for_capture_fixture(
    producer: &ID3D12CommandQueue, consumer: &ID3D12CommandQueue, fence: &ID3D12Fence, value: u64,
) -> windows::core::Result<()> {
    QueuePoint { queue: producer.clone(), fence: fence.clone(), value }.wait(consumer)
}

impl DirectUses {
    pub(crate) fn publish(&mut self, queue: &ID3D12CommandQueue, fence: &ID3D12Fence, value: u64) {
        if !self.regions.is_empty() || !self.textures.is_empty() || !self.accelerations.is_empty() {
            self.release(Some(QueuePoint { queue: queue.clone(), fence: fence.clone(), value }));
        }
    }

    fn release(&mut self, point: Option<QueuePoint>) {
        if !std::mem::take(&mut self.reserved) || (self.regions.is_empty() && self.textures.is_empty() && self.accelerations.is_empty()) {
            return;
        }
        let _publication = lock(&BINDINGS);
        let finish = |order: &mut BindingOrder| {
            if let Some(point) = &point {
                order.last = Some(point.clone());
            }
            order.preparing_direct = false;
        };
        for order in self.aliases.values().map(AsRef::as_ref).chain(self.textures.values().map(|texture| &texture.queue_order)) {
            finish(&mut lock(order));
        }
        for region in &self.regions {
            finish(&mut lock(&region.order));
        }
        for (&(_, offset), backing) in &self.tiles {
            finish(&mut lock(&backing.tiles.get(offset).expect("prepared Direct physical tile")));
        }
        for access in self.accelerations.values() {
            let mut order = lock(&access.generation.order);
            if let Some(point) = &point {
                if access.write {
                    order.producer = Some(point.clone());
                    order.readers.clear();
                    access.generation.note_native_issue();
                } else if access.read {
                    order.readers.insert(point.fence.as_raw() as usize, point.clone());
                }
            }
            order.preparing = false;
        }
        BINDINGS_CHANGED.notify_all();
    }
}

pub(crate) fn collect() {
    if !PENDING.load(Ordering::Acquire) {
        return;
    }
    if let Some(timeline) = lock(&DIRECT).as_mut() {
        // SAFETY: this timeline owns its live fence.
        let completed = unsafe { timeline.fence.GetCompletedValue() };
        if completed != u64::MAX {
            while timeline.pending.front().is_some_and(|pending| pending.value <= completed) {
                timeline.pending.pop_front();
            }
            timeline.guests.retain(|_, value| *value > completed);
            PENDING.store(!timeline.pending.is_empty(), Ordering::Release);
        }
    }
}

fn fence_for_guest(guest: usize) -> Option<(ID3D12Fence, u64)> {
    if !PENDING.load(Ordering::Acquire) {
        return None;
    }
    let direct = lock(&DIRECT);
    let timeline = direct.as_ref()?;
    let value = *timeline.guests.get(&guest)?;
    Some((timeline.fence.clone(), value))
}

pub(crate) fn direct_mapping_ready(guest: usize) -> bool {
    fence_for_guest(guest).is_none_or(|(fence, value)| {
        // SAFETY: this queue has a live marker associated with this fence.
        let completed = unsafe { fence.GetCompletedValue() };
        if completed == u64::MAX {
            crate::host::fail(format_args!("device removed during a guest GPU mapping"));
        }
        completed >= value
    })
}

/// Wake software guest queues when native mapping markers complete. One
/// pending wake is sufficient: the waiter always takes the latest value.
fn completion_worker() -> windows::core::Result<&'static std::sync::mpsc::SyncSender<()>> {
    static WORKER: std::sync::OnceLock<Option<std::sync::mpsc::SyncSender<()>>> = std::sync::OnceLock::new();
    WORKER.get_or_init(|| {
        let (ready, pending) = std::sync::mpsc::sync_channel(1);
        std::thread::Builder::new().name("xorcist-gpu-va-fence".into()).spawn(move || {
            while pending.recv().is_ok() {
                let marker = lock(&DIRECT).as_ref().map(|timeline| (timeline.fence.clone(), timeline.next));
                if let Some((fence, value)) = marker {
                    // SAFETY: this live native timeline has issued the marker.
                    if let Err(error) = unsafe { fence.SetEventOnCompletion(value, Default::default()) } {
                        crate::host::fail(format_args!("waiting for the guest GPU mappings failed: {error}"));
                    }
                    if unsafe { fence.GetCompletedValue() } == u64::MAX {
                        crate::host::fail(format_args!("device removed during a guest GPU mapping"));
                    }
                    collect();
                    crate::queue::release_held();
                }
            }
        }).ok()?;
        Some(ready)
    }).as_ref().ok_or_else(windows::core::Error::empty)
}

fn notify_completion(worker: &std::sync::mpsc::SyncSender<()>) {
    if matches!(worker.try_send(()), Err(std::sync::mpsc::TrySendError::Disconnected(_))) {
        crate::host::fail(format_args!("the GPU VA completion worker stopped"));
    }
}

impl Batch {
    fn source_regions(&self) -> impl Iterator<Item = &Arc<Region>> {
        self.0.iter().filter_map(|update| match &update.source {
            MappingSource::Virtual { region, .. } => Some(region),
            _ => None,
        })
    }

    /// Resolve a source's currently ordered GPU mapping while holding
    /// BINDINGS. Validate every referenced page before changing any target.
    fn resolve_updates(&self) -> windows::core::Result<std::borrow::Cow<'_, [Update]>> {
        if self.source_regions().next().is_none() {
            return Ok(std::borrow::Cow::Borrowed(&self.0));
        }
        let mut resolved: Vec<Update> = Vec::with_capacity(self.0.len());
        for update in &self.0 {
            let MappingSource::Virtual { region, first } = &update.source else {
                resolved.push(update.clone());
                continue;
            };
            let Storage::Buffer { mappings, .. } = &region.storage else { unreachable!() };
            let mappings = lock(mappings);
            let count = if update.repeated { 1 } else { update.count };
            for index in 0..count {
                let mapping = &mappings[(*first + index) as usize];
                let page = mapping.page.as_ref().ok_or_else(||
                    windows::core::Error::new(windows::Win32::Foundation::E_INVALIDARG, "CopyPageMappings source has an unmapped GPU tile"))?;
                let first = update.first + index;
                if !update.repeated && let Some(previous) = resolved.last_mut()
                    && Arc::ptr_eq(&previous.target, &update.target) && previous.first + previous.count == first
                    && !previous.repeated && let MappingSource::Copied { page: old, ready } = &previous.source
                    && Arc::ptr_eq(&old.backing, &page.backing) && old.index + previous.count == page.index
                    && match (ready, &mapping.ready) {
                        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                        (None, None) => true,
                        _ => false,
                    }
                {
                    previous.count += 1;
                    continue;
                }
                resolved.push(Update {
                    target: update.target.clone(), first, count: if update.repeated { update.count } else { 1 },
                    source: MappingSource::Copied { page: page.clone(), ready: mapping.ready.clone() }, repeated: update.repeated,
                });
            }
        }
        Ok(std::borrow::Cow::Owned(resolved))
    }

    /// Remaps follow the guest queue and the last use of each reservation.
    /// The first consumer of a split backing hydrates the selected pages
    /// through the existing NativeAccess plan, after the mapping marker.
    fn issue_native(&self, device: &ID3D12Device, lane: &Arc<MappingLane>) -> windows::core::Result<()> {
        if self.0.is_empty() {
            return Ok(());
        }
        // Device check precedes publication. All queue calls after publication
        // happen under this guest's commit lock, outside the binding ledger.
        unsafe { device.GetDeviceRemovedReason() }?;
        let _commit = lock(&lane.commit);
        let mut publication = lock(&BINDINGS);
        while self.0.iter().any(|update| lock(&update.target.order).preparing_direct) {
            publication = BINDINGS_CHANGED.wait(publication).unwrap_or_else(|e| e.into_inner());
        }
        let updates = self.resolve_updates()?;
        let mut timeline = lock(&lane.pending);
        let value = timeline.0.checked_add(1).filter(|&value| value != u64::MAX)
            .expect("native mapping fence exhausted");
        let point = Arc::new(QueuePoint { queue: lane.queue.clone(), fence: lane.fence.clone(), value });
        let mut waits: BTreeMap<usize, QueuePoint> = BTreeMap::new();
        let mut collect = |last: &QueuePoint| {
            if last.queue.as_raw() != lane.queue.as_raw() {
                let dependency = waits.entry(last.fence.as_raw() as usize).or_insert_with(|| last.clone());
                dependency.value = dependency.value.max(last.value);
            }
        };
        for update in updates.iter() {
            if let Some(last) = &lock(&update.target.order).last {
                collect(last);
            }
            if let Some(ready) = update.source.ready() {
                collect(ready);
            }
        }
        let generation = mapping_generation();
        let mut pending = Pending { _residency: crate::residency::trace::NATIVE_PENDING.hold(0), value, _targets: Vec::new(), _old: Vec::new(), _upload: None, dma: None, compute: None };
        pending._targets.extend(self.source_regions().cloned());
        for update in updates.iter() {
            update.publish(generation, Some(&point), &mut pending);
            lock(&update.target.order).last = Some((*point).clone());
        }
        timeline.0 = value;
        timeline.1.push_back(pending);
        drop(timeline);
        BINDINGS_CHANGED.notify_all();
        drop(publication);
        for wait in waits.into_values() {
            if let Err(error) = wait.wait_before(&lane.queue, true) {
                crate::host::fail(format_args!("native guest mappings were published but their Wait failed: {error}"));
            }
        }
        for update in updates.iter() {
            update.issue(&lane.queue);
        }
        if let Err(error) = unsafe { lane.queue.Signal(&lane.fence, value) } {
            crate::host::fail(format_args!("could not signal native guest mappings: {error}"));
        }
        if lane.completion.send((lane.clone(), value)).is_err() {
            crate::host::fail(format_args!("native guest mapping completion worker stopped"));
        }
        tracing::trace!(value, generation, "queued GPU mappings on the guest native queue");
        Ok(())
    }

    /// Called with BINDINGS held, so readiness and mapping issue can use
    /// the same admission check.
    fn source_refreshing(&self) -> bool {
        self.0.iter().filter_map(|update| update.source.ordinary_import())
            .any(|page| page.backing.refreshing(page.index))
    }

    /// Wait on the exact retained source pages without the Direct commit lock.
    pub(crate) fn wait_for_direct_sources(&self) {
        let mut publication = lock(&BINDINGS);
        while self.source_refreshing() {
            #[cfg(test)]
            DIRECT_REMAP_WAIT.with(|slot| {
                if let Some(notify) = slot.take() {
                    let _ = notify.send(());
                }
            });
            publication = BINDINGS_CHANGED.wait(publication).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The caller holds the host Direct submission order. Recheck readiness
    /// under the ledger before issuing any queue operations. A successful
    /// Signal commits this sequence to the same timeline as its consumers.
    pub(crate) fn try_issue_direct(
        &mut self, host: &crate::host::Host, guest: usize,
        before_issue: impl FnOnce() -> windows::core::Result<()>,
    ) -> windows::core::Result<bool> {
        let worker = completion_worker()?;
        let _publication = lock(&BINDINGS);
        if self.source_refreshing() {
            return Ok(false);
        }
        let updates = self.resolve_updates()?;
        before_issue()?;
        let mut direct = lock(&DIRECT);
        if direct.is_none() {
            // SAFETY: device is alive and this fence belongs to its Direct timeline.
            let fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }?;
            *direct = Some(Timeline { fence, next: 0, pending: VecDeque::new(), guests: BTreeMap::new() });
        }
        let timeline = direct.as_mut().unwrap();
        let value = timeline.next.checked_add(1).filter(|&value| value != u64::MAX)
            .unwrap_or_else(|| crate::host::fail(format_args!("GPU VA fence exhausted")));
        let generation = mapping_generation();
        let mut pending = Pending { _residency: crate::residency::trace::NATIVE_PENDING.hold(0), value, _targets: Vec::new(), _old: Vec::new(), _upload: None, dma: None, compute: None };
        let mut ordinary = Vec::new();
        let queue = host.queue();
        // SAFETY: this is the live device for the selected queue.
        unsafe { host.device.GetDeviceRemovedReason() }?;
        pending._targets.extend(self.source_regions().cloned());
        for update in updates.iter() {
            let order = lock(&update.target.order);
            assert!(!order.preparing_direct, "Direct remap overlaps Direct preparation");
            order.wait_for_other_queue(queue)?;
            if let Some(ready) = update.source.ready() && ready.queue.as_raw() != queue.as_raw() {
                ready.wait_before(queue, true)?;
            }
            if let Some(page) = update.source.ordinary_import() {
                let tile = page.backing.tile_offset(page.index);
                if let Some(last) = page.backing.tiles.get(tile).and_then(|order| lock(&order).last.clone())
                    && last.queue.as_raw() != queue.as_raw()
                {
                    last.wait(queue)?;
                }
            }
        }
        let point = Arc::new(QueuePoint { queue: queue.clone(), fence: timeline.fence.clone(), value });
        for update in updates.iter() {
            let index = update.source.page().map_or(0, |source| source.index);
            if let Some(page) = update.source.ordinary_import() {
                let tile = page.backing.tile_offset(page.index);
                lock(&page.backing.tiles.at(tile)).last = Some((*point).clone());
                ordinary.push(GpuRead {
                    target: update.target.clone(),
                    offset: u64::from(update.first) * TILE,
                    bytes: u64::from(update.count) * TILE,
                });
            }
            tracing::trace!(guest_va = update.target.address + u64::from(update.first) * TILE,
                tiles = update.count, mapping_generation = generation,
                backing_generation = update.source.page().map(|source| source.backing.generation),
                first_content_generation = update.source.page().map(|source| source.backing.tile_generation(index)),
                "queued native guest GPU page mapping");
            update.apply(queue, generation, Some(&point), &mut pending);
            lock(&update.target.order).last = Some((*point).clone());
        }
        for read in ordinary {
            if let Err(error) = read.refresh(&host.device, &mut pending._upload) {
                crate::host::fail(format_args!("could not initialize ordinary XMem GPU mappings: {error}"));
            }
        }
        if let Some(upload) = &pending._upload
            && let Err(error) = upload.close().and_then(|list| host.execute_mapping_upload(list))
        {
            crate::host::fail(format_args!("could not issue GPU mapping initialization: {error}"));
        }
        timeline.pending.push_back(pending);
        // SAFETY: live queue and its fence. Once the driver saw any native
        // mapping, failure cannot be reported as a recoverable partial update.
        if let Err(error) = unsafe { queue.Signal(&timeline.fence, value).and_then(|()| host.device.GetDeviceRemovedReason()) } {
            crate::host::fail(format_args!("GPU VA remapping was submitted but its fence failed: {error}"));
        }
        timeline.next = value;
        timeline.guests.insert(guest, value);
        PENDING.store(true, Ordering::Release);
        self.0.clear();
        BINDINGS_CHANGED.notify_all();
        notify_completion(worker);
        Ok(true)
    }
}

#[cfg(test)]
thread_local! {
    static DIRECT_REMAP_WAIT: std::cell::Cell<Option<std::sync::mpsc::Sender<()>>> = const { std::cell::Cell::new(None) };
    static DIRECT_READ_WAIT: std::cell::Cell<Option<std::sync::mpsc::Sender<()>>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
#[test]
#[ignore = "requires native D3D12 ordinary XMem mappings and a separate process"]
fn batchx_copies_the_ordered_gpu_mapping_from_an_ordinary_xmem_alias() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};

    const SOURCE: u64 = 0xa5_0d40_0000;
    const TARGET: u64 = SOURCE + 4 * TILE;
    let host = crate::host::host().context("native Direct host")?;
    let source = reserve_gpu_buffer(SOURCE, 3 * TILE).context("source reservation")?;
    let target = reserve_gpu_buffer(TARGET, 3 * TILE).context("target reservation")?;
    let mut section = OrdinarySectionFixture::new(3);
    let cpu_alias = section.alias_address();
    for (index, &byte) in [0x23, 0x54, 0x86].iter().enumerate() {
        section.write(index * TILE as usize, &vec![byte; TILE as usize]);
    }
    crate::queue::map_native_test_page(SOURCE, section.address(0));
    crate::queue::map_native_test_page(SOURCE + TILE, section.address(TILE as usize));
    let copied = |to, from| PageMapping { to, len: TILE, source: PageSource::Consecutive(from) };
    let prepare_batch = |plan: &[PageMapping]| {
        prepare(plan).context("native destination")?.map_err(|error| anyhow::anyhow!("GPU-only mapping preparation: {error:#x}"))
    };
    let repeat = prepare_batch(&[PageMapping {
        to: TARGET + TILE, len: 2 * TILE, source: PageSource::Repeated(SOURCE + TILE),
    }])?;

    let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
    let copy = mapping_lane(&host.device, TARGET as usize, D3D12_COMMAND_LIST_TYPE_COPY, 0)?;
    unsafe { host.queue().Wait(&gate, 1)? };
    let ordered = (|| -> anyhow::Result<()> {
        crate::queue::map_native_test_page(SOURCE + TILE, section.address(2 * TILE as usize));
        // The pending remap of source tile 1 must not block a GPU copy of tile 0.
        prepare_batch(&[copied(TARGET, SOURCE)])?.issue_native(&host.device, &copy)?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while unsafe { copy.fence.GetCompletedValue() } < 1 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        ensure!(unsafe { copy.fence.GetCompletedValue() } == 1, "copy of tile 0 waited on unrelated source work");
        repeat.issue_native(&host.device, &copy)?;
        ensure!(unsafe { copy.fence.GetCompletedValue() } == 1, "copy of tile 1 passed its producer");
        Ok(())
    })();
    unsafe { gate.Signal(1)? };
    ordered?;
    ensure!(source.generation_at(TILE).unwrap().backing == target.generation_at(TILE).unwrap().backing);
    ensure!(target.generation_at(TILE) == target.generation_at(2 * TILE));

    let before = target.generation_at(0);
    let unmapped = prepare_batch(&[copied(TARGET, SOURCE + TILE), copied(TARGET + TILE, SOURCE + 2 * TILE)])?;
    let error = host.remap_gpu_va(TARGET as usize, unmapped).unwrap_err();
    ensure!(error.code() == windows::Win32::Foundation::E_INVALIDARG);
    ensure!(target.generation_at(0) == before, "unmapped source committed an earlier range");
    ensure!(prepare_batch(&[copied(TARGET, SOURCE), copied(TARGET, SOURCE + TILE)]).is_err());
    ensure!(prepare_batch(&[copied(TARGET, SOURCE), copied(SOURCE, SOURCE + TILE)]).is_err());
    crate::queue::map_native_test_page(SOURCE + 2 * TILE, SOURCE);
    ensure!(source.generation_at(2 * TILE).unwrap().backing == source.generation_at(0).unwrap().backing);
    // Taking the original GPU alias away must retain the target's physical page.
    host.remap_gpu_va(SOURCE as usize, prepare_batch(&[PageMapping {
        to: SOURCE + TILE, len: TILE, source: PageSource::Unmap,
    }])?)?;
    unregister_sparse_range(SOURCE as usize, (SOURCE + 3 * TILE) as usize);
    drop(source);

    let readback = host.read_back_buffer(3 * TILE).context("readback allocation")?;
    let native = target.buffer().context("target buffer")?;
    let list = host.new_list()?;
    let enhanced = list.list7().context("enhanced Direct list")?;
    unsafe {
        crate::list::native_copy_barrier(enhanced, native, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
        list.list.CopyBufferRegion(&readback, 0, native, 0, 3 * TILE);
        crate::list::native_copy_barrier(enhanced, native, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
    }
    list.defer_native_read(GpuRead { target: target.clone(), offset: 0, bytes: 3 * TILE });
    list.close();
    host.execute(&[&list]);
    let mut mapped = std::ptr::null_mut();
    unsafe {
        readback.Map(0, None, Some(&mut mapped))?;
        let bytes = std::slice::from_raw_parts(mapped.cast::<u8>(), 3 * TILE as usize);
        let expect = |bytes: &[u8], values: [u8; 3]| bytes.chunks_exact(TILE as usize).zip(values)
            .all(|(page, value)| page.iter().all(|&byte| byte == value));
        let gpu_match = expect(bytes, [0x23, 0x86, 0x86]);
        readback.Unmap(0, None);
        ensure!(gpu_match, "GPU mapping copy published the wrong pages");
        ensure!(expect(std::slice::from_raw_parts(cpu_alias as *const u8, 3 * TILE as usize), [0x23, 0x54, 0x86]),
            "GPU mapping copy modified the CPU alias");
    }
    retire_mapping_lane(TARGET as usize);
    ensure!(!section.identity.retire_for_reuse(), "recycling would overwrite a live mapped GPU backing");
    let imported = OrdinarySectionFixture::new(1);
    let _placed = crate::inplace::place_section(&host.device, imported.address(0), TILE, None)
        .map_err(|error| anyhow::anyhow!("ordinary placed view import: {error:?}"))?;
    ensure!(!imported.identity.retire_for_reuse(), "recycling would overwrite a retained native section view");
    let unused = OrdinarySectionFixture::new(1);
    ensure!(unused.identity.retire_for_reuse(), "an unleased backing can be recycled");
    ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires native D3D12 ordinary XMem mappings and a separate process"]
fn direct_recording_waits_outside_commit_and_resolves_the_replacement() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use std::{sync::mpsc::channel, time::Duration};

    const FIRST: u64 = 0xa5_0d30_0000;
    const SECOND: u64 = FIRST + TILE;
    let host = crate::host::host().context("native Direct host")?;
    let blocked = reserve_gpu_buffer(FIRST, TILE).context("blocked reservation")?;
    let independent = reserve_gpu_buffer(SECOND, TILE).context("independent reservation")?;
    let mut section = OrdinarySectionFixture::with_committed_prefix(4, 3);
    let tail = section.address(3 * TILE as usize) as usize;
    assert!(!crate::inplace::committed(tail, TILE as usize));
    for (index, value) in [0x23, 0x54, 0x86].into_iter().enumerate() {
        section.write(index * TILE as usize, &vec![value; TILE as usize]);
    }
    let prepare_batch = |to, index| {
        prepare(&[PageMapping { to, len: TILE, source: PageSource::Consecutive(section.address(index * TILE as usize)) }])
            .context("registered destination")?
            .map_err(|error| anyhow::anyhow!("ordinary XMem mapping preparation: {error:#x}"))
    };
    let original = prepare_batch(FIRST, 0)?;
    let page = original.0[0].source.page().context("ordinary source")?.clone();
    host.remap_gpu_va(FIRST as usize, original)?;
    host.remap_gpu_va(SECOND as usize, prepare_batch(SECOND, 1)?)?;
    let replacement = prepare_batch(FIRST, 2)?;
    assert!(!crate::inplace::committed(tail, TILE as usize), "imports must not commit the reserved neighbour");
    let offset = page.backing.tile_offset(page.index);
    let refresh = |active| {
        let _publication = lock(&BINDINGS);
        lock(&page.backing.tiles.get(offset).expect("published fixture backing")).refreshing = active;
        if !active {
            BINDINGS_CHANGED.notify_all();
        }
    };

    let copy = |target: Arc<Region>, expected: u8| -> anyhow::Result<()> {
        let source = target.buffer().context("native buffer")?;
        let readback = host.read_back_buffer(TILE).context("readback allocation")?;
        let list = host.new_list()?;
        let enhanced = list.list7().context("enhanced Direct list")?;
        // SAFETY: the source remains live in the recorded access plan, and
        // the readback remains live until the synchronous host Execute returns.
        unsafe {
            crate::list::native_copy_barrier(enhanced, source, D3D12_BARRIER_ACCESS_COPY_SOURCE, false);
            list.list.CopyBufferRegion(&readback, 0, source, 0, TILE);
            crate::list::native_copy_barrier(enhanced, source, D3D12_BARRIER_ACCESS_COPY_SOURCE, true);
        }
        list.defer_native_read(GpuRead { target: target.clone(), offset: 0, bytes: TILE });
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: this test owns the full readback and the copy fence completed.
        let matches = unsafe {
            readback.Map(0, None, Some(&mut mapped))?;
            let matches = std::slice::from_raw_parts(mapped.cast::<u8>(), TILE as usize)
                .iter().all(|&byte| byte == expected);
            readback.Unmap(0, None);
            matches
        };
        ensure!(matches, "Direct readback did not use the committed mapping generation");
        Ok(())
    };

    let timeout = Duration::from_secs(10);
    let (observed, waiting) = channel();
    let (disjoint_done, disjoint_progress) = channel();
    let (replaced_done, replaced_progress) = channel();
    refresh(true);
    let (saw_wait, disjoint, completed, remapped, second, first) = std::thread::scope(|scope| {
        let first = scope.spawn(|| {
            DIRECT_READ_WAIT.with(|slot| slot.set(Some(observed)));
            let result = copy(blocked, 0x86);
            let _ = replaced_done.send(result.is_ok());
            result
        });
        let saw_wait = waiting.recv_timeout(timeout).is_ok();
        let second = scope.spawn(|| {
            let result = copy(independent, 0x54);
            let _ = disjoint_done.send(result.is_ok());
            result
        });
        let disjoint = disjoint_progress.recv_timeout(timeout) == Ok(true) && !first.is_finished();
        let remapped = disjoint.then(|| host.remap_gpu_va(FIRST as usize, replacement));
        let completed = matches!(remapped, Some(Ok(()))) && replaced_progress.recv_timeout(timeout) == Ok(true);
        refresh(false);
        (saw_wait, disjoint, completed, remapped, second.join().unwrap(), first.join().unwrap())
    });
    ensure!(saw_wait && disjoint, "blocked Direct list prevented a disjoint list from committing");
    remapped.context("replacement was not submitted")??;
    second?;
    first?;
    ensure!(completed, "Direct list still waited on the old physical backing after remap");
    ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires native D3D12 ordinary XMem mappings and a separate process"]
fn direct_remap_waits_only_for_its_refreshing_source() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use std::{sync::mpsc::channel, time::Duration};

    const FIRST: u64 = 0xa5_0d20_0000;
    const SECOND: u64 = FIRST + TILE;
    let host = crate::host::host().context("native Direct host")?;
    let blocked = reserve_gpu_buffer(FIRST, TILE).context("blocked destination")?;
    let independent = reserve_gpu_buffer(SECOND, TILE).context("independent destination")?;
    let mut section = OrdinarySectionFixture::new(2);
    let data: Vec<_> = (0..TILE as usize * 2).map(|offset| ((offset >> 8) ^ (offset >> 16) ^ offset) as u8).collect();
    section.write(0, &data);
    let prepare_batch = |to, offset| {
        prepare(&[PageMapping { to, len: TILE, source: PageSource::Consecutive(section.address(offset)) }])
            .context("registered destination")?
            .map_err(|error| anyhow::anyhow!("ordinary XMem mapping preparation: {error:#x}"))
    };
    let blocked_batch = prepare_batch(FIRST, 0)?;
    let independent_batch = prepare_batch(SECOND, TILE as usize)?;
    let page = blocked_batch.0[0].source.page().context("ordinary source")?.clone();
    let offset = page.backing.tile_offset(page.index);
    {
        // Model the Compute worker after it reserves this tile and before its CPU dirty scan returns.
        let _publication = lock(&BINDINGS);
        lock(&page.backing.tiles.at(offset)).refreshing = true;
    }
    let (observed, waiting) = channel();
    let (issued, progress) = channel();
    let timeout = Duration::from_secs(10);
    let (waiting, progressed, blocked_before_release, other, waiting_remap) = std::thread::scope(|scope| {
        let first = scope.spawn(move || {
            DIRECT_REMAP_WAIT.with(|slot| slot.set(Some(observed)));
            host.remap_gpu_va(FIRST as usize, blocked_batch)
        });
        let waiting = waiting.recv_timeout(timeout).is_ok();
        let second = scope.spawn(move || {
            let result = host.remap_gpu_va(SECOND as usize, independent_batch);
            let _ = issued.send(result.is_ok());
            result
        });
        let progressed = progress.recv_timeout(timeout) == Ok(true) && independent.generation_at(0).is_some();
        let blocked_before_release = blocked.generation_at(0).is_none();
        {
            let _publication = lock(&BINDINGS);
            lock(&page.backing.tiles.get(offset).expect("reserved fixture refresh page")).refreshing = false;
            BINDINGS_CHANGED.notify_all();
        }
        (waiting, progressed, blocked_before_release, second.join().unwrap(), first.join().unwrap())
    });
    other?;
    waiting_remap?;
    ensure!(waiting && blocked_before_release && progressed, "Direct remap blocked independent commit or published before the source refresh");
    ensure!(blocked.generation_at(0).is_some(), "blocked remap did not publish after the refresh");

    let readback = host.read_back_buffer(2 * TILE).context("mapping readback")?;
    let blocked_buffer = blocked.buffer().context("blocked native buffer")?;
    let independent_buffer = independent.buffer().context("independent native buffer")?;
    // SAFETY: this test owns both buffers and submits after the mapping calls on the same Direct queue.
    unsafe {
        let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(kind)?;
        let list: ID3D12GraphicsCommandList = host.device.CreateCommandList(0, kind, &allocator, None)?;
        let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        list.CopyBufferRegion(&readback, 0, blocked_buffer, 0, TILE);
        list.CopyBufferRegion(&readback, TILE, independent_buffer, 0, TILE);
        list.Close()?;
        host.queue().ExecuteCommandLists(&[Some(list.cast()?)]);
        host.queue().Signal(&fence, 1)?;
        fence.SetEventOnCompletion(1, Default::default())?;
        host.device.GetDeviceRemovedReason()?;
        let mut mapped = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut mapped))?;
        let matches = std::slice::from_raw_parts(mapped.cast::<u8>(), data.len()) == data;
        readback.Unmap(0, None);
        ensure!(matches, "mapped VRAM data differs from both CPU source pages");
    }
    ensure!(host.log_messages().is_none(), "D3D12 debug layer reported errors");
    Ok(())
}

#[cfg(test)]
pub(crate) fn cpu_pool_fixture(region: &Region) -> (Weak<Backing>, ID3D12Resource) {
    let Storage::Pool(backing) = &region.storage else { panic!("expected pool") };
    (Arc::downgrade(backing), backing.cpu.as_ref().unwrap().0.clone())
}

#[cfg(test)]
pub(crate) struct OrdinarySectionFixture {
    handle: windows_sys::Win32::Foundation::HANDLE,
    view: windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
    alias: Option<windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS>,
    identity: crate::inplace::SectionIdentity,
}

#[cfg(test)]
impl OrdinarySectionFixture {
    pub(crate) fn new(pages: u32) -> Self {
        Self::with_committed_prefix(pages, pages)
    }

    fn with_committed_prefix(pages: u32, committed_pages: u32) -> Self {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::*;
        let len = pages as usize * TILE as usize;
        assert!((1..=pages).contains(&committed_pages));
        let committed_len = committed_pages as usize * TILE as usize;
        // SAFETY: the fixture owns the handle and view and releases both in Drop.
        unsafe {
            let handle = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_RESERVE,
                0, len.try_into().unwrap(), std::ptr::null());
            assert!(!handle.is_null());
            let view = MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, len);
            assert!(!view.Value.is_null());
            assert!(!VirtualAlloc(view.Value, committed_len, MEM_COMMIT, PAGE_READWRITE).is_null());
            let identity = crate::inplace::title_memory_section(handle as usize, len as u64, true);
            crate::title_memory_remapped(view.Value as usize, len);
            crate::inplace::title_memory_view(view.Value as usize, len, handle as usize, 0);
            Self { handle, view, len, alias: None, identity }
        }
    }

    pub(crate) fn address(&self, offset: usize) -> u64 {
        assert!(offset < self.len);
        self.view.Value as u64 + offset as u64
    }

    pub(crate) fn publish_view(&self, address: usize, bytes: usize, offset: u64) {
        crate::inplace::title_memory_view(address, bytes, self.handle as usize, offset);
    }

    pub(crate) fn alias_address(&mut self) -> u64 {
        use windows_sys::Win32::System::Memory::*;
        let alias = self.alias.get_or_insert_with(|| unsafe {
            let alias = MapViewOfFile(self.handle, FILE_MAP_WRITE, 0, 0, self.len);
            assert!(!alias.Value.is_null());
            crate::title_memory_remapped(alias.Value as usize, self.len);
            crate::inplace::title_memory_view(alias.Value as usize, self.len, self.handle as usize, 0);
            alias
        });
        alias.Value as u64
    }

    pub(crate) fn with_scattered_alias(&self, use_alias: impl FnOnce(u64) -> anyhow::Result<()>) -> anyhow::Result<()> {
        use windows_sys::Win32::System::Memory::*;
        let tile = TILE as usize;
        let span = self.len - 2 * tile;
        assert!(span > tile);
        // SAFETY: this fixture owns the section. Each view replaces one complete
        // placeholder and is released after the callback retires its GPU work.
        unsafe {
            let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
            let hole = VirtualAlloc2(process, std::ptr::null(), span, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS, std::ptr::null_mut(), 0).cast::<u8>();
            assert!(!hole.is_null());
            assert_ne!(VirtualFree(hole.cast(), tile, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER), 0);
            let mut mapped = Vec::new();
            for (at, offset, len) in [(0, 0, tile), (tile, 3 * tile, span - tile)] {
                let view = MapViewOfFile3(self.handle, process, hole.add(at).cast(), offset as u64, len,
                    MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
                assert_eq!(view.Value, hole.add(at).cast());
                crate::title_memory_remapped(view.Value as usize, len);
                crate::inplace::title_memory_view(view.Value as usize, len, self.handle as usize, offset as u64);
                mapped.push((view, len));
            }
            let result = use_alias(hole as u64);
            for (view, len) in mapped {
                crate::title_memory_unmapping(view.Value as usize, len);
                assert_ne!(UnmapViewOfFile(view), 0);
            }
            result
        }
    }

    pub(crate) fn write(&mut self, offset: usize, bytes: &[u8]) {
        assert!(offset <= self.len && bytes.len() <= self.len - offset);
        // SAFETY: this test-owned view is committed and the caller writes before GPU use.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.view.Value.cast::<u8>().add(offset), bytes.len()) };
        self.identity.publish_content(offset as u64, bytes.len() as u64).unwrap();
    }
}

#[cfg(test)]
impl Drop for OrdinarySectionFixture {
    fn drop(&mut self) {
        crate::title_memory_unmapping(self.view.Value as usize, self.len);
        if let Some(alias) = self.alias {
            crate::title_memory_unmapping(alias.Value as usize, self.len);
            // SAFETY: this fixture owns the alias and all submissions have retired.
            unsafe { windows_sys::Win32::System::Memory::UnmapViewOfFile(alias) };
        }
        crate::inplace::title_memory_section_gone(self.handle as usize);
        // SAFETY: the guest view and section handle are owned by this fixture.
        // Native in-flight imports own their own pinned views.
        unsafe {
            windows_sys::Win32::System::Memory::UnmapViewOfFile(self.view);
            windows_sys::Win32::Foundation::CloseHandle(self.handle);
        }
    }
}

#[cfg(test)]
pub(crate) fn mapped_heap_fixture(region: &Region, offset: u64) -> Option<ID3D12Heap> {
    let Storage::Buffer { mappings, .. } = &region.storage else { return None };
    Some(lock(mappings).get((offset / TILE) as usize)?.page.as_ref()?.backing.heap.clone())
}

#[cfg(all(test, feature = "diagnostics"))]
pub(crate) fn remap_capture_alias(queue: &ID3D12CommandQueue, target: &ID3D12Resource, source: &Region, tile: usize) {
    let Storage::Buffer { mappings, .. } = &source.storage else { unreachable!("fixture reservation") };
    let mappings = lock(mappings);
    let page = mappings[tile].page.as_ref().expect("fixture source tile is mapped");
    issue_tile_update(queue, target, 0, 1, Some(page), false);
}

#[cfg(all(test, feature = "diagnostics"))]
pub(crate) fn warm_ordinary_capture_fixture(
    device: &ID3D12Device, queue: &ID3D12CommandQueue, regions: &[(&Arc<Region>, u64)],
) -> anyhow::Result<()> {
    let mut pending = Pending { _residency: None, value: 1, _targets: Vec::new(), _old: Vec::new(), _upload: None, dma: None, compute: None };
    for &(region, address) in regions {
        for first in 0..(region.size / TILE) as u32 {
            let tile = address + u64::from(first) * TILE;
            let backing = crate::inplace::native_buffer_tile(device, tile)
                .map_err(|error| anyhow::anyhow!("could not import ordinary XMem tile {tile:#x}: {}", error.report().1))?;
            Update { target: region.clone(), first, count: 1, source: MappingSource::Physical(Some(Page { backing, index: 0 })), repeated: false }
                .apply(queue, mapping_generation(), None, &mut pending);
        }
        GpuRead { target: region.clone(), offset: 0, bytes: region.size }.refresh(device, &mut pending._upload)?;
    }
    // SAFETY: this test owns the queue and retains the backing and upload
    // until the initialization marker completes.
    unsafe {
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        if let Some(upload) = &pending._upload {
            queue.ExecuteCommandLists(&[Some(upload.close()?)]);
        }
        queue.Signal(&fence, 1)?;
        fence.SetEventOnCompletion(1, Default::default())?;
        device.GetDeviceRemovedReason()?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn pending_write_fixture(region: &Region, offset: u64) -> bool {
    let Storage::Buffer { mappings, .. } = &region.storage else { return false };
    let mappings = lock(mappings);
    let Some(page) = mappings[(offset / TILE) as usize].page.as_ref() else { return false };
    let offset = page.backing.tile_offset(page.index) + offset % TILE;
    let (_, finished) = crate::host::submissions();
    lock(&page.backing.producers).iter().any(|(fence, range)| !fence.complete(finished) && range.contains(&offset))
}

#[cfg(test)]
#[test]
fn completed_producers_publish_disjoint_ranges_before_a_blocked_prefix() {
    let mut pending = VecDeque::from([(0, 0..16), (1, 8..24), (2, 20..32), (3, 32..48), (4, 48..64)]);
    let mut published = Vec::new();
    publish_completed_ranges(&mut pending, |id| *id != 0, |range| published.push(range));
    assert_eq!(published, [32..48, 48..64]);
    assert_eq!(pending, VecDeque::from([(0, 0..16), (1, 8..24), (2, 20..32)]));
    publish_completed_ranges(&mut pending, |_| true, |range| published.push(range));
    assert_eq!(published, [32..48, 48..64, 0..16, 8..24, 20..32]);
    assert!(pending.is_empty());
}

#[cfg(test)]
#[test]
fn detile_tracks_physical_bytes_without_refreshing_a_disjoint_view() {
    let backing = crate::memory_content::Content::new(4 * TILE);
    // The guest interval crosses a mapping boundary. Its two physical
    // spans are clipped independently and the second maps before the first.
    let guest = TILE - 16..TILE + 32;
    let first = physical_span(3 * TILE, 0, &guest);
    let second = physical_span(TILE, TILE, &guest);
    assert_eq!(first, 4 * TILE - 16..4 * TILE);
    assert_eq!(second, TILE..TILE + 32);
    let mut pending = VecDeque::new();
    assert_eq!(ready_detile_content(&backing, &pending, second.clone()), Some(0));
    // A producer on another view of the same tile touches one adjacent
    // subresource, then publishes without changing this interval.
    pending.push_back((1, TILE + 32..TILE + 48));
    assert_eq!(ready_detile_content(&backing, &pending, second.clone()), Some(0));
    publish_completed_ranges(&mut pending, |_| true, |range| { backing.publish(range, true).unwrap(); });
    assert_eq!(ready_detile_content(&backing, &pending, second.clone()), Some(0));
    // The following producer changes one byte of this interval through a
    // physical alias. The completed stamp cannot stand in for its contents.
    pending.push_back((2, TILE + 31..TILE + 40));
    assert_eq!(ready_detile_content(&backing, &pending, second.clone()), None);
    assert_eq!(ready_detile_content(&backing, &pending, first), Some(0));
    publish_completed_ranges(&mut pending, |_| true, |range| { backing.publish(range, true).unwrap(); });
    assert_eq!(ready_detile_content(&backing, &pending, second.clone()), Some(2));
    // Unknown CPU alias dirtiness publishes the whole tile in refresh_ranges.
    assert_eq!(backing.publish(TILE..2 * TILE, false), Some(3));
    assert_eq!(ready_detile_content(&backing, &pending, second), Some(3));
}
