//! Immutable sparse lookup buffers shared by completed guarded recordings.
//! A cached table holds lookup bytes. Each consumer holds and validates
//! its own exact native slot leases and resource access plan.

use std::{collections::{BTreeMap, VecDeque}, sync::{Arc, Mutex}};
use windows::Win32::Graphics::Direct3D12::*;

use super::{Host, HostList, transition, uav_pool::OrderedScratch};

const TABLES: usize = 128;
const ROWS: usize = 8192;

// Native slots and lookup buffers have different costs. Only ordinary
// read-only backings can stay alive between recordings. Charge the whole
// allocation for each projected view, including different views of it.
const VIEWS: usize = 2048;
const VIEW_BYTES: u64 = 256 << 20;

pub(crate) struct View {
    heap: u64,
    slot: Arc<crate::descriptor::SparseSlots>,
    bytes: u64,
}

impl View {
    pub(crate) fn candidate(
        heap: u64, slot: &Arc<crate::descriptor::SparseSlots>, texture: Option<&crate::resource::HostTexture>,
    ) -> Option<Self> {
        if !crate::asked_for!("XORCIST_BINDLESS_RESIDENT_VIEWS") || slot.published() { return None }
        let bytes = match texture { Some(texture) => texture.resident_view_bytes()?, None => 0 };
        (bytes <= VIEW_BYTES).then(|| Self { heap, slot: slot.clone(), bytes })
    }
}

type ViewKey = (u64, u32);

struct Views {
    entries: BTreeMap<ViewKey, View>,
    age: VecDeque<ViewKey>,
    bytes: u64,
}

impl Views {
    fn remove(&mut self, key: ViewKey) -> Option<View> {
        let entry = self.entries.remove(&key)?;
        self.bytes -= entry.bytes;
        entry.slot.unpublish();
        Some(entry)
    }
}

static NATIVE_VIEWS: Mutex<Views> = Mutex::new(Views { entries: BTreeMap::new(), age: VecDeque::new(), bytes: 0 });

pub(crate) fn publish_views(views: Vec<View>) {
    if views.is_empty() { return }
    let mut evicted = Vec::new();
    let mut catalog = NATIVE_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    for view in views {
        let key = (view.heap, view.slot.first());
        if !view.slot.try_publish() {
            evicted.push(view);
            continue;
        }
        while catalog.entries.len() >= VIEWS || catalog.bytes + view.bytes > VIEW_BYTES {
            let oldest = catalog.age.pop_front().expect("resident view budget has an oldest entry");
            evicted.extend(catalog.remove(oldest));
        }
        catalog.bytes += view.bytes;
        catalog.age.push_back(key);
        catalog.entries.insert(key, view);
    }
    drop(catalog);
    for view in evicted { crate::descriptor::SparseSlots::retire_landed(view.slot); }
}

pub(crate) fn invalidate_view(heap: u64, slot: u32) {
    let key = (heap, slot);
    let mut catalog = NATIVE_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(view) = catalog.remove(key) {
        catalog.age.retain(|&entry| entry != key);
        drop(catalog);
        crate::descriptor::SparseSlots::retire_landed(view.slot);
    }
}

enum Backing {
    Device(Arc<OrderedScratch>),
    Upload(ID3D12Resource),
}

impl Backing {
    fn buffer(&self) -> &ID3D12Resource {
        match self { Self::Device(scratch) => &scratch.buffer, Self::Upload(buffer) => buffer }
    }
}

pub(crate) struct Table {
    heap: u64,
    signature: Vec<[u32; 3]>,
    backing: Backing,
}

impl Table {
    fn address(&self) -> u64 {
        // SAFETY: this table owns its device or upload buffer.
        unsafe { self.backing.buffer().GetGPUVirtualAddress() }
    }

    fn row_count(&self) -> usize { self.signature.len() - 1 }
}

#[derive(Default)]
struct Cache {
    tables: VecDeque<Arc<Table>>,
    rows: usize,
}

impl Cache {
    fn remove(&mut self, pos: usize) -> Arc<Table> {
        let entry = self.tables.remove(pos).expect("resident sparse table position");
        self.rows -= entry.row_count();
        entry
    }

    fn position(&self, heap: u64, signature: &[[u32; 3]]) -> Option<usize> {
        self.tables.iter().position(|table| table.heap == heap && table.signature == signature)
    }
}

static CACHE: Mutex<Cache> = Mutex::new(Cache { tables: VecDeque::new(), rows: 0 });

pub(crate) fn enabled() -> bool {
    crate::asked_for!("XORCIST_BINDLESS_RESIDENT_TABLES") || crate::bindless_snapshot::mixed_gpu_batch()
}

pub(crate) fn fits(rows: usize) -> bool { (1..=ROWS).contains(&rows) }

pub(crate) fn lookup(list: &HostList, heap: u64, signature: &[[u32; 3]]) -> Option<u64> {
    let table = {
        let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let pos = cache.position(heap, signature)?;
        let table = cache.tables.remove(pos)?;
        cache.tables.push_back(table.clone());
        table
    };
    let address = table.address();
    // Keep the immutable buffer until this consumer retires, including
    // when another recording evicts the cache entry. The caller pins
    // the current versions of the referenced descriptor slots separately.
    list.hold(Box::new(table));
    Some(address)
}

pub(crate) fn record(
    host: &Host, list: &HostList, heap: u64, signature: Vec<[u32; 3]>,
    rows: &[[u32; 4]],
) -> Option<(Arc<Table>, u64)> {
    if signature.len().checked_add(1)? != rows.len() || !fits(signature.len().checked_sub(1)?) {
        return None;
    }
    let size = std::mem::size_of_val(rows) as u64;
    let backing = if host.unified_memory() {
        let (upload, data) = host.upload_buffer_own(size)?;
        // SAFETY: this fresh upload is sized for every table row.
        unsafe { std::ptr::copy_nonoverlapping(rows.as_ptr().cast::<u8>(), data, size as usize) };
        Backing::Upload(upload)
    } else {
        let backing = OrderedScratch::new(host, size, true)?;
        let (upload, data) = list.upload(host, size)?;
        // SAFETY: the upload and leased default buffer both cover the table.
        // Publication waits for this recording's existing completion fence.
        unsafe {
            std::ptr::copy_nonoverlapping(rows.as_ptr().cast::<u8>(), data, size as usize);
            list.list.ResourceBarrier(&[transition(&backing.buffer, D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST)]);
            list.list.CopyBufferRegion(&backing.buffer, 0, &upload, 0, size);
            list.list.ResourceBarrier(&[transition(&backing.buffer, D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
        }
        Backing::Device(backing)
    };
    let table = Arc::new(Table { heap, signature, backing });
    let address = table.address();
    list.hold(Box::new(table.clone()));
    Some((table, address))
}

/// Only call after successful GPU retirement. Buffers decay to COMMON at
/// Execute completion. Later recordings promote them for immutable SRV use.
pub(crate) fn publish(tables: Vec<Arc<Table>>) {
    if tables.is_empty() { return }
    let mut evicted = Vec::new();
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    for table in tables {
        if let Some(pos) = cache.position(table.heap, &table.signature) {
            let existing = cache.tables.remove(pos).expect("resident sparse table position");
            cache.tables.push_back(existing);
            evicted.push(table);
            continue;
        }
        while cache.tables.len() >= TABLES || cache.rows + table.row_count() > ROWS {
            evicted.push(cache.remove(0));
        }
        cache.rows += table.row_count();
        cache.tables.push_back(table);
    }
    drop(cache);
    drop(evicted);
}

#[cfg(test)]
fn evict_heap(heap: u64) -> bool {
    let mut evicted = Vec::new();
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    for pos in (0..cache.tables.len()).rev() {
        if cache.tables[pos].heap == heap { evicted.push(cache.remove(pos)); }
    }
    drop(cache);
    !evicted.is_empty()
}

#[test]
#[ignore = "requires a native D3D12 adapter with DXC and shader model 6.6"]
fn reused_table_retains_the_original_view_through_submission_and_eviction() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use windows::core::Interface;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_UINT, DXGI_SAMPLE_DESC};
    use crate::{descriptor, object, resource};

    let adapter = super::host().context("D3D12 adapter")?;
    let (heap_object, handle) = descriptor::test_view_heap(1);
    let heap = descriptor::heap(heap_object);
    let native_heap = heap.host().context("native view heap")?;
    let properties = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let guid = ID3D12Resource::IID;
    let iid = object::guid(guid.data1, guid.data2, guid.data3, guid.data4);
    let null = std::ptr::null();
    let view = [DXGI_FORMAT_R32_UINT.0 as u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0];
    let make = |width| -> anyhow::Result<crate::object::This> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: width, Height: 32,
            DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R32_UINT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default()
        };
        let mut texture = null;
        ensure!(resource::create_committed(null, (&raw const properties).cast(), 0, (&raw const desc).cast(),
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32, null.cast(), &iid, &mut texture) == 0);
        resource::sparse_texture_copy(texture).ok().flatten().context("texture backing")?;
        descriptor::create_srv(null, texture, &view, handle);
        Ok(texture)
    };
    let original = make(64)?;
    let kind = (xorcist_shader::emit::SPARSE_TEXTURE_KIND | xorcist_shader::emit::SPARSE_TEXTURE_UINT) as u8;
    let lease = |texture| -> anyhow::Result<_> {
        let words = descriptor::record_at(handle).context("guest view generation")?;
        let view = descriptor::view(handle).context("guest SRV")?;
        let backing = resource::made_copy(texture).context("retained texture")?;
        let slots = native_heap.sparse_texture_slot(heap, (0, kind), words, &view, Some(&backing))
            .context("private native descriptor")?;
        let retained = descriptor::TableRecord::retain_sparse(heap, handle, &view, words, slots.clone(), Some(&backing.texture))
            .context("stamped record of the private descriptor")?;
        Ok((slots, retained))
    };
    let (slots, retained) = lease(original)?;
    let signature = vec![[1, 0, 1], [1 << 30, slots.first(), u32::from(kind)]];
    let rows = [[1, 0, 1, 1], [1 << 30, slots.first(), u32::from(kind), 1], [u32::MAX, 0, 0, 0]];
    let producer = adapter.new_list()?;
    producer.defer_native_descriptor(retained);
    let (table, address) = record(adapter, &producer, native_heap.id(), signature.clone(), &rows)
        .context("recording the resident table upload")?;
    let consumer = adapter.new_list()?;
    assert!(lookup(&consumer, native_heap.id(), &signature).is_none());
    producer.changed_something();
    producer.close();
    adapter.execute(&[&producer]);
    publish(vec![table]);
    let original_slot = slots.first();
    publish_views(vec![View { heap: native_heap.id(), slot: slots, bytes: 64 * 32 * 4 }]);
    drop(producer);
    let (retired_slot, retained) = lease(original)?;
    ensure!(retired_slot.first() == original_slot && retired_slot.published(),
        "the prepared native view was lost after its producer retired");
    consumer.defer_native_descriptor(retained);
    assert_eq!(lookup(&consumer, native_heap.id(), &signature), Some(address));

    let code = crate::hlsl::dxc_compile_for("retained typed table", r#"
ByteAddressBuffer table: register(t0);
RWByteAddressBuffer result: register(u0);
[RootSignature("RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), SRV(t0), UAV(u0)")]
[numthreads(1,1,1)]
void main() {
    Texture2D<uint> image = ResourceDescriptorHeap[table.Load(20)];
    uint width, height;
    image.GetDimensions(width, height);
    result.Store(0, width);
}
"#, "main", "cs_6_6")?;
    let output = adapter.uav_buffer_now(4).context("width witness")?;
    let readback = consumer.native_direct_read_back(4).context("GPU result")?;
    assert!(evict_heap(native_heap.id()));
    assert!(lookup(&consumer, native_heap.id(), &signature).is_none());
    // SAFETY: the consuming recording owns the previously published buffer
    // and its exact original texture view through the completion fence.
    let (_root, _pso) = unsafe {
        let root: ID3D12RootSignature = adapter.device.CreateRootSignature(0, &code)?;
        let pso: ID3D12PipelineState = adapter.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        })?;
        consumer.list.ResourceBarrier(&[transition(&output, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        consumer.list.SetDescriptorHeaps(&[Some(native_heap.heap.clone())]);
        consumer.list.SetComputeRootSignature(&root);
        consumer.list.SetPipelineState(&pso);
        consumer.list.SetComputeRootShaderResourceView(0, address);
        consumer.list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
        consumer.list.Dispatch(1, 1, 1);
        consumer.list.ResourceBarrier(&[transition(&output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        consumer.list.CopyBufferRegion(readback.resource(), readback.offset(), &output, 0, 4);
        (root, pso)
    };
    consumer.changed_something();
    consumer.close();
    adapter.execute(&[&consumer]);
    // SAFETY: the consuming recording has completed its 4-byte copy.
    assert_eq!(unsafe { readback.data().cast::<u32>().read_unaligned() }, 64);
    ensure!(adapter.log_messages().is_none(), "D3D12 rejected resident table reuse");
    let replacement = make(96)?;
    let (replacement_slot, _) = lease(replacement)?;
    let original_backing = resource::made_copy(original).context("in-flight view backing")?;
    let replacement_backing = resource::made_copy(replacement).context("replacement view backing")?;
    ensure!(!retired_slot.published() && replacement_slot.first() != original_slot,
        "a descriptor rewrite did not supersede its published view");
    ensure!(native_heap.shows(original_slot, &original_backing.texture) == Some(true)
        && native_heap.shows(replacement_slot.first(), &replacement_backing.texture) == Some(true),
        "superseding a view changed an existing native slot");
    drop(consumer);
    resource::resource_release(replacement);
    resource::resource_release(original);
    descriptor::test_release_heap(heap_object);
    Ok(())
}
