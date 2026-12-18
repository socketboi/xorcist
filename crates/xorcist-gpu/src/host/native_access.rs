//! Native resource accesses retained by a closed recording and resolved at issue.

use super::{CheckedDirect, DirectQueueSource, DirectRetirement, FINISHED, Host, HostList, Step};
use crate::{descriptor, gpu_va, hwrt, resource};
use crate::memory_content::HtileWrite;
use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::{Arc, Mutex, Weak, atomic::Ordering};
use windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue;

fn opaque_cpu_effects(deferred: &super::Deferred) -> bool {
    !deferred.writes.is_empty() || !deferred.backs.is_empty()
        || !deferred.back_wanted.is_empty() || deferred.copies.iter().any(|step| {
            matches!(step, Step::Copy(..) | Step::Run(_) | Step::Placed(_))
        })
}

impl Host {
    pub(crate) fn issue_checked_direct_and_snapshot(
        &self, lists: Vec<HostList>, guest: Option<usize>, snapshot_tail: Option<crate::list::Detached>,
    ) -> DirectRetirement {
        self.issue_direct_segment(lists, guest, snapshot_tail.into_iter().collect(), false)
    }

    /// Keep each protected invocation and private prefix in its own
    /// ExecuteCommandLists call. Only reservation and retirement are shared.
    pub(crate) fn issue_direct_segment(
        &self, lists: Vec<HostList>, guest: Option<usize>, snapshots: Vec<crate::list::Detached>, ordered: bool,
    ) -> DirectRetirement {
        if lists.is_empty() {
            assert!(snapshots.is_empty());
            return DirectRetirement::Ready(lists);
        }
        let source = guest.map_or(DirectQueueSource::Internal, DirectQueueSource::GuestDirect);
        let runs: Vec<_> = lists.iter().chain(snapshots.iter().map(crate::list::Detached::host)).collect();
        let boundaries: Vec<_> = (if ordered { 1 } else { lists.len() }..runs.len()).collect();
        let parts = boundaries.as_slice();
        #[cfg(feature = "diagnostics")]
        let serial = crate::bindless_snapshot::profile_mode() == Some(true);
        #[cfg(not(feature = "diagnostics"))]
        let serial = false;
        if serial || !super::relay() {
            let _ = self.submit(&runs, parts, false, false, source);
            return DirectRetirement::Ready(lists);
        }
        super::late_threads();
        let (submitted, sent) = self.submit(&runs, parts, true, false, source)
            .expect("checked Direct always takes a flight on the relay");
        let number = sent.number;
        let (completed, ready) = std::sync::mpsc::channel();
        self.queue_owned_flight(submitted, sent, Some(CheckedDirect { lists, completed }), snapshots);
        DirectRetirement::Waiting { number, lists: ready }
    }
}

impl super::Batch {
    /// Brings `[from, to)` of a copy up to date, timed.
    pub(super) fn update(shadow: &crate::shadow::Shadow, from: usize, to: usize) {
        let started = std::time::Instant::now();
        let _one = crate::timeline::span("a copy's refresh");
        let copied = shadow.update(from, to - from);
        let us = started.elapsed().as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::range(from, to - from, us, 0);
        super::PREPARING[0].fetch_add(us, Ordering::Relaxed);
        super::REFRESH_UPDATES[usize::from(copied != 0)].fetch_add(1, Ordering::Relaxed);
        if copied != 0 {
            super::PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
        }
        crate::cores::log::note(crate::cores::log::COPIES, us);
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn trace_depth_completion(list: &HostList) {
    if tracing::enabled!(target: "xorcist_gpu::htile_binding", tracing::Level::TRACE)
        && list.deferred().closed_native.as_ref().is_some_and(|plan| plan.writes.iter().any(|write|
            matches!(write.htile, Some(HtileWrite::Expanded { planes }) if planes & 1 != 0)))
    {
        // This is reached after completion of the list's GPU submission.
        // Command notes also survive when the title has not reset the list.
        for (command, _) in list.notes.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            if command.starts_with("mesh ") || command.starts_with("indirect ") && command.contains("[mesh ") {
                let command = command.split_once(" targets ").map_or(command.as_str(), |(name, _)| name);
                tracing::trace!(target: "xorcist_gpu::htile_binding", host_list = ?list.list, command,
                    "GPU completed mesh list with physical depth publication");
            }
        }
    }
}

pub(super) struct SectionRootRead {
    address: usize,
    bytes: usize,
    // An owned copy may be recorded during a remap. It must prove its
    // physical source against every retained attachment before issue.
    physical: Option<Vec<crate::inplace::ShaderSectionRun>>,
    legacy_attachment: Option<Box<[gpu_va::PrivateBacking]>>,
    ledger_private: bool,
    ordinary_aliases: Vec<gpu_va::GpuRead>,
    deferred_copy: bool,
    #[cfg(feature = "diagnostics")]
    origin: &'static std::panic::Location<'static>,
}

struct SparseRoot {
    reservation: Arc<crate::watch::ReservationStamp>,
    private_generation: u64,
    proof: usize,
}

#[cfg(test)]
#[test]
fn stencil_root_index_preserves_distinct_backings_of_the_same_range() {
    let root = |address, physical| SectionRootRead {
        address, bytes: 4, physical, legacy_attachment: None, ledger_private: false,
        ordinary_aliases: Vec::new(), deferred_copy: false,
        #[cfg(feature = "diagnostics")]
        origin: std::panic::Location::caller(),
    };
    let mut plan = NativeAccessPlan::default();
    for word in 0..4096 {
        plan.retain_stencil_root(root(word * 16, Some(Vec::new())));
    }
    let address = 53 * 16;
    let changed = plan.retain_stencil_root(root(address, None));
    assert_eq!(plan.find_stencil_root(address, 4, |entry| entry.physical.as_ref().is_some_and(Vec::is_empty)), Some(53));
    assert_eq!(plan.find_stencil_root(address, 4, |entry| entry.physical.is_none()), Some(changed));
    assert_eq!(plan.find_stencil_root(address + 4, 4, |_| true), None);
    plan.end_sparse_preparation();
    assert_eq!(plan.stencil_roots.len(), 4097);
    assert!(plan.stencil_root_index.is_empty());
}

/// A producer always establishes ordered logical samples on a particular
/// native texture. Only a physical producer also establishes the HTile
/// encoding that attachment operations may consume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HtileEvidence { Unverified, Verified }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DepthAccess { NativeSrv, PhysicalAttachment }

impl HtileEvidence {
    fn supports(self, access: DepthAccess) -> bool {
        access == DepthAccess::NativeSrv || self == Self::Verified
    }
}

pub(super) struct DepthProducer {
    texture: Arc<resource::HostTexture>,
    metadata: gpu_va::GpuRead,
    planes: [Option<DepthPlaneProducer>; 2],
}

struct DepthPlaneProducer {
    source: gpu_va::GpuRead,
    htile: HtileEvidence,
    writes_end: usize,
    steps_end: usize,
}

struct DepthPlaneRead {
    texture: Arc<resource::HostTexture>,
    metadata: gpu_va::GpuRead,
    source: gpu_va::GpuRead,
    stencil: bool,
}

fn depth_plane_has_deferred_write(metadata: &gpu_va::GpuRead, plane: &gpu_va::GpuRead, steps: &[Step]) -> bool {
    let overlap = |start: usize, len: usize| {
        [metadata, plane].into_iter().any(|range| {
            let at = (range.target.address() + range.offset) as usize;
            start < at + range.bytes as usize && at < start.saturating_add(len)
                || range.target.is_section_texture() && crate::inplace::overlaps_section(start, len)
                    && checked_shader_sections(start, len).is_none_or(|runs| {
                        let physical = runs.iter().map(|&(_, section, offset, bytes)| (section, offset, bytes)).collect::<Vec<_>>();
                        !range.target.disjoint_section_range(range.offset, range.bytes, &physical)
                    })
        })
    };
    steps.iter().any(|step| match step {
        // A native write's exact HTile mask is accounted for in the
        // native write list. The Shadow step only arranges its handback.
        Step::GpuWrite(_, at, len, false) | Step::Copy(at, _, len) | Step::ExactCopy(at, _, len, _) => overlap(*at, *len),
        Step::Placed(copy) => overlap(copy.dst, copy.len),
        Step::Run(_) => true,
        Step::Host(_, _, shadows, _) => metadata.target.private_shadow().is_some_and(|shadow| {
            shadows.contains(&(Arc::as_ptr(shadow) as usize))
        }),
        _ => false,
    })
}

#[cfg(test)]
#[test]
#[ignore = "requires native D3D12 ordinary XMem"]
fn logical_stencil_checks_its_plane_and_metadata_through_cpu_aliases() -> anyhow::Result<()> {
    use anyhow::Context;
    let tile = crate::pagebuf::TILE;
    let mut section = gpu_va::OrdinarySectionFixture::new(4);
    let alias = section.alias_address() as usize;
    let target = gpu_va::section_texture(section.address(0), 3 * tile).context("section-backed depth/stencil")?;
    let range = |offset| gpu_va::GpuRead { target: target.clone(), offset, bytes: tile };
    let metadata = range(0);
    let depth = range(tile);
    let stencil = range(2 * tile);
    let cpu_write = |offset| [Step::Copy(alias + offset as usize, 0, 4)];
    assert!(depth_plane_has_deferred_write(&metadata, &stencil, &cpu_write(0)));
    assert!(!depth_plane_has_deferred_write(&metadata, &stencil, &cpu_write(tile)));
    assert!(depth_plane_has_deferred_write(&metadata, &stencil, &cpu_write(2 * tile)));
    assert!(!depth_plane_has_deferred_write(&metadata, &stencil, &cpu_write(3 * tile)));
    assert!(depth_plane_has_deferred_write(&metadata, &depth, &cpu_write(tile)));
    assert!(!depth_plane_has_deferred_write(&metadata, &depth, &cpu_write(2 * tile)));

    let list = super::host().context("native Direct host")?.new_list()?;
    let attachments = || [metadata.clone(), depth.clone(), stencil.clone()].into_iter();
    assert!(!list.check_legacy_draw_attachment(alias as u64 + tile, tile, attachments()));
    assert!(list.check_legacy_draw_attachment(alias as u64 + 3 * tile, tile, attachments()));
    let whole = gpu_va::GpuRead { target: target.clone(), offset: 0, bytes: 3 * tile };
    list.mapped_draw_bindings(Some(whole), Vec::new(), || {
        assert!(!list.check_stencil_uav_placement(alias as u64 + tile, tile));
        assert!(list.check_stencil_uav_placement(alias as u64 + 3 * tile, tile));
        true
    });

    let depth_proof = WeakDepthRange::new(&depth).context("section depth version")?;
    let alias_target = gpu_va::section_texture(alias as u64, 3 * tile).context("aliased GPU view")?;
    let alias_write = |offset| gpu_va::GpuWrite {
        target: alias_target.clone(), offset, bytes: 4, stores: None, htile: None,
    };
    assert!(depth.overlaps_section_write(&alias_write(tile)));
    assert!(!depth.overlaps_section_write(&alias_write(2 * tile)));
    section.write((2 * tile) as usize, &[0x35; 4]);
    assert!(depth_proof.live().is_some());
    section.write(tile as usize, &[0x24; 4]);
    assert!(depth_proof.live().is_none());
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires native D3D12 ordinary XMem"]
fn draw_peers_keep_exact_private_generations_across_partial_recommit() -> anyhow::Result<()> {
    use anyhow::Context;
    crate::console::set(crate::console::Console::SeriesX);
    let host = super::host().context("native Direct host")?;
    let page = 4096;
    let mut allocation = vec![0u8; 5 * page];
    let base = (allocation.as_mut_ptr() as usize).next_multiple_of(page);
    let size = 3 * page;
    let at = base as u64 + 4;
    let bytes = size as u64 - 8;
    let section = gpu_va::OrdinarySectionFixture::new(1);
    let peer = (section.address(0), crate::pagebuf::TILE);
    let record = |private| -> anyhow::Result<_> {
        let list = host.new_list()?;
        assert!(!list.disjoint_legacy_texture_peer((at, bytes), (at + bytes - 1, 4)));
        assert!(list.disjoint_legacy_texture_peer(peer, (at, bytes)));
        assert!(list.check_legacy_draw_attachment(at, bytes, std::iter::empty()));
        let deferred = list.deferred();
        let [proof] = deferred.recording_native.stencil_roots.as_slice() else {
            anyhow::bail!("both users must retain the same generation vector")
        };
        assert_eq!(proof.ledger_private, private);
        assert!(proof.validate());
        proof.legacy_attachment.clone().context("missing private generation vector")
    };
    gpu_va::private_xmem_committed(base, size);
    let full = record(true)?;
    let middle = base + page;
    assert!(!gpu_va::private_xmem_free_with(middle, page, false, || false));
    assert!(gpu_va::private_xmem_matches(at, bytes, &full).is_some());
    assert!(gpu_va::private_xmem_free_with(middle, page, false, || true));
    assert!(gpu_va::private_xmem_matches(at, bytes, &full).is_none());
    let partial = record(false)?;
    assert_eq!(partial.len(), 2);
    gpu_va::private_xmem_committed(middle, page);
    let replacement = record(true)?;
    assert_eq!(replacement.len(), 3);
    assert_eq!(partial.as_ref(), &[replacement[0], replacement[2]]);
    assert!(gpu_va::private_xmem_matches(at, bytes, &full).is_none());
    assert!(gpu_va::private_xmem_matches(at, bytes, &partial).is_none());
    assert!(gpu_va::private_xmem_free_with(base, size, false, || true));
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires native D3D12 ordinary XMem"]
fn sparse_section_proof_rechecks_physical_aliases_when_the_attachment_changes() -> anyhow::Result<()> {
    use anyhow::Context;
    crate::console::set(crate::console::Console::SeriesX);
    let tile = crate::pagebuf::TILE;
    let mut section = gpu_va::OrdinarySectionFixture::new(4);
    let alias = section.alias_address();
    let list = super::host().context("native Direct host")?.new_list()?;
    let first = gpu_va::section_texture(section.address(0), 3 * tile).context("first attachment")?;
    list.mapped_draw_bindings(Some(gpu_va::GpuRead { target: first, offset: 0, bytes: 3 * tile }), Vec::new(), || {
        assert!(!list.track_sparse_texture(alias + tile, tile));
        assert!(list.track_sparse_texture(alias + 3 * tile, tile));
        assert!(list.track_sparse_texture(alias + 3 * tile, tile));
        true
    });
    let next = gpu_va::section_texture(section.address((3 * tile) as usize), tile).context("second attachment")?;
    list.mapped_draw_bindings(Some(gpu_va::GpuRead { target: next, offset: 0, bytes: tile }), Vec::new(), || {
        assert!(!list.track_sparse_texture(alias + 3 * tile, tile));
        true
    });
    let deferred = list.deferred();
    assert_eq!(deferred.recording_native.stencil_roots.len(), 1);
    let proof = &deferred.recording_native.stencil_roots[0];
    assert_eq!(proof.ordinary_aliases.len(), 1);
    assert!(proof.validate());
    let runs = crate::inplace::shader_section_runs(alias as usize, (4 * tile) as usize).context("fixture mapping")?;
    let [(base, identity, offset, _)] = runs.as_slice() else { anyhow::bail!("fixture needs one contiguous run") };
    let first = (*base, *identity, *offset, tile as usize);
    let last = (3 * tile as usize, *identity, *offset + 3 * tile, tile as usize);
    assert!(preserves_section_runs(&[first, last], &runs));
    let replaced = (last.0, last.1, *offset + 2 * tile, last.3);
    assert!(!preserves_section_runs(&[first, replaced], &runs));
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires native D3D12 ordinary XMem"]
fn deferred_section_read_rechecks_a_mapping_that_is_in_flight_at_recording() -> anyhow::Result<()> {
    use anyhow::Context;
    let tile = crate::pagebuf::TILE;
    let section = gpu_va::OrdinarySectionFixture::new(5);
    let target = gpu_va::section_texture(section.address(tile as usize), 2 * tile).context("mapped attachment")?;
    let list = super::host().context("native Direct host")?.new_list()?;
    let attachment = gpu_va::GpuRead { target, offset: 0, bytes: 2 * tile };
    section.with_scattered_alias(|address| {
        let runs = crate::inplace::shader_section_runs(address as usize, (3 * tile) as usize).context("fixture mapping")?;
        let [_, (offset, _, physical, bytes)] = runs.as_slice() else { anyhow::bail!("fixture needs two section runs") };
        let at = address as usize + offset;
        {
            let _changing = crate::watch::title_memory_remapping_of(&[(at, *bytes)]);
            crate::inplace::views_gone(at, *bytes);
            list.mapped_draw_bindings(Some(attachment), Vec::new(), || {
                list.check_stencil_section_range(address, 3 * tile, None, 1, true);
                true
            });
            section.publish_view(at, *bytes, *physical);
        }
        let deferred = list.deferred();
        let [proof] = deferred.recording_native.stencil_roots.as_slice() else { anyhow::bail!("missing deferred proof") };
        assert!(proof.physical.is_none());
        assert!(proof.deferred_copy);
        assert_eq!(proof.ordinary_aliases.len(), 1);
        assert!(proof.validate());
        Ok(())
    })
}

#[cfg(test)]
#[test]
#[ignore = "requires native D3D12 ordinary XMem"]
fn byte_uav_proof_checks_current_draw_and_retains_earlier_reads() -> anyhow::Result<()> {
    use anyhow::Context;
    let tile = crate::pagebuf::TILE;
    let mut section = gpu_va::OrdinarySectionFixture::new(4);
    let alias = section.alias_address();
    let target = gpu_va::section_texture(section.address(0), 3 * tile).context("mapped backing")?;
    let attachment = gpu_va::section_texture(section.address((3 * tile) as usize), tile).context("mapped attachment")?;
    let read = gpu_va::GpuRead { target, offset: 0, bytes: tile };
    let list = super::host().context("native Direct host")?.new_list()?;
    let draw = |bind: &dyn Fn()| list.mapped_draw_bindings(Some(gpu_va::GpuRead { target: attachment.clone(), offset: 0, bytes: tile }), Vec::new(), || {
        bind();
        true
    });
    draw(&|| {
        assert!(list.track_sparse_texture(alias + tile, tile));
        list.defer_native_read(read.clone());
    });
    draw(&|| {
        assert!(list.isolated_legacy_texture(alias, 2 * tile));
    });
    draw(&|| {
        // The reused proof still belongs to this Draw when rebound.
        assert!(list.track_sparse_texture(alias + tile, tile));
        assert!(!list.isolated_legacy_texture(alias, 2 * tile));
    });
    draw(&|| {
        list.defer_native_read(read.clone());
        assert!(!list.isolated_legacy_texture(alias, 2 * tile));
    });
    let deferred = list.deferred();
    assert_eq!(deferred.recording_native.stencil_roots.len(), 1);
    assert!(deferred.recording_native.stencil_roots[0].validate());
    assert!(deferred.recording_native.reads[0].same_range(&read));
    Ok(())
}

struct DepthRequest {
    read: DepthPlaneRead,
    writes_before: usize,
    steps_before: usize,
    access: DepthAccess,
}

impl DepthRequest {
    fn matches(&self, read: &DepthPlaneRead) -> bool {
        Arc::ptr_eq(&self.read.texture, &read.texture) && self.read.stencil == read.stencil
            && self.read.metadata.same_range(&read.metadata) && self.read.source.same_range(&read.source)
    }

    fn completed_producer(
        &self, authority: &DepthAuthority, source: DirectQueueSource, queue: &ID3D12CommandQueue, finished: u64,
    ) -> bool {
        authority.submission <= finished && earlier_depth_producer(source, authority.queue_source, self.access)
            && authority.htile.supports(self.access) && authority.live().is_some_and(|read| {
                self.matches(&read) && gpu_va::texture_ordered_on(&read.texture, queue)
            })
    }
}

#[derive(Default)]
pub(super) struct DirectDepthAuthorities(Vec<DepthAuthority>);

struct DepthAuthority {
    texture: Weak<resource::HostTexture>,
    metadata: WeakDepthRange,
    source: WeakDepthRange,
    stencil: bool,
    htile: HtileEvidence,
    queue_source: DirectQueueSource,
    submission: u64,
}

struct WeakDepthRange {
    target: Weak<gpu_va::Region>,
    offset: u64,
    bytes: u64,
    section: Option<Vec<gpu_va::SectionDepthVersion>>,
}

impl WeakDepthRange {
    fn new(read: &gpu_va::GpuRead) -> Option<Self> {
        let section = if read.target.is_section_texture() { Some(read.section_depth_versions()?) }
            else { read.target.private_shadow()?; None };
        Some(Self { target: Arc::downgrade(&read.target), offset: read.offset, bytes: read.bytes, section })
    }

    fn live(&self) -> Option<gpu_va::GpuRead> {
        let target = self.target.upgrade()?;
        let read = gpu_va::GpuRead { target, offset: self.offset, bytes: self.bytes };
        let current = if let Some(versions) = &self.section {
            read.section_depth_current(versions)
        } else {
            read.target.private_shadow().is_some_and(|shadow| shadow.current_private_backing() && !shadow.is_taken_over())
        };
        current.then_some(read)
    }
}

impl DepthAuthority {
    fn live(&self) -> Option<DepthPlaneRead> {
        // Even a logical view names this allocation. Unclassified writes
        // to its metadata can change the interpretation of its samples.
        Some(DepthPlaneRead {
            texture: self.texture.upgrade()?, metadata: self.metadata.live()?, source: self.source.live()?, stencil: self.stencil,
        })
    }
}

fn earlier_depth_producer(consumer: DirectQueueSource, producer: DirectQueueSource, access: DepthAccess) -> bool {
    let DirectQueueSource::GuestDirect(owner) = producer else { return false };
    // Both sides use this same physical Direct FIFO. The resource ledger
    // already checks the native queue, live backing and overlapping writes.
    // Only a logical plane SRV can cross guest queue identity here.
    consumer == DirectQueueSource::GuestDirect(owner)
        || access == DepthAccess::NativeSrv && matches!(consumer, DirectQueueSource::GuestCompute(_))
}

#[cfg(test)]
#[test]
fn only_a_compute_fallback_plane_srv_can_cross_the_direct_guest_identity() {
    use DirectQueueSource::{GuestCompute, GuestDirect, Internal};
    use DepthAccess::{NativeSrv, PhysicalAttachment};
    assert!(earlier_depth_producer(GuestDirect(1), GuestDirect(1), PhysicalAttachment));
    assert!(earlier_depth_producer(GuestCompute(2), GuestDirect(1), NativeSrv));
    assert!(!earlier_depth_producer(GuestCompute(2), GuestDirect(1), PhysicalAttachment));
    assert!(!earlier_depth_producer(GuestDirect(3), GuestDirect(1), NativeSrv));
    assert!(!earlier_depth_producer(Internal, GuestDirect(1), NativeSrv));
    assert!(!earlier_depth_producer(GuestCompute(2), Internal, NativeSrv));
}

#[cfg(test)]
#[test]
#[ignore = "requires native Direct D3D12 ordinary XMem"]
fn logical_depth_authority_does_not_certify_htile_or_survive_backing_changes() -> anyhow::Result<()> {
    use anyhow::Context;
    use crate::{object, resource};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R16_TYPELESS, DXGI_SAMPLE_DESC};
    use windows::core::Interface;

    let host = super::host().context("native Direct host")?;
    let tile = crate::pagebuf::TILE;
    let mut section = gpu_va::OrdinarySectionFixture::new(4);
    let alias = section.alias_address();
    let first = gpu_va::section_texture(section.address(0), 2 * tile).context("first depth backing")?;
    let same_pages = gpu_va::section_texture(alias, 2 * tile).context("aliased depth backing")?;
    let second = gpu_va::section_texture(section.address(2 * tile as usize), 2 * tile).context("second depth backing")?;
    let null = std::ptr::null();
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 32, Height: 16,
        DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R16_TYPELESS,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, ..Default::default()
    };
    let props = [1u32, 0, 0, 0, 0];
    let guid = ID3D12Resource::IID;
    let iid = object::guid(guid.data1, guid.data2, guid.data3, guid.data4);
    let mut guest = null;
    assert_eq!(resource::create_committed(null, props.as_ptr().cast(), 0, (&raw const desc).cast(),
        0x10, null.cast(), &iid, &mut guest), object::S_OK);
    let texture = resource::host_copy(guest).context("native D16")?;
    resource::resource_release(guest);

    let range = |target: &Arc<gpu_va::Region>, offset, bytes| gpu_va::GpuRead { target: target.clone(), offset, bytes };
    let metadata = range(&first, 0, tile);
    let source = range(&first, tile, tile);
    let logical = DepthAccess::NativeSrv;
    let physical = DepthAccess::PhysicalAttachment;
    let list = host.new_list()?;
    list.note_depth_producer(texture.clone(), metadata.clone(), [Some(source.clone()), None], HtileEvidence::Unverified);
    assert!(list.has_depth_producer(&texture, &metadata, &source, false, logical));
    assert!(!list.has_depth_producer(&texture, &metadata, &source, false, physical));
    assert!(!list.require_submitted_depth(texture.clone(), metadata.clone(), source.clone(), false, physical));
    assert!(!list.has_depth_producer(&texture, &range(&same_pages, 0, tile), &range(&same_pages, tile, tile), false, logical));
    let mut authorities = DirectDepthAuthorities::default();
    let queue = DirectQueueSource::GuestDirect(1);
    let publish = |authorities: &mut DirectDepthAuthorities, list: &HostList, submission| {
        list.close();
        let plan = list.deferred().closed_native.clone().expect("depth authority recording");
        authorities.visit(list, Some(&plan), queue, submission);
    };
    publish(&mut authorities, &list, 1);
    let prior = &authorities.0[0];
    assert_eq!(prior.htile, HtileEvidence::Unverified);
    assert!(prior.live().is_some());

    let reader = host.new_list()?;
    assert!(reader.require_submitted_depth(texture.clone(), metadata.clone(), source.clone(), false, logical));
    let independent_head = host.new_list()?;
    independent_head.defer_native_read(range(&second, 0, tile));
    publish(&mut authorities, &independent_head, 2);
    publish(&mut authorities, &reader, 2);
    {
        let reader = reader.deferred();
        let request = &reader.closed_native.as_ref().expect("sealed depth reader").external_depth_reads[0];
        let producer = &authorities.0[0];
        assert!(!request.completed_producer(producer, queue, &host.queue, 0));
        assert!(request.completed_producer(producer, queue, &host.queue, 1));
        assert!(!request.completed_producer(producer, DirectQueueSource::GuestDirect(2), &host.queue, 1));
    }
    assert!(independent_head.can_share_selector_fence(&reader));
    assert!(!list.can_share_selector_fence(&reader), "a depth dependency is not an independent pair");
    assert!(list.compile_depth_edge(&reader).is_ok());
    let physical_reader = host.new_list()?;
    assert!(physical_reader.require_submitted_depth(texture.clone(), metadata.clone(), source.clone(), false, physical));
    physical_reader.close();
    assert!(list.compile_depth_edge(&physical_reader).is_err());

    let replacement = host.new_list()?;
    let new_metadata = range(&second, 0, tile);
    let new_samples = range(&second, tile, tile);
    replacement.note_depth_producer(texture.clone(), new_metadata.clone(), [Some(new_samples.clone()), None], HtileEvidence::Verified);
    assert!(replacement.has_depth_producer(&texture, &new_metadata, &new_samples, false, physical));
    assert!(!replacement.require_submitted_depth(texture.clone(), metadata.clone(), source.clone(), false, logical));
    publish(&mut authorities, &replacement, 3);
    assert!(replacement.compile_depth_edge(&reader).is_err());
    assert_eq!(authorities.0.len(), 1);
    let verified = &authorities.0[0];
    assert!(verified.live().expect("live replacement").source.same_range(&new_samples));
    assert!(verified.htile.supports(physical));
    section.write(2 * tile as usize, &[0x35; 4]);
    assert!(verified.live().is_none());

    let replay = host.new_list()?;
    replay.note_depth_producer(texture.clone(), metadata.clone(), [Some(source.clone()), None], HtileEvidence::Unverified);
    replay.defer_native_write(gpu_va::GpuWrite { target: same_pages, offset: tile, bytes: 4, stores: None, htile: None });
    // The overlap is resolved under the physical lease at issue.
    publish(&mut authorities, &replay, 4);
    assert!(authorities.is_empty());

    // Two virtual tiles entirely inside the allocation. Recommit at the
    // same address must invalidate the old plan even with the same DSV.
    let mut allocation = vec![0u8; 3 * tile as usize];
    let at = (allocation.as_mut_ptr() as usize).next_multiple_of(tile as usize);
    let bytes = 2 * tile as usize;
    gpu_va::private_xmem_committed(at, bytes);
    let private = gpu_va::private_texture(at as u64, bytes as u64).context("private depth shadow")?;
    let shadow = private.private_shadow().context("missing private shadow")?;
    let private_metadata = range(&private, 0, tile);
    let private_samples = range(&private, tile, tile);
    let head = host.new_list()?;
    head.defer_native_write(gpu_va::GpuWrite { target: private.clone(), offset: tile, bytes: tile, stores: None, htile: None });
    head.note_depth_producer(texture.clone(), private_metadata.clone(), [Some(private_samples.clone()), None], HtileEvidence::Verified);
    head.close();
    let next = |refresh| -> anyhow::Result<HostList> {
        let next = host.new_list()?;
        if refresh { next.defer_refresh(shadow, at + tile as usize, 4); }
        assert!(next.require_submitted_depth(texture.clone(), private_metadata.clone(), private_samples.clone(), false, physical));
        next.close();
        Ok(next)
    };
    let direct = next(false)?;
    assert_eq!(head.compile_depth_edge(&direct), Ok(()));
    assert_eq!(head.compile_depth_edge(&next(true)?), Err("CPU read of published depth"));
    assert!(gpu_va::private_xmem_free_with(at, bytes, false, || true));
    gpu_va::private_xmem_committed(at, bytes);
    assert!(head.compile_depth_edge(&direct).is_err());
    assert!(gpu_va::private_xmem_free_with(at, bytes, false, || true));
    Ok(())
}

impl DirectDepthAuthorities {
    fn forget_native_plane(&mut self, texture: &Arc<resource::HostTexture>, stencil: bool) {
        let native = Arc::downgrade(texture);
        self.0.retain(|entry| entry.stencil != stencil || !entry.texture.ptr_eq(&native));
    }

    pub(super) fn begin(&mut self, queue: &ID3D12CommandQueue) {
        self.0.retain(|entry| {
            let live = entry.live();
            let ordered = live.as_ref().is_some_and(|read| gpu_va::texture_ordered_on(&read.texture, queue));
            let retain = matches!(entry.queue_source, DirectQueueSource::GuestDirect(_)) && ordered;
            tracing::trace!(source = ?entry.queue_source, submission = entry.submission, stencil = entry.stencil,
                backing_live = live.is_some(), ordered, retain, "checked earlier physical Depth/Stencil producer");
            retain
        });
    }

    /// Validate in issue order after the resource ledger has reserved the ranges.
    pub(super) fn visit(&mut self, list: &HostList, plan: Option<&NativeAccessPlan>, queue_source: DirectQueueSource, submission: u64) {
        let deferred = list.deferred();
        let range_written = |read: &DepthPlaneRead, steps: &[Step]| depth_plane_has_deferred_write(&read.metadata, &read.source, steps);
        let native_write = |read: &DepthPlaneRead, writes: &[gpu_va::GpuWrite]| {
            writes.iter().any(|write| {
                if same_htile_interval(write, &read.metadata) && write.htile.is_some_and(|tag| tag.preserves(read.stencil)) {
                    return false;
                }
                [&read.metadata, &read.source].into_iter().any(|range| {
                    let start = range.target.address() + range.offset;
                    let dst = write.target.address() + write.offset;
                    start < dst + write.bytes && dst < start + range.bytes || range.overlaps_section_write(write)
                })
            })
        };
        if let Some(plan) = plan {
            for request in &plan.external_depth_reads {
                let requested = &request.read;
                let producer = self.0.iter().find(|entry| (entry.submission == submission || entry.submission < submission
                    && earlier_depth_producer(queue_source, entry.queue_source, request.access))
                    && entry.htile.supports(request.access)
                    && entry.live().is_some_and(|known| request.matches(&known)));
                let overwritten = range_written(requested, &deferred.copies[..request.steps_before])
                    || native_write(requested, &plan.writes[..request.writes_before]);
                if producer.is_none() || overwritten
                {
                    #[cfg(feature = "diagnostics")]
                    {
                        let candidates = self.0.iter().filter(|entry| entry.live().is_some_and(|known| request.matches(&known)))
                            .map(|entry| (entry.queue_source, entry.submission, entry.htile)).collect::<Vec<_>>();
                        // SAFETY: the pending descriptor retains its native texture through submission.
                        let format = unsafe { requested.texture.texture.GetDesc() }.Format.0;
                        tracing::error!(target: "xorcist_gpu::htile_binding", ?queue_source, submission, format,
                            serial = requested.texture.serial, metadata = ?(requested.metadata.target.address(), requested.metadata.offset, requested.metadata.bytes),
                            samples = ?(requested.source.target.address(), requested.source.offset, requested.source.bytes),
                            access = ?request.access, ?candidates,
                            stack = %std::backtrace::Backtrace::force_capture(), "physical depth producer check failed");
                    }
                    let known = producer.is_some();
                    super::fail(format_args!(
                        "depth access has no valid ordered producer: address={:#x}, plane={}, access={:?}, submission={submission}, queue_source={queue_source:?}, list={:?}, preceding_producer={known}, preceding_write={overwritten}",
                        requested.metadata.target.address(), u32::from(requested.stencil), request.access, list.list,
                    ));
                }
                if request.access == DepthAccess::NativeSrv && matches!(queue_source, DirectQueueSource::GuestCompute(_)) {
                    tracing::debug!(target: "xorcist_gpu::htile_binding", ?queue_source, submission,
                        producer = producer.map(|entry| entry.submission), address = requested.metadata.target.address(),
                        plane = u32::from(requested.stencil), "retained an ordered depth/stencil SRV on the Direct fallback for Compute");
                }
                tracing::trace!(address = format_args!("{:#x}", requested.metadata.target.address()), ?queue_source,
                    producer = producer.map(|entry| entry.submission), submission, host_list = ?list.list,
                    access = ?request.access, "admitted depth from an ordered producer");
            }
        }
        self.0.retain(|entry| entry.live().is_some_and(|read| !range_written(&read, &deferred.copies) && plan.is_none_or(|plan| {
            !native_write(&read, &plan.writes)
                && !plan.physical_depth_releases.iter().any(|(target, _)| Arc::ptr_eq(target, &read.metadata.target))
        })));
        let Some(plan) = plan else { return };
        for producer in &plan.physical_depth_producers {
            for (index, plane) in producer.planes.iter().enumerate() {
                let Some(plane) = plane else { continue };
                let read = DepthPlaneRead { texture: producer.texture.clone(), metadata: producer.metadata.clone(),
                    source: plane.source.clone(), stencil: index == 1 };
                // Reusing a native plane for a new producer retires its old
                // association even if later writes invalidate the new one.
                self.forget_native_plane(&read.texture, read.stencil);
                if !range_written(&read, &deferred.copies[plane.steps_end..])
                    && !native_write(&read, &plan.writes[plane.writes_end..])
                    && let (Some(metadata), Some(source)) = (WeakDepthRange::new(&read.metadata), WeakDepthRange::new(&read.source))
                {
                    self.0.push(DepthAuthority {
                        texture: Arc::downgrade(&read.texture), metadata, source, stencil: read.stencil, htile: plane.htile, queue_source, submission,
                    });
                    tracing::trace!(?queue_source, submission, stencil = read.stencil, address = read.metadata.target.address(),
                        host_list = ?list.list, htile = ?plane.htile, section = read.metadata.target.is_section_texture(),
                        "registered ordered depth/stencil producer");
                }
            }
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

#[cfg(feature = "diagnostics")]
impl super::Host {
    /// Observe the existing authority at a refused barrier. This is an
    /// observation of submitted Windows work, including any stale entries.
    pub(crate) fn report_depth_authorities(&self, address: u64, backing: Option<&gpu_va::GpuRead>, texture: Option<&Arc<resource::HostTexture>>) {
        let Ok(authorities) = self.depth_authorities.try_lock() else {
            tracing::debug!(target: "xorcist_gpu::htile_binding", address, "depth authority is busy at refused transition");
            return;
        };
        let mut producers = 0;
        for entry in &authorities.0 {
            let same_texture = texture.is_some_and(|texture| std::ptr::eq(entry.texture.as_ptr(), Arc::as_ptr(texture)));
            let target = entry.metadata.target.upgrade();
            let same_backing = backing.zip(target.as_ref()).is_some_and(|(read, target)| Arc::ptr_eq(&read.target, target));
            let metadata_address = target.and_then(|target| target.address().checked_add(entry.metadata.offset));
            let in_placement = metadata_address.is_some_and(|metadata| {
                metadata == address || backing.is_some_and(|read| metadata >= address && metadata - address < read.bytes)
            });
            if same_texture || same_backing || in_placement {
                producers += 1;
                let live = entry.live().is_some();
                tracing::info!(target: "xorcist_gpu::htile_binding", address, ?metadata_address, same_texture, same_backing, live,
                    plane = u32::from(entry.stencil), htile = ?entry.htile, source = ?entry.queue_source,
                    submission = entry.submission, "submitted depth authority at refused transition");
            }
        }
        tracing::info!(target: "xorcist_gpu::htile_binding", address,
            texture = texture.map(|entry| entry.serial), producers, "depth authority census at refused transition");
    }
}

fn same_htile_interval(write: &gpu_va::GpuWrite, range: &gpu_va::GpuRead) -> bool {
    Arc::ptr_eq(&write.target, &range.target) && write.offset == range.offset && write.bytes == range.bytes
}

/// Ordinary Draw attachments, byte-UAV peers and sparse textures are
/// views of the same XMem mappings. A complete private allocation proves
/// isolation from section pages, including across protection splits.
/// The exact generation vector remains part of the closed recording.
fn attachment_backing(
    address: usize, bytes: usize, physical: &[crate::inplace::ShaderSectionRun],
) -> Option<(u64, Box<[gpu_va::PrivateBacking]>, bool)> {
    let end = address.checked_add(bytes)?;
    let (generation, backings) = gpu_va::private_xmem_snapshot(address as u64, bytes as u64);
    let private = physical.is_empty() && gpu_va::private_backing_covers(address as u64, end as u64, &backings);
    if physical.is_empty() && !private && !crate::inplace::unaliased_shader_gap(address, bytes) {
        return None;
    }
    Some((generation, backings, private))
}

impl SectionRootRead {
    /// False means the caller must release Direct admission and retry
    /// after the mapping transaction. A stable invalid backing still fails.
    pub(super) fn validate(&self) -> bool {
        if let Some(backings) = &self.legacy_attachment
            && (gpu_va::mapped_domain_overlaps(self.address as u64, (self.address + self.bytes) as u64)
                || gpu_va::private_xmem_matches(self.address as u64, self.bytes as u64, backings).is_none()
                || self.physical.as_ref().is_some_and(Vec::is_empty)
                    && !self.ledger_private
                    && !crate::inplace::unaliased_shader_gap(self.address, self.bytes))
        {
            super::fail(format_args!("mapped draw attachment changed backing at {:#x}+{:#x}", self.address, self.bytes));
        }
        let reading = crate::watch::title_memory_reading_of_now(self.address, self.bytes);
        let mapping = crate::watch::changes();
        let current = if reading.is_some() {
            crate::inplace::shader_section_runs(self.address, self.bytes)
                .filter(|runs| validate_shader_section_gaps(self.address, self.bytes, runs))
        } else {
            let Ok(current) = shader_sections_for_check(self.address, self.bytes) else { return false };
            current
        };
        let stable = || reading.is_some() || mapping.is_multiple_of(2) && mapping == crate::watch::changes();
        if self.physical.is_none() || current != self.physical {
            // An owned buffer Shadow refreshes at issue. Streaming can
            // unmap parts of its source after recording. A pure removal
            // cannot add an alias with the attachments already checked.
            if self.deferred_copy
                && (reading.is_some() || mapping.is_multiple_of(2))
                && let Some(current) = &current
                && let Some(recorded) = &self.physical
                && !current.is_empty()
                && section_runs_only_unmapped(recorded, current, |offset, bytes|
                    crate::inplace::unmapped_shader_gap(self.address + offset, bytes))
                && stable()
            {
                tracing::trace!(target: "xorcist_gpu::htile_binding", address = format_args!("{:#x}", self.address),
                    bytes = self.bytes, "revalidated removed section spans of an owned shader buffer");
                return true;
            }
            // A copy made at issue reads the memory as it is then, so what the proof is for is that
            // the pages shown there now still share nothing with an attachment, whichever pages
            // the title has shown there since (streaming remaps a part of a root view's wide
            // window between recording and issue).
            if self.deferred_copy
                && stable()
                && let Some(current) = &current
                && !self.ordinary_aliases.is_empty()
                && disjoint_shader_sections(current, self.ordinary_aliases.iter())
                && stable()
            {
                tracing::trace!(target: "xorcist_gpu::htile_binding", address = format_args!("{:#x}", self.address),
                    bytes = self.bytes, "revalidated the pages of an owned shader buffer against the attachments before issue");
                return true;
            }
            // Ordinary D3D12 textures bind their own storage and populate it
            // at issue. A streaming allocation can commit an unused part of
            // the guest reservation after recording. Keep every observed run
            // and prove the newly mapped bytes disjoint at this submission.
            if !self.ordinary_aliases.is_empty()
                && let Some(current) = &current
                && let Some(recorded) = &self.physical
                && preserves_section_runs(recorded, current)
                && disjoint_shader_sections(current, self.ordinary_aliases.iter())
            {
                tracing::trace!(target: "xorcist_gpu::htile_binding", address = format_args!("{:#x}", self.address),
                    bytes = self.bytes, "revalidated new ordinary texture section spans before issue");
                return true;
            }
            if self.deferred_copy && !stable() {
                return false;
            }
            super::fail(format_args!(
                "mapped stencil shader read changed its section backing at {:#x}+{:#x}: ordinary aliases={}, recorded={:?} current={:?}, epoch={}, views={}, uncovered={}",
                self.address, self.bytes, self.ordinary_aliases.len(), self.physical, current,
                crate::watch::changes(), crate::inplace::cover_layout(self.address, self.bytes),
                crate::inplace::shader_gap_layout(self.address, self.bytes),
            ));
        }
        true
    }

    pub(super) fn wait_for_mapping(&self) {
        if !crate::watch::wait_for_mapping_range(self.address, self.bytes) {
            super::fail(format_args!("could not recheck shader backing at {:#x}+{:#x} during an XMem mapping transaction",
                self.address, self.bytes));
        }
    }

    fn retain_ordinary_aliases<'a>(&mut self, attachments: impl Iterator<Item = &'a gpu_va::GpuRead>) {
        // A read copied at issue keeps them whatever it shows now: pages may be shown there later.
        if self.physical.as_ref().is_some_and(Vec::is_empty) && !self.deferred_copy {
            return;
        }
        for attachment in attachments {
            if !self.ordinary_aliases.iter().any(|known| Arc::ptr_eq(&known.target, &attachment.target)
                && known.offset == attachment.offset && known.bytes == attachment.bytes)
            {
                self.ordinary_aliases.push(attachment.clone());
            }
        }
    }
}

fn preserves_section_runs(
    recorded: &[crate::inplace::ShaderSectionRun], current: &[crate::inplace::ShaderSectionRun],
) -> bool {
    let mut remaining = current;
    for &(start, section, offset, bytes) in recorded {
        while let Some(&(base, _, _, size)) = remaining.first() {
            if base + size > start { break }
            remaining = &remaining[1..];
        }
        let Some(&(base, identity, physical, size)) = remaining.first() else { return false };
        if section != identity || start < base || start + bytes > base + size
            || physical + (start - base) as u64 != offset
        {
            return false;
        }
    }
    true
}

fn section_runs_only_unmapped(
    recorded: &[crate::inplace::ShaderSectionRun], current: &[crate::inplace::ShaderSectionRun],
    unmapped: impl Fn(usize, usize) -> bool,
) -> bool {
    if !preserves_section_runs(current, recorded) { return false }
    recorded.iter().all(|&(start, _, _, bytes)| {
        let end = start + bytes;
        let mut cursor = start;
        for &(next, _, _, len) in current.iter().filter(|&&(at, _, _, _)| (start..end).contains(&at)) {
            if next > cursor && !unmapped(cursor, next - cursor) { return false }
            cursor = next + len;
        }
        cursor == end || unmapped(cursor, end - cursor)
    })
}

#[test]
fn fully_registered_shader_range_uses_only_the_registry_snapshot() {
    let fixture = gpu_va::OrdinarySectionFixture::new(1);
    let address = fixture.address(0) as usize;
    let expected = crate::inplace::shader_section_runs(address, 304).unwrap();
    assert_eq!(expected.len(), 1);
    let changing = crate::watch::title_memory_remapping();
    // Nothing changes this view. Reading the registry alone is sufficient
    // even while an unrelated change holds the global mapping lock.
    assert_eq!(checked_shader_sections(address, 304), Some(expected));
    drop(changing);
}

#[test]
fn mixed_shader_ranges_distinguish_mapping_busy_from_unknown_backing() -> anyhow::Result<()> {
    let fixture = gpu_va::OrdinarySectionFixture::new(4);
    fixture.with_scattered_alias(|alias| {
        let tile = crate::pagebuf::TILE as usize;
        let address = alias as usize;
        let changing = crate::watch::title_memory_remapping();
        // The first Win32 view is still present while the guest registry
        // has removed it. The second view remains registered.
        crate::inplace::views_gone(address, tile);
        assert!(shader_sections_for_check(address, 2 * tile).is_err());
        drop(changing);
        let _stable = crate::watch::title_memory_reading_of(address, 2 * tile);
        assert_eq!(shader_sections_for_check(address, 2 * tile), Ok(None));
        Ok(())
    })
}

#[test]
fn deferred_section_read_only_accepts_removed_unmapped_bytes() {
    let fixture = gpu_va::OrdinarySectionFixture::new(1);
    let runs = crate::inplace::shader_section_runs(fixture.address(0) as usize, 0x10000).unwrap();
    let section = runs[0].1;
    let recorded = [(0, section, 0x30000, 0x30000)];
    let current = [(0, section, 0x30000, 0x10000), (0x20000, section, 0x50000, 0x10000)];
    assert!(section_runs_only_unmapped(&recorded, &current, |at, len| (at, len) == (0x10000, 0x10000)));
    assert!(!section_runs_only_unmapped(&recorded, &current, |_, _| false));
    let replaced = [current[0], (0x20000, section, 0x60000, 0x10000)];
    assert!(!section_runs_only_unmapped(&recorded, &replaced, |_, _| true));
}

fn checked_shader_sections(address: usize, bytes: usize) -> Option<Vec<crate::inplace::ShaderSectionRun>> {
    shader_sections_for_check(address, bytes).ok().flatten()
}

fn shader_sections_for_check(address: usize, bytes: usize) -> Result<Option<Vec<crate::inplace::ShaderSectionRun>>, ()> {
    for attempt in 0..3 {
        // A scatter map can install a view in what a mixed snapshot called a
        // hole. Read the XMem records and the OS gaps in one epoch. The
        // recording or submission caller must not block on the mapping lock.
        let reading = (attempt > 0).then(|| crate::watch::title_memory_reading_of_now(address, bytes)).flatten();
        let mapping = crate::watch::changes();
        let runs = crate::inplace::shader_section_runs(address, bytes);
        if runs.as_ref().is_some_and(|runs| runs.is_empty() || runs.iter().map(|run| run.3).sum::<usize>() == bytes) {
            // This proof came entirely from one read of the XMem registry.
            // An unrelated remap cannot invalidate a fully registered span.
            return Ok(runs);
        }
        let checked = runs.filter(|runs| validate_shader_section_gaps(address, bytes, runs));
        if reading.is_some() || mapping.is_multiple_of(2) && mapping == crate::watch::changes() {
            return Ok(checked);
        }
        crate::watch::change_over();
    }
    Err(())
}

pub(crate) fn disjoint_shader_buffer_sections(read: u64, write: u64, bytes: u64) -> bool {
    let runs = |at, len| checked_shader_sections(usize::try_from(at).ok()?, usize::try_from(len).ok()?);
    let Some(write) = runs(write, bytes) else { return false };
    if gpu_va::is_mapped_domain(read) { return true }
    let Some(read) = runs(read, 4) else { return false };
    !read.iter().any(|&(_, source, start, size)| write.iter().any(|&(_, target, offset, len)|
        source == target && start < offset.saturating_add(len as u64) && offset < start.saturating_add(size as u64)))
}

fn validate_shader_section_gaps(address: usize, bytes: usize, runs: &[crate::inplace::ShaderSectionRun]) -> bool {
    if !runs.is_empty() {
        let mut end = 0;
        for &(start, _, _, len) in runs {
            if start != end && !crate::inplace::unaliased_shader_gap(address + end, start - end) { return false }
            end = start + len;
        }
        if end != bytes && !crate::inplace::unaliased_shader_gap(address + end, bytes - end) { return false }
    }
    true
}

fn disjoint_shader_sections<'a>(
    runs: &[crate::inplace::ShaderSectionRun], mut attachments: impl Iterator<Item = &'a gpu_va::GpuRead>,
) -> bool {
    if runs.is_empty() { return true }
    let sections = runs.iter().map(|&(_, section, offset, bytes)| (section, offset, bytes)).collect::<Vec<_>>();
    attachments.all(|attachment| attachment.target.disjoint_section(&sections))
}

pub(super) fn direct_texture_uses(runs: &[&HostList], plans: &[(&HostList, Arc<NativeAccessPlan>)]) -> Vec<Arc<resource::HostTexture>> {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    let mut textures = Vec::new();
    for list in runs {
        let states = list.states.lock().unwrap_or_else(|e| e.into_inner());
        textures.extend(states.values().filter_map(|(_, _, texture)| {
            let ordered = texture.flags() & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 as u32 != 0
                || texture.aliased_rt.is_some();
            ordered.then(|| texture.clone())
        }));
    }
    // Include physical depth and GPU-produced colour views explicitly.
    // Their queue dependencies also apply when no state transition was needed.
    for (_, plan) in plans {
        textures.extend(plan.physical_depth_producers.iter().map(|producer| producer.texture.clone()));
        textures.extend(plan.external_depth_reads.iter().map(|request| request.read.texture.clone()));
        textures.extend(plan.ordered_textures.iter().cloned());
    }
    textures.sort_unstable_by_key(|texture| texture.serial);
    textures.dedup_by_key(|texture| texture.serial);
    textures
}

#[derive(Default)]
pub(crate) struct NativeAccessPlan {
    pub(crate) writes: Vec<gpu_va::GpuWrite>,
    pub(crate) reads: Vec<gpu_va::GpuRead>,
    pub(crate) ordering: Vec<gpu_va::GpuRead>,
    pub(crate) descriptors: Vec<descriptor::TableRecord>,
    pub(crate) detiles: Vec<gpu_va::DetileUse>,
    /// Contiguous portions of `detiles` closed after each command with
    /// late texture bindings. Each scope is checked independently.
    pub(crate) late_texture_dispatches: Vec<Range<usize>>,
    pub(crate) depth_reads: Vec<Arc<resource::HostTexture>>,
    pub(crate) depth_writes: Vec<gpu_va::DepthWrite>,
    pub(crate) acceleration_reads: Vec<Arc<hwrt::HostAs>>,
    pub(crate) acceleration_writes: Vec<Arc<hwrt::HostAs>>,
    pub(crate) graphics_aliases: Vec<Vec<gpu_va::TextureAccess>>,
    pub(super) stencil_roots: Vec<SectionRootRead>,
    // Recording-only index. An unusual remap can give one address range
    // several physical proofs, which remain in their original order.
    stencil_root_index: HashMap<(usize, usize), (usize, Vec<usize>)>,
    /// The last verified proof for each sparse range in this recording.
    sparse_roots: std::collections::BTreeMap<(usize, usize), SparseRoot>,
    /// Signature and GPU address of the last immutable sparse table.
    sparse_table: Option<(usize, Vec<[u32; 3]>, u64)>,
    ordered_textures: Vec<Arc<resource::HostTexture>>,
    byte_atomic_scratch: Vec<crate::byte_texture::Scratch>,
    pub(super) physical_depth_producers: Vec<DepthProducer>,
    external_depth_reads: Vec<DepthRequest>,
    physical_depth_releases: Vec<(Arc<gpu_va::Region>, usize)>,
    stencil_clear_steps: Vec<(usize, usize)>,
    pub(super) stencil_attachment: Option<gpu_va::GpuRead>,
    pub(super) colour_attachments: Vec<gpu_va::GpuRead>,
    pub(super) conditional_prefix: Option<Arc<crate::conditional_depth::Snapshot>>,
    pub(super) conditional_suffix: Option<Arc<crate::conditional_depth::Snapshot>>,
    pub(super) bindless_snapshot: Option<Arc<crate::bindless_snapshot::Snapshot>>,
    pub(super) helper_partitions: Vec<Arc<crate::bindless_snapshot::Snapshot>>,
    pub(super) private_selector_tail: bool,
    mesh_refusal: Option<String>,
    pub(super) mesh_selector_sources: Vec<crate::bindless_snapshot::Source>,
    pub(super) mesh_selector_proof: Option<crate::bindless_snapshot::ProofRounds>,
    pub(super) draw_bindings: Option<DrawBindings>,
    repeat_blas: Option<Mutex<hwrt::RepeatBlas>>,
    blas_scratch: Option<(u64, u64)>,
}

#[derive(Default)]
pub(super) struct DrawBindings {
    accesses: Vec<gpu_va::TextureAccess>,
    section_roots: Vec<usize>,
    seen_section_roots: HashSet<usize>,
}

impl NativeAccessPlan {
    fn note_draw_section_root(&mut self, index: usize) {
        if let Some(draw) = &mut self.draw_bindings
            && draw.seen_section_roots.insert(index)
        {
            draw.section_roots.push(index);
        }
    }

    fn find_stencil_root(&self, address: usize, bytes: usize, matches: impl Fn(&SectionRootRead) -> bool) -> Option<usize> {
        let (first, rest) = self.stencil_root_index.get(&(address, bytes))?;
        std::iter::once(*first).chain(rest.iter().copied()).find(|&index| matches(&self.stencil_roots[index]))
    }

    fn retain_stencil_root(&mut self, root: SectionRootRead) -> usize {
        let index = self.stencil_roots.len();
        self.stencil_root_index.entry((root.address, root.bytes))
            .and_modify(|(_, rest)| rest.push(index)).or_insert_with(|| (index, Vec::new()));
        self.stencil_roots.push(root);
        index
    }

    pub(super) fn end_sparse_preparation(&mut self) {
        self.sparse_roots.clear();
        self.sparse_table = None;
        self.stencil_root_index = HashMap::new();
    }

    pub(super) fn clear_stencil_tracking(&mut self) {
        self.stencil_roots.clear();
        self.end_sparse_preparation();
        self.ordered_textures.clear();
        self.byte_atomic_scratch.clear();
        self.physical_depth_producers.clear();
        self.external_depth_reads.clear();
        self.physical_depth_releases.clear();
        self.stencil_clear_steps.clear();
        self.stencil_attachment = None;
        self.colour_attachments.clear();
    }

    pub(super) fn is_empty(&self) -> bool {
        self.writes.is_empty() && self.reads.is_empty() && self.ordering.is_empty() && self.descriptors.is_empty()
            && self.detiles.is_empty() && self.late_texture_dispatches.is_empty() && self.depth_reads.is_empty() && self.depth_writes.is_empty()
            && self.acceleration_reads.is_empty() && self.acceleration_writes.is_empty()
            && self.graphics_aliases.is_empty() && self.stencil_roots.is_empty() && self.ordered_textures.is_empty()
            && self.physical_depth_producers.is_empty() && self.external_depth_reads.is_empty() && self.physical_depth_releases.is_empty()
            && self.conditional_prefix.is_none() && self.conditional_suffix.is_none()
            && self.bindless_snapshot.is_none()
            && self.mesh_selector_sources.is_empty()
            && self.mesh_selector_proof.is_none()
            && self.repeat_blas.is_none()
    }

    /// Called after registering pending writes of earlier lists. Writes of
    /// later lists follow this build and will affect the next observation.
    pub(super) fn reuse_blas(&self, list: &HostList, submission: u64) -> bool {
        let Some(repeat) = &self.repeat_blas else { return false };
        let mut repeat = repeat.lock().unwrap_or_else(|e| e.into_inner());
        let isolated = list.title_calls() == 1
            && self.writes.is_empty() && self.ordering.is_empty()
            && self.descriptors.is_empty() && self.detiles.is_empty()
            && self.depth_reads.is_empty() && self.depth_writes.is_empty();
        #[cfg(feature = "diagnostics")]
        let isolated = isolated && !crate::replay::record::on() && !super::timing();
        let versions = if isolated { gpu_va::finished_pool_versions(&self.reads) } else { None };
        repeat.at_submit(versions, submission, FINISHED.load(Ordering::Acquire))
    }
}

impl HostList {
    pub(crate) fn allows_early_preparation(&self) -> bool {
        // Native resource plans own submit-time lifetimes and ordered GPU
        // work. These plans stay at their recording's immediate issue point.
        self.deferred().closed_native.is_none()
    }

    /// Reuse scratch between BLAS waves of this recording. Each wave ends
    /// with a UAV barrier and the allocating list retains the lease.
    pub(crate) fn blas_scratch(&self, bytes: u64, allocate: impl FnOnce() -> Option<u64>) -> Option<u64> {
        if let Some((capacity, gpu)) = self.deferred().recording_native.blas_scratch
            && capacity >= bytes
        {
            return Some(gpu);
        }
        let gpu = allocate()?;
        self.deferred().recording_native.blas_scratch = Some((bytes, gpu));
        Some(gpu)
    }

    pub(crate) fn set_bindless_snapshot(&self, snapshot: Arc<crate::bindless_snapshot::Snapshot>) {
        let address = Arc::as_ptr(&snapshot) as *mut u8;
        {
            let mut d = self.deferred();
            let plan = &mut d.recording_native;
            if let Some(first) = &plan.bindless_snapshot {
                assert!(first.is_helper() && snapshot.is_helper(), "multiple guest selector checkpoints");
                plan.helper_partitions.push(snapshot);
            } else {
                plan.bindless_snapshot = Some(snapshot);
            }
        }
        self.defer_write(address, crate::queue::Written::BindlessSnapshot, 0);
    }

    pub(crate) fn bindless_recording(&self) -> Option<Arc<crate::bindless_snapshot::Snapshot>> {
        self.deferred().recording_native.bindless_snapshot.clone()
    }

    pub(crate) fn bindless_prefix(&self) -> Option<Arc<crate::bindless_snapshot::Snapshot>> {
        self.deferred().closed_native.as_ref()?.bindless_snapshot.clone()
    }

    pub(crate) fn mark_private_selector_tail(&self) {
        self.deferred().recording_native.private_selector_tail = true;
    }

    pub(crate) fn private_selector_refusal(&self) -> Option<&'static str> {
        let deferred = self.deferred();
        let Some(plan) = &deferred.closed_native else { return Some("unsealed recording") };
        // The list was opened for a selector checkpoint. There can be
        // neither original guest effects nor a second publication in it.
        // Native resource and descriptor preparation still runs at issue.
        if !plan.private_selector_tail || plan.bindless_snapshot.is_none() {
            return Some("not a private selector prefix");
        }
        // Mapped selector reads keep their ordinary reservation and producer
        // fences. The shared submission acquires them before both Executes.
        // The guarded head may not publish a producer they could depend on.
        if !plan.writes.is_empty() || !plan.depth_writes.is_empty() || !plan.physical_depth_producers.is_empty()
            || !plan.physical_depth_releases.is_empty() || !plan.acceleration_writes.is_empty() {
            return Some("native producer in prefix");
        }
        if !plan.ordering.is_empty() || !plan.graphics_aliases.is_empty() {
            return Some("explicit ordering or aliasing in prefix");
        }
        // An SRV detile reads the ordered guest backing and materialises
        // its host texture within the native Execute of this prefix. This
        // is eligible only while the plan has no guest-visible publisher.
        if plan.detiles.iter().any(|use_| use_.alias.as_ref().is_some_and(|alias| alias.writable)) {
            return Some("writable detile in prefix");
        }
        // A Direct depth SRV can depend on an already published producer.
        // DirectDepthAuthorities still validates it in Execute order after
        // the ledger has reserved its ranges. No producer in the paired
        // Draw can become visible early through the shared submission number.
        if !plan.depth_reads.is_empty() || plan.conditional_prefix.is_some() || plan.conditional_suffix.is_some() {
            return Some("conditional depth dependency in prefix");
        }
        if !plan.acceleration_reads.is_empty() {
            return Some("acceleration dependency in prefix");
        }
        if plan.descriptors.iter().any(|record| record.static_stamp().is_none()) {
            return Some("descriptor needs a native patch at issue");
        }
        if !deferred.backs.is_empty() || !deferred.back_wanted.is_empty() || !deferred.texture_backs.is_empty()
            || !deferred.placed_written.is_empty() || deferred.card_written_any {
            return Some("guest writeback in prefix");
        }
        // Texture staging is a CPU read of the declared guest span. Its
        // upload and detile preludes remain in the native Execute of this
        // prefix, with their ordinary resource state and queue dependencies.
        // Exact CBV copies also write only upload storage owned by the list.
        for step in &deferred.copies {
            match step {
                Step::Texture(..) | Step::Host(_, _, _, super::HostWork::TextureUploadAccounting)
                | Step::Fill(..) | Step::Refresh(..) | Step::ExactCopy(..) => {}
                Step::Host(..) => return Some("untagged CPU preparation in prefix"),
                Step::Copy(..) | Step::Placed(_) => return Some("CPU copy in prefix"),
                Step::Run(_) | Step::Plane(..) | Step::GpuWrite(..) => return Some("nonprivate CPU preparation in prefix"),
            }
        }
        if !matches!(deferred.writes.as_slice(), [(_, crate::queue::Written::BindlessSnapshot, _)]) {
            return Some("guest completion write in prefix");
        }
        None
    }

    /// The private phase can check that a physical attachment is available,
    /// but it cannot sample that texture. The real attachment read is
    /// repeated by the protected Draw at its original Execute boundary.
    pub(crate) fn packet_input(&self, mapped: bool) -> bool {
        if self.private_selector_refusal().is_some() { return false }
        let d = self.deferred();
        let Some(p) = &d.closed_native else { return false };
        if !p.detiles.is_empty() || !d.prelude_uploads.is_empty() { return false }
        if mapped {
            !p.external_depth_reads.is_empty() && p.external_depth_reads.iter()
                .all(|read| read.access == DepthAccess::PhysicalAttachment)
        } else {
            p.external_depth_reads.is_empty()
                && d.copies.iter().all(|s| matches!(s, Step::ExactCopy(..) | Step::Refresh(..) | Step::Fill(..)))
        }
    }

    pub(crate) fn packet_depth_input(&self, prefix: &HostList) -> bool {
        if self.compile_depth_edge(prefix).is_err() { return false }
        let Some(snapshot) = prefix.bindless_prefix() else { return false };
        let d = self.deferred();
        let Some(plan) = &d.closed_native else { return false };
        plan.writes.iter().all(|write| write.target.private_shadow().is_some_and(|shadow|
            snapshot.excludes_private_write(&shadow.buffer, write.target.address() + write.offset, write.bytes)))
    }

    pub(crate) fn can_share_selector_fence(&self, tail: &HostList) -> bool {
        {
            let deferred = self.deferred();
            let Some(plan) = &deferred.closed_native else { return false };
            // The look-ahead must not move any title memory refresh in
            // front of a CPU-visible writeback from the guarded command.
            if !plan.writes.is_empty() || !plan.depth_writes.is_empty() || !plan.acceleration_writes.is_empty()
                || !plan.physical_depth_producers.is_empty() || !plan.physical_depth_releases.is_empty()
                || opaque_cpu_effects(&deferred)
                || !deferred.texture_backs.is_empty()
                || deferred.copies.iter().any(|step| matches!(step, Step::GpuWrite(..)))
            {
                return false;
            }
        }
        super::can_prepare_together(std::iter::once(self), &[tail], true)
    }

    /// Two ordered Executes may share retirement when the only native
    /// producer is the depth plane explicitly imported by the private
    /// prefix. Do not lift any CPU publication or ordinary XMem store.
    /// This runs on sealed plans. DirectDepthAuthorities::visit repeats
    /// the generation and overwrite checks in physical execution order.
    pub(crate) fn compile_depth_edge(&self, tail: &HostList) -> Result<(), &'static str> {
        self.compile_depth_access(tail, false)
    }

    /// The successor may publish its own ordered depth store. No CPU
    /// preparation may consume the previous store before the common fence.
    pub(crate) fn compile_packet_successor(&self, tail: &HostList) -> Result<(), &'static str> {
        if self.can_share_selector_fence(tail) { return Ok(()) }
        self.compile_depth_access(tail, true)
    }

    fn compile_depth_access(&self, tail: &HostList, protected: bool) -> Result<(), &'static str> {
        let head = self.deferred();
        let a = head.closed_native.as_ref().ok_or("open producer")?;
        if opaque_cpu_effects(&head) || !head.texture_backs.is_empty() { return Err("CPU publication"); }
        if !a.acceleration_writes.is_empty() || !a.physical_depth_releases.is_empty()
            || a.conditional_prefix.is_some() || a.conditional_suffix.is_some()
        {
            return Err("AS, depth release or conditional");
        }
        let next = tail.deferred();
        if !next.prelude_uploads.is_empty() { return Err("late uploads"); }
        let b = next.closed_native.as_ref().ok_or("open consumer")?;
        if b.external_depth_reads.is_empty() || a.physical_depth_producers.is_empty() {
            return Err("no retained plane");
        }
        if !b.depth_reads.is_empty() { return Err("additional depth read"); }
        for request in &b.external_depth_reads {
            let read = &request.read;
            let plane = a.physical_depth_producers.iter().find(|p| Arc::ptr_eq(&p.texture, &read.texture)
                && p.metadata.same_range(&read.metadata))
                .and_then(|p| p.planes[usize::from(read.stencil)].as_ref())
                .filter(|p| p.source.same_range(&read.source) && p.htile.supports(request.access))
                .ok_or("different backing, plane or HTile proof")?;
            if depth_plane_has_deferred_write(&read.metadata, &read.source, &head.copies[plane.steps_end..])
                || depth_plane_has_deferred_write(&read.metadata, &read.source, &next.copies[..request.steps_before])
                || plane.writes_end != a.writes.len()
            {
                return Err("intervening depth overwrite");
            }
        }
        if a.depth_writes.iter().any(|write| !b.external_depth_reads.iter()
            .any(|request| Arc::ptr_eq(&write.depth, &request.read.texture))) {
            return Err("unrelated depth write");
        }
        // A PrivateShadow has exactly one private XMem allocation. Its
        // publication is a handback after the fence. The resource ledger
        // revalidates that backing at submit; an overlapping CPU refresh
        // cannot be hoisted across the publication. Mapped tiles and
        // section aliases do not have this single-address property.
        for write in &a.writes {
            let shadow = write.target.private_shadow().ok_or("mapped write")?;
            if !shadow.current_private_backing() || !b.external_depth_reads.iter().any(|request|
                same_htile_interval(write, &request.read.metadata) || same_htile_interval(write, &request.read.source))
            {
                return Err("unrelated private write");
            }
            let start = write.target.address() + write.offset;
            let end = start + write.bytes;
            let overlaps = |at: u64, bytes: u64| at < end && start < at.saturating_add(bytes);
            if b.detiles.iter().flat_map(|detile| &detile.sources)
                .any(|r| overlaps(r.target.address() + r.offset, r.bytes)) {
                return Err("detile of published depth");
            }
            if protected && b.mesh_selector_sources.iter().any(|s| !s.excludes_private_write(&shadow.buffer, start, write.bytes)) {
                return Err("dynamic selector reads preceding depth");
            }
            // defer_native_access also requests Refresh for writes. An
            // identical refresh of this very same Shadow is an input to
            // both Executes. Batch flushes it before the native write
            // declaration. Both requests stay in the normal preparation
            // stream; neither reads the producer back to another resource.
            let shared_input = head.copies.iter().take_while(|step| !matches!(step,
                Step::GpuWrite(dst, ..) if Arc::ptr_eq(dst, shadow))).any(|step| matches!(step,
                Step::Refresh(src, at, len) if Arc::ptr_eq(src, shadow) && *at as u64 == start && *len as u64 == write.bytes))
                && !head.copies.iter().any(|step| matches!(step, Step::Host(_, _, writes, _)
                    if writes.contains(&(Arc::as_ptr(shadow) as usize))));
            if next.copies.iter().any(|step| match step {
                Step::Refresh(src, at, len) => overlaps(*at as u64, *len as u64)
                    && !(shared_input && Arc::ptr_eq(src, shadow) && *at as u64 == start && *len as u64 == write.bytes),
                Step::Fill(_, at, len, _) | Step::ExactCopy(_, at, len, _) =>
                    overlaps(*at as u64, *len as u64),
                Step::Host(_, (from, to), ..) => overlaps(*from as u64, to.saturating_sub(*from) as u64),
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    overlaps(at as u64, len as u64)
                }
                Step::GpuWrite(dst, at, len, true) if protected => {
                    !b.writes.iter().any(|out| out.target.private_shadow().is_some_and(|backing|
                        Arc::ptr_eq(dst, backing) && out.relative_stores().any(|store|
                            out.target.address() + out.offset + store.start == *at as u64
                                && store.end - store.start == *len as u64)))
                }
                _ => true,
            }) {
                return Err("CPU read of published depth");
            }
        }
        for step in &head.copies {
            let Step::GpuWrite(shadow, at, bytes, native) = step else { continue };
            if !native || !a.writes.iter().any(|write| write.target.private_shadow().is_some_and(|backing|
                Arc::ptr_eq(shadow, backing) && write.relative_stores().any(|store|
                    write.target.address() + write.offset + store.start == *at as u64
                        && store.end - store.start == *bytes as u64)))
            {
                return Err("unclassified handback");
            }
        }
        drop(next);
        drop(head);
        super::can_prepare_together(std::iter::once(self), &[tail], true)
            .then_some(()).ok_or("overlapping refresh")
    }

    pub(crate) fn can_pipeline_selector_prefix(&self) -> bool {
        // A separate submission can see native producers and mapping
        // writebacks published at issue. Arbitrary BOP actions and host
        // callbacks still require the protected head to retire first.
        super::late() && !crate::asked_for!("XORCIST_FILL_TITLE") && !opaque_cpu_effects(&self.deferred())
    }

    pub(crate) fn selector_prefix_reads_declared_spans(&self) -> bool {
        // The opportunistic prelude-upload path gathers CPU spans after the
        // flight overlap check. Keep those uploads in the regular FIFO.
        self.deferred().prelude_uploads.is_empty()
    }

    pub(crate) fn selector_prefix_has_completed_depth(&self, source: DirectQueueSource) -> bool {
        let Some(plan) = self.deferred().closed_native.clone() else { return false };
        if plan.external_depth_reads.is_empty() { return true }
        let Some(host) = super::host() else { return false };
        let authorities = host.depth_authorities.lock().unwrap_or_else(|e| e.into_inner());
        let finished = FINISHED.load(Ordering::Acquire);
        // An early prefix may only borrow depth already published at a
        // completed fence. Issue still reserves the ranges and checks the
        // exact producer again with the ordinary Direct path.
        plan.external_depth_reads.iter().all(|request| authorities.0.iter().any(|authority|
            request.completed_producer(authority, source, &host.queue, finished)))
    }

    pub(crate) fn refuse_mesh(&self, reason: String) {
        self.deferred().recording_native.mesh_refusal = Some(reason);
    }

    pub(crate) fn take_mesh_refusal(&self) -> Option<String> {
        self.deferred().recording_native.mesh_refusal.take()
    }

    pub(crate) fn retain_mesh_proof(&self, proof: crate::bindless_snapshot::ProofRounds, sources: Vec<crate::bindless_snapshot::Source>) {
        let mut deferred = self.deferred();
        deferred.recording_native.mesh_selector_proof = Some(proof);
        deferred.recording_native.mesh_selector_sources = sources;
    }

    pub(crate) fn retain_selector_sources(&self, sources: Vec<crate::bindless_snapshot::Source>) {
        self.deferred().recording_native.mesh_selector_sources.extend(sources);
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn report_sparse_miss(&self, index: u32) {
        let plan = self.deferred().closed_native.clone();
        if let Some(plan) = plan {
            if let Some(proof) = &plan.mesh_selector_proof {
                proof.report_sparse_miss(index);
            }
            // The guest may publish another SRV after the recording selected
            // this generation. Report the retained record beside the live slot.
            for (handle, words, view) in plan.descriptors.iter()
                .filter_map(|record| record.recorded_view_at(index)).take(4)
            {
                tracing::warn!(index, handle = format_args!("{handle:#x}"), ?words, ?view,
                    "sparse texture record retained by the completed draw");
            }
        }
    }

    pub(crate) fn native_descriptor_count(&self) -> usize {
        self.deferred().recording_native.descriptors.len()
    }

    /// Once the last execution lease and the guest version are gone, the
    /// parked allocator can give up its descriptor leases.
    pub(crate) fn release_recorded_descriptors(&self, landed: bool) {
        let records = {
            let mut deferred = self.deferred();
            let plan = match deferred.closed_native.as_mut() {
                Some(plan) => Arc::get_mut(plan),
                None => Some(&mut deferred.recording_native),
            };
            plan.map(|plan| std::mem::take(&mut plan.descriptors))
        };
        if landed && let Some(records) = records {
            for record in records {
                record.release_landed_sparse();
            }
        }
    }

    pub(crate) fn mesh_descriptor_stamps(&self, first: usize) -> Vec<(u64, [u32; 3])> {
        self.deferred().recording_native.descriptors[first..].iter().filter_map(descriptor::TableRecord::static_stamp).collect()
    }
    pub(crate) fn disjoint_legacy_texture_peer(&self, (address, bytes): (u64, u64), (peer, size): (u64, u64)) -> bool {
        let (Some(end), Some(peer_end)) = (address.checked_add(bytes), peer.checked_add(size)) else { return false };
        if !(end <= peer || peer_end <= address) || bytes == 0 || size == 0 { return false }
        let runs = |at, len| checked_shader_sections(usize::try_from(at).ok()?, usize::try_from(len).ok()?);
        let Some(physical) = runs(address, bytes) else { return false };
        if gpu_va::mapped_domain_overlaps(peer, peer_end) {
            let Some((target, offset)) = gpu_va::resolve(peer, size) else { return false };
            let sections: Vec<_> = physical.iter().map(|&(_, section, offset, bytes)| (section, offset, bytes)).collect();
            return sections.is_empty() || target.disjoint_section_range(offset, size, &sections);
        }
        let Some(other) = runs(peer, size) else { return false };
        let disjoint = other.iter().all(|&(_, id, offset, len)| physical.iter().all(|&(_, section, at, size)|
            id != section || offset.saturating_add(len as u64) <= at || at.saturating_add(size as u64) <= offset));
        disjoint && self.check_legacy_draw_attachment(peer, size, std::iter::empty())
    }

    /// Ensure a widened texture cannot be observed through any of the
    /// simultaneous physical attachment, root, or mapped texture accesses.
    pub(crate) fn isolated_legacy_texture(&self, address: u64, bytes: u64) -> bool {
        let Some(end) = address.checked_add(bytes) else { return false };
        let (Ok(at), Ok(len)) = (usize::try_from(address), usize::try_from(bytes)) else { return false };
        let Some(physical) = checked_shader_sections(at, len) else {
            tracing::warn!(target: "xorcist_gpu::htile_binding", address = format_args!("{address:#x}"), bytes,
                "unclassified byte texture section mapping");
            return false;
        };
        let sections: Vec<_> = physical.iter().map(|&(_, section, offset, bytes)| (section, offset, bytes)).collect();
        let deferred = self.deferred();
        let plan = &deferred.recording_native;
        let disjoint = |other: u64, size: u64| other.checked_add(size).is_some_and(|stop| stop <= address || end <= other);
        let Some(draw) = &plan.draw_bindings else {
            tracing::warn!(target: "xorcist_gpu::htile_binding", address = format_args!("{address:#x}"), bytes,
                "byte texture outside mapped Draw binding scope");
            return false;
        };
        let disjoint_read = |kind, read: &gpu_va::GpuRead| {
            let peer = read.target.address() + read.offset;
            let distinct_va = disjoint(peer, read.bytes);
            let distinct_sections = sections.is_empty() || read.target.disjoint_section_range(read.offset, read.bytes, &sections);
            if !(distinct_va && distinct_sections) {
                tracing::warn!(target: "xorcist_gpu::htile_binding", address = format_args!("{address:#x}"), bytes,
                    kind, peer = format_args!("{peer:#x}"), peer_bytes = read.bytes, distinct_va, distinct_sections,
                    "byte texture conflicts with an ordered native read");
            }
            distinct_va && distinct_sections
        };
        // The Ledger retains reads and section proofs from the entire
        // recording for submission. Only bindings of this Draw may observe
        // the transient wide texture while its native UAV is in use.
        draw.accesses.iter().all(|access| disjoint_read("mapped Draw texture", &access.read))
            && plan.stencil_attachment.iter().all(|read| disjoint_read("stencil attachment", read))
            && plan.colour_attachments.iter().all(|read| disjoint_read("colour attachment", read))
            && draw.section_roots.iter().all(|&index| {
                let root = &plan.stencil_roots[index];
                if root.address == at && root.bytes == len && root.legacy_attachment.is_some() {
                    // The ordered admission of the original texture itself.
                    return true;
                }
                let distinct_va = disjoint(root.address as u64, root.bytes as u64);
                let distinct_sections = root.physical.as_ref().is_some_and(|runs| runs.iter().all(|&(_, id, offset, len)|
                        sections.iter().all(|&(other, first, size)| id != other
                            || offset.saturating_add(len as u64) <= first || first.saturating_add(size as u64) <= offset)));
                if !(distinct_va && distinct_sections) {
                    #[cfg(feature = "diagnostics")]
                    tracing::warn!(target: "xorcist_gpu::htile_binding", texture_runs = ?physical, peer_runs = ?root.physical,
                        peer_now = ?checked_shader_sections(root.address, root.bytes), peer_origin = %root.origin,
                        texture_private = ?gpu_va::private_xmem_snapshot(address, bytes).1,
                        peer_private = ?gpu_va::private_xmem_snapshot(root.address as u64, root.bytes as u64).1,
                        texture_views = %crate::inplace::cover_layout(at, len),
                        peer_views = %crate::inplace::cover_layout(root.address, root.bytes),
                        "byte texture conflict backing generations");
                    tracing::warn!(target: "xorcist_gpu::htile_binding", address = format_args!("{address:#x}"), bytes,
                        peer = format_args!("{:#x}", root.address), peer_bytes = root.bytes, distinct_va, distinct_sections,
                        texture = root.legacy_attachment.is_some(), deferred_copy = root.deferred_copy,
                        "byte texture conflicts with a retained legacy root");
                }
                distinct_va && distinct_sections
            })
    }

    /// An ordinary Draw resource can retain its backing when its bytes
    /// cannot alias any of the mapped attachments.
    #[track_caller]
    pub(crate) fn check_legacy_draw_attachment(
        &self, address: u64, bytes: u64, mapped: impl Iterator<Item = gpu_va::GpuRead>,
    ) -> bool {
        let Some(end) = address.checked_add(bytes) else { return false };
        let (Ok(address_usize), Ok(bytes_usize)) = (usize::try_from(address), usize::try_from(bytes)) else { return false };
        if bytes == 0 || gpu_va::mapped_domain_overlaps(address, end) {
            return false;
        }
        let Some(physical) = checked_shader_sections(address_usize, bytes_usize) else { return false };
        let Some((_, backings, ledger_private)) = attachment_backing(address_usize, bytes_usize, &physical) else {
            return false;
        };
        let sections: Vec<_> = physical.iter().map(|&(_, section, offset, bytes)| (section, offset, bytes)).collect();
        let attachments: Vec<_> = mapped.collect();
        if !attachments.iter().all(|attachment| {
            let at = attachment.target.address() + attachment.offset;
            (end <= at || address >= at + attachment.bytes)
                && attachment.target.disjoint_section_range(attachment.offset, attachment.bytes, &sections)
        }) {
            return false;
        }
        let mut deferred = self.deferred();
        let plan = &mut deferred.recording_native;
        let physical = Some(physical);
        let at = plan.find_stencil_root(address_usize, bytes_usize, |entry|
            entry.physical == physical && entry.legacy_attachment.as_deref() == Some(backings.as_ref()))
            .unwrap_or_else(|| plan.retain_stencil_root(SectionRootRead { address: address_usize, bytes: bytes_usize, physical,
                    legacy_attachment: Some(backings), ledger_private, ordinary_aliases: Vec::new(), deferred_copy: false,
                    #[cfg(feature = "diagnostics")]
                    origin: std::panic::Location::caller() }));
        if !crate::list::thin::on() {
            plan.stencil_roots[at].retain_ordinary_aliases(attachments.iter());
        }
        plan.note_draw_section_root(at);
        true
    }

    pub(crate) fn check_stencil_uav_placement(&self, address: u64, bytes: u64) -> bool {
        let attachments = {
            let deferred = self.deferred();
            let plan = &deferred.recording_native;
            let Some(depth) = &plan.stencil_attachment else { return false };
            std::iter::once(depth).chain(&plan.colour_attachments).cloned().collect::<Vec<_>>()
        };
        self.check_legacy_draw_attachment(address, bytes, attachments.into_iter())
    }

    pub(crate) fn retain_ordered_texture(&self, texture: Arc<resource::HostTexture>) {
        let mut deferred = self.deferred();
        let textures = &mut deferred.recording_native.ordered_textures;
        if !textures.iter().any(|other| other.serial == texture.serial) {
            textures.push(texture);
        }
    }

    pub(crate) fn take_byte_atomic_scratch(&self, extent: [u64; 2]) -> Option<Arc<resource::HostTexture>> {
        let mut deferred = self.deferred();
        let scratch = &mut deferred.recording_native.byte_atomic_scratch;
        let index = scratch.iter().position(|(size, _)| *size == extent)?;
        Some(scratch.swap_remove(index).1)
    }

    /// Only after recording writeback. Another use in this recording orders
    /// its own widening against that read through the texture state tracker.
    pub(crate) fn recycle_byte_atomic_scratch(&self, extent: [u64; 2], texture: Arc<resource::HostTexture>) {
        self.deferred().recording_native.byte_atomic_scratch.push((extent, texture));
    }

    /// Take one spare from the recording. The native access plan and
    /// descriptors still hold the texture if this list used it. The caller
    /// must keep the spare out of circulation until the list's fence.
    pub(crate) fn park_byte_atomic_scratch(&self) -> Option<crate::byte_texture::Scratch> {
        self.deferred().recording_native.byte_atomic_scratch.pop()
    }

    pub(super) fn end_byte_atomic_preparation(&self) {
        // The ordered texture and descriptors hold what execution names.
        // Availability for another widening ends with this recording.
        self.deferred().recording_native.byte_atomic_scratch.clear();
    }

    pub(crate) fn defer_exact_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.exact_copy(dst, src, len, None);
    }

    pub(crate) fn defer_selector_constant(&self, dst: *mut u8, src: *const u8, len: usize) -> Arc<crate::bindless_snapshot::ConstantBytes> {
        let saved = Arc::new(crate::bindless_snapshot::ConstantBytes::default());
        self.exact_copy(dst, src, len, Some(saved.clone()));
        saved
    }

    fn exact_copy(&self, dst: *mut u8, src: *const u8, len: usize, saved: Option<Arc<crate::bindless_snapshot::ConstantBytes>>) {
        let mut deferred = self.deferred();
        deferred.copies.push(super::Step::ExactCopy(dst as usize, src as usize, len, saved));
        deferred.title_written();
        self.changed_something();
    }

    pub(crate) fn conditional_depth_prefix(&self, snapshot: Arc<crate::conditional_depth::Snapshot>) {
        let address = Arc::as_ptr(&snapshot) as *mut u8;
        self.deferred().recording_native.conditional_prefix = Some(snapshot);
        self.has_conditional_depth.store(true, Ordering::Relaxed);
        self.defer_write(address, crate::queue::Written::ConditionalDepth, 0);
    }

    pub(crate) fn conditional_depth_suffix(&self, snapshot: Arc<crate::conditional_depth::Snapshot>) {
        self.deferred().recording_native.conditional_suffix = Some(snapshot);
        self.has_conditional_depth.store(true, Ordering::Relaxed);
    }

    pub(crate) fn conditional_depth_parts(&self) -> (
        Option<Arc<crate::conditional_depth::Snapshot>>, Option<Arc<crate::conditional_depth::Snapshot>>
    ) {
        if !self.has_conditional_depth.load(Ordering::Relaxed) {
            return (None, None);
        }
        let deferred = self.deferred();
        let plan = deferred.closed_native.as_deref().unwrap_or(&deferred.recording_native);
        (plan.conditional_prefix.clone(), plan.conditional_suffix.clone())
    }

    pub(crate) fn checks_stencil_root_reads(&self) -> bool {
        self.stencil_root_check.load(Ordering::Relaxed)
    }

    pub(crate) fn checks_bindless_attachment_reads(&self) -> bool {
        self.checks_stencil_root_reads()
            && self.deferred().recording_native.stencil_attachment.as_ref()
                .is_some_and(|attachment| attachment.target.private_shadow().is_some() || attachment.target.is_section_texture())
    }

    /// Validate the backing generation of a writable ordinary buffer and,
    /// during graphics binding, its physical disjointness from attachments.
    pub(crate) fn check_bindless_shadow_uav(&self, address: u64, bytes: u64) -> bool {
        let attachments = {
            let deferred = self.deferred();
            let plan = &deferred.recording_native;
            plan.stencil_attachment.iter().chain(&plan.colour_attachments).cloned().collect::<Vec<_>>()
        };
        self.check_legacy_draw_attachment(address, bytes, attachments.into_iter())
    }

    pub(crate) fn require_recorded_stencil_clear(&self, range: &gpu_va::GpuRead, plane: &gpu_va::GpuRead) -> Option<u8> {
        let deferred = self.deferred();
        let plan = &deferred.recording_native;
        let since_release = plan.physical_depth_releases.iter().find_map(|(target, end)|
            Arc::ptr_eq(target, &range.target).then_some(*end)).unwrap_or(0);
        let writes = &plan.writes[since_release..];
        let (index, clear) = writes.iter().enumerate().rev().find_map(|(index, write)| {
            (Arc::ptr_eq(&write.target, &range.target) && write.offset == range.offset
                && write.bytes == range.bytes && !write.htile.is_some_and(|tag| tag.preserves(true)))
                .then_some((index, write.htile))
        })?;
        let HtileWrite::Clear { stencil: Some(clear), .. } = clear? else { return None };
        let (_, steps) = plan.stencil_clear_steps.iter().find(|&&(write, _)| write == since_release + index)?;
        if depth_plane_has_deferred_write(range, plane, deferred.copies.get(*steps..)?) {
            return None;
        }
        // A later store may name the same HTile bytes through another VA.
        // Compare physical mappings at issue, when those VAs have resolved.
        let mut accesses = vec![gpu_va::TextureAccess::new(range.clone(), true, 0, None),
            gpu_va::TextureAccess::new(plane.clone(), true, 0, None)];
        accesses.extend(writes[index + 1..].iter().filter(|write| {
            !same_htile_interval(write, range) || !write.htile.is_some_and(|tag| tag.preserves(true))
        }).map(|write| {
            let read = gpu_va::GpuRead { target: write.target.clone(), offset: write.offset, bytes: write.bytes };
            gpu_va::TextureAccess::new(read, false, 0, None)
        }));
        drop(deferred);
        self.defer_graphics_alias_check(accesses);
        Some(clear)
    }

    pub(crate) fn recorded_stencil_clear(&self, resource: crate::object::This) -> Option<u8> {
        let range = crate::resource::stencil_fast_clear_range(resource)?;
        self.deferred().recording_native.writes.iter().rev().find(|write| {
            std::sync::Arc::ptr_eq(&write.target, &range.target)
                && write.offset < range.offset + range.bytes && range.offset < write.offset + write.bytes
        }).and_then(|write| {
            match write.htile {
                Some(HtileWrite::Clear { stencil, .. }) if same_htile_interval(write, &range) => stencil,
                _ => None,
            }
        })
    }

    pub(crate) fn note_depth_producer(&self, texture: Arc<resource::HostTexture>, metadata: gpu_va::GpuRead,
        planes: [Option<gpu_va::GpuRead>; 2], htile: HtileEvidence,
    ) {
        #[cfg(feature = "diagnostics")]
        if resource::depth_ledger_watched(metadata.target.address(), metadata.target.size()) {
            tracing::info!(target: "xorcist_gpu::depth_ledger", address = metadata.target.address(),
                offset = metadata.offset, bytes = metadata.bytes, serial = texture.serial,
                planes = ?planes.each_ref().map(Option::is_some), ?htile, list = ?self.list,
                "recorded depth producer");
        }
        let mut deferred = self.deferred();
        let steps_end = deferred.copies.len();
        deferred.gpu_written.clear();
        let plan = &mut deferred.recording_native;
        let writes_end = plan.writes.len();
        if metadata.target.is_section_texture() {
            // Observe CPU aliases for every plane before capturing its
            // producer generation, even when a Clear wrote only HTile.
            for source in planes.iter().flatten() {
                if !plan.reads.iter().any(|read| read.same_range(source)) {
                    plan.reads.push(source.clone());
                }
            }
        }
        if let Some(previous) = plan.physical_depth_producers.iter_mut().find(|entry| Arc::ptr_eq(&entry.texture, &texture)
            && entry.metadata.same_range(&metadata))
        {
            for (slot, source) in previous.planes.iter_mut().zip(planes) {
                if let Some(source) = source {
                    *slot = Some(DepthPlaneProducer { source, htile, writes_end, steps_end });
                }
            }
            return;
        }
        plan.physical_depth_producers.retain(|entry| !Arc::ptr_eq(&entry.texture, &texture));
        let planes = planes.map(|plane| plane.map(|source| DepthPlaneProducer { source, htile, writes_end, steps_end }));
        plan.physical_depth_producers.push(DepthProducer { texture, metadata, planes });
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn report_recorded_depth_authorities(&self, this: crate::object::This) {
        let address = resource::gpu_address(this);
        let Some(backing) = resource::physical_htile_backing(this) else { return };
        let Ok(deferred) = self.deferred.try_lock() else {
            tracing::info!(target: "xorcist_gpu::depth_ledger", address, "recording busy at refused transition");
            return;
        };
        let plan = &deferred.recording_native;
        let producers = plan.physical_depth_producers.iter()
            .filter(|entry| Arc::ptr_eq(&entry.metadata.target, &backing.target))
            .map(|entry| (entry.texture.serial, entry.planes.each_ref().map(|plane| plane.as_ref().map(|plane| plane.htile))))
            .collect::<Vec<_>>();
        let writes = plan.writes.iter().filter(|write| Arc::ptr_eq(&write.target, &backing.target)).count();
        let released = plan.physical_depth_releases.iter().any(|(target, _)| Arc::ptr_eq(target, &backing.target));
        let (_, generation) = gpu_va::private_xmem_snapshot(address, backing.bytes);
        tracing::info!(target: "xorcist_gpu::depth_ledger", address, ?this, list = ?self.list,
            ?generation, ?producers, writes, released, "recorded depth authority at refused transition");
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn trace_rejected_depth_clear(&self, metadata: &gpu_va::GpuRead, depth: &gpu_va::GpuRead) {
        let deferred = self.deferred();
        let plan = &deferred.recording_native;
        let producer = plan.physical_depth_producers.iter().rev()
            .find(|entry| Arc::ptr_eq(&entry.metadata.target, &metadata.target));
        let prior_write = plan.writes.iter().rev().find(|write| Arc::ptr_eq(&write.target, &metadata.target)
            && write.offset < metadata.offset + metadata.bytes && metadata.offset < write.offset + write.bytes);
        tracing::error!(address = format_args!("{:#x}", metadata.target.address()),
            ?self.list, metadata_bytes = metadata.bytes, depth_offset = depth.offset, depth_bytes = depth.bytes,
            recorded_planes = ?producer.map(|entry| entry.planes.each_ref().map(Option::is_some)),
            recorded_write = ?prior_write.map(|write| (write.offset, write.bytes, write.htile)),
            released = plan.physical_depth_releases.iter().any(|(target, _)| Arc::ptr_eq(target, &metadata.target)),
            "physical HTile producer at rejected clear");
    }

    pub(super) fn require_submitted_depth(
        &self, texture: Arc<resource::HostTexture>, metadata: gpu_va::GpuRead, source: gpu_va::GpuRead,
        stencil: bool, access: DepthAccess,
    ) -> bool {
        if self.is_native_compute() || !(metadata.target.is_section_texture() || metadata.target.private_shadow().is_some()) {
            return false;
        }
        {
            let deferred = self.deferred();
            let plan = &deferred.recording_native;
            // A recorded producer supersedes earlier submissions for its
            // native plane, even if its backing or HTile proof is unsuitable.
            if plan.physical_depth_producers.iter().any(|producer| Arc::ptr_eq(&producer.texture, &texture)
                && producer.planes[usize::from(stencil)].is_some())
                || plan.physical_depth_releases.iter().any(|(target, _)| Arc::ptr_eq(target, &metadata.target))
            {
                return false;
            }
        }
        if access == DepthAccess::NativeSrv && stencil && !metadata.target.is_section_texture() {
            self.defer_native_order(metadata.clone());
            self.defer_native_order(source.clone());
        } else {
            self.defer_native_read(metadata.clone());
            self.defer_native_read(source.clone());
        }
        let mut deferred = self.deferred();
        let steps_before = deferred.copies.len();
        let plan = &mut deferred.recording_native;
        let writes_before = plan.writes.len();
        plan.external_depth_reads.push(DepthRequest {
            read: DepthPlaneRead { texture, metadata, source, stencil }, writes_before, steps_before, access,
        });
        true
    }

    pub(crate) fn invalidate_physical_depth_producer(&self, backing: &gpu_va::GpuRead) {
        let mut deferred = self.deferred();
        let plan = &mut deferred.recording_native;
        plan.physical_depth_producers.retain(|entry| !Arc::ptr_eq(&entry.metadata.target, &backing.target));
        plan.physical_depth_releases.retain(|(target, _)| !Arc::ptr_eq(target, &backing.target));
        plan.physical_depth_releases.push((backing.target.clone(), plan.writes.len()));
    }

    pub(super) fn has_depth_producer(&self, texture: &Arc<resource::HostTexture>, metadata: &gpu_va::GpuRead,
        plane: &gpu_va::GpuRead, stencil: bool, access: DepthAccess,
    ) -> bool {
        let deferred = self.deferred();
        let plan = &deferred.recording_native;
        let Some(producer) = plan.physical_depth_producers.iter().find(|entry| Arc::ptr_eq(&entry.texture, texture)
            && entry.metadata.same_range(metadata)).and_then(|entry| entry.planes[usize::from(stencil)].as_ref())
            .filter(|known| known.source.same_range(plane) && known.htile.supports(access)) else { return false };
        if deferred.copies.get(producer.steps_end..).is_none_or(|steps| depth_plane_has_deferred_write(metadata, plane, steps)) {
            return false;
        }
        let later = &plan.writes[producer.writes_end..];
        if !later.is_empty() {
            let mut writers = Vec::new();
            for write in later {
                // The verified RMW has changed another plane of this exact
                // HTile interval. All other stores still require alias checks.
                if same_htile_interval(write, metadata) && write.htile.is_some_and(|tag| tag.preserves(stencil)) {
                    continue;
                }
                let range = gpu_va::GpuRead { target: write.target.clone(), offset: write.offset, bytes: write.bytes };
                if [metadata, plane].iter().any(|a| Arc::ptr_eq(&a.target, &range.target)
                    && a.offset < range.offset + range.bytes && range.offset < a.offset + a.bytes)
                {
                    return false;
                }
                writers.push(range);
            }
            drop(deferred);
            for range in writers {
                self.defer_graphics_alias_check(vec![gpu_va::TextureAccess::new(metadata.clone(), false, 0, None),
                    gpu_va::TextureAccess::new(plane.clone(), false, 0, None), gpu_va::TextureAccess::new(range, true, 0, None)]);
            }
        }
        true
    }

    pub(crate) fn defer_native_write(&self, write: crate::gpu_va::GpuWrite) {
        self.defer_native_access(crate::gpu_va::TextureAccess::new(crate::gpu_va::GpuRead {
            target: write.target.clone(),
            offset: write.offset,
            bytes: write.bytes,
        }, true, 0, None));
        let mut deferred = self.deferred();
        let steps = deferred.copies.len();
        let plan = &mut deferred.recording_native;
        let since_producer = plan.physical_depth_producers.iter().flat_map(|entry| entry.planes.iter().flatten())
            .map(|plane| plane.writes_end).max().unwrap_or(0);
        let writes = &mut plan.writes;
        // A raw store after a stencil clear must retire the clear's exact value.
        if write.htile.is_some() || !writes[since_producer..].iter().rev()
            .take_while(|previous| previous.htile.is_none())
            .any(|previous| previous.same_range(&write))
        {
            if matches!(write.htile, Some(HtileWrite::Clear { stencil: Some(_), .. })) {
                plan.stencil_clear_steps.push((writes.len(), steps));
            }
            if let Some(shadow) = write.target.private_shadow() {
                let address = write.target.address() + write.offset;
                // Shadow records deferred work under the same mutex.
                let shadow = shadow.clone();
                let stores = write.relative_stores().collect::<Vec<_>>();
                writes.push(write);
                drop(deferred);
                for range in stores {
                    shadow.physical_write(self, (address + range.start) as usize, (range.end - range.start) as usize);
                }
                return;
            }
            writes.push(write);
        }
    }

    pub(crate) fn defer_native_read(&self, read: crate::gpu_va::GpuRead) {
        self.defer_native_access(crate::gpu_va::TextureAccess::new(read, false, 0, None));
    }

    pub(crate) fn defer_private_backing_barrier(&self, range: crate::gpu_va::GpuRead) {
        // The metadata-neutral barrier orders the existing backing.
        // Carry it into the usual generation check without refreshing bytes.
        self.defer_native_order(range.clone());
        self.deferred().recording_native.reads.push(range);
    }

    pub(crate) fn defer_native_texture_reads(
        &self, reads: Vec<crate::gpu_va::GpuRead>, base: u64,
        layout: &xorcist_formats::texture::Layout, subresources: &[u32], plane_base: u32,
    ) {
        let packed = self.deferred().recording_native.draw_bindings.is_some()
            .then(|| crate::gpu_va::PackedTextureCoverage::new(layout, subresources, plane_base).map(std::sync::Arc::new))
            .flatten();
        for read in reads {
            self.defer_native_access(crate::gpu_va::TextureAccess::new(read, false, base, packed.clone()));
        }
    }

    fn defer_native_access(&self, access: crate::gpu_va::TextureAccess) {
        self.flush_mapped_depth();
        if let Some(shadow) = access.read.target.private_shadow() {
            if self.is_native_compute() {
                super::fail(format_args!("private XMem mapped texture access requires a Direct recording"));
            }
            shadow.refresh(self, access.read.target.address() + access.read.offset, access.read.bytes);
        }
        let mut deferred = self.deferred();
        if let Some(draw) = &mut deferred.recording_native.draw_bindings
            && (access.writable || !draw.accesses.iter().any(|other| other.same_range(&access)))
        {
            draw.accesses.push(access.clone());
        }
        let reads = &mut deferred.recording_native.reads;
        if !reads.iter().any(|other| other.same_range(&access.read)) {
            reads.push(access.read);
        }
    }

    pub(crate) fn note_acceleration_read(&self, acceleration: &Arc<hwrt::HostAs>) {
        self.deferred().recording_native.acceleration_reads.push(acceleration.clone());
    }

    pub(crate) fn note_acceleration_write(&self, acceleration: &Arc<hwrt::HostAs>) {
        self.deferred().recording_native.acceleration_writes.push(acceleration.clone());
    }

    pub(crate) fn mapped_draw_bindings(&self, stencil: Option<gpu_va::GpuRead>, colour: Vec<gpu_va::GpuRead>, bind: impl FnOnce() -> bool) -> (bool, Vec<gpu_va::TextureAccess>) {
        let check_stencil = stencil.is_some();
        {
            let mut deferred = self.deferred();
            let plan = &mut deferred.recording_native;
            assert!(plan.draw_bindings.is_none(), "mapped graphics preparations cannot be nested");
            plan.draw_bindings = Some(DrawBindings::default());
            plan.stencil_attachment = stencil;
            plan.colour_attachments = colour;
        }
        self.stencil_root_check.store(check_stencil, Ordering::Relaxed);
        let bound = bind();
        self.stencil_root_check.store(false, Ordering::Relaxed);
        let mut deferred = self.deferred();
        let plan = &mut deferred.recording_native;
        plan.stencil_attachment = None;
        plan.colour_attachments.clear();
        let draw = plan.draw_bindings.take().unwrap();
        (bound, draw.accesses)
    }

    pub(crate) fn tracks_attachment_bindings(&self) -> bool {
        self.deferred().recording_native.draw_bindings.is_some()
    }

    pub(crate) fn prepare_attachment_uav(&self, accesses: impl Iterator<Item = gpu_va::TextureAccess>, seed: impl FnOnce()) {
        let mut draw = self.deferred().recording_native.draw_bindings.take().expect("mapped attachment binding scope");
        // The seed is an ordered read of the UAV's own bytes. It belongs to
        // the Ledger, but isn't a second shader view conflicting with it.
        seed();
        draw.accesses.extend(accesses);
        self.deferred().recording_native.draw_bindings = Some(draw);
    }

    #[track_caller]
    pub(crate) fn check_stencil_root_read(&self, shadow: &crate::shadow::Shadow, address: u64, bytes: u64) {
        self.check_stencil_section_range(address, bytes, Some(shadow), 16, !shadow.in_place());
    }

    #[track_caller]
    pub(crate) fn check_stencil_placed_copy(&self, shadow: &crate::shadow::Shadow, address: u64, bytes: u64) {
        self.check_stencil_section_range(address, bytes, Some(shadow), 1, false);
    }

    #[track_caller]
    pub(crate) fn check_stencil_placed_read(&self, shadow: &crate::shadow::Shadow, address: u64, bytes: u64) {
        self.check_stencil_section_range(address, bytes, Some(shadow), 1, !shadow.in_place());
    }

    #[track_caller]
    pub(crate) fn check_stencil_section_read(&self, address: u64, bytes: u64, shadow: Option<&crate::shadow::Shadow>) {
        self.check_stencil_section_range(address, bytes, shadow, 16, false);
    }

    #[track_caller]
    pub(crate) fn track_sparse_texture(&self, address: u64, bytes: u64) -> bool {
        let Some(end) = address.checked_add(bytes) else { return false };
        let refuse = |reason| {
            tracing::debug!(target: "xorcist_gpu::htile_binding", address = format_args!("{address:#x}"), bytes,
                reason, "sparse texture backing refused");
            false
        };
        if bytes == 0 || gpu_va::mapped_domain_overlaps(address, end) { return refuse("independent GPU reservation or empty span") }
        let (Ok(at), Ok(len)) = (usize::try_from(address), usize::try_from(bytes)) else { return false };
        let mut deferred = self.deferred();
        let plan = &mut deferred.recording_native;
        let attachments = plan.stencil_attachment.iter().chain(&plan.colour_attachments);
        if attachments.clone().any(|attachment| {
            let start = attachment.target.address() + attachment.offset;
            address < start + attachment.bytes && start < end
        }) {
            return refuse("overlapping attachment address");
        }
        let mapping = crate::watch::changes();
        let reservation = crate::watch::reservation_generation();
        if mapping.is_multiple_of(2)
            && let Some(previous) = plan.sparse_roots.get_mut(&(at, len))
            && previous.reservation.current()
        {
            let private = gpu_va::private_xmem_change();
            let proof = &mut plan.stencil_roots[previous.proof];
            if proof.physical.as_ref().is_none_or(|physical| !disjoint_shader_sections(physical, attachments.clone())) {
                return refuse("overlapping attachment section");
            }
            if previous.private_generation == private && mapping == crate::watch::changes() {
                proof.retain_ordinary_aliases(attachments);
                let index = previous.proof;
                plan.note_draw_section_root(index);
                return true;
            }
            if let Some(backings) = proof.legacy_attachment.as_deref()
                && let Some(generation) = gpu_va::private_xmem_matches(address, bytes, backings)
                && previous.reservation.current() && mapping == crate::watch::changes()
            {
                previous.private_generation = generation;
                proof.retain_ordinary_aliases(attachments);
                let index = previous.proof;
                plan.note_draw_section_root(index);
                return true;
            }
        }
        let Some(physical) = checked_shader_sections(at, len) else {
            tracing::debug!(target: "xorcist_gpu::htile_binding",
                layout = %crate::inplace::cover_layout(at, len), gaps = %crate::inplace::shader_gap_layout(at, len),
                "sparse texture physical range");
            return refuse("unclassified section mapping");
        };
        // Thin recordings close into the same native plan as Direct recordings.
        // Retain the attachment proof for the submission check in either case.
        if !disjoint_shader_sections(&physical, attachments.clone()) { return refuse("overlapping attachment section") }
        let Some((private_generation, backings, ledger_private)) = attachment_backing(at, len, &physical) else {
            return refuse("unclassified private allocation");
        };
        let physical = Some(physical);
        let previous = plan.sparse_roots.get(&(at, len)).map(|previous| previous.proof).filter(|&index| {
            plan.stencil_roots[index].legacy_attachment.as_deref() == Some(backings.as_ref())
                && plan.stencil_roots[index].physical == physical
        });
        let index = previous.unwrap_or_else(|| plan.retain_stencil_root(SectionRootRead {
                address: at, bytes: len, physical, legacy_attachment: Some(backings), ledger_private,
                ordinary_aliases: Vec::new(), deferred_copy: false,
                #[cfg(feature = "diagnostics")]
                origin: std::panic::Location::caller(),
            }));
        plan.stencil_roots[index].retain_ordinary_aliases(plan.stencil_attachment.iter().chain(&plan.colour_attachments));
        // Never publish a reusable observation across a mapping transition.
        // A non-reusable proof is still checked when the list is submitted.
        if mapping.is_multiple_of(2) && mapping == crate::watch::changes()
            && private_generation == gpu_va::private_xmem_change()
            && let Some(reservation) = crate::watch::watch_reservation(at, at + len, reservation)
        {
            plan.sparse_roots.insert((at, len), SparseRoot { reservation, private_generation, proof: index });
        }
        plan.note_draw_section_root(index);
        true
    }

    pub(crate) fn matching_sparse_table(&self, heap: usize, rows: &[[u32; 3]]) -> Option<u64> {
        self.deferred().recording_native.sparse_table.as_ref()
            .and_then(|(owner, previous, gpu)| (*owner == heap && previous == rows).then_some(*gpu))
    }

    pub(crate) fn note_sparse_table(&self, heap: usize, rows: Vec<[u32; 3]>, gpu: u64) {
        self.deferred().recording_native.sparse_table = Some((heap, rows, gpu));
    }

    pub(crate) fn check_stencil_snapshot_read(&self, address: u64, shadow: &crate::shadow::Shadow) {
        self.check_stencil_section_range(address, 4, shadow.in_place().then_some(shadow), 4, false);
    }

    #[track_caller]
    fn check_stencil_section_range(
        &self, address: u64, bytes: u64, shadow: Option<&crate::shadow::Shadow>, alignment: u64, deferred_copy: bool,
    ) {
        if !self.checks_stencil_root_reads() || self.deferred().recording_native.stencil_attachment.is_none() {
            return;
        }
        let (Ok(address_usize), Ok(bytes)) = (usize::try_from(address), usize::try_from(bytes)) else {
            super::fail(format_args!("mapped stencil root read has invalid range at {address:#x}+{bytes:#x}"));
        };
        if bytes == 0 {
            super::fail(format_args!("mapped stencil root read at {address:#x} has an empty native view"));
        }
        // A directly bound view needs a proof now. Wait for a busy
        // mapping without holding the recording lock, then verify again.
        let mut sections = shader_sections_for_check(address_usize, bytes);
        if sections.is_err() && !deferred_copy && crate::watch::wait_for_mapping_range(address_usize, bytes) {
            sections = shader_sections_for_check(address_usize, bytes);
        }
        let physical = match sections {
            Ok(Some(physical)) => Some(physical),
            Err(()) if deferred_copy => None,
            _ => super::fail(format_args!(
                "mapped stencil shader read at {address:#x}+{bytes:#x} crosses an unclassified mapping, epoch={}, views={}, uncovered={}",
                crate::watch::changes(),
                crate::inplace::cover_layout(address_usize, bytes),
                crate::inplace::shader_gap_layout(address_usize, bytes)
            )),
        };
        let mut deferred = self.deferred();
        let plan = &mut deferred.recording_native;
        let Some(attachment) = &plan.stencil_attachment else { return };
        let attachments = std::iter::once(attachment).chain(&plan.colour_attachments);
        for attachment in attachments.clone() {
            let target_address = attachment.target.address() + attachment.offset;
            if attachment.target.private_shadow().is_some()
                && address < target_address + attachment.bytes && target_address < address.saturating_add(bytes as u64)
            {
                super::fail(format_args!("mapped shader read at {address:#x}+{bytes:#x} overlaps private attachment backing at {target_address:#x}"));
            }
        }
        if physical.as_ref().is_some_and(|physical| !disjoint_shader_sections(physical, attachments.clone())) {
            super::fail(format_args!("mapped shader read at {address:#x}+{bytes:#x} cannot exclude a physical alias with an attachment, views={}",
                crate::inplace::cover_layout(address_usize, bytes)));
        }
        if let Some(shadow) = shadow {
            let section = shadow.section_binding(address);
            let same = match (physical.as_deref(), section) {
                (Some([]), None) => true,
                (Some([(0, identity, offset, size)]), Some((bound, at))) => *identity == bound && *offset == at && *size == bytes,
                _ => !shadow.in_place() && section.is_none(),
            };
            if !same || physical.as_ref().is_none_or(|runs| !runs.is_empty()) && !shadow.gpu(address).is_multiple_of(alignment) {
                super::fail(format_args!("mapped stencil shader read at {address:#x}+{bytes:#x} does not match its Shadow backing"));
            }
        }
        let index = if let Some(index) = plan.find_stencil_root(address_usize, bytes, |read| read.physical == physical) {
            plan.stencil_roots[index].deferred_copy &= deferred_copy;
            index
        } else {
            plan.retain_stencil_root(SectionRootRead { address: address_usize, bytes, physical,
                legacy_attachment: None, ledger_private: false, ordinary_aliases: Vec::new(), deferred_copy,
                #[cfg(feature = "diagnostics")]
                origin: std::panic::Location::caller() })
        };
        // A deferred copy can see new section runs at issue in either recording mode.
        if deferred_copy {
            plan.stencil_roots[index].retain_ordinary_aliases(plan.stencil_attachment.iter().chain(&plan.colour_attachments));
        }
        plan.note_draw_section_root(index);
    }

    pub(crate) fn defer_graphics_alias_check(&self, accesses: Vec<gpu_va::TextureAccess>) {
        let Some(first) = accesses.first().map(|access| &access.read) else { return };
        if accesses.len() == 1 && first.offset % crate::pagebuf::TILE + first.bytes <= crate::pagebuf::TILE {
            return;
        }
        let mut deferred = self.deferred();
        let checks = &mut deferred.recording_native.graphics_aliases;
        if !checks.iter().any(|other| other.len() == accesses.len() && other.iter().zip(&accesses)
            .all(|(first, second)| first.same_range(second)))
        {
            checks.push(accesses);
        }
    }

    pub(crate) fn note_repeat_blas(&self) {
        let mut deferred = self.deferred();
        if !deferred.recording_native.reads.is_empty() {
            deferred.recording_native.repeat_blas = Some(Mutex::new(hwrt::RepeatBlas::default()));
        }
    }
}
