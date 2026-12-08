//! Shader-visible descriptor snapshots in CPU issue order.

use std::collections::HashSet;
use std::sync::Arc;

use super::{Capture, Heap, Recorder, Slot, lock, resolved, runs_of};
use crate::replay::record::write;

impl Capture {
    /// Record the initial contents of every live shader-visible heap.
    /// Writes up to the boundary are represented by these contents.
    pub(super) fn snapshot_initial_descriptors(&mut self, r: &Recorder) {
        // The hooks hold a shared descriptor lock while updating slots and
        // dirty ranges. Take the exclusive side before reading either.
        let descriptors = write(&r.descriptors);
        lock(&r.writes).clear();
        let heaps: Vec<Arc<Heap>> = descriptors.visible().cloned().collect();
        for heap in heaps {
            let runs = runs_of(r, heap.slots());
            self.viewed
                .extend(runs.iter().flat_map(|(_, _, slot)| [slot.res, slot.counter]));
            self.heaps.push((heap, runs));
        }
    }

    /// Consume writes made before this Execute. The caller serializes the
    /// queue issue with other captured submissions and retains the returned
    /// slots in the submission that consumes them. No GPU wait is needed.
    pub(super) fn descriptor_updates_at_submit(&mut self, r: &Recorder) -> Vec<(u32, u32, Slot)> {
        let descriptors = write(&r.descriptors);
        let mut written = std::mem::take(&mut *lock(&r.writes));
        written.sort_unstable();
        let mut seen = HashSet::new();
        let mut views = Vec::new();
        for (heap, first, count) in written {
            let h = match self.heaps.iter().find(|(h, _)| h.id == heap) {
                Some((h, _)) => h.clone(),
                None => {
                    let found = descriptors.visible().find(|h| h.id == heap).cloned();
                    let Some(h) = found else { continue };
                    self.heaps.push((h.clone(), Vec::new()));
                    h
                }
            };
            for index in first..first + count {
                if seen.insert((heap, index)) {
                    let slot = resolved(r, h.get(index));
                    self.viewed.extend([slot.res, slot.counter]);
                    views.push((heap, index, slot));
                }
            }
        }
        views
    }
}

#[cfg(test)]
mod tests {
    use anyhow::{Context, ensure};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS;
    use windows::core::Interface;

    use crate::replay::{gpu, queue_trace::Op, record};
    use crate::replay::snap::Stage;

    #[test]
    fn closed_native_batches_retain_descriptor_updates_in_issue_order() -> anyhow::Result<()> {
        const CHILD: &str = "XORCIST_TEST_NATIVE_DESCRIPTOR_WINDOW";
        const TEST: &str = "replay::snap::descriptor_window::tests::closed_native_batches_retain_descriptor_updates_in_issue_order";
        if std::env::var_os(CHILD).is_none() {
            let result = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", TEST, "--nocapture"]).env(CHILD, "1").output()?;
            eprint!("{}", String::from_utf8_lossy(&result.stderr));
            ensure!(result.status.success(), "descriptor window fixture failed: {}", String::from_utf8_lossy(&result.stdout));
            return Ok(());
        }
        let Some((adapter, name, _)) = victory_shader::emit::host::hardware_adapter() else {
            ensure!(std::env::var_os("VICTORY_REQUIRE_TEST_COPY_COMPUTE_CAPTURE").is_none(), "native adapter required");
            return Ok(());
        };
        let mut device = None;
        // SAFETY: the hardware adapter remains live.
        unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)? };
        let device: ID3D12Device = device.context("descriptor recorder device")?;
        let directory = tempfile::tempdir()?;
        record::start(record::Settings {
            folder: directory.path().to_owned(), at: record::At::Trigger, frames: 1, always: false,
        }, &device)?;
        let (first, _) = gpu::buffer(&device, D3D12_HEAP_TYPE_DEFAULT, 64, D3D12_RESOURCE_FLAG_NONE)?;
        let (second, _) = gpu::buffer(&device, D3D12_HEAP_TYPE_DEFAULT, 64, D3D12_RESOURCE_FLAG_NONE)?;
        let r = record::recorder().context("test recorder")?;
        let first_id = r.resource(first.as_raw());
        let second_id = r.resource(second.as_raw());
        // SAFETY: the resources and the descriptor heap are live. Neither
        // list binds that heap, so the writes may overlap the queued lists.
        unsafe {
            let queue = |kind| device.CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC {
                Type: kind, ..Default::default()
            });
            let _direct = queue(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let compute = queue(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
            let copy = queue(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, ..Default::default()
            })?;
            let handle = heap.GetCPUDescriptorHandleForHeapStart();
            let write_view = |resource: &ID3D12Resource, first_element| {
                device.CreateShaderResourceView(resource, Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV { FirstElement: first_element, NumElements: 2,
                            StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
                    },
                }), handle);
            };
            write_view(&first, 0);
            record::begin_native_workload()?;
            let list = |kind| -> windows::core::Result<(ID3D12CommandAllocator, ID3D12CommandList)> {
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
                let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, None)?;
                list.Close()?;
                Ok((allocator, list.cast()?))
            };
            let (_compute_alloc, compute_list) = list(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
            let (_copy_alloc, copy_list) = list(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let gate: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            compute.Wait(&gate, 1)?;
            write_view(&second, 0);
            write_view(&second, 4);
            compute.ExecuteCommandLists(&[Some(compute_list.clone())]);
            write_view(&first, 8);
            copy.ExecuteCommandLists(&[Some(copy_list.clone())]);
            gpu::Worker::new(&device, &copy)?.idle()?;
            assert_eq!(gate.GetCompletedValue(), 0);
            gate.Signal(1)?;
            gpu::Worker::new(&device, &compute)?.idle()?;
        }

        // Inspect the Recorder metadata independently of the replay fixture.
        let phase = record::lock(&r.submits);
        let Stage::Capturing(capture) = &phase.stage else {
            anyhow::bail!("descriptor capture did not stay active");
        };
        assert_eq!(capture.heaps.len(), 1);
        let (heap, runs) = &capture.heaps[0];
        let [(0, 1, initial)] = runs.as_slice() else { anyhow::bail!("missing initial SRV") };
        assert_eq!(initial.res, first_id);
        assert_eq!(capture.submits.len(), 2);
        for (index, (res, element)) in [(second_id, 4), (first_id, 8)].into_iter().enumerate() {
            let [(id, 0, slot)] = capture.submits[index].views.as_slice() else {
                anyhow::bail!("expected exactly one final view update per Execute");
            };
            assert_eq!((*id, slot.res), (heap.id, res));
            let desc = slot.desc.as_ptr().cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>();
            // SAFETY: the recorded slot contains the explicit buffer SRV.
            assert_eq!(unsafe { desc.read_unaligned().Anonymous.Buffer.FirstElement }, element);
        }
        let submits: Vec<_> = capture.queue_trace.events.iter().filter_map(|event| match event.op {
            Op::Execute { batch: Some(batch), .. } => Some((event.kind, batch)),
            _ => None,
        }).collect();
        assert_eq!(submits, [(D3D12_COMMAND_LIST_TYPE_COMPUTE.0, 0), (D3D12_COMMAND_LIST_TYPE_COPY.0, 1)]);
        drop(phase);
        record::finish_native_workload()?;
        eprintln!("{name}: descriptor baseline and both native submissions retained their recorded values");
        Ok(())
    }
}
