use super::*;
use crate::replay::record::{self, At};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS;

#[test]
fn volatile_descriptor_binding_is_recreated_per_execute() -> Result<()> {
    const CHILD: &str = "XORCIST_TEST_VOLATILE_REPLAY";
    const TEST: &str = "replay::native::descriptor_fixture::volatile_descriptor_binding_is_recreated_per_execute";
    if std::env::var_os(CHILD).is_none() {
        let result = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", TEST, "--nocapture"]).env(CHILD, "1").output()?;
        eprint!("{}", String::from_utf8_lossy(&result.stderr));
        ensure!(result.status.success(), "volatile descriptor recorder fixture failed: {}", String::from_utf8_lossy(&result.stdout));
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
    let dir = tempfile::tempdir()?;
    let folder = record::start(record::Settings {
        folder: dir.path().to_owned(), at: At::Trigger, frames: 1, always: false,
    }, &device)?;
    const OUTPUT: u64 = 256;
    const INPUT: u64 = OUTPUT + 16;
    const SHADER: &str = r#"
ByteAddressBuffer src[2] : register(t0);
RWByteAddressBuffer dst : register(u0);
[RootSignature("DescriptorTable(SRV(t0, numDescriptors=2, offset=1, flags=DESCRIPTORS_VOLATILE | DATA_VOLATILE)), UAV(u0)")]
[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID) {
    dst.Store(i * 4, src[NonUniformResourceIndex(i & 1)].Load(i * 4));
}
"#;
    let code = crate::hlsl::dxc_compile_for("volatile descriptor recorder", SHADER, "main", "cs_6_0")?;
    let seed = [101u32, 201, 301];
    let expected: Vec<u8> = (0..2).flat_map(|pass| (0..64u32).flat_map(move |lane| {
        let value = if lane % 2 == 0 { seed[0] + lane }
            else if pass == 0 { seed[1] + lane } else { seed[2] + lane + 4 };
        value.to_le_bytes()
    })).collect();
    let inputs = seed.map(|_| gpu::buffer(&device, D3D12_HEAP_TYPE_DEFAULT, INPUT, D3D12_RESOURCE_FLAG_NONE).map(|p| p.0));
    let [a, b, c] = inputs;
    let inputs = [a?, b?, c?];
    let (output, _) = gpu::buffer(&device, D3D12_HEAP_TYPE_DEFAULT, OUTPUT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)?;
    let (readback, data) = gpu::buffer(&device, D3D12_HEAP_TYPE_READBACK, OUTPUT * 2, D3D12_RESOURCE_FLAG_NONE)?;
    record::name(&readback, "volatile flight outputs");
    // SAFETY: the fixture owns and retains all native command objects and
    // mapped allocations through their respective completion markers.
    unsafe {
        let direct: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())?;
        let kind = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() })?;
        {
            let (upload, mapped) = gpu::buffer(&device, D3D12_HEAP_TYPE_UPLOAD, INPUT * 3, D3D12_RESOURCE_FLAG_NONE)?;
            let out = std::slice::from_raw_parts_mut(mapped, (INPUT * 3) as usize);
            for (base, page) in seed.into_iter().zip(out.chunks_exact_mut(INPUT as usize)) {
                for (i, dst) in page.chunks_exact_mut(4).enumerate() {
                    dst.copy_from_slice(&(base + i as u32).to_le_bytes());
                }
            }
            Worker::new(&device, &direct)?.run(|list| {
                for (i, input) in inputs.iter().enumerate() {
                    list.CopyBufferRegion(input, 0, &upload, i as u64 * INPUT, INPUT);
                }
            })?;
        }
        let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 8,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            ..Default::default()
        })?;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart().ptr;
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        let view = |buffer, index: usize, first| device.CreateShaderResourceView(buffer, Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV { FirstElement: first, NumElements: 64, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
            },
        }), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu + index * step as usize });
        view(&inputs[0], 3, 0);
        view(&inputs[1], 4, 0);
        record::begin_native_workload()?;
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        })?;
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
        let dispatch: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &alloc, None)?;
        dispatch.SetDescriptorHeaps(&[Some(heap.clone())]);
        dispatch.SetComputeRootSignature(&root);
        dispatch.SetPipelineState(&pso);
        let table = heap.GetGPUDescriptorHandleForHeapStart().ptr + 2 * u64::from(step);
        dispatch.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: table });
        dispatch.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32;
        dispatch.ResourceBarrier(&[gpu::transition(&output, ALL, 0, uav)]);
        dispatch.Dispatch(1, 1, 1);
        dispatch.ResourceBarrier(&[gpu::transition(&output, ALL, uav, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32)]);
        dispatch.Close()?;
        let mut completion = Worker::new(&device, &queue)?;
        for i in 0..2 {
            if i == 1 { view(&inputs[2], 4, 4); }
            queue.ExecuteCommandLists(&[Some(dispatch.cast()?)]);
            let read: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &alloc, None)?;
            read.CopyBufferRegion(&readback, i * OUTPUT, &output, 0, OUTPUT);
            read.Close()?;
            queue.ExecuteCommandLists(&[Some(read.cast()?)]);
            // The live heap may change after the first flight retires.
            completion.idle()?;
        }
        assert_eq!(record::finish_native_workload()?, folder);
        assert_eq!(std::slice::from_raw_parts(data, expected.len()), expected.as_slice());
    }
    record::unhook(&device);
    let mut frame = Frame::read(&folder.join("frame.bin"))?;
    let trace = Trace::read(&folder)?;
    assert_eq!(frame.submits[0].lists, frame.submits[2].lists);
    assert_eq!(frame.submits[2].views.len(), 1);
    assert_eq!(frame.submits[2].views[0].1, 4);
    let id = frame.resources.iter().find(|r| r.name == "volatile flight outputs").unwrap().id;
    assert_eq!(replay(&folder, false)?.readbacks, vec![(id, blake3::hash(&expected).to_hex().to_string())]);
    frame.descriptor_heaps[0].runs.retain(|(first, _, _)| *first != 3);
    assert!(validate_archive(&frame, &trace).is_err());
    eprintln!("{name}: volatile indexed SRV table matched both 256-byte flights with different resources and view offsets");
    Ok(())
}
