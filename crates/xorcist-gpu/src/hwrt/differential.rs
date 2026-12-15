//! Title-independent DXR fixture. The CPU intersects the authored geometry
//! in object space. It checks the nearest committed hit and models callback
//! eligibility without assuming a traversal order. The GPU test also reuses
//! both AS addresses and scratch after a fence during an in-place update.

use super::create_default_buffer;
use crate::host::{Host, host, transition};
use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32G32B32_FLOAT,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

const GROUPS: usize = 2;
const LANES: usize = 64;
const WORDS: usize = 28;
const TRIANGLE: u32 = 1;
const PROCEDURAL: u32 = 2;
const CCW: i32 = D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_FRONT_COUNTERCLOCKWISE.0;
const UNCULLED: i32 = D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE.0;
const NON_OPAQUE: i32 = D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_NON_OPAQUE.0;
const FORCE_NON_OPAQUE: i32 = D3D12_RAY_FLAG_FORCE_NON_OPAQUE.0;
const FRONT_CULL: i32 = D3D12_RAY_FLAG_CULL_FRONT_FACING_TRIANGLES.0;
const BACK_CULL: i32 = D3D12_RAY_FLAG_CULL_BACK_FACING_TRIANGLES.0;
const EARLY: i32 = D3D12_RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH.0;
const FP16_VERTICES: [[u16; 4]; 3] = [
    [0x4000, 0xbc00, 0, 0], [0x4400, 0xbc00, 0, 0], [0x4000, 0x3c00, 0, 0],
];
const AABBS: [[f32; 6]; 2] = [
    [-0.75, -0.75, 0., 0.75, 0.75, 0.5],
    [-0.75, -0.75, 2., 0.75, 0.75, 2.5],
];

type Vec3 = [f64; 3];
type Triangle = [[f32; 3]; 3];
type Triangles = [[Triangle; 3]; 3];

fn triangle(z: f32) -> Triangle {
    [[-1., -1., z], [1., -1., z], [-1., 1., z]]
}

fn triangles(updated: bool) -> Triangles {
    let near = if updated { triangle(0.5) } else { triangle(0.) };
    [
        [near, triangle(2.), [[0.; 3]; 3]],
        [triangle(1.), [[0.; 3]; 3], [[f32::NAN, 0., 0.], [1., 0., 0.], [0., 1., 0.]]],
        [[[2., -1., 0.], [4., -1., 0.], [2., 1., 0.]], [[0.; 3]; 3], [[0.; 3]; 3]],
    ]
}

const PRIMITIVES: [usize; 3] = [2, 3, 1];

#[derive(Clone, Copy)]
struct Instance {
    id: u32,
    mask: u32,
    flags: i32,
    z: f64,
    scale_x: f64,
    procedural: bool,
}

fn instances(updated: bool) -> [Instance; 4] {
    [
        Instance { id: 17, mask: 1, flags: CCW, z: 2., scale_x: 1., procedural: false },
        Instance {
            id: 42, mask: if updated { 8 } else { 2 }, flags: UNCULLED | NON_OPAQUE,
            z: if updated { 8. } else { 6. }, scale_x: if updated { 1. } else { 2. }, procedural: false,
        },
        Instance { id: 93, mask: 4, flags: 0, z: 3., scale_x: 1., procedural: true },
        Instance { id: 111, mask: 8, flags: CCW, z: 2., scale_x: 1., procedural: false },
    ]
}

#[derive(Clone, Copy)]
struct Ray {
    origin: [f32; 3],
    direction: [f32; 3],
    min: f32,
    max: f32,
    flags: i32,
    mask: u32,
    policy: u32,
}

impl Ray {
    fn words(self) -> [u32; 12] {
        let [x, y, z] = self.origin.map(f32::to_bits);
        let [dx, dy, dz] = self.direction.map(f32::to_bits);
        [x, y, z, self.min.to_bits(), dx, dy, dz, self.max.to_bits(), self.flags as u32, self.mask, self.policy, 0]
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Bounds {
    Interior,
    Triangle,
    ProceduralMax,
    ProceduralMin,
}

fn rays(bounds: Bounds) -> Vec<Ray> {
    let base = Ray {
        origin: [-0.5, -0.25, 0.], direction: [0., 0., 1.], min: 0., max: f32::INFINITY,
        flags: 0, mask: 1, policy: 0,
    };
    let cases = [
        base,
        Ray { flags: FORCE_NON_OPAQUE, policy: 1, ..base },
        Ray { flags: FORCE_NON_OPAQUE, policy: 2, ..base },
        Ray { flags: BACK_CULL, ..base },
        Ray { flags: FRONT_CULL, ..base },
        Ray { direction: [0., 0., -1.], origin: [-0.5, -0.25, 12.], ..base },
        Ray { mask: 2, flags: FRONT_CULL, ..base },
        Ray { mask: 4, ..base },
        Ray { mask: 4, policy: 1, ..base },
        Ray { mask: 4, policy: 2, ..base },
        Ray { mask: 4, max: 4., flags: EARLY, ..base },
        Ray { mask: 5, flags: FORCE_NON_OPAQUE, policy: 1, ..base },
        Ray { mask: 9, ..base },
        Ray { mask: 0, ..base },
        if bounds == Bounds::Triangle { Ray { min: 2., max: 3., ..base } }
        else { Ray { max: 2.875, ..base } },
        Ray { max: if bounds == Bounds::Triangle { 2. } else { 1.875 }, ..base },
        match bounds {
            Bounds::ProceduralMax => Ray { mask: 4, max: 3.125, ..base },
            Bounds::ProceduralMin => Ray { mask: 4, min: 2.75, max: 3.75, ..base },
            _ => Ray { mask: 4, max: 3.75, ..base },
        },
        Ray { direction: [1., 0., 0.], ..base },
        Ray { origin: [2.25, -0.25, 0.], ..base },
        Ray { origin: [0., 0., 0.], ..base },
        Ray { mask: 15, origin: [10., 10., 0.], ..base },
        Ray { mask: 10, origin: [-1., -0.25, 0.], ..base },
    ];
    (0..GROUPS * LANES).map(|lane| {
        if lane < LANES / 2 {
            Ray { mask: 0, ..base }
        } else {
            cases[(lane - LANES / 2) % cases.len()]
        }
    }).collect()
}

fn sub(a: Vec3, b: Vec3) -> Vec3 { std::array::from_fn(|i| a[i] - b[i]) }
fn dot(a: Vec3, b: Vec3) -> f64 { (0..3).map(|i| a[i] * b[i]).sum() }
fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[derive(Debug)]
struct Hit {
    ids: [u32; 4],
    attributes: [f64; 4],
    object_ray: [f64; 4],
    normal: [f64; 3],
    candidate: bool,
    bit: u32,
    accepted: bool,
    edge: bool,
}

fn triangle_hit(vertices: Triangle, origin: Vec3, direction: Vec3) -> Option<(f64, f64, f64, Vec3)> {
    let [a, b, c] = vertices.map(|v| v.map(f64::from));
    if !a[0].is_finite() {
        return None;
    }
    let (ab, ac) = (sub(b, a), sub(c, a));
    let p = cross(direction, ac);
    let determinant = dot(ab, p);
    if determinant == 0. {
        return None;
    }
    let offset = sub(origin, a);
    let u = dot(offset, p) / determinant;
    let q = cross(offset, ab);
    let v = dot(direction, q) / determinant;
    (u >= 0. && v >= 0. && u + v <= 1.).then(|| (dot(ac, q) / determinant, u, v, cross(ab, ac)))
}

fn box_hit(bounds: [f32; 6], origin: Vec3, direction: Vec3) -> Option<f64> {
    let (mut enter, mut exit) = (f64::NEG_INFINITY, f64::INFINITY);
    for axis in 0..3 {
        let lower = f64::from(bounds[axis]);
        let upper = f64::from(bounds[axis + 3]);
        if direction[axis] == 0. {
            if !(lower..=upper).contains(&origin[axis]) {
                return None;
            }
        } else {
            let a = (lower - origin[axis]) / direction[axis];
            let b = (upper - origin[axis]) / direction[axis];
            enter = enter.max(a.min(b));
            exit = exit.min(a.max(b));
        }
    }
    (enter + 0.125 <= exit).then_some(enter + 0.125)
}

fn oracle(ray: Ray, triangles: &Triangles, instances: &[Instance; 4]) -> Vec<Hit> {
    let mut hits = Vec::new();
    for (index, instance) in instances.iter().enumerate() {
        if ray.mask & instance.mask == 0 {
            continue;
        }
        let [ox, oy, oz] = ray.origin.map(f64::from);
        let [dx, dy, dz] = ray.direction.map(f64::from);
        let origin = [ox / instance.scale_x, oy, oz - instance.z];
        let direction = [dx / instance.scale_x, dy, dz];
        let object_ray = [origin[0], origin[1], origin[2], dz];
        let bit = |geometry: usize, primitive: usize| 1u32 << (index * 8 + geometry * 2 + primitive);
        let accepts = |t| ray.policy == 0 || (ray.policy == 2 && t >= 3.5);
        let (min, max) = (f64::from(ray.min), f64::from(ray.max));
        if instance.procedural {
            for (p, bounds) in AABBS.into_iter().enumerate() {
                if let Some(t) = box_hit(bounds, origin, direction)
                    && (min..=max).contains(&t)
                {
                    hits.push(Hit {
                        ids: [PROCEDURAL, instance.id, 0, p as u32], attributes: [t, 0., 0., 0.],
                        object_ray, normal: [0.; 3], candidate: true, bit: bit(0, p),
                        accepted: accepts(t), edge: false,
                    });
                }
            }
            continue;
        }
        for (g, triangles) in triangles.iter().enumerate() {
            for (p, &vertices) in triangles.iter().take(PRIMITIVES[g]).enumerate() {
                let Some((t, u, v, normal)) = triangle_hit(vertices, origin, direction) else { continue };
                if !(min < t && t < max) {
                    continue;
                }
                let front = (dot(normal, direction) > 0.) == (instance.flags & CCW != 0);
                if instance.flags & UNCULLED == 0
                    && ((front && ray.flags & FRONT_CULL != 0) || (!front && ray.flags & BACK_CULL != 0))
                {
                    continue;
                }
                let unnormalized = [normal[0] / instance.scale_x, normal[1], normal[2]];
                let length = dot(unnormalized, unnormalized).sqrt();
                let candidate = g != 1 || (ray.flags & FORCE_NON_OPAQUE != 0 || instance.flags & NON_OPAQUE != 0);
                hits.push(Hit {
                    ids: [TRIANGLE, instance.id, g as u32, p as u32],
                    attributes: [t, u, v, f64::from(u8::from(front))], object_ray,
                    normal: unnormalized.map(|x| x / length), candidate, bit: bit(g, p),
                    accepted: !candidate || accepts(t), edge: u == 0. || v == 0. || u + v == 1.,
                });
            }
        }
    }
    hits
}

fn check_readback(words: &[[u32; WORDS]], rays: &[Ray], triangles: &Triangles, instances: &[Instance; 4], width: u32) {
    let approx = |value: u32, expected: f64| (f64::from(f32::from_bits(value)) - expected).abs() < 0.0001;
    for (index, (ray, words)) in rays.iter().zip(words).enumerate() {
        let hits = oracle(*ray, triangles, instances);
        let reported = words[16];
        let traversed = words[15];
        let allowed = hits.iter().filter(|hit| hit.candidate).fold(0, |mask, hit| mask | hit.bit);
        assert_eq!(reported & !traversed, 0, "ray {index}: callback without a traversal candidate");
        assert_eq!(reported & !allowed, 0,
            "ray {index}: unexpected callback bits {reported:#x}, allowed {allowed:#x}, committed status={} T={} bits={:#x}",
            words[0], f32::from_bits(words[4]), words[4]);
        assert_eq!(words[17], reported.count_ones(), "ray {index}: repeated callback");
        if ray.policy == 1 {
            let required = hits.iter().filter(|h| h.candidate && !h.edge).fold(0, |mask, hit| mask | hit.bit);
            assert_eq!(reported & required, required, "ray {index}: missing callback");
        }
        let best = hits.iter().filter(|h| h.accepted && !h.edge)
            .map(|h| h.attributes[0]).min_by(f64::total_cmp);
        if words[0] == 0 {
            if best.is_some() {
                let probe = [words[24], words[25], words[26], words[27]].map(f32::from_bits);
                panic!("ray {index}: expected committed hit from {hits:?}, traversal={traversed:#x} callback={reported:#x}, last procedural [T, current TMax, object origin.z, direction.z]={probe:?}");
            }
        } else {
            let hit = hits.iter().find(|h| h.accepted && h.ids == words[..4])
                .unwrap_or_else(|| panic!("ray {index}: unexpected hit {:?} from {hits:?}", &words[..4]));
            if ray.flags & EARLY == 0 {
                assert!(best.is_none_or(|t| hit.attributes[0] <= t), "ray {index}: accepted hit is not closest");
            }
            for (field, (&actual, expected)) in words[4..15].iter()
                .zip(hit.attributes.into_iter().chain(hit.object_ray).chain(hit.normal)).enumerate()
            {
                assert!(approx(actual, expected), "ray {index}: attribute {field}: {} differs from {expected}", f32::from_bits(actual));
            }
            if hit.candidate {
                assert_ne!(reported & hit.bit, 0, "ray {index}: accepted candidate was not observed");
            }
        }
        if width != 0 {
            assert_eq!(words[21], width, "ray {index}: WaveGetLaneCount");
        }
        assert_eq!(words[22], reported, "ray {index}: nested waterfall lost callback bits");
        assert_eq!(words[23], words[20].count_ones(), "ray {index}: waterfall progress or first lane");
    }
    for wave in words.chunks_exact(LANES) {
        let mask = wave.iter().fold(0, |m, lane| m | lane[16]);
        let count: u32 = wave.iter().map(|lane| lane[17]).sum();
        let ticket_sum: u32 = wave.iter().map(|lane| lane[18]).sum();
        assert_eq!(ticket_sum, count * count.saturating_sub(1) / 2, "returned LDS atomic values");
        assert!(wave.iter().all(|lane| lane[19] == count && lane[20] == mask), "reconverged group readback");
    }
}

#[test]
fn cpu_oracle_covers_active_callbacks_and_ray_extents() {
    let triangles = triangles(false);
    let instances = instances(false);
    let rays = rays(Bounds::Triangle);
    let start = LANES / 2;
    let hits = |case| oracle(rays[start + case], &triangles, &instances);
    assert_eq!(hits(1).iter().filter(|hit| hit.candidate).count(), 3);
    assert!(hits(13).is_empty());
    assert!(hits(14).is_empty());
    assert_eq!(hits(16)[0].attributes[0], 3.125);
    assert_eq!(hits(18)[0].ids, [TRIANGLE, 17, 2, 0]);
}

fn write_upload<T: Copy>(cpu: *mut u8, data: &[T]) {
    // SAFETY: all callers pass a CPU mapping with space for this fixture.
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), cpu, size_of_val(data)) };
}

fn upload<T: Copy>(host: &Host, data: &[T]) -> (ID3D12Resource, *mut u8) {
    let (buffer, cpu) = host.upload_buffer(size_of_val(data) as u64).expect("fixture upload");
    write_upload(cpu, data);
    (buffer, cpu)
}

fn address(buffer: &ID3D12Resource) -> u64 {
    // SAFETY: the live buffer has a GPU virtual address.
    unsafe { buffer.GetGPUVirtualAddress() }
}

fn queue(device: &ID3D12Device, kind: D3D12_COMMAND_LIST_TYPE) -> ID3D12CommandQueue {
    // SAFETY: a standard queue description, copied by D3D12.
    unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() }) }
        .expect("fixture queue")
}

fn list(device: &ID3D12Device, kind: D3D12_COMMAND_LIST_TYPE) -> (ID3D12CommandAllocator, ID3D12GraphicsCommandList4) {
    // SAFETY: the allocator and list have the same kind and are owned by the caller.
    unsafe {
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind).expect("allocator");
        let list = device.CreateCommandList(0, kind, &allocator, None).expect("list");
        (allocator, list)
    }
}

fn issue(queue: &ID3D12CommandQueue, list: &ID3D12GraphicsCommandList4, fence: &ID3D12Fence, value: u64) {
    // SAFETY: all commands are complete and all list resources are retained by the test.
    unsafe {
        list.Close().expect("close");
        queue.ExecuteCommandLists(&[Some(list.cast().expect("command list"))]);
        queue.Signal(fence, value).expect("queue signal");
    }
}

fn wait(fence: &ID3D12Fence, value: u64) {
    // SAFETY: the event stays live through the bounded wait.
    unsafe {
        let event = CreateEventW(None, false, false, None).expect("event");
        fence.SetEventOnCompletion(value, event).expect("completion event");
        let result = WaitForSingleObject(event, 30_000);
        CloseHandle(event).expect("close event");
        assert_eq!(result, WAIT_OBJECT_0, "DXR fixture did not retire");
    }
}

struct AccelerationStructure {
    storage: ID3D12Resource,
    scratch: ID3D12Resource,
}

impl AccelerationStructure {
    fn new(device: &ID3D12Device5, inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS) -> Self {
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: inputs and their optional geometry array stay live for the query.
        unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(inputs, &mut info) };
        assert!(info.ResultDataMaxSizeInBytes > 0);
        let allocate = |size, state| create_default_buffer(device, size,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, state).expect("AS allocation");
        Self {
            storage: allocate(info.ResultDataMaxSizeInBytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE),
            scratch: allocate(info.ScratchDataSizeInBytes.max(info.UpdateScratchDataSizeInBytes),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        }
    }

    fn record(&self, list: &ID3D12GraphicsCommandList4, mut inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS, update: bool) {
        let dest = address(&self.storage);
        if update {
            inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
        }
        // SAFETY: this test retains the geometry, instances, AS storage and scratch
        // through completion and only reuses them after their previous fence.
        unsafe {
            list.BuildRaytracingAccelerationStructure(&D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: dest,
                Inputs: inputs,
                SourceAccelerationStructureData: if update { dest } else { 0 },
                ScratchAccelerationStructureData: address(&self.scratch),
            }, None);
            list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                ..Default::default()
            }]);
        }
    }
}

fn serialized_blas_roundtrip(
    host: &Host,
    source: &ID3D12Resource,
    direct: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    value: &mut u64,
) -> ID3D12Resource {
    type SizeInfo = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION_DESC;
    let size_bytes = size_of::<SizeInfo>() as u64;
    let allocate_uav = |bytes| create_default_buffer(&host.device, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS).expect("serialization buffer");
    let size = allocate_uav(size_bytes);
    let read = host.read_back(size_bytes).expect("serialization size readback");
    let (_allocator, commands) = list(&host.device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    // SAFETY: source is a built BLAS on this device and all buffers stay alive through the fence.
    unsafe {
        commands.EmitRaytracingAccelerationStructurePostbuildInfo(
            &D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                DestBuffer: address(&size),
                InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION,
            }, &[address(source)]);
        commands.ResourceBarrier(&[transition(&size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        commands.CopyBufferRegion(read.resource(), 0, &size, 0, size_bytes);
    }
    *value += 1;
    issue(direct, &commands, fence, *value);
    wait(fence, *value);
    // SAFETY: the waited GPU copy produced the complete postbuild record.
    let info = unsafe { read.data().cast::<SizeInfo>().read_unaligned() };
    assert_eq!(info.NumBottomLevelAccelerationStructurePointers, 0);
    assert!(info.SerializedSizeInBytes >= size_of::<D3D12_SERIALIZED_RAYTRACING_ACCELERATION_STRUCTURE_HEADER>() as u64);
    let serialized = allocate_uav(info.SerializedSizeInBytes);
    // SAFETY: this live buffer describes the original allocation on the same driver.
    let restored_bytes = unsafe { source.GetDesc().Width };
    let restored = create_default_buffer(&host.device, restored_bytes,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)
        .expect("restored BLAS");
    let (_allocator, commands) = list(&host.device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    // SAFETY: the serialized BLAS has no external AS pointers, both addresses
    // are aligned and this copy stays on the device and driver that serialized it.
    unsafe {
        commands.CopyRaytracingAccelerationStructure(address(&serialized), address(source),
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_SERIALIZE);
        commands.ResourceBarrier(&[transition(&serialized, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
        commands.CopyRaytracingAccelerationStructure(address(&restored), address(&serialized),
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_DESERIALIZE);
    }
    *value += 1;
    issue(direct, &commands, fence, *value);
    wait(fence, *value);
    eprintln!("Same-device BLAS serialization preserved {} bytes for subsequent traversal", info.SerializedSizeInBytes);
    restored
}

fn inputs(geometry: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE,
        NumDescs: geometry.len() as u32,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geometry.as_ptr() },
    }
}

fn instance_descs(scene: &[Instance; 4], triangles: u64, procedural: u64) -> [D3D12_RAYTRACING_INSTANCE_DESC; 4] {
    scene.map(|i| D3D12_RAYTRACING_INSTANCE_DESC {
        Transform: [i.scale_x as f32, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., i.z as f32],
        _bitfield1: (i.mask << 24) | i.id,
        _bitfield2: (i.flags as u32) << 24,
        AccelerationStructure: if i.procedural { procedural } else { triangles },
    })
}

fn pipeline(device: &ID3D12Device, width: u32) -> (ID3D12RootSignature, ID3D12PipelineState) {
    let source = format!("#define HOST_WAVE {width}\n{}", include_str!("differential.hlsl"));
    let dxil = crate::hlsl::dxc_compile_for("DXR differential", &source, "main", "cs_6_6").expect("DXC");
    // SAFETY: DXIL includes the fixture root signature and stays live through PSO creation.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &dxil).expect("root signature");
        let state = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() },
            ..Default::default()
        }).expect("RayQuery PSO");
        (root, state)
    }
}

#[test]
#[ignore = "requires a physical DXR 1.1 adapter and DXC"]
fn differential_rays_survive_cross_queue_blas_and_tlas_updates() {
    run(Bounds::Interior);
}

#[test]
#[ignore = "requires a physical DXR 1.1 adapter and DXC"]
fn triangle_ray_extents_are_strict() {
    run(Bounds::Triangle);
}

#[test]
#[ignore = "requires a physical DXR 1.1 adapter and DXC"]
fn procedural_ray_accepts_inclusive_extent() {
    run(Bounds::ProceduralMax);
}

#[test]
#[ignore = "requires a physical DXR 1.1 adapter and DXC"]
fn procedural_object_origin_stays_in_object_space_with_nonzero_tmin() {
    run(Bounds::ProceduralMin);
}

fn run(bounds: Bounds) {
    let host = host().expect("physical D3D12 adapter");
    let (adapter, software) = host.adapter_name().expect("adapter name");
    assert!(!software, "the fixture requires hardware");
    let device: ID3D12Device5 = host.device.cast().expect("DXR device");
    let (compute, direct) = (
        queue(&host.device, D3D12_COMMAND_LIST_TYPE_COMPUTE),
        queue(&host.device, D3D12_COMMAND_LIST_TYPE_DIRECT),
    );
    // SAFETY: the feature query has its corresponding live output and the fence is owned here.
    let (mut waves, fence) = unsafe {
        let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut waves).cast(), size_of_val(&waves) as u32,
        ).expect("wave support");
        (waves, device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).expect("fixture fence"))
    };
    if !waves.WaveOps.as_bool() {
        waves.WaveLaneCountMin = 0;
        waves.WaveLaneCountMax = 0;
    }
    let mut widths: Vec<_> = [64, 32].into_iter()
        .filter(|w| (waves.WaveLaneCountMin..=waves.WaveLaneCountMax).contains(w)).collect();
    if widths.is_empty() {
        widths.push(0);
    }
    let pipelines: Vec<_> = widths.iter().map(|&width| pipeline(&host.device, width)).collect();
    let output_bytes = (GROUPS * LANES * WORDS * size_of::<u32>()) as u64;
    let output = create_default_buffer(&host.device, output_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS).expect("output");
    let readback = host.read_back(output_bytes).expect("readback");
    let timestamp_data = host.read_back(16).expect("timestamp readback");
    let mut query = None;
    // SAFETY: D3D12 copies the description and writes the query heap out pointer.
    unsafe {
        device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC {
            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0,
        }, &mut query).expect("timestamp heap");
    }
    let query: ID3D12QueryHeap = query.expect("timestamp heap");
    // SAFETY: the live Direct queue supports timestamps.
    let hz = unsafe { direct.GetTimestampFrequency().expect("timestamp frequency") };
    assert_ne!(hz, 0);

    let initial_triangles = triangles(false);
    let (vertices, vertex_cpu) = upload(host, &initial_triangles);
    let (fp16, _) = upload(host, &FP16_VERTICES);
    let (boxes, _) = upload(host, &AABBS);
    let rays = rays(bounds);
    let ray_words: Vec<_> = rays.iter().map(|ray| ray.words()).collect();
    let (ray_input, _) = upload(host, &ray_words);
    let vertex_va = address(&vertices);
    let geometry = std::array::from_fn::<_, 3, _>(|g| {
        D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION
                | if g == 1 { D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE } else { D3D12_RAYTRACING_GEOMETRY_FLAG_NONE },
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    VertexFormat: if g == 2 { DXGI_FORMAT_R16G16B16A16_FLOAT } else { DXGI_FORMAT_R32G32B32_FLOAT },
                    VertexCount: (PRIMITIVES[g] * 3) as u32,
                    VertexBuffer: if g == 2 {
                        D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: address(&fp16), StrideInBytes: 8 }
                    } else {
                        D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: vertex_va + (g * 108) as u64, StrideInBytes: 12 }
                    },
                    ..Default::default()
                },
            },
        }
    });
    let aabbs = [D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION,
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                AABBCount: 2, AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: address(&boxes), StrideInBytes: 24 },
            },
        },
    }];
    let triangles_blas = AccelerationStructure::new(&device, &inputs(&geometry));
    let procedural_blas = AccelerationStructure::new(&device, &inputs(&aabbs));
    let triangle_va = address(&triangles_blas.storage);
    let procedural_va = address(&procedural_blas.storage);
    let (_allocator, setup) = list(&host.device, D3D12_COMMAND_LIST_TYPE_COMPUTE);
    procedural_blas.record(&setup, inputs(&aabbs), false);
    let mut value = 1;
    issue(&compute, &setup, &fence, value);
    wait(&fence, value);
    let restored_blas = serialized_blas_roundtrip(host, &procedural_blas.storage, &direct, &fence, &mut value);
    let procedural_addresses = [procedural_va, address(&restored_blas)];
    let scene_for = |updated, top| {
        let mut scene = instances(updated);
        if top == 1 {
            scene[2].id = 197;
            scene[2].z += 0.25;
        }
        scene
    };
    let instance_uploads = std::array::from_fn::<_, 2, _>(|top| {
        upload(host, &instance_descs(&scene_for(false, top), triangle_va, procedural_addresses[top]))
    });
    let top_inputs = instance_uploads.each_ref().map(|(buffer, _)| D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE,
        NumDescs: 4, DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: address(buffer) },
    });
    let tlases = top_inputs.each_ref().map(|inputs| AccelerationStructure::new(&device, inputs));

    let mut mismatches = 0;
    for updated in [false, true] {
        let geometry_cpu = triangles(updated);
        if updated {
            write_upload(vertex_cpu, &geometry_cpu);
            for (top, (_, cpu)) in instance_uploads.iter().enumerate() {
                write_upload(*cpu, &instance_descs(&scene_for(updated, top), triangle_va, procedural_addresses[top]));
            }
        }
        let (_compute_allocator, build) = list(&host.device, D3D12_COMMAND_LIST_TYPE_COMPUTE);
        triangles_blas.record(&build, inputs(&geometry), updated);
        for (tlas, inputs) in tlases.iter().zip(top_inputs) {
            tlas.record(&build, inputs, updated);
        }
        value += 1;
        issue(&compute, &build, &fence, value);
        // SAFETY: Direct waits for the build covering the same AS generations
        // before any traversal. Both queues and all buffers stay alive.
        unsafe { direct.Wait(&fence, value).expect("cross-queue build dependency") };

        for (top, tlas) in tlases.iter().enumerate() {
            let tlas_va = address(&tlas.storage);
            let scene = scene_for(updated, top);
            for (&width, (root, state)) in widths.iter().zip(&pipelines) {
                let (_allocator, commands) = list(&host.device, D3D12_COMMAND_LIST_TYPE_DIRECT);
                // SAFETY: root buffers match the shader declaration and all resources are retained
                // until the fence. Timestamp and output are consumed only after CopyBufferRegion.
                unsafe {
                    commands.SetComputeRootSignature(root);
                    commands.SetPipelineState(state);
                    commands.SetComputeRootShaderResourceView(0, tlas_va);
                    commands.SetComputeRootShaderResourceView(1, address(&ray_input));
                    commands.SetComputeRootShaderResourceView(2, vertex_va);
                    commands.SetComputeRootUnorderedAccessView(3, address(&output));
                    commands.EndQuery(&query, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                    commands.Dispatch(GROUPS as u32, 1, 1);
                    commands.EndQuery(&query, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                    commands.ResolveQueryData(&query, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, timestamp_data.resource(), 0);
                    commands.ResourceBarrier(&[transition(&output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                    commands.CopyBufferRegion(readback.resource(), 0, &output, 0, output_bytes);
                    commands.ResourceBarrier(&[transition(&output, D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                }
                value += 1;
                issue(&direct, &commands, &fence, value);
                wait(&fence, value);
                // SAFETY: the waited GPU copy produced exactly the fixture's result records.
                let words = unsafe { std::slice::from_raw_parts(readback.data().cast::<[u32; WORDS]>(), rays.len()) };
                // SAFETY: exactly two resolved timestamps were copied and the queue has retired.
                let [start, end] = unsafe { timestamp_data.data().cast::<[u64; 2]>().read_unaligned() };
                let ns = end.checked_sub(start).expect("timestamp order") as f64 * 1.0e9 / hz as f64;
                let checked = std::panic::catch_unwind(|| check_readback(words, &rays, &geometry_cpu, &scene, width));
                let outcome = if checked.is_ok() { "matched" } else { "mismatch for" };
                mismatches += usize::from(checked.is_err());
                eprintln!("{adapter}: DXR oracle {outcome} {} rays, WaveGetLaneCount={}, TLAS={top}, AS update={updated}, GPU dispatch={ns:.0} ns",
                    rays.len(), words[0][21]);
            }
        }
    }
    assert_eq!(mismatches, 0, "DXR differential dispatches with readback mismatches");
}
