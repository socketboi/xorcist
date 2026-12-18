//! A DXIL vertex, pixel, compute or mesh shader under construction: the module,
//! the `dx.op` declarations it calls, its signatures and bound resources,
//! and the metadata and container that wrap it up (SM 6.6, validator 1.6).

use super::bitcode::{Attr, Md, Module, Ty, V};
use super::container::{self, Binding, Psv, SigElement};

/// Where the shader reads its user data: `b0` in this space.
pub const USER_DATA_SPACE: u32 = 0;
/// Where immediate samplers are bound: `s<n>` in this space.
pub const SAMPLER_SPACE: u32 = 0;
/// Where root CBVs and SRVs are bound: `b<root parameter index>` and
/// `t<root parameter index>` in this space.
pub const ROOT_CBV_SPACE: u32 = 1;

/// The root SRV `t<SLOT_STRIDES>` in [`ROOT_CBV_SPACE`] of a shader that
/// reads buffers through descriptors it picks from the view heap at an
/// index it computes (SM 6.6 dynamic resources): a raw buffer of
/// [`SLOT_STRIDES_COUNT`] dwords the host keeps, dword `i` the bytes per
/// element of the buffer view at heap slot `i` (0: none or not a buffer).
/// The console's descriptor holds that stride and its hardware multiplies
/// the element index by it; the program's code does not say it, and the
/// used-resource list only names what tables hold. A shader that has this
/// root SRV also tells the host that the buffer views of the whole heap
/// must be ready when it runs, not only those its tables name.
pub const SLOT_STRIDES: u8 = 255;
/// The same table of strides and format kinds as [`SLOT_STRIDES`], bound for
/// shaders that inspect native view metadata and prepare the referenced
/// backing through the descriptor tables or direct bindless admission.
/// Kept distinct from [`SLOT_STRIDES`] so the host binds the table without
/// running the full bindless heap buffer sweep.
pub const SLOT_TABLE_STRIDES: u8 = 252;
/// Root SRV of guest buffer addresses by resource-heap slot. The first
/// 64-bit entry holds the title slot count, followed by one address per
/// title slot and a zero address for an out-of-range index.
pub const SLOT_VIEW_ADDRESSES: u8 = 250;
/// Root SRV of the immutable texture descriptor snapshot.
pub const SLOT_SPARSE_TEXTURES: u8 = 249;
/// A row is [guest index * 2 + array bit with optional UINT bit, native slot, resource kind, generation].
pub const SPARSE_TEXTURE_KIND: u32 = 2;
pub const SPARSE_TEXTURE_ARRAY_KIND: u32 = 7;
pub const SPARSE_TEXTURE_CUBE_KIND: u32 = 5;
pub const SPARSE_TEXTURE_UINT: u32 = 1 << 7;
pub const SPARSE_TEXTURE_UINT_KEY: u32 = 1 << 30;
pub const SPARSE_TEXTURE_CUBE_KEY: u32 = 1 << 29;
/// A checked lookup reports the index in the low bits and its typed-null slot
/// plus one in the high bits. Zero remains neutral for the unsigned maximum.
pub const SPARSE_MISS_SHIFT: u32 = SPARSE_TEXTURE_CUBE_KEY.trailing_zeros() - 1;
/// A guarded draw reports an unresolved sparse texture descriptor through this UAV.
pub const SLOT_SPARSE_CHECK: u8 = 248;

/// Emit diagnostic stores of the exact sparse table row used by the shader.
pub fn sparse_provenance_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("XORCIST_SPARSE_PROVENANCE")
            .is_some_and(|value| !value.is_empty() && value != "0"))
    }
    #[cfg(not(feature = "diagnostics"))]
    { false }
}

struct SparseCheck {
    miss: V,
    encoded: V,
    provenance: Option<(V, V)>,
}
/// Entries in the contiguous guard range are float 2D, float array, UINT 2D and cube.
pub const SPARSE_GUARD_NULL_COUNT: u32 = 4;
/// Binary lifting needs this many steps to cover the snapshot row count.
pub const SPARSE_TEXTURE_BITS: u32 = 20;
/// The bits of a [`SLOT_STRIDES`] dword that hold the stride.
pub const VIEW_STRIDE_BITS: u32 = (1 << VIEW_COMPONENT_SHIFT) - 1;
/// A typed UAV's component count, with four encoded as zero.
pub const VIEW_COMPONENT_SHIFT: u32 = 28;
/// In a [`SLOT_STRIDES`] dword: a typed view of an integer format
/// (`UINT` or `SINT`), whose 16-bit typed accesses (`_d16`) pass bits.
/// (After Xorcist 4243a96a.)
pub const VIEW_INTEGER: u32 = 1 << 31;
/// With [`VIEW_INTEGER`]: a signed (`SINT`) format.
pub const VIEW_SIGNED: u32 = 1 << 30;
/// A canonical Gen9 null 1D record. A formatted buffer read of the record
/// returns zero. This word has the signed bit without the integer bit or a stride.
pub const VIEW_NULL_1D: u32 = VIEW_SIGNED;
/// Dwords of the [`SLOT_STRIDES`] buffer: heap indices are clamped to it.
pub const SLOT_STRIDES_COUNT: u32 = 1 << 21;

/// Title memory by address (`resource::MEMORY`): console code reads and
/// writes through raw 40-bit addresses it takes from root constants,
/// descriptors and other memory (the ray-tracing structure builder and the
/// programs that walk its structures). The host keeps copies of the title
/// memory shaders use; a shader with such an access finds the copy by the
/// address:
///
/// - the root SRV `t<SLOT_MEMORY>` in [`ROOT_CBV_SPACE`] is a directory of
///   [`MEMORY_PAGES`] entries of two dwords, one per 64 KiB of title
///   address space: the number of the host copy holding that page (0: none
///   yet; with [`MEMORY_READ_ONLY`]: stores there are dropped) and the page's
///   byte offset in that copy;
/// - copy `n` is the raw buffer view at view-heap slot `base + n`, `base`
///   the user-data dword of kind [`USER_MEMORY_BASE`]; slot `base` itself
///   reads zeros and drops writes;
/// - the root UAV `u<SLOT_FAULTS>` takes the page numbers of accesses that
///   found no copy ([`MEMORY_FAULTS`] dwords, dword 0 a sink), which the
///   host reads afterwards to make those copies for the frames to come.
pub const SLOT_MEMORY: u8 = 254;
/// See [`SLOT_MEMORY`].
pub const SLOT_FAULTS: u8 = 253;
/// With `XORCIST_SAMPLED_MARKS=1`: the root UAV `u<SLOT_SAMPLED>` in
/// [`ROOT_CBV_SPACE`], one bit per view heap slot ([`SAMPLED_MARKS`]
/// dwords), set by every texture read or sample through a slot picked from
/// the heap. The host reads from it which of the textures shaders pick by
/// index they use.
pub const SLOT_SAMPLED: u8 = 251;
/// Dwords of the [`SLOT_SAMPLED`] buffer: a bit for each of 2^22 slots
/// (the largest host view heap, raw twins included).
pub const SAMPLED_MARKS: u32 = 1 << 17;
/// Root UAV `u<SLOT_MEET>`: three dwords the face-relocation compute adds to,
/// meetings, wait iterations and wait atomics. Ours, not the title's.
pub const SLOT_MEET: u8 = 252;

/// The root UAV `u<SLOT_PAIR_MISSES>` in [`ROOT_CBV_SPACE`]: where the two
/// host waves of a console wave note a meeting that ran out (one half waited
/// its bound for the other, `lower/pair.rs`). [`PAIR_MISS_ENTRIES`] pairs of
/// dwords: a program's key ([`program_key`] of its container) at entry
/// `key % PAIR_MISS_ENTRIES`, then the number of waves that ran out. The host
/// reads it back and names the programs in its frame log.
pub const SLOT_PAIR_MISSES: u8 = 250;
/// First root SRV `t<n>` in [`ROOT_CBV_SPACE`] of the hardware ray-tracing
/// acceleration structures (`XORCIST_HW_RT=1`, `rayquery.rs`): a console
/// traversal loop lifted to a DXR 1.1 `RayQuery` reads its top-level
/// structure through a root `RaytracingAccelerationStructure` SRV here, which
/// the host binds to the host structure it built for the console one the
/// title's descriptor names. Twelve slots, `t230..=t241`: below our own root
/// views (250 and up), above any title root parameter.
/// (Ported from Leslie-d-a's hardware RT fork 570a7f7c; original by
/// dakisback2's Linux fork 85b0b11b, which used `t240..=t251`.)
pub const SLOT_TLAS_BASE: u8 = 230;
/// Last root SRV slot of [`SLOT_TLAS_BASE`]'s range.
pub const SLOT_TLAS_MAX: u8 = 241;

/// Entries of the [`SLOT_PAIR_MISSES`] buffer (two dwords each).
pub const PAIR_MISS_ENTRIES: u32 = 256;

/// The 32-bit key a translated program notes in [`SLOT_PAIR_MISSES`] by: the
/// FNV-1a hash of its container's bytes, which the host computes the same way
/// for the containers it translates.
pub fn program_key(container: &[u8]) -> u32 {
    container
        .iter()
        .fold(0x811C_9DC5u32, |h, &b| (h ^ u32::from(b)).wrapping_mul(0x0100_0193))
}

/// Entries of the [`SLOT_MEMORY`] directory: title addresses below 128 GiB.
pub const MEMORY_PAGES: u32 = 1 << 21;
/// In a directory entry's first dword: shaders do not store there by address
/// (a title buffer the structure builder has not been given to write).
pub const MEMORY_READ_ONLY: u32 = 1 << 31;
/// Dwords of the [`SLOT_FAULTS`] buffer.
pub const MEMORY_FAULTS: u32 = 4096;
/// `RootType::Other` code of a user-data dword the host computes: the view
/// heap slot of the memory copies' views ([`SLOT_MEMORY`]).
pub const USER_MEMORY_BASE: u32 = 0x100;
/// `RootType::Other` code of a user-data dword the host computes: the low
/// 32 bits of the title address of the buffer view at dword `dword` of the
/// descriptor table of root parameter `slot`; [`USER_VIEW_ADDRESS`] + 1:
/// its bits from 32 up. (Console code reads the address out of a buffer
/// descriptor and uses it as a pointer.)
pub const USER_VIEW_ADDRESS: u32 = 0x101;
/// `RootType::Other` code of a user-data dword the host computes: the
/// bytes (0 to 15) by which the raw view the host binds for the root view
/// of root parameter `slot` begins before the title's address. A raw view
/// begins on 16 bytes of its host buffer; the console's root views begin
/// anywhere (the structure builder's counters sit at addresses ending in
/// 4 and c). The shader adds the dword to every byte offset through that
/// view. Asked for every root UAV.
pub const USER_VIEW_BIAS: u32 = 0x103;
/// `RootType::Other` code of a user-data dword the host computes: the low
/// 32 bits of the title address in the root view of root parameter `slot`;
/// [`USER_ROOT_ADDRESS`] + 1: its bits from 32 up. Programs with a spilled
/// user-data table (the ray-tracing structure builder's) reach what their
/// root views name as title memory by address ([`SLOT_MEMORY`]): a root view
/// has no size, and the host's copy of what it names may end in the middle of
/// it (a structure of megabytes crosses the 4 MiB windows).
pub const USER_ROOT_ADDRESS: u32 = 0x104;
/// `RootType::Other` code of a user-data dword the host sets at a dispatch
/// counted in threads (the console's `DispatchX`): how many of the threads
/// numbered along X run (0: all of every group). The metadata's `dword` is
/// the group's width. Asked for by the structure builder's programs
/// ([`crate::spill::is_spilled`]).
pub const USER_DISPATCH_THREADS_X: u32 = 0x106;
/// `RootType::Other` code of a user-data dword the host sets at a draw of a
/// pixel program translated for the console's sample mask
/// ([`super::with_pixel_mask`]): bit `i` set when pixel `i` of each 2x2 quad
/// is drawn (`i` = x & 1 | (y & 1) << 1 in render-target pixels). The
/// console's `OMSetSampleMaskX` gives 16 sample bits a pixel; a host target of
/// one sample keeps a pixel when its sample 0 bit is set.
pub const USER_PIXEL_MASK: u32 = 0x108;

/// `ShaderFlags` bits (metadata) and their `SFI0` feature bits.
pub(crate) mod flags {
    /// ForceEarlyDepthStencil: HLSL's `[earlydepthstencil]` (no `SFI0` bit).
    pub const EARLY_DEPTH_STENCIL: u64 = 1 << 3;
    pub const RAW_BUFFERS: u64 = 1 << 4;
    pub const DOUBLES: u64 = 1 << 2;
    pub const STENCIL_REF: u64 = 1 << 11;
    pub const TYPED_UAV_LOADS: u64 = 1 << 13;
    /// Unordered views in a vertex, geometry or mesh program.
    pub const UAVS_EVERY_STAGE: u64 = 1 << 16;
    pub const ROVS: u64 = 1 << 18;
    pub const WAVE_OPS: u64 = 1 << 19;
    pub const BARYCENTRICS: u64 = 1 << 22;
    pub const INT64: u64 = 1 << 20;
    /// DXR 1.1 inline ray tracing (`RayQuery`), `ShaderFlags` bit 25 (`SFI0` `0x10_0000`).
    pub const RAYTRACING_TIER_1_1: u64 = 1 << 25;
    pub const ATOMIC_TYPED64: u64 = 1 << 27;
    pub const ATOMIC_HEAP64: u64 = 1 << 32;
    pub const RESOURCE_HEAP: u64 = 1 << 30;
    pub const SAMPLER_HEAP: u64 = 1 << 31;
}

/// DXIL `dx.op.rayQuery_*` opcodes (SM 6.5/6.6, DXR 1.1).
/// (Ported from Leslie-d-a's hardware RT fork 570a7f7c; original by dakisback2 85b0b11b.)
#[allow(dead_code)]
pub(crate) mod rq_op {
    pub const ALLOCATE: u32 = 178;
    pub const TRACE_INLINE: u32 = 179;
    pub const PROCEED: u32 = 180;
    pub const ABORT: u32 = 181;
    pub const COMMIT_NON_OPAQUE_TRIANGLE: u32 = 182;
    pub const COMMITTED_STATUS: u32 = 184;
    pub const CANDIDATE_TYPE: u32 = 185;
    pub const CANDIDATE_OBJ_TO_WORLD_3X4: u32 = 186;
    pub const COMMITTED_OBJ_TO_WORLD_3X4: u32 = 187;
    pub const CANDIDATE_WORLD_TO_OBJ_3X4: u32 = 188;
    pub const COMMITTED_WORLD_TO_OBJ_3X4: u32 = 189;
    pub const CANDIDATE_TRIANGLE_FRONT_FACE: u32 = 191;
    pub const COMMITTED_TRIANGLE_FRONT_FACE: u32 = 192;
    pub const CANDIDATE_TRIANGLE_BARYCENTRICS: u32 = 193;
    pub const COMMITTED_TRIANGLE_BARYCENTRICS: u32 = 194;
    pub const RAY_FLAGS: u32 = 195;
    pub const WORLD_RAY_ORIGIN: u32 = 196;
    pub const WORLD_RAY_DIR: u32 = 197;
    pub const RAY_T_MIN: u32 = 198;
    pub const CANDIDATE_TRIANGLE_RAY_T: u32 = 199;
    pub const COMMITTED_RAY_T: u32 = 200;
    pub const CANDIDATE_INSTANCE_INDEX: u32 = 201;
    pub const CANDIDATE_INSTANCE_ID: u32 = 202;
    pub const CANDIDATE_GEOMETRY_INDEX: u32 = 203;
    pub const CANDIDATE_PRIMITIVE_INDEX: u32 = 204;
    pub const CANDIDATE_OBJECT_RAY_ORIGIN: u32 = 205;
    pub const CANDIDATE_OBJECT_RAY_DIR: u32 = 206;
    pub const COMMITTED_INSTANCE_INDEX: u32 = 207;
    pub const COMMITTED_INSTANCE_ID: u32 = 208;
    pub const COMMITTED_GEOMETRY_INDEX: u32 = 209;
    pub const COMMITTED_PRIMITIVE_INDEX: u32 = 210;
    pub const COMMITTED_OBJECT_RAY_ORIGIN: u32 = 211;
    pub const COMMITTED_OBJECT_RAY_DIR: u32 = 212;
    pub const CANDIDATE_INSTANCE_CONTRIBUTION: u32 = 214;
    pub const COMMITTED_INSTANCE_CONTRIBUTION: u32 = 215;
}

pub(crate) struct Types {
    pub void: Ty,
    pub i1: Ty,
    pub i32: Ty,
    pub f32: Ty,
    pub handle: Ty,
    pub props: Ty,
    pub bind: Ty,
    pub cbuf_ret: Ty,
    pub res_ret: Ty,
}

/// What a mesh shader declares beyond its thread-group size.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mesh {
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
}

/// What a geometry shader declares: triangles in, triangle strips out on
/// stream 0, one instance.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Geometry {
    pub max_vertices: u32,
}

/// The null slot every host view heap keeps at its end (0: no limit). Shaders translated while
/// it is set read that slot for any view index at or past it. A read past a heap's end is
/// undefined: a host that caps its heap (NVIDIA at 1 000 000 views; a retail game's heap is
/// larger) hung its GPU (GPU-based validation: "descriptor heap index out of bounds"), and AMD
/// RDNA3 took a page fault and removed the device.
static VIEW_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// See [`VIEW_LIMIT`]: `null_slot` is the last slot of the host's view heap, kept null.
pub fn set_view_heap_limit(null_slot: u32) {
    VIEW_LIMIT.store(null_slot, std::sync::atomic::Ordering::Relaxed);
}

/// See [`VIEW_LIMIT`]: the null slot shaders translated now clamp view indices to (0: none).
pub fn view_heap_limit() -> u32 {
    VIEW_LIMIT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Where the host's raw twins of its buffer views start in its view heaps (0: there are none).
///
/// A buffer a shader picks from the heap by an index it computes is read as raw bytes whatever
/// view the title has there, and the index comes from data: a record of a mesh long gone, a list
/// entry nothing wrote. On AMD a raw load through a view that is not raw (typed, structured, a
/// constant buffer's) has no end: it reads whatever lies there, up to 4 GiB on, and loses the
/// device where nothing does; and a texture's descriptor read as a buffer's is a wild address.
/// So the host keeps, for slot `i`, a raw view of the same bytes at this place + `i` (a constant
/// buffer view of a constant buffer in a title slot, a null raw view of everything else), and
/// shaders translated while this is set read picked buffers there, and tables' buffers that they
/// read as raw bytes.
/// A power of two above every slot index.
static RAW_VIEWS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[cfg(test)]
thread_local! {
    /// For a test's thread alone.
    pub(crate) static RAW_VIEWS_HERE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// See [`RAW_VIEWS`].
pub fn set_raw_views(first: u32) {
    debug_assert!(first == 0 || first.is_power_of_two());
    RAW_VIEWS.store(first, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    /// For a test's thread alone: [`constants_raw`].
    pub(crate) static CONSTANTS_RAW_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Renderer port 5 (`XORCIST_PORT_CBV=1`; off by default): constant buffers are read as raw
/// bytes, a table's through the raw twin of its slot ([`raw_views`]), a root one as a root SRV,
/// so the host can give the card the title's bytes where they are (16-byte aligned, which a
/// constant buffer view cannot take) instead of a copy made at every submission. The host's
/// views must follow: the twin of every constant buffer's slot a raw view of its bytes. Part of
/// the translation: the shader cache keys on the switch.
pub fn constants_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = CONSTANTS_RAW_HERE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XORCIST_PORT_CBV").is_ok_and(|v| v.trim() == "1"))
}

/// See [`RAW_VIEWS`]: where shaders translated now read the buffers they pick (0: in place).
pub fn raw_views() -> u32 {
    #[cfg(test)]
    if let Some(first) = RAW_VIEWS_HERE.get() {
        return first;
    }
    RAW_VIEWS.load(std::sync::atomic::Ordering::Relaxed)
}

pub(super) struct RootBindings {
    pub cbvs: Vec<u8>,
    pub srvs: Vec<u8>,
    pub uavs: Vec<u8>,
}

pub(crate) struct Shader {
    pub m: Module,
    pub t: Types,
    pub pixel: bool,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    /// A mesh shader's per-primitive outputs.
    pub prims: Vec<SigElement>,
    /// A mesh shader (`threads` is its thread-group size).
    pub mesh: Option<Mesh>,
    /// A geometry shader (the rectangle stage, `rect.rs`); `pixel` is false.
    pub geometry: Option<Geometry>,
    /// Dwords of user data the shader reads (0: no user-data buffer).
    pub user_data: u32,
    /// Immediate samplers, bound as `s0..` in [`SAMPLER_SPACE`].
    pub samplers: u32,
    /// Bit n: immediate sampler n is a comparison sampler.
    pub cmp_samplers: u64,
    /// Root CBVs read, by root parameter index, with their handles.
    pub root_cbvs: Vec<(u8, V)>,
    /// Root SRVs (raw buffers) read, likewise.
    pub root_srvs: Vec<(u8, V)>,
    /// Root UAVs (raw buffers) read or written, likewise.
    pub root_uavs: Vec<(u8, V)>,
    /// Root `RaytracingAccelerationStructure` SRVs ([`SLOT_TLAS_BASE`]), likewise.
    pub root_tlas: Vec<(u8, V)>,
    pub flags: u64,
    /// Heap handles made with a non-uniform index.
    pub nonuniform_handles: u32,
    /// Whether any descriptor-heap UAV handle (`props.0 & 0x1000 != 0`) was created.
    pub has_heap_uav: bool,
    /// A compute shader with this thread-group size.
    pub threads: Option<[u32; 3]>,
    /// The wave size a compute shader requires (`WaveSize`).
    pub wave_size: Option<u32>,
    /// Thread-group shared memory, in dwords.
    pub lds_dwords: u32,
    /// Of those, the program's own (the first ones; ours follow).
    pub title_lds_dwords: u32,
    lds: Option<V>,
    main: V,
    pub entry: usize,
}

impl Shader {
    pub fn new(pixel: bool) -> Self {
        let mut m = Module::default();
        let void = m.void();
        let i1 = m.int(1);
        let i8 = m.int(8);
        let i32 = m.int(32);
        let f32 = m.float();
        let i8p = m.ptr(i8);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32, i32]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32, i32, i32, i8]);
        let cbuf_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32, i32, i32, i32]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32, f32, f32, f32, i32]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let main = m.function("main", main_ty, None, true);
        let entry = m.new_block();
        Shader {
            m,
            t: Types {
                void,
                i1,
                i32,
                f32,
                handle,
                props,
                bind,
                cbuf_ret,
                res_ret,
            },
            pixel,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh: None,
            geometry: None,
            user_data: 0,
            samplers: 0,
            cmp_samplers: 0,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_tlas: Vec::new(),
            flags: 0,
            nonuniform_handles: 0,
            has_heap_uav: false,
            threads: None,
            wave_size: None,
            lds_dwords: 0,
            title_lds_dwords: 0,
            lds: None,
            main,
            entry,
        }
    }

    /// The thread-group shared memory: `[lds_dwords x i32]` in address
    /// space 3.
    pub fn lds(&mut self) -> V {
        if let Some(g) = self.lds {
            return g;
        }
        let arr = self.m.array(self.lds_dwords, self.t.i32);
        let g = self.m.global("lds", arr, 3);
        self.lds = Some(g);
        g
    }

    /// Calls `dx.op.<name>` (class and overload) with `opcode` and `args`.
    pub fn op(
        &mut self,
        block: usize,
        name: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        let mut params = vec![self.t.i32];
        params.extend(args.iter().map(|&a| self.m.type_of(a)));
        let fty = self.m.func_ty(ret, params);
        self.m.ptr(fty);
        let f = self
            .m
            .function(&format!("dx.op.{name}"), fty, Some(attr), false);
        let mut all = vec![self.m.i32(opcode)];
        all.extend(args);
        self.m.call(block, f, all)
    }

    /// The handle of the user-data constant buffer, made in the entry block.
    pub fn user_data_handle(&mut self) -> V {
        let bind = [
            self.m.i32(0),
            self.m.i32(0),
            self.m.i32(USER_DATA_SPACE),
            self.m.i8(2), // CBV
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let block = self.entry;
        let (i, f) = (self.m.i32(0), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        // The size is known in `finish`, which fixes this placeholder.
        self.annotate(block, h, 13, u32::MAX)
    }

    /// The handle of the root CBV of root parameter `slot`, made in the
    /// entry block.
    pub fn root_cbv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_cbvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(2)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 13, 65536);
        self.root_cbvs.push((slot, h));
        h
    }

    /// The handle of the root SRV (a raw buffer) of root parameter `slot`.
    pub fn root_srv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_srvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_srvs.push((slot, h));
        h
    }

    /// The handle of a root `RaytracingAccelerationStructure` SRV at `t<slot>`
    /// in [`ROOT_CBV_SPACE`], made in the entry block.
    pub fn root_tlas_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_tlas.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        // DXIL ResourceKind::RTAccelerationStructure = 16, props1 = 0.
        let h = self.annotate(block, h, 16, 0);
        self.root_tlas.push((slot, h));
        h
    }

    /// Allocates a DXR 1.1 `RayQuery` handle (`dx.op.allocateRayQuery`).
    pub fn allocate_ray_query(&mut self, block: usize, const_ray_flags: u32) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let f = self.m.i32(const_ray_flags);
        let i32t = self.t.i32;
        self.op(block, "allocateRayQuery", Attr::NoUnwind, i32t, rq_op::ALLOCATE, &[f])
    }

    /// Starts an inline ray traversal (`dx.op.rayQuery_TraceRayInline`).
    #[allow(clippy::too_many_arguments)]
    pub fn ray_query_trace_inline(
        &mut self,
        block: usize,
        rq: V,
        tlas: V,
        ray_flags: V,
        instance_mask: V,
        origin: [V; 3],
        tmin: V,
        dir: [V; 3],
        tmax: V,
    ) {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let void = self.t.void;
        self.op(
            block,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            void,
            rq_op::TRACE_INLINE,
            &[
                rq,
                tlas,
                ray_flags,
                instance_mask,
                origin[0],
                origin[1],
                origin[2],
                tmin,
                dir[0],
                dir[1],
                dir[2],
                tmax,
            ],
        );
    }

    /// Advances an inline ray query (`dx.op.rayQuery_Proceed.i1`); returns `i1`.
    pub fn ray_query_proceed(&mut self, block: usize, rq: V) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let i1t = self.t.i1;
        self.op(block, "rayQuery_Proceed.i1", Attr::NoUnwind, i1t, rq_op::PROCEED, &[rq])
    }

    /// Aborts traversal (`dx.op.rayQuery_Abort`).
    pub fn ray_query_abort(&mut self, block: usize, rq: V) {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let void = self.t.void;
        self.op(block, "rayQuery_Abort", Attr::NoUnwind, void, rq_op::ABORT, &[rq]);
    }

    /// Commits the current non-opaque triangle candidate (`dx.op.rayQuery_CommitNonOpaqueTriangleHit`).
    pub fn ray_query_commit_non_opaque(&mut self, block: usize, rq: V) {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let void = self.t.void;
        self.op(
            block,
            "rayQuery_CommitNonOpaqueTriangleHit",
            Attr::NoUnwind,
            void,
            rq_op::COMMIT_NON_OPAQUE_TRIANGLE,
            &[rq],
        );
    }

    /// Scalar `i32` state getter (`dx.op.rayQuery_StateScalar.i32`).
    pub fn ray_query_state_i32(&mut self, block: usize, rq: V, opcode: u32) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let i32t = self.t.i32;
        self.op(block, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, opcode, &[rq])
    }

    /// Scalar `i1` state getter (`dx.op.rayQuery_StateScalar.i1`).
    pub fn ray_query_state_i1(&mut self, block: usize, rq: V, opcode: u32) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let i1t = self.t.i1;
        self.op(block, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1t, opcode, &[rq])
    }

    /// Scalar `f32` state getter (`dx.op.rayQuery_StateScalar.f32`).
    pub fn ray_query_state_f32(&mut self, block: usize, rq: V, opcode: u32) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let f32t = self.t.f32;
        self.op(block, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, opcode, &[rq])
    }

    /// Vector `f32` component state getter (`dx.op.rayQuery_StateVector.f32`).
    pub fn ray_query_state_vec_f32(&mut self, block: usize, rq: V, opcode: u32, comp: u8) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let f32t = self.t.f32;
        let c = self.m.i8(comp);
        self.op(block, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, opcode, &[rq, c])
    }

    /// Matrix `f32` (3x4) element state getter (`dx.op.rayQuery_StateMatrix.f32`).
    pub fn ray_query_state_matrix_f32(
        &mut self,
        block: usize,
        rq: V,
        opcode: u32,
        row: u8,
        col: u8,
    ) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let f32t = self.t.f32;
        let r = self.m.i32(u32::from(row));
        let c = self.m.i8(col);
        self.op(block, "rayQuery_StateMatrix.f32", Attr::ReadOnly, f32t, opcode, &[rq, r, c])
    }

    /// The handle of the root UAV (a raw buffer) of root parameter `slot`:
    /// `u<slot>` in [`ROOT_CBV_SPACE`].
    pub fn root_uav_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_uavs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(1)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11 | 0x1000, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_uavs.push((slot, h));
        h
    }

    /// The handle of immediate sampler `n` (a comparison sampler when its
    /// bit in `cmp_samplers` is set).
    pub fn sampler_handle(&mut self, block: usize, n: u32) -> V {
        let bind = [
            self.m.i32(n),
            self.m.i32(n),
            self.m.i32(SAMPLER_SPACE),
            self.m.i8(3), // sampler
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let (i, f) = (self.m.i32(n), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        let cmp = if self.cmp_samplers >> n & 1 != 0 {
            0x8000
        } else {
            0
        };
        self.annotate(block, h, 14 | cmp, 0)
    }

    pub fn annotate(&mut self, block: usize, h: V, props0: u32, props1: u32) -> V {
        let p = [self.m.i32(props0), self.m.i32(props1)];
        let p = self.m.aggregate(self.t.props, &p);
        self.op(
            block,
            "annotateHandle",
            Attr::ReadNone,
            self.t.handle,
            216,
            &[h, p],
        )
    }

    /// A descriptor heap handle, annotated with `props`; `nonuniform` when
    /// the index may differ between lanes (`NonUniformResourceIndex`).
    pub fn heap_handle(
        &mut self,
        block: usize,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
    ) -> V {
        self.heap_handle_at(block, index, sampler, nonuniform, props, false)
    }

    /// [`Shader::heap_handle`]; `bounded`: the index is inside the host's heap already
    /// ([`raw_views`]).
    pub fn heap_handle_at(
        &mut self,
        block: usize,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
        bounded: bool,
    ) -> V {
        // a view index past the host heap (`set_view_heap_limit`) reads its null slot instead
        // (the raw twins of buffer views lie past it: such an index comes bounded)
        let limit = if bounded { 0 } else { VIEW_LIMIT.load(std::sync::atomic::Ordering::Relaxed) };
        // (as `dx.op.binary` UMin: a compare and select emitted here made the bitcode invalid)
        let index = if !sampler && limit != 0 {
            let null = self.m.i32(limit);
            let i32t = self.t.i32;
            let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[index, null]);
            self.m.tag(v, super::bitcode::Tag::Clamp);
            v
        } else if sampler {
            // A sampler heap has at most 2,048 samplers on any host: an
            // index past that (a number read from memory the host has not
            // got yet) stays inside the largest heap there is.
            // shortcut: not the bound heap's own count, which a title
            // heap smaller than 2,048 would need.
            let last = self.m.i32(2047);
            let i32t = self.t.i32;
            let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[index, last]);
            self.m.tag(v, super::bitcode::Tag::Clamp);
            v
        } else {
            index
        };
        self.flags |= if sampler {
            flags::SAMPLER_HEAP
        } else {
            flags::RESOURCE_HEAP
        };
        if !sampler && props.0 & 0x1000 != 0 {
            self.has_heap_uav = true;
        }
        self.nonuniform_handles += u32::from(nonuniform);
        let (s, n) = (self.m.bool(sampler), self.m.bool(nonuniform));
        let h = self.op(
            block,
            "createHandleFromHeap",
            Attr::ReadNone,
            self.t.handle,
            218,
            &[index, s, n],
        );
        self.annotate(block, h, props.0, props.1)
    }

    pub(super) fn prepare_sparse_textures(&mut self) {
        let compute = self.threads.is_some() && self.mesh.is_none();
        if compute || self.root_srvs.iter().any(|&(slot, _)| slot == SLOT_SPARSE_TEXTURES) { return }
        let mut handles = self.m.sparse_texture_handles(self.pixel);
        if handles.is_empty() { return }
        self.m.type_packed_sparse_texture_loads(&mut handles);
        let first = self.m.block_length(self.entry);
        let table = self.root_srv_handle(SLOT_SPARSE_TEXTURES);
        let check = self.pixel.then(|| self.root_uav_handle(SLOT_SPARSE_CHECK));
        self.m.move_new_instructions(self.entry, first, None);
        // Keep the guest control flow around each lookup. Splitting these
        // blocks for a conditional atomic crashed the Radeon PSO compiler
        // on a linked mesh/pixel pipeline that WARP compiled.
        for (block, handle, index, kind) in handles.into_iter().rev() {
            let first = self.m.block_length(block);
            let (native, evidence) = self.sparse_texture_index(block, table, index, kind, check.is_some());
            if let Some(SparseCheck { miss, encoded, provenance }) = evidence
                && let Some(check) = check
            {
                let zero = self.m.i32(0);
                let undef = self.m.undef(self.t.i32);
                // Zero is neutral for unsigned max. Hits and unarmed
                // lookups leave the status alone. Concurrent misses retain
                // one encoded index, with the out-of-range sentinel first.
                let candidate = self.m.select(block, miss, encoded, zero);
                let umax = self.m.i32(7);
                self.op(block, "atomicBinOp.i32", Attr::NoUnwind, self.t.i32, 78,
                    &[check, umax, zero, undef, undef, candidate]);
                if let Some((offset, generation)) = provenance {
                    let or = self.m.i32(2);
                    self.op(block, "atomicBinOp.i32", Attr::NoUnwind, self.t.i32, 78,
                        &[check, or, offset, undef, undef, generation]);
                }
            }
            self.m.move_new_instructions(block, first, Some(handle));
            self.m.set_sparse_texture_index(handle, native);
        }
    }

    fn sparse_texture_index(&mut self, block: usize, table: V, index: V, kind: u32, checked: bool) -> (V, Option<SparseCheck>) {
        use super::bitcode::{Bin, Cast, pred};
        let zero = self.m.i32(0);
        let four = self.m.i32(4);
        let one = self.m.i32(1);
        let undef = self.m.undef(self.t.i32);
        let mask = self.m.i8(15);
        let key_mask = self.m.i8(1);
        let slot_mask = self.m.i8(2);
        let key = self.m.bin(block, Bin::Shl, index, one);
        let tag = if kind == SPARSE_TEXTURE_CUBE_KIND { SPARSE_TEXTURE_CUBE_KEY }
            else if kind & SPARSE_TEXTURE_UINT != 0 { SPARSE_TEXTURE_UINT_KEY }
            else { u32::from(kind == SPARSE_TEXTURE_ARRAY_KIND) };
        let key = if tag != 0 {
            let tag = self.m.i32(tag);
            self.m.bin(block, Bin::Or, key, tag)
        } else { key };
        let count_row = self.op(block, "rawBufferLoad.f32", Attr::ReadOnly, self.t.res_ret,
            139, &[table, zero, undef, mask, four]);
        let word = |s: &mut Self, row, field| {
            let value = s.m.extract(block, row, field);
            s.m.cast(block, Cast::Bitcast, value, s.t.i32)
        };
        let count = word(self, count_row, 0);
        // Header, sorted rows, then a UINT_MAX sentinel. Every probe is
        // clamped to the sentinel, including when the table is empty.
        let mut first = zero;
        for bit in (0..SPARSE_TEXTURE_BITS).rev() {
            let step = self.m.i32(1 << bit);
            let probe = self.m.bin(block, Bin::Add, first, step);
            let last = self.m.bin(block, Bin::Add, count, one);
            let row = self.op(block, "binary.i32", Attr::ReadNone, self.t.i32, 40, &[probe, last]);
            let byte = self.m.bin(block, Bin::Shl, row, four);
            let row = self.op(block, "rawBufferLoad.f32", Attr::ReadOnly, self.t.res_ret,
                139, &[table, byte, undef, key_mask, four]);
            let row_key = word(self, row, 0);
            let before = self.m.cmp(block, pred::IULT, row_key, key);
            first = self.m.select(block, before, probe, first);
        }
        let row_index = self.m.bin(block, Bin::Add, first, one);
        let byte = self.m.bin(block, Bin::Shl, row_index, four);
        let trace = checked && sparse_provenance_on();
        let row_mask = if trace { self.m.i8(15) } else if checked { self.m.i8(3) } else { slot_mask };
        let row = self.op(block, "rawBufferLoad.f32", Attr::ReadOnly, self.t.res_ret,
            139, &[table, byte, undef, row_mask, four]);
        let slot = word(self, row, 1);
        // An empty header selects ordinary heap indexing. Cube uses the
        // sparse table only inside a checked selector continuation.
        let enabled = self.m.cmp(block, pred::NE, count, zero);
        let unchecked = if kind == SPARSE_TEXTURE_CUBE_KIND { index }
            else { self.m.select(block, enabled, slot, index) };
        if checked {
            let flags = word(self, count_row, 2);
            let armed = self.m.cmp(block, pred::NE, flags, zero);
            let row_key = word(self, row, 0);
            let same_key = self.m.cmp(block, pred::EQ, row_key, key);
            let limit = self.m.i32(1 << SPARSE_MISS_SHIFT);
            let in_range = self.m.cmp(block, pred::IULT, index, limit);
            let found = self.m.bin(block, Bin::And, same_key, in_range);
            let false_value = self.m.bool(false);
            let missing = self.m.cmp(block, pred::EQ, found, false_value);
            let miss = self.m.bin(block, Bin::And, armed, missing);
            let null_base = word(self, count_row, 1);
            let displacement = match kind {
                SPARSE_TEXTURE_CUBE_KIND => 3,
                SPARSE_TEXTURE_ARRAY_KIND => 1,
                _ => if kind & SPARSE_TEXTURE_UINT != 0 { 2 } else { 0 },
            };
            let tag = self.m.i32((displacement + 1) << SPARSE_MISS_SHIFT);
            let displacement = self.m.i32(displacement);
            let null = self.m.bin(block, Bin::Add, null_base, displacement);
            let selected = self.m.select(block, found, slot, null);
            let index_or_slot = self.m.select(block, armed, selected, unchecked);
            let encoded = self.m.bin(block, Bin::Or, index, tag);
            let out_of_range = self.m.i32(u32::MAX);
            let encoded = self.m.select(block, in_range, encoded, out_of_range);
            let provenance = trace.then(|| {
                let bit = self.m.i32(2);
                let enabled = self.m.bin(block, Bin::And, flags, bit);
                let enabled = self.m.cmp(block, pred::NE, enabled, zero);
                let observed = self.m.bin(block, Bin::And, found, enabled);
                let generation = word(self, row, 3);
                // Word zero holds the miss status and is always resident.
                // An unarmed lookup or miss ORs zero into that same word.
                let offset = self.m.bin(block, Bin::Shl, row_index, bit);
                (self.m.select(block, observed, offset, zero), self.m.select(block, observed, generation, zero))
            });
            return (index_or_slot, Some(SparseCheck { miss, encoded, provenance }));
        }
        (unchecked, None)
    }

    /// The finished container.
    pub fn finish(self) -> Vec<u8> {
        self.finish_with_sparse(false).0
    }

    pub(super) fn finish_with_sparse(mut self, sparse: bool) -> (Vec<u8>, RootBindings) {
        if self.pixel {
            // Reading a per-vertex value with attributeAtVertex needs a
            // constant input, even when the source declaration was smooth.
            // D3D requires all components packed into the same register to
            // share a mode, including the ones the shader never reads.
            for index in 0..self.inputs.len() {
                let unused = &self.inputs[index];
                if unused.kind != 0 || unused.usage != 0 || unused.row.is_none() {
                    continue;
                }
                let mut modes = self.inputs.iter()
                    .filter(|e| e.row == unused.row && e.usage != 0)
                    .map(|e| e.interp);
                if let Some(mode) = modes.next()
                    && (mode == 1 || unused.comp == 9)
                    && modes.all(|other| other == mode)
                {
                    self.inputs[index].interp = mode;
                }
            }
        }
        let ud_size = (self.user_data * 4).next_multiple_of(16);
        self.fix_user_data_size(ud_size);
        // The clean-up, before anything is declared about the code: a
        // feature whose last use it removed must not be declared (the
        // validator compares the flags with what the code uses).
        let passes = super::shader_opt() & super::bitcode::opt::MODULE;
        if passes != 0 {
            self.m.optimise(passes);
            let used = self.m.usage();
            for (flag, used) in [
                (flags::ROVS, used.rovs),
                (flags::WAVE_OPS, used.wave_ops),
                (flags::INT64, used.int64),
                (flags::TYPED_UAV_LOADS, used.typed_uav_loads),
                (flags::RESOURCE_HEAP, used.heap_views),
                (flags::SAMPLER_HEAP, used.heap_samplers),
                (flags::ATOMIC_TYPED64 | flags::ATOMIC_HEAP64, used.atomic64),
                (flags::RAYTRACING_TIER_1_1, used.raytracing_tier_1_1),
            ] {
                if !used {
                    self.flags &= !flag;
                }
            }
        }
        // The sparse handle keeps its original index for the admission proof.
        if sparse {
            self.prepare_sparse_textures();
        }
        // Sparse lowering can introduce both the table SRV and the status
        // UAV. Report the same final roots that the container declares.
        let roots = RootBindings {
            cbvs: self.root_cbvs.iter().map(|root| root.0).collect(),
            srvs: self.root_srvs.iter().chain(&self.root_tlas).map(|root| root.0).collect(),
            uavs: self.root_uavs.iter().map(|root| root.0).collect(),
        };
        // Unordered views outside pixel and compute programs (memory by
        // address), as DXC counts them: ranges declared below, not views
        // picked from the heap (Xorcist a1a2077a).
        let compute = self.threads.is_some() && self.mesh.is_none() && self.geometry.is_none();
        if !self.root_uavs.is_empty() && !self.pixel && !compute {
            self.flags |= flags::UAVS_EVERY_STAGE;
        }
        let mut resources = None;
        let mut bindings = Vec::new();
        let i32c = |s: &mut Self, v: u32| {
            let c = s.m.i32(v);
            s.m.md_value(c)
        };
        if self.user_data > 0
            || self.samplers > 0
            || !self.root_cbvs.is_empty()
            || !self.root_srvs.is_empty()
            || !self.root_tlas.is_empty()
            || !self.root_uavs.is_empty()
        {
            let empty = self.m.md_str("");
            let mut cbvs = None;
            let mut cbv_list = Vec::new();
            if self.user_data > 0 {
                let arr = self.m.array(self.user_data.next_multiple_of(4), self.t.i32);
                let ty = self.m.named_struct("UserData", vec![arr]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let ops = vec![
                    Some(i32c(&mut self, 0)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, USER_DATA_SPACE)),
                    Some(i32c(&mut self, 0)),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, ud_size)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: USER_DATA_SPACE,
                    register: 0,
                    dxil_kind: 13,
                });
            }
            let blob = self.m.array(16384, self.t.i32);
            let ty = self.m.named_struct("RootCbv", vec![blob]);
            let p = self.m.ptr(ty);
            let u = self.m.undef(p);
            for (slot, _) in self.root_cbvs.clone() {
                let ops = vec![
                    Some(i32c(&mut self, cbv_list.len() as u32)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, ROOT_CBV_SPACE)),
                    Some(i32c(&mut self, u32::from(slot))),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, 65536)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: ROOT_CBV_SPACE,
                    register: u32::from(slot),
                    dxil_kind: 13,
                });
            }
            if !cbv_list.is_empty() {
                cbvs = Some(self.m.md_node(cbv_list));
            }
            let mut srvs = None;
            let mut list = Vec::new();
            if !self.root_srvs.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.ByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                for (n, (slot, _)) in self.root_srvs.clone().into_iter().enumerate() {
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(i32c(&mut self, 0)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 4,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
            }
            if !self.root_tlas.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.RaytracingAccelerationStructure", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                // Extra tag 0 (ElementType) = 4 (I32), as DXC writes it.
                let e0 = Some(i32c(&mut self, 0));
                let e4 = Some(i32c(&mut self, 4));
                let elem_ty = self.m.md_node(vec![e0, e4]);
                for (slot, _) in self.root_tlas.clone() {
                    let id = list.len() as u32;
                    let ops = vec![
                        Some(i32c(&mut self, id)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 16)),
                        Some(i32c(&mut self, 0)),
                        Some(elem_ty),
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 4,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 16,
                    });
                }
            }
            if !list.is_empty() {
                srvs = Some(self.m.md_node(list));
            }
            let mut uavs = None;
            if !self.root_uavs.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.RWByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let no = self.m.bool(false);
                let no = self.m.md_value(no);
                let mut list = Vec::new();
                for (n, (slot, _)) in self.root_uavs.clone().into_iter().enumerate() {
                    // Id, variable, name, space, lower bound, range size,
                    // shape (11: raw buffer), globally coherent, counter,
                    // rasterizer ordered, no extra properties.
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(no),
                        Some(no),
                        Some(no),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 7,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
                uavs = Some(self.m.md_node(list));
            }
            let mut samplers = None;
            if self.samplers > 0 {
                let ty = self.m.named_struct("struct.SamplerState", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                for n in 0..self.samplers {
                    let kind = (self.cmp_samplers >> n & 1) as u32;
                    let ops = vec![
                        Some(i32c(&mut self, n)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, SAMPLER_SPACE)),
                        Some(i32c(&mut self, n)),
                        Some(i32c(&mut self, 1)),
                        // Sampler kind: 1 comparison.
                        Some(i32c(&mut self, kind)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 1,
                        space: SAMPLER_SPACE,
                        register: n,
                        dxil_kind: 14,
                    });
                }
                samplers = Some(self.m.md_node(list));
            }
            resources = Some(self.m.md_node(vec![srvs, uavs, cbvs, samplers]));
            // PSV0 lists them as the module does: CBVs, samplers, SRVs, UAVs.
            bindings.sort_by_key(|b| match b.kind {
                2 => 0,
                1 => 1,
                7 => 3,
                _ => 2,
            });
        }
        if let Some(r) = resources {
            self.m.named_md("dx.resources", vec![r]);
        }

        let graphics = self.threads.is_none() || self.mesh.is_some();
        if graphics {
            // shortcut: every output is declared to depend on every input; the
            // exact sets need a dependence pass. Drivers read this state.
            let scalars = |els: &[SigElement]| {
                els.iter()
                    .filter_map(|e| e.row.map(|r| r * 4 + u32::from(e.col + e.cols)))
                    .max()
                    .unwrap_or(0)
            };
            let (ni, no) = (scalars(&self.inputs), scalars(&self.outputs));
            let mut view = vec![ni, no];
            // Mesh shaders have no inputs: then the primitive outputs' count.
            if self.mesh.is_some() {
                view.push(scalars(&self.prims));
            }
            for _ in 0..ni {
                for k in 0..no.div_ceil(32) {
                    let bits = (no - 32 * k).min(32);
                    view.push(if bits == 32 {
                        u32::MAX
                    } else {
                        (1 << bits) - 1
                    });
                }
            }
            // A geometry shader lists four streams: the other three have
            // no outputs.
            if self.geometry.is_some() {
                view.extend([0, 0, 0]);
            }
            let arr = self.m.array(view.len() as u32, self.t.i32);
            let elems: Vec<V> = view.iter().map(|&v| self.m.i32(v)).collect();
            let arr = self.m.aggregate(arr, &elems);
            let arr = self.m.md_value(arr);
            let view_node = self.m.md_node(vec![Some(arr)]);
            self.m.named_md("dx.viewIdState", vec![view_node]);
        }

        // DXIL requires every signature element packed into the same row to
        // share one interpolation mode. Integer / SV_IsFrontFace elements must
        // stay constant (1); otherwise a read element's mode wins over unread
        // siblings in the same row.
        if self.pixel {
            reconcile_row_interp(&mut self.inputs);
        } else if graphics {
            reconcile_row_interp(&mut self.outputs);
        }

        let sigs = if graphics {
            let ins = self.signature_md(self.inputs.clone());
            let outs = self.signature_md(self.outputs.clone());
            let prims = self.signature_md(self.prims.clone());
            Some(self.m.md_node(vec![ins, outs, prims]))
        } else {
            None
        };
        // A pixel shader with an SV_StencilRef output (as DXC collects it).
        if self.pixel && self.outputs.iter().any(|o| o.kind == 20) {
            self.flags |= flags::STENCIL_REF;
        }
        // Entry properties: shader flags (tag 0), geometry state (1),
        // thread-group size (4), wave size (11).
        let mut props = Vec::new();
        if self.flags != 0 {
            props.push(i32c(&mut self, 0));
            let i64t = self.m.int(64);
            let f = self.m.int_const(i64t, self.flags as i64);
            props.push(self.m.md_value(f));
        }
        if let Some(g) = self.geometry {
            // Input primitive (3: triangles), maximum vertices, stream
            // mask, output topology (5: triangle strips), instances.
            props.push(i32c(&mut self, 1));
            let state = [3, g.max_vertices, 1, 5, 1].map(|n| Some(i32c(&mut self, n)));
            props.push(self.m.md_node(state.to_vec()));
        }
        if let Some(threads) = self.threads {
            let t = threads.map(|n| Some(i32c(&mut self, n)));
            let t = self.m.md_node(t.to_vec());
            match self.mesh {
                // Mesh state (tag 9): threads, maximum vertices and
                // primitives, topology, payload bytes.
                Some(mesh) => {
                    props.push(i32c(&mut self, 9));
                    let state = [
                        mesh.max_vertices,
                        mesh.max_primitives,
                        mesh.topology.into(),
                        0,
                    ]
                    .map(|n| Some(i32c(&mut self, n)));
                    let mut node = vec![Some(t)];
                    node.extend(state);
                    props.push(self.m.md_node(node));
                }
                None => {
                    props.push(i32c(&mut self, 4));
                    props.push(t);
                }
            }
        }
        if let Some(n) = self.wave_size {
            props.push(i32c(&mut self, 11));
            let n = Some(i32c(&mut self, n));
            props.push(self.m.md_node(vec![n]));
        }
        let props =
            (!props.is_empty()).then(|| self.m.md_node(props.into_iter().map(Some).collect()));
        let main = self.m.md_value(self.main);
        let name = self.m.md_str("main");
        let entry = self
            .m
            .md_node(vec![Some(main), Some(name), sigs, resources, props]);

        let ident = self.m.md_str("xorcist");
        let ident = self.m.md_node(vec![Some(ident)]);
        self.m.named_md("llvm.ident", vec![ident]);
        let one = i32c(&mut self, 1);
        let six = i32c(&mut self, 6);
        let version = self.m.md_node(vec![Some(one), Some(six)]);
        self.m.named_md("dx.version", vec![version]);
        self.m.named_md("dx.valver", vec![version]);
        // Program kinds: 0 pixel, 1 vertex, 2 geometry, 5 compute, 13 mesh.
        let (name, kind) = match (self.threads, self.pixel) {
            _ if self.mesh.is_some() => ("ms", 13u32),
            _ if self.geometry.is_some() => ("gs", 2),
            (Some(_), _) => ("cs", 5u32),
            (None, true) => ("ps", 0),
            (None, false) => ("vs", 1),
        };
        let name = self.m.md_str(name);
        let sm = self.m.md_node(vec![Some(name), Some(six), Some(six)]);
        self.m.named_md("dx.shaderModel", vec![sm]);
        self.m.named_md("dx.entryPoints", vec![entry]);

        self.m.single_latches();
        let bitcode = self.m.write();
        super::bindless::note(&self.m, &bitcode, &self.inputs, &self.outputs);
        super::bitcode::census::note(&self.m, &bitcode);
        let mut dxil = Vec::with_capacity(24 + bitcode.len());
        dxil.extend((kind << 16 | 0x66).to_le_bytes());
        dxil.extend((((24 + bitcode.len()) / 4) as u32).to_le_bytes());
        dxil.extend(b"DXIL");
        dxil.extend(0x106u32.to_le_bytes());
        dxil.extend(16u32.to_le_bytes());
        dxil.extend((bitcode.len() as u32).to_le_bytes());
        dxil.extend(&bitcode);

        let mut features = 0u64;
        if self.flags & flags::DOUBLES != 0 {
            features |= 0x1;
        }
        if self.flags & flags::UAVS_EVERY_STAGE != 0 {
            features |= 0x4;
        }
        if self.flags & flags::STENCIL_REF != 0 {
            features |= 0x200;
        }
        if self.flags & flags::TYPED_UAV_LOADS != 0 {
            features |= 0x800;
        }
        if self.flags & flags::ROVS != 0 {
            features |= 0x1000;
        }
        if self.flags & flags::WAVE_OPS != 0 {
            features |= 0x4000;
        }
        if self.flags & flags::INT64 != 0 {
            features |= 0x8000;
        }
        if self.flags & flags::BARYCENTRICS != 0 {
            features |= 0x2_0000;
        }
        if self.flags & flags::RAYTRACING_TIER_1_1 != 0 {
            features |= 0x10_0000;
        }
        if self.flags & flags::RESOURCE_HEAP != 0 {
            features |= 0x200_0000;
        }
        if self.flags & flags::SAMPLER_HEAP != 0 {
            features |= 0x400_0000;
        }
        if self.flags & flags::ATOMIC_TYPED64 != 0 {
            features |= 0x40_0000;
        }
        if self.flags & flags::ATOMIC_HEAP64 != 0 {
            features |= 0x1000_0000;
        }
        let sfi0 = features.to_le_bytes();
        let isg1 = container::signature(&self.inputs, true);
        let osg1 = container::signature(&self.outputs, false);
        let flag = if self.pixel {
            self.outputs.iter().any(|o| (17..=19).contains(&o.kind))
        } else {
            self.outputs.iter().any(|o| o.kind == 3)
        };
        let psv0 = container::psv(&Psv {
            stage: kind as u8,
            flag: flag && self.threads.is_none(),
            inputs: &self.inputs,
            outputs: &self.outputs,
            prims: &self.prims,
            mesh: self.mesh.map(|m| (m, self.lds_dwords * 4)),
            geometry: self.geometry.map(|g| g.max_vertices),
            bindings: &bindings,
            threads: self.threads.unwrap_or_default(),
            wave_size: self.wave_size,
        });
        let hash = [0u8; 20];
        let psg1 = container::signature(&self.prims, false);
        let mut parts: Vec<(&[u8; 4], &[u8])> =
            vec![(b"SFI0", &sfi0), (b"ISG1", &isg1), (b"OSG1", &osg1)];
        if self.mesh.is_some() {
            parts.push((b"PSG1", &psg1));
        }
        parts.extend([(b"PSV0", &psv0[..]), (b"HASH", &hash), (b"DXIL", &dxil)]);
        (container::build(&parts), roots)
    }

    /// The user-data buffer's annotation carries its size, known only now.
    fn fix_user_data_size(&mut self, size: u32) {
        let old = [self.m.i32(13), self.m.i32(u32::MAX)];
        let old = self.m.aggregate(self.t.props, &old);
        let new = [self.m.i32(13), self.m.i32(size)];
        let new = self.m.aggregate(self.t.props, &new);
        self.m.replace_const(old, new);
    }

    fn signature_md(&mut self, elements: Vec<SigElement>) -> Option<Md> {
        if elements.is_empty() {
            return None;
        }
        let mut list = Vec::new();
        for (id, e) in elements.iter().enumerate() {
            let c32 = |s: &mut Self, v: u32| {
                let c = s.m.i32(v);
                Some(s.m.md_value(c))
            };
            let c8 = |s: &mut Self, v: u8| {
                let c = s.m.i8(v);
                Some(s.m.md_value(c))
            };
            let idx = c32(self, e.index);
            let indices = Some(self.m.md_node(vec![idx]));
            let usage = if e.usage != 0 {
                let (tag, mask) = (c32(self, 3), c32(self, u32::from(e.usage)));
                Some(self.m.md_node(vec![tag, mask]))
            } else {
                None
            };
            let ops = vec![
                c32(self, id as u32),
                Some(self.m.md_str(&e.name)),
                c8(self, e.comp),
                c8(self, e.kind),
                indices,
                c8(self, e.interp),
                c32(self, 1),
                c8(self, e.cols),
                c32(self, e.row.unwrap_or(u32::MAX)),
                c8(self, if e.row.is_some() { e.col } else { u8::MAX }),
                usage,
            ];
            list.push(Some(self.m.md_node(ops)));
        }
        Some(self.m.md_node(list))
    }
}

/// Ensures elements sharing a signature row declare one DXIL interpolation
/// mode. Any integer or `SV_IsFrontFace` element forces the row to `constant`
/// (`1`); otherwise, a used element's mode overrides unread siblings.
fn reconcile_row_interp(elems: &mut [SigElement]) {
    let mut row_mode: std::collections::HashMap<u32, (bool, Option<u8>)> =
        std::collections::HashMap::new();
    for e in elems.iter() {
        let Some(row) = e.row else { continue };
        if e.interp == 0 {
            continue;
        }
        let entry = row_mode.entry(row).or_insert((false, None));
        if e.kind == 13 || e.comp != 9 {
            entry.0 = true;
        } else if e.usage != 0 && entry.1.is_none() {
            entry.1 = Some(e.interp);
        }
    }
    for e in elems.iter_mut() {
        let Some(row) = e.row else { continue };
        if e.interp == 0 {
            continue;
        }
        if let Some(&(force_const, used_mode)) = row_mode.get(&row) {
            if force_const {
                e.interp = 1;
            } else if e.usage == 0
                && let Some(m) = used_mode
            {
                e.interp = m;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn elem(name: &str, kind: u8, comp: u8, interp: u8, row: u32, col: u8, usage: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp,
            row: Some(row),
            col,
            cols: 1,
            usage,
            half: false,
        }
    }

    #[test]
    fn sparse_cube_returns_both_late_root_bindings() {
        use super::super::bitcode::{Cast, Term};

        let mut shader = Shader::new(true);
        let entry = shader.entry;
        let slot = shader.m.i32(7);
        let raw = shader.heap_handle_at(entry, slot, false, false, (11, 0), true);
        let zero = shader.m.i32(0);
        let undef = shader.m.undef(shader.t.i32);
        let mask = shader.m.i8(1);
        let alignment = shader.m.i32(4);
        let index = shader.op(entry, "rawBufferLoad.f32", Attr::ReadOnly, shader.t.res_ret, 139, &[raw, zero, undef, mask, alignment]);
        let index = shader.m.extract(entry, index, 0);
        let index = shader.m.cast(entry, Cast::Bitcast, index, shader.t.i32);
        let texture = shader.heap_handle_at(entry, index, false, true, (SPARSE_TEXTURE_CUBE_KIND, 1033), true);
        shader.samplers = 1;
        let sampler = shader.sampler_handle(entry, 0);
        let unit = shader.m.f32(1.0f32.to_bits());
        let float_zero = shader.m.f32(0);
        let unused = shader.m.undef(shader.t.f32);
        let sampled = shader.op(entry, "sampleLevel.f32", Attr::ReadOnly, shader.t.res_ret, 62,
            &[texture, sampler, unit, float_zero, float_zero, unused, undef, undef, undef, float_zero]);
        let value = shader.m.extract(entry, sampled, 0);
        shader.outputs.push(elem("SV_Target", 16, 9, 0, 0, 0, 1));
        let column = shader.m.i8(0);
        shader.op(entry, "storeOutput.f32", Attr::NoUnwind, shader.t.void, 5, &[zero, zero, column, value]);
        shader.m.terminate(entry, Term::Ret);

        let (_, bindings) = shader.finish_with_sparse(true);
        assert_eq!(bindings.srvs, [SLOT_SPARSE_TEXTURES]);
        assert_eq!(bindings.uavs, [SLOT_SPARSE_CHECK]);
    }

    #[test]
    fn reconcile_row_interp_matches_constant_and_used_siblings() {
        let mut elems = vec![
            elem("TEXCOORD", 0, 9, 2, 7, 0, 0),
            elem("SV_IsFrontFace", 13, 5, 1, 7, 1, 1),
            elem("TEXCOORD", 0, 9, 2, 8, 0, 0),
            elem("TEXCOORD", 0, 9, 3, 8, 1, 1),
        ];
        reconcile_row_interp(&mut elems);
        assert_eq!(elems[0].interp, 1);
        assert_eq!(elems[1].interp, 1);
        assert_eq!(elems[2].interp, 3);
        assert_eq!(elems[3].interp, 3);
    }
}
