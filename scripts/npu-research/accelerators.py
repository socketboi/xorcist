"""Device helpers for the exact standalone IRON and D3D12 detile experiments."""

import ctypes as c
from hashlib import sha256
import json
import re
from time import perf_counter_ns

import numpy as np

from psnr import MS


def digest(data):
    return sha256(data).hexdigest()


class Npu:
    def __init__(self, v7, folder, workload, input_bytes, output_bytes, slots, layout=None, bridge=None,
                 shared=False):
        xclbin = folder / "design.xclbin"
        binary = (folder / "insts.bin").read_bytes()
        contract = json.loads((folder / "design.json").read_text(encoding="utf-8"))
        if (contract["workload"], contract["layout"]) != (workload, layout):
            raise RuntimeError("wrong IRON workload or layout")
        if (contract["xclbin_sha256"], contract["instructions_sha256"]) != (digest(xclbin.read_bytes()), digest(binary)):
            raise RuntimeError("IRON artifact hash mismatch")
        log = (folder / "compile.log").read_text(encoding="utf-8-sig")
        if re.search(r"reuses buffer descriptor|released by an aiex\.dma_free_task|no completion guarantee|not proven finished",
                     log, re.I):
            raise RuntimeError("IRON compiler reported an unproven DMA lifetime")
        kernels = v7.pyxrt.xclbin(str(xclbin)).get_kernels()
        if [(k.get_name(), k.get_num_args()) for k in kernels] != [("MLIR_AIE", 8)]:
            raise RuntimeError("unexpected AIE runtime kernel ABI")
        self.session = v7.NativeXRT(xclbin, binary, 2, bridge)
        self.sizes = input_bytes, output_bytes
        self.v7 = v7
        self.pages = []
        self.slots = []
        for _ in range(slots):
            if shared:
                pointers, bos = [], []
                original_size = v7.SIZE
                try:
                    for arg, size in zip((3, 4), self.sizes):
                        v7.SIZE = size
                        pointers.append(v7.shared_bo(self.session, arg, f"detile arg {arg}", bos, self.pages))
                finally:
                    v7.SIZE = original_size
            else:
                bos = [self.session.allocate(None, arg, size) for arg, size in zip((3, 4), self.sizes)]
                pointers = [self.session.map(bo) for bo in bos]
            if not all(pointers):
                raise RuntimeError("IR byte buffers did not map")
            self.slots.append((bos, pointers))

    def prepare(self, slot, source):
        if len(source) != self.sizes[0]:
            raise ValueError("unexpected AIE input size")
        _, (src, dst) = self.slots[slot]
        c.memmove(src, source, len(source))
        c.memset(dst, 0xA5, self.sizes[1])

    def execute(self, slot, read=True):
        (src, dst), (_, output) = self.slots[slot]
        start = perf_counter_ns()
        self.session.sync(src, True)
        self.session.sync(dst, True)
        synced = perf_counter_ns()
        dispatch = self.session.dispatch([src, dst])
        done = perf_counter_ns()
        self.session.sync(dst, False)
        visible = perf_counter_ns()
        data = c.string_at(output, self.sizes[1]) if read else None
        return data, dict(sync_input_and_poison_ms=(synced - start) / MS,
                          submit_wait_ms=dispatch, sync_output_ms=(visible - done) / MS,
                          read_ms=(perf_counter_ns() - visible) / MS)

    def close(self):
        for bos, _ in reversed(self.slots):
            for bo in reversed(bos):
                self.session.free(bo)
        self.session.close(self.session.handle)
        for pointer in reversed(self.pages):
            if not self.v7.free(pointer, 0, 0x8000):
                raise RuntimeError("VirtualFree failed for shared detile pages")


def detile_shader(offsets):
    # Derive a bit equation from the XG permutation and verify it at every word.
    # The full-tile fixtures have no slice XOR base. Refuse other shapes.
    size = len(offsets)
    bits = size.bit_length() - 1
    base = int(offsets[0])
    basis = [int(offsets[1 << bit]) ^ base for bit in range(bits)]
    for i, expected in enumerate(offsets):
        calculated = base
        for bit, value in enumerate(basis):
            if i & (1 << bit):
                calculated ^= value
        if calculated != expected:
            raise ValueError("detile fixture does not have an affine bit equation")
    masks = [sum(1 << bit for bit, value in enumerate(basis) if value & (1 << out_bit))
             for out_bit in range(bits)]
    equation = "\n".join(f"    offset ^= (countbits(local & {mask}u) & 1u) << {bit};"
                         for bit, mask in enumerate(masks) if mask)
    return f"""
ByteAddressBuffer Tiled : register(t0);
RWByteAddressBuffer Rows : register(u0);
[numthreads(256,1,1)]
void main(uint3 id : SV_DispatchThreadID) {{
    uint local = id.x & {size - 1}u;
    uint offset = {base}u;
{equation}
    uint physical = (id.x & ~{size - 1}u) | offset;
    Rows.Store(id.x * 4, Tiled.Load(physical * 4));
}}"""


def detile_bridge(v9, out, offsets, tiles):
    byte_count = len(offsets) * tiles * 4
    original = v9.GPU_SOURCE
    source = original
    prefix = 'static const char* gemm = R"HLSL('
    first = source.index(prefix) + len(prefix)
    end = source.index(')HLSL";', first)
    source = source[:first] + detile_shader(offsets) + source[end:]
    changes = {
        "inbytes=1024ull*1024*(kind==0?1:2); outbytes=rbbytes=1024ull*1024*4;":
            f"inbytes={byte_count}ull; outbytes=rbbytes=inbytes;",
        "b=buffer(inbytes,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_COMMON);":
            "b=buffer(256,D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_COMMON);",
        "        uploadB=buffer(inbytes,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ);\n": "",
        "upload(uploadA.Get(),pa,bytes); upload(uploadB.Get(),pb,bytes); aux_begin();":
            "upload(uploadA.Get(),pa,bytes); aux_begin();",
        "trans(b.Get(),D3D12_RESOURCE_STATE_COMMON,D3D12_RESOURCE_STATE_COPY_DEST),": "",
        " aux->CopyBufferRegion(b.Get(),0,uploadB.Get(),0,bytes);": "",
        "trans(b.Get(),D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_STATE_COMMON),": "",
        "aux->ResourceBarrier(3,before);": "aux->ResourceBarrier(_countof(before),before);",
        "aux->ResourceBarrier(3,after);": "aux->ResourceBarrier(_countof(after),after);",
        "l->Dispatch(32,32,1);": f"l->Dispatch({byte_count // 1024},1,1);",
    }
    for old, new in changes.items():
        if source.count(old) != 1:
            raise RuntimeError(f"V9 D3D12 bridge source differs at {old}")
        source = source.replace(old, new)
    v9.GPU_SOURCE = source
    try:
        return v9.build_gpu(out)
    finally:
        v9.GPU_SOURCE = original


class GpuDetile:
    def __init__(self, v9, dll, gpu, byte_count):
        self.work = v9.GPUWork(dll, gpu, 0, 0, 0, 0)
        self.work.size = byte_count
        self.work.output = c.create_string_buffer(byte_count)

    def execute(self, source):
        start = perf_counter_ns()
        self.work.prepare((source, b"\0"))
        ready = perf_counter_ns()
        queue = self.work.run()
        complete = perf_counter_ns()
        raw = self.work.read()
        return raw, dict(upload_and_poison_ms=(ready - start) / MS, gpu_ms=queue["gpu_ms"],
                         submit_wait_ms=(complete - ready) / MS,
                         readback_ms=(perf_counter_ns() - complete) / MS)

    def close(self):
        self.work.close()


class SharedDetile:
    """Author and retire two independent GPU→XRT→GPU flights."""

    def __init__(self, v7, v9, gpu, info, npu):
        self.v7, self.npu = v7, npu
        self.size = npu.sizes[0]
        if not npu.pages or npu.sizes != (self.size, self.size):
            raise ValueError("the shared transport expects two equal-sized UserPtr buffers per slot")
        self.objects, self.slots = [], []
        self.producer = v9.new_copy_queue(gpu, info, self.objects)
        self.consumer = v9.new_copy_queue(gpu, info, self.objects)
        original_size = v7.SIZE
        v7.SIZE = self.size
        try:
            for i, (_, (tiled, linear)) in enumerate(npu.slots):
                imported_in = v7.import_resource(gpu, info, tiled, f"tile source {i}", False, self.objects)
                imported_out = v7.import_resource(gpu, info, linear, f"tile destination {i}", True, self.objects)
                upload = v7.committed_buffer(gpu, info, True)
                readback = v7.committed_buffer(gpu, info, False)
                self.objects.extend((upload, readback))
                produce = self.producer.record([(imported_in, upload, self.size)])
                consume = self.consumer.record([(readback, imported_out, self.size)])
                self.slots.append((upload, readback, produce, consume))
        finally:
            v7.SIZE = original_size

    def prepare(self, slot, raw):
        if len(raw) != self.size:
            raise ValueError("invalid input for the shared detile flight")
        upload, _, commands, _ = self.slots[slot]
        mapped = self.v7.map_resource(upload, 0, 0)
        c.memmove(mapped, raw, self.size)
        self.v7.unmap_resource(upload, 0, self.size)
        _, (_, output) = self.npu.slots[slot]
        c.memset(output, 0xA5, self.size)
        self.producer.execute(commands)

    def compute(self, slot):
        _, stages = self.npu.execute(slot, read=False)
        return stages

    def consume(self, slot):
        _, readback, _, commands = self.slots[slot]
        self.consumer.execute(commands)
        mapped = self.v7.map_resource(readback, 0, self.size)
        result = c.string_at(mapped, self.size)
        self.v7.unmap_resource(readback, 0, 0)
        return result

    def close(self):
        for owner in (self.producer, self.consumer):
            owner.close()
        for obj in reversed(self.objects):
            self.v7.release(obj)
        self.npu.close()


def r32_fixture(folder, side, console):
    stem = f"{console}-{side}"
    tiled = np.frombuffer((folder / f"{stem}.tiled").read_bytes(), dtype="<u4")
    offsets = (folder / f"{stem}.map").read_bytes()
    words = np.frombuffer(offsets, dtype="<u4")
    padded = np.frombuffer((folder / f"{stem}.linear").read_bytes(), dtype="<u4").reshape(side, side + 8)
    if sorted(words.tolist()) != list(range(side * side)) or len(tiled) != side * side:
        raise ValueError("expected one complete R32 XOR tile")
    np.testing.assert_array_equal(tiled[words].reshape(side, side), padded[:, :side])
    np.testing.assert_array_equal(padded[:, side:], 0xA5A5A5A5)
    return tiled, padded, words, digest(offsets)
