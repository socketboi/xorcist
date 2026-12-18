"""D3D12 producer and consumer for the bulk transport probe.

The CPU sends a seed, waits on fences and reads a four-byte error count.
The shared UserPtr addresses exist in the process, without host payload reads or writes.
"""

import ctypes as c
from aie_design import BULK_XOR


SOURCE = r"""
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
using Microsoft::WRL::ComPtr;
#define EXPORT extern "C" __declspec(dllexport)

static void check(HRESULT hr, const char* what) {
    if (FAILED(hr)) {
        std::fprintf(stderr, "%s: HRESULT %08lx\n", what, static_cast<unsigned long>(hr));
        throw std::runtime_error(what);
    }
}

static const char* hlsl = R"HLSL(
cbuffer Job : register(b0) { uint seed; uint mask; };
ByteAddressBuffer Input : register(t0);
RWByteAddressBuffer Output : register(u0);
uint word(uint index) {
    uint address = index * 1664525u + seed;
    return (address ^ (address >> 17)) * 0x85ebca6bu;
}
[numthreads(256,1,1)]
void produce(uint3 id : SV_DispatchThreadID) {
    Output.Store(id.x * 4, word(id.x) ^ mask);
}
[numthreads(256,1,1)]
void verify(uint3 id : SV_DispatchThreadID) {
    if (Input.Load(id.x * 4) != (word(id.x) ^ mask)) {
        uint old;
        Output.InterlockedAdd(0, 1, old);
    }
}
)HLSL";

static ComPtr<ID3D12Resource> buffer(ID3D12Device* device, uint64_t bytes,
        D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES state, D3D12_RESOURCE_FLAGS flags) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = type;
    heap.CreationNodeMask = heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = flags;
    ComPtr<ID3D12Resource> out;
    check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
          IID_PPV_ARGS(&out)), "allocate bulk buffer");
    return out;
}

static void trans(ID3D12GraphicsCommandList* list, ID3D12Resource* resource,
                  D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition = {resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
    list->ResourceBarrier(1, &barrier);
}

struct Recorder {
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    HANDLE event = nullptr;
    uint64_t value = 0;

    explicit Recorder(ID3D12Device* device) {
        D3D12_COMMAND_QUEUE_DESC desc{};
        check(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)), "bulk queue");
        check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)),
              "bulk allocator");
        check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr,
              IID_PPV_ARGS(&list)), "bulk list");
        check(list->Close(), "initial bulk list close");
        check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "bulk fence");
        event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!event) throw std::runtime_error("bulk fence event");
    }
    ~Recorder() { CloseHandle(event); }

    void start() {
        check(allocator->Reset(), "bulk allocator reset");
        check(list->Reset(allocator.Get(), nullptr), "bulk list reset");
    }
    void submit() {
        check(list->Close(), "bulk list close");
        ID3D12CommandList* lists[] = {list.Get()};
        queue->ExecuteCommandLists(1, lists);
        check(queue->Signal(fence.Get(), ++value), "bulk signal");
        if (fence->GetCompletedValue() < value) {
            check(fence->SetEventOnCompletion(value, event), "bulk fence event setup");
            if (WaitForSingleObject(event, 15000) != WAIT_OBJECT_0)
                throw std::runtime_error("bulk fence timeout");
        }
        const auto done = fence->GetCompletedValue();
        if (done == UINT64_MAX || done < value)
            throw std::runtime_error("bulk fence did not retire");
    }
};

struct Bulk {
    ComPtr<ID3D12Device> device;
    Recorder source, sink;
    uint64_t bytes;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> writer, verifier;
    ComPtr<ID3D12Resource> zero, count, readback, local[2];

    Bulk(ID3D12Device* d, uint64_t size) : device(d), source(d), sink(d), bytes(size) {
        if (!size || size % 1024 || size / 1024 > 65535)
            throw std::runtime_error("bulk dispatch size unsupported");
        D3D12_ROOT_PARAMETER params[3]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants.Num32BitValues = 2;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        D3D12_ROOT_SIGNATURE_DESC signature{};
        signature.NumParameters = _countof(params);
        signature.pParameters = params;
        ComPtr<ID3DBlob> blob;
        check(D3D12SerializeRootSignature(&signature, D3D_ROOT_SIGNATURE_VERSION_1, &blob, nullptr),
              "bulk root signature");
        check(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
              IID_PPV_ARGS(&root)), "create bulk root signature");
        writer = pipeline("produce");
        verifier = pipeline("verify");
        for (auto& payload : local)
            payload = buffer(d, bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON,
                             D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        count = buffer(d, 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON,
                       D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        zero = buffer(d, 4, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ,
                      D3D12_RESOURCE_FLAG_NONE);
        readback = buffer(d, 4, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST,
                          D3D12_RESOURCE_FLAG_NONE);
        const D3D12_RANGE empty{0, 0}, scalar{0, 4};
        void* mapped = nullptr;
        check(zero->Map(0, &empty, &mapped), "map scalar zero");
        *static_cast<uint32_t*>(mapped) = 0;
        zero->Unmap(0, &scalar);
    }

    ComPtr<ID3D12PipelineState> pipeline(const char* entry) {
        ComPtr<ID3DBlob> shader, diagnostics;
        const auto hr = D3DCompile(hlsl, sizeof_hlsl(), nullptr, nullptr, nullptr, entry,
                                  "cs_5_1", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &shader, &diagnostics);
        if (diagnostics)
            std::fprintf(stderr, "%.*s", static_cast<int>(diagnostics->GetBufferSize()),
                         static_cast<const char*>(diagnostics->GetBufferPointer()));
        check(hr, "compile bulk compute");
        D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
        desc.pRootSignature = root.Get();
        desc.CS = {shader->GetBufferPointer(), shader->GetBufferSize()};
        ComPtr<ID3D12PipelineState> result;
        check(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&result)), "bulk compute PSO");
        return result;
    }

    size_t sizeof_hlsl() { return std::char_traits<char>::length(hlsl); }

    void produce(unsigned slot, uint32_t seed, ID3D12Resource* into_shared) {
        auto* payload = local[slot].Get();
        source.start();
        auto* list = source.list.Get();
        trans(list, payload, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        list->SetPipelineState(writer.Get());
        list->SetComputeRootSignature(root.Get());
        list->SetComputeRoot32BitConstant(0, seed, 0);
        list->SetComputeRoot32BitConstant(0, into_shared ? 0u : XOR_MASK, 1);
        list->SetComputeRootUnorderedAccessView(2, payload->GetGPUVirtualAddress());
        list->Dispatch(static_cast<UINT>(bytes / 1024), 1, 1);
        if (into_shared) {
            trans(list, payload, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            list->CopyBufferRegion(into_shared, 0, payload, 0, bytes);
            trans(list, payload, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
        } else {
            trans(list, payload, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        }
        source.submit();
    }

    uint32_t verify(unsigned slot, uint32_t seed, ID3D12Resource* from_shared) {
        const auto srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        auto* payload = from_shared ? from_shared : local[slot].Get();
        sink.start();
        auto* list = sink.list.Get();
        if (!from_shared) trans(list, payload, D3D12_RESOURCE_STATE_COMMON, srv);
        trans(list, count.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        list->CopyBufferRegion(count.Get(), 0, zero.Get(), 0, 4);
        trans(list, count.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        list->SetPipelineState(verifier.Get());
        list->SetComputeRootSignature(root.Get());
        list->SetComputeRoot32BitConstant(0, seed, 0);
        list->SetComputeRoot32BitConstant(0, XOR_MASK, 1);
        list->SetComputeRootShaderResourceView(1, payload->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(2, count->GetGPUVirtualAddress());
        list->Dispatch(static_cast<UINT>(bytes / 1024), 1, 1);
        trans(list, count.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyBufferRegion(readback.Get(), 0, count.Get(), 0, 4);
        trans(list, count.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
        if (!from_shared) trans(list, payload, srv, D3D12_RESOURCE_STATE_COMMON);
        sink.submit();
        const D3D12_RANGE empty{0, 0}, scalar{0, 4};
        void* mapped = nullptr;
        check(readback->Map(0, &scalar, &mapped), "read bulk mismatch count");
        const auto errors = *static_cast<const uint32_t*>(mapped);
        readback->Unmap(0, &empty);
        return errors;
    }
};

EXPORT Bulk* bulk_create(ID3D12Device* gpu, uint64_t bytes) noexcept {
    try { return new Bulk(gpu, bytes); }
    catch (const std::exception& e) { std::fprintf(stderr, "bulk create: %s\n", e.what()); return nullptr; }
}
EXPORT int bulk_produce(Bulk* b, unsigned slot, uint32_t seed, ID3D12Resource* shared) noexcept {
    try { b->produce(slot, seed, shared); return 0; }
    catch (const std::exception& e) { std::fprintf(stderr, "bulk produce: %s\n", e.what()); return -1; }
}
EXPORT int bulk_verify(Bulk* b, unsigned slot, uint32_t seed, ID3D12Resource* shared, uint32_t* errors) noexcept {
    try { *errors = b->verify(slot, seed, shared); return 0; }
    catch (const std::exception& e) { std::fprintf(stderr, "bulk verify: %s\n", e.what()); return -1; }
}
EXPORT void bulk_destroy(Bulk* b) noexcept { delete b; }
""".replace("XOR_MASK", f"{BULK_XOR}u")


def build(v9, out):
    source = v9.GPU_SOURCE
    try:
        v9.GPU_SOURCE = SOURCE
        return v9.build_gpu(out)
    finally:
        v9.GPU_SOURCE = source


class BulkGpu:
    def __init__(self, v7, dll, gpu, size):
        create = v7.bind(dll, "bulk_create", v7.P, v7.P, v7.U64)
        self.gen = v7.bind(dll, "bulk_produce", v7.I, v7.P, v7.U, v7.U, v7.P)
        self.check = v7.bind(dll, "bulk_verify", v7.I, v7.P, v7.U, v7.U, v7.P, c.POINTER(v7.U))
        self.release = v7.bind(dll, "bulk_destroy", None, v7.P)
        self.handle = create(gpu, size)
        if not self.handle:
            raise RuntimeError("D3D12 bulk pipeline creation failed")

    def produce(self, slot, seed, target):
        if self.gen(self.handle, slot, seed, target):
            raise RuntimeError("D3D12 producer did not finish")

    def verify(self, slot, seed, source):
        errors = c.c_uint32()
        if self.check(self.handle, slot, seed, source, c.byref(errors)):
            raise RuntimeError("D3D12 verification did not finish")
        return errors.value

    def close(self):
        self.release(self.handle)
