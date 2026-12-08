#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <stdexcept>

using Microsoft::WRL::ComPtr;

static void check(HRESULT hr, const char* operation) {
    if (FAILED(hr)) {
        std::fprintf(stderr, "%s failed (0x%08lx)\n", operation, static_cast<unsigned long>(hr));
        throw std::runtime_error(operation);
    }
}

static ComPtr<ID3D12Resource> buffer(ID3D12Device& device, D3D12_HEAP_TYPE type,
                                    D3D12_RESOURCE_STATES state, UINT64 size) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = type;
    heap.CreationNodeMask = 1;
    heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> resource;
    check(device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                        IID_PPV_ARGS(&resource)), "CreateCommittedResource");
    return resource;
}

static void verify_copy() {
    ComPtr<IDXGIFactory4> factory;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
    ComPtr<IDXGIAdapter> adapter;
    check(factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter)), "EnumWarpAdapter");
    ComPtr<ID3D12Device> device;
    check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)), "D3D12CreateDevice");

    std::array<unsigned char, 256> pattern{};
    for (size_t i = 0; i < pattern.size(); ++i) {
        pattern[i] = static_cast<unsigned char>((37 * i + 19) % 256);
    }
    const auto size = pattern.size();
    auto upload = buffer(*device.Get(), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, size);
    auto local = buffer(*device.Get(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, size);
    auto readback = buffer(*device.Get(), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, size);
    const D3D12_RANGE empty{0, 0};
    const D3D12_RANGE whole{0, size};
    void* memory = nullptr;
    check(upload->Map(0, &empty, &memory), "Map upload");
    std::memcpy(memory, pattern.data(), size);
    upload->Unmap(0, &whole);

    D3D12_COMMAND_QUEUE_DESC queue_desc{};
    queue_desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    check(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
    check(device->CreateCommandAllocator(queue_desc.Type, IID_PPV_ARGS(&allocator)), "CreateCommandAllocator");
    check(device->CreateCommandList(0, queue_desc.Type, allocator.Get(), nullptr, IID_PPV_ARGS(&list)), "CreateCommandList");
    check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");

    list->CopyBufferRegion(local.Get(), 0, upload.Get(), 0, size);
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition = {local.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                          D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE};
    list->ResourceBarrier(1, &barrier);
    list->CopyBufferRegion(readback.Get(), 0, local.Get(), 0, size);
    check(list->Close(), "Close");
    ID3D12CommandList* lists[]{list.Get()};
    queue->ExecuteCommandLists(1, lists);
    check(queue->Signal(fence.Get(), 1), "Signal");
    HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!event) throw std::runtime_error("CreateEventW");
    const HRESULT registered = fence->SetEventOnCompletion(1, event);
    const DWORD waited = SUCCEEDED(registered) ? WaitForSingleObject(event, 10000) : WAIT_FAILED;
    // Keep an outstanding registration alive until process exit on a timeout.
    if (waited == WAIT_OBJECT_0 || FAILED(registered)) CloseHandle(event);
    check(registered, "SetEventOnCompletion");
    check(device->GetDeviceRemovedReason(), "GetDeviceRemovedReason");
    if (waited != WAIT_OBJECT_0 || fence->GetCompletedValue() != 1) throw std::runtime_error("Fence did not complete");

    check(readback->Map(0, &whole, &memory), "Map readback");
    const bool match = std::memcmp(memory, pattern.data(), size) == 0;
    readback->Unmap(0, &empty);
    if (!match) throw std::runtime_error("Readback does not match the CPU reference bytes");
}

static void verify_partial_upload_on_two_queues() {
    ComPtr<IDXGIFactory4> factory;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
    ComPtr<IDXGIAdapter> adapter;
    check(factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter)), "EnumWarpAdapter");
    ComPtr<ID3D12Device> device;
    check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)), "D3D12CreateDevice");

    constexpr UINT64 size = 4096;
    constexpr UINT64 start = 373;
    constexpr UINT64 length = 1117;
    std::array<unsigned char, size> expected{};
    for (size_t i = 0; i < expected.size(); ++i) {
        expected[i] = static_cast<unsigned char>((13 * i + 7) % 256);
    }
    // Both CPU ranges are initialized once and live through all signals.
    auto upload = buffer(*device.Get(), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, 2 * size);
    auto local = buffer(*device.Get(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, size);
    auto readback = buffer(*device.Get(), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, size);
    const D3D12_RANGE empty{0, 0}, written{0, 2 * size}, whole{0, size};
    void* memory = nullptr;
    check(upload->Map(0, &empty, &memory), "Map upload");
    std::memcpy(memory, expected.data(), size);
    std::memset(static_cast<unsigned char*>(memory) + size, 0xa5, size);
    upload->Unmap(0, &written);

    const auto make_queue = [&device](D3D12_COMMAND_LIST_TYPE type) {
        D3D12_COMMAND_QUEUE_DESC desc{};
        desc.Type = type;
        ComPtr<ID3D12CommandQueue> queue;
        check(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
        return queue;
    };
    auto copy = make_queue(D3D12_COMMAND_LIST_TYPE_COPY);
    auto direct = make_queue(D3D12_COMMAND_LIST_TYPE_DIRECT);
    ComPtr<ID3D12Fence> fence;
    check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");
    ComPtr<ID3D12CommandAllocator> copy_alloc[2], direct_alloc;
    ComPtr<ID3D12GraphicsCommandList> initial, patch, verify;
    for (auto& allocator : copy_alloc) {
        check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY, IID_PPV_ARGS(&allocator)), "Copy allocator");
    }
    check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&direct_alloc)), "Direct allocator");
    check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, copy_alloc[0].Get(), nullptr,
                                   IID_PPV_ARGS(&initial)), "Initial list");
    check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, copy_alloc[1].Get(), nullptr,
                                   IID_PPV_ARGS(&patch)), "Patch list");
    check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, direct_alloc.Get(), nullptr,
                                   IID_PPV_ARGS(&verify)), "Readback list");

    initial->CopyBufferRegion(local.Get(), 0, upload.Get(), 0, size);
    patch->CopyBufferRegion(local.Get(), start, upload.Get(), size, length);
    verify->CopyBufferRegion(readback.Get(), 0, local.Get(), 0, size);
    const auto send = [](ID3D12CommandQueue& queue, ID3D12GraphicsCommandList& list) {
        check(list.Close(), "Close");
        ID3D12CommandList* lists[]{&list};
        queue.ExecuteCommandLists(1, lists);
    };
    send(*copy.Get(), *initial.Get());
    send(*copy.Get(), *patch.Get());
    check(copy->Signal(fence.Get(), 1), "COPY Signal");
    check(direct->Wait(fence.Get(), 1), "DIRECT Wait");
    send(*direct.Get(), *verify.Get());
    check(direct->Signal(fence.Get(), 2), "DIRECT Signal");
    HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!event) throw std::runtime_error("CreateEventW");
    const HRESULT registered = fence->SetEventOnCompletion(2, event);
    const DWORD waited = SUCCEEDED(registered) ? WaitForSingleObject(event, 10000) : WAIT_FAILED;
    if (waited == WAIT_OBJECT_0 || FAILED(registered)) CloseHandle(event);
    check(registered, "SetEventOnCompletion");
    check(device->GetDeviceRemovedReason(), "GetDeviceRemovedReason");
    if (waited != WAIT_OBJECT_0 || fence->GetCompletedValue() != 2) throw std::runtime_error("Fence did not complete");

    std::memset(expected.data() + start, 0xa5, length);
    check(readback->Map(0, &whole, &memory), "Map readback");
    const bool match = std::memcmp(memory, expected.data(), size) == 0;
    readback->Unmap(0, &empty);
    if (!match) throw std::runtime_error("Partial update damaged bytes or crossed the queue dependency");
}

int main() {
    try {
        verify_copy();
        std::puts("PASS: WARP upload-to-default-to-readback bytes and fence");
        verify_partial_upload_on_two_queues();
        std::puts("PASS: persistent default buffer, byte-exact partial update and COPY-to-DIRECT fence");
        return 0;
    } catch (const std::exception& failure) {
        std::fprintf(stderr, "%s\n", failure.what());
        return 1;
    }
}
