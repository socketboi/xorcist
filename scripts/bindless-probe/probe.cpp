// Two typed descriptor generations over the same reserved textures. Keep the old
// slots and command resources alive until the consuming Direct queue completes.
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <fstream>
#include <iterator>
#include <vector>

using Microsoft::WRL::ComPtr;
static void check(HRESULT hr) {
    if (FAILED(hr)) {
        std::fprintf(stderr, "D3D12 failure: 0x%08lx\n", static_cast<unsigned long>(hr));
        std::exit(1);
    }
}
static ComPtr<ID3D12Resource> buffer(ID3D12Device* device, D3D12_HEAP_TYPE type, UINT64 bytes,
                                    D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = type;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = flags;
    ComPtr<ID3D12Resource> resource;
    check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(&resource)));
    return resource;
}

static void transition(ID3D12GraphicsCommandList* list, ID3D12Resource* resource,
                       D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Transition = {resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
    list->ResourceBarrier(1, &barrier);
}

int main() {
    ComPtr<ID3D12Debug> debug;
    check(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)));
    debug->EnableDebugLayer();
    ComPtr<IDXGIFactory6> factory;
    check(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)));
    ComPtr<IDXGIAdapter1> adapter;
    DXGI_ADAPTER_DESC1 desc{};
    for (UINT n = 0; ; ++n) {
        check(factory->EnumAdapterByGpuPreference(n, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)));
        check(adapter->GetDesc1(&desc));
        if (desc.VendorId == 0x10de && std::wcsstr(desc.Description, L"RTX 4080 SUPER") != nullptr) break;
    }
    std::wprintf(L"%ls\n", desc.Description);
    ComPtr<ID3D12Device> device;
    check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)));

    std::ifstream file("probe.dxil", std::ios::binary);
    std::vector<char> code((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (code.empty()) return 2;
    ComPtr<ID3D12RootSignature> root;
    check(device->CreateRootSignature(0, code.data(), code.size(), IID_PPV_ARGS(&root)));
    D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc{};
    psoDesc.pRootSignature = root.Get();
    psoDesc.CS = {code.data(), code.size()};
    ComPtr<ID3D12PipelineState> pso;
    check(device->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(&pso)));
    std::ifstream producerFile("produce.dxil", std::ios::binary);
    std::vector<char> producerCode((std::istreambuf_iterator<char>(producerFile)), std::istreambuf_iterator<char>());
    if (producerCode.empty()) return 2;
    psoDesc.CS = {producerCode.data(), producerCode.size()};
    ComPtr<ID3D12PipelineState> producer;
    check(device->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(&producer)));

    constexpr unsigned width = 128;
    constexpr UINT64 tileBytes = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    D3D12_RESOURCE_DESC texDesc{};
    texDesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    texDesc.Width = width;
    texDesc.Height = width;
    texDesc.DepthOrArraySize = texDesc.MipLevels = 1;
    texDesc.SampleDesc.Count = 1;
    texDesc.Format = DXGI_FORMAT_R32_UINT;
    texDesc.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
    std::array<ComPtr<ID3D12Resource>, 2> textures;
    for (auto& texture : textures) {
        check(device->CreateReservedResource(&texDesc, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&texture)));
        UINT tiles = 0;
        device->GetResourceTiling(texture.Get(), &tiles, nullptr, nullptr, nullptr, 0, nullptr);
        if (tiles != 1) return 7;
    }
    D3D12_HEAP_DESC tileDesc{};
    tileDesc.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
    tileDesc.SizeInBytes = 4 * tileBytes;
    tileDesc.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES;
    ComPtr<ID3D12Heap> tileHeap;
    check(device->CreateHeap(&tileDesc, IID_PPV_ARGS(&tileHeap)));

    D3D12_DESCRIPTOR_HEAP_DESC srvDesc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
    ComPtr<ID3D12DescriptorHeap> srvHeap;
    check(device->CreateDescriptorHeap(&srvDesc, IID_PPV_ARGS(&srvHeap)));
    const auto stride = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    const auto makeSlots = [&](unsigned first) {
        auto slot = srvHeap->GetCPUDescriptorHandleForHeapStart();
        slot.ptr += first * stride;
        for (unsigned i = 0; i < textures.size(); ++i) {
            const auto view = first == 0 ? i : textures.size() - 1 - i;
            device->CreateShaderResourceView(textures[view].Get(), nullptr, slot);
            slot.ptr += stride;
        }
    };

    auto upload = buffer(device.Get(), D3D12_HEAP_TYPE_UPLOAD, 4 * tileBytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    uint32_t* texels;
    check(upload->Map(0, nullptr, reinterpret_cast<void**>(&texels)));
    for (unsigned tile = 0; tile < 4; ++tile) {
        for (unsigned i = 0; i < width * width; ++i) texels[tile * width * width + i] = 10000 * (tile + 1) + i;
    }
    upload->Unmap(0, nullptr);
    auto requests = buffer(device.Get(), D3D12_HEAP_TYPE_DEFAULT, 128, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);

    auto tagUpload = buffer(device.Get(), D3D12_HEAP_TYPE_UPLOAD, 2 * 64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    auto tags = buffer(device.Get(), D3D12_HEAP_TYPE_DEFAULT, 2 * 64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
    // Guest index, leased slot, typed-view tag and backing generation.
    constexpr std::array<std::array<uint32_t, 4>, 8> records{{
        {13,0,3,7},{195,1,2,7},{4567,0,3,6},{999999,1,3,7},
        {13,3,3,8},{195,2,2,8},{4567,0,3,7},{999999,2,3,8}
    }};
    void* tagBytes;
    check(tagUpload->Map(0, nullptr, &tagBytes));
    std::memcpy(tagBytes, records.data(), sizeof(records));
    tagUpload->Unmap(0, nullptr);

    D3D12_COMMAND_QUEUE_DESC copyDesc{};
    copyDesc.Type = D3D12_COMMAND_LIST_TYPE_COPY;
    ComPtr<ID3D12CommandQueue> copyQueue;
    ComPtr<ID3D12CommandAllocator> copyAllocator;
    ComPtr<ID3D12GraphicsCommandList> copy;
    check(device->CreateCommandQueue(&copyDesc, IID_PPV_ARGS(&copyQueue)));
    check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY, IID_PPV_ARGS(&copyAllocator)));
    check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, copyAllocator.Get(), nullptr, IID_PPV_ARGS(&copy)));
    copy->CopyBufferRegion(tags.Get(), 0, tagUpload.Get(), 0, sizeof(records));
    check(copy->Close());
    ID3D12CommandList* copies[] = {copy.Get()};
    copyQueue->ExecuteCommandLists(1, copies);
    ComPtr<ID3D12Fence> published;
    check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&published)));
    check(copyQueue->Signal(published.Get(), 1));

    auto output = buffer(device.Get(), D3D12_HEAP_TYPE_DEFAULT, 128, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    auto readback = buffer(device.Get(), D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_COMMAND_QUEUE_DESC queueDesc{};
    ComPtr<ID3D12CommandQueue> queue;
    check(device->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&queue)));
    check(queue->Wait(published.Get(), 1));
    ComPtr<ID3D12Fence> fence, gate;
    check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
    check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate)));
    HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!event) return 3;
    std::array<ComPtr<ID3D12CommandAllocator>, 2> allocators;
    std::array<ComPtr<ID3D12GraphicsCommandList>, 2> lists;
    makeSlots(0);
    for (unsigned epoch = 0; epoch < 2; ++epoch) {
        auto& allocator = allocators[epoch];
        auto& list = lists[epoch];
        check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)));
        check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), producer.Get(), IID_PPV_ARGS(&list)));
        // Mapping updates follow all previous submissions on this same queue.
        // The second generation names independent tiles, with no inherited pixels.
        for (unsigned i = 0; i < textures.size(); ++i) {
            const D3D12_TILED_RESOURCE_COORDINATE tile{};
            const UINT count = 1;
            const UINT physical = 2 * epoch + i;
            queue->UpdateTileMappings(textures[i].Get(), 1, &tile, nullptr, tileHeap.Get(), 1, nullptr, &physical, &count,
                                      D3D12_TILE_MAPPING_FLAG_NONE);
            transition(list.Get(), textures[i].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            D3D12_TEXTURE_COPY_LOCATION dst{};
            dst.pResource = textures[i].Get();
            D3D12_TEXTURE_COPY_LOCATION src{};
            src.pResource = upload.Get();
            src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            src.PlacedFootprint = {physical * tileBytes, {DXGI_FORMAT_R32_UINT, width, width, 1, width * sizeof(uint32_t)}};
            list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
            transition(list.Get(), textures[i].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        }
        transition(list.Get(), output.Get(), D3D12_RESOURCE_STATE_COMMON,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        transition(list.Get(), tags.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        ID3D12DescriptorHeap* heaps[] = {srvHeap.Get()};
        list->SetDescriptorHeaps(1, heaps);
        list->SetComputeRootSignature(root.Get());
        transition(list.Get(), requests.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        list->SetComputeRootUnorderedAccessView(2, requests->GetGPUVirtualAddress());
        list->Dispatch(1, 1, 1);
        transition(list.Get(), requests.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        list->SetPipelineState(pso.Get());
        list->SetComputeRootShaderResourceView(0, requests->GetGPUVirtualAddress());
        list->SetComputeRootShaderResourceView(1, tags->GetGPUVirtualAddress() + epoch * 64);
        list->SetComputeRootUnorderedAccessView(2, output->GetGPUVirtualAddress());
        const uint32_t tableInfo[] = {7 + epoch, 4};
        list->SetComputeRoot32BitConstants(3, 2, tableInfo, 0);
        list->Dispatch(1, 1, 1);
        for (auto& texture : textures) {
            transition(list.Get(), texture.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
        }
        transition(list.Get(), output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyBufferRegion(readback.Get(), epoch * 128, output.Get(), 0, 128);
        check(list->Close());
        if (epoch == 0) check(queue->Wait(gate.Get(), 1));
        ID3D12CommandList* commands[] = {list.Get()};
        queue->ExecuteCommandLists(1, commands);
        check(queue->Signal(fence.Get(), epoch + 1));
        if (epoch == 0) {
            // The first flight is still blocked. Publishing the next slots
            // must leave all first-generation descriptors and resources alive.
            if (fence->GetCompletedValue() != 0) return 8;
            makeSlots(2);
            check(gate->Signal(1));
        }
    }
    check(fence->SetEventOnCompletion(2, event));
    if (WaitForSingleObject(event, 10000) != WAIT_OBJECT_0) return 4;
    CloseHandle(event);
    uint32_t* values;
    check(readback->Map(0, nullptr, reinterpret_cast<void**>(&values)));
    for (unsigned epoch = 0; epoch < 2; ++epoch) {
        for (unsigned lane = 0; lane < 32; ++lane) {
            const unsigned selection = lane % 5;
            const uint32_t expected = selection < 2 ? 10000 * (2 * epoch + selection + 1) + lane : 0xffffffff;
            const auto actual = values[32 * epoch + lane];
            if (actual != expected) {
                std::fprintf(stderr, "generation %u lane %u: got %08x expected %08x\n", 7 + epoch, lane, actual, expected);
                return 5;
            }
        }
    }
    readback->Unmap(0, nullptr);
    check(device->GetDeviceRemovedReason());
    ComPtr<ID3D12InfoQueue> info;
    check(device.As(&info));
    bool benign = true;
    for (UINT64 i = 0; i < info->GetNumStoredMessages(); ++i) {
        SIZE_T bytes = 0;
        check(info->GetMessage(i, nullptr, &bytes));
        std::vector<char> messageBytes(bytes);
        auto* message = reinterpret_cast<D3D12_MESSAGE*>(messageBytes.data());
        check(info->GetMessage(i, message, &bytes));
        std::fprintf(stderr, "D3D12 severity %u id %u: %s\n", message->Severity, message->ID, message->pDescription);
        benign &= message->Severity > D3D12_MESSAGE_SEVERITY_WARNING;
    }
    if (!benign) return 6;
    std::puts("64 GPU-produced indices matched through sparse typed lookup, Copy-to-Direct publication, remap and fence-held slots");
}
