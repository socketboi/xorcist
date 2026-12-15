#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <array>
#include <algorithm>
#include <bit>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <cwchar>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Microsoft::WRL::ComPtr;
using Vec = std::array<float, 3>;
using Matrix = std::array<float, 12>;
using Row = std::array<UINT, 64>;
using Ray = std::array<float, 8>;
using Address = D3D12_GPU_VIRTUAL_ADDRESS;

constexpr Matrix identity{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};

static void check(HRESULT hr) {
    if (FAILED(hr)) {
        char text[32];
        std::snprintf(text, sizeof(text), "HRESULT 0x%08lx", static_cast<unsigned long>(hr));
        throw std::runtime_error(text);
    }
}

static void require(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

static UINT bits(float f) { return std::bit_cast<UINT>(f); }
static float value(UINT u) { return std::bit_cast<float>(u); }

static Vec transform(const Matrix& m, const Vec& v, float w) {
    Vec result{};
    for (size_t r = 0; r < 3; ++r)
        result[r] = static_cast<float>(double(m[4*r]) * v[0] + double(m[4*r+1]) * v[1] +
                                      double(m[4*r+2]) * v[2] + double(m[4*r+3]) * w);
    return result;
}

static Matrix inverse(const Matrix& m) {
    // The test transforms are scaled permutations of the three axes.
    Matrix inv{};
    for (size_t r = 0; r < 3; ++r)
        for (size_t c = 0; c < 3; ++c)
            if (m[4*r+c]) inv[4*c+r] = 1.f / m[4*r+c];
    const auto t = transform(inv, {m[3], m[7], m[11]}, 0);
    for (size_t i = 0; i < 3; ++i) inv[4*i+3] = -t[i];
    return inv;
}

template<typename T, size_t N>
static void words(const std::array<T, N>& a, size_t n = N) {
    std::printf("[");
    for (size_t i = 0; i < n; ++i) {
        const auto u = std::bit_cast<UINT>(a[i]);
        std::printf("%s\"%08x\"", i ? "," : "", u);
    }
    std::printf("]");
}

static bool floats_equal(const Row& r, size_t offset, const auto& expected) {
    for (size_t i = 0; i < expected.size(); ++i)
        if (value(r[offset+i]) != expected[i]) return false;
    return true;
}

static void ulps(std::span<const UINT> expected, std::span<const UINT> actual, UINT64 floats) {
    const auto ordered = [](UINT raw) -> INT64 {
        const auto magnitude = static_cast<INT64>(raw & 0x7fffffffu);
        return raw & 0x80000000u ? -magnitude : magnitude;
    };
    std::printf("[");
    for (size_t i = 0; i < expected.size(); ++i) {
        if (i) std::printf(",");
        if ((floats & (UINT64{1} << i)) && std::isfinite(value(expected[i])) && std::isfinite(value(actual[i])))
            std::printf("%lld", static_cast<long long>(ordered(actual[i]) - ordered(expected[i])));
        else
            std::printf("null");
    }
    std::printf("]");
}

struct Commands {
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList4> list;
};

struct As {
    ComPtr<ID3D12Resource> data, scratch;
    Address va() const { return data->GetGPUVirtualAddress(); }
};

struct Dx {
    ComPtr<IDXGIAdapter1> adapter;
    ComPtr<ID3D12Device5> device;
    ComPtr<ID3D12CommandQueue> direct, compute;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> pso;
    UINT64 ticket = 0;
    D3D12_FEATURE_DATA_SHADER_MODEL sm{D3D_SHADER_MODEL_6_7};
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 waves{};

    bool open(const wchar_t* adapter_hint, bool require_dxr) {
        ComPtr<IDXGIFactory6> dxgi;
        check(CreateDXGIFactory2(0, IID_PPV_ARGS(&dxgi)));
        const bool warp = !_wcsicmp(adapter_hint, L"WARP");
        for (UINT i = 0; !warp || i == 0; ++i) {
            const auto enumerated = warp ? dxgi->EnumWarpAdapter(IID_PPV_ARGS(&adapter)) :
                dxgi->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter));
            if (enumerated == DXGI_ERROR_NOT_FOUND) break;
            check(enumerated);
            DXGI_ADAPTER_DESC1 desc{};
            check(adapter->GetDesc1(&desc));
            if (warp != bool(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) ||
                (!warp && *adapter_hint && FindStringOrdinal(FIND_FROMSTART, desc.Description, -1, adapter_hint, -1, TRUE) < 0))
                continue;
            if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)))) continue;
            D3D12_FEATURE_DATA_D3D12_OPTIONS5 rt{};
            const auto raytracing = device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &rt, sizeof(rt));
            if (require_dxr && (FAILED(raytracing) || rt.RaytracingTier < D3D12_RAYTRACING_TIER_1_1)) continue;
            if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) ||
                sm.HighestShaderModel < D3D_SHADER_MODEL_6_5) continue;
            check(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &waves, sizeof(waves)));
            D3D12_FEATURE_DATA_ARCHITECTURE1 arch{};
            check(device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &arch, sizeof(arch)));
            LARGE_INTEGER driver{};
            const auto driver_query = adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &driver);
            if (!warp) check(driver_query);
            char description[512]{};
            WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, description, sizeof(description), nullptr, nullptr);
            std::printf("{\"adapter\":\"%s\",\"vendor\":%u,\"device\":%u,\"driver\":\"%u.%u.%u.%u\","
                        "\"shaderModel\":%u,\"dxrTier\":%u,\"waveMin\":%u,\"waveMax\":%u,\"uma\":%s,"
                        "\"vram\":%llu,\"shared\":%llu}\n",
                        description, desc.VendorId, desc.DeviceId, HIWORD(driver.HighPart),
                        LOWORD(driver.HighPart), HIWORD(driver.LowPart), LOWORD(driver.LowPart),
                        sm.HighestShaderModel, rt.RaytracingTier, waves.WaveLaneCountMin, waves.WaveLaneCountMax,
                        arch.UMA ? "true" : "false", static_cast<unsigned long long>(desc.DedicatedVideoMemory),
                        static_cast<unsigned long long>(desc.SharedSystemMemory));
            direct = queue(D3D12_COMMAND_LIST_TYPE_DIRECT);
            compute = queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
            check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
            return true;
        }
        return false;
    }

    ComPtr<ID3D12CommandQueue> queue(D3D12_COMMAND_LIST_TYPE type) {
        ComPtr<ID3D12CommandQueue> q;
        D3D12_COMMAND_QUEUE_DESC desc{};
        desc.Type = type;
        check(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&q)));
        return q;
    }

    void pipeline(const wchar_t* path, bool lifted = false) {
        std::ifstream file(std::filesystem::path{path}, std::ios::binary);
        const std::vector<char> code((std::istreambuf_iterator<char>(file)), {});
        require(!code.empty(), "missing DXIL");
        if (lifted) {
            std::array<D3D12_ROOT_PARAMETER1, 2> params{};
            params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            params[0].Constants = {0, 0, 8};
            params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
            params[1].Descriptor = {230, 1, D3D12_ROOT_DESCRIPTOR_FLAG_NONE};
            D3D12_VERSIONED_ROOT_SIGNATURE_DESC signature{};
            signature.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
            signature.Desc_1_1.NumParameters = static_cast<UINT>(params.size());
            signature.Desc_1_1.pParameters = params.data();
            signature.Desc_1_1.Flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
            ComPtr<ID3DBlob> serialised;
            check(D3D12SerializeVersionedRootSignature(&signature, &serialised, nullptr));
            check(device->CreateRootSignature(0, serialised->GetBufferPointer(), serialised->GetBufferSize(),
                                               IID_PPV_ARGS(&root)));
        } else {
            check(device->CreateRootSignature(0, code.data(), code.size(), IID_PPV_ARGS(&root)));
        }
        D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
        desc.pRootSignature = root.Get();
        desc.CS = {code.data(), code.size()};
        check(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso)));
    }

    ComPtr<ID3D12Resource> buffer(UINT64 bytes, D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES state,
                                  D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = type;
        heap.CreationNodeMask = heap.VisibleNodeMask = 1;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = bytes;
        desc.Height = 1;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        desc.Flags = flags;
        ComPtr<ID3D12Resource> result;
        check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                               IID_PPV_ARGS(&result)));
        return result;
    }

    ComPtr<ID3D12Resource> uav(UINT64 bytes, D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
        return buffer(bytes, D3D12_HEAP_TYPE_DEFAULT, state, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    }

    ComPtr<ID3D12Resource> upload(const void* bytes, size_t size) {
        auto out = buffer(size, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        void* ptr = nullptr;
        const D3D12_RANGE no_read{};
        check(out->Map(0, &no_read, &ptr));
        std::memcpy(ptr, bytes, size);
        out->Unmap(0, nullptr);
        return out;
    }

    Commands commands(D3D12_COMMAND_LIST_TYPE type = D3D12_COMMAND_LIST_TYPE_DIRECT) {
        Commands cmd;
        check(device->CreateCommandAllocator(type, IID_PPV_ARGS(&cmd.allocator)));
        check(device->CreateCommandList(0, type, cmd.allocator.Get(), nullptr, IID_PPV_ARGS(&cmd.list)));
        return cmd;
    }

    static void submit(ID3D12CommandQueue* queue, const Commands& cmd) {
        check(cmd.list->Close());
        ID3D12CommandList* lists[]{cmd.list.Get()};
        queue->ExecuteCommandLists(1, lists);
    }

    UINT64 issue(ID3D12CommandQueue* queue, const Commands& cmd) {
        submit(queue, cmd);
        check(queue->Signal(fence.Get(), ++ticket));
        return ticket;
    }

    void wait(UINT64 completed, ID3D12Fence* completion = nullptr) {
        HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        require(event != nullptr, "CreateEventW");
        const auto hr = (completion ? completion : fence.Get())->SetEventOnCompletion(completed, event);
        const DWORD result = SUCCEEDED(hr) ? WaitForSingleObject(event, 10000) : WAIT_FAILED;
        CloseHandle(event);
        check(hr);
        require(result == WAIT_OBJECT_0, "DXR fence timed out");
        check(device->GetDeviceRemovedReason());
    }

    As as(const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS& inputs) {
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info{};
        device->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &info);
        require(info.ResultDataMaxSizeInBytes && info.ScratchDataSizeInBytes, "invalid AS size");
        return {uav(info.ResultDataMaxSizeInBytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE),
                uav((std::max)(info.ScratchDataSizeInBytes, info.UpdateScratchDataSizeInBytes))};
    }

    static void build(const Commands& cmd, const As& as,
                      D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs,
                      Address source = 0) {
        if (source) inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
        const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC desc{
            as.va(), inputs, source, as.scratch->GetGPUVirtualAddress()};
        cmd.list->BuildRaytracingAccelerationStructure(&desc, 0, nullptr);
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        cmd.list->ResourceBarrier(1, &barrier);
    }

    void dispatch(const Commands& cmd, Address scene, Address input,
                  ID3D12Resource* output, ID3D12Resource* readback, UINT count, UINT threads = 1,
                  ID3D12QueryHeap* timestamps = nullptr, UINT timestamp_index = 0,
                  ID3D12DescriptorHeap* lifted_heap = nullptr, UINT lifted_cutoff = 0) {
        if (lifted_heap) {
            ID3D12DescriptorHeap* heaps[]{lifted_heap};
            cmd.list->SetDescriptorHeaps(1, heaps);
        }
        cmd.list->SetComputeRootSignature(root.Get());
        cmd.list->SetPipelineState(pso.Get());
        if (lifted_heap) {
            const std::array<UINT, 8> constants{lifted_cutoff};
            cmd.list->SetComputeRoot32BitConstants(0, static_cast<UINT>(constants.size()), constants.data(), 0);
            cmd.list->SetComputeRootShaderResourceView(1, scene);
        } else {
            cmd.list->SetComputeRootShaderResourceView(0, scene);
            cmd.list->SetComputeRootShaderResourceView(1, input);
            cmd.list->SetComputeRootUnorderedAccessView(2, output->GetGPUVirtualAddress());
        }
        if (timestamps) cmd.list->EndQuery(timestamps, D3D12_QUERY_TYPE_TIMESTAMP, timestamp_index);
        cmd.list->Dispatch(count / threads, 1, 1);
        if (timestamps) cmd.list->EndQuery(timestamps, D3D12_QUERY_TYPE_TIMESTAMP, timestamp_index + 1);
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition = {output, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                              D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE};
        cmd.list->ResourceBarrier(1, &barrier);
        cmd.list->CopyBufferRegion(readback, 0, output, 0, count * sizeof(Row));
    }

    std::vector<Row> run(bool procedural, bool opaque, const Matrix& matrix, const auto& inputs,
                         std::span<const D3D12_RAYTRACING_AABB> boxes = {}, bool timed = false,
                         UINT lifted_cutoff = UINT_MAX, bool lifted_candidates = false,
                         std::span<const float> authored_triangles = {},
                         const Matrix* second_instance = nullptr,
                         const std::array<UINT, 2>* waterfall_words = nullptr, UINT dispatch_threads = 0,
                         UINT first_instance_id = 0) {
        const std::array<float, 27> triangles{
            -1, -1, 3, 1, -1, 3, 0, 1, 3,
            -1, -1, 4, 1, -1, 4, 0, 1, 4,
            -1, -1, 5, 1, -1, 5, 0, 1, 5,
        };
        if (authored_triangles.empty())
            authored_triangles = std::span{triangles.data(), lifted_candidates ? 27u : 9u};
        const auto vertex_count = static_cast<UINT>(authored_triangles.size() / 3);
        const D3D12_RAYTRACING_AABB box{-2, -2, 2, 2, 2, 4};
        const bool wave = !boxes.empty();
        const bool lifted = lifted_cutoff != UINT_MAX;
        if (boxes.empty()) boxes = std::span{&box, 1};
        auto vertices = procedural ? upload(boxes.data(), boxes.size_bytes()) :
            upload(authored_triangles.data(), authored_triangles.size_bytes());
        auto rays = upload(inputs.data(), inputs.size()*sizeof(inputs[0]));
        D3D12_RAYTRACING_GEOMETRY_DESC geom{};
        geom.Flags = opaque ? D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE :
            D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION;
        if (procedural) {
            geom.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS;
            geom.AABBs = {boxes.size(), {vertices->GetGPUVirtualAddress(), sizeof(box)}};
        } else {
            geom.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
            geom.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
            geom.Triangles.VertexCount = vertex_count;
            geom.Triangles.VertexBuffer = {vertices->GetGPUVirtualAddress(), sizeof(Vec)};
        }
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS bottom{};
        bottom.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
        bottom.NumDescs = 1;
        bottom.pGeometryDescs = &geom;
        auto blas = as(bottom);
        As other{};
        std::array<D3D12_RAYTRACING_INSTANCE_DESC, 2> inst{};
        std::memcpy(inst[0].Transform, matrix.data(), sizeof(matrix));
        inst[0].InstanceID = first_instance_id;
        inst[0].InstanceMask = 255;
        inst[0].AccelerationStructure = blas.va();
        UINT instance_count = 1;
        if (second_instance) {
            other = as(bottom);
            std::memcpy(inst[1].Transform, second_instance->data(), sizeof(matrix));
            inst[1].InstanceID = 1;
            inst[1].InstanceMask = 255;
            inst[1].AccelerationStructure = other.va();
            ++instance_count;
        }
        auto instances = upload(inst.data(), instance_count * sizeof(inst[0]));
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS top{};
        top.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        top.NumDescs = instance_count;
        top.InstanceDescs = instances->GetGPUVirtualAddress();
        auto tlas = as(top);
        auto cmd = commands(D3D12_COMMAND_LIST_TYPE_COMPUTE);
        build(cmd, blas, bottom);
        if (second_instance) build(cmd, other, bottom);
        build(cmd, tlas, top);
        check(direct->Wait(fence.Get(), issue(compute.Get(), cmd)));
        const auto count = static_cast<UINT>(inputs.size());
        const auto bytes = count * sizeof(Row);
        auto output = uav(bytes, wave || lifted ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        auto readback = buffer(count * sizeof(Row), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        auto trace = commands();
        ComPtr<ID3D12Resource> initial_output;
        if (wave || lifted) {
            Row initial{};
            initial.fill(0xdeadbeef);
            if (wave) initial[3] = 0;
            const std::vector<Row> rows(count, initial);
            initial_output = upload(rows.data(), bytes);
            trace.list->CopyBufferRegion(output.Get(), 0, initial_output.Get(), 0, bytes);
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Transition = {output.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                  D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
            trace.list->ResourceBarrier(1, &barrier);
        }
        ComPtr<ID3D12DescriptorHeap> lifted_heap;
        std::array<ComPtr<ID3D12Resource>, 2> waterfall_buffers{}, waterfall_uploads{};
        if (lifted) {
            const D3D12_DESCRIPTOR_HEAP_DESC heap{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, waterfall_words ? 3u : 1u,
                                                  D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
            check(device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&lifted_heap)));
            D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
            view.Format = DXGI_FORMAT_R32_TYPELESS;
            view.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            view.Buffer.NumElements = static_cast<UINT>(bytes / sizeof(UINT));
            view.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
            device->CreateUnorderedAccessView(output.Get(), nullptr, &view,
                                               lifted_heap->GetCPUDescriptorHandleForHeapStart());
            if (waterfall_words) {
                auto descriptor = lifted_heap->GetCPUDescriptorHandleForHeapStart();
                const auto stride = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                view.Buffer.NumElements = 1;
                for (size_t i = 0; i < waterfall_buffers.size(); ++i) {
                    waterfall_uploads[i] = upload(&(*waterfall_words)[i], sizeof(UINT));
                    waterfall_buffers[i] = uav(sizeof(UINT), D3D12_RESOURCE_STATE_COPY_DEST);
                    const auto buffer = waterfall_buffers[i].Get();
                    trace.list->CopyBufferRegion(buffer, 0, waterfall_uploads[i].Get(), 0, sizeof(UINT));
                    D3D12_RESOURCE_BARRIER transition{};
                    transition.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    transition.Transition = {buffer, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                             D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
                    trace.list->ResourceBarrier(1, &transition);
                    descriptor.ptr += stride;
                    device->CreateUnorderedAccessView(buffer, nullptr, &view, descriptor);
                }
            }
        }
        ComPtr<ID3D12QueryHeap> timestamps;
        ComPtr<ID3D12Resource> times;
        if (timed) {
            const D3D12_QUERY_HEAP_DESC desc{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0};
            check(device->CreateQueryHeap(&desc, IID_PPV_ARGS(&timestamps)));
            times = buffer(16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        }
        dispatch(trace, tlas.va(), rays->GetGPUVirtualAddress(), output.Get(), readback.Get(), count,
                 dispatch_threads ? dispatch_threads : wave || lifted ? 64 : 1,
                 timestamps.Get(), 0, lifted_heap.Get(), lifted_cutoff);
        if (timed)
            trace.list->ResolveQueryData(timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, times.Get(), 0);
        wait(issue(direct.Get(), trace));
        void* ptr = nullptr;
        if (timed) {
            UINT64 frequency = 0;
            check(direct->GetTimestampFrequency(&frequency));
            check(times->Map(0, nullptr, &ptr));
            std::array<UINT64, 2> ticks{};
            std::memcpy(ticks.data(), ptr, sizeof(ticks));
            const D3D12_RANGE no_write{};
            times->Unmap(0, &no_write);
            require(frequency && ticks[1] >= ticks[0], "invalid GPU timing");
            std::printf("{\"gpuNs\":%.1f}\n", double(ticks[1] - ticks[0]) * 1.0e9 / double(frequency));
        }
        check(readback->Map(0, nullptr, &ptr));
        const auto* rows = static_cast<const Row*>(ptr);
        std::vector<Row> result(rows, rows + count);
        readback->Unmap(0, nullptr);
        return result;
    }
};

using WaveInput = std::array<UINT, 2>;

static std::array<UINT, 3> nested_reference(WaveInput input) {
    std::array<UINT, 3> results{};
    const auto [limit, payload] = input;
    for (UINT step = 0; step < limit; ++step) {
        if ((step % 2) != ((payload / 16) % 2)) {
            const UINT children = (step + payload / 128) % 3 + 1;
            ++results[0];
            results[1] += children;
            results[2] += children * (children + 1) / 2;
        }
    }
    return results;
}

static Row wave_reference(std::span<const WaveInput, 64> lanes, UINT lane, UINT width, bool frontier) {
    const auto [count, payload] = lanes[lane];
    UINT digest = 2166136261u, total = 0;
    UINT64 initial = 0;
    for (UINT peer = 0; peer < lanes.size(); ++peer) {
        total += lanes[peer][0];
        if (lanes[peer][0]) initial |= UINT64{1} << peer;
    }
    // A selected lane participates once per callback. The corresponding
    // inner partition is the set of live lanes with the same four key bits.
    for (UINT step = 0; step < count; ++step) {
        UINT64 peers = 0;
        for (UINT peer = 0; peer < lanes.size(); ++peer)
            if (lanes[peer][0] > step && (lanes[peer][1] % 16) == (payload % 16))
                peers |= UINT64{1} << peer;
        const auto first = std::countr_zero(peers);
        const auto last = 63 - std::countl_zero(peers);
        for (UINT field : {static_cast<UINT>(peers), static_cast<UINT>(peers >> 32),
                           static_cast<UINT>(first), lanes[first][1], lanes[last][1]})
            digest = (digest ^ field) * 16777619u;
    }
    Row expected{};
    expected.fill(0xdeadbeef);
    const std::array fields{
        count, (1u << count) - 1, count * (count + 1) / 2, count, 0u, digest,
        count, total, static_cast<UINT>(initial), static_cast<UINT>(initial >> 32),
        width, 0u};
    std::copy(fields.begin(), fields.end(), expected.begin());
    expected[12] = bits(static_cast<float>(count) + 0.5f);
    expected[13] = lanes[lane ^ 32][1];
    expected[14] = count;
    expected[15] = count ? 1u : 0u;
    expected[16] = count ? 2u : 0u;
    expected[17] = bits(count ? static_cast<float>(count) : 0.5f);
    expected[18] = count ? count - 1 : ~0u;
    if (frontier) {
        UINT schedule = 2166136261u, child_schedule = 2166136261u;
        for (UINT step = 0; step < 7; ++step) {
            UINT64 active = 0;
            for (UINT peer = 0; peer < lanes.size(); ++peer)
                if (lanes[peer][0] > step) active |= UINT64{1} << peer;
            if (!active) break;
            for (UINT field : {static_cast<UINT>(active), static_cast<UINT>(active >> 32),
                               lanes[std::countr_zero(active)][1], lanes[lane ^ 32][1]})
                schedule = (schedule ^ field) * 16777619u;
            for (UINT iteration = 0; iteration < 3; ++iteration) {
                UINT64 children = 0;
                for (UINT peer = 0; peer < lanes.size(); ++peer) {
                    const auto [limit, key] = lanes[peer];
                    if (step < limit && (step % 2) != ((key / 16) % 2) &&
                        iteration < (step + key / 128) % 3 + 1)
                        children |= UINT64{1} << peer;
                }
                if (!children) break;
                for (UINT field : {static_cast<UINT>(children), static_cast<UINT>(children >> 32),
                                   lanes[std::countr_zero(children)][1], lanes[63 - std::countl_zero(children)][1]})
                    child_schedule = (child_schedule ^ field) * 16777619u;
            }
        }
        expected[19] = schedule;
        const auto nested = nested_reference(lanes[lane]);
        std::copy(nested.begin(), nested.end(), expected.begin() + 20);
        expected[23] = nested_reference(lanes[lane ^ 32])[2];
        expected[24] = child_schedule;
    }
    return expected;
}

static bool wave(Dx& dx, UINT width, bool frontier, bool cfg) {
    std::array<D3D12_RAYTRACING_AABB, 7> boxes{};
    for (UINT i = 0; i < boxes.size(); ++i) {
        const float z = 1.f + static_cast<float>(i);
        boxes[i] = {-1, -1, z - 0.125f, 1, 1, z + 0.125f};
    }
    std::vector<WaveInput> inputs;
    for (UINT group = 0; group < 8; ++group) {
        for (UINT lane = 0; lane < 64; ++lane) {
            UINT count = (lane * 5 + lane / 7 + group) % 8;
            if (group == 0 || (group == 1 && lane >= 32) || (group == 2 && lane < 32))
                count = 0;
            if (group == 3) count = lane == 31 || lane == 32 ? 7 : 0;
            if (group == 4) count = 7;
            const UINT key = group < 5 ? (lane % 32 + lane / 4 % 8) % 16 : (lane ^ (lane / 2)) % 16;
            const UINT payload = ((group * 64 + lane + 1) * 2654435761u & ~15u) | key;
            inputs.push_back({count, payload});
        }
    }
    // Give the sparse boundary case one key shared by both halves.
    inputs[3 * 64 + 31][1] &= ~15u;
    inputs[3 * 64 + 32][1] &= ~15u;

    const auto actual = dx.run(true, false, identity, inputs, boxes, cfg);
    bool pass = true;
    for (UINT i = 0; i < actual.size(); ++i) {
        const UINT group = i / 64, lane = i % 64;
        const auto expected = cfg ? Row{} :
            wave_reference(std::span<const WaveInput, 64>{inputs.data() + group * 64, 64}, lane, width, frontier);
        const bool agrees = cfg ? actual[i][4] == 0 && actual[i][10] == width : actual[i] == expected;
        pass &= agrees;
        std::printf("{\"case\":\"%s\",\"width\":%u,\"group\":%u,\"lane\":%u,\"match\":%s,\"input\":",
                    cfg ? "cfg" : "wave", width, group, lane, agrees ? "true" : "false");
        words(inputs[i]);
        if (!cfg) {
            std::printf(",\"expected\":");
            words(expected);
        }
        std::printf(",\"actual\":"); words(actual[i]);
        std::puts("}");
    }
    return pass;
}

static bool triangle(Dx& dx, bool observe) {
    bool pass = true;
    for (const bool opaque : {false, true}) {
        std::vector<Ray> rays;
        for (const float z : {0.f, 1.f}) {
            const float hit = 3.f - z, below = value(bits(hit)-1), above = value(bits(hit)+1);
            for (const float min : {0.f, 2.f, below, hit, above})
                for (const float max : {below, hit, above, 8.f, z == 1.f ? 3.f : 4.f})
                    if (min <= max) rays.push_back({0.f, 0.f, z, min, 0.f, 0.f, 1.f, max});
        }
        const auto actual = dx.run(false, opaque, identity, rays);
        for (size_t i = 0; i < rays.size(); ++i) {
            const auto& ray = rays[i];
            const float t = 3.f - ray[2];
            const bool hit = ray[3] < t && t < ray[7];
            const UINT candidates = hit && !opaque;
            const bool committed = hit && (opaque || !observe);
            const std::array<UINT, 17> expected{
                candidates, candidates ? bits(t) : 0, UINT(committed), bits(committed ? t : ray[7]),
                bits(ray[3]), bits(ray[7]), 0, 0,
                candidates ? bits(0.25f) : 0, candidates ? bits(0.5f) : 0,
                committed ? bits(0.25f) : 0, committed ? bits(0.5f) : 0,
                candidates ? bits(ray[7]) : 0, candidates ? bits(t) : 0,
                candidates ? bits(observe ? ray[7] : t) : 0, candidates && committed ? 1u : 0u,
                candidates ? (bits(t) ^ 0x7f4a7c15u) * 16777619u : 0u};
            const auto& row = actual[i];
            const bool agrees = std::equal(expected.begin(), expected.end(), row.begin());
            pass &= agrees;
            const bool addition = row[0] && row[2] == 1 && row[3] == bits(value(row[1])+ray[3]);
            std::printf("{\"case\":\"triangle\",\"opaque\":%s,\"observe\":%s,\"match\":%s,"
                        "\"commitMatchesCandidatePlusTMin\":%s,\"input\":",
                        opaque ? "true" : "false", observe ? "true" : "false",
                        agrees ? "true" : "false", addition ? "true" : "false");
            words(ray);
            std::printf(",\"expected\":"); words(expected);
            std::printf(",\"actual\":"); words(row, expected.size());
            std::printf(",\"ulpDelta\":");
            ulps(expected, row, (row[0] && candidates ? 0x7302 : 0) |
                 (row[2] && committed ? 0xc00 : 0) | 0x38);
            std::printf("}\n");
        }
    }
    return pass;
}

static bool gen9_leaf(Dx& dx, const std::filesystem::path& shader, bool timed, bool endpoints, bool commit_snapshot) {
    // Same geometry, rays and CPU oracle as the authored Gen9 leaf scene.
    constexpr std::array<float, 9> vertices{-0.25f, -1, 4, 1.75f, -1, 4, -0.25f, 1, 4};
    std::array<Ray, 64> inputs{};
    for (UINT lane = 0; lane < inputs.size(); ++lane) {
        inputs[lane] = {(float(lane) + 0.5f) / 32.0f, 0, 0,
                        (lane & 7) == 1 ? 2.0f : (lane & 1) ? 0.5f : 0.0f,
                        0, 0, 1, (lane & 7) == 2 ? 4.0f : 8.0f};
        if (endpoints) {
            // Same boundary rays as Rays::bounds in gen9-scene.cpp.
            constexpr UINT exact = 0x40800000;
            const UINT group = lane & 7;
            if (group == 3) inputs[lane][3] = value(exact);
            if (group == 4) inputs[lane][3] = value(exact - 1);
            if (group == 5) inputs[lane][3] = value(exact + 1);
            if (group == 6) inputs[lane][7] = value(exact + 1);
            if (group == 7) inputs[lane][7] = value(exact - 1);
        }
    }
    using Expected = std::array<UINT, 16>;
    std::array<Expected, inputs.size()> expected{};
    const auto oracle_name = endpoints ? "leaf-bounds.oracle" : "leaf.oracle";
    std::ifstream oracle(shader.parent_path() / oracle_name, std::ios::binary);
    oracle.read(reinterpret_cast<char*>(expected.data()), sizeof(expected));
    if (!oracle || oracle.peek() != EOF) {
        throw std::runtime_error(std::string("expected complete local Gen9 ") + oracle_name + " beside the DXIL");
    }
    const auto run = [&](bool measure) {
        return dx.run(false, false, identity, inputs, {}, measure, UINT_MAX, false, vertices, nullptr, nullptr, 64, 11);
    };
    const auto actual = run(false);
    bool pass = true;
    for (UINT lane = 0; lane < inputs.size(); ++lane) {
        const bool same = std::equal(expected[lane].begin(), expected[lane].end(), actual[lane].begin());
        std::printf("{\"lane\":%u,\"match\":%s,\"expected\":", lane, same ? "true" : "false");
        words(expected[lane]);
        std::printf(",\"actual\":");
        words(actual[lane], expected[lane].size());
        if (commit_snapshot) {
            std::printf(",\"commitSnapshot\":");
            const auto& row = actual[lane];
            words(std::array{row[16], row[17], row[18], row[19]});
        }
        std::puts("}");
        pass &= same;
    }
    if (pass && timed) {
        for (int sample = 0; sample < 32; ++sample) {
            const auto time_rows = run(true);
            for (UINT lane = 0; lane < inputs.size(); ++lane) {
                require(std::equal(expected[lane].begin(), expected[lane].end(), time_rows[lane].begin()),
                        "timed DXR dispatch changed the Gen9 leaf result");
            }
        }
    }
    return pass;
}

static bool origin(Dx& dx) {
    bool pass = true;
    const std::array<Matrix, 4> matrices{
        identity, Matrix{1, 0, 0, 1, 0, 1, 0, -2, 0, 0, 1, 3},
        Matrix{0, 0, 1, 0, 0, 1, 0, 0, -1, 0, 0, 0}, Matrix{2, 0, 0, 0, 0, 0.5f, 0, 0, 0, 0, 4, 0}};
    for (size_t m = 0; m < matrices.size(); ++m) {
        const Matrix& matrix = matrices[m];
        const Matrix wto = inverse(matrix);
        std::vector<std::array<float, 9>> rays;
        for (const Vec d : {Vec{0, 0, 1}, Vec{0.125f, -0.25f, 2}}) {
            const auto world_o = transform(matrix, {0.125f, -0.25f, -0.5f}, 1);
            const auto world_d = transform(matrix, d, 0);
            for (const float min : {0.f, 0.125f, 0.5f, 1.f, 2.75f}) {
                const float hit = 3.f / d[2];
                if (min <= hit) rays.push_back({world_o[0], world_o[1], world_o[2], min,
                    world_d[0], world_d[1], world_d[2], 8.f, hit});
            }
        }
        const auto actual = dx.run(true, false, matrix, rays);
        for (size_t i = 0; i < rays.size(); ++i) {
            const auto& ray = rays[i];
            const Vec wo{ray[0], ray[1], ray[2]}, wd{ray[4], ray[5], ray[6]};
            const auto o = transform(wto, wo, 1), d = transform(wto, wd, 0);
            const auto& row = actual[i];
            Row expected{};
            const auto put = [&](size_t offset, const auto& fields) {
                std::transform(fields.begin(), fields.end(), expected.begin() + offset, bits);
            };
            expected[0] = 1;
            expected[19] = 2;
            expected[20] = bits(ray[8]);
            put(1, o); put(4, d); put(7, wto);
            put(21, wo); put(24, wd); put(27, o); put(30, d);
            put(33, matrix); put(45, wto);
            put(57, o); put(60, o);
            expected[63] = bits(ray[8]);
            bool agrees = row[0] == expected[0] && row[19] == expected[19];
            for (size_t field = 1; field < expected.size(); ++field)
                if (field != 19) agrees &= value(row[field]) == value(expected[field]);
            pass &= agrees;
            const Vec shifted{o[0]+ray[3]*d[0], o[1]+ray[3]*d[1], o[2]+ray[3]*d[2]};
            const Vec world_shift{wo[0]+ray[3]*wd[0], wo[1]+ray[3]*wd[1], wo[2]+ray[3]*wd[2]};
            std::printf("{\"case\":\"origin\",\"transformIndex\":%zu,\"match\":%s,"
                        "\"candidateMatchesShift\":%s,\"committedMatchesShift\":%s,\"worldMatchesShift\":%s,\"input\":",
                        m, agrees ? "true" : "false", floats_equal(row, 1, shifted) ? "true" : "false",
                        floats_equal(row, 27, shifted) ? "true" : "false",
                        floats_equal(row, 21, world_shift) ? "true" : "false");
            words(ray);
            std::printf(",\"expectedOrigin\":"); words(o);
            std::printf(",\"expectedDirection\":"); words(d);
            std::printf(",\"expectedObjectToWorld\":"); words(matrix);
            std::printf(",\"expectedWorldToObject\":"); words(wto);
            std::printf(",\"expected\":"); words(expected);
            std::printf(",\"actual\":"); words(row, expected.size());
            std::printf(",\"ulpDelta\":");
            ulps(expected, row, ~(UINT64{1} | (UINT64{1} << 19)));
            std::printf("}\n");
        }
    }
    return pass;
}

static bool lifetime(Dx& dx) {
    // Both old TLASes name the same BLAS. The gate holds the two traversal
    // submissions while Compute publishes the out-of-place refit.
    const auto vertices = [&](float z) {
        const std::array<float, 9> triangle{-1, -1, z, 1, -1, z, 0, 1, z};
        return dx.upload(triangle.data(), sizeof(triangle));
    };
    auto verts = vertices(3);
    auto moved = vertices(4);
    auto refitted = vertices(5);
    D3D12_RAYTRACING_GEOMETRY_DESC geom{};
    geom.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
    geom.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
    geom.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
    geom.Triangles.VertexCount = 3;
    geom.Triangles.VertexBuffer = {verts->GetGPUVirtualAddress(), sizeof(Vec)};
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS bottom{};
    bottom.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    bottom.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
    bottom.NumDescs = 1;
    bottom.pGeometryDescs = &geom;
    auto original = dx.as(bottom);
    auto replacement = dx.as(bottom);
    struct Top {
        ComPtr<ID3D12Resource> instances;
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs;
        As as;
    };
    const auto scene = [&](Address blas, UINT id) {
        D3D12_RAYTRACING_INSTANCE_DESC inst{};
        std::memcpy(inst.Transform, identity.data(), sizeof(identity));
        inst.InstanceMask = 255;
        inst.InstanceID = id & 0x00ffffff;
        inst.AccelerationStructure = blas;
        auto instances = dx.upload(&inst, sizeof(inst));
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS top{};
        top.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        top.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
        top.NumDescs = 1;
        top.InstanceDescs = instances->GetGPUVirtualAddress();
        return Top{std::move(instances), top, dx.as(top)};
    };
    auto first = scene(original.va(), 17);
    auto second = scene(original.va(), 29);
    auto next = scene(replacement.va(), 41);
    auto initial = dx.commands(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    Dx::build(initial, original, bottom);
    Dx::build(initial, first.as, first.inputs);
    Dx::build(initial, second.as, second.inputs);
    check(dx.direct->Wait(dx.fence.Get(), dx.issue(dx.compute.Get(), initial)));

    const Ray ray{0, 0, 0, 0, 0, 0, 1, 8};
    auto input = dx.upload(ray.data(), sizeof(ray));
    struct Trace {
        Commands cmd;
        std::array<ComPtr<ID3D12Resource>, 2> output, data;
    };
    const auto trace = [&](Address as) {
        Trace item{dx.commands(), {}, {}};
        for (size_t i = 0; i < item.data.size(); ++i) {
            item.output[i] = dx.uav(sizeof(Row));
            item.data[i] = dx.buffer(sizeof(Row), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            dx.dispatch(item.cmd, as, input->GetGPUVirtualAddress(), item.output[i].Get(), item.data[i].Get(), 1);
        }
        return item;
    };
    const auto read = [](const Trace& trace) {
        // TriangleMain writes three uint4 records. Compare every defined byte.
        std::array<std::array<UINT, 12>, 2> result{};
        for (size_t i = 0; i < trace.data.size(); ++i) {
            void* ptr = nullptr;
            check(trace.data[i]->Map(0, nullptr, &ptr));
            std::memcpy(result[i].data(), ptr, sizeof(result[i]));
            trace.data[i]->Unmap(0, nullptr);
        }
        return result;
    };
    ComPtr<ID3D12Fence> gate, compute_done;
    check(dx.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate)));
    check(dx.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&compute_done)));
    auto old_a = trace(first.as.va()), old_b = trace(second.as.va());
    check(dx.direct->Wait(gate.Get(), 1));
    dx.issue(dx.direct.Get(), old_a.cmd);
    const auto old_done = dx.issue(dx.direct.Get(), old_b.cmd);
    const Address old_backing = original.va();
    const Address new_backing = replacement.va();
    auto refs = std::array{std::move(original.data), std::move(first.as.data), std::move(second.as.data)};
    geom.Triangles.VertexBuffer.StartAddress = moved->GetGPUVirtualAddress();
    auto update = dx.commands(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    // The source is shared by the old TLASes. The new build writes another
    // AS, then publishes the TLAS that names it.
    Dx::build(update, replacement, bottom, old_backing);
    Dx::build(update, next.as, next.inputs);
    Dx::submit(dx.compute.Get(), update);
    check(dx.compute->Signal(compute_done.Get(), 1));
    dx.wait(1, compute_done.Get());
    const bool pending = dx.fence->GetCompletedValue() < old_done;
    const bool independent = compute_done->GetCompletedValue() >= 1;
    check(gate->Signal(1));
    dx.wait(old_done);
    const auto a = read(old_a), b = read(old_b);
    refs = {};

    auto before = trace(next.as.va());
    dx.wait(dx.issue(dx.direct.Get(), before.cmd));
    const auto c = read(before);

    ID3D12Pageable* pageable[]{replacement.data.Get(), next.as.data.Get()};
    check(dx.device->Evict(2, pageable));
    check(dx.device->MakeResident(2, pageable));
    auto restored = trace(next.as.va());
    dx.wait(dx.issue(dx.direct.Get(), restored.cmd));
    const auto d = read(restored);

    // Reuse the same backing and the same scratch after the last traversal.
    geom.Triangles.VertexBuffer.StartAddress = refitted->GetGPUVirtualAddress();
    auto refit = dx.commands(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    Dx::build(refit, replacement, bottom, replacement.va());
    Dx::build(refit, next.as, next.inputs, next.as.va());
    check(dx.direct->Wait(dx.fence.Get(), dx.issue(dx.compute.Get(), refit)));
    auto after = trace(next.as.va());
    dx.wait(dx.issue(dx.direct.Get(), after.cmd));
    const auto e = read(after);
    const std::array rows{a, b, c, d, e};
    const std::array expected_t{3.f, 3.f, 4.f, 4.f, 5.f};
    const std::array<UINT, 5> expected_id{17, 29, 41, 41, 41};
    bool pass = pending && independent && old_backing != new_backing;
    for (size_t i = 0; i < rows.size(); ++i) {
        const std::array<UINT, 12> expected{
            0, 0, 1, bits(expected_t[i]), 0, bits(8.f), expected_id[i], 0,
            0, 0, bits(0.25f), bits(0.5f)};
        const bool agrees = rows[i][0] == expected && rows[i][1] == expected;
        pass &= agrees;
        std::printf("{\"case\":\"lifetime\",\"phase\":%zu,\"match\":%s,\"expected\":", i, agrees ? "true" : "false");
        words(expected);
        std::printf(",\"actual\":"); words(rows[i][0]);
        std::printf(",\"repeat\":"); words(rows[i][1]);
        std::puts("}");
    }
    std::printf("{\"oldTraversalPending\":%s,\"independentComputeCompleted\":%s,\"distinctBackings\":%s}\n",
                pending ? "true" : "false", independent ? "true" : "false", old_backing != new_backing ? "true" : "false");
    return pass;
}

static bool predication(Dx& dx) {
    constexpr UINT initial = 0x13579bdf, dispatched = 0x2468ace0, copied = 0x6789abcd;
    constexpr UINT bytes = sizeof(UINT);
    auto reset = dx.upload(&initial, bytes);
    auto source = dx.upload(&copied, bytes);
    auto target = dx.uav(bytes, D3D12_RESOURCE_STATE_COPY_DEST);
    auto copy = dx.buffer(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
    auto readback = dx.buffer(2 * bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    const UINT64 zero = 0;
    auto predicate = dx.upload(&zero, sizeof(zero));
    const auto record = [&] {
        auto cmd = dx.commands(D3D12_COMMAND_LIST_TYPE_COMPUTE);
        const auto transition = [&](ID3D12Resource* resource, D3D12_RESOURCE_STATES before,
                                    D3D12_RESOURCE_STATES after) {
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Transition = {resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
            cmd.list->ResourceBarrier(1, &barrier);
        };
        cmd.list->CopyBufferRegion(target.Get(), 0, reset.Get(), 0, bytes);
        cmd.list->CopyBufferRegion(copy.Get(), 0, reset.Get(), 0, bytes);
        transition(target.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        transition(copy.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
        transition(copy.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
        cmd.list->SetComputeRootSignature(dx.root.Get());
        cmd.list->SetPipelineState(dx.pso.Get());
        cmd.list->SetComputeRootUnorderedAccessView(0, target->GetGPUVirtualAddress());
        cmd.list->SetPredication(predicate.Get(), 0, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO);
        cmd.list->Dispatch(1, 1, 1);
        cmd.list->CopyBufferRegion(copy.Get(), 0, source.Get(), 0, bytes);
        cmd.list->SetPredication(nullptr, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
        transition(target.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        transition(copy.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cmd.list->CopyBufferRegion(readback.Get(), 0, target.Get(), 0, bytes);
        cmd.list->CopyBufferRegion(readback.Get(), bytes, copy.Get(), 0, bytes);
        transition(target.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
        transition(copy.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
        check(cmd.list->Close());
        return cmd;
    };
    void* cpu = nullptr;
    const D3D12_RANGE no_read{};
    check(predicate->Map(0, &no_read, &cpu));
    bool pass = true;
    for (const bool fresh : {true, false}) {
        auto reused = record();
        for (const UINT64 value : {0ull, 1ull, 0ull, 1ull, 0ull}) {
            *static_cast<volatile UINT64*>(cpu) = value;
            auto cmd = fresh ? record() : reused;
            ID3D12CommandList* lists[]{cmd.list.Get()};
            dx.compute->ExecuteCommandLists(1, lists);
            check(dx.compute->Signal(dx.fence.Get(), ++dx.ticket));
            dx.wait(dx.ticket);
            void* ptr = nullptr;
            check(readback->Map(0, nullptr, &ptr));
            std::array<UINT, 2> actual{};
            std::memcpy(actual.data(), ptr, sizeof(actual));
            readback->Unmap(0, nullptr);
            const std::array expected{value ? initial : dispatched, value ? initial : copied};
            const bool agrees = actual == expected;
            pass &= agrees;
            std::printf("{\"case\":\"predicate\",\"fresh\":%s,\"predicate\":%llu,\"match\":%s,\"expected\":",
                        fresh ? "true" : "false", static_cast<unsigned long long>(value), agrees ? "true" : "false");
            words(expected);
            std::printf(",\"actual\":"); words(actual);
            std::puts("}");
        }
    }
    predicate->Unmap(0, nullptr);
    return pass;
}

static void transition(const Commands& cmd, ID3D12Resource* resource, D3D12_RESOURCE_STATES before,
                       D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition = {resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
    cmd.list->ResourceBarrier(1, &barrier);
}

static bool tile_mappings(Dx& dx, bool explicit_residency) {
    constexpr UINT tile = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    constexpr UINT64 sample_bytes = 4ull * tile;
    const auto reserve = [&](UINT64 bytes) {
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = bytes;
        desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ComPtr<ID3D12Resource> resource;
        check(dx.device->CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                               IID_PPV_ARGS(&resource)));
        return resource;
    };
    const auto heap = [&](UINT64 bytes) {
        D3D12_HEAP_DESC desc{};
        desc.SizeInBytes = bytes;
        desc.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
        desc.Properties.CreationNodeMask = desc.Properties.VisibleNodeMask = 1;
        desc.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS;
        if (explicit_residency) desc.Flags |= D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT;
        ComPtr<ID3D12Heap> result;
        check(dx.device->CreateHeap(&desc, IID_PPV_ARGS(&result)));
        return result;
    };
    const D3D12_TILE_REGION_SIZE one{1, FALSE, 0, 0, 0};
    const D3D12_TILED_RESOURCE_COORDINATE first{};
    const D3D12_TILED_RESOURCE_COORDINATE second{1, 0, 0, 0};
    const auto update = [&](ID3D12Resource* resource, const D3D12_TILED_RESOURCE_COORDINATE& at,
                            ID3D12Heap* backing, UINT offset) {
        const D3D12_TILE_RANGE_FLAGS flag = D3D12_TILE_RANGE_FLAG_NONE;
        const UINT range = 1;
        dx.direct->UpdateTileMappings(resource, 1, &at, &one, backing, 1, &flag, &offset, &range,
                                      D3D12_TILE_MAPPING_FLAG_NONE);
    };
    const auto activate = [](const Commands& cmd, ID3D12Resource* before, ID3D12Resource* resource) {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
        barrier.Aliasing = {before, resource};
        cmd.list->ResourceBarrier(1, &barrier);
    };

    std::vector<UINT8> seed(2ull * tile, 0x31);
    std::fill_n(seed.begin(), 16, UINT8{0x52});
    std::fill(seed.begin() + tile, seed.end(), UINT8{0x79});
    const auto upload = dx.upload(seed.data(), seed.size());
    bool pass = true;
    // Test both source coordinates while keeping the observed byte patterns fixed.
    const auto run = [&](bool split, bool compute, bool copy, bool reverse, UINT destination_tiles, bool destination1) {
        const auto source = reserve(2ull * tile);
        const auto view = reserve(UINT64{destination_tiles} * tile);
        const auto backing0 = heap(split ? tile : 2ull * tile);
        const auto backing1 = split ? heap(tile) : backing0;
        if (explicit_residency) {
            ComPtr<ID3D12Device3> device;
            check(dx.device.As(&device));
            ID3D12Pageable* heaps[]{backing0.Get(), backing1.Get()};
            check(device->EnqueueMakeResident(D3D12_RESIDENCY_FLAG_NONE, split ? 2 : 1,
                                              heaps, dx.fence.Get(), ++dx.ticket));
            dx.wait(dx.ticket);
        }
        const auto verify_tiles = [&](ID3D12Resource* resource, UINT expected) {
            UINT count = 0;
            dx.device->GetResourceTiling(resource, &count, nullptr, nullptr, nullptr, 0, nullptr);
            require(count == expected, "reserved buffer tile count differs from the fixture");
        };
        verify_tiles(source.Get(), 2);
        verify_tiles(view.Get(), destination_tiles);
        const UINT target_offset = split ? 0 : 1;
        const auto readback = dx.buffer(sample_bytes, D3D12_HEAP_TYPE_READBACK,
                                        D3D12_RESOURCE_STATE_COPY_DEST);
        const auto& original_tile = reverse ? second : first;
        const auto& target_tile = reverse ? first : second;
        const auto& destination = destination1 ? second : first;
        const UINT64 original_start = UINT64{original_tile.X} * tile;
        const UINT64 target_start = UINT64{target_tile.X} * tile;
        const UINT64 destination_start = UINT64{destination.X} * tile;
        const bool guard = destination_tiles == 2;
        update(source.Get(), original_tile, backing0.Get(), 0);
        update(source.Get(), target_tile, backing1.Get(), target_offset);
        update(view.Get(), first, backing0.Get(), 0);
        if (guard) update(view.Get(), second, backing0.Get(), 0);

        const auto initialise = dx.commands();
        activate(initialise, nullptr, source.Get());
        initialise.list->CopyBufferRegion(source.Get(), original_start, upload.Get(), 0, tile);
        initialise.list->CopyBufferRegion(source.Get(), target_start, upload.Get(), tile, tile);
        dx.wait(dx.issue(dx.direct.Get(), initialise));

        const auto before = dx.commands();
        before.list->CopyBufferRegion(readback.Get(), 0, source.Get(), target_start, tile);
        activate(before, source.Get(), view.Get());
        before.list->CopyBufferRegion(readback.Get(), tile, view.Get(), destination_start, tile);
        dx.wait(dx.issue(dx.direct.Get(), before));

        if (copy) {
            dx.direct->CopyTileMappings(view.Get(), &destination, source.Get(), &target_tile, &one,
                                        D3D12_TILE_MAPPING_FLAG_NONE);
        } else {
            update(view.Get(), destination, backing1.Get(), target_offset);
        }
        check(dx.direct->Signal(dx.fence.Get(), ++dx.ticket));
        dx.wait(dx.ticket);
        if (compute) check(dx.compute->Wait(dx.fence.Get(), dx.ticket));

        const auto after = dx.commands(compute ? D3D12_COMMAND_LIST_TYPE_COMPUTE : D3D12_COMMAND_LIST_TYPE_DIRECT);
        activate(after, nullptr, view.Get());
        after.list->CopyBufferRegion(readback.Get(), 2ull * tile, view.Get(), destination_start, tile);
        if (guard) after.list->CopyBufferRegion(readback.Get(), 3ull * tile, view.Get(), destination1 ? 0 : tile, tile);
        dx.wait(dx.issue(compute ? dx.compute.Get() : dx.direct.Get(), after));

        const D3D12_RANGE read{0, static_cast<SIZE_T>(sample_bytes)};
        void* mapping = nullptr;
        check(readback->Map(0, &read, &mapping));
        const auto bytes = static_cast<const UINT8*>(mapping);
        const auto mismatch = [&](const UINT8* got, const UINT8* want) {
            return static_cast<UINT>(std::mismatch(got, got + tile, want).first - got);
        };
        const UINT source_mismatch = mismatch(bytes, seed.data() + tile);
        const UINT before_mismatch = mismatch(bytes + tile, seed.data());
        const auto mapped = bytes + 2ull * tile;
        const UINT after_mismatch = mismatch(mapped, seed.data() + tile);
        const UINT guard_mismatch = guard ? mismatch(bytes + 3ull * tile, seed.data()) : tile;
        std::printf("{\"heaps\":\"%s\",\"consumer\":\"%s\",\"remap\":\"%s\",\"explicitResidency\":%s,"
                    "\"sourceTile\":%u,\"destinationTile\":%u,\"destinationTiles\":%u,"
                    "\"sourceMismatch\":%u,\"beforeMismatch\":%u,\"afterMismatch\":%u,"
                    "\"oldMappingMismatch\":%u,\"guardMismatch\":%u,\"firstActual\":%u,\"firstExpected\":%u}\n",
                    split ? "separate" : "shared", compute ? "compute" : "direct", copy ? "copy" : "update",
                    explicit_residency ? "true" : "false",
                    target_tile.X, destination.X, destination_tiles, source_mismatch, before_mismatch, after_mismatch,
                    mismatch(mapped, seed.data()), guard_mismatch, mapped[0], seed[tile]);
        const D3D12_RANGE written{};
        readback->Unmap(0, &written);
        return source_mismatch == tile && before_mismatch == tile && after_mismatch == tile && guard_mismatch == tile;
    };
    for (bool split : {false, true}) {
        for (bool compute : {false, true}) {
            for (bool copy : {false, true}) {
                for (bool reverse : {false, true}) {
                    pass &= run(split, compute, copy, reverse, 1, false);
                    pass &= run(split, compute, copy, reverse, 2, false);
                    pass &= run(split, compute, copy, reverse, 2, true);
                }
            }
        }
    }
    return pass;
}

static bool depth_bits(Dx& dx, bool stencil) {
    constexpr std::array<UINT, 8> seed{0, 1, 0x00010203, 0x007fffff, 0x00800000, 0x3e800000, 0x3f000000, 0x3f800000};
    constexpr UINT64 slot = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
    const auto depth_format = stencil ? DXGI_FORMAT_R32G8X24_TYPELESS : DXGI_FORMAT_R32_TYPELESS;
    const auto depth_view = stencil ? DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS : DXGI_FORMAT_R32_FLOAT;
    constexpr auto colour_format = DXGI_FORMAT_R32_TYPELESS;
    const auto texture = [&](DXGI_FORMAT format, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state) {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        heap.CreationNodeMask = heap.VisibleNodeMask = 1;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = seed.size();
        desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
        desc.SampleDesc.Count = 1;
        desc.Format = format;
        desc.Flags = flags;
        ComPtr<ID3D12Resource> resource;
        check(dx.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                                  IID_PPV_ARGS(&resource)));
        return resource;
    };
    const auto depth = texture(depth_format, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_COPY_DEST);
    const auto depth_copy = texture(depth_format, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_COPY_DEST);
    const auto depth_full = texture(depth_format, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_COPY_DEST);
    const auto depth_relay = texture(depth_format, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_COPY_DEST);
    const auto integers = texture(colour_format, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    const auto float_twin = texture(colour_format, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    const auto int_twin = texture(colour_format, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    const auto observed = dx.buffer(slot, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON,
                                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    const auto scratch = dx.buffer(slot, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
    const auto readback = dx.buffer(8 * slot, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    const auto footprint = [&](ID3D12Resource* tex, ID3D12Resource* linear, UINT64 offset, UINT64* bytes = nullptr, UINT plane = 0) {
        const auto desc = tex->GetDesc();
        D3D12_TEXTURE_COPY_LOCATION loc{};
        loc.pResource = linear;
        loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dx.device->GetCopyableFootprints(&desc, plane, 1, offset, &loc.PlacedFootprint, nullptr, bytes, nullptr);
        return loc;
    };
    const auto location = [](ID3D12Resource* tex, UINT plane = 0) {
        D3D12_TEXTURE_COPY_LOCATION loc{};
        loc.pResource = tex;
        loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        loc.SubresourceIndex = plane;
        return loc;
    };
    UINT64 depth_bytes = 0;
    const auto shape = footprint(depth.Get(), nullptr, 0, &depth_bytes);
    require(depth_bytes == seed.size() * sizeof(UINT), "unexpected depth plane footprint");
    std::printf("{\"depthFormat\":%u,\"footprintFormat\":%u,\"rowBytes\":%llu}\n",
                depth_format, shape.PlacedFootprint.Footprint.Format, depth_bytes);
    std::array<UINT, 2 * slot / sizeof(UINT)> initial{};
    std::copy(seed.begin(), seed.end(), initial.begin());
    constexpr std::array<UINT8, 8> stencil_seed{7, 0xff, 5, 0, 3, 0x80, 1, 0xc3};
    std::memcpy(initial.data() + slot / sizeof(UINT), stencil_seed.data(), stencil_seed.size());
    const auto upload = dx.upload(initial.data(), sizeof(initial));

    D3D12_DESCRIPTOR_HEAP_DESC heap{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
    ComPtr<ID3D12DescriptorHeap> views;
    check(dx.device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&views)));
    auto handle = views->GetCPUDescriptorHandleForHeapStart();
    const auto step = dx.device->GetDescriptorHandleIncrementSize(heap.Type);
    for (const auto& [resource, format] : {std::pair{depth.Get(), depth_view},
                                          std::pair{integers.Get(), DXGI_FORMAT_R32_UINT}}) {
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format = format;
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Texture2D.MipLevels = 1;
        dx.device->CreateShaderResourceView(resource, &srv, handle);
        handle.ptr += step;
    }
    for (const auto& [resource, format] : {std::pair{float_twin.Get(), DXGI_FORMAT_R32_FLOAT},
                                          std::pair{int_twin.Get(), DXGI_FORMAT_R32_UINT}}) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
        view.Format = format;
        view.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        dx.device->CreateUnorderedAccessView(resource, nullptr, &view, handle);
        handle.ptr += step;
    }

    const auto cmd = dx.commands();
    const auto copy = [&](const D3D12_TEXTURE_COPY_LOCATION& to, const D3D12_TEXTURE_COPY_LOCATION& from) {
        cmd.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
    };
    copy(location(depth.Get()), footprint(depth.Get(), upload.Get(), 0));
    if (stencil) {
        UINT64 stencil_bytes = 0;
        const auto stencil_source = footprint(depth.Get(), upload.Get(), slot, &stencil_bytes, 1);
        require(stencil_bytes == stencil_seed.size(), "unexpected stencil plane footprint");
        copy(location(depth.Get(), 1), stencil_source);
    }
    copy(location(integers.Get()), footprint(integers.Get(), upload.Get(), 0));
    transition(cmd, depth.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    copy(footprint(depth.Get(), readback.Get(), 0), location(depth.Get()));
    copy(location(depth_copy.Get()), location(depth.Get()));
    transition(cmd, depth_copy.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    copy(footprint(depth_copy.Get(), readback.Get(), slot), location(depth_copy.Get()));
    cmd.list->CopyResource(depth_full.Get(), depth.Get());
    transition(cmd, depth_full.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    copy(footprint(depth_full.Get(), readback.Get(), 7 * slot), location(depth_full.Get()));
    // Both legs of the relay use a default-heap buffer. The extra download
    // observes the intermediate bytes, and never feeds the second copy.
    transition(cmd, scratch.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
    copy(footprint(depth.Get(), scratch.Get(), 0), location(depth.Get()));
    transition(cmd, scratch.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmd.list->CopyBufferRegion(readback.Get(), 5 * slot, scratch.Get(), 0, depth_bytes);
    copy(location(depth_relay.Get()), footprint(depth_relay.Get(), scratch.Get(), 0));
    transition(cmd, depth_relay.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    copy(footprint(depth_relay.Get(), readback.Get(), 6 * slot), location(depth_relay.Get()));
    transition(cmd, depth.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, integers.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ID3D12DescriptorHeap* heaps[]{views.Get()};
    cmd.list->SetDescriptorHeaps(1, heaps);
    cmd.list->SetComputeRootSignature(dx.root.Get());
    cmd.list->SetPipelineState(dx.pso.Get());
    cmd.list->SetComputeRootUnorderedAccessView(0, observed->GetGPUVirtualAddress());
    cmd.list->SetComputeRootDescriptorTable(1, views->GetGPUDescriptorHandleForHeapStart());
    cmd.list->SetComputeRoot32BitConstant(2, 0x3f800000, 0);
    transition(cmd, observed.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    cmd.list->Dispatch(1, 1, 1);
    transition(cmd, float_twin.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    transition(cmd, int_twin.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    transition(cmd, observed.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    copy(footprint(float_twin.Get(), readback.Get(), 2 * slot), location(float_twin.Get()));
    copy(footprint(int_twin.Get(), readback.Get(), 3 * slot), location(int_twin.Get()));
    cmd.list->CopyBufferRegion(readback.Get(), 4 * slot, observed.Get(), 0, 3 * sizeof(seed));
    dx.wait(dx.issue(dx.direct.Get(), cmd));

    void* data = nullptr;
    const D3D12_RANGE read{0, 8 * slot};
    check(readback->Map(0, &read, &data));
    const auto* words = static_cast<const UINT*>(data);
    const auto row = [&](size_t stage) { return words + stage * (slot / sizeof(UINT)); };
    bool pass = true;
    for (size_t i = 0; i < seed.size(); ++i) {
        const auto source = row(0)[i], copied = row(1)[i], depth_load = row(4)[3 * i];
        const auto int_load = row(4)[3 * i + 1], fp_mul = row(4)[3 * i + 2];
        const auto float_store = row(2)[i], int_store = row(3)[i];
        const auto scratch_bits = row(5)[i], relayed = row(6)[i], full = row(7)[i];
        std::printf("{\"input\":\"%08x\",\"depthUpload\":\"%08x\",\"depthCopy\":\"%08x\","
                    "\"depthLoad\":\"%08x\",\"intLoad\":\"%08x\",\"floatStore\":\"%08x\","
                    "\"intStore\":\"%08x\",\"fpMultiply\":\"%08x\",\"scratch\":\"%08x\",\"depthRelay\":\"%08x\","
                    "\"copyResource\":\"%08x\"}\n",
                    seed[i], source, copied, depth_load, int_load, float_store, int_store, fp_mul, scratch_bits, relayed, full);
        pass &= source == seed[i] && copied == seed[i] && depth_load == seed[i] && int_load == seed[i] &&
                float_store == seed[i] && int_store == seed[i] && scratch_bits == seed[i] && relayed == seed[i] && full == seed[i];
    }
    const D3D12_RANGE written{};
    readback->Unmap(0, &written);
    return pass;
}

static bool predicate_matrix(Dx& dx) {
    using Clock = std::chrono::steady_clock;
    constexpr UINT64 initial = 0x13579bdfabcdef01, effect = 0x2468ace06789abcd;
    constexpr std::array<UINT64, 3> values{0, 1, 1ull << 32};
    constexpr std::array<size_t, 5> sequence{0, 1, 0, 2, 0};
    constexpr auto predicate_state = D3D12_RESOURCE_STATE_PREDICATION | D3D12_RESOURCE_STATE_COPY_SOURCE;
    const auto reset = dx.upload(&initial, sizeof(initial));
    const auto source = dx.upload(&effect, sizeof(effect));
    D3D12_FEATURE_DATA_D3D12_OPTIONS16 options{};
    const bool gpu_upload = SUCCEEDED(dx.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16, &options,
                                                                     sizeof(options))) && options.GPUUploadHeapSupported;
    if (!gpu_upload) std::puts("{\"source\":\"gpu-upload\",\"status\":\"UNSUPPORTED\"}");
    struct Slot {
        ComPtr<ID3D12Resource> predicate, target, result;
        ComPtr<ID3D12QueryHeap> timestamps;
        Commands replay;
    };
    const auto constants = [](const Commands& cmd, UINT64 data) {
        const auto parts = std::bit_cast<std::array<UINT, 2>>(data);
        cmd.list->SetComputeRoot32BitConstants(1, 2, parts.data(), 0);
    };
    bool pass = true;
    for (const auto type : {D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT}) {
        const bool compute = type == D3D12_COMMAND_LIST_TYPE_COMPUTE;
        auto* queue = compute ? dx.compute.Get() : dx.direct.Get();
        UINT64 frequency = 0;
        UINT64 gate_value = 0;
        ComPtr<ID3D12Fence> gate;
        check(dx.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate)));
        check(queue->GetTimestampFrequency(&frequency));
        require(frequency != 0, "timestamp frequency");
        for (const bool dispatch : {true, false}) {
            for (const std::string mode : {"upload", "gpu-upload", "default-copy", "default-uav", "immutable-upload"}) {
                if (mode == "gpu-upload" && !gpu_upload) continue;
                const bool gpu_copy = mode == "default-copy";
                const bool gpu_write = mode == "default-uav";
                const bool immutable = mode == "immutable-upload";
                const auto heap = mode == "gpu-upload" ? D3D12_HEAP_TYPE_GPU_UPLOAD : D3D12_HEAP_TYPE_UPLOAD;
                const auto write_state = gpu_write ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_COPY_DEST;
                const auto target_state = dispatch ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_COPY_DEST;
                const auto record = [&](const Slot& slot) {
                    auto cmd = dx.commands(type);
                    transition(cmd, slot.target.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
                    cmd.list->CopyBufferRegion(slot.target.Get(), 0, reset.Get(), 0, sizeof(initial));
                    if (dispatch) {
                        transition(cmd, slot.target.Get(), D3D12_RESOURCE_STATE_COPY_DEST, target_state);
                        cmd.list->SetComputeRootSignature(dx.root.Get());
                        cmd.list->SetPipelineState(dx.pso.Get());
                        cmd.list->SetComputeRootUnorderedAccessView(0, slot.target->GetGPUVirtualAddress());
                        constants(cmd, effect);
                    }
                    // Copy the same predicate bytes to the oracle before the
                    // predicated region. The output separates visibility
                    // of the resource from behaviour of SetPredication.
                    if (gpu_copy || gpu_write)
                        transition(cmd, slot.predicate.Get(), D3D12_RESOURCE_STATE_COMMON, predicate_state);
                    cmd.list->CopyBufferRegion(slot.result.Get(), 0, slot.predicate.Get(), 0, sizeof(UINT64));
                    cmd.list->EndQuery(slot.timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
                    cmd.list->SetPredication(slot.predicate.Get(), 0, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO);
                    if (dispatch)
                        cmd.list->Dispatch(1, 1, 1);
                    else
                        cmd.list->CopyBufferRegion(slot.target.Get(), 0, source.Get(), 0, sizeof(effect));
                    cmd.list->SetPredication(nullptr, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
                    cmd.list->EndQuery(slot.timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
                    if (gpu_copy || gpu_write)
                        transition(cmd, slot.predicate.Get(), predicate_state, D3D12_RESOURCE_STATE_COMMON);
                    transition(cmd, slot.target.Get(), target_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
                    cmd.list->CopyBufferRegion(slot.result.Get(), 8, slot.target.Get(), 0, sizeof(effect));
                    transition(cmd, slot.target.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
                    cmd.list->ResolveQueryData(slot.timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, slot.result.Get(), 16);
                    check(cmd.list->Close());
                    return cmd;
                };
                const auto allocate = [&](UINT64 data) {
                    Slot slot;
                    if (gpu_copy)
                        slot.predicate = dx.buffer(8, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
                    else if (gpu_write)
                        slot.predicate = dx.uav(8, D3D12_RESOURCE_STATE_COMMON);
                    else if (immutable)
                        slot.predicate = dx.upload(&data, sizeof(data));
                    else
                        slot.predicate = dx.buffer(8, heap, D3D12_RESOURCE_STATE_GENERIC_READ);
                    slot.target = dispatch ? dx.uav(8, D3D12_RESOURCE_STATE_COMMON) :
                        dx.buffer(8, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
                    slot.result = dx.buffer(32, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
                    D3D12_QUERY_HEAP_DESC query{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0};
                    check(dx.device->CreateQueryHeap(&query, IID_PPV_ARGS(&slot.timestamps)));
                    return slot;
                };
                for (const size_t flights : {1u, 2u}) {
                    for (const bool fresh : {false, true}) {
                        if (immutable && fresh) continue;
                        std::vector<Slot> slots;
                        for (size_t lane = 0; lane < flights; ++lane) {
                            for (size_t i = 0; i < (immutable ? values.size() : 1); ++i) {
                                slots.push_back(allocate(values[i]));
                                if (!fresh) slots.back().replay = record(slots.back());
                            }
                        }
                        for (size_t sample = 0; sample < 40; ++sample) {
                            std::array<Commands, 2> work, producers;
                            std::array<ComPtr<ID3D12Resource>, 2> uploads;
                            std::array<Slot*, 2> selected{};
                            std::array<UINT64, 2> input{};
                            std::array<double, 2> record_us{}, submit_us{};
                            if (flights == 2) check(queue->Wait(gate.Get(), ++gate_value));
                            for (size_t i = 0; i < flights; ++i) {
                                const auto step = sequence[(sample + i) % sequence.size()];
                                input[i] = values[step];
                                auto& slot = slots[immutable ? i * values.size() + step : i];
                                selected[i] = &slot;
                                if (gpu_copy || gpu_write) {
                                    auto& cmd = producers[i] = dx.commands(type);
                                    transition(cmd, slot.predicate.Get(), D3D12_RESOURCE_STATE_COMMON, write_state);
                                    if (gpu_copy) {
                                        uploads[i] = dx.upload(&input[i], sizeof(input[i]));
                                        cmd.list->CopyBufferRegion(slot.predicate.Get(), 0, uploads[i].Get(), 0, sizeof(input[i]));
                                    } else {
                                        cmd.list->SetComputeRootSignature(dx.root.Get());
                                        cmd.list->SetPipelineState(dx.pso.Get());
                                        cmd.list->SetComputeRootUnorderedAccessView(0, slot.predicate->GetGPUVirtualAddress());
                                        constants(cmd, input[i]);
                                        cmd.list->Dispatch(1, 1, 1);
                                    }
                                    transition(cmd, slot.predicate.Get(), write_state, D3D12_RESOURCE_STATE_COMMON);
                                    Dx::submit(queue, cmd);
                                } else if (!immutable) {
                                    void* cpu = nullptr;
                                    const D3D12_RANGE no_read{};
                                    const D3D12_RANGE written{0, sizeof(UINT64)};
                                    check(slot.predicate->Map(0, &no_read, &cpu));
                                    *static_cast<volatile UINT64*>(cpu) = input[i];
                                    slot.predicate->Unmap(0, &written);
                                }
                                if (fresh) {
                                    const auto start = Clock::now();
                                    work[i] = record(slot);
                                    record_us[i] = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
                                }
                                ID3D12CommandList* lists[]{(fresh ? work[i] : slot.replay).list.Get()};
                                const auto start = Clock::now();
                                queue->ExecuteCommandLists(1, lists);
                                submit_us[i] = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
                            }
                            // Both flights have been submitted before this
                            // fence. Each flight owns its resources and list.
                            check(queue->Signal(dx.fence.Get(), ++dx.ticket));
                            if (flights == 2) {
                                const bool pending = dx.fence->GetCompletedValue() < dx.ticket;
                                check(gate->Signal(gate_value));
                                require(pending, "two-flight gate was bypassed");
                            }
                            dx.wait(dx.ticket);
                            for (size_t i = 0; i < flights; ++i) {
                                void* cpu = nullptr;
                                auto& result = selected[i]->result;
                                check(result->Map(0, nullptr, &cpu));
                                std::array<UINT64, 4> actual{};
                                std::memcpy(actual.data(), cpu, sizeof(actual));
                                const D3D12_RANGE no_write{};
                                result->Unmap(0, &no_write);
                                const auto expected = input[i] ? initial : effect;
                                const bool agrees = actual[0] == input[i] && actual[1] == expected && actual[3] >= actual[2];
                                pass &= agrees;
                                const double gpu_us = double(actual[3] - actual[2]) * 1.0e6 / double(frequency);
                                std::printf("{\"case\":\"predicate-matrix\",\"queue\":\"%s\",\"operation\":\"%s\","
                                            "\"source\":\"%s\",\"fresh\":%s,\"flights\":%zu,\"sample\":%zu,\"flight\":%zu,"
                                            "\"input\":\"%016llx\",\"visible\":\"%016llx\",\"expected\":\"%016llx\","
                                            "\"actual\":\"%016llx\",\"recordUs\":%.3f,\"submitUs\":%.3f,\"gpuUs\":%.3f,\"match\":%s}\n",
                                            compute ? "compute" : "direct", dispatch ? "dispatch" : "copy", mode.c_str(),
                                            fresh ? "true" : "false", flights, sample, i, input[i], actual[0],
                                            expected, actual[1], record_us[i], submit_us[i], gpu_us, agrees ? "true" : "false");
                            }
                        }
                    }
                }
            }
        }
    }
    return pass;
}

static bool predicate_gpu(Dx& dx) {
    using Clock = std::chrono::steady_clock;
    using Payload = std::array<UINT, 32>;
    using Controls = std::array<UINT, 6>;
    constexpr UINT64 bytes = sizeof(Payload);
    constexpr UINT64 control_size = sizeof(Controls);
    constexpr auto control_read = D3D12_RESOURCE_STATE_COPY_SOURCE | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT |
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    constexpr std::array<UINT64, 5> sequence{0, 1, 0, 1ull << 32, 0};
    Payload initial{};
    initial.fill(0x13579bdf);
    auto reset = dx.upload(initial.data(), bytes);
    D3D12_INDIRECT_ARGUMENT_DESC argument{};
    argument.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
    const D3D12_COMMAND_SIGNATURE_DESC signature_desc{sizeof(D3D12_DISPATCH_ARGUMENTS), 1, &argument, 0};
    ComPtr<ID3D12CommandSignature> signature;
    check(dx.device->CreateCommandSignature(&signature_desc, nullptr, IID_PPV_ARGS(&signature)));
    enum Mode { Mutable, Fresh, Direct, Indirect, Guard };
    constexpr const char* names[]{"compute-replay", "compute-fresh", "direct-replay", "compute-indirect", "compute-guard"};
    bool pass = true;
    for (const Mode mode : {Mutable, Fresh, Direct, Indirect, Guard}) {
        const auto consume_type = mode == Direct ? D3D12_COMMAND_LIST_TYPE_DIRECT : D3D12_COMMAND_LIST_TYPE_COMPUTE;
        const auto produce_type = mode == Direct ? D3D12_COMMAND_LIST_TYPE_COMPUTE : D3D12_COMMAND_LIST_TYPE_DIRECT;
        auto* consumer = mode == Direct ? dx.direct.Get() : dx.compute.Get();
        auto* producer = mode == Direct ? dx.compute.Get() : dx.direct.Get();
        UINT64 frequency = 0;
        check(consumer->GetTimestampFrequency(&frequency));
        require(frequency != 0, "timestamp frequency");
        ComPtr<ID3D12Fence> ready, gate;
        check(dx.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&ready)));
        check(dx.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate)));
        const D3D12_QUERY_HEAP_DESC query{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0};
        struct Slot {
            ComPtr<ID3D12Resource> control, target, result, payload;
            ComPtr<ID3D12QueryHeap> timestamps;
            Payload expected{};
            Commands replay;
        };
        const auto bind = [&](const Commands& cmd, ID3D12Resource* target, ID3D12Resource* cond,
                              ID3D12Resource* source, UINT operation) {
            cmd.list->SetComputeRootSignature(dx.root.Get());
            cmd.list->SetPipelineState(dx.pso.Get());
            cmd.list->SetComputeRootUnorderedAccessView(0, target->GetGPUVirtualAddress());
            cmd.list->SetComputeRootShaderResourceView(1, cond->GetGPUVirtualAddress());
            cmd.list->SetComputeRootShaderResourceView(2, source->GetGPUVirtualAddress());
            cmd.list->SetComputeRoot32BitConstant(3, operation, 0);
        };
        const auto record = [&](const Slot& slot) {
            auto cmd = dx.commands(consume_type);
            transition(cmd, slot.control.Get(), D3D12_RESOURCE_STATE_COMMON, control_read);
            transition(cmd, slot.target.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            cmd.list->CopyBufferRegion(slot.target.Get(), 0, reset.Get(), 0, bytes);
            transition(cmd, slot.target.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            cmd.list->CopyBufferRegion(slot.result.Get(), 0, slot.control.Get(), 0, control_size);
            bind(cmd, slot.target.Get(), slot.control.Get(), slot.payload.Get(), mode == Guard ? 1u : 2u);
            cmd.list->EndQuery(slot.timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
            if (mode == Indirect) {
                cmd.list->ExecuteIndirect(signature.Get(), 1, slot.control.Get(), 8, slot.control.Get(), 20);
            } else if (mode == Guard) {
                cmd.list->Dispatch(1, 1, 1);
            } else {
                cmd.list->SetPredication(slot.control.Get(), 0, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO);
                cmd.list->Dispatch(1, 1, 1);
                cmd.list->SetPredication(nullptr, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
            }
            cmd.list->EndQuery(slot.timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
            transition(cmd, slot.target.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            cmd.list->CopyBufferRegion(slot.result.Get(), control_size, slot.target.Get(), 0, bytes);
            transition(cmd, slot.target.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
            transition(cmd, slot.control.Get(), control_read, D3D12_RESOURCE_STATE_COMMON);
            cmd.list->ResolveQueryData(slot.timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, slot.result.Get(),
                                       control_size + bytes);
            check(cmd.list->Close());
            return cmd;
        };
        std::array<Slot, 2> slots{};
        for (size_t i = 0; i < slots.size(); ++i) {
            auto& slot = slots[i];
            slot.control = dx.uav(control_size, D3D12_RESOURCE_STATE_COMMON);
            slot.target = dx.uav(bytes, D3D12_RESOURCE_STATE_COMMON);
            slot.result = dx.buffer(control_size + bytes + 16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            for (UINT word = 0; word < slot.expected.size(); ++word)
                slot.expected[word] = (word * 2654435761u) ^ static_cast<UINT>(i * 65537);
            slot.payload = dx.upload(slot.expected.data(), bytes);
            check(dx.device->CreateQueryHeap(&query, IID_PPV_ARGS(&slot.timestamps)));
            if (mode != Fresh) slot.replay = record(slot);
        }
        for (UINT64 sample = 0; sample < 40; ++sample) {
            const auto flight = sample + 1;
            // Hold both consumer submissions independently of their producer
            // fence. A successful producer wait proves queue independence.
            check(consumer->Wait(gate.Get(), flight));
            std::array<Commands, 2> producers{}, fresh{};
            std::array<ComPtr<ID3D12Resource>, 2> seeds{};
            std::array<UINT64, 2> values{};
            std::array<double, 2> record_us{}, submit_us{};
            for (size_t i = 0; i < slots.size(); ++i) {
                auto& slot = slots[i];
                values[i] = sequence[(sample + i) % sequence.size()];
                seeds[i] = dx.upload(&values[i], sizeof(values[i]));
                auto& cmd = producers[i] = dx.commands(produce_type);
                transition(cmd, slot.control.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                bind(cmd, slot.control.Get(), seeds[i].Get(), slot.payload.Get(), 0);
                cmd.list->Dispatch(1, 1, 1);
                transition(cmd, slot.control.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
                Dx::submit(producer, cmd);
            }
            check(producer->Signal(ready.Get(), flight));
            check(consumer->Wait(ready.Get(), flight));
            for (size_t i = 0; i < slots.size(); ++i) {
                if (mode == Fresh) {
                    const auto begin = Clock::now();
                    fresh[i] = record(slots[i]);
                    record_us[i] = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
                }
                ID3D12CommandList* lists[]{(mode == Fresh ? fresh[i] : slots[i].replay).list.Get()};
                const auto begin = Clock::now();
                consumer->ExecuteCommandLists(1, lists);
                submit_us[i] = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
            }
            check(consumer->Signal(dx.fence.Get(), ++dx.ticket));
            dx.wait(flight, ready.Get());
            const bool independent = dx.fence->GetCompletedValue() < dx.ticket;
            check(gate->Signal(flight));
            require(independent, "consumer gate was bypassed");
            dx.wait(dx.ticket);
            for (size_t i = 0; i < slots.size(); ++i) {
                const auto& slot = slots[i];
                void* read = nullptr;
                check(slot.result->Map(0, nullptr, &read));
                Controls control{};
                Payload actual{};
                std::array<UINT64, 2> ticks{};
                const auto* data = static_cast<const std::byte*>(read);
                std::memcpy(control.data(), data, control_size);
                std::memcpy(actual.data(), data + control_size, bytes);
                std::memcpy(ticks.data(), data + control_size + bytes, sizeof(ticks));
                const D3D12_RANGE no_write{};
                slot.result->Unmap(0, &no_write);
                const auto input = values[i];
                const Controls want{static_cast<UINT>(input), static_cast<UINT>(input >> 32), 1, 1, 1, UINT(!input)};
                const bool valid_control = control == want;
                const bool matches = actual == (input ? initial : slot.expected);
                const bool valid = valid_control && matches && ticks[1] >= ticks[0];
                pass &= valid;
                std::printf("{\"case\":\"predicate-gpu\",\"variant\":\"%s\",\"sample\":%llu,\"slot\":%zu,"
                            "\"controlMatch\":%s,\"match\":%s,\"recordUs\":%.3f,\"submitUs\":%.3f,\"gpuUs\":%.3f,\"control\":",
                            names[mode], sample, i, valid_control ? "true" : "false", valid ? "true" : "false",
                            record_us[i], submit_us[i], double(ticks[1] - ticks[0]) * 1.0e6 / double(frequency));
                words(control);
                std::printf(",\"expectedControl\":"); words(want);
                std::printf(",\"actual\":"); words(actual);
                std::printf(",\"expected\":"); words(input ? initial : slot.expected);
                std::puts("}");
            }
        }
    }
    return pass;
}

static bool as_stress(Dx& dx) {
    constexpr UINT scenes = 8, epochs = 24, repetitions = 2;
    constexpr UINT traversals = scenes * repetitions;
    constexpr UINT64 padding = 64ull * 1024 * 1024;
    ComPtr<IDXGIAdapter3> adapter;
    check(dx.adapter.As(&adapter));
    const auto memory = [&](const char* phase) {
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        check(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info));
        std::printf("{\"memory\":\"%s\",\"usage\":%llu,\"budget\":%llu}\n", phase, info.CurrentUsage, info.Budget);
        return info.Budget;
    };
    const auto budget = memory("before");
    const UINT64 pressure_count = (std::min)(8ull, budget / (8 * padding));
    std::vector<ComPtr<ID3D12Resource>> pressure;
    if (pressure_count) {
        const std::vector<std::byte> zero(padding);
        auto source = dx.upload(zero.data(), zero.size());
        auto commands = dx.commands();
        for (UINT64 i = 0; i < pressure_count; ++i) {
            auto buffer = dx.buffer(padding, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            transition(commands, buffer.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            commands.list->CopyBufferRegion(buffer.Get(), 0, source.Get(), 0, padding);
            transition(commands, buffer.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
            pressure.push_back(std::move(buffer));
        }
        dx.wait(dx.issue(dx.direct.Get(), commands));
    }
    std::printf("{\"pressureBytes\":%llu}\n", pressure_count * padding);
    memory("pressure-live");

    struct Slot {
        As blas, tlas;
        ComPtr<ID3D12Resource> instance;
        Address blas_va, tlas_va;
        UINT id;
        float distance = 0;
    };
    using Bank = std::vector<Slot>;
    const auto build_flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
    D3D12_RAYTRACING_GEOMETRY_DESC geom{};
    geom.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
    geom.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
    geom.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
    geom.Triangles.VertexCount = 3;
    geom.Triangles.VertexBuffer.StrideInBytes = sizeof(Vec);
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS bottom{};
    bottom.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    bottom.Flags = build_flags;
    bottom.NumDescs = 1;
    bottom.pGeometryDescs = &geom;
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS top{};
    top.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    top.Flags = build_flags;
    top.NumDescs = 1;
    std::array<Bank, 2> banks;
    for (UINT bank = 0; bank < banks.size(); ++bank) {
        for (UINT i = 0; i < scenes; ++i) {
            auto blas = dx.as(bottom);
            D3D12_RAYTRACING_INSTANCE_DESC desc{};
            std::memcpy(desc.Transform, identity.data(), sizeof(identity));
            const UINT id = 1 + bank * scenes + i;
            desc.InstanceID = id & 0x00ffffff;
            desc.InstanceMask = 255;
            desc.AccelerationStructure = blas.va();
            auto instance = dx.upload(&desc, sizeof(desc));
            top.InstanceDescs = instance->GetGPUVirtualAddress();
            auto tlas = dx.as(top);
            const auto blas_va = blas.va(), tlas_va = tlas.va();
            banks[bank].push_back({std::move(blas), std::move(tlas), std::move(instance), blas_va, tlas_va, id});
        }
    }
    const auto query_heap = [&](UINT count) {
        ComPtr<ID3D12QueryHeap> heap;
        const D3D12_QUERY_HEAP_DESC desc{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, count, 0};
        check(dx.device->CreateQueryHeap(&desc, IID_PPV_ARGS(&heap)));
        return heap;
    };
    auto build_query = query_heap(2), trace_query = query_heap(2 * traversals);
    auto build_times = dx.buffer(16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    auto trace_times = dx.buffer(16 * traversals, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    UINT64 compute_hz = 0, direct_hz = 0;
    check(dx.compute->GetTimestampFrequency(&compute_hz));
    check(dx.direct->GetTimestampFrequency(&direct_hz));
    require(compute_hz && direct_hz, "timestamp frequency");
    const auto elapsed_us = [](ID3D12Resource* data, UINT pairs, UINT64 hz) {
        void* ptr = nullptr;
        check(data->Map(0, nullptr, &ptr));
        const auto* ticks = static_cast<const UINT64*>(ptr);
        double total = 0;
        bool monotonic = true;
        for (UINT i = 0; i < pairs; ++i) {
            monotonic &= ticks[2 * i + 1] >= ticks[2 * i];
            total += double(ticks[2 * i + 1] - ticks[2 * i]);
        }
        const D3D12_RANGE no_write{};
        data->Unmap(0, &no_write);
        require(monotonic, "GPU timestamp order");
        return total * 1.0e6 / double(hz);
    };
    ComPtr<ID3D12Fence> compute_done, gate;
    check(dx.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&compute_done)));
    check(dx.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate)));
    UINT64 revision = 0;
    const auto rebuild = [&](Bank& bank, bool update, UINT generation) {
        auto cmd = dx.commands(D3D12_COMMAND_LIST_TYPE_COMPUTE);
        std::vector<ComPtr<ID3D12Resource>> inputs;
        cmd.list->EndQuery(build_query.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        for (auto& slot : bank) {
            require(slot.blas.va() == slot.blas_va && slot.tlas.va() == slot.tlas_va, "AS backing changed");
            slot.distance = 3.f + static_cast<float>(generation) + static_cast<float>(slot.id) * 0.125f;
            const float z = slot.distance;
            const std::array<float, 9> triangle{-1, -1, z, 1, -1, z, 0, 1, z};
            inputs.push_back(dx.upload(triangle.data(), sizeof(triangle)));
            geom.Triangles.VertexBuffer.StartAddress = inputs.back()->GetGPUVirtualAddress();
            top.InstanceDescs = slot.instance->GetGPUVirtualAddress();
            Dx::build(cmd, slot.blas, bottom, update ? slot.blas_va : 0);
            Dx::build(cmd, slot.tlas, top, update ? slot.tlas_va : 0);
        }
        cmd.list->EndQuery(build_query.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        cmd.list->ResolveQueryData(build_query.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, build_times.Get(), 0);
        Dx::submit(dx.compute.Get(), cmd);
        check(dx.compute->Signal(compute_done.Get(), ++revision));
        dx.wait(revision, compute_done.Get());
        return elapsed_us(build_times.Get(), 1, compute_hz);
    };
    rebuild(banks[0], false, 0);
    rebuild(banks[1], false, 1);
    const Ray ray{0, 0, 0, 0, 0, 0, 1, 128};
    auto input = dx.upload(ray.data(), sizeof(ray));
    bool pass = true;
    for (UINT epoch = 0; epoch <= epochs; ++epoch) {
        const UINT current = epoch % 2, next = current ^ 1;
        auto cmd = dx.commands();
        struct Trace { ComPtr<ID3D12Resource> output, data; };
        std::array<Trace, traversals> traces{};
        for (UINT i = 0; i < traversals; ++i) {
            auto& trace = traces[i];
            trace.output = dx.uav(sizeof(Row));
            trace.data = dx.buffer(sizeof(Row), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            dx.dispatch(cmd, banks[current][i / repetitions].tlas_va, input->GetGPUVirtualAddress(),
                        trace.output.Get(), trace.data.Get(), 1, 1, trace_query.Get(), 2 * i);
        }
        cmd.list->ResolveQueryData(trace_query.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2 * traversals, trace_times.Get(), 0);
        check(dx.direct->Wait(gate.Get(), epoch + 1));
        const auto completed = dx.issue(dx.direct.Get(), cmd);
        auto flight = std::move(banks[current]);
        const bool overlap_allowed = (epoch % 2) != 0;
        const bool pending_at_submit = dx.fence->GetCompletedValue() < completed;
        if (overlap_allowed) check(gate->Signal(epoch + 1));
        const bool update = (epoch % 4) < 2;
        double build_us = 0;
        if (epoch < epochs)
            build_us = rebuild(banks[next], update, epoch + 2);
        const bool pending_at_compute_end = dx.fence->GetCompletedValue() < completed;
        if (!overlap_allowed) check(gate->Signal(epoch + 1));
        dx.wait(completed);
        pass &= pending_at_submit && (overlap_allowed || pending_at_compute_end);
        for (UINT i = 0; i < traversals; ++i) {
            const auto& slot = flight[i / repetitions];
            const std::array<UINT, 17> expected{0, 0, 1, bits(slot.distance), 0, bits(128.f), slot.id, 0, 0, 0,
                                                bits(0.25f), bits(0.5f)};
            void* read = nullptr;
            check(traces[i].data->Map(0, nullptr, &read));
            std::array<UINT, 17> actual{};
            std::memcpy(actual.data(), read, sizeof(actual));
            traces[i].data->Unmap(0, nullptr);
            const bool match = actual == expected;
            pass &= match;
            std::printf("{\"case\":\"stress-traversal\",\"epoch\":%u,\"slot\":%u,\"repeat\":%u,\"match\":%s,\"expected\":",
                        epoch, slot.id, i % repetitions, match ? "true" : "false");
            words(expected);
            std::printf(",\"actual\":"); words(actual);
            std::puts("}");
        }
        std::printf("{\"case\":\"stress-timing\",\"epoch\":%u,\"directPendingAtSubmit\":%s,"
                    "\"overlapAllowed\":%s,\"directPendingAtComputeEnd\":%s,\"operation\":\"%s\","
                    "\"buildOrUpdateUs\":%.3f,\"traversalUs\":%.3f}\n",
                    epoch, pending_at_submit ? "true" : "false", overlap_allowed ? "true" : "false",
                    pending_at_compute_end ? "true" : "false", epoch == epochs ? "none" : update ? "update" : "build",
                    build_us, elapsed_us(trace_times.Get(), traversals, direct_hz));
        if (epoch < epochs && epoch % 4 == 0) {
            std::vector<ID3D12Pageable*> resources;
            for (const auto& slot : banks[next]) {
                resources.push_back(slot.blas.data.Get());
                resources.push_back(slot.tlas.data.Get());
            }
            const auto count = static_cast<UINT>(resources.size());
            check(dx.device->Evict(count, resources.data()));
            check(dx.device->MakeResident(count, resources.data()));
            std::printf("{\"residency\":\"restored\",\"epoch\":%u,\"resources\":%u}\n", epoch, count);
        }
        banks[current] = std::move(flight);
    }
    memory("pressure-and-scenes-live-after-fences");
    for (auto& bank : banks) bank.clear();
    pressure.clear();
    memory("released");
    return pass;
}

static bool predicate_texture(Dx& dx) {
    using Clock = std::chrono::steady_clock;
    using Controls = std::array<UINT, 6>;
    constexpr UINT tile_bytes = D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES;
    constexpr auto control_read = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT |
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_COPY_SOURCE;
    D3D12_FEATURE_DATA_D3D12_OPTIONS options{};
    D3D12_FEATURE_DATA_FORMAT_SUPPORT format{DXGI_FORMAT_R8G8B8A8_UINT};
    check(dx.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof(options)));
    check(dx.device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &format, sizeof(format)));
    require(options.TiledResourcesTier >= D3D12_TILED_RESOURCES_TIER_2
        && (format.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE), "requires tiled buffers and typed UINT UAV stores");

    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    heap.CreationNodeMask = heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC tex{};
    tex.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    tex.Width = tex.Height = 8;
    tex.DepthOrArraySize = tex.MipLevels = 2;
    tex.Format = format.Format;
    tex.SampleDesc.Count = 1;
    tex.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    std::array<D3D12_PLACED_SUBRESOURCE_FOOTPRINT, 4> footprint{};
    UINT64 image_bytes = 0;
    dx.device->GetCopyableFootprints(&tex, 0, 4, 0, footprint.data(), nullptr, nullptr, &image_bytes);
    constexpr UINT initial_texel = 0x11223344;
    const std::vector<UINT> initial((image_bytes + 3) / 4, initial_texel);
    auto reset = dx.upload(initial.data(), initial.size() * sizeof(UINT));
    D3D12_INDIRECT_ARGUMENT_DESC argument{};
    argument.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
    const D3D12_COMMAND_SIGNATURE_DESC sig{sizeof(D3D12_DISPATCH_ARGUMENTS), 1, &argument, 0};
    ComPtr<ID3D12CommandSignature> signature;
    check(dx.device->CreateCommandSignature(&sig, nullptr, IID_PPV_ARGS(&signature)));
    struct Slot {
        ComPtr<ID3D12Resource> source, texture, control, unused_uav, output;
        ComPtr<ID3D12Heap> pages;
        ComPtr<ID3D12DescriptorHeap> views;
        ComPtr<ID3D12QueryHeap> timestamps;
        std::array<std::array<UINT, 6>, 2> data{};
        std::array<UINT, 6> expected{};
        Commands replay;
    };
    const D3D12_TILED_RESOURCE_COORDINATE coordinate{};
    const D3D12_TILE_REGION_SIZE region{1, FALSE, 0, 0, 0};
    const D3D12_TILE_RANGE_FLAGS range_flags = D3D12_TILE_RANGE_FLAG_NONE;
    const UINT tile_count = 1;
    const auto map_page = [&](const Slot& slot, UINT page) {
        dx.direct->UpdateTileMappings(slot.source.Get(), 1, &coordinate, &region, slot.pages.Get(),
                                     1, &range_flags, &page, &tile_count, D3D12_TILE_MAPPING_FLAG_NONE);
    };
    const auto bind = [&](const Commands& cmd, const Slot& slot, ID3D12Resource* uav,
                          ID3D12Resource* condition, UINT op) {
        ID3D12DescriptorHeap* heaps[]{slot.views.Get()};
        cmd.list->SetDescriptorHeaps(1, heaps);
        cmd.list->SetComputeRootSignature(dx.root.Get());
        cmd.list->SetPipelineState(dx.pso.Get());
        cmd.list->SetComputeRootUnorderedAccessView(0, uav->GetGPUVirtualAddress());
        cmd.list->SetComputeRootShaderResourceView(1, condition->GetGPUVirtualAddress());
        cmd.list->SetComputeRootShaderResourceView(2, slot.source->GetGPUVirtualAddress());
        cmd.list->SetComputeRoot32BitConstant(3, op, 0);
        cmd.list->SetComputeRootDescriptorTable(4, slot.views->GetGPUDescriptorHandleForHeapStart());
    };
    const auto native_copy = [&](const Commands& cmd, const Slot& slot, bool to_texture) {
        for (UINT index = 0; index < footprint.size(); ++index) {
            D3D12_TEXTURE_COPY_LOCATION subresource{};
            subresource.pResource = slot.texture.Get();
            subresource.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            subresource.SubresourceIndex = index;
            D3D12_TEXTURE_COPY_LOCATION linear{};
            linear.pResource = to_texture ? reset.Get() : slot.output.Get();
            linear.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            linear.PlacedFootprint = footprint[index];
            cmd.list->CopyTextureRegion(to_texture ? &subresource : &linear, 0, 0, 0,
                                        to_texture ? &linear : &subresource, nullptr);
        }
    };
    enum Mode { Mutable, Fresh, Indirect, Guard };
    constexpr const char* names[]{"compute-replay", "compute-fresh", "compute-indirect", "compute-guard"};
    constexpr std::array<UINT64, 5> predicates{0, 1, 0, 1ull << 32, 0};
    std::array<ComPtr<ID3D12Resource>, predicates.size()> seeds{};
    for (size_t i = 0; i < predicates.size(); ++i)
        seeds[i] = dx.upload(&predicates[i], sizeof(UINT64));
    UINT64 frequency = 0;
    check(dx.compute->GetTimestampFrequency(&frequency));
    require(frequency && (image_bytes + sizeof(Controls)) % 8 == 0, "texture timing alignment");
    const D3D12_QUERY_HEAP_DESC query{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0};
    bool pass = true;
    for (const Mode mode : {Mutable, Fresh, Indirect, Guard}) {
        const auto record = [&](const Slot& slot) {
            auto cmd = dx.commands(D3D12_COMMAND_LIST_TYPE_COMPUTE);
            transition(cmd, slot.control.Get(), D3D12_RESOURCE_STATE_COMMON, control_read);
            transition(cmd, slot.source.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition(cmd, slot.texture.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            cmd.list->CopyBufferRegion(slot.output.Get(), image_bytes, slot.control.Get(), 0, sizeof(Controls));
            bind(cmd, slot, slot.unused_uav.Get(), slot.control.Get(), mode == Guard ? 1u : 2u);
            cmd.list->EndQuery(slot.timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
            if (mode == Indirect) {
                cmd.list->ExecuteIndirect(signature.Get(), 1, slot.control.Get(), 8, slot.control.Get(), 20);
            } else if (mode == Guard) {
                cmd.list->Dispatch(1, 1, 1);
            } else {
                cmd.list->SetPredication(slot.control.Get(), 0, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO);
                cmd.list->Dispatch(1, 1, 1);
                cmd.list->SetPredication(nullptr, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
            }
            cmd.list->EndQuery(slot.timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
            transition(cmd, slot.texture.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            native_copy(cmd, slot, false);
            transition(cmd, slot.texture.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
            transition(cmd, slot.source.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
            transition(cmd, slot.control.Get(), control_read, D3D12_RESOURCE_STATE_COMMON);
            cmd.list->ResolveQueryData(slot.timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, slot.output.Get(),
                                       image_bytes + sizeof(Controls));
            check(cmd.list->Close());
            return cmd;
        };
        std::array<Slot, 2> slots{};
        for (UINT i = 0; i < slots.size(); ++i) {
            auto& slot = slots[i];
            check(dx.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &tex, D3D12_RESOURCE_STATE_COMMON,
                                                     nullptr, IID_PPV_ARGS(&slot.texture)));
            D3D12_RESOURCE_DESC buffer{};
            buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            buffer.Width = tile_bytes;
            buffer.Height = 1;
            buffer.DepthOrArraySize = buffer.MipLevels = 1;
            buffer.SampleDesc.Count = 1;
            buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            check(dx.device->CreateReservedResource(&buffer, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                    IID_PPV_ARGS(&slot.source)));
            const D3D12_HEAP_DESC pages{2ull * tile_bytes, heap, 0, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS};
            check(dx.device->CreateHeap(&pages, IID_PPV_ARGS(&slot.pages)));
            slot.control = dx.uav(sizeof(Controls), D3D12_RESOURCE_STATE_COMMON);
            slot.unused_uav = dx.uav(sizeof(Controls));
            slot.output = dx.buffer(image_bytes + sizeof(Controls) + 16, D3D12_HEAP_TYPE_READBACK,
                                    D3D12_RESOURCE_STATE_COPY_DEST);
            check(dx.device->CreateQueryHeap(&query, IID_PPV_ARGS(&slot.timestamps)));
            slot.expected.fill(initial_texel);
            auto initialise = dx.commands();
            transition(initialise, slot.texture.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            native_copy(initialise, slot, true);
            transition(initialise, slot.texture.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
            dx.wait(dx.issue(dx.direct.Get(), initialise));
            const D3D12_DESCRIPTOR_HEAP_DESC views{
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
            check(dx.device->CreateDescriptorHeap(&views, IID_PPV_ARGS(&slot.views)));
            D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
            view.Format = tex.Format;
            view.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            view.Texture2DArray = {1, 1, 1, 0};
            dx.device->CreateUnorderedAccessView(slot.texture.Get(), nullptr, &view,
                                                slot.views->GetCPUDescriptorHandleForHeapStart());
            for (UINT page = 0; page < 2; ++page) {
                auto& words = slot.data[page];
                for (UINT word = 0; word < words.size(); ++word)
                    words[word] = 0x69070811u ^ ((word + 1 + page * 13 + i * 27) * 2654435761u);
                map_page(slot, page);
                auto uploaded = dx.upload(words.data(), sizeof(words));
                auto cmd = dx.commands();
                transition(cmd, slot.source.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
                cmd.list->CopyBufferRegion(slot.source.Get(), 0, uploaded.Get(), 0, sizeof(words));
                transition(cmd, slot.source.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
                dx.wait(dx.issue(dx.direct.Get(), cmd));
            }
            if (mode != Fresh) slot.replay = record(slot);
        }
        ComPtr<ID3D12Fence> ready, gate;
        check(dx.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&ready)));
        check(dx.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate)));
        for (UINT sample = 0; sample < 20; ++sample) {
            std::array<Commands, 2> producers{}, fresh{};
            std::array<double, 2> record_us{}, submit_us{};
            check(dx.compute->Wait(gate.Get(), sample + 1));
            for (UINT i = 0; i < slots.size(); ++i) {
                auto& slot = slots[i];
                const auto& seed = seeds[(sample + i) % seeds.size()];
                map_page(slot, (sample + i) % 2);
                auto& cmd = producers[i] = dx.commands();
                transition(cmd, slot.control.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                transition(cmd, slot.source.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                bind(cmd, slot, slot.control.Get(), seed.Get(), 0);
                cmd.list->Dispatch(1, 1, 1);
                transition(cmd, slot.control.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
                transition(cmd, slot.source.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
                Dx::submit(dx.direct.Get(), cmd);
            }
            check(dx.direct->Signal(ready.Get(), sample + 1));
            check(dx.compute->Wait(ready.Get(), sample + 1));
            for (UINT i = 0; i < slots.size(); ++i) {
                if (mode == Fresh) {
                    const auto begin = Clock::now();
                    fresh[i] = record(slots[i]);
                    record_us[i] = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
                }
                ID3D12CommandList* lists[]{(mode == Fresh ? fresh[i] : slots[i].replay).list.Get()};
                const auto begin = Clock::now();
                dx.compute->ExecuteCommandLists(1, lists);
                submit_us[i] = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
            }
            check(dx.compute->Signal(dx.fence.Get(), ++dx.ticket));
            dx.wait(sample + 1, ready.Get());
            const bool consumer_pending = dx.fence->GetCompletedValue() < dx.ticket;
            check(gate->Signal(sample + 1));
            require(consumer_pending, "texture consumer passed the gate");
            dx.wait(dx.ticket);
            for (UINT i = 0; i < slots.size(); ++i) {
                auto& slot = slots[i];
                const auto input = predicates[(sample + i) % predicates.size()];
                const auto page = (sample + i) % 2;
                if (!input) slot.expected = slot.data[page];
                void* read = nullptr;
                check(slot.output->Map(0, nullptr, &read));
                Controls control{};
                const auto* raw = static_cast<const std::byte*>(read);
                std::memcpy(control.data(), raw + image_bytes, sizeof(control));
                std::array<UINT64, 2> ticks{};
                std::memcpy(ticks.data(), raw + image_bytes + sizeof(control), sizeof(ticks));
                const Controls want{static_cast<UINT>(input), static_cast<UINT>(input >> 32), 1, 1, 1, UINT(!input)};
                UINT touched_mismatches = 0, untouched_mismatches = 0;
                std::vector<UINT> readback;
                for (UINT sub = 0; sub < footprint.size(); ++sub) {
                    const auto& part = footprint[sub];
                    for (UINT y = 0; y < part.Footprint.Height; ++y) {
                        for (UINT x = 0; x < part.Footprint.Width; ++x) {
                            UINT texel = 0;
                            std::memcpy(&texel, raw + part.Offset + y * part.Footprint.RowPitch + x * 4, 4);
                            readback.push_back(texel);
                            if (sub == 3 && x >= 1 && x <= 2 && y >= 1 && y <= 3) {
                                const bool wrong = texel != slot.expected[(y - 1) * 2 + (x - 1)];
                                if (input) untouched_mismatches += wrong;
                                else touched_mismatches += wrong;
                            } else {
                                untouched_mismatches += texel != initial_texel;
                            }
                        }
                    }
                }
                slot.output->Unmap(0, nullptr);
                const bool valid = control == want && !touched_mismatches && !untouched_mismatches &&
                    ticks[1] >= ticks[0];
                pass &= valid;
                std::printf("{\"case\":\"predicate-texture\",\"variant\":\"%s\",\"sample\":%u,\"slot\":%u,"
                            "\"mapping\":%u,\"controlMatch\":%s,\"touchedMismatches\":%u,\"untouchedMismatches\":%u,"
                            "\"match\":%s,\"recordUs\":%.3f,\"submitUs\":%.3f,\"gpuUs\":%.3f,\"actual\":[",
                            names[mode], sample, i, page, control == want ? "true" : "false",
                            touched_mismatches, untouched_mismatches, valid ? "true" : "false", record_us[i], submit_us[i],
                            double(ticks[1] - ticks[0]) * 1.0e6 / double(frequency));
                for (size_t j = 0; j < readback.size(); ++j)
                    std::printf("%s\"%08x\"", j ? "," : "", readback[j]);
                std::puts("]}");
            }
        }
    }
    return pass;
}

static bool candidate_sequence(Dx& dx) {
    const std::array<float, 18> triangles{
        -1, -1, 2, 1, -1, 2, 0, 1, 2,
        -1, -1, 4, 1, -1, 4, 0, 1, 4,
    };
    struct Case { Ray ray; UINT required; UINT boundary; };
    const std::array<Case, 10> cases{{
        {{0, 0, 0, 0,     0, 0, 1, 8}, 3, 0},
        {{0, 0, 0, 0.5f,  0, 0, 1, 8}, 3, 0},
        {{0, 0, 0, 0,     0, 0, 1, 3}, 1, 0},
        {{2, 0, 0, 0,     0, 0, 1, 8}, 0, 0},
        {{0, 0, 0, 0.25f, 0, 0, 1, 8}, 3, 0},
        {{0, 0, 0, 1,     0, 0, 1, 8}, 3, 0},
        {{0, 0, 0, 3,     0, 0, 1, 8}, 2, 0},
        {{0, 0, 0, 2,     0, 0, 1, 8}, 2, 1},
        {{0, 0, 0, 0,     0, 0, 1, 4}, 1, 2},
        {{0, 0, 0, 4,     0, 0, 1, 8}, 0, 2},
    }};
    std::array<Ray, cases.size()> inputs{};
    for (size_t i = 0; i < cases.size(); ++i) inputs[i] = cases[i].ray;
    const auto rows = dx.run(false, false, identity, inputs, {}, false, UINT_MAX, false, triangles);
    bool pass = true;
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        const UINT mask = row[0];
        const bool admitted = (mask & cases[i].required) == cases[i].required &&
            (mask & ~(cases[i].required | cases[i].boundary)) == 0;
        const bool committed = (mask & 2) != 0;
        const UINT first = row[2] == 9 ? 1 : 0;
        const bool order = mask == 3 ? row[2] == 6 || row[2] == 9 : row[2] == mask;
        bool matches = admitted && order && row[63] == row[2] && row[1] == static_cast<UINT>(std::popcount(mask)) &&
            row[3] == static_cast<UINT>(committed) && row[4] == (committed ? 1u : UINT_MAX)
            && row[5] == bits(committed ? 4.0f : inputs[i][7])
            && row[6] == row[5] && row[7] == bits(committed ? 0.25f : 0.0f)
            && row[20] == bits(committed ? 0.5f : 0.0f);
        for (UINT candidate = 0; candidate < 2; ++candidate) {
            if ((mask & (1u << candidate)) == 0) continue;
            const auto* fields = row.data() + 8 + candidate * 6;
            const bool before = candidate == 0 && first == 1;
            const bool after = before || candidate == 1;
            matches &= fields[0] == bits(candidate == 0 ? 2.0f : 4.0f) &&
                fields[1] == bits(0.25f) && fields[2] == bits(0.5f) &&
                fields[3] == static_cast<UINT>(before) && fields[4] == static_cast<UINT>(after) &&
                fields[5] == bits(after ? 4.0f : inputs[i][7]);
        }
        for (UINT epoch = 0; epoch <= row[1] && epoch <= 2; ++epoch) {
            const auto* fields = row.data() + 21 + 14 * epoch;
            const bool more = epoch < row[1];
            matches &= fields[0] == static_cast<UINT>(more);
            matches &= fields[1] <= 1 && fields[2] == (fields[1] ? 1u : UINT_MAX);
            matches &= fields[3] == bits(fields[1] ? 4.0f : inputs[i][7]);
            if (more) {
                matches &= fields[4] <= 1 && fields[5] == bits(fields[4] == 0 ? 2.0f : 4.0f);
                matches &= fields[6] == 0 && fields[7] == 0;
                matches &= fields[8] <= 1 && fields[9] == (fields[8] ? 1u : UINT_MAX);
                matches &= fields[10] == bits(fields[8] ? 4.0f : inputs[i][7]);
                matches &= fields[11] == fields[10] && fields[12] == 0 && fields[13] == 0;
            }
        }
        // Boundary candidates are captured independently of the state check.
        const bool windows_bounds = mask == cases[i].required;
        std::printf("{\"case\":%zu,\"match\":%s,\"windowsBoundsMatch\":%s,\"row\":[",
                    i, matches ? "true" : "false", windows_bounds ? "true" : "false");
        for (size_t j = 0; j < 64; ++j) std::printf("%s\"%08x\"", j ? "," : "", row[j]);
        std::puts("]}");
        pass &= matches;
    }
    return pass;
}

static bool candidate_equal_t(Dx& dx) {
    std::array<float, 18> triangles{
        -1, -1, 4, 1, -1, 4, 0, 1, 4,
        -2, -2, 4, 2, -2, 4, 0, 2, 4,
    };
    auto reversed = triangles;
    std::rotate(reversed.begin(), reversed.begin() + 9, reversed.end());
    const std::array<Ray, 3> rays{{
        {0, 0, 0, 0, 0, 0, 1, 8}, // both triangles within the ray
        {0, 0, 0, 0, 0, 0, 1, 4}, // both at the exact upper endpoint
        {0, 0, 0, 4, 0, 0, 1, 8}, // both at the exact lower endpoint
    }};
    bool pass = true;
    for (const auto* geometry : {&triangles, &reversed}) {
        const auto rows = dx.run(false, false, identity, rays, {}, false, UINT_MAX, false, *geometry);
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& row = rows[i];
            const UINT mask = row[0];
            const UINT order = row[2];
            const bool committed = (mask & 2) != 0;
            const bool consistent = mask <= 3 && row[1] == static_cast<UINT>(std::popcount(mask))
                && (mask == 3 ? order == 6 || order == 9 : order == mask) && row[63] == order
                && row[3] == static_cast<UINT>(committed) && row[4] == (committed ? 1u : UINT_MAX)
                && row[5] == bits(committed ? 4.0f : rays[i][7])
                && (i != 0 || committed);
            // The SDK triangle predicate excludes T == TMax and prunes an
            // equal-T sibling once a candidate commits.
            const bool xbox_bounds = i != 1 || mask == 0;
            const bool xbox_pruning = order != 9;
            std::printf("{\"case\":%zu,\"reversed\":%s,\"mask\":%u,\"order\":%u,"
                        "\"atomic\":%u,\"committed\":%u,\"terminalTBits\":\"%08x\","
                        "\"xboxBounds\":%s,\"xboxPruning\":%s,\"consistent\":%s}\n",
                        i, geometry == &reversed ? "true" : "false", mask, order, row[63], row[3], row[6],
                        xbox_bounds ? "true" : "false", xbox_pruning ? "true" : "false",
                        consistent ? "true" : "false");
            pass &= consistent;
        }
    }
    return pass;
}

static bool candidate_overlap(Dx& dx) {
    const std::array<float, 18> triangles{
        -1, -1, 4, 1, -1, 4, 0, 1, 4,
        -1, -1, 5, 1, -1, 5, 0, 1, 5,
    };
    constexpr Matrix scaled{2, 0, 0, 0, 0, 0.5f, 0, 0, 0, 0, 1, 0};
    constexpr Matrix translated{2, 0, 0, 3, 0, 0.5f, 0, 0, 0, 0, 1, 0};
    const std::array<Ray, 2> rays{{{0, 0, 0, 0, 0, 0, 1, 8}, {0, 0, 0, 0, 0, 0, 1, 8}}};
    bool pass = true;
    for (const auto* transform : {&scaled, &translated}) {
        const auto rows = dx.run(false, false, identity, rays, {}, false, UINT_MAX, false, triangles, transform);
        const UINT mask = transform == &scaled ? 15 : 3;
        for (size_t r = 0; r < rows.size(); ++r) {
            const auto& row = rows[r];
            const bool commit = r == 1;
            bool matches = row[3] == 0;
            if (commit) {
                matches &= (row[0] & ~mask) == 0 && (row[0] & 5) != 0 &&
                    row[1] == static_cast<UINT>(std::popcount(row[0])) && row[1] == row[2] &&
                    row[4] == 1 && row[5] == bits(4.0f) && row[6] == 0 &&
                    row[7] <= (transform == &scaled ? 1u : 0u);
            } else {
                matches &= row[0] == mask && row[1] == static_cast<UINT>(std::popcount(mask)) &&
                    row[2] == 0 && row[4] == 0 && row[5] == bits(8.0f);
            }
            std::printf("{\"overlapping\":%s,\"commit\":%s,\"match\":%s,\"row\":[",
                transform == &scaled ? "true" : "false", commit ? "true" : "false", matches ? "true" : "false");
            for (size_t j = 0; j < 32; ++j) std::printf("%s\"%08x\"", j ? "," : "", row[j]);
            std::puts("]}");
            pass &= matches;
        }
    }
    return pass;
}

static bool committed_distance(Dx& dx, UINT threads) {
    constexpr std::array<float, 9> triangle{-1, -1, 4, 1, -1, 4, 0, 1, 4};
    std::vector<Ray> rays(threads == 1 ? 2 : threads);
    for (UINT lane = 0; lane < rays.size(); ++lane)
        rays[lane] = {0, 0, 0, lane & 1 ? 2.f : 0.f, 0, 0, 1, 8};
    const auto rows = dx.run(false, false, identity, rays, {}, false, UINT_MAX, false, triangle, nullptr, nullptr, threads);
    bool pass = true;
    for (UINT lane = 0; lane < rows.size(); ++lane) {
        const auto& row = rows[lane];
        const bool same = row[0] == 1 && row[1] == bits(4.f) && (row[2] == bits(4.f) || row[2] == UINT_MAX)
            && row[3] == bits(4.f) && row[4] == 0 && row[5] == 1 && row[6] == bits(rays[lane][3]) && row[7] == bits(8.f);
        std::printf("{\"lane\":%u,\"match\":%s,\"row\":", lane, same ? "true" : "false");
        words(row, 8);
        std::puts("}");
        pass &= same;
    }
    return pass;
}

static bool committed_getters(Dx& dx) {
    const std::array<float, 9> triangle{-1, -1, 4, 1, -1, 4, 0, 1, 4};
    const std::array<Ray, 4> inputs{{
        {0, 0, 0, 0,    0, 0, 1, 8}, {0, 0, 0, 0.5f, 0, 0, 1, 8},
        {0, 0, 0, 0,    0, 0, 1, 8}, {0, 0, 0, 0.5f, 0, 0, 1, 8},
    }};
    const auto rows = dx.run(false, false, identity, inputs, {}, false, UINT_MAX, false, triangle);
    bool pass = true;
    const auto a_t = bits(4.0f);
    const auto b_t = bits(3.0f);
    for (size_t r = 0; r < rows.size(); ++r) {
        const auto& row = rows[r];
        bool correct = row[0] == 1 && row[1] == 0 && row[2] == 0 && row[3] == a_t &&
            row[4] == 1 && row[5] == 0 && row[6] == 0 && row[7] == a_t &&
            row[8] == a_t && row[9] == 0 && row[10] == 0 && row[11] == a_t;
        if (r >= 2) {
            correct &= row[12] == 1 && row[13] == 0 && row[14] == 0 && row[15] == b_t &&
                row[16] == 1 && row[17] == 0 && row[18] == b_t && row[19] == b_t &&
                row[20] == 0 && row[21] == b_t;
        }
        std::printf("{\"case\":%zu,\"match\":%s,\"row\":[", r, correct ? "true" : "false");
        for (size_t j = 0; j < 22; ++j) std::printf("%s\"%08x\"", j ? "," : "", row[j]);
        std::puts("]}");
        pass &= correct;
    }
    return pass;
}

static bool committed_geometry(Dx& dx, bool minimal) {
    const std::array<float, 9> triangle{-1, -1, 4, 1, -1, 4, 0, 1, 4};
    const std::array<Matrix, 3> instances{identity, Matrix{1, 0, 0, 1, 0, 1, 0, -2, 0, 0, 1, 4},
        Matrix{2, 0, 0, 1, 0, 0.5f, 0, -2, 0, 0, 4, 8}};
    const auto adjacent = [](float t, int delta) {
        return value(static_cast<UINT>(static_cast<int>(bits(t)) + delta));
    };
    bool pass = true;
    for (const bool procedural : {false, true}) {
        const float t = procedural ? 3.0f : 4.0f;
        const std::array<std::array<float, 2>, 9> ranges{{
            {0, 8}, {0.25f, 8}, {0.5f, 8}, {1, 8}, {t, 8}, {0, t},
            {adjacent(t, -1), 8}, {0, adjacent(t, -1)}, {0, adjacent(t, 1)},
        }};
        for (size_t instance = 0; instance < instances.size(); ++instance) {
            if (minimal && instance != 0) break;
            const auto o = transform(instances[instance], {0, 0, 0}, 1);
            const auto d = transform(instances[instance], {0, 0, 1}, 0);
            // Same binary shader and ray records as the full matrix.
            const std::array<size_t, 2> controls{0, 2};
            std::vector<std::array<float, 9>> rays(minimal ? controls.size() : ranges.size());
            const auto select_range = [&](size_t i) { return minimal ? controls[i] : i; };
            for (size_t i = 0; i < rays.size(); ++i)
                rays[i] = {o[0], o[1], o[2], ranges[select_range(i)][0], d[0], d[1], d[2], ranges[select_range(i)][1], t};
            const auto rows = dx.run(procedural, false, instances[instance], rays, {}, false, UINT_MAX, false, triangle);
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto& row = rows[i];
                const UINT hit = procedural ? 2 : 1;
                const auto [low, high] = ranges[select_range(i)];
                const bool should_hit = procedural ? low <= t && t <= high : low < t && t < high;
                const bool bounds_match = row[3] == (should_hit ? hit : 0u);
                bool state_match = row[1] == 0 && row[13] == 0 && row[14] == row[3];
                if (row[0]) {
                    state_match &= row[2] == (procedural ? 1u : 0u) && row[4] == 0 && row[5] == 0 &&
                        row[6] == 0 && row[7] == bits(t);
                }
                if (row[3] == hit) {
                    state_match &= row[8] == 0 && row[9] == 0 && row[10] == 0 &&
                        row[11] == bits(t) && row[12] == bits(t) && row[15] == bits(t);
                } else {
                    state_match &= row[3] == 0 && row[15] == bits(high);
                }
                pass &= bounds_match && state_match;
                std::printf("{\"procedural\":%s,\"transform\":%zu,\"case\":%zu,"
                            "\"boundsMatch\":%s,\"stateMatch\":%s,\"row\":[",
                            procedural ? "true" : "false", instance, select_range(i),
                            bounds_match ? "true" : "false", state_match ? "true" : "false");
                for (size_t j = 0; j < 16; ++j) std::printf("%s\"%08x\"", j ? "," : "", row[j]);
                std::puts("]}");
            }
        }
    }
    return pass;
}

static bool committed_scaled(Dx& dx) {
    constexpr std::array<float, 9> triangle{-1, -1, 4, 1, -1, 4, 0, 1, 4};
    bool pass = true;
    for (const bool procedural : {false, true}) {
        const float plane = procedural ? 3.0f : 4.0f;
        std::vector<std::array<float, 9>> rays;
        for (const float speed : {0.5f, 1.0f, 2.0f}) {
            for (const float min : {0.0f, 0.5f}) {
                rays.push_back({0, 0, 0, min, 0, 0, speed, 32, plane / speed});
            }
        }
        const auto rows = dx.run(procedural, false, identity, rays, {}, false, UINT_MAX, false, triangle);
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& row = rows[i];
            const UINT hit = procedural ? 2 : 1;
            const UINT exact = bits(rays[i][8]);
            const bool identity_matches = row[0] == 1 && row[1] == 0 && row[2] == (procedural ? 1u : 0u)
                && row[3] == hit && row[4] == 0 && row[5] == 0 && row[6] == 0
                && row[8] == 0 && row[9] == 0 && row[10] == 0 && row[13] == 0 && row[14] == hit;
            const bool match = identity_matches && row[7] == exact && row[11] == exact && row[12] == exact && row[15] == exact;
            pass &= match;
            std::printf("{\"procedural\":%s,\"directionZ\":%.9g,\"tMin\":%.9g,\"expectedT\":%.9g,"
                        "\"identityMatches\":%s,\"candidateT\":%.9g,\"committed\":[%.9g,%.9g,%.9g],\"match\":%s}\n",
                        procedural ? "true" : "false", rays[i][6], rays[i][3], rays[i][8],
                        identity_matches ? "true" : "false", value(row[7]), value(row[11]), value(row[12]), value(row[15]),
                        match ? "true" : "false");
        }
    }
    return pass;
}

static bool callback_rounds(Dx& dx) {
    struct Event {
        UINT lane, key, round, primitive, candidate, child, lo, hi, first, selected, shuffled, add, exchange, cas;
    };
    const std::array<float, 18> triangles{
        -1, -1, 3, 1, -1, 3, 0, 1, 3,
        -1, -1, 4, 1, -1, 4, 0, 1, 4,
    };
    std::array<Ray, 128> rays{};
    for (UINT lane = 0; lane < rays.size(); ++lane) {
        const float x = lane < 17 || lane % 7 == 0 ? 2.0f : 0.0f;
        const float cap = lane < 64 || lane % 3 == 0 ? 3.5f : 8.0f;
        rays[lane] = {x, 0, 0, 0, 0, 0, 1, cap};
    }
    const auto rows = dx.run(false, false, identity, rays, {}, true, UINT_MAX, false, triangles, nullptr, nullptr, 128);
    bool pass = true;
    const UINT rounds = rows[0][4];
    require(rounds >= 3 && rounds <= 8, "unexpected terminal round");
    for (UINT wave = 0; wave < 2; ++wave) {
        const UINT base = wave * 64;
        std::vector<Event> events;
        for (UINT lane = base; lane < base + 64; ++lane) {
            const auto& row = rows[lane];
            const UINT expected = rays[lane][0] != 0.0f ? 0u : rays[lane][7] < 4.0f ? 1u : 2u;
            pass &= row[0] == expected && row[4] == rounds;
            UINT seen = 0, after = 0;
            for (UINT i = 0; i < (std::min)(row[0], 4u); ++i) {
                const auto* f = row.data() + 8 + 14 * i;
                const Event e{lane, 1 + lane + 128 * i, f[0], f[1], f[2], f[3], f[4], f[5],
                              f[6], f[7], f[8], f[9], f[10], f[11]};
                pass &= e.primitive < expected && e.round > after && e.round < rounds &&
                    e.candidate == bits(e.primitive == 0 ? 3.0f : 4.0f) &&
                    e.child == bits((lane & 1) != 0 ? 8.0f : 3.0f);
                const UINT bit = 1u << (e.primitive & 31);
                pass &= (seen & bit) == 0;
                seen |= bit;
                after = e.round;
                events.push_back(e);
            }
            pass &= seen == ((1u << expected) - 1);
            std::printf("{\"lane\":%u,\"row\":[", lane);
            for (size_t j = 0; j < row.size(); ++j) std::printf("%s%u", j ? "," : "", row[j]);
            std::puts("]}");
        }
        UINT add = 0, exchange = 0, cas = 0;
        for (UINT round = 0; round < rounds; ++round) {
            std::vector<const Event*> ready;
            UINT64 mask = 0;
            for (const auto& event : events) if (event.round == round) {
                ready.push_back(&event);
                mask |= UINT64{1} << (event.lane - base);
            }
            if (ready.empty()) continue;
            const auto pick = [&](UINT lane) {
                const auto found = std::find_if(ready.begin(), ready.end(), [&](const Event* e) { return e->lane == lane; });
                return found == ready.end() ? 0u : (*found)->child;
            };
            for (const auto& e : ready) {
                const UINT64 observed = UINT64{e->lo} | UINT64{e->hi} << 32;
                pass &= observed == mask && e->first == ready.front()->key &&
                    e->selected == pick(base + 40) && e->shuffled == pick(e->lane ^ 32);
            }
            // All event programs have Add -> Exchange -> CAS order. A legal
            // schedule can complete each operation class in its observed
            // order within this barrier interval.
            std::ranges::sort(ready, {}, &Event::add);
            for (const auto& e : ready) pass &= e->add == add++;
            auto pending = ready;
            while (!pending.empty()) {
                const auto next = std::find_if(pending.begin(), pending.end(), [exchange](const Event* e) {
                    return e->exchange == exchange;
                });
                if (next == pending.end()) { pass = false; break; }
                exchange = (*next)->key;
                pending.erase(next);
            }
            if (cas == 0) {
                const auto winner = std::find_if(ready.begin(), ready.end(), [](const Event* e) { return e->cas == 0; });
                if (winner == ready.end()) pass = false;
                else {
                    cas = (*winner)->key;
                    ready.erase(winner);
                }
            }
            for (const auto& e : ready) pass &= e->cas == cas;
        }
        for (UINT lane = base; lane < base + 64; ++lane)
            pass &= rows[lane][1] == add && rows[lane][2] == exchange && rows[lane][3] == cas;
        std::printf("{\"wave\":%u,\"events\":%zu,\"rounds\":%u}\n", wave, events.size(), rounds);
    }
    return pass;
}

static bool lifted_query(Dx& dx, bool candidates, bool recognised, bool observed, bool nested, bool nested_query, bool waterfall, bool warmup) {
    const std::array<float, 18> triangles{
        -1, -1, 3, 1, -1, 3, 0, 1, 3,
        -1, -1, 4, 1, -1, 4, 0, 1, 4,
    };
    const auto geometry = observed || nested ? std::span<const float>{triangles} : std::span<const float>{};
    bool pass = true;
    const bool opaque = !candidates && !observed && !nested && !nested_query;
    const std::array<Ray, 64> rays{};
    constexpr std::array<UINT, 2> descriptor_words{0x01912345, 0x8c162197};
    const auto selected_words = waterfall ? &descriptor_words : nullptr;
    constexpr std::array<UINT, 5> cutoffs{0u, 17u, 32u, 49u, 64u};
    if (warmup)
        for (const UINT cutoff : cutoffs)
            dx.run(false, opaque, identity, rays, {}, false, cutoff, candidates, geometry, nullptr, selected_words);
    for (const UINT cutoff : cutoffs) {
        const auto rows = dx.run(false, opaque, identity, rays, {}, true, cutoff, candidates, geometry, nullptr, selected_words);
        std::printf("{\"cutoff\":%u,\"lanes\":[", cutoff);
        // x=0 at y=0 intersects every triangle. x=2 misses.
        const auto expected = [cutoff, candidates, recognised, observed, nested, nested_query, selected_words](UINT lane) {
            if (nested_query) {
                if (lane < cutoff) return 0u;
                const UINT child = bits((lane & 1) ? 8.0f : 3.0f)
                    + (selected_words ? (*selected_words)[lane & 1] : 0u);
                return child + bits(3.0f) + (observed ? child + bits(4.0f) : 0u);
            }
            if (nested) return lane < cutoff ? 0u : (lane & 1) ? 2u : bits(3.0f) + 2u;
            if (observed) return lane < cutoff ? 0u : bits(3.0f) + bits(4.0f);
            if (recognised) return bits(lane < cutoff ? 8.0f : 3.0f);
            return lane < cutoff ? 0u : candidates ? 3u : 8u;
        };
        for (UINT lane = 0; lane < 64; ++lane) {
            const auto* words = rows[lane / 16].data() + (lane % 16) * 4;
            pass &= words[0] == expected(lane) && words[1] == cutoff &&
                words[2] == expected(0) && words[3] == expected(40);
            std::printf("%s[%u,%u,%u,%u]", lane ? "," : "", words[0], words[1], words[2], words[3]);
        }
        std::puts("]}");
        for (size_t i = 4; i < rows.size(); ++i)
            for (const auto word : rows[i]) pass &= word == 0xdeadbeef;
    }
    return pass;
}

static void collision_pipeline(Dx& dx, const wchar_t* path, bool software) {
    std::ifstream file(std::filesystem::path{path}, std::ios::binary);
    const std::vector<char> code((std::istreambuf_iterator<char>(file)), {});
    require(!code.empty(), "missing archived DXIL");
    std::array<D3D12_ROOT_PARAMETER1, 4> parms{};
    parms[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    parms[0].Constants = {0, 0, software ? 13u : 12u};
    parms[1].ParameterType = parms[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    parms[1].Descriptor = {software ? 254u : 230u, 1, D3D12_ROOT_DESCRIPTOR_FLAG_NONE};
    parms[2].Descriptor = {255, 1, D3D12_ROOT_DESCRIPTOR_FLAG_NONE};
    parms[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    parms[3].Descriptor = {253, 1, D3D12_ROOT_DESCRIPTOR_FLAG_NONE};
    std::array<D3D12_STATIC_SAMPLER_DESC, 3> samplers{};
    for (UINT n = 0; n < samplers.size(); ++n) {
        auto& s = samplers[n];
        s.Filter = static_cast<D3D12_FILTER>(n == 1 ? 21 : 20);
        s.AddressU = s.AddressV = s.AddressW = n == 0 ? D3D12_TEXTURE_ADDRESS_MODE_CLAMP : D3D12_TEXTURE_ADDRESS_MODE_WRAP;
        s.MaxAnisotropy = 1;
        s.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
        s.MaxLOD = 12;
        s.ShaderRegister = n;
    }
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC signature{};
    signature.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    auto& d = signature.Desc_1_1;
    d.NumParameters = software ? 4 : 3;
    d.pParameters = parms.data();
    d.NumStaticSamplers = static_cast<UINT>(samplers.size());
    d.pStaticSamplers = samplers.data();
    d.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT |
        D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED |
        D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
    ComPtr<ID3DBlob> blob;
    check(D3D12SerializeVersionedRootSignature(&signature, &blob, nullptr));
    if (software) {
        auto output = std::filesystem::path{path};
        output.replace_extension("rootsig");
        std::ofstream signature_file(output, std::ios::binary);
        require(bool(signature_file.write(static_cast<const char*>(blob->GetBufferPointer()), blob->GetBufferSize())),
                "could not save Collision root signature");
    }
    check(dx.device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&dx.root)));
    D3D12_COMPUTE_PIPELINE_STATE_DESC pipeline{};
    pipeline.pRootSignature = dx.root.Get();
    pipeline.CS = {code.data(), code.size()};
    check(dx.device->CreateComputePipelineState(&pipeline, IID_PPV_ARGS(&dx.pso)));
}

enum class CollisionCase { Empty, Terminal, Mixed, AlphaAccepted, Overlap };

static void collision_dispatch(Dx& dx, CollisionCase scenario, bool timed, std::span<const char> guest_bvh,
                               const std::filesystem::path& shader_path, UINT groups = 1) {
    const bool software = !guest_bvh.empty();
    const bool terminal = scenario == CollisionCase::Terminal;
    const bool overlap = scenario == CollisionCase::Overlap;
    const bool mixed = scenario == CollisionCase::Mixed || scenario == CollisionCase::AlphaAccepted || overlap;
    const bool accept_second = scenario == CollisionCase::AlphaAccepted;
    const UINT sample_count = timed ? 40 : 1;
    const UINT threads = 64 * groups;
    require(groups == 1 || mixed, "batch Collision requires the active particle scenario");
    const char* name = terminal ? "terminal" : overlap ? "overlap" : accept_second ? "alpha-accepted" : mixed ? "mixed" : "empty";
    std::array<float, 18> triangle{
        -0.25f, -1, 4, 1.75f, -1, 4, -0.25f, 1, 4,
        3.75f, -1, 4, 5.75f, -1, 4, 3.75f, 1, 4};
    if (overlap) for (size_t i = 9; i < triangle.size(); i += 3) {
        triangle[i] -= 4;
        triangle[i + 2] = 2;
    }
    auto vertices = dx.upload(triangle.data(), sizeof(triangle));
    std::array<D3D12_RAYTRACING_GEOMETRY_DESC, 2> geom{};
    for (UINT i = 0; i < geom.size(); ++i) {
        geom[i].Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
        geom[i].Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
        geom[i].Triangles.VertexCount = 3;
        geom[i].Triangles.VertexBuffer = {vertices->GetGPUVirtualAddress() + i * 36, sizeof(Vec)};
    }
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS bottom{};
    bottom.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    bottom.NumDescs = static_cast<UINT>(geom.size());
    bottom.pGeometryDescs = geom.data();
    As blas{}, tlas{};
    if (!software) blas = dx.as(bottom);
    D3D12_RAYTRACING_INSTANCE_DESC inst{};
    std::memcpy(inst.Transform, identity.data(), sizeof(inst.Transform));
    inst.InstanceID = 11;
    inst.InstanceMask = 255;
    if (!software) inst.AccelerationStructure = blas.va();
    auto instances = dx.upload(&inst, sizeof(inst));
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS top{};
    top.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    top.NumDescs = 1;
    top.InstanceDescs = instances->GetGPUVirtualAddress();
    if (!software) tlas = dx.as(top);

    const std::array<UINT, 4> count{mixed ? threads : terminal ? 1u : 0u};
    auto count_srv = dx.upload(count.data(), sizeof(count));

    const std::vector<UINT> zero_data(16384);
    auto address_data = dx.upload(zero_data.data(), zero_data.size() * sizeof(UINT));
    std::array<UINT, 355> emission{};
    // The full ray admission probability leaves masks, intersection and
    // material alpha decisions to the shader. The terminal case leaves the
    // particle lifetime at zero and exercises the high-byte export.
    emission[900 / 4] = mixed ? 1 : terminal ? 16 : 0;
    emission[880 / 4] = bits(1.f);
    emission[888 / 4] = bits(1.f);
    emission[896 / 4] = bits(1.f);
    auto emitter = dx.upload(emission.data(), sizeof(emission));
    std::array<ComPtr<ID3D12Resource>, 2> textures;
    std::vector<UINT> particle(threads * 24);
    std::vector<Vec> previous(threads);
    for (UINT thread = 0; thread < threads; ++thread) {
        const UINT lane = thread % 64;
        const float x = lane == 31 || lane == 63 || (lane == 32 && overlap)
            ? 0.25f : lane == 32 ? 4.25f : 20.25f;
        previous[thread] = {x, 0, 0};
        particle[thread * 24] = bits(x);
        particle[thread * 24 + 2] = bits(8.f);
        particle[thread * 24 + 12] = mixed ? bits(1.f) : 0;
    }
    const auto previous_bytes = previous.size() * sizeof(Vec);
    const auto particle_bytes = particle.size() * sizeof(UINT);
    auto previous_data = dx.upload(previous.data(), previous_bytes);
    std::array<UINT, 16> instance_transform{};
    instance_transform[0] = instance_transform[5] = instance_transform[10] = bits(1.f);
    auto transform_data = dx.upload(instance_transform.data(), sizeof(instance_transform));
    std::array<UINT, 58> materials{};
    for (UINT i = 0; i < 2; ++i) {
        // A 116-byte geometry entry maps a single primitive to its index
        // stream, constant UVs and an alpha-cutout texture.
        materials[29*i + 3] = 57;
        materials[29*i + 4] = 56;
        materials[29*i + 13] = 58 + i;
        materials[29*i + 21] = bits(0.5f);
    }
    auto material_data = dx.upload(materials.data(), sizeof(materials));
    std::array<UINT, 32> indices{};
    // Primitive zero addresses three 16-bit indices at byte 28.
    indices[1] = 4;
    indices[3] = (1u << 7) | (2u << 14);
    indices[7] = 1u << 16;
    indices[8] = 2;
    auto index_data = dx.upload(indices.data(), sizeof(indices));
    std::array<UINT, 32> uvs{};
    uvs[3] = (32u << 7) | (8u << 3) | 2;
    auto uv_data = dx.upload(uvs.data(), sizeof(uvs));
    std::array<UINT, 64> white{};
    white[0] = white[1] = white[2] = white[3] = bits(1.f);
    auto white_data = dx.upload(white.data(), sizeof(white));
    D3D12_HEAP_PROPERTIES texture_heap{};
    texture_heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC tex{};
    tex.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    tex.Width = tex.Height = 1;
    tex.DepthOrArraySize = tex.MipLevels = 1;
    tex.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    tex.SampleDesc.Count = 1;
    for (auto& texture : textures) check(dx.device->CreateCommittedResource(&texture_heap, D3D12_HEAP_FLAG_NONE, &tex,
        D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&texture)));

    const UINT counter = 47 * groups;
    auto particle_seed = dx.upload(particle.data(), particle_bytes);
    auto counter_seed = dx.upload(&counter, sizeof(counter));
    auto particles = dx.uav(particle_bytes, D3D12_RESOURCE_STATE_COPY_DEST);
    auto counters = dx.uav(sizeof(counter), D3D12_RESOURCE_STATE_COPY_DEST);
    constexpr UINT guest_base = 0x02000000;
    constexpr UINT guest_slot = 60;
    constexpr UINT fault_words = 4096;
    constexpr UINT audit_words = 9;
    const UINT fault_bytes = software ? (fault_words + audit_words) * sizeof(UINT) : 0;
    ComPtr<ID3D12Resource> directory, scene, scene_seed, missing_view, faults;
    if (software) {
        require(guest_bvh.size() == 65536, "expected the Gen9 collision BVH page");
        std::vector<UINT> pages(2u << 21);
        pages[2 * (guest_base >> 16)] = 0x80000001;
        directory = dx.upload(pages.data(), pages.size() * sizeof(UINT));
        scene_seed = dx.upload(guest_bvh.data(), guest_bvh.size());
        scene = dx.uav(guest_bvh.size(), D3D12_RESOURCE_STATE_COPY_DEST);
        missing_view = dx.uav(65536, D3D12_RESOURCE_STATE_COPY_DEST);
        faults = dx.uav(fault_bytes, D3D12_RESOURCE_STATE_COPY_DEST);
    }
    auto readback = dx.buffer(particle_bytes + sizeof(counter) + fault_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

    D3D12_DESCRIPTOR_HEAP_DESC heap_desc{};
    heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    heap_desc.NumDescriptors = software ? guest_slot + 2 : 60;
    heap_desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ComPtr<ID3D12DescriptorHeap> heap;
    check(dx.device->CreateDescriptorHeap(&heap_desc, IID_PPV_ARGS(&heap)));
    const UINT step = dx.device->GetDescriptorHandleIncrementSize(heap_desc.Type);
    const auto at = [&](UINT index) {
        return D3D12_CPU_DESCRIPTOR_HANDLE{heap->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(index) * step};
    };
    D3D12_SHADER_RESOURCE_VIEW_DESC typed{};
    typed.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    typed.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    typed.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    typed.Buffer.NumElements = 1;
    dx.device->CreateShaderResourceView(count_srv.Get(), &typed, at(2));
    D3D12_SHADER_RESOURCE_VIEW_DESC raw_srv = typed;
    raw_srv.Format = DXGI_FORMAT_R32_TYPELESS;
    raw_srv.Buffer.NumElements = static_cast<UINT>(zero_data.size());
    raw_srv.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    for (const UINT slot : {5u, 50u, 55u}) {
        dx.device->CreateShaderResourceView(address_data.Get(), &raw_srv, at(slot));
    }
    const auto bind_raw = [&](UINT slot, ID3D12Resource* resource, size_t byte_count) {
        auto view = raw_srv;
        view.Buffer.NumElements = static_cast<UINT>(byte_count / 4);
        dx.device->CreateShaderResourceView(resource, &view, at(slot));
    };
    bind_raw(1, previous_data.Get(), previous_bytes);
    bind_raw(4, transform_data.Get(), sizeof(instance_transform));
    bind_raw(36, material_data.Get(), sizeof(materials));
    bind_raw(56, index_data.Get(), sizeof(indices));
    bind_raw(57, uv_data.Get(), sizeof(uvs));
    raw_srv.Buffer.NumElements = static_cast<UINT>(emission.size());
    dx.device->CreateShaderResourceView(emitter.Get(), &raw_srv, at(6));
    D3D12_SHADER_RESOURCE_VIEW_DESC texture_srv = typed;
    texture_srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    texture_srv.Texture2D = {0, 1, 0, 0};
    for (const UINT slot : {7u, 8u, 9u}) {
        dx.device->CreateShaderResourceView(textures[0].Get(), &texture_srv, at(slot));
    }
    dx.device->CreateShaderResourceView(textures[1].Get(), &texture_srv, at(58));
    dx.device->CreateShaderResourceView(textures[accept_second ? 1 : 0].Get(), &texture_srv, at(59));
    const D3D12_CONSTANT_BUFFER_VIEW_DESC cbv{address_data->GetGPUVirtualAddress(),
        static_cast<UINT>(zero_data.size() * sizeof(UINT))};
    dx.device->CreateConstantBufferView(&cbv, at(12));
    dx.device->CreateConstantBufferView(&cbv, at(13));
    ComPtr<ID3D12DescriptorHeap> samplers;
    heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
    heap_desc.NumDescriptors = 1;
    check(dx.device->CreateDescriptorHeap(&heap_desc, IID_PPV_ARGS(&samplers)));
    D3D12_SAMPLER_DESC sampler{};
    sampler.AddressU = sampler.AddressV = sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    sampler.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
    sampler.MaxAnisotropy = 1;
    sampler.MaxLOD = 12;
    dx.device->CreateSampler(&sampler, samplers->GetCPUDescriptorHandleForHeapStart());
    D3D12_UNORDERED_ACCESS_VIEW_DESC raw{};
    raw.Format = DXGI_FORMAT_R32_TYPELESS;
    raw.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    raw.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    raw.Buffer.NumElements = static_cast<UINT>(particle.size());
    dx.device->CreateUnorderedAccessView(particles.Get(), nullptr, &raw, at(10));
    raw.Buffer.NumElements = 1;
    dx.device->CreateUnorderedAccessView(counters.Get(), nullptr, &raw, at(11));
    if (software) {
        raw.Buffer.NumElements = static_cast<UINT>(guest_bvh.size() / sizeof(UINT));
        dx.device->CreateUnorderedAccessView(missing_view.Get(), nullptr, &raw, at(guest_slot));
        dx.device->CreateUnorderedAccessView(scene.Get(), nullptr, &raw, at(guest_slot + 1));
    }

    auto cmd = dx.commands();
    const auto transition_buffer = [&](ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition = {resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
        cmd.list->ResourceBarrier(1, &barrier);
    };
    if (software) {
        cmd.list->CopyBufferRegion(scene.Get(), 0, scene_seed.Get(), 0, guest_bvh.size());
        cmd.list->CopyBufferRegion(missing_view.Get(), 0, address_data.Get(), 0, guest_bvh.size());
        cmd.list->CopyBufferRegion(faults.Get(), 0, address_data.Get(), 0, fault_bytes);
        for (auto* resource : {scene.Get(), missing_view.Get(), faults.Get()})
            transition_buffer(resource, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    } else {
        Dx::build(cmd, blas, bottom);
        Dx::build(cmd, tlas, top);
    }
    for (UINT i = 0; i < textures.size(); ++i) {
        D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
        src.pResource = i == 0 ? address_data.Get() : white_data.Get();
        src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        src.PlacedFootprint = {0, {tex.Format, 1, 1, 1, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT}};
        dst.pResource = textures[i].Get();
        dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        cmd.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        D3D12_RESOURCE_BARRIER texture_barrier{};
        texture_barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        texture_barrier.Transition = {textures[i].Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
        cmd.list->ResourceBarrier(1, &texture_barrier);
    }
    ID3D12Resource* uavs[]{particles.Get(), counters.Get()};
    const auto transition = [&](D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
        std::array<D3D12_RESOURCE_BARRIER, 2> barriers{};
        for (UINT i = 0; i < barriers.size(); ++i) {
            barriers[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barriers[i].Transition = {uavs[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
        }
        cmd.list->ResourceBarrier(static_cast<UINT>(barriers.size()), barriers.data());
    };
    ComPtr<ID3D12QueryHeap> timestamps;
    ComPtr<ID3D12Resource> times;
    if (timed) {
        D3D12_QUERY_HEAP_DESC query{};
        query.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        query.Count = 2 * sample_count;
        check(dx.device->CreateQueryHeap(&query, IID_PPV_ARGS(&timestamps)));
        times = dx.buffer(query.Count * sizeof(UINT64), D3D12_HEAP_TYPE_READBACK,
                          D3D12_RESOURCE_STATE_COPY_DEST);
    }
    const auto dispatch = [&] {
        ID3D12DescriptorHeap* heaps[]{heap.Get(), samplers.Get()};
        cmd.list->SetDescriptorHeaps(2, heaps);
        cmd.list->SetComputeRootSignature(dx.root.Get());
        cmd.list->SetPipelineState(dx.pso.Get());
        std::array<UINT, 13> roots{};
        if (software) {
            roots[10] = guest_base + (overlap ? 4096 : 0);
            roots[12] = guest_slot;
            cmd.list->SetComputeRootUnorderedAccessView(3, faults->GetGPUVirtualAddress());
        }
        cmd.list->SetComputeRoot32BitConstants(0, software ? 13 : 12, roots.data(), 0);
        cmd.list->SetComputeRootShaderResourceView(1, software ? directory->GetGPUVirtualAddress() : tlas.va());
        cmd.list->SetComputeRootShaderResourceView(2, address_data->GetGPUVirtualAddress());
        cmd.list->Dispatch(groups, 1, 1);
    };
    for (UINT sample = 0; sample <= sample_count; ++sample) {
        if (sample) transition(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
        cmd.list->CopyBufferRegion(particles.Get(), 0, particle_seed.Get(), 0, particle_bytes);
        cmd.list->CopyBufferRegion(counters.Get(), 0, counter_seed.Get(), 0, sizeof(counter));
        transition(D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        if (timed && sample) cmd.list->EndQuery(timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * (sample - 1));
        dispatch();
        if (timed && sample) cmd.list->EndQuery(timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * sample - 1);
    }
    transition(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmd.list->CopyBufferRegion(readback.Get(), 0, particles.Get(), 0, particle_bytes);
    cmd.list->CopyBufferRegion(readback.Get(), particle_bytes, counters.Get(), 0, sizeof(counter));
    if (software) {
        transition_buffer(faults.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cmd.list->CopyBufferRegion(readback.Get(), particle_bytes + sizeof(counter), faults.Get(), 0, fault_bytes);
    }
    if (timed) cmd.list->ResolveQueryData(timestamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0,
                                         2 * sample_count, times.Get(), 0);
    dx.wait(dx.issue(dx.direct.Get(), cmd));
    void* bytes = nullptr;
    D3D12_RANGE read{0, particle_bytes + sizeof(counter) + fault_bytes};
    check(readback->Map(0, &read, &bytes));
    const auto* words = static_cast<const UINT*>(bytes);
    if (software) {
        const auto* fault = words + particle.size() + 1;
        const auto* audit = fault + fault_words;
        if (audit[0]) {
            std::fprintf(stderr, "%s: Gen9 audit kind=%u PC=%#x lane=%u address=%08x%08x copy=%u offset=%u\n",
                name, audit[0], audit[1], audit[2], audit[6], audit[5], audit[7], audit[8]);
            throw std::runtime_error("Gen9 address audit failed");
        }
        const auto missing = std::find_if(fault + 1, fault + fault_words, [](UINT page) { return page != 0; });
        if (missing != fault + fault_words) {
            std::fprintf(stderr, "%s: unmapped Gen9 page %#x\n", name, *missing);
            throw std::runtime_error("Collision directed a guest read to an unmapped page");
        }
    }
    auto expected = particle;
    if (terminal) expected[52 / 4] = 127u << 24;
    for (UINT thread = 0; thread < threads; ++thread) {
        const UINT lane = thread % 64;
        const bool committed = mixed && (lane == 31 || lane == 63 || (lane == 32 && (accept_second || overlap)));
        const UINT base = 24 * thread;
        if (committed) {
            expected[base + 12] = 0;
            expected[base + 19] = 14;
        }
        for (UINT word = 0; word < 24; ++word) {
            if (committed && word < 3) {
                // In this fixture the unpacked normal normalises (-1,-1,-1).
                // The ray travelled 4 to the leaf and the response backs
                // off by 0.01. Its normal projection shifts each component
                // of the current position by -(8 - (4 - 0.01)) / 3.
                const float want = value(particle[base + word]) - (8.f - (4.f - 0.01f)) / 3.f;
                const float got = value(words[base + word]);
                if (!(std::abs(got - want) <= 0.000002f)) {
                    std::fprintf(stderr, "%s thread %u position %u: expected %.9g, got %.9g\n", name, thread, word, want, got);
                    throw std::runtime_error("collision position mismatch");
                }
            } else if (words[base + word] != expected[base + word]) {
                std::fprintf(stderr, "%s thread %u dword %u: expected %08x, got %08x\n",
                             name, thread, word, expected[base + word], words[base + word]);
                throw std::runtime_error("collision particle mismatch");
            }
        }
    }
    const UINT actual = words[particle.size()];
    const UINT expected_counter = counter - groups * (mixed ? (accept_second || overlap ? 3 : 2) : 0);
    if (software) {
        auto output = shader_path;
        auto suffix = std::string(name);
        if (groups > 1) suffix += "-" + std::to_string(groups);
        output.replace_extension(suffix + ".uav");
        std::ofstream capture(output, std::ios::binary);
        require(bool(capture.write(static_cast<const char*>(bytes), particle_bytes + sizeof(counter))),
                "could not save Collision UAV readback");
    }
    readback->Unmap(0, nullptr);
    require(actual == expected_counter, "collision counter mismatch");
    std::printf("{\"collision\":\"%s\",\"lanes\":%u,\"groups\":%u,\"u32\":%u}\n", name, threads, groups, actual);
    if (timed) {
        UINT64 frequency = 0;
        check(dx.direct->GetTimestampFrequency(&frequency));
        require(frequency != 0, "timestamp frequency is zero");
        D3D12_RANGE range{0, sample_count * 2 * sizeof(UINT64)};
        check(times->Map(0, &range, &bytes));
        const auto* ticks = static_cast<const UINT64*>(bytes);
        std::printf("{\"collision\":\"%s\",\"groups\":%u,\"gpuNs\":[", name, groups);
        for (UINT i = 0; i < sample_count; ++i) {
            require(ticks[2*i+1] >= ticks[2*i], "non-monotonic timestamps");
            std::printf("%s%.2f", i ? "," : "", 1e9 * double(ticks[2*i+1] - ticks[2*i]) / double(frequency));
        }
        std::puts("]}");
        times->Unmap(0, nullptr);
    }
}

int wmain(int argc, wchar_t** argv) {
    if (argc != 4 && argc != 5 && argc != 6) {
        std::fputs("usage: dxr-probe collision-wave64 archived.dxil adapter-substring [--debug|--timed|--saturated[=groups]|--profile=groups]\n", stderr);
        std::fputs("usage: dxr-probe collision-software64|collision-software32 shader.dxil adapter-substring --debug|--timed|--saturated[=groups]|--profile=groups collision.bvh\n", stderr);
        std::fputs("usage: dxr-probe tile-mapping|tile-mapping-resident - adapter-substring [--debug]\n", stderr);
        std::fputs("usage: dxr-probe committed-scaled CommittedGeometry.dxil adapter-substring [--debug]\n", stderr);
        std::fputs("usage: dxr-probe gen9-leaf|gen9-leaf-bounds Gen9Leaf.dxil adapter-substring [--debug|--timed]\n", stderr);
        std::fputs("usage: dxr-probe gen9-leaf-commit Gen9LeafCommit-O3.dxil adapter-substring [--debug]\n", stderr);
        std::fputs("usage: dxr-probe committed-distance1|committed-distance64 shader.dxil adapter-substring [--debug]\n", stderr);
        std::fputs("usage: dxr-probe triangle|triangle-observe|candidate-sequence|candidate-equal-t|candidate-overlap|committed-getters|committed-geometry|committed-repro|depth-bits|depth-bits-d32|callback-rounds32|callback-rounds64|origin|lifetime|as-stress|predicate|predicate-matrix|predicate-gpu|predicate-texture|wave32|wave64|frontier32|frontier64|cfg32|cfg64|lifted32|lifted64|lifted-candidates32|lifted-candidates64|recognised32|recognised64|observed32|observed64|nested-callback32|nested-callback64|nested-query32|nested-query64|nested-query-multi32|nested-query-multi64|nested-waterfall32|nested-waterfall64 shader.dxil adapter-substring [--debug|--warmup]\n", stderr);
        return 2;
    }
    try {
        const std::wstring mode = argv[1];
        const bool rounds = mode == L"callback-rounds32" || mode == L"callback-rounds64";
        const bool frontier = mode == L"frontier32" || mode == L"frontier64";
        const bool cfg = mode == L"cfg32" || mode == L"cfg64";
        const bool lifted_candidates = mode == L"lifted-candidates32" || mode == L"lifted-candidates64";
        const bool recognised = mode == L"recognised32" || mode == L"recognised64";
        const bool waterfall = mode == L"nested-waterfall32" || mode == L"nested-waterfall64";
        const bool nested_multi = mode == L"nested-query-multi32" || mode == L"nested-query-multi64" || waterfall;
        const bool observed = mode == L"observed32" || mode == L"observed64" || nested_multi;
        const bool nested = mode == L"nested-callback32" || mode == L"nested-callback64";
        const bool nested_query = mode == L"nested-query32" || mode == L"nested-query64" || nested_multi;
        const bool lifted = mode == L"lifted32" || mode == L"lifted64" || lifted_candidates || recognised || observed || nested || nested_query;
        const UINT width = mode == L"wave32" || mode == L"frontier32" || mode == L"cfg32" || mode == L"lifted32" ||
            mode == L"lifted-candidates32" || mode == L"recognised32" || mode == L"observed32" || mode == L"nested-callback32" || mode == L"nested-query32" || mode == L"nested-query-multi32" || mode == L"nested-waterfall32" || mode == L"callback-rounds32" ? 32 :
            mode == L"wave64" || mode == L"frontier64" || mode == L"cfg64" || mode == L"lifted64" ||
            mode == L"lifted-candidates64" || mode == L"recognised64" || mode == L"observed64" || mode == L"nested-callback64" || mode == L"nested-query64" || mode == L"nested-query-multi64" || mode == L"nested-waterfall64" || mode == L"callback-rounds64" ? 64 : 0;
        const bool depth_copy = mode == L"depth-bits" || mode == L"depth-bits-d32";
        const bool explicit_residency = mode == L"tile-mapping-resident";
        const bool tiled = mode == L"tile-mapping" || explicit_residency;
        const bool committed_minimal = mode == L"committed-repro";
        const bool committed_matrix = mode == L"committed-geometry";
        const bool committed_direction = mode == L"committed-scaled";
        const UINT distance_threads = mode == L"committed-distance1" ? 1 : mode == L"committed-distance64" ? 64 : 0;
        const bool observe = mode == L"triangle-observe";
        const bool triangles = observe || mode == L"triangle";
        const bool leaf_commit = mode == L"gen9-leaf-commit";
        const bool leaf_bounds = mode == L"gen9-leaf-bounds" || leaf_commit;
        const bool compare_leaf = mode == L"gen9-leaf" || leaf_bounds;
        const bool collision_software = mode == L"collision-software64" || mode == L"collision-software32";
        const bool collision = mode == L"collision-wave64" || collision_software;
        require(collision_software == (argc == 6), "software Collision needs an authored Gen9 BVH page");
        const bool matrix = mode == L"predicate-matrix";
        const bool gpu_predicate = mode == L"predicate-gpu";
        const bool texture_predicate = mode == L"predicate-texture";
        const bool predicate = matrix || gpu_predicate || texture_predicate || mode == L"predicate";
        const std::wstring option = argc >= 5 ? argv[4] : L"";
        const bool debug = option == L"--debug";
        const bool warmup = option == L"--warmup";
        const bool profile = option.starts_with(L"--profile=");
        const bool saturated = profile || option == L"--saturated" || option.starts_with(L"--saturated=");
        const bool timed = option == L"--timed";
        require((collision && saturated) || option.empty() || debug || (warmup && lifted) || (timed && (compare_leaf || collision)), "invalid option");
        require(width || triangles || compare_leaf || collision || predicate || depth_copy || tiled || mode == L"origin" || mode == L"candidate-sequence" || mode == L"candidate-equal-t" || mode == L"candidate-overlap" || mode == L"committed-getters" || committed_matrix || committed_minimal || committed_direction || distance_threads ||
                mode == L"lifetime" ||
                mode == L"as-stress", "invalid probe");
        if (debug) {
            ComPtr<ID3D12Debug> layer;
            check(D3D12GetDebugInterface(IID_PPV_ARGS(&layer)));
            layer->EnableDebugLayer();
            if (collision) {
                ComPtr<ID3D12Debug1> validation;
                check(layer.As(&validation));
                validation->SetEnableGPUBasedValidation(TRUE);
            }
        }
        Dx dx;
        if (!dx.open(argv[3], !predicate && !depth_copy && !tiled && !collision_software)) {
            std::puts("{\"status\":\"UNSUPPORTED\"}");
            return 3;
        }
        const UINT required_wave = collision ? (mode == L"collision-software32" ? 32 : 64) : width;
        if (required_wave && (dx.sm.HighestShaderModel < D3D_SHADER_MODEL_6_6 || !dx.waves.WaveOps ||
                             required_wave < dx.waves.WaveLaneCountMin || required_wave > dx.waves.WaveLaneCountMax)) {
            std::puts("{\"status\":\"UNSUPPORTED\"}");
            return 3;
        }
        if (tiled) {
            D3D12_FEATURE_DATA_D3D12_OPTIONS options{};
            check(dx.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof(options)));
            if (options.TiledResourcesTier < D3D12_TILED_RESOURCES_TIER_2) {
                std::puts("{\"status\":\"UNSUPPORTED\"}");
                return 3;
            }
        } else if (collision) {
            collision_pipeline(dx, argv[2], collision_software);
        } else {
            dx.pipeline(argv[2], lifted);
        }
        if (collision) {
            std::vector<char> guest_bvh;
            if (collision_software) {
                std::ifstream file(std::filesystem::path{argv[5]}, std::ios::binary);
                guest_bvh.assign(std::istreambuf_iterator<char>(file), {});
                require(!guest_bvh.empty(), "missing Gen9 Collision BVH");
            }
            if (saturated) {
                bool measured = false;
                for (const UINT groups : {32u, 128u, 512u, 2048u}) {
                    if (option == L"--saturated" || option == L"--saturated=" + std::to_wstring(groups)
                        || option == L"--profile=" + std::to_wstring(groups)) {
                        const UINT submissions = profile ? 4 : 1;
                        for (UINT submit = 0; submit < submissions; ++submit)
                            collision_dispatch(dx, CollisionCase::Mixed, true, guest_bvh, argv[2], groups);
                        if (profile) {
                            // Keep the device alive while the profiler collects
                            // the trace. The delay is outside the GPU queries.
                            Sleep(2000);
                        }
                        measured = true;
                    }
                }
                require(measured, "unsupported Collision saturation group count");
            } else {
                for (const auto scenario : {CollisionCase::Empty, CollisionCase::Terminal,
                                            CollisionCase::Mixed, CollisionCase::AlphaAccepted,
                                            CollisionCase::Overlap}) {
                    collision_dispatch(dx, scenario, timed, guest_bvh, argv[2]);
                }
            }
        }
        bool pass = collision ? true : tiled ? tile_mappings(dx, explicit_residency) : depth_copy ? depth_bits(dx, mode == L"depth-bits") : lifted ? lifted_query(dx, lifted_candidates, recognised, observed, nested, nested_query, waterfall, warmup) : rounds ? callback_rounds(dx) : width ? wave(dx, width, frontier, cfg) :
            mode == L"candidate-sequence" ? candidate_sequence(dx) :
            mode == L"candidate-equal-t" ? candidate_equal_t(dx) :
            mode == L"candidate-overlap" ? candidate_overlap(dx) :
            mode == L"committed-getters" ? committed_getters(dx) :
            distance_threads ? committed_distance(dx, distance_threads) :
            committed_direction ? committed_scaled(dx) :
            committed_matrix || committed_minimal ? committed_geometry(dx, committed_minimal) :
            compare_leaf ? gen9_leaf(dx, argv[2], timed, leaf_bounds, leaf_commit) :
            triangles ? triangle(dx, observe) : mode == L"origin" ? origin(dx) :
            matrix ? predicate_matrix(dx) : gpu_predicate ? predicate_gpu(dx) :
            texture_predicate ? predicate_texture(dx) :
            predicate ? predication(dx) : mode == L"as-stress" ? as_stress(dx) : lifetime(dx);
        if (debug) {
            ComPtr<ID3D12InfoQueue> info;
            check(dx.device.As(&info));
            for (UINT64 i = 0; i < info->GetNumStoredMessages(); ++i) {
                SIZE_T size = 0;
                check(info->GetMessage(i, nullptr, &size));
                std::vector<std::byte> bytes(size);
                auto* message = reinterpret_cast<D3D12_MESSAGE*>(bytes.data());
                check(info->GetMessage(i, message, &size));
                if (message->Severity <= D3D12_MESSAGE_SEVERITY_WARNING)
                    std::fprintf(stderr, "D3D12 %u: %s\n", message->ID, message->pDescription);
                pass &= message->Severity > D3D12_MESSAGE_SEVERITY_ERROR;
            }
        }
        std::printf("{\"status\":\"%s\"}\n", pass ? "PASS" : "FAIL");
        return pass ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 2;
    }
}
