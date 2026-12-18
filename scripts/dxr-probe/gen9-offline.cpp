// Exercise the installed Gen9 desktop builder and XG round trips.
// Derived from Sergey Minav's AMD harness in f0ea3cdc.
#define NOMINMAX
#include <windows.h>
#include <d3d12_xs.h>
#include <xg_xs.h>
#include <cstdio>
#include <fstream>
#include <filesystem>
#include <malloc.h>

#define CHECK(expr) do { const auto h = (expr); std::printf("%s: %08lx\n", #expr, static_cast<unsigned long>(h)); std::fflush(stdout); if (FAILED(h)) return __LINE__; } while (false)

int wmain(int argc, wchar_t** argv) {
    if (argc != 3) return 2;
    HMODULE library = LoadLibraryExW(argv[1], nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!library) return 3;
    auto create = reinterpret_cast<decltype(&D3D12CreateDevice)>(GetProcAddress(library, "D3D12CreateDevice"));
    if (!create) return 4;
    ID3D12Device* device = nullptr;
    CHECK(create(nullptr, D3D_FEATURE_LEVEL_12_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&device)));
    ID3D12Device5* rt = nullptr;
    CHECK(device->QueryInterface(__uuidof(ID3D12Device5), reinterpret_cast<void**>(&rt)));
    ID3D12CommandAllocator* allocator = nullptr;
    CHECK(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, __uuidof(ID3D12CommandAllocator), reinterpret_cast<void**>(&allocator)));
    ID3D12GraphicsCommandList4* list = nullptr;
    CHECK(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator, nullptr, __uuidof(ID3D12GraphicsCommandList4), reinterpret_cast<void**>(&list)));
    alignas(256) float vertices[9] = {-0.25f, -1, 4, 1.75f, -1, 4, -0.25f, 1, 4};
    D3D12_RAYTRACING_GEOMETRY_DESC geom{};
    geom.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
    geom.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
    geom.Triangles.VertexCount = 3;
    geom.Triangles.VertexBuffer = {reinterpret_cast<uint64_t>(vertices), 12};
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build{};
    build.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    build.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    build.Inputs.NumDescs = 1;
    build.Inputs.pGeometryDescs = &geom;
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO sizes{};
    rt->GetRaytracingAccelerationStructurePrebuildInfo(&build.Inputs, &sizes);
    std::printf("prebuild result=%llu scratch=%llu\n", sizes.ResultDataMaxSizeInBytes, sizes.ScratchDataSizeInBytes);
    std::fflush(stdout);
    if (sizes.ResultDataMaxSizeInBytes == 0 || sizes.ResultDataMaxSizeInBytes > 65536 || sizes.ScratchDataSizeInBytes > 65536) return 8;
    auto* dest = _aligned_malloc(sizes.ResultDataMaxSizeInBytes, 256);
    auto* scratch = _aligned_malloc(sizes.ScratchDataSizeInBytes ? sizes.ScratchDataSizeInBytes : 256, 256);
    if (!dest || !scratch) return 9;
    ZeroMemory(dest, sizes.ResultDataMaxSizeInBytes);
    build.DestAccelerationStructureData = reinterpret_cast<uint64_t>(dest);
    build.ScratchAccelerationStructureData = reinterpret_cast<uint64_t>(scratch);
    list->BuildRaytracingAccelerationStructure(&build, 0, nullptr);
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION_DESC info{};
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC query{};
    query.InfoType = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION;
    query.DestBuffer = reinterpret_cast<uint64_t>(&info);
    list->EmitRaytracingAccelerationStructurePostbuildInfo(&query, 1, &build.DestAccelerationStructureData);
    std::printf("serialized size=%llu pointers=%llu\n", info.SerializedSizeInBytes, info.NumBottomLevelAccelerationStructurePointers);
    if (!info.SerializedSizeInBytes || info.SerializedSizeInBytes > 65536) return 11;
    auto* serialized = _aligned_malloc(info.SerializedSizeInBytes, 256);
    if (!serialized) return 12;
    ZeroMemory(serialized, info.SerializedSizeInBytes);
    list->CopyRaytracingAccelerationStructure(reinterpret_cast<uint64_t>(serialized), build.DestAccelerationStructureData,
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_SERIALIZE);

    const auto* serialized_header = static_cast<const D3D12_SERIALIZED_RAYTRACING_ACCELERATION_STRUCTURE_HEADER*>(serialized);
    if (info.SerializedSizeInBytes < sizeof(*serialized_header) ||
        serialized_header->SerializedSizeInBytesIncludingHeader != info.SerializedSizeInBytes) return 11;
    const auto path = std::filesystem::path(argv[2]).parent_path();
    const auto xg_path = std::filesystem::path(argv[1]).parent_path() / "XG_XS.dll";
    HMODULE xg_lib = LoadLibraryExW(xg_path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!xg_lib) return 13;
    const auto create_xg = reinterpret_cast<decltype(&XGCreateBVHComputer)>(GetProcAddress(xg_lib, "XGCreateBVHComputer"));
    if (!create_xg) return 14;
    XGBVHComputer* xg = nullptr;
    CHECK(create_xg(&xg));
    uint64_t address = 0;
    const auto deserialize = xg->DeserializeBVH(serialized_header, address);
    std::printf("DeserializeBVH=%08lx\n", static_cast<unsigned long>(deserialize));
    if (deserialize != S_OK || !address) return 15;
    const auto equal = xg->ValidateDecompressedBVH(dest, reinterpret_cast<const void*>(address));
    std::printf("validation=%08lx\n", static_cast<unsigned long>(equal));
    if (equal != S_OK) return 15;
    auto* compressed = _aligned_malloc(65536, 256);
    auto* rehydrated = _aligned_malloc(65536, 256);
    if (!compressed || !rehydrated) return 16;
    ZeroMemory(compressed, 65536);
    ZeroMemory(rehydrated, 65536);
    list->CopyRaytracingAccelerationStructure(reinterpret_cast<uint64_t>(compressed), build.DestAccelerationStructureData,
        D3D12XBOX_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_SERIALIZE_AND_COMPRESS);
    CHECK(list->Close());
    const auto* compressed_header = static_cast<const D3D12_SERIALIZED_RAYTRACING_ACCELERATION_STRUCTURE_HEADER*>(compressed);
    const auto compressed_size = compressed_header->SerializedSizeInBytesIncludingHeader;
    std::printf("compressed size=%llu\n", compressed_size);
    if (compressed_size <= sizeof(*compressed_header) || compressed_size > 65536) return 17;
    address = reinterpret_cast<uint64_t>(compressed_header + 1);
    auto decompress = build;
    decompress.SourceAccelerationStructureData = address;
    decompress.DestAccelerationStructureData = reinterpret_cast<uint64_t>(rehydrated);
    const auto decompressed = xg->DecompressBVH(decompress);
    std::printf("DecompressBVH=%08lx\n", static_cast<unsigned long>(decompressed));
    if (decompressed != S_OK) return 18;
    const auto compressed_equal = xg->ValidateDecompressedBVH(dest, rehydrated);
    std::printf("decompressed validation=%08lx\n", static_cast<unsigned long>(compressed_equal));
    if (compressed_equal != S_OK) return 18;
    std::printf("built first dword=%08x\n", *static_cast<uint32_t*>(dest));
    const auto write_output = [](const std::filesystem::path& output, const void* data, std::streamsize size) {
        std::ofstream file(output, std::ios::binary);
        file.write(static_cast<const char*>(data), size);
        file.close();
        return bool(file);
    };
    const bool success = *static_cast<const uint32_t*>(dest) != 0 &&
        write_output(argv[2], dest, sizes.ResultDataMaxSizeInBytes) &&
        write_output(path / "offline-blas.serialized", serialized, info.SerializedSizeInBytes) &&
        write_output(path / "offline-blas.compressed", compressed, compressed_size);
    xg->Release();
    FreeLibrary(xg_lib);
    list->Release();
    allocator->Release();
    rt->Release();
    device->Release();
    FreeLibrary(library);
    for (void* allocation : {dest, scratch, serialized, compressed, rehydrated}) _aligned_free(allocation);
    return success ? 0 : 10;
}
