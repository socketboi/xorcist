// Author synthetic structures using the local GDKX CPU header's types.
// The header and generated fixtures must remain outside the repository.
#define NOMINMAX
#include <windows.h>
#include <d3d12_xs.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <intrin.h>
#include <new>
#include <string>
#include <string_view>
#include <vector>

struct OracleFloat3 { float x, y, z; };
struct RayDesc { OracleFloat3 Origin; float TMin; OracleFloat3 Direction; float TMax; };

namespace gen9 {
enum COMMITTED_STATUS { COMMITTED_NOTHING, COMMITTED_TRIANGLE_HIT, COMMITTED_PROCEDURAL_PRIMITIVE_HIT };
enum CANDIDATE_TYPE { CANDIDATE_NON_OPAQUE_TRIANGLE, CANDIDATE_PROCEDURAL_PRIMITIVE };
bool XDXR_PC_AcceptInstance(bool included, uint64_t, uint32_t) { return included; }
#include <XDXRStandaloneTraverseShortStackCPU.hlsli>
}

enum class Rays { ordinary, edge, bounds, origin };

static bool record_scene(const std::filesystem::path& out, const char* name, const std::byte* bytes,
                         size_t size, Rays rays = Rays::ordinary) {
    using namespace gen9;
    std::array<std::array<uint32_t, 16>, 64> rows{};
    unsigned hits = 0;
    for (unsigned lane = 0; lane < rows.size(); ++lane) {
        RayDesc ray{{(float(lane) + (rays == Rays::edge ? 0.f : 0.5f)) / 32.0f, 0, 0},
            (lane & 7) == 1 ? 2.0f : (lane & 1) != 0 ? 0.5f : 0.0f,
            {0, 0, 1}, (lane & 7) == 2 ? 4.0f : 8.0f};
        if (rays == Rays::bounds) {
            // Same boundary rays as gen9-leaf-bounds in probe.cpp.
            constexpr uint32_t exact = 0x40800000;
            const unsigned group = lane & 7;
            if (group == 3) ray.TMin = std::bit_cast<float>(exact);
            if (group == 4) ray.TMin = std::bit_cast<float>(exact - 1);
            if (group == 5) ray.TMin = std::bit_cast<float>(exact + 1);
            if (group == 6) ray.TMax = std::bit_cast<float>(exact + 1);
            if (group == 7) ray.TMax = std::bit_cast<float>(exact - 1);
        }
        if (rays == Rays::origin) {
            constexpr uint32_t plane = 0x40800000;
            const unsigned sample = lane & 7;
            if (sample < 6) {
                const unsigned side = sample % 3;
                ray.Origin.z = std::bit_cast<float>(side == 1 ? plane - 1 : side == 2 ? plane + 1 : plane);
                ray.Direction.z = sample < 3 ? 1.f : -1.f;
                ray.TMin = 0;
            } else {
                ray.TMin = std::bit_cast<float>(sample == 6 ? plane : plane - 1);
            }
            ray.TMax = 8;
        }
        auto& row = rows[lane];
        row.fill(UINT32_MAX);
        row[0] = 0;
        XboxRayQuery<> query{};
        query.TraceRayInline(reinterpret_cast<uint64_t>(bytes), 0, 255, ray);
        while (query.Proceed()) {
            if (query.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE || row[0] >= 2) return false;
            const auto candidate = query.CandidatePrimitiveIndex();
            row[4 + row[0]] = candidate;
            row[6 + row[0]] = std::bit_cast<uint32_t>(query.CandidateTriangleRayT());
            if (row[0]++ == 0) {
                const auto bary = query.CandidateTriangleBarycentrics();
                row[8] = std::bit_cast<uint32_t>(bary.x);
                row[9] = std::bit_cast<uint32_t>(bary.y);
                row[10] = query.CandidateInstanceID();
                row[11] = std::bit_cast<uint32_t>(query.CandidateObjectRayOrigin().x);
            }
            if (candidate != 37) query.CommitNonOpaqueTriangleHit();
        }
        row[1] = query.CommittedStatus();
        if (row[1] == COMMITTED_TRIANGLE_HIT) {
            const auto bary = query.CommittedTriangleBarycentrics();
            row[2] = std::bit_cast<uint32_t>(bary.x);
            row[3] = std::bit_cast<uint32_t>(bary.y);
            row[12] = std::bit_cast<uint32_t>(query.CommittedRayT());
            row[13] = query.CommittedPrimitiveIndex();
            row[14] = query.CommittedInstanceID();
            row[15] = std::bit_cast<uint32_t>(query.CommittedObjectRayOrigin().x);
            ++hits;
        }
    }
    if (hits == 0 || hits == rows.size()) return false;
    std::ofstream scene(out / (std::string(name) + ".bvh"), std::ios::binary);
    std::ofstream oracle(out / (std::string(name) + ".oracle"), std::ios::binary);
    scene.write(reinterpret_cast<const char*>(bytes), size);
    oracle.write(reinterpret_cast<const char*>(rows.data()), sizeof(rows));
    return bool(scene) && bool(oracle);
}

int wmain(int argc, wchar_t** argv) {
    using namespace gen9;
    const bool collision_only = argc == 3 && std::wstring_view(argv[2]) == L"--collision";
    if (argc != 2 && !collision_only) return 2;
    const std::filesystem::path out(argv[1]);
    constexpr uint64_t guest = 0x02000000;
    constexpr size_t page = 65536;
    auto* bytes = static_cast<std::byte*>(VirtualAlloc(reinterpret_cast<void*>(guest), page,
        MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (!bytes) return 3;

    auto& tlas = *new (bytes) XboxBvh4Header{};
    auto& instance = *new (bytes + 64) XboxBvh4Instance{};
    auto& blas = *new (bytes + 512) XboxBvh4Header{};
    auto& leaf = *new (bytes + 576) XboxBvh4Leaf{};
    const uint64_t blas_base = guest + 512;
    tlas.flags = XDXR_CURRENT_VERSION;
    tlas.totalSizeIn64BNodes = 3;
    tlas.numElements = 1;
    tlas.offsetToNodes = tlas.offsetToElements = 64;
    tlas.rootNodePtr = XdxrVAToNodePointer(guest, guest + 64) | XDXR_NODE_TYPE_INSTANCE;
    tlas.compressionParams = XDXR_UNSCALED_PACKED_EXPONENTS;
    blas.flags = XDXR_CURRENT_VERSION | XboxBvh4Header_Flags_BottomLevel;
    blas.totalSizeIn64BNodes = 2;
    blas.numElements = 1;
    blas.offsetToNodes = blas.offsetToElements = 64;
    blas.rootNodePtr = XdxrVAToNodePointer(blas_base, guest + 576) | XDXR_NODE_TYPE_TRI0;
    blas.compressionParams = XDXR_UNSCALED_PACKED_EXPONENTS;

    instance.InstanceIDAndMask = (255u << InstanceIDAndMask_Shift_Mask) | 11u;
    instance.InternalFlags_RootNodePtr = XDXR_INSTANCE_INTERNAL_FLAGS_TRANSFORM_HAS_IDENTITY_ROTATION | blas.rootNodePtr;
    instance.AccelerationStructure256BAligned = static_cast<uint32_t>(blas_base >> 8);
    instance.CompressionParams = XDXR_UNSCALED_PACKED_EXPONENTS;
    instance.Transform[0] = float4(1, 0, 0, 0);
    instance.Transform[1] = float4(0, 1, 0, 0);
    instance.Transform[2] = float4(0, 0, 1, 0);
    instance.WorldToObject[0] = float4(0, 0, 0, 1);
    instance.WorldToObject[1] = float4(0, 0, 0, 1);
    instance.WorldToObject[2] = float4(0, 0, 0, 1);
    leaf.vertices[0] = float3(-0.25f, -1, 4);
    leaf.vertices[1] = float3(1.75f, -1, 4);
    leaf.vertices[2] = float3(-0.25f, 1, 4);
    leaf.baryRemap = 1u | (2u << 2);
    leaf.BasePrimitiveIndex = 38;

    if (collision_only) {
        // Both nonopaque triangles have primitive 0. Match the geometry
        // and instance IDs bound by the native DXR fixture.
        auto& left = *new (bytes + 704) XboxBvh4Leaf(leaf);
        auto& right = *new (bytes + 768) XboxBvh4Leaf(leaf);
        left.BasePrimitiveIndex = right.BasePrimitiveIndex = 0;
        right.GeometryIndexAndFlags = 1u << GeometryIndexAndFlags_Shift_GeometryIndex;
        for (unsigned vertex = 0; vertex < 3; ++vertex) right.vertices[vertex].x += 4;
        auto& box = *new (bytes + 576) XboxBvh4Node32{};
        box.children[0] = XdxrVAToNodePointer(blas_base, guest + 704) | XDXR_NODE_TYPE_TRI0;
        box.children[1] = XdxrVAToNodePointer(blas_base, guest + 768) | XDXR_NODE_TYPE_TRI0;
        box.children[2] = box.children[3] = XdxrInvalidNodePtr;
        box.bounds[0] = {float3(-0.25f, -1, 4), float3(1.75f, 1, 4)};
        box.bounds[1] = {float3(3.75f, -1, 4), float3(5.75f, 1, 4)};
        blas.rootNodePtr = XdxrVAToNodePointer(blas_base, guest + 576) | XDXR_NODE_TYPE_BOX32;
        instance.InternalFlags_RootNodePtr = XDXR_INSTANCE_INTERNAL_FLAGS_TRANSFORM_HAS_IDENTITY_ROTATION | blas.rootNodePtr;
        // The parent table offset addresses the first element's entry.
        // Entries for internal nodes are indexed backwards from it.
        tlas.totalSizeIn64BNodes = 5;
        tlas.offsetToParents = 256;
        const uint32_t tlas_parent = XdxrInvalidNodePtr;
        std::memcpy(bytes + tlas.offsetToParents, &tlas_parent, sizeof(tlas_parent));
        blas.totalSizeIn64BNodes = 7;
        blas.offsetToElements = 192;
        blas.numElements = 2;
        blas.offsetToParents = 384;
        const std::array<uint32_t, 4> parents{XdxrInvalidNodePtr, XdxrInvalidNodePtr, blas.rootNodePtr, blas.rootNodePtr};
        std::memcpy(bytes + 512 + blas.offsetToParents - 2 * sizeof(uint32_t), parents.data(), sizeof(parents));

        for (unsigned geometry = 0; geometry < 3; ++geometry) {
            const float x = geometry == 2 ? 20.25f : 0.25f + 4.f * float(geometry);
            const RayDesc ray{{x, 0, 0}, 0, {0, 0, 1}, 8};
            XboxRayQuery<> query{};
            query.TraceRayInline(guest, 0, 0x40, ray);
            if (query.Proceed() != (geometry < 2)) return 12;
            if (geometry < 2 && (query.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE
                || query.CandidateGeometryIndex() != geometry || query.CandidatePrimitiveIndex() != 0
                || query.CandidateInstanceID() != 11 || query.CandidateTriangleRayT() != 4
                || query.Proceed())) return 12;
        }
        // A second TLAS shares the page. It presents the rejected geometry
        // at T=2 and the accepted geometry at T=4 on the same ray.
        constexpr unsigned overlap = 4096;
        std::memcpy(bytes + overlap, bytes, 1024);
        auto& overlap_instance = *reinterpret_cast<XboxBvh4Instance*>(bytes + overlap + 64);
        overlap_instance.AccelerationStructure256BAligned += overlap >> 8;
        auto& overlap_right = *reinterpret_cast<XboxBvh4Leaf*>(bytes + overlap + 768);
        for (unsigned vertex = 0; vertex < 3; ++vertex) {
            overlap_right.vertices[vertex].x -= 4;
            overlap_right.vertices[vertex].z = 2;
        }
        auto& overlap_box = *reinterpret_cast<XboxBvh4Node32*>(bytes + overlap + 576);
        overlap_box.bounds[1] = {float3(-0.25f, -1, 2), float3(1.75f, 1, 2)};
        const RayDesc ray{{0.25f, 0, 0}, 0, {0, 0, 1}, 8};
        XboxRayQuery<> query{};
        query.TraceRayInline(guest + overlap, 0, 0x40, ray);
        if (!query.Proceed() || query.CandidateGeometryIndex() != 1 || query.CandidateTriangleRayT() != 2
            || !query.Proceed() || query.CandidateGeometryIndex() != 0 || query.CandidateTriangleRayT() != 4) return 14;
        query.CommitNonOpaqueTriangleHit();
        if (query.Proceed() || query.CommittedStatus() != COMMITTED_TRIANGLE_HIT || query.CommittedRayT() != 4) return 14;
        std::ofstream collision(out / "collision.bvh", std::ios::binary);
        const bool saved = bool(collision.write(reinterpret_cast<const char*>(bytes), page));
        VirtualFree(bytes, 0, MEM_RELEASE);
        return saved ? 0 : 13;
    }

    if (!record_scene(out, "leaf", bytes, page)
        || !record_scene(out, "edge", bytes, page, Rays::edge)
        || !record_scene(out, "leaf-bounds", bytes, page, Rays::bounds)
        || !record_scene(out, "origin", bytes, page, Rays::origin)) return 4;
    const auto original_path = out / "offline-blas.raw";
    const auto original_size = std::filesystem::file_size(original_path);
    if (original_size < sizeof(blas) || original_size > page - 512) return 5;
    std::ifstream original(original_path, std::ios::binary);
    std::vector<char> generated(static_cast<size_t>(original_size));
    if (!original.read(generated.data(), generated.size())) return 5;
    const auto authored_header = blas;
    const auto authored_leaf = leaf;
    std::memcpy(bytes + 512, generated.data(), generated.size());
    instance.InternalFlags_RootNodePtr = XDXR_INSTANCE_INTERNAL_FLAGS_TRANSFORM_HAS_IDENTITY_ROTATION | blas.rootNodePtr;
    if (!record_scene(out, "offline", bytes, page)) return 6;
    blas = authored_header;
    leaf = authored_leaf;

    auto& other = *new (bytes + 192) XboxBvh4Instance(instance);
    other.InstanceIDAndMask = (255u << InstanceIDAndMask_Shift_Mask) | 12u;
    other.Transform[0].w = 1.5f;
    other.WorldToObject[0].x = -1.5f;
    instance.InternalFlags_RootNodePtr = XDXR_INSTANCE_INTERNAL_FLAGS_TRANSFORM_HAS_IDENTITY_ROTATION | blas.rootNodePtr;
    other.InternalFlags_RootNodePtr = instance.InternalFlags_RootNodePtr;
    auto& box = *new (bytes + 320) XboxBvh4Node32{};
    box.children[0] = XdxrVAToNodePointer(guest, guest + 64) | XDXR_NODE_TYPE_INSTANCE;
    box.children[1] = XdxrVAToNodePointer(guest, guest + 192) | XDXR_NODE_TYPE_INSTANCE;
    box.children[2] = box.children[3] = XdxrInvalidNodePtr;
    box.bounds[0] = {float3(-0.25f, -1, 4), float3(1.75f, 1, 4)};
    box.bounds[1] = {float3(1.25f, -1, 4), float3(3.25f, 1, 4)};
    tlas.totalSizeIn64BNodes = 7;
    tlas.offsetToNodes = 320;
    tlas.numElements = 2;
    tlas.rootNodePtr = XdxrVAToNodePointer(guest, guest + 320) | XDXR_NODE_TYPE_BOX32;
    if (!record_scene(out, "instances", bytes, page)) return 7;

    tlas.totalSizeIn64BNodes = 3;
    tlas.offsetToNodes = 64;
    tlas.numElements = 1;
    tlas.rootNodePtr = XdxrVAToNodePointer(guest, guest + 64) | XDXR_NODE_TYPE_INSTANCE;
    auto& near_leaf = *new (bytes + 704) XboxBvh4Leaf(authored_leaf);
    auto& far_leaf = *new (bytes + 768) XboxBvh4Leaf(authored_leaf);
    for (unsigned vertex = 0; vertex < 3; ++vertex) near_leaf.vertices[vertex].z = 2.0f;
    near_leaf.BasePrimitiveIndex = 37;
    const auto child1 = XdxrVAToNodePointer(blas_base, reinterpret_cast<uint64_t>(&near_leaf)) | XDXR_NODE_TYPE_TRI0;
    const auto child2 = XdxrVAToNodePointer(blas_base, reinterpret_cast<uint64_t>(&far_leaf)) | XDXR_NODE_TYPE_TRI0;
    auto& box32 = *new (bytes + 576) XboxBvh4Node32{};
    box32.children[0] = child1;
    box32.children[1] = child2;
    box32.children[2] = box32.children[3] = XdxrInvalidNodePtr;
    box32.bounds[0] = {float3(-0.25f, -1, 2), float3(1.75f, 1, 2)};
    box32.bounds[1] = {float3(-0.25f, -1, 4), float3(1.75f, 1, 4)};
    blas.totalSizeIn64BNodes = 6;
    blas.offsetToElements = 192;
    blas.numElements = 2;
    blas.rootNodePtr = XdxrVAToNodePointer(blas_base, guest + 576) | XDXR_NODE_TYPE_BOX32;
    instance.InternalFlags_RootNodePtr = XDXR_INSTANCE_INTERNAL_FLAGS_TRANSFORM_HAS_IDENTITY_ROTATION | blas.rootNodePtr;
    if (!record_scene(out, "box32", bytes, page)) return 8;

    auto& box16 = *new (bytes + 576) XboxBvh4Node16{};
    box16.children[0] = child1;
    box16.children[1] = child2;
    box16.children[2] = box16.children[3] = XdxrInvalidNodePtr;
    // Exactly representable FP16 bounds for (-.25,-1,z) .. (1.75,1,z).
    const std::array<uint16_t, 12> bounds{0xb400, 0xbc00, 0x4000, 0x3f00, 0x3c00, 0x4000,
                                         0xb400, 0xbc00, 0x4400, 0x3f00, 0x3c00, 0x4400};
    std::memcpy(box16.bounds, bounds.data(), sizeof(bounds));
    blas.rootNodePtr = XdxrVAToNodePointer(blas_base, guest + 576) | XDXR_NODE_TYPE_BOX16;
    instance.InternalFlags_RootNodePtr = XDXR_INSTANCE_INTERNAL_FLAGS_TRANSFORM_HAS_IDENTITY_ROTATION | blas.rootNodePtr;
    if (!record_scene(out, "box16", bytes, page)) return 9;

    tlas.totalSizeIn64BNodes = 7;
    tlas.offsetToNodes = 320;
    tlas.numElements = 2;
    tlas.rootNodePtr = XdxrVAToNodePointer(guest, guest + 320) | XDXR_NODE_TYPE_BOX32;
    other.InternalFlags_RootNodePtr = blas.rootNodePtr;
    other.Transform[0].x = 2.0f;
    other.WorldToObject[0].x = -0.75f;
    other.WorldToObject[0].w = 0.5f;
    box.bounds[0].min.z = 2.0f;
    box.bounds[1] = {float3(1.0f, -1, 2), float3(5.0f, 1, 4)};
    if (!record_scene(out, "multilevel", bytes, page)) return 10;

    tlas.totalSizeIn64BNodes = 3;
    tlas.offsetToNodes = 64;
    tlas.numElements = 1;
    tlas.rootNodePtr = XdxrVAToNodePointer(guest, guest + 64) | XDXR_NODE_TYPE_INSTANCE;
    for (unsigned vertex = 0; vertex < 3; ++vertex) near_leaf.vertices[vertex].z = 4.0f;
    const std::array<uint16_t, 6> tied_bounds{0xb400, 0xbc00, 0x4400, 0x3f00, 0x3c00, 0x4400};
    std::memcpy(&box16.bounds[0], tied_bounds.data(), sizeof(tied_bounds));
    if (!record_scene(out, "tie", bytes, page)) return 11;

    VirtualFree(bytes, 0, MEM_RELEASE);
    return 0;
}
