#define NOMINMAX
#include <windows.h>
#include <d3d12_xs.h>
#include <xg_xs.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <intrin.h>
#include <new>
#include <vector>
#include <string>
struct OracleFloat3 { float x, y, z; };
struct RayDesc {
    OracleFloat3 Origin;
    float TMin;
    OracleFloat3 Direction;
    float TMax;
};

namespace gen9 {
enum COMMITTED_STATUS { COMMITTED_NOTHING, COMMITTED_TRIANGLE_HIT, COMMITTED_PROCEDURAL_PRIMITIVE_HIT };
enum CANDIDATE_TYPE { CANDIDATE_NON_OPAQUE_TRIANGLE, CANDIDATE_PROCEDURAL_PRIMITIVE };
// The CPU include provides this host hook. The fixture accepts exactly
// the instances already selected by the original traversal mask check.
bool XDXR_PC_AcceptInstance(bool included, uint64_t, uint32_t) { return included; }
#include <XDXRStandaloneTraverseShortStackCPU.hlsli>
}

static bool validate_blas(const wchar_t* libraryPath, const gen9::XboxBvh4Header& blas,
                          const gen9::XboxBvh4Leaf& triangle)
{
    const auto library = LoadLibraryExW(libraryPath, nullptr,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!library) {
        std::printf("Loading desktop XG failed (%lu)\n", GetLastError());
        return false;
    }

    const auto create = reinterpret_cast<decltype(&XGCreateBVHComputer)>(
        GetProcAddress(library, "XGCreateBVHComputer"));
    XGBVHComputer* computer = nullptr;
    if (!create || FAILED(create(&computer)) || !computer) {
        FreeLibrary(library);
        std::puts("Creating desktop XGBVHComputer failed.");
        return false;
    }

    alignas(256) std::byte clone[4096]{};
    new (clone) gen9::XboxBvh4Header(blas);
    auto& changedLeaf = *new (clone + sizeof(blas)) gen9::XboxBvh4Leaf(triangle);
    const HRESULT equal = computer->ValidateDecompressedBVH(&blas, clone);
    changedLeaf.vertices[1].x = 2.f;
    const HRESULT changed = computer->ValidateDecompressedBVH(&blas, clone);
    std::printf("ValidateDecompressedBVH identical=%08lx changedVertex=%08lx\n",
        static_cast<unsigned long>(equal), static_cast<unsigned long>(changed));
    computer->Release();
    FreeLibrary(library);
    return equal == S_OK && changed == S_FALSE;
}

int wmain(int argc, wchar_t** argv)
{
    if (argc != 2) {
        std::puts("Usage: gdkx-cpu-traversal.exe <absolute path to desktop XG_XS.dll>");
        return 7;
    }
    using namespace gen9;
    XDXR_SetupHlslRuntime(0x10000u, 0x7Fu, 0, float3(1.f, 2.f, 3.f), float3(0.f, 0.f, 1.f), 0.125f, 4.f);
    auto& ray = g_xdxrRuntimeData;
    std::printf("origin=(%.3f,%.3f,%.3f) tmin=%.3f tmax=%.3f\n", ray.WorldRayOrigin.x, ray.WorldRayOrigin.y,
        ray.WorldRayOrigin.z, ray.RayTMin, ray.CommittedRayTCurrent);
    if (ray.RayTMin != 0.125f || ray.CommittedRayTCurrent != 4.f || ray.WorldRayOrigin.z != 3.f)
        return 1;
    XboxBvh4Leaf leaf{};
    leaf.vertices[0] = float3(0.f, 0.f, 2.f);
    leaf.vertices[1] = float3(1.f, 0.f, 2.f);
    leaf.vertices[2] = float3(0.f, 1.f, 2.f);
    leaf.baryRemap = 1u | (2u << 2);
    const auto address = reinterpret_cast<uint64_t>(&leaf);
    const auto hit = TestXboxBvh4Leaf(address, XDXR_NODE_TYPE_TRI0, float3(0.25f, 0.375f, 0.f), float3(0.f, 0.f, 1.f));
    const auto miss = TestXboxBvh4Leaf(address, XDXR_NODE_TYPE_TRI0, float3(0.75f, 0.75f, 0.f), float3(0.f, 0.f, 1.f));
    const float t = hit.x / hit.y;
    const float u = hit.z / hit.y;
    const float v = hit.w / hit.y;
    std::printf("leaf hit=(t %.3f, u %.3f, v %.3f) outsideMiss=%d\n", t, u, v, std::isinf(miss.x));
    if (t != 2.f || u != 0.25f || v != 0.375f || !std::isinf(miss.x))
        return 2;

    // The Gen9 traversal packs addresses into 32 bits of 256-byte units.
    // These are synthetic in-memory nodes, with no serialization header.
    void* memory = nullptr;
    for (uintptr_t base = 0x02000000; !memory && base < 0x04000000; base += 0x10000)
        memory = VirtualAlloc(reinterpret_cast<void*>(base), 0x10000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!memory)
        return 3;
    auto* bytes = static_cast<std::byte*>(memory);
    auto& tlas = *new (bytes) XboxBvh4Header{};
    auto& instance = *new (bytes + 64) XboxBvh4Instance{};
    auto& blas = *new (bytes + 256) XboxBvh4Header{};
    auto& triangle = *new (bytes + 320) XboxBvh4Leaf(leaf);
    const auto tlasAddress = reinterpret_cast<uint64_t>(&tlas);
    const auto blasAddress = reinterpret_cast<uint64_t>(&blas);
    tlas.flags = XDXR_CURRENT_VERSION;
    tlas.totalSizeIn64BNodes = 3;
    tlas.numElements = 1;
    tlas.offsetToNodes = 64;
    tlas.offsetToElements = 64;
    tlas.rootNodePtr = XdxrVAToNodePointer(tlasAddress, reinterpret_cast<uint64_t>(&instance)) | XDXR_NODE_TYPE_INSTANCE;
    tlas.compressionParams = XDXR_UNSCALED_PACKED_EXPONENTS;
    blas.flags = XDXR_CURRENT_VERSION | XboxBvh4Header_Flags_BottomLevel;
    blas.totalSizeIn64BNodes = 2;
    blas.numElements = 1;
    blas.offsetToNodes = 64;
    blas.offsetToElements = 64;
    blas.rootNodePtr = XdxrVAToNodePointer(blasAddress, reinterpret_cast<uint64_t>(&triangle)) | XDXR_NODE_TYPE_TRI0;
    blas.compressionParams = XDXR_UNSCALED_PACKED_EXPONENTS;
    triangle.BasePrimitiveIndex = 37;
    instance.InstanceIDAndMask = (0x7Fu << InstanceIDAndMask_Shift_Mask) | 11u;
    instance.InternalFlags_RootNodePtr = XDXR_INSTANCE_INTERNAL_FLAGS_TRANSFORM_HAS_IDENTITY_ROTATION | blas.rootNodePtr;
    instance.AccelerationStructure256BAligned = static_cast<uint32_t>(blasAddress >> 8);
    instance.CompressionParams = XDXR_UNSCALED_PACKED_EXPONENTS;
    instance.Transform[0] = float4(1, 0, 0, 8);
    instance.Transform[1] = float4(0, 1, 0, 4);
    instance.Transform[2] = float4(0, 0, 1, 0);
    instance.WorldToObject[0] = float4(-8, -4, 0, 1);
    instance.WorldToObject[1] = float4(0, 0, 0, 1);
    instance.WorldToObject[2] = float4(0, 0, 0, 1);

    struct TestCase { float x, y, minT, maxT; uint mask; bool commit, candidate, hit; };
    const TestCase cases[] = {
        {8.25f, 4.375f, .125f, 4.f, 0x7F, true, true, true},
        {8.25f, 4.375f, 2.f, 4.f, 0x7F, true, true, true},
        {8.25f, 4.375f, 0.f, 2.f, 0x7F, true, false, false},
        {8.25f, 4.375f, 2.01f, 4.f, 0x7F, true, false, false},
        {8.25f, 4.375f, .125f, 4.f, 0x7F, false, true, false},
        {8.75f, 4.75f, .125f, 4.f, 0x7F, true, false, false},
        {8.25f, 4.375f, .125f, 4.f, 0x80, true, false, false},
    };
    bool all = true;
    for (const auto& test : cases) {
        XboxRayQuery<> query{};
        query.TraceRayInline(tlasAddress, 0, test.mask, {{test.x, test.y, 0}, test.minT, {0, 0, 1}, test.maxT});
        unsigned count = 0;
        bool candidateFields = true;
        while (query.Proceed()) {
            if (++count > 1)
                return 4;
            const auto o = query.CandidateObjectRayOrigin();
            const auto bary = query.CandidateTriangleBarycentrics();
            candidateFields = query.CandidateType() == XDXR_CANDIDATE_NON_OPAQUE_TRIANGLE &&
                query.CandidatePrimitiveIndex() == 37 && query.CandidateTriangleRayT() == 2.f &&
                bary.x == .25f && bary.y == .375f && o.x == .25f && o.y == .375f && o.z == 0;
            if (test.commit)
                query.CommitNonOpaqueTriangleHit();
        }
        const bool committed = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
        const auto committedOrigin = committed ? query.CommittedObjectRayOrigin() : float3(0.f, 0.f, 0.f);
        const auto committedBary = committed ? query.CommittedTriangleBarycentrics() : float2(0.f, 0.f);
        const bool committedFields = !committed ||
            (query.CommittedRayT() == 2.f && query.CommittedPrimitiveIndex() == 37 &&
             committedBary.x == .25f && committedBary.y == .375f &&
             committedOrigin.x == .25f && committedOrigin.y == .375f && committedOrigin.z == 0.f);
        const bool match = count == unsigned(test.candidate) && committed == test.hit && candidateFields
            && committedFields;
        std::printf("triangle min=%f max=%f mask=%02x candidates=%u committed=%d fields=%d match=%d\n",
            test.minT, test.maxT, test.mask, count, committed, candidateFields, match);
        all &= match;
    }

    // Same geometry, transform and extent grid as the standalone D3D12
    // triangle and triangle-observe cases. The native AS uses primitive 0.
    triangle.vertices[0] = float3(-1, -1, 3);
    triangle.vertices[1] = float3(1, -1, 3);
    triangle.vertices[2] = float3(0, 1, 3);
    triangle.BasePrimitiveIndex = 0;
    instance.Transform[0].w = 0;
    instance.Transform[1].w = 0;
    instance.WorldToObject[0] = float4(0, 0, 0, 1);
    instance.InstanceIDAndMask = 255u << InstanceIDAndMask_Shift_Mask;
    for (bool observe : {false, true}) {
        unsigned rows = 0, differencesFromStrict = 0, failures = 0;
        for (bool opaque : {false, true}) {
            triangle.GeometryIndexAndFlags = opaque ? D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE : 0;
            for (float z : {0.f, 1.f}) {
                const float expectedT = 3.f - z;
                const float below = std::nextafter(expectedT, 0.f);
                const float above = std::nextafter(expectedT, 8.f);
                for (float tmin : {0.f, 2.f, below, expectedT, above}) {
                    for (float tmax : {below, expectedT, above, 8.f, z == 1.f ? 3.f : 4.f}) {
                        if (tmin > tmax)
                            continue;
                        XboxRayQuery<> query{};
                        query.TraceRayInline(tlasAddress, 0, 255, {{0, 0, z}, tmin, {0, 0, 1}, tmax});
                        unsigned candidates = 0;
                        bool fields = true;
                        while (query.Proceed()) {
                            if (++candidates > 1)
                                return 6;
                            const auto bary = query.CandidateTriangleBarycentrics();
                            fields = query.CandidateType() == XDXR_CANDIDATE_NON_OPAQUE_TRIANGLE &&
                                query.CandidateTriangleRayT() == expectedT && query.CandidatePrimitiveIndex() == 0 &&
                                bary.x == .25f && bary.y == .5f;
                            if (!observe)
                                query.CommitNonOpaqueTriangleHit();
                        }
                        const bool committed = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
                        const bool hit = tmin <= expectedT && expectedT < tmax;
                        const bool strict = tmin < expectedT && expectedT < tmax;
                        differencesFromStrict += candidates != unsigned(strict && !opaque) ||
                            committed != (strict && (opaque || !observe));
                        const auto bary = committed ? query.CommittedTriangleBarycentrics() : float2(0, 0);
                        failures += !fields || candidates != unsigned(hit && !opaque) ||
                            committed != (hit && (opaque || !observe)) ||
                            (committed && (query.CommittedRayT() != expectedT ||
                                query.CommittedPrimitiveIndex() != 0 || bary.x != .25f || bary.y != .5f));
                        ++rows;
                    }
                }
            }
        }
        std::printf("paired grid observe=%d rows=%u failures=%u differences-from-strict=%u\n",
            observe, rows, failures, differencesFromStrict);
        all &= rows == 86 && failures == 0 && differencesFromStrict > 0;
    }
    all &= validate_blas(argv[1], blas, triangle);

    // Both rays cross the procedural bounds. The CPU traversal reports the
    // bounding-volume candidate and the fixture supplies the intersection t.
    auto& primitive = *new (bytes + 320) XboxBvh4ProceduralPrimitive{};
    primitive.nodePtrs = uint4(XdxrInvalidNodePtr, XdxrInvalidNodePtr, XdxrInvalidNodePtr, XdxrInvalidNodePtr);
    primitive.minBound = float3(0, 0, 1);
    primitive.maxBound = float3(1, 1, 3);
    primitive.PrimitiveIndex = 42;
    blas.rootNodePtr = XdxrVAToNodePointer(blasAddress, reinterpret_cast<uint64_t>(&primitive)) | XDXR_NODE_TYPE_AABB_GEOMETRY;
    instance.InternalFlags_RootNodePtr = XDXR_INSTANCE_INTERNAL_FLAGS_TRANSFORM_HAS_IDENTITY_ROTATION | blas.rootNodePtr;
    instance.Transform[0].w = 8;
    instance.Transform[1].w = 4;
    instance.WorldToObject[0] = float4(-8, -4, 0, 1);
    for (bool shouldCommit : {false, true}) {
        XboxRayQuery<> query{};
        query.TraceRayInline(tlasAddress, 0, 255, {{8.25f, 4.375f, .5f}, .75f, {0, 0, 1}, 4.f});
        unsigned candidates = 0;
        bool fields = true;
        while (query.Proceed()) {
            if (++candidates > 1)
                return 8;
            const auto o = query.CandidateObjectRayOrigin();
            fields = query.CandidateType() == XDXR_CANDIDATE_PROCEDURAL_PRIMITIVE &&
                query.CandidateProceduralPrimitiveNonOpaque() && query.CandidatePrimitiveIndex() == 42 &&
                o.x == .25f && o.y == .375f && o.z == .5f;
            if (shouldCommit)
                query.CommitProceduralPrimitiveHit(1.5f);
        }
        const auto expected = shouldCommit ? COMMITTED_PROCEDURAL_PRIMITIVE_HIT : COMMITTED_NOTHING;
        const auto o = shouldCommit ? query.CommittedObjectRayOrigin() : float3(0, 0, 0);
        const bool match = candidates == 1 && fields && query.CommittedStatus() == expected &&
            (!shouldCommit || (query.CommittedRayT() == 1.5f && query.CommittedPrimitiveIndex() == 42 &&
                o.x == .25f && o.y == .375f && o.z == .5f));
        std::printf("procedural commit=%d candidates=%u status=%d match=%d\n",
            shouldCommit, candidates, query.CommittedStatus(), match);
        all &= match;
    }

    // Two nonopaque candidates share one query. Callback effects remain
    // observable even when a candidate does not become the committed hit.
    auto& orderedBlas = *new (bytes + 1024) XboxBvh4Header{};
    auto& root = *new (bytes + 1088) XboxBvh4Node32{};
    const uint64_t orderedAddress = reinterpret_cast<uint64_t>(&orderedBlas);
    orderedBlas.flags = XDXR_CURRENT_VERSION | XboxBvh4Header_Flags_BottomLevel;
    orderedBlas.totalSizeIn64BNodes = 5;
    orderedBlas.numElements = 2;
    orderedBlas.offsetToNodes = 64;
    orderedBlas.offsetToElements = 192;
    orderedBlas.rootNodePtr = XdxrVAToNodePointer(orderedAddress, reinterpret_cast<uint64_t>(&root)) | XDXR_NODE_TYPE_BOX32;
    orderedBlas.compressionParams = XDXR_UNSCALED_PACKED_EXPONENTS;
    for (unsigned index = 0; index < 2; ++index) {
        const float z = 2.f + 2.f * static_cast<float>(index);
        auto& candidate = *new (bytes + 1216 + index * sizeof(XboxBvh4Leaf)) XboxBvh4Leaf(leaf);
        for (unsigned vertex = 0; vertex < 3; ++vertex)
            candidate.vertices[vertex].z = z;
        candidate.BasePrimitiveIndex = 37 + index;
        root.children[index] = XdxrVAToNodePointer(orderedAddress, reinterpret_cast<uint64_t>(&candidate)) | XDXR_NODE_TYPE_TRI0;
        root.bounds[index] = {float3(0, 0, z), float3(1, 1, z)};
    }
    root.children[2] = root.children[3] = XdxrInvalidNodePtr;
    instance.InternalFlags_RootNodePtr = XDXR_INSTANCE_INTERNAL_FLAGS_TRANSFORM_HAS_IDENTITY_ROTATION | orderedBlas.rootNodePtr;
    instance.AccelerationStructure256BAligned = static_cast<uint32_t>(orderedAddress >> 8);
    XboxRayQuery<> deferredCommit{};
    deferredCommit.TraceRayInline(tlasAddress, 0, 255, {{8.25f, 4.375f, 0}, .125f, {0, 0, 1}, 8.f});
    uint callbackCount = 0;
    uint callbackIds[2]{};
    float callbackTimes[2]{};
    while (deferredCommit.Proceed()) {
        if (callbackCount >= 2 || deferredCommit.CandidateType() != XDXR_CANDIDATE_NON_OPAQUE_TRIANGLE)
            return 9;
        callbackIds[callbackCount] = deferredCommit.CandidatePrimitiveIndex();
        callbackTimes[callbackCount++] = deferredCommit.CandidateTriangleRayT();
        if (callbackIds[callbackCount - 1] == 38)
            deferredCommit.CommitNonOpaqueTriangleHit();
    }
    const bool ordered = callbackCount == 2 && callbackIds[0] == 37 && callbackTimes[0] == 2.f &&
        callbackIds[1] == 38 && callbackTimes[1] == 4.f &&
        deferredCommit.CommittedStatus() == COMMITTED_TRIANGLE_HIT &&
        deferredCommit.CommittedPrimitiveIndex() == 38 && deferredCommit.CommittedRayT() == 4.f;
    std::printf("callback sequence=%u@%g,%u@%g committed=%u@%g match=%d\n",
        callbackIds[0], callbackTimes[0], callbackIds[1], callbackTimes[1],
        deferredCommit.CommittedPrimitiveIndex(), deferredCommit.CommittedRayT(), ordered);
    all &= ordered;

    VirtualFree(memory, 0, MEM_RELEASE);
    return all ? 0 : 5;
}
