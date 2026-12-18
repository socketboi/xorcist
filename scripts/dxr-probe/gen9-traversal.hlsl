// Compile with the local GDKX 261000 Xbox compiler. The original source
// headers and the compiler outputs belong outside the checkout.
#if defined(TRAVERSAL_ITERATIONS)
#define XDXR_ENABLE_ITERATION_LIMIT 1
#endif
#if defined(TRAVERSAL_HT)
#define TRAVERSAL_WIDTH 32
#else
#if defined(TRAVERSAL_SHORT32) || defined(TRAVERSAL_NO_MULTIBOX)
#define XDXR_TRAVERSAL_WAVE_SIZE 32
#define TRAVERSAL_WIDTH 32
#else
#define XDXR_TRAVERSAL_WAVE_SIZE 64
#define TRAVERSAL_WIDTH 64
#endif
#endif

RaytracingAccelerationStructure scene : register(t0);
RWByteAddressBuffer results : register(u0);

#if defined(TRAVERSAL_NODE_TRACE)
static uint traceLane, traceCount;
static const uint traceCapacity = 16;
void RecordNode(uint2 pointer, float extent, uint4 hit) {
    uint ordinal = traceCount++;
    if (ordinal >= traceCapacity) return;
    uint at = TRAVERSAL_WIDTH * 64 + (traceLane * (1 + traceCapacity * 8) + ordinal * 8 + 1) * 4;
    results.Store4(at, uint4(pointer, asuint(extent), 0));
    results.Store4(at + 16, hit);
}
uint4 TraceNode(uint4 descriptor, uint64_t pointer, float extent, float3 origin,
                float3 direction, float3 inverse) {
    uint4 hit = __XB_BvhIntersectRay(descriptor, pointer, extent, origin, direction, inverse);
    RecordNode(uint2(uint(pointer), uint(pointer >> 32)), extent, hit);
    return hit;
}
uint4 TraceNode(uint4 descriptor, uint pointer, float extent, float3 origin,
                float3 direction, float3 inverse) {
    uint4 hit = __XB_BvhIntersectRay(descriptor, pointer, extent, origin, direction, inverse);
    RecordNode(uint2(pointer, 0), extent, hit);
    return hit;
}
#define __XB_BvhIntersectRay TraceNode
#endif

#if defined(TRAVERSAL_HT)
#include <XDXRStandaloneTraverseHT.hlsli>
#if defined(TRAVERSAL_LONG)
#error Choose one original traversal implementation
#endif
#elif defined(TRAVERSAL_LONG)
#include <XDXRStandaloneTraverseLongStack.hlsli>
#elif defined(TRAVERSAL_NO_MULTIBOX)
#include <XDXRStandaloneTraverseShortStackNoMultibox.hlsli>
#else
#include <XDXRStandaloneTraverseShortStack.hlsli>
#endif
#if defined(TRAVERSAL_NODE_TRACE)
#undef __XB_BvhIntersectRay
#endif

#if defined(TRAVERSAL_CALLBACK_TRACE)
static const uint callbackCapacity = 4;
groupshared uint callbackSequence[callbackCapacity];
#if defined(TRAVERSAL_WATERFALL_TRACE)
ByteAddressBuffer callbackResources[2] : register(t1);
#define TRAVERSAL_ROOT "DescriptorTable(SRV(t0), UAV(u0), SRV(t1, numDescriptors=2))"
#if defined(TRAVERSAL_NESTED_TRACE)
static const uint callbackEventWords = 9;
groupshared uint savedOuterStack[2048];
#else
static const uint callbackEventWords = 7;
#endif
#else
static const uint callbackEventWords = 6;
#endif
static const uint callbackWords = 3 + callbackCapacity * callbackEventWords;
#endif

#if !defined(TRAVERSAL_ROOT)
#define TRAVERSAL_ROOT "DescriptorTable(SRV(t0), UAV(u0))"
#endif
[RootSignature(TRAVERSAL_ROOT)]
[WaveSize(TRAVERSAL_WIDTH)]
[numthreads(TRAVERSAL_WIDTH, 1, 1)]
void main(uint lane : SV_GroupIndex) {
#if defined(TRAVERSAL_CALLBACK_TRACE)
    if (lane < callbackCapacity) callbackSequence[lane] = 0;
    GroupMemoryBarrierWithGroupSync();
#endif
#if defined(TRAVERSAL_NODE_TRACE)
    traceLane = lane;
    traceCount = 0;
#endif
    RayDesc ray;
#if defined(TRAVERSAL_EDGE)
    ray.Origin = float3(float(lane) / 32.0, 0, 0);
#else
    ray.Origin = float3((float(lane) + 0.5) / 32.0, 0, 0);
#endif
    ray.Direction = float3(0, 0, 1);
    ray.TMin = (lane & 7) == 1 ? 2.0 : (lane & 1) != 0 ? 0.5 : 0.0;
    ray.TMax = (lane & 7) == 2 ? 4.0 : 8.0;
#if defined(TRAVERSAL_ORIGIN)
    const uint plane = 0x40800000u;
    const uint sample = lane & 7;
    if (sample < 6) {
        const uint side = sample % 3;
        ray.Origin.z = asfloat(side == 1 ? plane - 1 : side == 2 ? plane + 1 : plane);
        ray.Direction.z = sample < 3 ? 1.0 : -1.0;
        ray.TMin = 0;
    } else {
        ray.TMin = asfloat(sample == 6 ? plane : plane - 1);
    }
    ray.TMax = 8;
#endif

    XboxRayQuery<> query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, 255, ray);
    uint count = 0;
    uint4 candidate = 0xffffffffu;
    uint4 attributes = 0xffffffffu;
#if defined(TRAVERSAL_CALLBACK_TRACE)
    uint callbackBase = (TRAVERSAL_WIDTH * 16 + lane * callbackWords) * 4;
    uint logicalLane = WaveGetLaneIndex();
#endif
    while (query.Proceed()) {
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint primitive = query.CandidatePrimitiveIndex();
#if defined(TRAVERSAL_CALLBACK_TRACE)
            uint2 exec = WaveActiveBallot(true).xy;
            uint first = WaveReadLaneFirst(logicalLane);
            if (count < callbackCapacity) {
                uint order;
                InterlockedAdd(callbackSequence[count], 1, order);
                uint address = callbackBase + (3 + count * callbackEventWords) * 4;
                results.Store4(address,
                               uint4(exec, query.state.m_stack.g_stackPtr, primitive));
                results.Store2(address + 16, uint2(first, order));
#if defined(TRAVERSAL_WATERFALL_TRACE)
                uint resource = NonUniformResourceIndex((lane ^ count) & 1);
                results.Store(address + 24, callbackResources[resource].Load(0));
#if defined(TRAVERSAL_NESTED_TRACE)
                // LongStack uses this SDK runtime context and one LDS stack.
                // Save the live slots of this lane across the independent query.
                XdxrHlslRuntime savedRuntime = g_xdxrRuntimeData;
                uint64_t savedRaylog = g_xdxrInlineRaylogAddress;
                uint pendingRecord = g_pendingShaderRecordOffset;
                uint committedRecord = g_commitedShaderRecordOffset;
                uint depth = (query.state.m_stack.g_stackPtr & 0xFFFF) >> 8;
                for (uint level = 0; level < depth; ++level) {
                    uint index = level * 64 + logicalLane;
                    savedOuterStack[index] = g_divergentStack[index];
                }

                // Lane 4's ray in the original multilevel CPU fixture.
                RayDesc innerRay = ray;
                innerRay.Origin.x = 4.5 / 32.0;
                innerRay.TMin = 0;
                innerRay.TMax = 8;
                XboxRayQuery<> inner;
                inner.TraceRayInline(scene, RAY_FLAG_NONE, 255, innerRay);
                uint innerCount = 0;
                while (inner.Proceed()) {
                    if (inner.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                        ++innerCount;
                        if (inner.CandidatePrimitiveIndex() != 37) inner.CommitNonOpaqueTriangleHit();
                    }
                }
                uint2 innerHit = 0xffffffffu;
                if (inner.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
                    innerHit = uint2(inner.CommittedPrimitiveIndex() | (innerCount << 16), asuint(inner.CommittedRayT()));
                }

                for (uint restore = 0; restore < depth; ++restore) {
                    uint index = restore * 64 + logicalLane;
                    g_divergentStack[index] = savedOuterStack[index];
                }
                g_xdxrRuntimeData = savedRuntime;
                g_xdxrInlineRaylogAddress = savedRaylog;
                g_pendingShaderRecordOffset = pendingRecord;
                g_commitedShaderRecordOffset = committedRecord;
                results.Store2(address + 28, innerHit);
#endif
#endif
            }
#endif
            if (count == 0) {
                candidate.x = primitive;
                candidate.z = asuint(query.CandidateTriangleRayT());
                attributes.xy = asuint(query.CandidateTriangleBarycentrics());
                attributes.z = query.CandidateInstanceID();
                attributes.w = asuint(query.CandidateObjectRayOrigin().x);
            } else if (count == 1) {
                candidate.y = primitive;
                candidate.w = asuint(query.CandidateTriangleRayT());
            }
            ++count;
            if (primitive != 37) query.CommitNonOpaqueTriangleHit();
        }
    }
    uint status = query.CommittedStatus();
    uint4 committed = 0xffffffffu;
    uint2 barycentrics = 0xffffffffu;
    if (status == COMMITTED_TRIANGLE_HIT) {
        committed = uint4(asuint(query.CommittedRayT()), query.CommittedPrimitiveIndex(),
                          query.CommittedInstanceID(), asuint(query.CommittedObjectRayOrigin().x));
        barycentrics = asuint(query.CommittedTriangleBarycentrics());
    }
    uint offset = lane * 64;
    results.Store4(offset, uint4(count, status, barycentrics));
    results.Store4(offset + 16, candidate);
    results.Store4(offset + 32, attributes);
    results.Store4(offset + 48, committed);
#if defined(TRAVERSAL_ITERATIONS)
    results.Store(TRAVERSAL_WIDTH * 64 + lane * 4, query.CurrentNumIterations());
#elif defined(TRAVERSAL_NODE_TRACE)
    results.Store(TRAVERSAL_WIDTH * 64 + lane * (1 + traceCapacity * 8) * 4, traceCount);
#elif defined(TRAVERSAL_CALLBACK_TRACE)
    results.Store3(callbackBase, uint3(count, logicalLane, query.state.m_stack.g_stackPtr));
#endif
}
