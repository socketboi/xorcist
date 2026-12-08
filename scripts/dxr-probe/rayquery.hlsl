// Standalone DXR inputs and outputs use raw float bit patterns.
RaytracingAccelerationStructure scene : register(t0);
ByteAddressBuffer rays : register(t1);
RWByteAddressBuffer readback : register(u0);

#define ROOT "SRV(t0), SRV(t1), UAV(u0)"

RayDesc load_ray(uint at) {
    float4 a = asfloat(rays.Load4(at));
    float4 b = asfloat(rays.Load4(at + 16));
    RayDesc ray;
    ray.Origin = a.xyz;
    ray.TMin = a.w;
    ray.Direction = b.xyz;
    ray.TMax = b.w;
    return ray;
}

#ifdef COMMITTED_DISTANCE_WIDTH
[RootSignature(ROOT)]
[numthreads(COMMITTED_DISTANCE_WIDTH, 1, 1)]
void CommittedDistanceMain(uint3 id : SV_DispatchThreadID) {
    RayDesc ray = load_ray(id.x * 32);
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 255, ray);
    uint first = uint(q.Proceed());
    uint candidate = 0xffffffffu;
    uint immediate = 0xffffffffu;
    if (first && q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
        candidate = asuint(q.CandidateTriangleRayT());
        q.CommitNonOpaqueTriangleHit();
#ifdef COMMITTED_DISTANCE_IMMEDIATE
        immediate = asuint(q.CommittedRayT());
#endif
    }
    uint extra = first ? uint(q.Proceed()) : 0;
    uint status = q.CommittedStatus();
    uint terminal = status == COMMITTED_TRIANGLE_HIT ? asuint(q.CommittedRayT()) : 0xffffffffu;
    uint address = id.x * 256;
    readback.Store4(address, uint4(first, candidate, immediate, terminal));
    readback.Store4(address + 16, uint4(extra, status, asuint(ray.TMin), asuint(ray.TMax)));
}
#endif

[RootSignature(ROOT)]
[numthreads(64, 1, 1)]
void Gen9LeafMain(uint3 id : SV_DispatchThreadID) {
    RayDesc ray = load_ray(id.x * 32);
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 255, ray);
    uint count = 0;
#ifdef GEN9_COMMIT_SNAPSHOT
    uint afterCommit = 0xffffffffu;
#endif
    uint4 candidate = 0xffffffffu;
    uint4 attributes = 0xffffffffu;
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            // The one-triangle Gen9 fixture uses primitive base 38.
            uint primitive = q.CandidatePrimitiveIndex() + 38;
            if (count == 0) {
                candidate.x = primitive;
                candidate.z = asuint(q.CandidateTriangleRayT());
                attributes.xy = asuint(q.CandidateTriangleBarycentrics());
                attributes.z = q.CandidateInstanceID();
                attributes.w = asuint(q.CandidateObjectRayOrigin().x);
            } else if (count == 1) {
                candidate.y = primitive;
                candidate.w = asuint(q.CandidateTriangleRayT());
            }
            ++count;
            if (primitive != 37) {
                q.CommitNonOpaqueTriangleHit();
#ifdef GEN9_COMMIT_SNAPSHOT
                afterCommit = asuint(q.CommittedRayT());
#endif
            }
        }
    }
    uint status = q.CommittedStatus();
    uint4 committed = 0xffffffffu;
    uint2 barycentrics = 0xffffffffu;
    if (status == COMMITTED_TRIANGLE_HIT) {
        committed = uint4(asuint(q.CommittedRayT()), q.CommittedPrimitiveIndex() + 38,
                          q.CommittedInstanceID(), asuint(q.CommittedObjectRayOrigin().x));
        barycentrics = asuint(q.CommittedTriangleBarycentrics());
    }
    uint at = id.x * 256;
    readback.Store4(at, uint4(count, status, barycentrics));
    readback.Store4(at + 16, candidate);
    readback.Store4(at + 32, attributes);
    readback.Store4(at + 48, committed);
#ifdef GEN9_COMMIT_SNAPSHOT
    readback.Store4(at + 64, uint4(afterCommit, asuint(ray.TMin), asuint(ray.TMax), asuint(ray.Direction.z)));
#endif
}

[RootSignature(ROOT)]
[numthreads(1, 1, 1)]
void TriangleMain(uint3 id : SV_DispatchThreadID) {
    uint at = id.x * 32, dst = id.x * 256;
    RayDesc ray = load_ray(at);
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 255, ray);
    uint count = 0, candidate = 0;
    uint2 candidate_bary = 0;
    uint4 snapshots = 0;
    uint callback_effect = 0;
    uint preserved_t = asuint(ray.TMax);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            ++count;
            candidate = asuint(q.CandidateTriangleRayT());
            candidate_bary = asuint(q.CandidateTriangleBarycentrics());
#ifdef SEMANTIC_SNAPSHOT
            snapshots.x = preserved_t;
#else
            snapshots.x = asuint(q.CommittedRayT());
#endif
#ifndef OBSERVE_TRIANGLE
            q.CommitNonOpaqueTriangleHit();
#ifdef SEMANTIC_SNAPSHOT
            if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) preserved_t = candidate;
#endif
#endif
#ifdef SEMANTIC_SNAPSHOT
            snapshots.y = candidate;
            snapshots.z = preserved_t;
#else
            snapshots.y = asuint(q.CandidateTriangleRayT());
            snapshots.z = asuint(q.CommittedRayT());
#endif
            snapshots.w = q.CommittedStatus();
            callback_effect = (callback_effect ^ (candidate ^ 0x7f4a7c15u)) * 16777619u;
        }
    }
    uint status = q.CommittedStatus();
#ifdef SEMANTIC_SNAPSHOT
    // Opaque hits have no shader-visible candidate to preserve.
    uint result_t = count == 0 && status == COMMITTED_TRIANGLE_HIT ? asuint(q.CommittedRayT()) : preserved_t;
#else
    uint result_t = asuint(q.CommittedRayT());
#endif
    readback.Store4(dst, uint4(count, candidate, status, result_t));
    uint instance = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? q.CommittedInstanceID() : 0;
    readback.Store4(dst + 16, uint4(asuint(q.RayTMin()), asuint(ray.TMax), instance, 0));
    uint2 committed_bary = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ?
        asuint(q.CommittedTriangleBarycentrics()) : 0;
    readback.Store4(dst + 32, uint4(candidate_bary, committed_bary));
    readback.Store4(dst + 48, snapshots);
    readback.Store(dst + 64, callback_effect);
}

[RootSignature(ROOT)]
[numthreads(1, 1, 1)]
void CandidateSequenceMain(uint3 id : SV_DispatchThreadID) {
    uint dst = id.x * 256;
    for (uint offset = 0; offset < 256; offset += 16) readback.Store4(dst + offset, 0);
    RayDesc ray = load_ray(id.x * 32);
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 255, ray);
    uint seen = 0, count = 0, order = 0;
    uint selected_t = asuint(ray.TMax);
    uint epoch = 0;
    for (;;) {
        bool more = q.Proceed();
        uint at = dst + 84 + min(epoch, 2u) * 56;
        uint before = q.CommittedStatus();
        uint before_primitive = before == COMMITTED_TRIANGLE_HIT ? q.CommittedPrimitiveIndex() : 0xffffffffu;
        uint before_t = asuint(q.CommittedRayT());
        readback.Store4(at, uint4(uint(more), before, before_primitive, before_t));
        if (!more) break;
        ++epoch;
        if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
        uint primitive = q.CandidatePrimitiveIndex();
        if (primitive > 1) {
            seen |= 0x80000000u;
            continue;
        }
        uint previous_order = order;
        order = order * 4 + primitive + 1;
        uint previous_effect;
        readback.InterlockedCompareExchange(dst + 252, previous_order, order, previous_effect);
        ++count;
        seen |= 1u << primitive;
        uint candidate_t = asuint(q.CandidateTriangleRayT());
        uint2 bary = asuint(q.CandidateTriangleBarycentrics());
        readback.Store4(at + 16, uint4(primitive, candidate_t, q.CandidateGeometryIndex(), q.CandidateInstanceIndex()));
        if (primitive == 1) {
            q.CommitNonOpaqueTriangleHit();
            selected_t = candidate_t;
        }
        uint after = q.CommittedStatus();
        uint after_primitive = after == COMMITTED_TRIANGLE_HIT ? q.CommittedPrimitiveIndex() : 0xffffffffu;
        uint after_t = asuint(q.CommittedRayT());
#ifdef RETAIN_COMMITTED_T
        uint second_t = after_t;
#else
        uint second_t = asuint(q.CommittedRayT());
#endif
        readback.Store4(at + 32, uint4(after, after_primitive, after_t, second_t));
        if (after == COMMITTED_TRIANGLE_HIT)
            readback.Store2(at + 48, uint2(q.CommittedGeometryIndex(), q.CommittedInstanceIndex()));
        uint candidate_at = dst + 32 + primitive * 24;
        readback.Store4(candidate_at, uint4(candidate_t, bary, before));
        readback.Store2(candidate_at + 16, uint2(after, after_t));
    }
    uint committed = q.CommittedStatus();
    uint primitive = committed == COMMITTED_TRIANGLE_HIT ? q.CommittedPrimitiveIndex() : 0xffffffffu;
    uint2 bary = committed == COMMITTED_TRIANGLE_HIT ? asuint(q.CommittedTriangleBarycentrics()) : 0;
    readback.Store4(dst, uint4(seen, count, order, committed));
    readback.Store4(dst + 16, uint4(primitive, selected_t, asuint(q.CommittedRayT()), bary.x));
    readback.Store(dst + 80, bary.y);
}

// Two distinct BLAS allocations have the same object geometry. A second
// instance scales the triangles without changing either ray distance.
[RootSignature(ROOT)]
[numthreads(1, 1, 1)]
void CandidateOverlapMain(uint3 id : SV_DispatchThreadID) {
    uint dst = id.x * 256;
    for (uint offset = 0; offset < 256; offset += 16) readback.Store4(dst + offset, 0);
    RayDesc ray = load_ray(id.x * 32);
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 255, ray);
    uint seen = 0, count = 0, commits = 0, errors = 0;
    while (q.Proceed()) {
        if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) {
            ++errors;
            continue;
        }
        uint instance = q.CandidateInstanceIndex();
        uint primitive = q.CandidatePrimitiveIndex();
        uint geometry = q.CandidateGeometryIndex();
        uint instance_id = q.CandidateInstanceID();
        float t = q.CandidateTriangleRayT();
        if (instance > 1 || primitive > 1 || geometry != 0 || instance_id != instance ||
            t != (primitive == 0 ? 4.0 : 5.0)) {
            ++errors;
            continue;
        }
        uint bit = 1u << (instance * 2 + primitive);
        if (seen & bit) ++errors;
        seen |= bit;
        uint at = dst + 32 + min(count, 3u) * 24;
        readback.Store4(at, uint4(instance, primitive, geometry, asuint(t)));
        ++count;
        if (id.x == 1) {
            q.CommitNonOpaqueTriangleHit();
            ++commits;
            uint status = q.CommittedStatus();
            uint committed = asuint(q.CommittedRayT());
            readback.Store2(at + 16, uint2(status, committed));
            if (status != COMMITTED_TRIANGLE_HIT || committed != asuint(t)) ++errors;
        }
    }
    uint status = q.CommittedStatus();
    uint primitive = status == COMMITTED_TRIANGLE_HIT ? q.CommittedPrimitiveIndex() : 0xffffffffu;
    uint instance = status == COMMITTED_TRIANGLE_HIT ? q.CommittedInstanceIndex() : 0xffffffffu;
    readback.Store4(dst, uint4(seen, count, commits, errors));
    readback.Store4(dst + 16, uint4(status, asuint(q.CommittedRayT()), primitive, instance));
}

// One nonopaque triangle. In the two-query case the second ray is
// geometrically different, so a handle/state substitution changes its T.
[RootSignature(ROOT)]
[numthreads(1, 1, 1)]
void CommittedGettersMain(uint3 id : SV_DispatchThreadID) {
    uint dst = id.x * 256;
    for (uint offset = 0; offset < 256; offset += 16) readback.Store4(dst + offset, 0);
    RayDesc ray = load_ray(id.x * 32);
    RayQuery<RAY_FLAG_NONE> a;
    a.TraceRayInline(scene, RAY_FLAG_NONE, 255, ray);
    bool next_a = a.Proceed();
    readback.Store2(dst, uint2(uint(next_a), a.CommittedStatus()));
    if (!next_a || a.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) return;
    readback.Store2(dst + 8, uint2(a.CandidatePrimitiveIndex(), asuint(a.CandidateTriangleRayT())));
    a.CommitNonOpaqueTriangleHit();
    uint first_a = asuint(a.CommittedRayT());
    readback.Store4(dst + 16, uint4(a.CommittedStatus(), a.CommittedPrimitiveIndex(),
                                 a.CommittedGeometryIndex(), first_a));

    if (id.x >= 2) {
        RayDesc other_ray = ray;
        other_ray.Origin.z += 1.0;
        other_ray.TMin *= 0.5;
        RayQuery<RAY_FLAG_NONE> b;
        b.TraceRayInline(scene, RAY_FLAG_NONE, 255, other_ray);
        bool next_b = b.Proceed();
        readback.Store2(dst + 48, uint2(uint(next_b), b.CommittedStatus()));
        if (!next_b || b.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) return;
        readback.Store2(dst + 56, uint2(b.CandidatePrimitiveIndex(), asuint(b.CandidateTriangleRayT())));
        b.CommitNonOpaqueTriangleHit();
        uint first_b = asuint(b.CommittedRayT());
#ifdef RETAIN_COMMITTED_T
        uint second_b = first_b;
#else
        uint second_b = asuint(b.CommittedRayT());
#endif
        readback.Store4(dst + 64, uint4(b.CommittedStatus(), b.CommittedPrimitiveIndex(), first_b, second_b));
        bool extra_b = b.Proceed();
        readback.Store2(dst + 80, uint2(uint(extra_b), asuint(b.CommittedRayT())));
    }
#ifdef RETAIN_COMMITTED_T
    uint second_a = first_a;
#else
    uint second_a = asuint(a.CommittedRayT());
#endif
    readback.Store2(dst + 32, uint2(second_a, a.CommittedPrimitiveIndex()));
    bool extra_a = a.Proceed();
    readback.Store2(dst + 40, uint2(uint(extra_a), asuint(a.CommittedRayT())));
}

// The host supplies the exact ray parameter for the authored procedural
// plane. A procedural commit is legal only inside the original interval.
[RootSignature(ROOT)]
[numthreads(1, 1, 1)]
void CommittedGeometryMain(uint3 id : SV_DispatchThreadID) {
    uint dst = id.x * 256;
    for (uint offset = 0; offset < 64; offset += 16) readback.Store4(dst + offset, 0);
    uint address = id.x * 36;
    RayDesc ray = load_ray(address);
    float plane_t = asfloat(rays.Load(address + 32));
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 255, ray);
    bool next = q.Proceed();
    uint before = q.CommittedStatus();
    uint type = 0xffffffffu;
    if (next) {
        type = q.CandidateType();
        if (type == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            readback.Store4(dst + 16, uint4(q.CandidateInstanceIndex(), q.CandidateGeometryIndex(),
                                            q.CandidatePrimitiveIndex(), asuint(q.CandidateTriangleRayT())));
            q.CommitNonOpaqueTriangleHit();
        } else if (type == CANDIDATE_PROCEDURAL_PRIMITIVE) {
            readback.Store4(dst + 16, uint4(q.CandidateInstanceIndex(), q.CandidateGeometryIndex(),
                                            q.CandidatePrimitiveIndex(), asuint(plane_t)));
            if (ray.TMin <= plane_t && plane_t <= ray.TMax) q.CommitProceduralPrimitiveHit(plane_t);
        }
    }
    uint status = q.CommittedStatus();
    readback.Store4(dst, uint4(uint(next), before, type, status));
    if (status != COMMITTED_NOTHING) {
        readback.Store4(dst + 32, uint4(q.CommittedInstanceIndex(), q.CommittedGeometryIndex(),
                                        q.CommittedPrimitiveIndex(), asuint(q.CommittedRayT())));
        readback.Store(dst + 48, asuint(q.CommittedRayT()));
    }
    if (next) {
        bool extra = q.Proceed();
        readback.Store(dst + 52, uint(extra));
        if (extra) return;
    }
    readback.Store2(dst + 56, uint2(q.CommittedStatus(), asuint(q.CommittedRayT())));
}

#ifdef CALLBACK_WAVE
// Protocol experiment. A bucket contains one ready callback per logical
// lane. The group, including lanes with retired queries, executes every
// barrier. These buckets describe Windows traversal, independently of Gen9.
groupshared uint callback_keys[128];
groupshared uint callback_values[128];
groupshared uint callback_work;
groupshared uint callback_add[2];
groupshared uint callback_exchange[2];
groupshared uint callback_cas[2];

[RootSignature(ROOT)]
[WaveSize(CALLBACK_WAVE)]
[numthreads(128, 1, 1)]
void CallbackRoundsMain(uint3 id : SV_DispatchThreadID, uint lane : SV_GroupIndex) {
    uint dst = id.x * 256;
    for (uint offset = 0; offset < 256; offset += 16) readback.Store4(dst + offset, 0);
    uint wave = lane / 64;
    uint begin = wave * 64;
    if (lane < 2) {
        callback_add[lane] = 0;
        callback_exchange[lane] = 0;
        callback_cas[lane] = 0;
    }
    RayDesc ray = load_ray(id.x * 32);
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> outer;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> child;
    outer.TraceRayInline(scene, RAY_FLAG_NONE, 255, ray);
    uint state = 0; // 0 outer, 1 child, 2 retired
    uint primitive = 0, candidate_t = 0, child_t = 0;
    uint count = 0, round = 0;
    for (;;) {
        if (lane == 0) callback_work = 0;
        GroupMemoryBarrierWithGroupSync();
        bool ready = false;
        if (state == 0) {
            if (outer.Proceed()) {
                // Both authored BLAS primitives are nonopaque triangles.
                primitive = outer.CandidatePrimitiveIndex();
                candidate_t = asuint(outer.CandidateTriangleRayT());
                RayDesc inner = ray;
                inner.Origin.x = (lane & 1u) != 0 ? 2.0 : 0.0;
                inner.TMax = 8.0;
                child.TraceRayInline(scene, RAY_FLAG_NONE, 255, inner);
                state = 1;
            } else {
                state = 2;
            }
        } else if (state == 1) {
            if (!child.Proceed()) {
                child_t = asuint(child.CommittedRayT());
                state = 0;
                ready = true;
            }
        }
        uint key = ready ? 1 + lane + 128 * count : 0;
        callback_keys[lane] = key;
        callback_values[lane] = child_t;
        if (state != 2) InterlockedOr(callback_work, 1);
        GroupMemoryBarrierWithGroupSync();
        if (ready) {
            uint2 mask = 0;
            uint first = 0, selected = 0, shuffled = 0;
            for (uint i = 0; i < 64; ++i) {
                if (callback_keys[begin + i] == 0) continue;
                if (first == 0) first = callback_keys[begin + i];
                if (i < 32) mask.x |= 1u << i;
                else mask.y |= 1u << (i - 32);
                if (i == 40) selected = callback_values[begin + i];
                if (i == ((lane & 63) ^ 32)) shuffled = callback_values[begin + i];
            }
            uint add, exchange, compare;
            InterlockedAdd(callback_add[wave], 1, add);
            InterlockedExchange(callback_exchange[wave], key, exchange);
            InterlockedCompareExchange(callback_cas[wave], 0, key, compare);
            uint address = dst + 32 + min(count, 3u) * 56;
            readback.Store4(address, uint4(round, primitive, candidate_t, child_t));
            readback.Store4(address + 16, uint4(mask, first, selected));
            readback.Store4(address + 32, uint4(shuffled, add, exchange, compare));
            ++count;
        }
        // Every reader and publisher finishes before the next overwrite.
        GroupMemoryBarrierWithGroupSync();
        bool again = callback_work != 0;
        GroupMemoryBarrierWithGroupSync();
        ++round;
        if (!again) break;
    }
    readback.Store4(dst, uint4(count, callback_add[wave], callback_exchange[wave], callback_cas[wave]));
    readback.Store(dst + 16, round);
}
#endif

void vector_at(uint at, float3 value) {
    readback.Store3(at, asuint(value));
}

void matrix_at(uint at, float3x4 value) {
    readback.Store4(at, asuint(value[0]));
    readback.Store4(at + 16, asuint(value[1]));
    readback.Store4(at + 32, asuint(value[2]));
}

#ifdef SEMANTIC_SNAPSHOT
float3 original_object_origin(float3x4 world_to_object, float3 origin) {
    precise float3 object_origin = mul(world_to_object, float4(origin, 1));
    return object_origin;
}
#endif

[RootSignature(ROOT)]
[numthreads(1, 1, 1)]
void OriginMain(uint3 id : SV_DispatchThreadID) {
    uint at = id.x * 36, dst = id.x * 256;
    for (uint offset = 0; offset < 256; offset += 16) readback.Store4(dst + offset, 0);
    RayDesc ray = load_ray(at);
    // The host supplies the exact t for the authored procedural plane.
    float known_hit = asfloat(rays.Load(at + 32));
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 255, ray);
    uint count = 0;
    float retained_t = ray.TMax;
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE) {
            ++count;
            float3x4 candidate_matrix = q.CandidateWorldToObject3x4();
#ifdef SEMANTIC_SNAPSHOT
            float3 candidate_origin = original_object_origin(candidate_matrix, ray.Origin);
#else
            float3 candidate_origin = q.CandidateObjectRayOrigin();
#endif
            vector_at(dst + 4, candidate_origin);
            vector_at(dst + 16, q.CandidateObjectRayDirection());
            matrix_at(dst + 28, candidate_matrix);
            q.CommitProceduralPrimitiveHit(known_hit);
#ifdef SEMANTIC_SNAPSHOT
            vector_at(dst + 228, candidate_origin);
            if (q.CommittedStatus() == COMMITTED_PROCEDURAL_PRIMITIVE_HIT) {
                vector_at(dst + 240, original_object_origin(q.CommittedWorldToObject3x4(), ray.Origin));
                retained_t = known_hit;
                readback.Store(dst + 252, asuint(retained_t));
            }
#else
            vector_at(dst + 228, q.CandidateObjectRayOrigin());
            if (q.CommittedStatus() == COMMITTED_PROCEDURAL_PRIMITIVE_HIT) {
                vector_at(dst + 240, q.CommittedObjectRayOrigin());
                readback.Store(dst + 252, asuint(q.CommittedRayT()));
            }
#endif
        }
    }
    readback.Store(dst, count);
#ifdef SEMANTIC_SNAPSHOT
    readback.Store2(dst + 76, uint2(q.CommittedStatus(), asuint(retained_t)));
    vector_at(dst + 84, ray.Origin);
#else
    readback.Store2(dst + 76, uint2(q.CommittedStatus(), asuint(q.CommittedRayT())));
    vector_at(dst + 84, q.WorldRayOrigin());
#endif
    vector_at(dst + 96, q.WorldRayDirection());
    if (q.CommittedStatus() == COMMITTED_PROCEDURAL_PRIMITIVE_HIT) {
        float3x4 committed_matrix = q.CommittedWorldToObject3x4();
#ifdef SEMANTIC_SNAPSHOT
        vector_at(dst + 108, original_object_origin(committed_matrix, ray.Origin));
#else
        vector_at(dst + 108, q.CommittedObjectRayOrigin());
#endif
        vector_at(dst + 120, q.CommittedObjectRayDirection());
        matrix_at(dst + 132, q.CommittedObjectToWorld3x4());
        matrix_at(dst + 180, committed_matrix);
    }
}

[RootSignature("UAV(u0)")]
[numthreads(1, 1, 1)]
void PredicateMain() {
    readback.Store(0, 0x2468ace0u);
}

cbuffer PredicateValue : register(b0) {
    uint2 predicate_value;
}

[RootSignature("UAV(u0), RootConstants(num32BitConstants=2, b0)")]
[numthreads(1, 1, 1)]
void PredicateMatrixMain() {
    readback.Store2(0, predicate_value);
}

ByteAddressBuffer condition : register(t2);
ByteAddressBuffer copy_source : register(t3);
cbuffer PredicateOperation : register(b1) {
    uint operation;
}

[RootSignature("UAV(u0), SRV(t2, flags=DATA_VOLATILE), SRV(t3), RootConstants(num32BitConstants=1, b1)")]
[numthreads(32, 1, 1)]
void PredicateGpuMain(uint lane : SV_GroupIndex) {
    if (operation == 0) {
        if (lane == 0) {
            uint2 value = condition.Load2(0);
            readback.Store2(0, value);
            readback.Store4(8, uint4(1, 1, 1, uint(!any(value))));
        }
    } else if (operation == 2 || !any(condition.Load2(0))) {
        readback.Store(lane * 4, copy_source.Load(lane * 4));
    }
}

RWTexture2DArray<uint4> texture_target : register(u2);

[RootSignature("UAV(u0), SRV(t2, flags=DATA_VOLATILE), SRV(t3, flags=DATA_VOLATILE), RootConstants(num32BitConstants=1, b1), DescriptorTable(UAV(u2))")]
[numthreads(2, 3, 1)]
void PredicateTextureMain(uint3 lane : SV_GroupThreadID) {
    if (operation == 0) {
        if (!any(lane)) {
            uint2 value = condition.Load2(0);
            readback.Store2(0, value);
            readback.Store4(8, uint4(1, 1, 1, uint(!any(value))));
        }
    } else if (operation == 2 || !any(condition.Load2(0))) {
        uint packed = copy_source.Load((lane.y * 2 + lane.x) * 4);
        texture_target[uint3(lane.xy + 1, 0)] = (packed >> uint4(0, 8, 16, 24)) & 255;
    }
}
