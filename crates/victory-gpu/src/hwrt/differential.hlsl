// Synthetic DXR fixture. Candidate order is observable only through sets and
// permutation-invariant totals. Each lane owns its RayQuery across Proceed calls.
RaytracingAccelerationStructure scene : register(t0);
ByteAddressBuffer rays : register(t1);
ByteAddressBuffer vertices : register(t2);
RWByteAddressBuffer results : register(u0);

groupshared uint callbacks;
groupshared uint lane_masks[64];

uint first_wave_lane(uint4 mask) {
    return mask.x != 0 ? firstbitlow(mask.x) : 32 + firstbitlow(mask.y);
}

// Each lane's traversal can end at a different time. The waterfall starts at
// the explicit reconvergence point, and revisits a lane only for its own bits.
uint2 partition_candidates(uint lane, uint bits, uint group_bits) {
    uint processed = 0, iterations = 0, errors = 0;
#if HOST_WAVE == 64
    uint remaining = bits;
    while (WaveActiveAnyTrue(remaining != 0) && iterations < 32) {
        uint leader = first_wave_lane(WaveActiveBallot(remaining != 0));
        uint instance = firstbitlow(WaveReadLaneAt(remaining, leader)) / 8;
        uint inner = remaining & (0xffu << (instance * 8));
        while (WaveActiveAnyTrue(inner != 0) && iterations < 32) {
            uint first = first_wave_lane(WaveActiveBallot(inner != 0));
            uint item = 1u << firstbitlow(WaveReadLaneAt(inner, first));
            bool participates = (inner & item) != 0;
            uint chosen_lane = first_wave_lane(WaveActiveBallot(participates));
            uint shuffled = WaveReadLaneAt(lane, chosen_lane);
            if (participates) {
                uint first_active = WaveReadLaneFirst(lane);
                errors += uint(first_active != chosen_lane) + 2 * uint(shuffled != chosen_lane);
                processed |= item;
                inner &= ~item;
                remaining &= ~item;
            }
            ++iterations;
        }
    }
#else
    // Both halves published their bits before entering this interval. Scan the
    // same nested instance/primitive partitions with no wait inside a callback.
    for (uint instance = 0; instance < 4; ++instance) {
        uint inner = group_bits & (0xffu << (instance * 8));
        while (inner != 0) {
            uint item = 1u << firstbitlow(inner);
            uint first = 0;
            while (first < 64) {
                if (lane_masks[first] & item) break;
                ++first;
            }
            if (first == 64) ++errors;
            processed |= bits & item;
            inner &= ~item;
            ++iterations;
        }
    }
#endif
    return uint2(processed, iterations | (errors << 16));
}

bool procedural_t(float3 origin, float3 direction, uint primitive, out float hit) {
    float3 lower = float3(-0.75, -0.75, 2 * primitive);
    float3 upper = lower + float3(1.5, 1.5, 0.5);
    float enter = -1e20, leave = 1e20;
    for (uint axis = 0; axis < 3; ++axis) {
        if (direction[axis] == 0) {
            if (origin[axis] < lower[axis] || origin[axis] > upper[axis]) {
                hit = 0;
                return false;
            }
        } else {
            float2 endpoints = (float2(lower[axis], upper[axis]) - origin[axis]) / direction[axis];
            enter = max(enter, min(endpoints.x, endpoints.y));
            leave = min(leave, max(endpoints.x, endpoints.y));
        }
    }
    // The test primitive is inside its bounds, at the entry plus one eighth.
    hit = enter + 0.125;
    return hit <= leave;
}

[RootSignature("SRV(t0), SRV(t1), SRV(t2), UAV(u0)")]
#if HOST_WAVE
[WaveSize(HOST_WAVE)]
#endif
[numthreads(64, 1, 1)]
void main(uint thread : SV_GroupIndex, uint3 group : SV_GroupID) {
#if HOST_WAVE == 64
    const uint lane = WaveGetLaneIndex();
#else
    const uint lane = thread;
#endif
    if (lane == 0) callbacks = 0;
    GroupMemoryBarrierWithGroupSync();
    uint input_at = (group.x * 64 + lane) * 48;
    float4 origin_min = asfloat(rays.Load4(input_at));
    float4 direction_max = asfloat(rays.Load4(input_at + 16));
    uint3 config = rays.Load3(input_at + 32);
    RayDesc ray;
    ray.Origin = origin_min.xyz;
    ray.TMin = origin_min.w;
    ray.Direction = direction_max.xyz;
    ray.TMax = direction_max.w;
    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(scene, config.x, config.y, ray);

    uint traversed = 0, bits = 0, visits = 0, tickets = 0;
    float4 procedural_probe = 0;
    while (query.Proceed()) {
        bool triangle_candidate = query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE;
        uint instance = query.CandidateInstanceIndex();
        uint geometry = query.CandidateGeometryIndex();
        uint primitive = query.CandidatePrimitiveIndex();
        uint bit = 1u << (instance * 8 + geometry * 2 + primitive);
        traversed |= bit;
        float hit;
        if (triangle_candidate) {
            hit = query.CandidateTriangleRayT();
        } else {
            float3 origin = query.CandidateObjectRayOrigin();
            float3 direction = query.CandidateObjectRayDirection();
            bool intersects = procedural_t(origin, direction, primitive, hit);
            float current_max = query.CommittedRayT();
            procedural_probe = float4(hit, current_max, origin.z, direction.z);
            if (!intersects || hit < ray.TMin || hit > current_max) continue;
        }
        bits |= bit;
        ++visits;
        uint ticket;
        InterlockedAdd(callbacks, 1, ticket);
        tickets += ticket;
        if (config.z == 1 || (config.z == 2 && hit < 3.5)) continue;
        if (triangle_candidate) query.CommitNonOpaqueTriangleHit();
        else query.CommitProceduralPrimitiveHit(hit);
    }

    lane_masks[lane] = bits;
    GroupMemoryBarrierWithGroupSync();
    uint group_bits = 0;
    for (uint i = 0; i < 64; ++i) group_bits |= lane_masks[i];
    uint2 partition = partition_candidates(lane, bits, group_bits);

    uint status = query.CommittedStatus();
    uint4 ids = uint4(status, 0, 0, 0);
    float4 attributes = 0;
    float4 object_ray = 0;
    float4 normal = 0;
    if (status != COMMITTED_NOTHING) {
        uint geometry = query.CommittedGeometryIndex();
        uint primitive = query.CommittedPrimitiveIndex();
        ids = uint4(status, query.CommittedInstanceID(), geometry, primitive);
        attributes.x = query.CommittedRayT();
        object_ray = float4(query.CommittedObjectRayOrigin(), query.CommittedObjectRayDirection().z);
        if (status == COMMITTED_TRIANGLE_HIT) {
            attributes.yz = query.CommittedTriangleBarycentrics();
            attributes.w = query.CommittedTriangleFrontFace() ? 1 : 0;
            float3x4 matrix = query.CommittedObjectToWorld3x4();
            uint offset = (geometry * 3 + primitive) * 36;
            float3 a = mul(matrix, float4(asfloat(vertices.Load3(offset)), 1));
            float3 b = mul(matrix, float4(asfloat(vertices.Load3(offset + 12)), 1));
            float3 c = mul(matrix, float4(asfloat(vertices.Load3(offset + 24)), 1));
            normal.xyz = normalize(cross(b - a, c - a));
        }
    }

    uint output_at = (group.x * 64 + lane) * 112;
    results.Store4(output_at, ids);
    results.Store4(output_at + 16, asuint(attributes));
    results.Store4(output_at + 32, asuint(object_ray));
    results.Store4(output_at + 48, uint4(asuint(normal.xyz), traversed));
    results.Store4(output_at + 64, uint4(bits, visits, tickets, callbacks));
    results.Store4(output_at + 80, uint4(group_bits, WaveGetLaneCount(), partition.x, partition.y));
    results.Store4(output_at + 96, asuint(procedural_probe));
}
