// The Wave32 variant exchanges logical Wave64 state at explicit group joins.
RaytracingAccelerationStructure scene : register(t0);
ByteAddressBuffer inputs : register(t1);
RWByteAddressBuffer output : register(u0);
groupshared uint payloads[64];
groupshared uint predicates[64];
groupshared uint completed;
#ifdef FRONTIER
groupshared uint nested_sums[64];
#endif

uint2 ballot64(bool predicate, uint lane) {
#if HOST_WAVE == 64
    return WaveActiveBallot(predicate).xy;
#else
    predicates[lane] = uint(predicate);
    GroupMemoryBarrierWithGroupSync();
    uint2 mask = 0;
    for (uint bit = 0; bit < 32; ++bit)
        mask |= uint2(predicates[bit], predicates[bit + 32]) << bit;
    GroupMemoryBarrierWithGroupSync();
    return mask;
#endif
}

uint first_lane(uint2 mask) {
    return mask.x ? firstbitlow(mask.x) : 32 + firstbitlow(mask.y);
}

uint last_lane(uint2 mask) {
    return mask.y ? 32 + firstbithigh(mask.y) : firstbithigh(mask.x);
}

bool includes(uint2 mask, uint lane) {
    return ((lane < 32 ? mask.x : mask.y) & (1u << (lane & 31))) != 0;
}

uint read_lane(uint local, uint index) {
#if HOST_WAVE == 64
    return WaveReadLaneAt(local, index);
#else
    return payloads[index];
#endif
}

uint mix(uint digest, uint value) {
    return (digest ^ value) * 16777619u;
}

void partition(uint2 pending, uint payload, uint lane, inout uint digest, inout uint visits, inout uint errors) {
    uint outer_key = payload & 3, inner_key = (payload >> 2) & 3;
    for (uint o = 0; o < 4 && any(pending); ++o) {
        uint owner = first_lane(pending);
        uint key = read_lane(payload, owner) & 3;
        uint2 inner = ballot64(outer_key == key, lane) & pending;
        pending &= ~inner;
        for (uint i = 0; i < 4 && any(inner); ++i) {
            uint first = first_lane(inner);
            uint first_value = read_lane(payload, first);
            uint2 mask = ballot64(inner_key == ((first_value >> 2) & 3), lane) & inner;
            if (!any(mask)) {
                errors |= 8;
                break;
            }
            uint last = last_lane(mask);
            uint shuffled = read_lane(payload, last);
            if (includes(mask, lane)) {
                digest = mix(mix(mix(mix(mix(digest, mask.x), mask.y), first), first_value), shuffled);
                ++visits;
            }
            inner &= ~mask;
        }
        if (any(inner)) errors |= 16;
    }
    if (any(pending)) errors |= 32;
}

[RootSignature("SRV(t0), SRV(t1), UAV(u0)")]
[WaveSize(HOST_WAVE)]
[numthreads(64, 1, 1)]
void WaveMain(uint3 group : SV_GroupID, uint thread : SV_GroupIndex) {
#if HOST_WAVE == 64
    uint lane = WaveGetLaneIndex();
#else
    uint lane = thread;
#endif
    uint row = group.x * 64 + lane;
    uint dst = row * 256;
    uint2 input = inputs.Load2(row * 8);
    uint limit = input.x, payload = input.y;
    payloads[lane] = payload;
#ifdef FRONTIER
    nested_sums[lane] = 0;
#endif
    if (lane == 0) completed = 0;
    GroupMemoryBarrierWithGroupSync();

    RayDesc ray;
    ray.Origin = 0;
    ray.Direction = float3(0, 0, 1);
    ray.TMin = 0;
    ray.TMax = float(limit) + 0.5;
    RayQuery<RAY_FLAG_SKIP_TRIANGLES> query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, 255, ray);
    uint count = 0, seen = 0, sum = 0, errors = 0, callback_visits = 0;
    uint digest = 2166136261u, visits = 0;
    uint2 initial = 0;
#ifdef FRONTIER
    uint frontier_digest = 2166136261u, child_digest = 2166136261u;
    uint nested_visits = 0, nested_sum = 0, nested_queries = 0;
    bool finished = false, drained = false;
    for (uint step = 0; step < 8; ++step) {
        bool candidate = false;
        if (!finished) candidate = query.Proceed();
        finished = !candidate;
        uint2 frontier = ballot64(candidate, lane);
        if (step == 0) initial = frontier;
        if (!any(frontier)) {
            drained = true;
            break;
        }
        uint first_live = read_lane(payload, first_lane(frontier));
        uint peer = read_lane(payload, lane ^ 32);
        frontier_digest = mix(mix(mix(mix(frontier_digest, frontier.x), frontier.y), first_live), peer);
        partition(frontier, payload, lane, digest, visits, errors);
        if (candidate) {
#else
    while (query.Proceed()) {
#endif
        uint primitive = query.CandidatePrimitiveIndex();
        uint physical = WaveGetLaneIndex();
        uint2 active = WaveActiveBallot(true).xy;
        uint first = WaveReadLaneFirst(physical);
        uint next = WaveReadLaneAt(physical, last_lane(active));
        errors |= uint(first != first_lane(active) || next != last_lane(active));
        errors |= uint(query.CandidateType() != CANDIDATE_PROCEDURAL_PRIMITIVE || primitive >= 7);
        // Callback cohorts may differ between widths and traversal steps.
        // Each participating lane must still be selected once by both keys.
        uint key = (payload ^ primitive) & 15;
        uint2 outer = active;
        for (uint o = 0; o < 4 && any(outer); ++o) {
            uint owner = WaveReadLaneAt(key, first_lane(outer));
            // Ballot on the same cohort, then intersect with the logical EXEC
            // mask. A lane-dependent branch around the collective can split it.
            uint2 inner = WaveActiveBallot((key & 3) == (owner & 3)).xy & outer;
            outer &= ~inner;
            for (uint i = 0; i < 4 && any(inner); ++i) {
                uint inner_key = WaveReadLaneAt(key, first_lane(inner));
                uint2 mask = WaveActiveBallot(key == inner_key).xy & inner;
                callback_visits += uint(includes(mask, physical));
                inner &= ~mask;
            }
            if (any(inner)) errors |= 2;
        }
        if (any(outer)) errors |= 4;
        seen |= 1u << (primitive & 31);
        sum += primitive + 1;
        uint previous;
        output.InterlockedAdd(dst + 12, 1, previous);
        errors |= uint(previous != count);
        ++count;
#ifdef FRONTIER
        }
        bool child_live = candidate && (((step ^ (payload >> 4)) & 1) != 0);
        const uint expected_count = (step + (payload >> 7)) % 3 + 1;
        RayQuery<RAY_FLAG_SKIP_TRIANGLES> child;
        if (child_live) {
            ++nested_queries;
            RayDesc child_ray = ray;
            child_ray.TMax = float(expected_count) + 0.5;
            child.TraceRayInline(scene, RAY_FLAG_NONE, 255, child_ray);
        }
        const uint wanted = child_live ? expected_count : 0;
        uint child_seen = 0, children = 0;
        bool child_drained = false;
        for (uint iteration = 0; iteration < 4; ++iteration) {
            bool child_candidate = false;
            if (child_live) child_candidate = child.Proceed();
            child_live = child_candidate;
            uint2 child_mask = ballot64(child_candidate, lane);
            if (!any(child_mask)) {
                child_drained = true;
                break;
            }
            uint child_first = read_lane(payload, first_lane(child_mask));
            uint child_last = read_lane(payload, last_lane(child_mask));
            child_digest = mix(mix(mix(mix(child_digest, child_mask.x), child_mask.y), child_first), child_last);
            if (child_candidate) {
                uint index = child.CandidatePrimitiveIndex();
                child_seen |= 1u << (index & 31);
                uint before;
                InterlockedAdd(nested_sums[lane], index + 1, before);
                if (before != nested_sum) errors |= 64;
                nested_sum += index + 1;
                ++children;
                ++nested_visits;
            }
        }
        if (!child_drained || children != wanted || child_seen != (1u << wanted) - 1)
            errors |= 128;
#endif
    }
#ifdef FRONTIER
    if (!drained) errors |= 256;
#endif

    // Restrict the ray to a single box so the committed distance and
    // primitive are independent of candidate visitation order.
    ray.TMin = limit ? float(limit) - 0.25 : 0;
    RayQuery<RAY_FLAG_SKIP_TRIANGLES> hit;
    hit.TraceRayInline(scene, RAY_FLAG_NONE, 255, ray);
    uint commits = 0;
    while (hit.Proceed()) {
        hit.CommitProceduralPrimitiveHit(float(hit.CandidatePrimitiveIndex() + 1));
        ++commits;
    }

    InterlockedAdd(completed, count);
    GroupMemoryBarrierWithGroupSync();

    // At this join the logical EXEC mask is data. Every thread reaches each
    // ballot and LDS barrier, including lanes with no callbacks.
#ifndef FRONTIER
    for (uint step = 0; step < 7; ++step) {
        uint2 pending = ballot64(count > step, lane);
        if (step == 0) initial = pending;
        partition(pending, payload, lane, digest, visits, errors);
    }
#endif
    output.Store3(dst, uint3(count, seen, sum));
    output.Store4(dst + 16, uint4(errors, digest, visits, completed));
    output.Store4(dst + 32, uint4(initial, WaveGetLaneCount(), query.CommittedStatus()));
    output.Store2(dst + 48, uint2(asuint(query.CommittedRayT()), payloads[lane ^ 32]));
    uint status = hit.CommittedStatus();
    uint primitive = status == COMMITTED_PROCEDURAL_PRIMITIVE_HIT ? hit.CommittedPrimitiveIndex() : ~0u;
    output.Store4(dst + 56, uint4(callback_visits, commits, status, asuint(hit.CommittedRayT())));
    output.Store(dst + 72, primitive);
#ifdef FRONTIER
    output.Store4(dst + 76, uint4(frontier_digest, nested_queries, nested_visits, nested_sum));
    output.Store2(dst + 92, uint2(nested_sums[lane ^ 32], child_digest));
#endif
}
