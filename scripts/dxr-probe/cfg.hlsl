RaytracingAccelerationStructure scene : register(t0);
ByteAddressBuffer inputs : register(t1);
RWByteAddressBuffer output : register(u0);
groupshared uint keys[64];
#if CFG_MODE == 1
groupshared uint predicates[64];
#elif CFG_MODE == 2
groupshared uint zero_leader;
groupshared uint2 half_masks[2];
#endif
groupshared uint effects[64];

struct Lane {
    uint pc, index, dst, limit, payload, bank;
    uint parent_count, child_calls, child_visits, local_visits;
    uint total, returned, digest, visits, invalid;
};

uint2 cohort(Lane lane, bool ready) {
#if CFG_MODE == 0
    return WaveActiveBallot(ready).xy;
#elif CFG_MODE == 1
    predicates[lane.index] = uint(ready);
    GroupMemoryBarrierWithGroupSync();
    uint2 mask = 0;
    for (uint bit = 0; bit < 32; ++bit)
        mask |= uint2(predicates[bit], predicates[bit + 32]) << bit;
    GroupMemoryBarrierWithGroupSync();
    return mask;
#else
    // Reduce bits named by logical lane, even if the implementation assigns
    // physical waves to non-contiguous group indices.
    uint bit = (1u << (lane.index & 31)) * uint(ready);
    uint lo = WaveActiveBitOr(lane.index < 32 ? bit : 0);
    uint hi = WaveActiveBitOr(lane.index >= 32 ? bit : 0);
    if (WaveIsFirstLane()) half_masks[lane.bank] = uint2(lo, hi);
    GroupMemoryBarrierWithGroupSync();
    uint2 mask = half_masks[0] | half_masks[1];
    GroupMemoryBarrierWithGroupSync();
    return mask;
#endif
}

uint first_of(uint2 mask) {
    return mask.x ? firstbitlow(mask.x) : 32 + firstbitlow(mask.y);
}

uint last_of(uint2 mask) {
    return mask.y ? 32 + firstbithigh(mask.y) : firstbithigh(mask.x);
}

uint mix(uint digest, uint value) {
    return (digest ^ value) * 16777619u;
}

void track_cohort(inout Lane lane, uint2 pending, bool active) {
    // Both branches operate on logical masks. Every collective is reached
    // by the entire physical wave or by both halves at a group-uniform join.
    for (uint outer = 0; outer < 4 && any(pending); ++outer) {
        uint key = keys[first_of(pending)] & 3;
        uint2 inner = cohort(lane, (lane.payload & 3) == key) & pending;
        pending &= ~inner;
        for (uint step = 0; step < 4 && any(inner); ++step) {
            uint first = keys[first_of(inner)];
            uint2 mask = cohort(lane, (lane.payload & 15) == (first & 15)) & inner;
            if (!any(mask)) {
                lane.invalid |= 1;
                break;
            }
            if (active && (lane.payload & 15) == (first & 15)) {
                lane.digest = mix(mix(mix(mix(lane.digest, mask.x), mask.y), first), keys[last_of(mask)]);
                ++lane.visits;
            }
            inner &= ~mask;
        }
        if (any(inner)) lane.invalid |= 2;
    }
    if (any(pending)) lane.invalid |= 4;
}

RayDesc ray_for(uint limit) {
    RayDesc ray;
    ray.Origin = 0;
    ray.Direction = float3(0, 0, 1);
    ray.TMin = 0;
    ray.TMax = float(limit) + 0.5;
    return ray;
}

void effect(inout Lane lane, uint delta) {
    uint previous;
    output.InterlockedAdd(lane.dst + 12, delta, previous);
    if (previous != lane.total) lane.invalid |= 8;
    lane.total += delta;
    lane.returned = mix(lane.returned, previous);
}

void block_parent(inout Lane lane, inout RayQuery<RAY_FLAG_SKIP_TRIANGLES> parent,
                  inout RayQuery<RAY_FLAG_SKIP_TRIANGLES> child, uint split, uint done) {
    if (parent.Proceed()) {
        if (parent.CandidateType() != CANDIDATE_PROCEDURAL_PRIMITIVE) lane.invalid |= 16;
        lane.parent_count += 1;
        lane.pc = split;
    } else {
        lane.pc = done;
    }
}

void block_split(inout Lane lane, uint left, uint right) {
    lane.pc = ((lane.payload ^ lane.parent_count) & 1) != 0 ? right : left;
}

void block_left(inout Lane lane, uint join) {
    effect(lane, 3);
    ++lane.local_visits;
    lane.pc = join;
}

void block_right(inout Lane lane, uint child_start) {
    effect(lane, 7);
    lane.pc = child_start;
}

void block_child_start(inout Lane lane, inout RayQuery<RAY_FLAG_SKIP_TRIANGLES> parent,
                       inout RayQuery<RAY_FLAG_SKIP_TRIANGLES> child, uint step) {
    child.TraceRayInline(scene, RAY_FLAG_NONE, 255, ray_for((lane.parent_count + (lane.payload >> 4)) % 3 + 1));
    ++lane.child_calls;
    lane.pc = step;
}

void block_child_step(inout Lane lane, inout RayQuery<RAY_FLAG_SKIP_TRIANGLES> parent,
                      inout RayQuery<RAY_FLAG_SKIP_TRIANGLES> child, uint accept, uint join) {
    lane.pc = child.Proceed() ? accept : join;
}

void block_child_effect(inout Lane lane, uint step) {
    ++lane.child_visits;
    effect(lane, 11);
    lane.pc = step;
}

void block_join(inout Lane lane, inout RayQuery<RAY_FLAG_SKIP_TRIANGLES> parent,
                inout RayQuery<RAY_FLAG_SKIP_TRIANGLES> child, uint next, uint done) {
    if (lane.parent_count >= ((lane.payload >> 8) & 7) + 1) {
        parent.Abort();
        lane.pc = done;
    } else {
        lane.pc = next;
    }
}

#include "cfg-schedule.hlsli"

[RootSignature("SRV(t0), SRV(t1), UAV(u0)")]
[WaveSize(HOST_WAVE)]
[numthreads(64, 1, 1)]
void CfgMain(uint3 group : SV_GroupID, uint thread : SV_GroupIndex) {
    Lane lane = (Lane)0;
#if CFG_MODE == 0
    lane.index = WaveGetLaneIndex();
#else
    lane.index = thread;
#endif
    uint row = group.x * 64 + lane.index;
    lane.dst = row * 256;
    uint2 input = inputs.Load2(row * 8);
    lane.limit = input.x;
    lane.payload = input.y;
    lane.digest = 2166136261u;
    lane.pc = PC_PARENT;
    keys[lane.index] = lane.payload;
#if CFG_MODE == 2
    uint leader = WaveReadLaneFirst(lane.index);
    if (lane.index == 0) zero_leader = leader;
#endif
    GroupMemoryBarrierWithGroupSync();
#if CFG_MODE == 2
    lane.bank = uint(leader != zero_leader);
#endif

    RayQuery<RAY_FLAG_SKIP_TRIANGLES> parent, child;
    parent.TraceRayInline(scene, RAY_FLAG_NONE, 255, ray_for(lane.limit));
    for (uint round = 0; round < ROUND_LIMIT; ++round) {
        if (!any(cohort(lane, lane.pc != PC_EXIT))) break;
        execute_step(lane, parent, child);
    }
    if (lane.pc != PC_EXIT) lane.invalid |= 32;
    effects[lane.index] = lane.total;
    GroupMemoryBarrierWithGroupSync();
    output.Store3(lane.dst, uint3(lane.parent_count, lane.child_calls, lane.child_visits));
    output.Store4(lane.dst + 16, uint4(lane.invalid, lane.digest, lane.returned, effects[lane.index ^ 32]));
    output.Store4(lane.dst + 32, uint4(lane.visits, lane.local_visits, WaveGetLaneCount(), parent.CommittedStatus()));
}
