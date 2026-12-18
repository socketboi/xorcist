RWStructuredBuffer<uint> output : register(u0);
groupshared uint2 slots[128];

#ifndef THREADS
#define THREADS 128
#endif

[RootSignature("UAV(u0)")]
[WaveSize(WIDTH)]
[numthreads(64, 1, 1)]
void half_exchange(uint tid : SV_GroupIndex, uint3 group : SV_GroupID) {
    uint value = tid * 3 + group.x;
    uint peer = WaveGetLaneIndex() ^ (WIDTH / 2) ^ (group.x & 7);
    output[group.x * 64 + tid] = WaveReadLaneAt(value, peer);
}

[RootSignature("UAV(u0)")]
[WaveSize(WIDTH)]
[numthreads(64, 1, 1)]
void local_peer(uint tid : SV_GroupIndex, uint3 group : SV_GroupID) {
    uint peer = tid ^ (WIDTH / 2) ^ (group.x & 7);
    output[group.x * 64 + tid] = peer * 3 + group.x;
}

[RootSignature("UAV(u0)")]
[WaveSize(WIDTH)]
[numthreads(128, 1, 1)]
void guarded_lds(uint tid : SV_GroupIndex, uint3 group : SV_GroupID) {
    if (tid < 64) slots[tid ^ 32] = uint2(tid + 1, (tid ^ 63) + group.x);
    GroupMemoryBarrierWithGroupSync();
    uint2 packed = slots[tid & 63];
    output[group.x * 128 + tid] = (packed.x << 16) | packed.y;
}

[RootSignature("UAV(u0)")]
[WaveSize(WIDTH)]
[numthreads(128, 1, 1)]
void group_branch(uint tid : SV_GroupIndex, uint3 group : SV_GroupID) {
    uint value;
    [branch] if (group.x & 1)
        value = WaveActiveMax(tid + group.x);
    else
        value = WaveActiveSum(tid ^ group.x);
    output[group.x * 128 + tid] = value;
}

[RootSignature("UAV(u0)")]
[WaveSize(WIDTH)]
[numthreads(THREADS, 1, 1)]
void cohorts(uint tid : SV_GroupIndex, uint3 group : SV_GroupID) {
    uint key = (tid + group.x) % 3;
    uint iteration = 0;
    [loop] for (;;) {
        uint chosen = WaveReadLaneFirst(key);
        if (key == chosen) {
            uint prefix = WavePrefixCountBits(true);
            output[group.x * THREADS + tid] = (iteration << 16) | (chosen << 8) | prefix;
            return;
        }
        ++iteration;
    }
}

[RootSignature("UAV(u0)")]
[WaveSize(WIDTH)]
[numthreads(128, 1, 1)]
void cohort_ballot(uint tid : SV_GroupIndex, uint3 group : SV_GroupID) {
    uint key = (tid + group.x) % 3;
    uint iteration = 0;
    [loop] for (;;) {
        uint chosen = WaveReadLaneFirst(key);
        bool in_cohort = key == chosen;
        uint4 ballot = WaveActiveBallot(in_cohort);
        if (in_cohort) {
            uint lane = WaveGetLaneIndex();
            uint prior = (1u << (lane & 31)) - 1u;
            uint prefix = lane < 32 ? countbits(ballot.x & prior)
                                   : countbits(ballot.x) + countbits(ballot.y & prior);
            output[group.x * 128 + tid] = (iteration << 16) | (chosen << 8) | prefix;
            return;
        }
        ++iteration;
    }
}
