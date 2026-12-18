RWStructuredBuffer<uint> output : register(u0);
groupshared uint2 slots[128];

[RootSignature("UAV(u0)")]
[WaveSize(WIDTH)]
[numthreads(128, 1, 1)]
void lds(uint tid : SV_GroupIndex, uint3 group : SV_GroupID) {
    slots[tid ^ 32] = uint2(tid, tid + 128);
    GroupMemoryBarrierWithGroupSync();
    uint2 value = slots[tid];
    output[group.x * 128 + tid] = (value.x << 16) | value.y;
}

[RootSignature("UAV(u0)")]
[WaveSize(WIDTH)]
[numthreads(128, 1, 1)]
void collective(uint tid : SV_GroupIndex, uint3 group : SV_GroupID) {
    bool active = ((tid + group.x) % 3) != 0;
    uint4 mask = WaveActiveBallot(active);
    uint prefix = WavePrefixCountBits(active);
    uint total = WaveActiveCountBits(active);
    output[group.x * 128 + tid] = prefix | (total << 8) | (countbits(mask.y) << 16);
}

[RootSignature("UAV(u0)")]
[WaveSize(WIDTH)]
[numthreads(128, 1, 1)]
void control(uint tid : SV_GroupIndex, uint3 group : SV_GroupID) {
    uint state = tid + 1;
    uint passes = (state ^ group.x) & 7;
    for (uint i = 0; i < passes; ++i) {
        uint step = state ^ (i + group.x);
        if ((step & 1) != 0) state += step | 3;
        else state ^= (step << 2) + 1;
    }
    output[group.x * 128 + tid] = WaveActiveSum(state);
}
