RWStructuredBuffer<uint> Output : register(u0);
groupshared uint Total;

[numthreads(32, 1, 1)]
void main(uint lane : SV_GroupIndex)
{
    if (lane == 0)
        Total = 0;
    GroupMemoryBarrierWithGroupSync();

    uint value = lane + 1;
    uint waveTotal = WaveActiveSum(value);
    InterlockedAdd(Total, value);
    GroupMemoryBarrierWithGroupSync();

    Output[lane] = Total + waveTotal;
}
