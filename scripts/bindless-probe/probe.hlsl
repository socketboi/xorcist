StructuredBuffer<uint> requests : register(t0);
StructuredBuffer<uint4> views : register(t1);
RWStructuredBuffer<uint> results : register(u0);
cbuffer DispatchInfo : register(b0) { uint generation; uint entryCount; };

#define PROBE_ROOT "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED),SRV(t0),SRV(t1),UAV(u0),RootConstants(num32BitConstants=2,b0)"

[RootSignature(PROBE_ROOT)]
[numthreads(32, 1, 1)]
void Produce(uint lane : SV_GroupIndex) {
    const uint keys[5] = {13, 999999, 195, 4567, 300123};
    results[lane] = keys[lane % 5];
}

[RootSignature(PROBE_ROOT)]
[numthreads(32, 1, 1)]
void main(uint lane : SV_GroupIndex) {
    uint index = requests[lane];
    uint first = 0;
    uint end = entryCount;
    while (first < end) {
        uint middle = first + (end - first) / 2;
        if (views[middle].x < index) {
            first = middle + 1;
        } else {
            end = middle;
        }
    }
    if (first >= entryCount) {
        results[lane] = 0xffffffff;
        return;
    }
    uint4 view = views[first];
    if (view.x != index || view.y >= 4 || view.z != 3 || view.w != generation) {
        results[lane] = 0xffffffff;
        return;
    }
    Texture2D<uint> data = ResourceDescriptorHeap[NonUniformResourceIndex(view.y)];
    results[lane] = data.Load(int3(lane, 0, 0));
}
