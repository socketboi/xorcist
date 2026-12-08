Texture2D<float> depthSource : register(t0);
Texture2D<uint> integerSource : register(t1);
RWTexture2D<float> floatTwin : register(u1);
RWTexture2D<uint> integerTwin : register(u2);
RWByteAddressBuffer observed : register(u0);
cbuffer Operands : register(b0) { uint multiplier; }

[RootSignature("UAV(u0), DescriptorTable(SRV(t0, numDescriptors=2), UAV(u1, numDescriptors=2)), RootConstants(num32BitConstants=1,b0)")]
[numthreads(8, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    const int3 p = int3(id.xy, 0);
    const float depth = depthSource.Load(p);
    const uint integer = integerSource.Load(p);
    const float product = depth * asfloat(multiplier);
    observed.Store3(id.x * 12, uint3(asuint(depth), integer, asuint(product)));
    floatTwin[id.xy] = depth;
    integerTwin[id.xy] = integer;
}
