cbuffer Selection : register(b0) {
    uint descriptor_index;
};

RWByteAddressBuffer Results : register(u0);
SamplerState Filter : register(s0);

#if PROBE_ATTENUATION
#define PROBE_SAMPLER "StaticSampler(s0,filter=FILTER_MIN_MAG_MIP_LINEAR,addressU=TEXTURE_ADDRESS_WRAP," \
    "addressV=TEXTURE_ADDRESS_WRAP,addressW=TEXTURE_ADDRESS_WRAP,maxLOD=12," \
    "comparisonFunc=COMPARISON_NEVER,borderColor=STATIC_BORDER_COLOR_TRANSPARENT_BLACK)"
#else
#define PROBE_SAMPLER "StaticSampler(s0,filter=FILTER_MIN_MAG_MIP_POINT,addressU=TEXTURE_ADDRESS_CLAMP," \
    "addressV=TEXTURE_ADDRESS_CLAMP,addressW=TEXTURE_ADDRESS_CLAMP)"
#endif

float3 direction_for_face(uint face, float2 uv) {
    float2 st = 2 * uv - 1;
    switch (face) {
        case 0: return float3(1, -st.y, -st.x);
        case 1: return float3(-1, -st.y, st.x);
        case 2: return float3(st.x, 1, st.y);
        case 3: return float3(st.x, -1, -st.y);
        case 4: return float3(st.x, -st.y, 1);
        default: return float3(-st.x, -st.y, -1);
    }
}

[RootSignature("RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED),"
    "RootConstants(num32BitConstants=1,b0), UAV(u0)," PROBE_SAMPLER)]
[numthreads(32, 1, 1)]
void main(uint lane : SV_GroupIndex) {
    if (lane >= 24) return;
    uint face = lane % 6;
    float lod = (lane / 6) & 1;
#if PROBE_ATTENUATION
    // Both mip levels stay inside the selected face. Distinct fractional
    // levels and UVs make the filter and coordinates observable.
    lod = 0.25 + 0.5 * lod;
    float2 uv = lane < 12 ? float2(0.375, 0.625) : float2(0.625, 0.375);
#else
    float2 uv = lane < 12 ? float2(0.22, 0.72) : float2(0.72, 0.22);
#endif
#if PROBE_CUBE
    TextureCube<float4> image = ResourceDescriptorHeap[descriptor_index];
    float4 rgba = image.SampleLevel(Filter, direction_for_face(face, uv), lod);
#else
    Texture2D<float4> image = ResourceDescriptorHeap[descriptor_index];
    float4 rgba = image.SampleLevel(Filter, uv, lod);
#endif
    Results.Store4(lane * 16, asuint(rgba));
}
