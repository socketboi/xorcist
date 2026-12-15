// The Z-X equations apply to a texel. Its depth words or stencil
// bytes are consecutive at each computed address.
cbuffer Layout : register(b0) {
    uint width;
    uint height;
    uint depthBlockWidth;
    uint depthBlockHeight;
    uint depthBlocksPerRow;
    uint stencilBlockWidth;
    uint stencilBlockHeight;
    uint stencilBlocksPerRow;
    uint planes;
#ifdef IMPORT_SAMPLES
    uint stencilBit;
#endif
};
ByteAddressBuffer equations : register(t2);

uint address(uint2 pixel, uint2 blockSize, uint blocksPerRow, uint tableOffset) {
    uint2 block = pixel / blockSize;
    uint low = 0;
    for (uint bit = 0; bit < 16; ++bit) {
        uint2 mask = equations.Load2(tableOffset + bit * 8);
        low |= (countbits((mask.x & pixel.x) ^ (mask.y & pixel.y)) & 1) << bit;
    }
    return ((block.y * blocksPerRow + block.x) << 16) | low;
}

uint depthAddress(uint2 pixel) {
    return address(pixel, uint2(depthBlockWidth, depthBlockHeight), depthBlocksPerRow, 0);
}

uint stencilAddress(uint2 pixel) {
    return address(pixel, uint2(stencilBlockWidth, stencilBlockHeight), stencilBlocksPerRow, 128);
}

#ifdef IMPORT_SAMPLES
#define RS "RootConstants(num32BitConstants=10,b0), SRV(t0), SRV(t1), SRV(t2)"
ByteAddressBuffer depthBytes : register(t0);
ByteAddressBuffer stencilBytes : register(t1);

uint loadStencil(uint2 pixel, uint sample) {
    uint at = stencilAddress(pixel) + sample;
    return (stencilBytes.Load(at & ~3u) >> ((at & 3) * 8)) & 255;
}

[RootSignature(RS)]
float4 vertex(uint id : SV_VertexID) : SV_Position {
    float2 corner = float2((id << 1) & 2, id & 2);
    return float4(corner * float2(2, -2) + float2(-1, 1), 0, 1);
}

struct DepthStencil {
    float depth : SV_Depth;
    uint stencil : SV_StencilRef;
};

[RootSignature(RS)]
DepthStencil seed(float4 position : SV_Position, uint sample : SV_SampleIndex) {
    uint2 pixel = uint2(position.xy);
    DepthStencil result;
    result.depth = 0;
    result.stencil = 0;
    if ((planes & 1) != 0)
        result.depth = asfloat(depthBytes.Load(depthAddress(pixel) + sample * 4));
    if ((planes & 2) != 0)
        result.stencil = loadStencil(pixel, sample);
    return result;
}

[RootSignature(RS)]
float seed_depth(float4 position : SV_Position, uint sample : SV_SampleIndex) : SV_Depth {
    return asfloat(depthBytes.Load(depthAddress(uint2(position.xy)) + sample * 4));
}

[RootSignature(RS)]
void seed_stencil_bit(float4 position : SV_Position, uint sample : SV_SampleIndex) {
    if ((loadStencil(uint2(position.xy), sample) & stencilBit) == 0)
        discard;
}
#else
#define RS "RootConstants(num32BitConstants=9,b0), DescriptorTable(SRV(t0,numDescriptors=2)), SRV(t2), UAV(u0), UAV(u1)"
Texture2DMS<float, SAMPLES> depthPlane : register(t0);
Texture2DMS<uint2, SAMPLES> stencilPlane : register(t1);
RWByteAddressBuffer depthBytes : register(u0);
RWByteAddressBuffer stencilBytes : register(u1);

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void publish(uint2 pixel : SV_DispatchThreadID) {
    if (pixel.x >= width || pixel.y >= height) return;
    if ((planes & 1) != 0) {
#if SAMPLES == 2
        uint at = depthAddress(pixel);
        depthBytes.Store2(at, uint2(asuint(depthPlane.Load(pixel, 0)), asuint(depthPlane.Load(pixel, 1))));
#else
        [unroll] for (uint group = 0; group < SAMPLES / 4; ++group) {
            uint4 samples;
            [unroll] for (uint sample = 0; sample < 4; ++sample)
                samples[sample] = asuint(depthPlane.Load(pixel, group * 4 + sample));
            depthBytes.Store4(depthAddress(pixel) + group * 16, samples);
        }
#endif
    }
    if ((planes & 2) != 0) {
        uint at = stencilAddress(pixel);
#if SAMPLES == 2
        // Two pixels may share a dword. The other half can also be padding.
        uint shift = (at & 3) * 8;
        uint2 samples = uint2(stencilPlane.Load(pixel, 0).g, stencilPlane.Load(pixel, 1).g) & 255;
        uint mask = 0xffffu << shift;
        uint packed = (samples.x | (samples.y << 8)) << shift;
        uint previous;
        stencilBytes.InterlockedAnd(at & ~3u, ~mask, previous);
        stencilBytes.InterlockedOr(at & ~3u, packed, previous);
#else
        [unroll] for (uint group = 0; group < SAMPLES / 4; ++group) {
            uint packed = 0;
            [unroll] for (uint sample = 0; sample < 4; ++sample)
                packed |= (stencilPlane.Load(pixel, group * 4 + sample).g & 255) << (sample * 8);
            stencilBytes.Store(at + group * 4, packed);
        }
#endif
    }
}
#endif
