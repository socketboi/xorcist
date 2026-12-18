// Sample the original Gen9 desktop XG layout and tiled copy implementations.
#include <xg_xs.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace {
using Computer = std::unique_ptr<XGTextureAddressComputer, void(*)(XGTextureAddressComputer*)>;

void require(bool ok, const char* operation) {
    if (!ok) {
        std::fprintf(stderr, "XG oracle failed: %s\n", operation);
        std::exit(1);
    }
}

Computer create(const XG_TEXTURE2D_DESC& desc, XG_RESOURCE_LAYOUT& layout) {
    XGTextureAddressComputer* raw = nullptr;
    require(SUCCEEDED(XGCreateTexture2DComputer(&desc, &raw)) && raw, "XGCreateTexture2DComputer");
    Computer computer(raw, [](auto* p) { p->Release(); });
    require(SUCCEEDED(computer->GetResourceLayout(&layout)), "GetResourceLayout");
    return computer;
}

XG_TEXTURE2D_DESC descriptor(UINT width, UINT height, UINT slices, UINT mips, XG_FORMAT format) {
    const bool depth = format == XG_FORMAT_D32_FLOAT || format == XG_FORMAT_D32_FLOAT_S8X24_UINT;
    XG_TEXTURE2D_DESC desc{};
    desc.Width = width;
    desc.Height = height;
    desc.ArraySize = slices;
    desc.MipLevels = mips;
    desc.Format = format;
    desc.SampleDesc.Count = 1;
    desc.BindFlags = depth ? XG_BIND_DEPTH_STENCIL : XG_BIND_SHADER_RESOURCE;
    desc.SwizzleMode = depth ? XG_SWIZZLE_MODE_64KB_Z_X : XG_SWIZZLE_MODE_64KB_S_X;
    return desc;
}

void htile(std::FILE* out, XG_HARDWARE_VERSION hardware) {
    for (auto format : {XG_FORMAT_D32_FLOAT, XG_FORMAT_D32_FLOAT_S8X24_UINT}) {
        for (auto width : {63u, 511u, 512u, 513u, 1023u, 1024u, 1025u}) {
            for (auto height : {63u, 512u, 1025u}) {
                for (auto arrays : {1u, 3u}) {
                    for (auto mips : {1u, 3u}) {
                        const auto desc = descriptor(width, height, arrays, mips, format);
                        XG_RESOURCE_LAYOUT layout{};
                        const auto computer = create(desc, layout);
                        for (UINT i = 0; i < layout.Planes; ++i) {
                            const auto& p = layout.Plane[i];
                            const auto& m = p.MipLayout[0];
                            std::fprintf(out, "%u,%u,%u,%u,%u,%u,1,%u,%llu,%llu,%llu,%llu,%u,%u,%u,%llu,%llu,%u,%u,%llu,%llu,%llu,%u\n",
                                unsigned(hardware), width, height, arrays, unsigned(format), mips,
                                unsigned(p.Usage), p.BaseOffsetBytes, p.SizeBytes, p.BaseAlignmentBytes, p.SliceSizeBytes,
                                p.BytesPerElement, p.StandardMipCount, p.MipTailMipCount, layout.SizeBytes,
                                layout.BaseAlignmentBytes, layout.Planes, i, m.SizeBytes, m.OffsetBytes, m.Slice2DSizeBytes, m.AlignmentBytes);
                        }
                    }
                }
            }
        }
    }
}

void copy(std::FILE* out, XG_HARDWARE_VERSION hardware) {
    for (const auto& desc : {descriptor(257, 129, 2, 1, XG_FORMAT_D32_FLOAT),
                            descriptor(257, 129, 2, 1, XG_FORMAT_D32_FLOAT_S8X24_UINT),
                            descriptor(129, 65, 2, 3, XG_FORMAT_R8G8B8A8_UINT)}) {
        XG_RESOURCE_LAYOUT layout{};
        const auto computer = create(desc, layout);
        std::fprintf(out, "case=xg261000 hw=%u dim=2 width=%u height=%u mips=%u slices=%u bind=%u format=%u swizzle=%u bytes=%llu\n",
            unsigned(hardware), desc.Width, desc.Height, desc.MipLevels, desc.ArraySize, desc.BindFlags,
            unsigned(desc.Format), unsigned(desc.SwizzleMode), layout.SizeBytes);
        for (UINT i = 0; i < layout.Planes; ++i) {
            const auto& p = layout.Plane[i];
            if (p.Usage != XG_PLANE_USAGE_DEFAULT && p.Usage != XG_PLANE_USAGE_DEPTH && p.Usage != XG_PLANE_USAGE_STENCIL)
                continue;
            for (UINT mip = 0; mip < desc.MipLevels; ++mip) {
                const auto& m = p.MipLayout[mip];
                const auto bpe = p.BytesPerElement;
                const auto row = m.WidthElements * bpe;
                const auto size = row * m.HeightElements;
                for (UINT slice = 0; slice < desc.ArraySize; ++slice) {
                    const UINT subresource = mip + slice * desc.MipLevels;
                    for (const auto& xy : {std::array<UINT, 2>{0, 0}, {m.WidthElements / 2, m.HeightElements / 2},
                                           {m.WidthElements - 1, m.HeightElements - 1}}) {
                        const auto [x, y] = xy;
                        std::vector<std::uint8_t> linear(size), tiled(layout.SizeBytes), readback(size);
                        const auto at = y * row + x * bpe;
                        for (UINT byte = 0; byte < bpe; ++byte) linear[at + byte] = std::uint8_t(0xa1 + byte);
                        const auto into = computer->CopyIntoSubresource(tiled.data(), i, subresource, linear.data(), row, size);
                        const auto from = computer->CopyFromSubresource(readback.data(), i, subresource, 0, tiled.data(), row, size);
                        require(SUCCEEDED(into) && SUCCEEDED(from), "XG copy calls");
                        if (linear != readback) {
                            std::fprintf(stderr, "hardware=%u format=%u plane=%u usage=%u mip=%u slice=%u x=%u y=%u into=%08x from=%08x row=%u size=%u\n",
                                unsigned(hardware), unsigned(desc.Format), i, unsigned(p.Usage), mip, slice, x, y, unsigned(into), unsigned(from), row, size);
                            const auto mismatch = std::mismatch(linear.begin(), linear.end(), readback.begin());
                            if (mismatch.first != linear.end()) std::fprintf(stderr, "mismatch at %zu: %u != %u\n",
                                size_t(mismatch.first - linear.begin()), unsigned(*mismatch.first), unsigned(*mismatch.second));
                        }
                        const auto changed = std::find_if(tiled.begin(), tiled.end(), [](auto byte) { return byte != 0; }) - tiled.begin();
                        const auto bytes = std::count_if(tiled.begin(), tiled.end(), [](auto byte) { return byte != 0; });
                        require(bytes == bpe, "unique XG copy marker");
                        const auto forward = computer->GetTexelElementOffsetBytes(i, mip, x, y, slice, 0, nullptr);
                        UINT inverse_plane = 0, inverse_mip = 0, inverse_y = 0, inverse_slice = 0, inverse_sample = 0;
                        UINT64 inverse_x = 0;
                        const auto inverse = computer->GetTexelCoordinate(changed, &inverse_plane, &inverse_mip,
                            &inverse_x, &inverse_y, &inverse_slice, &inverse_sample);
                        std::fprintf(out, "usage=%u mip=%u slice=%u x=%u y=%u bpe=%u changed=%lld bytes=%lld base=%llu forward=%llu copy=%08x/%08x copy_inverse=%08x\n",
                            unsigned(p.Usage), mip, slice, x, y, bpe, static_cast<long long>(changed), static_cast<long long>(bytes),
                            p.BaseOffsetBytes, forward, unsigned(into), unsigned(from), unsigned(inverse));
                    }
                }
            }
        }
    }
}

void write_fixture(const std::string& path, const void* data, size_t bytes) {
    auto* out = std::fopen(path.c_str(), "wb");
    require(out, "open detile fixture");
    require(std::fwrite(data, 1, bytes, out) == bytes, "write detile fixture");
    require(!std::fclose(out), "close detile fixture");
}

void detile_fixture(const char* label, UINT side, XG_SWIZZLE_MODE swizzle) {
    auto desc = descriptor(side, side, 1, 1, XG_FORMAT_R32_UINT);
    desc.SwizzleMode = swizzle;
    XG_RESOURCE_LAYOUT layout{};
    const auto computer = create(desc, layout);
    require(layout.Planes == 1 && layout.Plane[0].BytesPerElement == 4, "R32 plane");
    const UINT row = side * 4 + 32;
    std::vector<std::uint8_t> tiled(layout.SizeBytes), linear(size_t(row) * side, 0xa5);
    std::vector<std::uint32_t> words(size_t(side) * side);
    std::uint32_t seed = 0x6d2b79f5;
    for (auto& byte : tiled) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        byte = static_cast<std::uint8_t>(seed);
    }
    require(SUCCEEDED(computer->CopyFromSubresource(
        linear.data(), 0, 0, 0, tiled.data(), row, row * side)), "XG detile fixture");
    for (UINT y = 0; y < side; ++y) {
        for (UINT x = 0; x < side; ++x) {
            const auto offset = computer->GetTexelElementOffsetBytes(0, 0, x, y, 0, 0, nullptr);
            require(offset % 4 == 0 && offset <= tiled.size() - 4, "XG fixture offset");
            words[size_t(y) * side + x] = static_cast<std::uint32_t>(offset / 4);
        }
    }
    const auto stem = std::string(label) + "-" + std::to_string(side);
    write_fixture(stem + ".tiled", tiled.data(), tiled.size());
    write_fixture(stem + ".linear", linear.data(), linear.size());
    write_fixture(stem + ".map", words.data(), words.size() * sizeof(words[0]));
    std::printf("%s swizzle=%u tiled=%zu linear=%zu pitch=%u\n",
        stem.c_str(), unsigned(swizzle), tiled.size(), linear.size(), row);
}
}

int main(int argc, const char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--detile-r32") {
        for (const auto hardware : {XG_HARDWARE_VERSION_XBOX_SCARLETT_LOCKHART, XG_HARDWARE_VERSION_XBOX_SCARLETT_ANACONDA}) {
            XGSetHardwareVersion(hardware);
            const auto label = hardware == XG_HARDWARE_VERSION_XBOX_SCARLETT_LOCKHART ? "series-s" : "series-x";
            detile_fixture(label, 32, XG_SWIZZLE_MODE_4KB_S_X);
            detile_fixture(label, 128, XG_SWIZZLE_MODE_64KB_S_X);
            const auto standard = std::string(label) + "-profile";
            detile_fixture(standard.c_str(), 32, XG_SWIZZLE_MODE_4KB_S);
            detile_fixture(standard.c_str(), 128, XG_SWIZZLE_MODE_64KB_D);
        }
        return 0;
    }
    require(argc == 1, "expected no arguments or --detile-r32");
    auto* layout = std::fopen("htile.csv", "wb");
    auto* addresses = std::fopen("copy.log", "wb");
    require(layout && addresses, "opening oracle files");
    for (auto hardware : {XG_HARDWARE_VERSION_XBOX_SCARLETT_LOCKHART, XG_HARDWARE_VERSION_XBOX_SCARLETT_ANACONDA}) {
        XGSetHardwareVersion(hardware);
        htile(layout, hardware);
        copy(addresses, hardware);
    }
    const auto layout_status = std::fclose(layout);
    const auto copy_status = std::fclose(addresses);
    require(!layout_status && !copy_status, "closing oracle files");
}
