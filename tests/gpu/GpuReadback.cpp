#include <cstring>
#include <stdexcept>

#include "GpuResources.h"

namespace gpu {

// Texture readback honours the copy footprint: rows are RowPitch (256-aligned) apart, not tightly packed.
std::vector<uint8_t> MapReadbackTexture(ID3D12Resource* readback, const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& fp, uint32_t width, uint32_t height, uint32_t bpp)
{
    if (fp.Footprint.Width != width || fp.Footprint.Height != height) throw std::runtime_error("readback footprint dimensions mismatch");
    const size_t tight = static_cast<size_t>(width) * bpp;
    if (fp.Footprint.RowPitch < tight) throw std::runtime_error("readback RowPitch smaller than a tight row");
    // The last row is NOT padded to RowPitch: the copy footprint ends at (height-1)*RowPitch + tight row bytes.
    const D3D12_RANGE range = {static_cast<SIZE_T>(fp.Offset),
                               static_cast<SIZE_T>(fp.Offset + static_cast<UINT64>(fp.Footprint.RowPitch) * (height - 1) + tight)};
    uint8_t* mapped = nullptr;
    Check(readback->Map(0, &range, reinterpret_cast<void**>(&mapped)), "Map(readback texture)");
    std::vector<uint8_t> out(tight * height);
    for (uint32_t y = 0; y < height; ++y)
        std::memcpy(out.data() + y * tight, mapped + fp.Offset + static_cast<size_t>(y) * fp.Footprint.RowPitch, tight);
    D3D12_RANGE none = {0, 0};
    readback->Unmap(0, &none);
    return out;
}

std::vector<uint8_t> MapReadbackBuffer(ID3D12Resource* readback, uint64_t bytes)
{
    const D3D12_RANGE range = {0, static_cast<SIZE_T>(bytes)};
    uint8_t* mapped = nullptr;
    Check(readback->Map(0, &range, reinterpret_cast<void**>(&mapped)), "Map(readback buffer)");
    std::vector<uint8_t> out(bytes);
    std::memcpy(out.data(), mapped, bytes);
    D3D12_RANGE none = {0, 0};
    readback->Unmap(0, &none);
    return out;
}

}  // namespace gpu
