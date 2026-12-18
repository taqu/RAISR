// Texture format enumeration shared by the upscaler API and the D3D12 session.
#pragma once
#include <cstdint>
#include <string>

namespace raisr {

enum class TextureFormat { Rgba32F, Rgba16F, Rgba8, R10G10B10A2 };

const char* ToString(TextureFormat fmt);
TextureFormat ParseTextureFormat(const std::string& s);  // throws std::invalid_argument

uint32_t BytesPerPixel(TextureFormat fmt);

}  // namespace raisr
