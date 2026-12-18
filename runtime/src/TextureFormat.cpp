#include "raisr/TextureFormat.h"
#include <stdexcept>

namespace raisr {

const char* ToString(TextureFormat fmt)
{
    switch (fmt)
    {
    case TextureFormat::Rgba32F:    return "rgba32f";
    case TextureFormat::Rgba16F:    return "rgba16f";
    case TextureFormat::Rgba8:      return "rgba8";
    case TextureFormat::R10G10B10A2: return "r10g10b10a2";
    }
    return "?";
}

TextureFormat ParseTextureFormat(const std::string& s)
{
    if (s == "rgba32f")      return TextureFormat::Rgba32F;
    if (s == "rgba16f")      return TextureFormat::Rgba16F;
    if (s == "rgba8")        return TextureFormat::Rgba8;
    if (s == "r10g10b10a2")  return TextureFormat::R10G10B10A2;
    throw std::invalid_argument("unknown texture format '" + s + "' (rgba32f | rgba16f | rgba8 | r10g10b10a2)");
}

uint32_t BytesPerPixel(TextureFormat fmt)
{
    switch (fmt)
    {
    case TextureFormat::Rgba32F:    return 16;
    case TextureFormat::Rgba16F:    return 8;
    case TextureFormat::Rgba8:      return 4;
    case TextureFormat::R10G10B10A2: return 4;
    }
    return 0;
}

}  // namespace raisr
