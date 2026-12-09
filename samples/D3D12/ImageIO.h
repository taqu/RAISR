// Image import/export. 8-bit formats go through Windows Imaging Component (PNG, JPEG, BMP, TIFF); floating-point data uses .npy so that
// reference fixtures are never silently quantised. Pixel values are NOT colour-managed: 8-bit codes / 255 are the gamma-encoded RGB that the
// algorithm consumes (documented in docs/application_usage.md).
#pragma once
#include <filesystem>
#include <string>

#include "raisr/Upscaler.h"

namespace studio {

struct ImageInfo
{
    std::string path, container;     // e.g. "png", "npy"
    std::string pixelFormat;         // source pixel format description ("8-bit RGB", "float32 RGB")
    uint32_t bitDepth = 0;
    bool hadAlpha = false;           // alpha is dropped on load (documented)
};

// Throws std::runtime_error with a clear message for missing, unsupported or corrupt files.
raisr::ImageRgb32F LoadImage(const std::filesystem::path& path, ImageInfo* info = nullptr);
// .npy -> lossless float32; .png/.bmp/.jpg/.jpeg/.tif/.tiff -> 8-bit (rounded, clipped to [0,1]; for visual inspection only).
void SaveImage(const std::filesystem::path& path, const raisr::ImageRgb32F& img);

}  // namespace studio
