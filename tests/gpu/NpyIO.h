// Minimal .npy reader/writer (C order, little endian) so FP32 data round-trips losslessly with the Python tooling.
#pragma once
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace gpu {

struct NpyArray
{
    std::vector<size_t> shape;
    std::string descr;            // e.g. "<f4", "<f8", "<i8", "<u4", "|u1"
    std::vector<uint8_t> bytes;
    size_t Count() const { size_t n = 1; for (size_t d : shape) n *= d; return n; }
};

NpyArray LoadNpy(const std::filesystem::path& path);                      // throws std::runtime_error
std::vector<float> NpyToFloat(const NpyArray& a);                         // <f4 / <f8 (narrowed to float)
std::vector<uint32_t> NpyToUint32(const NpyArray& a);                     // <i8 / <i4 / <u4 / <u8 / |u1, range checked
void SaveNpy(const std::filesystem::path& path, const std::vector<size_t>& shape, const float* data);
void SaveNpy(const std::filesystem::path& path, const std::vector<size_t>& shape, const uint32_t* data);

}  // namespace gpu
