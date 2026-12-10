// FP32 model loader for Phase 2 exports: metadata.json + weights_fp32.bin (no Python needed at runtime).
#pragma once
#include <filesystem>
#include <vector>

#include "raisr/ModelMetadata.h"

namespace raisr {

struct Model
{
    ModelMetadata meta;
    // weights[(hash * taps + tap) * 4 + phase]; identical to the StructuredBuffer<float4> element layout on the GPU.
    std::vector<float> weights;

    float Weight(int hash, int tap, int phase) const { return weights[(static_cast<size_t>(hash) * meta.ActiveTaps() + tap) * 4 + phase]; }
};

// Validates: metadata semantics, exact file size, little-endian FP32 representation, finite values and the SHA-256 of the
// coefficient file. Throws ModelError on a truncated, incompatible or corrupted model; never substitutes another filter bank.
Model LoadModel(const std::filesystem::path& directory);

// Same checks for an in-memory table (used by deterministic diagnostic models and tests).
void ValidateWeights(const ModelMetadata& meta, const std::vector<float>& weights);

std::string ReadTextFile(const std::filesystem::path& path);   // throws ModelError

}  // namespace raisr
