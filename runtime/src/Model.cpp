#include "raisr/Model.h"

#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

#include "raisr/Sha256.h"

namespace raisr {

static_assert(std::endian::native == std::endian::little, "weights_fp32.bin is little endian; a byte swap is required on this host");
static_assert(sizeof(float) == 4, "FP32 expected");

std::string ReadTextFile(const std::filesystem::path& path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) throw ModelError("cannot open " + path.string());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void ValidateWeights(const ModelMetadata& meta, const std::vector<float>& weights)
{
    if (weights.size() != meta.CoefficientCount())
        throw ModelError("coefficient count " + std::to_string(weights.size()) + " != expected " + std::to_string(meta.CoefficientCount()));
    for (size_t i = 0; i < weights.size(); ++i)
        if (!std::isfinite(weights[i])) throw ModelError("non-finite coefficient at index " + std::to_string(i));
}

Model LoadModel(const std::filesystem::path& directory)
{
    Model model;
    model.meta = ParseModelMetadata(ReadTextFile(directory / "metadata.json"));
    ValidateModelMetadata(model.meta);

    const std::filesystem::path wpath = directory / model.meta.weightsFile;
    std::ifstream f(wpath, std::ios::binary | std::ios::ate);
    if (!f) throw ModelError("cannot open coefficient file " + wpath.string());
    const std::streamoff size = f.tellg();
    if (size < 0 || static_cast<size_t>(size) != model.meta.WeightBytes())
        throw ModelError("coefficient file " + wpath.string() + " has " + std::to_string(static_cast<long long>(size)) + " bytes, expected " +
                         std::to_string(model.meta.WeightBytes()) + " (truncated or incompatible model)");
    std::vector<char> bytes(static_cast<size_t>(size));
    f.seekg(0);
    f.read(bytes.data(), size);
    if (!f) throw ModelError("failed to read " + wpath.string());

    const std::string digest = Sha256Hex(bytes.data(), bytes.size());
    if (digest != model.meta.weightsSha256)
        throw ModelError("coefficient file SHA-256 mismatch: file " + digest + " metadata " + model.meta.weightsSha256 + " (corrupted or substituted)");

    model.weights.resize(model.meta.CoefficientCount());
    std::memcpy(model.weights.data(), bytes.data(), bytes.size());
    ValidateWeights(model.meta, model.weights);
    return model;
}

}  // namespace raisr
