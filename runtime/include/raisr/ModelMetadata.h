// Phase 2 FP32 export metadata (format "raisr-polyphase-export-1") and the compile-time shader specialization it must match.
#pragma once
#include <stdexcept>
#include <string>
#include <vector>

namespace raisr {

struct ModelError : std::runtime_error { using std::runtime_error::runtime_error; };

struct ModelMetadata
{
    std::string format, variant, modelFingerprint, weightsFile, weightsSha256, weightsLayout, hashIndex;
    std::string boundary, coordinateConvention, colorConversion, outputClamp, hashMode;
    std::string featureDomain, gradientOperator;
    int scale = 0, filterSize = 0, hashCount = 0, requiredHalo = 0;
    int gradientWindow = 0, angleBins = 0, strengthBins = 0, coherenceBins = 0;
    std::vector<int> weightsShape;
    double gaussianSigma = 0, flatEpsilon = 0, tensorSnapRel = 0;
    std::vector<double> strengthThresholds, coherenceThresholds;
    double priorStrength = -1;     // training provenance only; never used by shader arithmetic
    float lumaWeights[3] = {0, 0, 0};   // derived from color_conversion ("BT.601 full-range YCbCr")

    // Optional sparse kernel support; -1 means dense (ActiveTaps() == Taps())
    int activeTapCount = -1;
    std::vector<int> tapOffsetsX, tapOffsetsY;  // signed, length = ActiveTaps() when sparse

    int Taps() const { return filterSize * filterSize; }
    int ActiveTaps() const { return activeTapCount >= 0 ? activeTapCount : Taps(); }
    bool IsSparse() const { return activeTapCount >= 0 && activeTapCount < Taps(); }
    size_t CoefficientCount() const { return static_cast<size_t>(hashCount) * ActiveTaps() * 4; }
    size_t WeightBytes() const { return CoefficientCount() * sizeof(float); }
};

ModelMetadata ParseModelMetadata(const std::string& jsonText);     // structure only; throws ModelError
void ValidateModelMetadata(ModelMetadata& m);                      // semantic checks + derives lumaWeights; throws ModelError

// Contents of shader_config.json written by tools/generate_shader_config.py (only the fields a model must match).
struct ShaderSpec
{
    int scale = 0, filterSize = 0, tensorWindow = 0, angleBins = 0, strengthBins = 0, coherenceBins = 0, hashCount = 0;
    std::vector<float> strengthThresholds, coherenceThresholds;
    float flatEpsilon = 0, tensorSnapRel = 0, lumaWeights[3] = {0, 0, 0};
    double gaussianSigma = 0;
    std::string fingerprint, sourceModelFingerprint, sourceWeightsSha256;
    bool compileOnly = false;
    std::vector<int> tapOffsetsX, tapOffsetsY;   // sparse specializations only (compiled tap order)
    int filterTaps = -1;                         // sparse specializations only
};

ShaderSpec ParseShaderSpec(const std::string& jsonText);           // throws ModelError
// Throws ModelError naming the first incompatible field. Coefficients are NOT compared: they may change without recompiling.
void CheckShaderCompatibility(const ModelMetadata& m, const ShaderSpec& s);

}  // namespace raisr
