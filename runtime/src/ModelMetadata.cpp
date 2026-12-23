#include "raisr/ModelMetadata.h"

#include <algorithm>
#include <cmath>

#include "raisr/Json.h"

namespace raisr {
namespace {

std::vector<double> Doubles(const json::Value& v)
{
    std::vector<double> out;
    for (const auto& e : v.AsArray()) out.push_back(e.AsNumber());
    return out;
}

[[noreturn]] void Bad(const std::string& what) { throw ModelError("model metadata: " + what); }

}  // namespace

ModelMetadata ParseModelMetadata(const std::string& text)
{
    try
    {
        json::Value j = json::Parse(text);
        ModelMetadata m;
        m.format = j.At("format").AsString();
        m.variant = j.At("variant").AsString();
        m.scale = static_cast<int>(j.At("scale").AsInt());
        m.weightsFile = j.At("weights_file").AsString();
        for (const auto& e : j.At("weights_shape").AsArray()) m.weightsShape.push_back(static_cast<int>(e.AsInt()));
        m.weightsLayout = j.At("weights_layout").AsString();
        m.weightsSha256 = j.At("weights_sha256").AsString();
        m.modelFingerprint = j.At("model_fingerprint").AsString();
        m.filterSize = static_cast<int>(j.At("filter_size").AsInt());
        m.hashCount = static_cast<int>(j.At("hash_count").AsInt());
        m.hashIndex = j.At("hash_index").AsString();
        m.requiredHalo = static_cast<int>(j.At("required_lr_halo").AsInt());
        m.boundary = j.At("boundary").AsString();
        m.coordinateConvention = j.At("coordinate_convention").AsString();
        m.colorConversion = j.At("color_conversion").AsString();
        m.outputClamp = j.At("output_clamp").AsString();
        m.hashMode = j.At("hash_mode").AsString();
        const json::Value& f = j.At("features");
        m.featureDomain = f.At("domain").AsString();
        m.gradientOperator = f.At("gradient_operator").AsString();
        m.gradientWindow = static_cast<int>(f.At("gradient_window").AsInt());
        m.gaussianSigma = f.At("gaussian_sigma").AsNumber();
        m.angleBins = static_cast<int>(f.At("angle_bins").AsInt());
        m.strengthBins = static_cast<int>(f.At("strength_bins").AsInt());
        m.coherenceBins = static_cast<int>(f.At("coherence_bins").AsInt());
        m.strengthThresholds = Doubles(f.At("strength_thresholds"));
        m.coherenceThresholds = Doubles(f.At("coherence_thresholds"));
        m.flatEpsilon = f.At("flat_epsilon").AsNumber();
        m.tensorSnapRel = f.At("tensor_snap_rel").AsNumber();
        if (const json::Value* v = j.Find("active_tap_count")) m.activeTapCount = static_cast<int>(v->AsInt());
        if (const json::Value* v = j.Find("tap_offsets_x"))
            for (const auto& e : v->AsArray()) m.tapOffsetsX.push_back(static_cast<int>(e.AsInt()));
        if (const json::Value* v = j.Find("tap_offsets_y"))
            for (const auto& e : v->AsArray()) m.tapOffsetsY.push_back(static_cast<int>(e.AsInt()));
        if (const json::Value* s = j.Find("solver"))
            if (const json::Value* p = s->Find("prior_strength")) m.priorStrength = p->AsNumber();
        return m;
    }
    catch (const json::ParseError& e)
    {
        throw ModelError(std::string("model metadata: ") + e.what());
    }
}

void ValidateModelMetadata(ModelMetadata& m)
{
    if (m.format != "raisr-polyphase-export-1") Bad("unsupported format '" + m.format + "'");
    if (m.variant != "V3") Bad("only the shared-hash V3 variant is supported, got '" + m.variant + "'");
    if (m.scale != 2) Bad("only scale 2 is supported");
    if (m.featureDomain != "lr" || m.hashMode != "auto") Bad("only LR-domain features with hash_mode 'auto' are supported");
    if (m.gradientOperator != "central_difference") Bad("unsupported gradient operator '" + m.gradientOperator + "'");
    if (m.boundary != "clamp") Bad("unsupported boundary handling '" + m.boundary + "'");
    if (m.coordinateConvention.rfind("half_pixel", 0) != 0) Bad("unsupported coordinate convention");
    if (m.colorConversion.rfind("BT.601 full-range YCbCr", 0) != 0) Bad("unsupported colour conversion '" + m.colorConversion + "'");
    m.lumaWeights[0] = 0.299f; m.lumaWeights[1] = 0.587f; m.lumaWeights[2] = 0.114f;
    if (m.hashIndex != "((angle * strength_bins) + strength) * coherence_bins + coherence") Bad("unexpected hash index definition");
    if (m.weightsLayout.find("[hash][tap][phase]") == std::string::npos || m.weightsLayout.find("tap row-major") == std::string::npos)
        Bad("unexpected coefficient layout '" + m.weightsLayout + "'");
    if (m.filterSize <= 0 || m.filterSize % 2 == 0 || m.gradientWindow <= 0 || m.gradientWindow % 2 == 0) Bad("filter size / tensor window must be odd and positive");
    if (m.angleBins < 1 || m.strengthBins < 1 || m.coherenceBins < 1) Bad("bin counts must be positive");
    if (m.hashCount != m.angleBins * m.strengthBins * m.coherenceBins) Bad("hash_count != angle*strength*coherence bins");
    if (m.weightsShape != std::vector<int>{m.hashCount, m.ActiveTaps(), 4}) Bad("weights_shape does not equal [hash, active_taps, 4]");
    if (m.activeTapCount >= 0)
    {
        if (m.tapOffsetsX.size() != static_cast<size_t>(m.activeTapCount) ||
            m.tapOffsetsY.size() != static_cast<size_t>(m.activeTapCount))
            Bad("tap_offsets_x/y length must equal active_tap_count");
        int half = m.filterSize / 2;
        for (int i = 0; i < m.activeTapCount; ++i)
        {
            if (m.tapOffsetsX[i] < -half || m.tapOffsetsX[i] > half ||
                m.tapOffsetsY[i] < -half || m.tapOffsetsY[i] > half)
                Bad("tap offset out of range [-filterSize/2, filterSize/2]");
        }
    }
    if (m.strengthThresholds.size() != static_cast<size_t>(m.strengthBins - 1) || m.coherenceThresholds.size() != static_cast<size_t>(m.coherenceBins - 1))
        Bad("threshold counts inconsistent with bin counts");
    for (const auto* t : {&m.strengthThresholds, &m.coherenceThresholds})
    {
        for (size_t i = 1; i < t->size(); ++i)
            if (!((*t)[i] > (*t)[i - 1])) Bad("thresholds must be strictly increasing");
        for (double v : *t) if (!std::isfinite(v)) Bad("non-finite threshold");
    }
    if (!(m.gaussianSigma > 0.0) || !std::isfinite(m.flatEpsilon) || !std::isfinite(m.tensorSnapRel)) Bad("invalid feature constants");
    // Reject the outdated output_clamp description that incorrectly claimed luma-only clamping (Phase 4.5 §8 fix).
    if (m.outputClamp == "[0,1] after filtering (luma); chroma bilinear")
        Bad("output_clamp metadata is the outdated pre-Phase-4.5 description; re-export the model with the corrected exporter (the actual policy is 'saturate(YCbCr->RGB)')");
    if (m.outputClamp.find("saturate") == std::string::npos)
        Bad("output_clamp must describe the saturate() clip policy; got: '" + m.outputClamp + "'");
    int filterHalfSize = m.filterSize / 2;
    int halo = std::max(filterHalfSize, m.gradientWindow / 2 + 1);
    if (m.requiredHalo != halo) Bad("required_lr_halo " + std::to_string(m.requiredHalo) + " != derived " + std::to_string(halo));
    if (m.weightsSha256.size() != 64) Bad("weights_sha256 must be a 64 character hex digest");
}

ShaderSpec ParseShaderSpec(const std::string& text)
{
    try
    {
        json::Value j = json::Parse(text);
        const json::Value& s = j.At("spec");
        ShaderSpec o;
        o.scale = static_cast<int>(s.At("scale").AsInt());
        o.filterSize = static_cast<int>(s.At("filter_size").AsInt());
        o.tensorWindow = static_cast<int>(s.At("tensor_window").AsInt());
        o.angleBins = static_cast<int>(s.At("angle_bins").AsInt());
        o.strengthBins = static_cast<int>(s.At("strength_bins").AsInt());
        o.coherenceBins = static_cast<int>(s.At("coherence_bins").AsInt());
        o.hashCount = static_cast<int>(s.At("hash_count").AsInt());
        for (const auto& e : s.At("strength_thresholds").AsArray()) o.strengthThresholds.push_back(static_cast<float>(e.AsNumber()));
        for (const auto& e : s.At("coherence_thresholds").AsArray()) o.coherenceThresholds.push_back(static_cast<float>(e.AsNumber()));
        o.flatEpsilon = static_cast<float>(s.At("flat_epsilon").AsNumber());
        o.tensorSnapRel = static_cast<float>(s.At("tensor_snap_rel").AsNumber());
        o.gaussianSigma = s.At("gaussian_sigma").AsNumber();
        const auto& lw = s.At("luma_weights").AsArray();
        if (lw.size() != 3) Bad("shader_config luma_weights must have 3 entries");
        for (int i = 0; i < 3; ++i) o.lumaWeights[i] = static_cast<float>(lw[i].AsNumber());
        o.fingerprint = j.At("spec_fingerprint").AsString();
        if (const json::Value* v = s.Find("filter_taps")) o.filterTaps = static_cast<int>(v->AsInt());
        if (const json::Value* v = s.Find("tap_offsets_x"))
            for (const auto& e : v->AsArray()) o.tapOffsetsX.push_back(static_cast<int>(e.AsInt()));
        if (const json::Value* v = s.Find("tap_offsets_y"))
            for (const auto& e : v->AsArray()) o.tapOffsetsY.push_back(static_cast<int>(e.AsInt()));
        o.compileOnly = j.At("compile_only").type == json::Value::Type::Bool && j.At("compile_only").boolean;
        if (const json::Value* v = j.Find("source_model_fingerprint")) if (v->type == json::Value::Type::String) o.sourceModelFingerprint = v->string;
        if (const json::Value* v = j.Find("source_weights_sha256")) if (v->type == json::Value::Type::String) o.sourceWeightsSha256 = v->string;
        return o;
    }
    catch (const json::ParseError& e)
    {
        throw ModelError(std::string("shader_config.json: ") + e.what());
    }
}

void CheckShaderCompatibility(const ModelMetadata& m, const ShaderSpec& s)
{
    auto need = [](bool ok, const std::string& what) { if (!ok) throw ModelError("model is incompatible with the compiled shader (" + what + "); recompile with tools/generate_shader_config.py"); };
    need(!s.compileOnly, "shader was generated with --compile-only-bins and cannot run a model");
    need(m.scale == s.scale, "scale");
    need(m.filterSize == s.filterSize, "filter size");
    need(m.ActiveTaps() == (s.filterTaps >= 0 ? s.filterTaps : s.filterSize * s.filterSize), "active tap count / weight stride");
    if (m.IsSparse()) need(m.tapOffsetsX == s.tapOffsetsX && m.tapOffsetsY == s.tapOffsetsY, "tap offsets / tap order");
    need(m.gradientWindow == s.tensorWindow, "tensor window");
    need(m.angleBins == s.angleBins && m.strengthBins == s.strengthBins && m.coherenceBins == s.coherenceBins, "hash dimensions");
    need(m.hashCount == s.hashCount, "hash count");
    need(m.strengthThresholds.size() == s.strengthThresholds.size() && m.coherenceThresholds.size() == s.coherenceThresholds.size(), "threshold counts");
    for (size_t i = 0; i < s.strengthThresholds.size(); ++i) need(static_cast<float>(m.strengthThresholds[i]) == s.strengthThresholds[i], "strength threshold " + std::to_string(i));
    for (size_t i = 0; i < s.coherenceThresholds.size(); ++i) need(static_cast<float>(m.coherenceThresholds[i]) == s.coherenceThresholds[i], "coherence threshold " + std::to_string(i));
    need(static_cast<float>(m.flatEpsilon) == s.flatEpsilon, "flat epsilon");
    need(static_cast<float>(m.tensorSnapRel) == s.tensorSnapRel, "tensor snap");
    need(m.gaussianSigma == s.gaussianSigma, "Gaussian sigma");
    for (int i = 0; i < 3; ++i) need(m.lumaWeights[i] == s.lumaWeights[i], "luma weights");
}

}  // namespace raisr
