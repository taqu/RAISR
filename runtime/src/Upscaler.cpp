#include "raisr/Upscaler.h"

#include <fstream>
#include <stdexcept>

#include "GpuResources.h"
#include "raisr/Sha256.h"

namespace raisr {
namespace {
std::vector<uint8_t> ReadBinary(const std::filesystem::path& p)
{
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("shader bytecode not found: " + p.string() + " (build the 'raisr_shaders' target)");
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
}  // namespace

const char* ToString(UpscaleMethod m)
{
    switch (m)
    {
    case UpscaleMethod::Nearest: return "nearest";
    case UpscaleMethod::Bilinear: return "bilinear";
    case UpscaleMethod::Bicubic: return "bicubic";
    case UpscaleMethod::Raisr: return "raisr";
    }
    return "?";
}

UpscaleMethod ParseMethod(const std::string& s)
{
    for (UpscaleMethod m : {UpscaleMethod::Nearest, UpscaleMethod::Bilinear, UpscaleMethod::Bicubic, UpscaleMethod::Raisr})
        if (s == ToString(m)) return m;
    throw std::invalid_argument("unknown method '" + s + "' (nearest | bilinear | bicubic | raisr)");
}

namespace {
// Map (method, output format) to shader file stem.
std::string ShaderStemForFormat(UpscaleMethod method, TextureFormat outFmt)
{
    const char* base = nullptr;
    switch (method)
    {
    case UpscaleMethod::Nearest:  base = "baseline_nearest";  break;
    case UpscaleMethod::Bilinear: base = "baseline_bilinear"; break;
    case UpscaleMethod::Bicubic:  base = "baseline_bicubic";  break;
    case UpscaleMethod::Raisr:    base = "raisr_raw";         break;
    }
    switch (outFmt)
    {
    case TextureFormat::Rgba16F: return std::string(base) + "_rgba16f";
    case TextureFormat::Rgba8:   return std::string(base) + "_rgba8";
    default:                     return base;
    }
}
}  // namespace

Upscaler::Upscaler(gpu::D3D12Context& ctx, UpscaleMethod method, const std::filesystem::path& shaderDir, const Model* model,
                   FormatConfig fmt)
    : ctx_(ctx), method_(method), fmt_(fmt)
{
    gpu::SessionConfig cfg;
    cfg.mode = gpu::kModeRaw;
    cfg.inputFormat  = fmt_.inputFormat;
    cfg.outputFormat = fmt_.outputFormat;
    std::vector<float> weights;
    shaderName_ = ShaderStemForFormat(method, fmt_.outputFormat);
    switch (method)
    {
    case UpscaleMethod::Nearest:  break;
    case UpscaleMethod::Bilinear: break;
    case UpscaleMethod::Bicubic:  break;
    case UpscaleMethod::Raisr:    break;
    }
    if (method == UpscaleMethod::Raisr)
    {
        if (!model) throw std::runtime_error("the raisr method requires a model");
        ShaderSpec spec = ParseShaderSpec(ReadTextFile(shaderDir / "shader_config.json"));
        CheckShaderCompatibility(model->meta, spec);            // throws ModelError naming the first incompatible field
        cfg.hashCount = static_cast<uint32_t>(model->meta.hashCount);
        cfg.taps = static_cast<uint32_t>(model->meta.Taps());
        cfg.angleBins = static_cast<uint32_t>(model->meta.angleBins);
        cfg.strengthBins = static_cast<uint32_t>(model->meta.strengthBins);
        cfg.coherenceBins = static_cast<uint32_t>(model->meta.coherenceBins);
        weights = model->weights;
        specFingerprint_ = spec.fingerprint;
        modelFingerprint_ = model->meta.modelFingerprint;
    }
    else
    {
        // The baselines do not read t1; the shared root signature still needs a valid SRV, so a single zero float4 is bound.
        cfg.hashCount = 1; cfg.taps = 1; cfg.angleBins = cfg.strengthBins = cfg.coherenceBins = 1;
        weights.assign(4, 0.0f);
    }
    cfg.dxil = ReadBinary(shaderDir / (shaderName_ + ".dxil"));
    shaderFingerprint_ = Sha256Hex(cfg.dxil.data(), cfg.dxil.size());
    session_ = std::make_unique<gpu::RaisrSession>(ctx, std::move(cfg));
    session_->SetWeights(weights);
}

Upscaler::~Upscaler() = default;

void Upscaler::SetInput(const ImageRgb32F& lr)
{
    if (lr.width == 0 || lr.height == 0 || lr.rgb.size() != static_cast<size_t>(lr.width) * lr.height * 3)
        throw std::runtime_error("invalid input image");
    session_->SetInput(lr.width, lr.height, lr.rgb, nullptr);
}

UpscaleResult Upscaler::Run()
{
    gpu::DispatchOutput o = session_->Dispatch();
    UpscaleResult r;
    r.image.width = o.outputWidth;
    r.image.height = o.outputHeight;
    r.image.rgb.resize(static_cast<size_t>(o.outputWidth) * o.outputHeight * 3);
    for (size_t i = 0, n = static_cast<size_t>(o.outputWidth) * o.outputHeight; i < n; ++i)
        for (int c = 0; c < 3; ++c) r.image.rgb[i * 3 + c] = o.rgba[i * 4 + c];
    r.outputFormat = o.outputFormat;
    r.gpuMs = o.gpuMs;
    r.debugLayerErrors = std::move(o.debugLayerErrors);
    return r;
}

std::vector<double> Upscaler::Benchmark(uint32_t warmup, uint32_t iterations) { return session_->Benchmark(warmup, iterations); }

}  // namespace raisr
