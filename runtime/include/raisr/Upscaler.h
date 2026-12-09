// Reusable 2x spatial upscaler runtime (Windows / Direct3D 12). No GUI dependency: used by RAISR Studio (interactive + headless),
// the benchmark runner, tests and, later, engine integrations. The RAISR path runs the unmodified Phase 3 reference shader.
#pragma once
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "raisr/Model.h"
#include "raisr/TextureFormat.h"

namespace gpu { class D3D12Context; class RaisrSession; }

namespace raisr {

enum class UpscaleMethod { Nearest, Bilinear, Bicubic, Raisr };
const char* ToString(UpscaleMethod m);
UpscaleMethod ParseMethod(const std::string& s);            // throws std::invalid_argument

// Tightly packed float32 RGB in [0,1], gamma-encoded (the algorithm's input colour representation; no transfer function is applied).
struct ImageRgb32F
{
    uint32_t width = 0, height = 0;
    std::vector<float> rgb;
};

struct UpscaleResult
{
    ImageRgb32F image;               // 2W x 2H, always FP32 regardless of output format; clipped to [0,1] by the shader
    TextureFormat outputFormat = TextureFormat::Rgba32F;
    double gpuMs = 0.0;              // dispatch-only GPU time (timestamps around the Dispatch), single run
    std::vector<std::string> debugLayerErrors;
};

class Upscaler
{
public:
    struct FormatConfig
    {
        TextureFormat inputFormat  = TextureFormat::Rgba32F;
        TextureFormat outputFormat = TextureFormat::Rgba32F;
    };

    // `model` is required for Raisr and ignored otherwise. Throws std::runtime_error / raisr::ModelError with a clear diagnostic when the shader
    // bytecode is missing, the model is incompatible with the compiled shader specialization, or the device lacks support.
    Upscaler(gpu::D3D12Context& ctx, UpscaleMethod method, const std::filesystem::path& shaderDir, const Model* model,
             FormatConfig fmt = {});
    ~Upscaler();

    void SetInput(const ImageRgb32F& lr);                    // (re)creates image-sized resources; invalidates nothing else
    UpscaleResult Run();                                     // one dispatch + readback (no timing loop)
    std::vector<double> Benchmark(uint32_t warmup, uint32_t iterations);   // dispatch-only GPU ms per iteration; no readback inside the loop

    UpscaleMethod Method() const { return method_; }
    FormatConfig  Formats() const { return fmt_; }
    const std::string& ShaderName() const { return shaderName_; }
    const std::string& ShaderFingerprint() const { return shaderFingerprint_; }       // SHA-256 of the DXIL
    const std::string& SpecializationFingerprint() const { return specFingerprint_; } // empty for baselines
    const std::string& ModelFingerprint() const { return modelFingerprint_; }         // empty for baselines

private:
    gpu::D3D12Context& ctx_;
    UpscaleMethod method_;
    FormatConfig fmt_;
    std::unique_ptr<gpu::RaisrSession> session_;
    std::string shaderName_, shaderFingerprint_, specFingerprint_, modelFingerprint_;
};

}  // namespace raisr
