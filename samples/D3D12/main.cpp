// RAISR Studio - Phase 4. This build provides the HEADLESS front end (inference, evaluation, benchmark). The interactive Win32/ImGui viewer is not
// part of this build yet (see docs/phase4_report.md); running without --headless says so and exits with code 2.
//
// Exit codes: 0 OK, 1 failure, 2 usage / configuration error, 10 SKIPPED_NO_GPU, 11 SKIPPED_UNSUPPORTED_SHADER_MODEL, 12 missing or incompatible model/shader.
#include <algorithm>
#include <fstream>
#include <iostream>
#include <set>

#include "Benchmark.h"
#include "ImageIO.h"
#include "Metrics.h"
#include "raisr/Upscaler.h"

#ifndef RAISR_SOURCE_REVISION
#define RAISR_SOURCE_REVISION "unknown"
#endif

namespace fs = std::filesystem;

namespace {
const std::set<std::string> kValueOptions = {"input", "reference", "model", "method", "output", "output-dir", "config", "shader-dir", "adapter-index", "adapter-name", "border", "warmup", "iterations", "input-format", "output-format"};
const std::set<std::string> kFlagOptions = {"headless", "benchmark", "evaluate", "warp", "debug-layer", "list-adapters", "help", "all-baselines"};

void Usage()
{
    std::cerr <<
        "RAISRStudio.exe --headless [options]      (interactive mode is not available in this build)\n"
        "  adapter:    --adapter-index N | --adapter-name SUBSTR | --warp (software, functional only)   --debug-layer   --list-adapters\n"
        "  common:     --shader-dir DIR (default: <exe dir>/shaders)   --model DIR (metadata.json + weights_fp32.bin)\n"
        "  inference:  --input lr.(png|jpg|bmp|tif|npy) --method nearest|bilinear|bicubic|raisr --output out.(png|npy)\n"
        "              [--input-format rgba32f|rgba16f|rgba8] [--output-format rgba32f|rgba16f|rgba8]  (default: rgba32f)\n"
        "  evaluate:   --evaluate --input lr --reference hr [--method raisr] [--all-baselines] [--border 4] --output-dir DIR   (PSNR/MAE/RMSE/max; SSIM: tools/compare_application_results.py)\n"
        "  benchmark:  --benchmark --config bench.toml --output-dir DIR [--warmup N --iterations N override the config]\n"
        "  Unapproved models are EXPERIMENTAL: all shipped models were evaluated on synthetic data only.\n";
}

struct Cli
{
    std::map<std::string, std::string> values;
    std::set<std::string> flags;
    bool Has(const std::string& k) const { return values.count(k) != 0; }
    std::string Get(const std::string& k, const std::string& d = "") const { auto it = values.find(k); return it == values.end() ? d : it->second; }
    bool Flag(const std::string& k) const { return flags.count(k) != 0; }
};

std::string Esc(const std::string& s) { std::string o; for (char c : s) { if (c == '"' || c == '\\') o += '\\'; o += c; } return o; }

void WriteMetrics(std::ostream& os, const std::string& key, const studio::ErrorMetrics& m, bool last = false)
{
    os << "    \"" << key << "\": {\"psnr\": " << studio::JsonNumber(m.psnr) << ", \"mae\": " << studio::JsonNumber(m.mae) << ", \"rmse\": " << studio::JsonNumber(m.rmse)
       << ", \"max_abs_error\": " << studio::JsonNumber(m.maxAbs) << "}" << (last ? "" : ",") << "\n";
}

int RunEvaluate(gpu::D3D12Context& ctx, const Cli& cli, const fs::path& shaderDir, const raisr::Model* model)
{
    if (!cli.Has("input") || !cli.Has("reference") || !cli.Has("output-dir")) { std::cerr << "--evaluate needs --input, --reference and --output-dir\n"; return 2; }
    studio::ImageInfo li, hi;
    raisr::ImageRgb32F lr = studio::LoadImage(cli.Get("input"), &li), hr = studio::LoadImage(cli.Get("reference"), &hi);
    if (hr.width != 2 * lr.width || hr.height != 2 * lr.height)
    {
        std::cerr << "inconsistent LR/HR pair: LR " << lr.width << "x" << lr.height << " requires HR " << 2 * lr.width << "x" << 2 * lr.height << ", got " << hr.width << "x" << hr.height << "\n";
        return 2;
    }
    const uint32_t border = static_cast<uint32_t>(std::stoul(cli.Get("border", "4")));
    std::vector<raisr::UpscaleMethod> methods;
    if (cli.Flag("all-baselines")) methods = {raisr::UpscaleMethod::Nearest, raisr::UpscaleMethod::Bilinear, raisr::UpscaleMethod::Bicubic};
    const raisr::UpscaleMethod primary = raisr::ParseMethod(cli.Get("method", model ? "raisr" : "bicubic"));
    if (std::find(methods.begin(), methods.end(), primary) == methods.end()) methods.push_back(primary);

    fs::create_directories(cli.Get("output-dir"));
    std::ofstream js(fs::path(cli.Get("output-dir")) / "metrics.json");
    std::ofstream csv(fs::path(cli.Get("output-dir")) / "metrics.csv");
    csv << "method,domain,border,psnr,mae,rmse,max_abs_error\n";
    js << "{\n  \"input\": \"" << Esc(li.path) << "\",\n  \"reference\": \"" << Esc(hi.path) << "\",\n  \"border\": " << border
       << ",\n  \"metric_backend\": \"native C++ (float64 accumulation, peak 1.0, BT.601 luma); SSIM not computed here\",\n  \"note\": \"inf encoded as the string 'inf'; model is "
       << (model ? "EXPERIMENTAL (synthetic-data evaluation only)" : "none") << "\",\n  \"methods\": {\n";
    for (size_t i = 0; i < methods.size(); ++i)
    {
        raisr::Upscaler up(ctx, methods[i], shaderDir, methods[i] == raisr::UpscaleMethod::Raisr ? model : nullptr);
        up.SetInput(lr);
        raisr::UpscaleResult r = up.Run();
        for (const auto& e : r.debugLayerErrors) std::cerr << "D3D12 ERROR: " << e << "\n";
        studio::ErrorMetrics rgb = studio::ComputeRgbMetrics(r.image, hr, border), luma = studio::ComputeLumaMetrics(r.image, hr, border);
        auto phases = studio::ComputePhaseLumaMetrics(r.image, hr, border);
        for (auto&& [dom, m] : {std::pair<const char*, studio::ErrorMetrics>{"rgb", rgb}, {"luma", luma}})
            csv << raisr::ToString(methods[i]) << "," << dom << "," << border << "," << studio::JsonNumber(m.psnr) << "," << m.mae << "," << m.rmse << "," << m.maxAbs << "\n";
        js << "   \"" << raisr::ToString(methods[i]) << "\": {\n";
        WriteMetrics(js, "rgb", rgb); WriteMetrics(js, "luma", luma);
        js << "    \"luma_mae_per_phase\": [" << phases[0].mae << ", " << phases[1].mae << ", " << phases[2].mae << ", " << phases[3].mae << "],\n    \"gpu_ms\": " << r.gpuMs << "\n   }" << (i + 1 < methods.size() ? "," : "") << "\n";
        std::cout << raisr::ToString(methods[i]) << ": luma PSNR " << studio::JsonNumber(luma.psnr) << "  RGB PSNR " << studio::JsonNumber(rgb.psnr) << "  gpu_ms " << r.gpuMs << "\n";
        if (!r.debugLayerErrors.empty()) return 1;
    }
    js << "  }\n}\n";
    return 0;
}
}  // namespace

int main(int argc, char** argv)
{
    Cli cli;
    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        if (a.rfind("--", 0) != 0) { std::cerr << "unexpected argument " << a << "\n"; Usage(); return 2; }
        a = a.substr(2);
        if (kFlagOptions.count(a)) cli.flags.insert(a);
        else if (kValueOptions.count(a) && i + 1 < argc) cli.values[a] = argv[++i];
        else { std::cerr << "unknown or incomplete option --" << a << "\n"; Usage(); return 2; }
    }
    if (cli.Flag("help") || argc == 1) { Usage(); return cli.Flag("help") ? 0 : 2; }

    try
    {
        if (cli.Flag("list-adapters"))
        {
            for (const auto& a : gpu::D3D12Context::EnumerateAdapters())
                std::cout << "{\"index\": " << a.index << ", \"name\": \"" << Esc(a.name) << "\", \"vendor_id\": " << a.vendorId << ", \"device_id\": " << a.deviceId << ", \"dedicated_video_memory\": "
                          << a.dedicatedVideoMemory << ", \"software\": " << (a.software ? "true" : "false") << ", \"driver\": \"" << Esc(a.driverVersion) << "\"}\n";
            return 0;
        }
        if (!cli.Flag("headless")) { std::cerr << "The interactive viewer is not part of this build; use --headless (see --help).\n"; return 2; }

        fs::path exeDir = fs::path(argv[0]).has_parent_path() ? fs::path(argv[0]).parent_path() : fs::current_path();
        const fs::path shaderDir = cli.Has("shader-dir") ? fs::path(cli.Get("shader-dir")) : exeDir / "shaders";

        gpu::ContextOptions co;
        co.warp = cli.Flag("warp"); co.debugLayer = cli.Flag("debug-layer");
        if (cli.Has("adapter-index")) co.adapterIndex = std::stoi(cli.Get("adapter-index"));
        co.adapterName = cli.Get("adapter-name");
        gpu::D3D12Context ctx;
        std::string message;
        gpu::GpuStatus st = ctx.Init(co, message);
        if (st != gpu::GpuStatus::Ok) { std::cout << gpu::ToString(st) << ": " << message << "\n"; return st == gpu::GpuStatus::SkippedNoGpu ? 10 : 11; }
        const gpu::AdapterInfo& ad = ctx.Adapter();
        std::cout << "adapter: " << ad.name << " vendor=0x" << std::hex << ad.vendorId << std::dec << " driver=" << ad.driverVersion << " SM<=" << ad.maxShaderModel
                  << (ad.software ? "  (SOFTWARE adapter: functional validation only)" : "") << "  queue=compute\n";
        if (ad.software) std::cout << "NOTE: timings from a software adapter are not representative of hardware GPU performance.\n";

        raisr::Model model;
        const raisr::Model* mp = nullptr;
        if (cli.Has("model"))
        {
            try { model = raisr::LoadModel(cli.Get("model")); mp = &model; }
            catch (const raisr::ModelError& e) { std::cerr << "model rejected: " << e.what() << "\n"; return 12; }
            std::cout << "model: " << model.meta.modelFingerprint.substr(0, 16) << " " << model.meta.hashCount << " hashes, " << model.meta.filterSize << "x" << model.meta.filterSize
                      << " filters  [EXPERIMENTAL: not production approved; evaluated on synthetic data only]\n";
        }

        if (cli.Flag("benchmark"))
        {
            if (!cli.Has("config") || !cli.Has("output-dir")) { std::cerr << "--benchmark needs --config and --output-dir\n"; return 2; }
            std::ifstream f(cli.Get("config"));
            if (!f) { std::cerr << "cannot read config " << cli.Get("config") << "\n"; return 2; }
            std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            studio::BenchmarkConfig cfg;
            try { cfg = studio::ParseBenchmarkConfig(text); } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 2; }
            if (cli.Has("warmup")) cfg.benchmark.v["warmup_iterations"] = cli.Get("warmup");
            if (cli.Has("iterations")) cfg.benchmark.v["measured_iterations"] = cli.Get("iterations");
            studio::BenchmarkContext bc;
            bc.ctx = &ctx; bc.shaderDir = shaderDir; bc.outputDir = cli.Get("output-dir"); bc.configPath = cli.Get("config");
            if (cli.Has("model")) bc.defaultModel = cli.Get("model");
            bc.debugLayer = co.debugLayer; bc.sourceRevision = RAISR_SOURCE_REVISION;
#ifdef NDEBUG
            bc.buildConfiguration = "Release";
#else
            bc.buildConfiguration = "Debug";
#endif
            try { return studio::RunBenchmark(bc, cfg); }
            catch (const std::runtime_error& e) { std::cerr << "benchmark error: " << e.what() << "\n"; return 2; }
        }
        if (cli.Flag("evaluate")) return RunEvaluate(ctx, cli, shaderDir, mp);

        if (!cli.Has("input") || !cli.Has("output")) { std::cerr << "--headless inference needs --input and --output\n"; Usage(); return 2; }
        const raisr::UpscaleMethod method = raisr::ParseMethod(cli.Get("method", mp ? "raisr" : "bicubic"));
        if (method == raisr::UpscaleMethod::Raisr && !mp) { std::cerr << "--method raisr needs --model\n"; return 2; }
        raisr::Upscaler::FormatConfig fmt;
        if (cli.Has("input-format"))  fmt.inputFormat  = raisr::ParseTextureFormat(cli.Get("input-format"));
        if (cli.Has("output-format")) fmt.outputFormat = raisr::ParseTextureFormat(cli.Get("output-format"));
        studio::ImageInfo info;
        raisr::ImageRgb32F lr = studio::LoadImage(cli.Get("input"), &info);
        raisr::Upscaler up(ctx, method, shaderDir, mp, fmt);
        up.SetInput(lr);
        raisr::UpscaleResult r = up.Run();
        for (const auto& e : r.debugLayerErrors) std::cerr << "D3D12 ERROR: " << e << "\n";
        size_t bad = 0;
        for (float v : r.image.rgb) bad += !std::isfinite(v);
        studio::SaveImage(cli.Get("output"), r.image);
        std::cout << raisr::ToString(method) << ": " << lr.width << "x" << lr.height << " -> " << r.image.width << "x" << r.image.height << "  gpu_ms=" << r.gpuMs << "  non_finite=" << bad
                  << "  shader=" << up.ShaderFingerprint().substr(0, 12) << "  wrote " << cli.Get("output") << "\n";
        return (bad || !r.debugLayerErrors.empty()) ? 1 : 0;
    }
    catch (const raisr::ModelError& e) { std::cerr << "incompatible model/shader: " << e.what() << "\n"; return 12; }
    catch (const std::invalid_argument& e) { std::cerr << "error: " << e.what() << "\n"; return 2; }
    catch (const std::exception& e) { std::cerr << "error: " << e.what() << "\n"; return 1; }
}
