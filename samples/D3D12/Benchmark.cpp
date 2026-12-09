#include "Benchmark.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iostream>
#include <sstream>

#include "Metrics.h"
#include "raisr/Sha256.h"

namespace fs = std::filesystem;

namespace studio {
namespace {
std::string Trim(const std::string& s)
{
    size_t a = s.find_first_not_of(" \t\r"), b = s.find_last_not_of(" \t\r");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

std::string JsonStr(const std::string& s)
{
    std::string o = "\"";
    for (char c : s) { if (c == '"' || c == '\\') { o += '\\'; o += c; } else if (c == '\n') o += "\\n"; else o += c; }
    return o + "\"";
}

std::string Get(const TomlTable& t, const std::string& k, const std::string& d = "") { auto it = t.v.find(k); return it == t.v.end() ? d : it->second; }
bool Has(const TomlTable& t, const std::string& k) { return t.v.count(k) != 0; }
uint32_t GetU(const TomlTable& t, const std::string& k, uint32_t d)
{
    if (!Has(t, k)) return d;
    try { long v = std::stol(Get(t, k)); if (v < 0) throw 1; return static_cast<uint32_t>(v); }
    catch (...) { throw std::runtime_error("config value '" + k + "' must be a non-negative integer, got '" + Get(t, k) + "'"); }
}

raisr::TextureFormat ParseFormat(const std::string& n)
{
    // Delegate to canonical parser; re-wrap for a better error message in the benchmark context.
    try { return raisr::ParseTextureFormat(n); }
    catch (...) { throw std::runtime_error("resource format '" + n + "': expected rgba32f | rgba16f | rgba8"); }
}
}  // namespace

BenchmarkConfig ParseBenchmarkConfig(const std::string& text)
{
    BenchmarkConfig c;
    c.sourceText = text;
    TomlTable* cur = nullptr;
    std::istringstream in(text);
    std::string raw;
    int line = 0;
    auto fail = [&](const std::string& m) { throw std::runtime_error("benchmark config line " + std::to_string(line) + ": " + m); };
    while (std::getline(in, raw))
    {
        ++line;
        const size_t hash = raw.find('#');
        std::string s = Trim(hash == std::string::npos ? raw : raw.substr(0, hash));     // '#' inside strings is not supported (documented)
        if (s.empty()) continue;
        if (s.front() == '[')
        {
            if (s == "[benchmark]") cur = &c.benchmark;
            else if (s == "[device]") cur = &c.device;
            else if (s == "[[workloads]]") { c.workloads.emplace_back(); cur = &c.workloads.back(); }
            else fail("unknown section " + s);
            continue;
        }
        const size_t eq = s.find('=');
        if (eq == std::string::npos || !cur) fail("expected 'key = value' inside a section");
        std::string k = Trim(s.substr(0, eq)), v = Trim(s.substr(eq + 1));
        if (k.empty() || v.empty()) fail("empty key or value");
        if (v.front() == '"') { if (v.size() < 2 || v.back() != '"') fail("unterminated string"); v = v.substr(1, v.size() - 2); }
        else if (v == "true" || v == "false") {}
        else if (v.find_first_not_of("0123456789") != std::string::npos) fail("unsupported value '" + v + "' (strings, integers and booleans only)");
        if (cur->v.count(k)) fail("duplicate key '" + k + "'");
        cur->v[k] = v;
    }
    if (c.workloads.empty()) throw std::runtime_error("benchmark config has no [[workloads]]");
    return c;
}

double TimestampTicksToMs(uint64_t b, uint64_t e, uint64_t f)
{
    if (f == 0) throw std::invalid_argument("timestamp frequency is zero");
    return static_cast<double>(e - b) * 1000.0 / static_cast<double>(f);
}

Stats Aggregate(std::vector<double> ms)
{
    Stats s;
    if (ms.empty()) return s;
    std::sort(ms.begin(), ms.end());
    s.count = static_cast<uint32_t>(ms.size());
    s.min = ms.front(); s.max = ms.back();
    double sum = 0;
    for (double v : ms) sum += v;
    s.mean = sum / ms.size();
    double var = 0;
    for (double v : ms) var += (v - s.mean) * (v - s.mean);
    s.stddev = std::sqrt(var / ms.size());                       // population standard deviation
    // a + (b - a) * f is exact for equal neighbours, so a percentile never leaves [min, max]
    auto pct = [&](double p) { double pos = p * (ms.size() - 1); size_t i = static_cast<size_t>(pos); double fr = pos - i; return i + 1 < ms.size() ? ms[i] + (ms[i + 1] - ms[i]) * fr : ms[i]; };
    s.median = pct(0.5); s.p95 = pct(0.95); s.p99 = pct(0.99);
    return s;
}

raisr::ImageRgb32F MakePattern(const std::string& kind, uint32_t w, uint32_t h, uint32_t seed)
{
    static const char* kinds[] = {"flat", "gradient", "diagonal", "texture", "noise", "mixed"};
    if (std::find_if(std::begin(kinds), std::end(kinds), [&](const char* k) { return kind == k; }) == std::end(kinds))
        throw std::invalid_argument("unknown pattern '" + kind + "' (flat | gradient | diagonal | texture | noise | mixed)");
    raisr::ImageRgb32F im;
    im.width = w; im.height = h; im.rgb.resize(static_cast<size_t>(w) * h * 3);
    uint32_t state = seed ? seed : 1u;
    auto rnd = [&]() { state ^= state << 13; state ^= state >> 17; state ^= state << 5; return (state >> 8) * (1.0f / 16777216.0f); };   // xorshift32
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x)
        {
            const float u = static_cast<float>(x) / std::max(1u, w - 1), v = static_cast<float>(y) / std::max(1u, h - 1);
            float c[3];
            auto fill = [&](float a, float b, float d) { c[0] = a; c[1] = b; c[2] = d; };
            const float diag = ((x + y) / 7) % 2 ? 0.85f : 0.15f;
            const float tex = 0.5f + 0.45f * std::sin(0.9f * x) * std::cos(1.3f * y);
            if (kind == "flat") fill(0.5f, 0.5f, 0.5f);
            else if (kind == "gradient") fill(u, v, 0.5f * (u + v));
            else if (kind == "diagonal") fill(diag, diag, diag);
            else if (kind == "texture") fill(tex, tex, tex);
            else if (kind == "noise") fill(rnd(), rnd(), rnd());
            else { const float n = 0.1f * (rnd() - 0.5f); fill(std::clamp(0.4f * u + 0.3f * diag + 0.3f * tex + n, 0.f, 1.f), std::clamp(0.4f * v + 0.3f * diag + 0.3f * tex + n, 0.f, 1.f), std::clamp(0.2f * (u + v) + 0.3f * diag + 0.4f * tex + n, 0.f, 1.f)); }
            for (int k = 0; k < 3; ++k) im.rgb[(static_cast<size_t>(y) * w + x) * 3 + k] = c[k];
        }
    return im;
}

std::string ImageChecksum(const raisr::ImageRgb32F& im) { return raisr::Sha256Hex(im.rgb.data(), im.rgb.size() * sizeof(float)); }

namespace {
struct Row
{
    std::string name, method, pattern, status, error, inputChecksum, shaderFp, specFp, modelFp;
    std::string inputFormat = "rgba32f", outputFormat = "rgba32f";
    uint32_t inW = 0, inH = 0, warmup = 0, iters = 0;
    Stats st;
    double mpixPerSec = 0;
};

std::string RunId()
{
    std::time_t t = std::time(nullptr);
    std::tm tm{};
    localtime_s(&tm, &t);
    char b[32];
    std::strftime(b, sizeof b, "%Y%m%d_%H%M%S", &tm);
    return b;
}
}  // namespace

int RunBenchmark(const BenchmarkContext& bc, const BenchmarkConfig& cfg)
{
    const std::string runId = RunId();
    const fs::path dir = bc.outputDir / runId;
    if (fs::exists(dir)) throw std::runtime_error("benchmark run directory already exists: " + dir.string());
    fs::create_directories(dir);
    const uint32_t warmup = GetU(cfg.benchmark, "warmup_iterations", 100), iters = GetU(cfg.benchmark, "measured_iterations", 500);
    const uint32_t seed = GetU(cfg.benchmark, "seed", 42);
    if (iters == 0) throw std::runtime_error("measured_iterations must be > 0");
    const std::string queue = Get(cfg.device, "queue", "compute");
    if (queue != "compute")
        throw std::runtime_error("queue '" + queue + "' is not supported by this build: RAISR Studio's headless runner reuses the Phase 3 COMPUTE queue (direct queue is not implemented yet)");
    const bool gbv = Get(cfg.device, "gpu_based_validation", "false") == "true";
    if (gbv) throw std::runtime_error("gpu_based_validation is not implemented");
    std::ofstream(dir / "config.toml") << cfg.sourceText;

    std::vector<Row> rows;
    std::ofstream timings(dir / "timings.csv");
    timings << "workload,iteration,gpu_ms\n";
    std::string modelMetaCopied;
    int failures = 0;
    std::cout << "benchmark run " << runId << " warmup=" << warmup << " iterations=" << iters << " debug_layer=" << (bc.debugLayer ? "on" : "off") << "\n";

    for (const TomlTable& w : cfg.workloads)
    {
        Row r;
        r.name = Get(w, "name", "unnamed"); r.method = Get(w, "method"); r.pattern = Get(w, "pattern", "mixed");
        r.inW = GetU(w, "input_width", 0); r.inH = GetU(w, "input_height", 0); r.warmup = warmup; r.iters = iters;
        try
        {
            if (r.inW == 0 || r.inH == 0) throw std::runtime_error("input_width/input_height are required");
            raisr::Upscaler::FormatConfig fmt;
            fmt.inputFormat  = ParseFormat(r.inputFormat  = Get(w, "input_format",  "rgba32f"));
            fmt.outputFormat = ParseFormat(r.outputFormat = Get(w, "output_format", "rgba32f"));
            const raisr::UpscaleMethod m = raisr::ParseMethod(r.method);
            raisr::Model model;
            const raisr::Model* mp = nullptr;
            if (m == raisr::UpscaleMethod::Raisr)
            {
                fs::path mdir = Has(w, "model") ? fs::path(Get(w, "model")) : bc.defaultModel;
                if (mdir.empty()) throw std::runtime_error("raisr workload needs 'model' (or --model)");
                if (mdir.is_relative() && !bc.configPath.empty() && !fs::exists(mdir)) mdir = bc.configPath.parent_path() / mdir;
                model = raisr::LoadModel(mdir);
                mp = &model;
                if (modelMetaCopied.empty()) { fs::copy_file(mdir / "metadata.json", dir / "model_metadata.json"); modelMetaCopied = mdir.string(); }
            }
            raisr::Upscaler up(*bc.ctx, m, bc.shaderDir, mp, fmt);
            raisr::ImageRgb32F in = MakePattern(r.pattern, r.inW, r.inH, seed);
            r.inputChecksum = ImageChecksum(in);
            up.SetInput(in);
            std::vector<double> ms = up.Benchmark(warmup, iters);
            for (double v : ms) if (!std::isfinite(v) || v < 0) throw std::runtime_error("invalid GPU timing value");
            auto errs = bc.ctx->DrainDebugErrors();
            if (!errs.empty()) throw std::runtime_error("D3D12 debug layer: " + errs.front());
            r.st = Aggregate(ms);
            for (size_t i = 0; i < ms.size(); ++i) timings << r.name << "," << i << "," << ms[i] << "\n";
            r.mpixPerSec = (4.0 * r.inW * r.inH / 1e6) / (r.st.median / 1000.0);
            r.shaderFp = up.ShaderFingerprint(); r.specFp = up.SpecializationFingerprint(); r.modelFp = up.ModelFingerprint();
            r.status = "OK";
            std::cout << "  " << r.name << ": median " << r.st.median << " ms  p99 " << r.st.p99 << " ms  " << r.mpixPerSec << " Mpix/s\n";
        }
        catch (const std::exception& e)
        {
            r.status = "FAILED"; r.error = e.what(); ++failures;
            std::cerr << "  " << r.name << ": FAILED: " << e.what() << "\n";
        }
        rows.push_back(std::move(r));
    }

    std::ofstream csv(dir / "workload_results.csv");
    csv << "workload,method,input_format,output_format,pattern,input_width,input_height,output_width,output_height,warmup,iterations,min_ms,max_ms,mean_ms,median_ms,stddev_ms,p95_ms,p99_ms,output_mpix_per_s,"
           "input_checksum,shader_fingerprint,spec_fingerprint,model_fingerprint,status,error\n";
    std::ostringstream js;
    js << "{\n  \"run_id\": " << JsonStr(runId) << ",\n  \"workloads\": [\n";
    for (size_t i = 0; i < rows.size(); ++i)
    {
        const Row& r = rows[i];
        csv << r.name << "," << r.method << "," << r.inputFormat << "," << r.outputFormat << "," << r.pattern << "," << r.inW << "," << r.inH << "," << 2 * r.inW << "," << 2 * r.inH << "," << r.warmup << "," << r.iters << ","
            << r.st.min << "," << r.st.max << "," << r.st.mean << "," << r.st.median << "," << r.st.stddev << "," << r.st.p95 << "," << r.st.p99 << "," << r.mpixPerSec << ","
            << r.inputChecksum << "," << r.shaderFp << "," << r.specFp << "," << r.modelFp << "," << r.status << "," << JsonStr(r.error) << "\n";
        js << "    {\"name\": " << JsonStr(r.name) << ", \"method\": " << JsonStr(r.method)
           << ", \"input_format\": " << JsonStr(r.inputFormat) << ", \"output_format\": " << JsonStr(r.outputFormat)
           << ", \"status\": " << JsonStr(r.status) << ", \"input\": [" << r.inW << ", " << r.inH
           << "], \"median_ms\": " << JsonNumber(r.st.median) << ", \"p99_ms\": " << JsonNumber(r.st.p99) << ", \"mean_ms\": " << JsonNumber(r.st.mean) << ", \"min_ms\": " << JsonNumber(r.st.min)
           << ", \"max_ms\": " << JsonNumber(r.st.max) << ", \"stddev_ms\": " << JsonNumber(r.st.stddev) << ", \"output_mpix_per_s\": " << JsonNumber(r.mpixPerSec)
           << ", \"input_checksum\": " << JsonStr(r.inputChecksum) << ", \"shader_fingerprint\": " << JsonStr(r.shaderFp) << ", \"model_fingerprint\": " << JsonStr(r.modelFp)
           << ", \"error\": " << JsonStr(r.error) << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    js << "  ],\n  \"workloads_failed\": " << failures << ",\n  \"warmup_iterations\": " << warmup << ",\n  \"measured_iterations\": " << iters << "\n}\n";
    std::ofstream(dir / "summary.json") << js.str();

    const gpu::AdapterInfo& a = bc.ctx->Adapter();
    std::ostringstream env;
    env << "{\n  \"source_revision\": " << JsonStr(bc.sourceRevision) << ",\n  \"build_configuration\": " << JsonStr(bc.buildConfiguration)
        << ",\n  \"adapter\": {\"name\": " << JsonStr(a.name) << ", \"vendor_id\": " << a.vendorId << ", \"device_id\": " << a.deviceId << ", \"driver_version\": " << JsonStr(a.driverVersion)
        << ", \"max_shader_model\": " << JsonStr(a.maxShaderModel) << ", \"software\": " << (a.software ? "true" : "false") << "},\n  \"queue\": \"compute\",\n  \"timestamp_frequency_hz\": "
        << bc.ctx->TimestampFrequency() << ",\n  \"debug_layer\": " << (bc.debugLayer ? "true" : "false") << ",\n  \"gpu_based_validation\": false,\n"
        << "  \"resource_formats\": \"per-workload (see workload_results.csv input_format/output_format)\",\n  \"timing_boundary\": \"two timestamps around one Dispatch; UAV barrier between dispatches sits outside the pair; no presentation, GUI, readback or metrics\",\n"
        << "  \"output_resource\": \"same UAV reused for every dispatch\",\n  \"diagnostic_outputs\": false,\n  \"seed\": " << seed << ",\n  \"shader_dir\": " << JsonStr(bc.shaderDir.string()) << "\n}\n";
    std::ofstream(dir / "environment.json") << env.str();

    std::ofstream rep(dir / "report.md");
    rep << "# Benchmark " << runId << "\n\nAdapter: " << a.name << " (driver " << a.driverVersion << "), compute queue, timestamp frequency " << bc.ctx->TimestampFrequency()
        << " Hz, debug layer " << (bc.debugLayer ? "ON (timings not representative)" : "off") << ".\nWarm-up " << warmup << ", measured " << iters << ". Dispatch-only GPU time.\n\n"
        << "| workload | method | in fmt | out fmt | input | median ms | p99 ms | Mpix/s | status |\n|---|---|---|---|---|---:|---:|---:|---|\n";
    for (const Row& r : rows)
        rep << "| " << r.name << " | " << r.method << " | " << r.inputFormat << " | " << r.outputFormat << " | " << r.inW << "x" << r.inH << " | " << r.st.median << " | " << r.st.p99 << " | " << r.mpixPerSec << " | " << r.status << (r.error.empty() ? "" : ": " + r.error) << " |\n";
    std::cout << "results -> " << dir.string() << "\n";
    return failures ? 1 : 0;
}

}  // namespace studio
