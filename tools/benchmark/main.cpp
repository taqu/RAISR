// RaisrBenchmark - GPU timing and output dumps for RAISR, the baselines and FSR1 (Phase 10.6 / 10.6.1).
//
// Two front ends over ONE measurement path (gpu::CollectTimestamps, see tests/gpu/TimingHarness.h):
//
//   Job mode (Phase 10.6.1):
//     RaisrBenchmark --jobs jobs.tsv --out DIR [--adapter-index N] [--debug-layer] [--pix]
//     jobs.tsv, tab separated, executed in file order:
//       method <id> <kind: baseline|raisr|fsr1_easu|fsr1_easu_rcas> <shaderDir> [<modelDir>]
//       time   <block> <id> <lrW> <lrH> <input.npy> <repetition> <batch> <warmup> <iterations> <empty 0|1>
//       dump   <id> <input.npy> <output.npy> [<hash.npy>]
//       rcas   <id> <hr_input.npy> <output.npy> <lrW> <lrH>
//     Writes DIR/adapter.json and, for time jobs, DIR/raw_samples.jsonl + DIR/blocks.jsonl (never appended to).
//
//   Legacy mode (Phase 10.6 command line): --shader-dir [--model-dir --label --methods --resolutions --warmup
//     --iterations --repetitions --fsr1-sharpness --output --no-validate]. Keeps the original submission pattern
//     (RAISR/baselines: all iterations in one list; FSR1: submit and wait per iteration) and result layout.
//
// Exit codes: 0 OK, 1 error, 2 usage, 10 no GPU, 11 unsupported shader model.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "D3D12Context.h"
#include "Fsr1Session.h"
#include "GpuResources.h"
#include "GpuValidation.h"
#include "NpyIO.h"
#include "TimingHarness.h"
#include "raisr/Model.h"

#include <DXProgrammableCapture.h>   // after windows / dxgi

namespace fs = std::filesystem;
using namespace gpu;

namespace {

std::string EscJson(const std::string& s)
{
    std::string o;
    for (char c : s) { if (c == '"' || c == '\\') o += '\\'; o += c; }
    return o;
}

std::vector<std::string> Split(const std::string& s, char d)
{
    std::vector<std::string> v;
    std::string t;
    for (char c : s)
    {
        if (c == d) { v.push_back(t); t.clear(); }
        else t += c;
    }
    v.push_back(t);
    return v;
}

long long UnixMs()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

struct Method
{
    std::string id, kind;
    fs::path shaderDir, modelDir;
    std::unique_ptr<Environment> env;   // RAISR only
};

// A method instantiated at one input size. Exactly one of raisr/fsr1 is set.
struct Instance
{
    std::unique_ptr<RaisrSession> raisr;
    std::unique_ptr<Fsr1Session> fsr1;
    bool rcas = false;

    GpuOperation Operation() { return raisr ? raisr->Operation() : fsr1->Operation(rcas); }
    DispatchOutput Dispatch() { return raisr ? raisr->Dispatch() : (rcas ? fsr1->DispatchEasuRcas() : fsr1->DispatchEasu()); }
};

Instance Instantiate(D3D12Context& ctx, const Method& m, uint32_t w, uint32_t h, const std::vector<float>& rgb, float sharpness,
                     uint32_t mode = kModeRaw)
{
    Instance in;
    if (m.kind == "fsr1_easu" || m.kind == "fsr1_easu_rcas")
    {
        Fsr1Config cfg;
        cfg.easuDxil = ReadBinary(m.shaderDir / "fsr1_easu.dxil");
        cfg.rcasDxil = ReadBinary(m.shaderDir / "fsr1_rcas.dxil");
        cfg.sharpness = sharpness;
        in.fsr1 = std::make_unique<Fsr1Session>(ctx, std::move(cfg));
        in.fsr1->SetInput(w, h, rgb);
        in.rcas = m.kind == "fsr1_easu_rcas";
        return in;
    }
    SessionConfig c;
    c.mode = mode;
    std::vector<float> weights;
    if (m.kind == "raisr")
    {
        const raisr::ModelMetadata& meta = m.env->model.meta;
        c.hashCount = static_cast<uint32_t>(meta.hashCount);
        c.taps = static_cast<uint32_t>(meta.ActiveTaps());
        c.angleBins = meta.angleBins; c.strengthBins = meta.strengthBins; c.coherenceBins = meta.coherenceBins;
        c.dxil = ReadBinary(m.shaderDir / (mode == kModeRaw ? "raisr_raw.dxil" : "raisr_debug.dxil"));
        c.sessionName = m.id;
        weights = m.env->model.weights;
    }
    else   // baseline: shares the RAISR root signature; the weight buffer is bound but never read
    {
        c.hashCount = 1; c.taps = 1; c.angleBins = c.strengthBins = c.coherenceBins = 1;
        c.dxil = ReadBinary(m.shaderDir / ("baseline_" + m.id + ".dxil"));
        c.sessionName = m.id;
        weights.assign(4, 0.0f);
    }
    in.raisr = std::make_unique<RaisrSession>(ctx, std::move(c));
    in.raisr->SetWeights(weights);
    in.raisr->SetInput(w, h, rgb, nullptr);
    return in;
}

void LoadMethod(D3D12Context& ctx, Method& m)
{
    static const char* kinds[] = {"baseline", "raisr", "fsr1_easu", "fsr1_easu_rcas"};
    if (std::find(std::begin(kinds), std::end(kinds), m.kind) == std::end(kinds)) throw std::runtime_error("unknown method kind: " + m.kind);
    if (m.kind != "raisr") return;
    m.env = std::make_unique<Environment>();
    LoadEnvironment(*m.env, m.modelDir, m.shaderDir);   // throws on an incompatible model / shader pair
    m.env->ctx = &ctx;
    if (m.env->spec.sourceWeightsSha256 != m.env->model.meta.weightsSha256)
        throw std::runtime_error(m.id + ": shader in " + m.shaderDir.string() + " was specialized from a different weight file than " + m.modelDir.string());
}

std::vector<float> LoadRgb(const fs::path& p, uint32_t& w, uint32_t& h)
{
    const NpyArray a = LoadNpy(p);
    if (a.shape.size() != 3 || a.shape[2] != 3) throw std::runtime_error(p.string() + ": expected (H, W, 3)");
    h = static_cast<uint32_t>(a.shape[0]);
    w = static_cast<uint32_t>(a.shape[1]);
    return NpyToFloat(a);
}

void SaveOutput(const fs::path& p, const DispatchOutput& o)
{
    for (const auto& e : o.debugLayerErrors) std::cerr << "D3D12 ERROR: " << e << "\n";
    if (!o.debugLayerErrors.empty()) throw std::runtime_error("debug layer reported errors");
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    SaveNpy(p, {o.outputHeight, o.outputWidth, 4}, o.rgba.data());
}

struct Options
{
    fs::path jobs, outDir;
    int adapterIndex = -1;
    bool debugLayer = false, pix = false;
    // legacy
    fs::path shaderDir, modelDir, output = "artifacts/phase10_6/gpu/validated_timings.json";
    std::string label;
    std::vector<std::string> methods = {"bilinear", "bicubic", "lanczos2", "fsr1_easu", "fsr1_easu_rcas", "raisr"};
    std::vector<std::pair<uint32_t, uint32_t>> resolutions = {{960, 540}, {1280, 720}, {1920, 1080}};
    uint32_t warmup = 30, iterations = 200, repetitions = 3;
    float fsr1Sharpness = 0.3f;
    bool noValidate = false;
};

Options ParseArgs(int argc, char** argv)
{
    Options a;
    for (int i = 1; i < argc; ++i)
    {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
            return argv[++i];
        };
        auto u32 = [&]() { return static_cast<uint32_t>(std::stoul(val())); };
        if      (k == "--jobs")           a.jobs = val();
        else if (k == "--out")            a.outDir = val();
        else if (k == "--debug-layer")    a.debugLayer = true;
        else if (k == "--pix")            a.pix = true;
        else if (k == "--adapter-index")  a.adapterIndex = std::stoi(val());
        else if (k == "--shader-dir")     a.shaderDir = val();
        else if (k == "--model-dir")      a.modelDir = val();
        else if (k == "--label")          a.label = val();
        else if (k == "--output")         a.output = val();
        else if (k == "--warmup")         a.warmup = u32();
        else if (k == "--iterations")     a.iterations = u32();
        else if (k == "--repetitions")    a.repetitions = u32();
        else if (k == "--fsr1-sharpness") a.fsr1Sharpness = std::stof(val());
        else if (k == "--no-validate")    a.noValidate = true;
        else if (k == "--methods")        a.methods = Split(val(), ',');
        else if (k == "--resolutions")
        {
            a.resolutions.clear();
            for (const auto& r : Split(val(), ','))
            {
                const auto p = Split(r, 'x');
                if (p.size() != 2) throw std::runtime_error("bad resolution: " + r);
                a.resolutions.push_back({static_cast<uint32_t>(std::stoul(p[0])), static_cast<uint32_t>(std::stoul(p[1]))});
            }
        }
        else throw std::runtime_error("unknown option: " + k);
    }
    if (a.jobs.empty() && a.shaderDir.empty()) throw std::runtime_error("--jobs/--out or --shader-dir is required");
    if (!a.jobs.empty() && a.outDir.empty()) throw std::runtime_error("--jobs needs --out");
    return a;
}

void RunJobs(D3D12Context& ctx, const Options& opt)
{
    std::ifstream f(opt.jobs);
    if (!f) throw std::runtime_error("cannot open " + opt.jobs.string());
    std::vector<std::vector<std::string>> jobs;
    for (std::string line; std::getline(f, line);)
    {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty() && line[0] != '#') jobs.push_back(Split(line, '\t'));
    }

    fs::create_directories(opt.outDir);
    const fs::path samplesPath = opt.outDir / "raw_samples.jsonl", blocksPath = opt.outDir / "blocks.jsonl";
    if (fs::exists(samplesPath)) throw std::runtime_error(samplesPath.string() + " already exists; use a fresh run directory");

    std::map<std::string, Method> methods;
    bool anyTime = false;
    for (const auto& j : jobs)   // load and check every method before the first timed block
    {
        if (j[0] == "time") anyTime = true;
        if (j[0] != "method") continue;
        if (j.size() < 4) throw std::runtime_error("method job needs id, kind, shaderDir");
        Method m{j[1], j[2], j[3], j.size() > 4 ? fs::path(j[4]) : fs::path(), nullptr};
        LoadMethod(ctx, m);
        if (!methods.emplace(m.id, std::move(m)).second) throw std::runtime_error("duplicate method id: " + j[1]);
    }
    auto find = [&](const std::string& id) -> Method& {
        const auto it = methods.find(id);
        if (it == methods.end()) throw std::runtime_error("unknown method: " + id);
        return it->second;
    };

    WriteText(opt.outDir / "adapter.json", "{\"adapter\": " + AdapterJson(ctx.Adapter(), ctx.TimestampFrequency()) +
              ", \"debug_layer\": " + (ctx.DebugLayerEnabled() ? "true" : "false") + "}\n");
    std::ofstream samples, blocks;
    if (anyTime)
    {
        samples.open(samplesPath, std::ios::binary);
        blocks.open(blocksPath, std::ios::binary);
    }

    for (const auto& j : jobs)
    {
        if (j[0] == "method") continue;
        if (j[0] == "time" && j.size() == 11)
        {
            Method& m = find(j[2]);
            const uint32_t lrW = std::stoul(j[3]), lrH = std::stoul(j[4]), rep = std::stoul(j[6]), batch = std::stoul(j[7]),
                           warmup = std::stoul(j[8]), iterations = std::stoul(j[9]);
            const bool empty = j[10] == "1";
            uint32_t w = 0, h = 0;
            const std::vector<float> rgb = LoadRgb(j[5], w, h);
            if (w != lrW || h != lrH) throw std::runtime_error("input size does not match the job: " + j[5]);
            Instance in = Instantiate(ctx, m, w, h, rgb, opt.fsr1Sharpness);
            GpuOperation op = in.Operation();
            if (empty) op.record = [](ID3D12GraphicsCommandList*) {};
            const std::string marker = m.id + "|" + j[3] + "x" + j[4] + "|" + (in.rcas ? "easu+rcas" : "single") + "|rep" + j[6] + (empty ? "|empty" : "");
            const long long t0 = UnixMs();
            const auto ticks = CollectTimestamps(ctx, op, warmup, iterations, batch, std::wstring(marker.begin(), marker.end()));
            const long long t1 = UnixMs();
            TicksToMs(ticks, ctx.TimestampFrequency());   // rejects reversed timestamps
            for (size_t i = 0; i < ticks.size(); ++i)
                samples << "{\"block\": " << j[1] << ", \"method\": \"" << EscJson(m.id) << "\", \"lr_w\": " << w << ", \"lr_h\": " << h
                        << ", \"repetition\": " << rep << ", \"iteration\": " << i << ", \"batch_size\": " << batch << ", \"warmup\": " << warmup
                        << ", \"empty_bracket\": " << (empty ? "true" : "false") << ", \"start_tick\": " << ticks[i].start
                        << ", \"end_tick\": " << ticks[i].end << ", \"frequency_hz\": " << ctx.TimestampFrequency() << "}\n";
            blocks << "{\"block\": " << j[1] << ", \"method\": \"" << EscJson(m.id) << "\", \"lr_w\": " << w << ", \"lr_h\": " << h
                   << ", \"repetition\": " << rep << ", \"batch_size\": " << batch << ", \"empty_bracket\": " << (empty ? "true" : "false")
                   << ", \"unix_ms_start\": " << t0 << ", \"unix_ms_end\": " << t1 << "}\n";
        }
        else if (j[0] == "dump" && (j.size() == 4 || j.size() == 5))
        {
            Method& m = find(j[1]);
            uint32_t w = 0, h = 0;
            const std::vector<float> rgb = LoadRgb(j[2], w, h);
            Instance in = Instantiate(ctx, m, w, h, rgb, opt.fsr1Sharpness);
            const DispatchOutput out = in.Dispatch();
            SaveOutput(j[3], out);
            if (j.size() == 5 && m.kind == "raisr")   // diagnostic build: hash index per LR pixel; output must equal the raw build
            {
                Instance dbg = Instantiate(ctx, m, w, h, rgb, opt.fsr1Sharpness, kModeDebug);
                const DispatchOutput d = dbg.Dispatch();
                if (d.rgba != out.rgba) throw std::runtime_error(m.id + ": raw and debug builds differ for " + j[2]);
                std::vector<uint32_t> hash(static_cast<size_t>(w) * h);
                for (size_t i = 0; i < hash.size(); ++i) hash[i] = d.debugUint[i * 4 + 3];
                SaveNpy(j[4], {h, w}, hash.data());
            }
        }
        else if (j[0] == "rcas" && j.size() == 6)
        {
            Method& m = find(j[1]);
            const uint32_t lrW = std::stoul(j[4]), lrH = std::stoul(j[5]);
            uint32_t w = 0, h = 0;
            const std::vector<float> hr = LoadRgb(j[2], w, h);
            if (w != 2 * lrW || h != 2 * lrH) throw std::runtime_error("rcas input must be 2x the LR size");
            Instance in = Instantiate(ctx, m, lrW, lrH, std::vector<float>(static_cast<size_t>(lrW) * lrH * 3, 0.0f), opt.fsr1Sharpness);
            SaveOutput(j[3], in.fsr1->DispatchRcasOnly(hr));
        }
        else throw std::runtime_error("malformed job: " + j[0]);
    }
}

// ---- legacy mode ----------------------------------------------------------------------------------------------------

std::vector<float> MakeSyntheticRgb(uint32_t w, uint32_t h)
{
    std::vector<float> rgb(static_cast<size_t>(w) * h * 3);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x)
        {
            const float v = 0.25f + 0.5f * float(x + y) / float(w + h);
            const size_t i = (static_cast<size_t>(y) * w + x) * 3;
            rgb[i] = v; rgb[i + 1] = v * 0.9f; rgb[i + 2] = v * 0.8f;
        }
    return rgb;
}

double Percentile(std::vector<double> v, double pct)
{
    std::sort(v.begin(), v.end());
    const double k = pct / 100.0 * (v.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(k)), hi = static_cast<size_t>(std::ceil(k));
    return v[lo] + (v[hi] - v[lo]) * (k - lo);
}

std::string TimingJson(const std::vector<double>& ms)
{
    std::ostringstream s;
    s.precision(17);
    s << "{\"min\":" << *std::min_element(ms.begin(), ms.end()) << ",\"median\":" << Percentile(ms, 50)
      << ",\"mean\":" << std::accumulate(ms.begin(), ms.end(), 0.0) / ms.size() << ",\"p95\":" << Percentile(ms, 95)
      << ",\"p99\":" << Percentile(ms, 99) << ",\"max\":" << *std::max_element(ms.begin(), ms.end()) << "}";
    return s.str();
}

std::string ResLabel(uint32_t w, uint32_t h)
{
    if (w == 960 && h == 540) return "FHD";
    if (w == 1280 && h == 720) return "QHD";
    if (w == 1920 && h == 1080) return "4K";
    return std::to_string(w) + "x" + std::to_string(h);
}

void RunLegacy(D3D12Context& ctx, const Options& opt)
{
    if (fs::exists(opt.output)) throw std::runtime_error(opt.output.string() + " already exists; refusing to append or overwrite");
    if (opt.iterations == 0 || opt.repetitions == 0) throw std::runtime_error("--iterations and --repetitions must be > 0");
    std::vector<Method> methods;
    for (const std::string& id : opt.methods)
    {
        Method m;
        m.id = id;
        m.shaderDir = opt.shaderDir;
        if (id == "raisr")
        {
            if (opt.modelDir.empty()) throw std::runtime_error("method 'raisr' needs --model-dir");
            m.kind = "raisr"; m.modelDir = opt.modelDir;
        }
        else if (id == "bilinear" || id == "bicubic" || id == "lanczos2") m.kind = "baseline";
        else if (id == "fsr1_easu" || id == "fsr1_easu_rcas") m.kind = id;
        else throw std::runtime_error("unknown method: " + id);
        LoadMethod(ctx, m);
        methods.push_back(std::move(m));
    }

    std::ostringstream out;
    out << "[\n";
    bool first = true;
    for (const auto& [w, h] : opt.resolutions)
        for (const Method& m : methods)
        {
            const std::vector<float> rgb = MakeSyntheticRgb(w, h);
            Instance in = Instantiate(ctx, m, w, h, rgb, opt.fsr1Sharpness);
            std::string note = "skipped";
            if (!opt.noValidate)
            {
                const DispatchOutput o = in.Dispatch();
                for (float v : o.rgba) if (!std::isfinite(v)) throw std::runtime_error(m.id + ": non-finite output");
                if (std::all_of(o.rgba.begin(), o.rgba.end(), [](float v) { return v == 0.0f; }))
                    throw std::runtime_error(m.id + ": all-zero output");
                note = "OK";   // smoke check only: says nothing about numerical accuracy
            }
            const uint32_t batch = in.raisr ? std::max(opt.iterations, opt.warmup) : 1;
            out << (first ? "" : ",\n") << "  {\n"
                << "    \"method\": \"" << EscJson(m.kind == "raisr" ? "raisr" : m.id) << "\",\n"
                << "    \"label\": \"" << EscJson(opt.label) << "\",\n"
                << "    \"resolution_label\": \"" << ResLabel(w, h) << "\",\n"
                << "    \"lr_w\": " << w << ", \"lr_h\": " << h << ", \"hr_w\": " << 2 * w << ", \"hr_h\": " << 2 * h << ",\n"
                << "    \"validated\": " << (note == "OK" ? "true" : "false") << ",\n"
                << "    \"validation_note\": \"" << note << "\",\n"
                << "    \"adapter\": " << AdapterJson(ctx.Adapter(), ctx.TimestampFrequency()) << ",\n"
                << "    \"protocol\": {\"warmup\": " << opt.warmup << ", \"iterations\": " << opt.iterations << "},\n"
                << "    \"repetitions\": [";
            first = false;
            std::cout << "  " << ResLabel(w, h) << " " << m.id << " " << note;
            for (uint32_t r = 0; r < opt.repetitions; ++r)
            {
                const auto ms = TicksToMs(CollectTimestamps(ctx, in.Operation(), opt.warmup, opt.iterations, batch,
                                                            std::wstring(m.id.begin(), m.id.end())), ctx.TimestampFrequency());
                out << (r ? ", " : "") << "{\"gpu_ms\": " << TimingJson(ms) << "}";
                if (r == 0) std::cout << " median=" << Percentile(ms, 50) << "ms\n";
            }
            out << "]\n  }";
        }
    out << "\n]\n";
    if (opt.output.has_parent_path()) fs::create_directories(opt.output.parent_path());
    WriteText(opt.output, out.str());
    std::cout << "Results written to " << opt.output.string() << "\n";
}

}  // namespace

int main(int argc, char** argv)
{
    Options opt;
    try { opt = ParseArgs(argc, argv); }
    catch (const std::exception& e) { std::cerr << "usage error: " << e.what() << "\n"; return 2; }

    try
    {
        // PIX programmatic capture: the interface exists only when launched under PIX (pixtool programmatic-capture).
        ComPtr<IDXGraphicsAnalysis> pix;
        if (opt.pix && FAILED(DXGIGetDebugInterface1(0, IID_PPV_ARGS(&pix))))
            throw std::runtime_error("--pix requires the process to be launched by PIX (pixtool launch ... programmatic-capture)");

        D3D12Context ctx;
        ContextOptions co;
        co.adapterIndex = opt.adapterIndex;
        co.debugLayer = opt.debugLayer;
        std::string msg;
        const GpuStatus st = ctx.Init(co, msg);
        if (st != GpuStatus::Ok)
        {
            std::cerr << "STATUS: " << ToString(st) << "  " << msg << "\n";
            return st == GpuStatus::SkippedNoGpu ? 10 : 11;
        }
        if (opt.debugLayer && !ctx.DebugLayerEnabled()) throw std::runtime_error("debug layer requested but unavailable");
        std::cout << "GPU: " << ctx.Adapter().name << (ctx.DebugLayerEnabled() ? "  [debug layer ON]" : "") << "\n";

        if (pix) pix->BeginCapture();
        if (!opt.jobs.empty()) RunJobs(ctx, opt);
        else RunLegacy(ctx, opt);
        if (pix) pix->EndCapture();

        for (const auto& e : ctx.DrainDebugErrors()) { std::cerr << "D3D12 ERROR: " << e << "\n"; return 1; }
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
