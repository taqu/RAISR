#include "GpuValidation.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>

#include "NpyIO.h"
#include "raisr/ShaderParameters.h"

namespace fs = std::filesystem;

namespace gpu {
namespace {

std::string Esc(const std::string& s)
{
    std::string o;
    for (char c : s) { if (c == '"' || c == '\\') o.push_back('\\'); o.push_back(c); }
    return o;
}

// --shader-file NAME.dxil: run a different shader that shares the RAISR root signature (diagnostic / baseline shaders). Empty = normal selection.
std::string g_shaderFileOverride;

const char* ModeBase(uint32_t mode)
{
    switch (mode)
    {
    case kModeRaw: return "raisr_raw";
    case kModeFixedHash: return "raisr_fixed_hash";
    case kModeDebug: return "raisr_debug";
    default: return "raisr_fixed_hash_debug";
    }
}

// raisr_raw[.dxil] (fp32, RGBA32F)  |  raisr_raw_packed  |  raisr_raw_cbv  |  ..._rgba16f / _rgba8 for the practical output formats.
std::string ModeFile(uint32_t mode, WeightStorage storage = WeightStorage::Fp32Structured, raisr::TextureFormat fmt = raisr::TextureFormat::Rgba32F)
{
    std::string n = ModeBase(mode);
    if (storage == WeightStorage::PackedFp16) n += "_packed";
    if (storage == WeightStorage::Fp32Cbv) n += "_cbv";
    if (fmt == raisr::TextureFormat::Rgba16F) n += "_rgba16f";
    if (fmt == raisr::TextureFormat::Rgba8) n += "_rgba8";
    return n + ".dxil";
}

uint32_t ParseMode(const std::string& s)
{
    if (s == "raw") return kModeRaw;
    if (s == "fixed-hash") return kModeFixedHash;
    if (s == "debug") return kModeDebug;
    if (s == "fixed-hash-debug") return kModeFixedHashDebug;
    throw std::runtime_error("unknown --mode '" + s + "' (raw | fixed-hash | debug | fixed-hash-debug)");
}

std::unique_ptr<RaisrSession> MakeSession(Environment& env, uint32_t mode, WeightStorage storage = WeightStorage::Fp32Structured,
                                          raisr::TextureFormat outFmt = raisr::TextureFormat::Rgba32F,
                                          raisr::TextureFormat inFmt = raisr::TextureFormat::Rgba32F)
{
    SessionConfig c;
    c.mode = mode;
    c.weightStorage = storage;
    c.outputFormat = outFmt;
    c.inputFormat = inFmt;
    c.dxil = ReadBinary(env.shaderDir / (g_shaderFileOverride.empty() ? ModeFile(mode, storage, outFmt) : g_shaderFileOverride));
    c.hashCount = static_cast<uint32_t>(env.model.meta.hashCount);
    c.taps = static_cast<uint32_t>(env.model.meta.ActiveTaps());
    c.angleBins = env.model.meta.angleBins; c.strengthBins = env.model.meta.strengthBins; c.coherenceBins = env.model.meta.coherenceBins;
    auto s = std::make_unique<RaisrSession>(*env.ctx, std::move(c));
    s->SetWeights(env.model.weights);
    return s;
}

struct Image
{
    uint32_t w = 0, h = 0;
    std::vector<float> rgb;
};

// If --packed-payload FILE is given, the bytes the harness uploads (its own binary16 conversion) must equal the Python-generated payload.
void CheckPackedPayload(const RaisrSession& s, const CliOptions& opt)
{
    if (!opt.Has("packed-payload")) return;
    if (s.PackedPayload().empty()) throw std::runtime_error("--packed-payload requires --weights packed");
    std::vector<uint8_t> ref = ReadBinary(opt.Get("packed-payload"));
    if (ref != s.PackedPayload())
        throw std::runtime_error("harness binary16 payload differs from " + opt.Get("packed-payload") + " (" + std::to_string(ref.size()) + " vs " +
                                 std::to_string(s.PackedPayload().size()) + " bytes)");
    std::cout << "packed payload: " << ref.size() << " bytes identical to " << opt.Get("packed-payload") << "\n";
}

Image LoadImage(const fs::path& p)
{
    NpyArray a = LoadNpy(p);
    if (a.shape.size() != 3 || a.shape[2] != 3) throw std::runtime_error(p.string() + ": expected (H, W, 3) RGB array");
    Image im;
    im.h = static_cast<uint32_t>(a.shape[0]);
    im.w = static_cast<uint32_t>(a.shape[1]);
    im.rgb = NpyToFloat(a);
    return im;
}

std::vector<float> DropAlpha(const DispatchOutput& o)
{
    std::vector<float> rgb(static_cast<size_t>(o.outputWidth) * o.outputHeight * 3);
    for (size_t i = 0; i < static_cast<size_t>(o.outputWidth) * o.outputHeight; ++i)
        for (int c = 0; c < 3; ++c) rgb[3 * i + c] = o.rgba[4 * i + c];
    return rgb;
}

size_t CountNonFinite(const std::vector<float>& v)
{
    size_t n = 0;
    for (float f : v) n += std::isfinite(f) ? 0 : 1;
    return n;
}

// Splits the debug records into arrays named like the golden fixtures.
void DumpDebug(const fs::path& dir, uint32_t w, uint32_t h, const DispatchOutput& o)
{
    fs::create_directories(dir);
    const size_t n = static_cast<size_t>(w) * h;
    auto field = [&](uint32_t f) { std::vector<float> v(n); for (size_t i = 0; i < n; ++i) v[i] = o.debugFloat[i * raisr::kDebugFloatStride + f]; return v; };
    auto ufield = [&](uint32_t f) { std::vector<uint32_t> v(n); for (size_t i = 0; i < n; ++i) v[i] = o.debugUint[i * raisr::kDebugUintStride + f]; return v; };
    SaveNpy(dir / "input_lr_luma.npy", {h, w}, field(raisr::kDbgLuma).data());
    SaveNpy(dir / "gradient_x.npy", {h, w}, field(raisr::kDbgGx).data());
    SaveNpy(dir / "gradient_y.npy", {h, w}, field(raisr::kDbgGy).data());
    std::vector<float> abc(n * 3), eig(n * 2), phases(n * 4);
    for (size_t i = 0; i < n; ++i)
    {
        const float* r = &o.debugFloat[i * raisr::kDebugFloatStride];
        abc[3 * i] = r[raisr::kDbgA]; abc[3 * i + 1] = r[raisr::kDbgB]; abc[3 * i + 2] = r[raisr::kDbgC];
        eig[2 * i] = r[raisr::kDbgLambda1]; eig[2 * i + 1] = r[raisr::kDbgLambda2];
        for (int p = 0; p < 4; ++p) phases[4 * i + p] = r[raisr::kDbgPhase0 + p];
    }
    SaveNpy(dir / "tensor_abc.npy", {h, w, 3}, abc.data());
    SaveNpy(dir / "eigenvalues.npy", {h, w, 2}, eig.data());
    SaveNpy(dir / "orientation.npy", {h, w}, field(raisr::kDbgOrientation).data());
    SaveNpy(dir / "strength.npy", {h, w}, field(raisr::kDbgStrength).data());
    SaveNpy(dir / "coherence.npy", {h, w}, field(raisr::kDbgCoherence).data());
    SaveNpy(dir / "angle_bin.npy", {h, w}, ufield(0).data());
    SaveNpy(dir / "strength_bin.npy", {h, w}, ufield(1).data());
    SaveNpy(dir / "coherence_bin.npy", {h, w}, ufield(2).data());
    SaveNpy(dir / "hash.npy", {h, w}, ufield(3).data());
    SaveNpy(dir / "raw_output_phases.npy", {h, w, 4}, phases.data());
    // interleave: out[2y+py, 2x+px] = phase[py*2+px]
    std::vector<float> lum(static_cast<size_t>(4) * n), raw(static_cast<size_t>(4) * n * 3);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x)
        {
            const float* r = &o.debugFloat[(static_cast<size_t>(y) * w + x) * raisr::kDebugFloatStride];
            for (uint32_t p = 0; p < 4; ++p)
            {
                size_t hy = 2 * y + (p >> 1), hx = 2 * x + (p & 1);
                lum[hy * 2 * w + hx] = r[raisr::kDbgPhase0 + p];
                for (int c = 0; c < 3; ++c) raw[(hy * 2 * w + hx) * 3 + c] = r[raisr::kDbgRgb0 + p * 3 + c];
            }
        }
    SaveNpy(dir / "output_hr_luma.npy", {2 * h, 2 * w}, lum.data());
    SaveNpy(dir / "output_hr_rgb_unclipped.npy", {2 * h, 2 * w, 3}, raw.data());
    std::vector<float> rgb = DropAlpha(o);
    SaveNpy(dir / "output_hr_rgb.npy", {2 * h, 2 * w, 3}, rgb.data());
}

double Percentile(std::vector<double> v, double p)
{
    std::sort(v.begin(), v.end());
    if (v.empty()) return 0;
    double k = p / 100.0 * (v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(k)), hi = static_cast<size_t>(std::ceil(k));
    return v[lo] + (v[hi] - v[lo]) * (k - lo);
}

}  // namespace

std::vector<uint8_t> ReadBinary(const fs::path& p)
{
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + p.string() + " (build the shaders first)");
    std::vector<uint8_t> b(static_cast<size_t>(f.tellg()));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(b.size()));
    return b;
}

void WriteText(const fs::path& p, const std::string& t)
{
    if (!p.parent_path().empty()) fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary);
    f << t;
}

std::string AdapterJson(const AdapterInfo& a, uint64_t freq)
{
    std::ostringstream s;
    s << "{\"index\": " << a.index << ", \"name\": \"" << Esc(a.name) << "\", \"vendor_id\": " << a.vendorId << ", \"device_id\": " << a.deviceId
      << ", \"driver_version\": \"" << a.driverVersion << "\", \"dedicated_video_memory_bytes\": " << a.dedicatedVideoMemory
      << ", \"max_shader_model\": \"" << a.maxShaderModel << "\", \"software\": " << (a.software ? "true" : "false")
      << ", \"timestamp_frequency_hz\": " << freq << "}";
    return s.str();
}

void LoadEnvironment(Environment& env, const fs::path& modelDir, const fs::path& shaderDir)
{
    env.model = raisr::LoadModel(modelDir);
    env.shaderDir = shaderDir;
    env.specSource = (shaderDir / "shader_config.json").string();
    env.spec = raisr::ParseShaderSpec(raisr::ReadTextFile(shaderDir / "shader_config.json"));
    raisr::CheckShaderCompatibility(env.model.meta, env.spec);
}

int RunInference(Environment& env, const CliOptions& opt)
{
    g_shaderFileOverride = opt.Get("shader-file", "");
    const uint32_t mode = ParseMode(opt.Get("mode", opt.Flag("dump-intermediates") ? "debug" : "raw"));
    Image im = LoadImage(opt.Get("input"));
    std::vector<uint32_t> hashMap;
    if (mode & kModeFixedHash)
    {
        if (!opt.Has("hash-map")) throw std::runtime_error("--mode fixed-hash needs --hash-map");
        NpyArray h = LoadNpy(opt.Get("hash-map"));
        if (h.shape.size() != 2 || h.shape[0] != im.h || h.shape[1] != im.w) throw std::runtime_error("hash map shape must be (H, W) of the input");
        hashMap = NpyToUint32(h);
    }
    const WeightStorage storage = ParseWeightStorage(opt.Get("weights", "fp32"));
    auto session = MakeSession(env, mode, storage);
    CheckPackedPayload(*session, opt);
    session->SetInput(im.w, im.h, im.rgb, (mode & kModeFixedHash) ? &hashMap : nullptr);
    DispatchOutput out = session->Dispatch();
    std::vector<float> rgb = DropAlpha(out);
    size_t bad = CountNonFinite(rgb) + CountNonFinite(out.debugFloat);
    if (opt.Has("output")) SaveNpy(opt.Get("output"), {out.outputHeight, out.outputWidth, 3}, rgb.data());
    if ((mode & kModeDebug) && opt.Has("output-dir")) DumpDebug(opt.Get("output-dir"), im.w, im.h, out);
    std::cout << "inference: " << im.w << "x" << im.h << " -> " << out.outputWidth << "x" << out.outputHeight << " mode=" << opt.Get("mode", "raw") << " weights=" << ToString(storage)
              << " gpu_ms=" << out.gpuMs << " non_finite=" << bad << " debug_layer_errors=" << out.debugLayerErrors.size() << "\n";
    for (const auto& e : out.debugLayerErrors) std::cerr << "D3D12 ERROR: " << e << "\n";
    return (bad || !out.debugLayerErrors.empty()) ? 1 : 0;
}

int RunProbes(Environment& env, const CliOptions& opt)
{
    const std::string kind = opt.Get("probe");
    if (kind != "tensor" && kind != "feature") throw std::runtime_error("--probe must be tensor or feature");
    NpyArray in = LoadNpy(opt.Get("probe-input"));
    if (in.shape.size() != 2 || in.shape[1] != 3) throw std::runtime_error("probe input must have shape (N, 3)");
    const uint32_t n = static_cast<uint32_t>(in.shape[0]);
    std::vector<float> xyz = NpyToFloat(in);
    // --probe-dxil FILE (Phase 8): run a custom tensor-classification probe shader with the same bindings (b0 count, t0 float3, u0 floats, u1 uints).
    const fs::path probeDxil = opt.Has("probe-dxil") ? fs::path(opt.Get("probe-dxil")) : env.shaderDir / (kind == "tensor" ? "raisr_probe_tensor.dxil" : "raisr_probe_feature.dxil");
    std::vector<uint8_t> dxil = ReadBinary(probeDxil);
    ProbeOutput o = RunProbe(*env.ctx, dxil, xyz, n);
    const fs::path dir = opt.Get("output-dir", ".");
    SaveNpy(dir / (kind + "_probe_floats.npy"), {n, 8}, o.floats.data());
    SaveNpy(dir / (kind + "_probe_uints.npy"), {n, 4}, o.uints.data());
    for (const auto& e : env.ctx->DrainDebugErrors()) std::cerr << "D3D12 ERROR: " << e << "\n";
    std::cout << "probe " << kind << ": " << n << " probes\n";
    return 0;
}

int RunSuite(Environment& env, const CliOptions& opt)
{
    const fs::path root = opt.Get("suite"), out = opt.Get("output-dir", "outputs/phase3/validation");
    auto raw = MakeSession(env, kModeRaw);
    auto dbg = MakeSession(env, kModeDebug);
    auto fix = MakeSession(env, kModeFixedHashDebug);
    std::ostringstream cases;
    int failures = 0, total = 0;
    for (const char* group : {"cases", "boundary_cases"})
    {
        if (!fs::is_directory(root / group)) continue;
        std::vector<fs::path> dirs;
        for (const auto& e : fs::directory_iterator(root / group)) if (e.is_directory()) dirs.push_back(e.path());
        std::sort(dirs.begin(), dirs.end());
        for (const fs::path& d : dirs)
        {
            ++total;
            const std::string name = d.filename().string();
            std::string status = "PASS", detail;
            double ms = 0;
            try
            {
                Image im = LoadImage(d / "input_lr_rgb.npy");
                std::vector<uint32_t> hm = NpyToUint32(LoadNpy(d / "hash.npy"));
                const fs::path o = out / group / name;
                // 1. full pipeline with diagnostics
                dbg->SetInput(im.w, im.h, im.rgb, nullptr);
                DispatchOutput a = dbg->Dispatch();
                DumpDebug(o / "debug", im.w, im.h, a);
                ms = a.gpuMs;
                // 2. repeated dispatch must be bit identical (resource-state / hazard check)
                DispatchOutput a2 = dbg->Dispatch();
                if (a.rgba != a2.rgba || a.debugFloat != a2.debugFloat || a.debugUint != a2.debugUint) { status = "FAIL"; detail += "repeat-dispatch-mismatch;"; }
                // 3. production-style raw shader: must equal the diagnostic build's output
                raw->SetInput(im.w, im.h, im.rgb, nullptr);
                DispatchOutput r = raw->Dispatch();
                std::vector<float> rr = DropAlpha(r);
                SaveNpy(o / "raw" / "output_hr_rgb.npy", {r.outputHeight, r.outputWidth, 3}, rr.data());
                if (r.rgba != a.rgba) { status = "FAIL"; detail += "raw-vs-debug-output-mismatch;"; }
                // 4. fixed-hash filtering with the CPU (FP64) hash map
                fix->SetInput(im.w, im.h, im.rgb, &hm);
                DispatchOutput f = fix->Dispatch();
                DumpDebug(o / "fixed_hash", im.w, im.h, f);
                size_t bad = CountNonFinite(a.rgba) + CountNonFinite(a.debugFloat) + CountNonFinite(f.rgba) + CountNonFinite(f.debugFloat);
                if (bad) { status = "FAIL"; detail += "non-finite-output;"; }
                if (!a.debugLayerErrors.empty() || !a2.debugLayerErrors.empty() || !r.debugLayerErrors.empty() || !f.debugLayerErrors.empty())
                { status = "FAIL"; detail += "d3d12-debug-layer-errors;"; }
            }
            catch (const std::exception& e)
            {
                status = "FAIL";
                detail = e.what();
            }
            if (status != "PASS") ++failures;
            if (total > 1) cases << ",\n";
            cases << "    {\"group\": \"" << group << "\", \"case\": \"" << name << "\", \"status\": \"" << status << "\", \"gpu_ms\": " << ms
                  << ", \"detail\": \"" << Esc(detail) << "\"}";
            std::cout << status << "  " << group << "/" << name << (detail.empty() ? "" : "  " + detail) << "\n";
        }
    }
    std::ostringstream s;
    s << "{\n  \"suite\": \"" << Esc(root.string()) << "\",\n  \"execution_status\": \"" << (failures ? "FAIL" : "PASS") << "\",\n  \"cases_total\": " << total
      << ",\n  \"cases_failed\": " << failures << ",\n  \"adapter\": " << AdapterJson(env.ctx->Adapter(), env.ctx->TimestampFrequency())
      << ",\n  \"shader_spec_fingerprint\": \"" << env.spec.fingerprint << "\",\n  \"note\": \"execution-level checks only (runs, repeatability, raw==debug, finite, debug layer); numerical parity is done by tools/compare_gpu_reference.py\",\n  \"cases\": [\n"
      << cases.str() << "\n  ]\n}\n";
    WriteText(out / "suite_execution.json", s.str());
    std::cout << "suite: " << total - failures << "/" << total << " executed cleanly\n";
    return failures ? 1 : 0;
}

int RunBenchmark(Environment& env, const CliOptions& opt)
{
    g_shaderFileOverride = opt.Get("shader-file", "");
    Image im = LoadImage(opt.Get("input"));
    const uint32_t warm = static_cast<uint32_t>(std::stoul(opt.Get("warmup", "100"))), iters = static_cast<uint32_t>(std::stoul(opt.Get("iterations", "500")));
    if (iters == 0) throw std::runtime_error("--iterations must be > 0");
    const WeightStorage storage = ParseWeightStorage(opt.Get("weights", "fp32"));
    const raisr::TextureFormat outFmt = raisr::ParseTextureFormat(opt.Get("output-format", "rgba32f"));
    const raisr::TextureFormat inFmt = raisr::ParseTextureFormat(opt.Get("input-format", "rgba32f"));
    auto session = MakeSession(env, kModeRaw, storage, outFmt, inFmt);
    CheckPackedPayload(*session, opt);
    session->SetInput(im.w, im.h, im.rgb, nullptr);
    std::vector<double> ms = session->Benchmark(warm, iters);
    double sum = std::accumulate(ms.begin(), ms.end(), 0.0), mean = sum / ms.size();
    double med = Percentile(ms, 50), mn = *std::min_element(ms.begin(), ms.end());
    const double mpix = static_cast<double>(2 * im.w) * (2 * im.h) / 1e6;
    std::ostringstream s;
    s << "{\n  \"adapter\": " << AdapterJson(env.ctx->Adapter(), env.ctx->TimestampFrequency()) << ",\n"
      << "  \"input\": \"" << Esc(opt.Get("input")) << "\", \"label\": \"" << Esc(opt.Get("label", "")) << "\",\n"
      << "  \"lr\": [" << im.w << ", " << im.h << "], \"hr\": [" << 2 * im.w << ", " << 2 * im.h << "],\n"
      << "  \"warmup\": " << warm << ", \"iterations\": " << iters << ",\n"
      << "  \"gpu_ms\": {\"min\": " << mn << ", \"median\": " << med << ", \"mean\": " << mean << ", \"p95\": " << Percentile(ms, 95)
      << ", \"p99\": " << Percentile(ms, 99) << ", \"max\": " << *std::max_element(ms.begin(), ms.end()) << "},\n"
      << "  \"output_megapixels_per_second_at_median\": " << (med > 0 ? mpix / (med / 1000.0) : 0) << ",\n"
      << "  \"formats\": {\"input\": \"" << raisr::ToString(inFmt) << "\", \"output\": \"" << raisr::ToString(outFmt) << "\", \"weights\": \"" << ToString(storage)
      << "\", \"weight_bytes\": " << session->WeightBytes() << ", \"weight_allocation_bytes\": " << session->WeightAllocationBytes() << "},\n"
      << "  \"shader\": {\"file\": \"" << (g_shaderFileOverride.empty() ? ModeFile(kModeRaw, storage, outFmt) : g_shaderFileOverride) << "\", \"spec_fingerprint\": \"" << env.spec.fingerprint << "\"},\n"
      << "  \"timing\": \"D3D12 GPU timestamps around each Dispatch; the UAV barrier between dispatches is outside the timed region; no readback in the loop\",\n"
      << "  \"debug_layer\": " << (env.ctx->DebugLayerEnabled() ? "true" : "false") << ",\n"
      << "  \"samples_ms\": [";
    for (size_t i = 0; i < ms.size(); ++i) s << (i ? ", " : "") << ms[i];
    s << "]\n}\n";
    if (opt.Has("json")) WriteText(opt.Get("json"), s.str());
    std::cout << "benchmark " << im.w << "x" << im.h << ": median " << med << " ms, mean " << mean << " ms, p99 " << Percentile(ms, 99) << " ms"
              << (env.ctx->Adapter().software ? "  [SOFTWARE ADAPTER: not a hardware GPU measurement]" : "") << "\n";
    return 0;
}

namespace {

// Independent binary16 -> binary32 bit conversion (exact, subnormals normalised); used as the expected value for the device decode.
uint32_t HalfToFloatBits(uint16_t h)
{
    const uint32_t sgn = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    if (e == 0)
    {
        if (m == 0) return sgn;
        int shift = 0;
        while (!(m & 0x400u)) { m <<= 1; ++shift; }
        m &= 0x3FFu;
        return sgn | (static_cast<uint32_t>(113 - shift) << 23) | (m << 13);
    }
    if (e == 0x1Fu) return sgn | 0x7F800000u | (m << 13);
    return sgn | ((e + 112u) << 23) | (m << 13);
}

bool IsNanBits(uint32_t b) { return (b & 0x7F800000u) == 0x7F800000u && (b & 0x7FFFFFu) != 0; }

}  // namespace

// --decode-test: every binary16 pattern (65536) decoded on the device by the production expression, compared bit-exactly with an
// independent host decode (NaNs: class only).  Optional --decode-payload F.bin --decode-expected F32.bin checks a model payload too.
int RunDecodeTest(Environment& env, const CliOptions& opt)
{
    std::vector<uint8_t> dxil = ReadBinary(env.shaderDir / "phase7_decode.dxil");
    struct Set { std::string name; std::vector<uint32_t> words; std::vector<uint32_t> expected; };
    std::vector<Set> sets;
    {
        Set all;
        all.name = "exhaustive_binary16";
        const uint32_t elements = 16384;
        all.words.resize(static_cast<size_t>(elements) * 2);
        all.expected.resize(static_cast<size_t>(elements) * 4);
        for (uint32_t e = 0; e < elements; ++e)
        {
            uint16_t h[4] = {static_cast<uint16_t>(4 * e), static_cast<uint16_t>(4 * e + 1), static_cast<uint16_t>(4 * e + 2), static_cast<uint16_t>(4 * e + 3)};
            all.words[2 * e] = h[0] | (static_cast<uint32_t>(h[1]) << 16);
            all.words[2 * e + 1] = h[2] | (static_cast<uint32_t>(h[3]) << 16);
            for (int k = 0; k < 4; ++k) all.expected[4 * e + k] = HalfToFloatBits(h[k]);
        }
        sets.push_back(std::move(all));
    }
    if (opt.Has("decode-payload"))
    {
        if (!opt.Has("decode-expected")) throw std::runtime_error("--decode-payload needs --decode-expected");
        std::vector<uint8_t> pay = ReadBinary(opt.Get("decode-payload")), exp = ReadBinary(opt.Get("decode-expected"));
        if (pay.size() % 8 != 0 || exp.size() != pay.size() * 2) throw std::runtime_error("decode payload/expected size mismatch");
        Set m;
        m.name = "payload:" + fs::path(opt.Get("decode-payload")).filename().string();
        m.words.resize(pay.size() / 4);
        std::memcpy(m.words.data(), pay.data(), pay.size());
        m.expected.resize(exp.size() / 4);
        std::memcpy(m.expected.data(), exp.data(), exp.size());
        sets.push_back(std::move(m));
    }
    int failures = 0;
    std::ostringstream js;
    for (size_t si = 0; si < sets.size(); ++si)
    {
        const Set& set = sets[si];
        const uint32_t elements = static_cast<uint32_t>(set.words.size() / 2);
        std::vector<uint32_t> got = RunDecodeProbe(*env.ctx, dxil, set.words, elements);
        size_t mism = 0, subnormal = 0, nan = 0, inf = 0, zero = 0;
        for (size_t i = 0; i < got.size(); ++i)
        {
            const uint32_t want = set.expected[i], g = got[i];
            const uint32_t mag = want & 0x7FFFFFFFu;
            if (IsNanBits(want)) ++nan; else if (mag == 0x7F800000u) ++inf; else if (mag == 0) ++zero; else if (mag < 0x38800000u) ++subnormal;
            const bool ok = IsNanBits(want) ? IsNanBits(g) : (g == want);
            if (!ok) { if (mism < 8) std::cerr << "  MISMATCH " << set.name << " [" << i << "] want 0x" << std::hex << want << " got 0x" << g << std::dec << "\n"; ++mism; }
        }
        // FP32 values below 2^-14 are exactly the binary16 subnormals here (every decoded half is representable in FP32).
        std::cout << "decode " << set.name << ": " << got.size() << " values, mismatches=" << mism << " (subnormal=" << subnormal << " zero=" << zero
                  << " inf=" << inf << " nan=" << nan << ")\n";
        if (mism) ++failures;
        js << (si ? ",\n" : "") << "    {\"set\": \"" << Esc(set.name) << "\", \"values\": " << got.size() << ", \"mismatches\": " << mism
           << ", \"subnormal\": " << subnormal << ", \"zero\": " << zero << ", \"inf\": " << inf << ", \"nan\": " << nan << "}";
    }
    for (const auto& e : env.ctx->DrainDebugErrors()) { std::cerr << "D3D12 ERROR: " << e << "\n"; ++failures; }
    if (opt.Has("json"))
        WriteText(opt.Get("json"), std::string("{\n  \"test\": \"binary16_decode_f16tof32\",\n  \"adapter\": ") + AdapterJson(env.ctx->Adapter(), env.ctx->TimestampFrequency()) +
                  ",\n  \"status\": \"" + (failures ? "FAIL" : "PASS") + "\",\n  \"sets\": [\n" + js.str() + "\n  ]\n}\n");
    return failures ? 1 : 0;
}

int RunQueryFormatSupport(D3D12Context& ctx, const CliOptions& opt)
{
    struct FmtEntry { const char* name; DXGI_FORMAT fmt; };
    const FmtEntry fmts[] = {
        {"rgba32f",           DXGI_FORMAT_R32G32B32A32_FLOAT},
        {"rgba16f",           DXGI_FORMAT_R16G16B16A16_FLOAT},
        {"rgba8",             DXGI_FORMAT_R8G8B8A8_UNORM},
        {"r10g10b10a2_unorm", DXGI_FORMAT_R10G10B10A2_UNORM},
    };

    auto* dev = ctx.Device();

    // Also check optional feature TypedUAVLoadAdditionalFormats.
    D3D12_FEATURE_DATA_D3D12_OPTIONS d3dOpts = {};
    bool optsOk = SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &d3dOpts, sizeof(d3dOpts)));
    bool typedUavExtra = optsOk && d3dOpts.TypedUAVLoadAdditionalFormats;

    auto bstr = [](bool b) -> const char* { return b ? "true" : "false"; };

    std::ostringstream js;
    js << "{\n  \"adapter\": " << AdapterJson(ctx.Adapter(), ctx.TimestampFrequency()) << ",\n";
    js << "  \"TypedUAVLoadAdditionalFormats\": " << bstr(typedUavExtra) << ",\n";
    js << "  \"formats\": {\n";

    for (size_t i = 0; i < sizeof(fmts) / sizeof(fmts[0]); ++i)
    {
        D3D12_FEATURE_DATA_FORMAT_SUPPORT fs = {};
        fs.Format = fmts[i].fmt;
        bool ok = SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof(fs)));
        bool uavStore = ok && (fs.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE);
        bool uavLoad  = ok && (fs.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD);
        bool srvLoad  = ok && (fs.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE);
        js << (i ? ",\n" : "");
        js << "    \"" << fmts[i].name << "\": {"
           << " \"query_succeeded\": " << bstr(ok)
           << ", \"uav_typed_store\": " << bstr(uavStore)
           << ", \"uav_typed_load\": " << bstr(uavLoad)
           << ", \"srv_shader_sample\": " << bstr(srvLoad)
           << " }";
    }
    js << "\n  }\n}\n";

    std::cout << js.str();

    if (opt.Has("json"))
    {
        WriteText(opt.Get("json"), js.str());
        std::cout << "Written: " << opt.Get("json") << "\n";
    }
    return 0;
}

}  // namespace gpu
