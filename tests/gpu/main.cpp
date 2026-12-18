// raisr_gpu_test - noninteractive Direct3D 12 validation harness for the Phase 3 HLSL reference shader.
//
// Exit codes: 0 OK, 1 validation/execution failure, 2 usage error, 10 SKIPPED_NO_GPU, 11 SKIPPED_UNSUPPORTED_SHADER_MODEL,
//             12 SKIPPED_MISSING_MODEL (model or shader artefacts absent / incompatible). A skip is NOT a GPU validation pass.
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <vector>

#include "GpuValidation.h"

namespace {

const std::set<std::string> kValueOptions = {"model", "shader-dir", "input", "output", "output-dir", "mode", "hash-map", "adapter-index", "adapter-name",
                                             "probe", "probe-input", "suite", "warmup", "iterations", "json", "label", "weights", "output-format", "input-format",
                                             "packed-payload", "decode-payload", "decode-expected", "probe-dxil", "shader-file"};
const std::set<std::string> kFlagOptions = {"warp", "debug-layer", "dump-intermediates", "benchmark", "list-adapters", "decode-test", "query-format-support", "help"};

void Usage()
{
    std::cerr <<
        "raisr_gpu_test --model <export dir> --shader-dir <dir with *.dxil + shader_config.json> [adapter options] <command>\n"
        "  adapter:  --adapter-index N | --adapter-name SUBSTR | --warp (software; functional only)   --debug-layer\n"
        "  --list-adapters\n"
        "  inference:   --input in.npy --output out.npy [--mode raw|fixed-hash|debug|fixed-hash-debug] [--hash-map h.npy]\n"
        "               [--dump-intermediates --output-dir DIR]\n"
        "  probes:      --probe tensor|feature --probe-input in.npy --output-dir DIR\n"
        "  suite:       --suite tests/fixtures/phase3_golden --output-dir DIR\n"
        "  benchmark:   --benchmark --input in.npy [--warmup 100] [--iterations 500] [--json out.json] [--label NAME]\n"
        "  weights:     --weights fp32|packed|cbv (inference/benchmark; selects raisr_*_packed / raisr_*_cbv DXIL)  [--packed-payload F.bin]\n"
        "  decode:      --decode-test [--decode-payload F.bin --decode-expected F32.bin] [--json out.json]   (exhaustive binary16 f16tof32 check)\n"
        "  benchmark format: --output-format rgba32f|rgba16f|rgba8   --input-format rgba32f|rgba16f|rgba8\n";
}

}  // namespace

// Expand @filename response-file arguments in-place. Each non-blank, non-# line in the file is one argument.
// Needed because some launchers (pixtool --command-line=) cannot pass arguments with spaces.
std::vector<std::string> ExpandResponseFiles(int argc, char** argv)
{
    std::vector<std::string> args;
    for (int i = 0; i < argc; ++i)
    {
        if (i > 0 && argv[i][0] == '@')
        {
            std::ifstream f(argv[i] + 1);
            if (!f) { std::cerr << "cannot open response file: " << (argv[i] + 1) << "\n"; args.push_back(argv[i]); continue; }
            std::string line;
            while (std::getline(f, line))
            {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
                if (!line.empty() && line[0] != '#') args.push_back(line);
            }
        }
        else args.push_back(argv[i]);
    }
    return args;
}

int main(int argc, char** argv)
{
    std::vector<std::string> argvExpanded = ExpandResponseFiles(argc, argv);
    std::vector<const char*> argvPtrs;
    for (const auto& a : argvExpanded) argvPtrs.push_back(a.c_str());
    argc = static_cast<int>(argvPtrs.size());
    argv = const_cast<char**>(argvPtrs.data());

    gpu::CliOptions opt;
    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        if (a.rfind("--", 0) != 0) { std::cerr << "unexpected argument " << a << "\n"; Usage(); return 2; }
        a = a.substr(2);
        if (kFlagOptions.count(a)) opt.flags[a] = true;
        else if (kValueOptions.count(a) && i + 1 < argc) opt.values[a] = argv[++i];
        else { std::cerr << "unknown or incomplete option --" << a << "\n"; Usage(); return 2; }
    }
    if (opt.Flag("help") || argc == 1) { Usage(); return opt.Flag("help") ? 0 : 2; }

    try
    {
        if (opt.Flag("list-adapters"))
        {
            for (const auto& a : gpu::D3D12Context::EnumerateAdapters()) std::cout << gpu::AdapterJson(a, 0) << "\n";
            return 0;
        }

        if (opt.Flag("query-format-support"))
        {
            gpu::ContextOptions co2;
            co2.warp = opt.Flag("warp");
            co2.debugLayer = opt.Flag("debug-layer");
            if (opt.Has("adapter-index")) co2.adapterIndex = std::stoi(opt.Get("adapter-index"));
            co2.adapterName = opt.Get("adapter-name");
            gpu::D3D12Context ctx2;
            std::string msg2;
            gpu::GpuStatus st2 = ctx2.Init(co2, msg2);
            if (st2 != gpu::GpuStatus::Ok) { std::cerr << "STATUS: " << gpu::ToString(st2) << " (" << msg2 << ")\n"; return st2 == gpu::GpuStatus::SkippedNoGpu ? 10 : 11; }
            return gpu::RunQueryFormatSupport(ctx2, opt);
        }

        gpu::ContextOptions co;
        co.warp = opt.Flag("warp");
        co.debugLayer = opt.Flag("debug-layer");
        if (opt.Has("adapter-index")) co.adapterIndex = std::stoi(opt.Get("adapter-index"));
        co.adapterName = opt.Get("adapter-name");
        gpu::D3D12Context ctx;
        std::string message;
        gpu::GpuStatus st = ctx.Init(co, message);
        if (st != gpu::GpuStatus::Ok)
        {
            std::cout << "STATUS: " << gpu::ToString(st) << " (" << message << ")\n";
            return st == gpu::GpuStatus::SkippedNoGpu ? 10 : 11;
        }
        const auto& ad = ctx.Adapter();
        std::cout << "adapter: " << ad.name << " vendor=0x" << std::hex << ad.vendorId << " device=0x" << ad.deviceId << std::dec << " driver=" << ad.driverVersion
                  << " vram=" << ad.dedicatedVideoMemory / (1024 * 1024) << "MiB SM=" << ad.maxShaderModel << (ad.software ? " [SOFTWARE]" : "") << "\n";

        gpu::Environment env;
        env.ctx = &ctx;
        if (!opt.Has("model") || !opt.Has("shader-dir")) { std::cerr << "--model and --shader-dir are required\n"; return 2; }
        try
        {
            gpu::LoadEnvironment(env, opt.Get("model"), opt.Get("shader-dir"));
        }
        catch (const std::exception& e)
        {
            std::cout << "STATUS: SKIPPED_MISSING_MODEL (" << e.what() << ")\n";
            return 12;
        }
        int rc;
        if (opt.Has("probe")) rc = gpu::RunProbes(env, opt);
        else if (opt.Has("suite")) rc = gpu::RunSuite(env, opt);
        else if (opt.Flag("decode-test")) rc = gpu::RunDecodeTest(env, opt);
        else if (opt.Flag("benchmark")) rc = gpu::RunBenchmark(env, opt);
        else if (opt.Has("input")) rc = gpu::RunInference(env, opt);
        else { std::cerr << "no command given\n"; Usage(); return 2; }
        for (const auto& e : ctx.DrainDebugErrors()) { std::cerr << "D3D12 ERROR: " << e << "\n"; rc = 1; }
        std::cout << "STATUS: " << (rc == 0 ? "PASS" : "FAIL") << "\n";
        return rc;
    }
    catch (const std::exception& e)
    {
        std::cerr << "ERROR: " << e.what() << "\nSTATUS: FAIL\n";
        return 1;
    }
}
