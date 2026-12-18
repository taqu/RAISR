// Command implementations of raisr_gpu_test: inference, diagnostics dump, probes, fixture suite, benchmark.
#pragma once
#include <filesystem>
#include <map>
#include <string>

#include "D3D12Context.h"
#include "GpuResources.h"
#include "raisr/Model.h"

namespace gpu {

struct CliOptions
{
    std::map<std::string, std::string> values;     // --key value
    std::map<std::string, bool> flags;             // --flag
    bool Has(const std::string& k) const { return values.count(k) != 0; }
    std::string Get(const std::string& k, const std::string& d = "") const { auto it = values.find(k); return it == values.end() ? d : it->second; }
    bool Flag(const std::string& k) const { auto it = flags.find(k); return it != flags.end() && it->second; }
};

struct Environment
{
    D3D12Context* ctx = nullptr;
    std::filesystem::path shaderDir;
    raisr::Model model;
    raisr::ShaderSpec spec;
    std::string specSource;
};

std::vector<uint8_t> ReadBinary(const std::filesystem::path& p);
void WriteText(const std::filesystem::path& p, const std::string& text);
std::string AdapterJson(const AdapterInfo& a, uint64_t timestampFrequency);

// Loads the model + shader_config.json and verifies compatibility (throws raisr::ModelError).
void LoadEnvironment(Environment& env, const std::filesystem::path& modelDir, const std::filesystem::path& shaderDir);

int RunInference(Environment& env, const CliOptions& opt);   // --input/--output[/--mode/--hash-map/--dump-intermediates/--output-dir]
int RunProbes(Environment& env, const CliOptions& opt);      // --probe tensor|feature --probe-input in.npy --output-dir d
int RunSuite(Environment& env, const CliOptions& opt);       // --suite fixtures --output-dir d
int RunBenchmark(Environment& env, const CliOptions& opt);
int RunDecodeTest(Environment& env, const CliOptions& opt);  // --decode-test [--decode-payload F --decode-expected F32] [--json out.json]   // --benchmark --input in.npy [--warmup --iterations --json --weights fp32|packed|cbv --output-format rgba32f|rgba16f|rgba8|r10g10b10a2 --packed-payload F]
int RunQueryFormatSupport(D3D12Context& ctx, const CliOptions& opt);  // --query-format-support [--json out.json]

}  // namespace gpu
