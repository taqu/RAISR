// Headless benchmark runner: TOML-subset config, deterministic native test patterns, statistics, report writers.
#pragma once
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "D3D12Context.h"
#include "raisr/Upscaler.h"

namespace studio {

struct TomlTable { std::map<std::string, std::string> v; };      // values stored as text; strings unquoted
struct BenchmarkConfig
{
    TomlTable benchmark, device;
    std::vector<TomlTable> workloads;
    std::string sourceText;
};
// Supports exactly: [section], [[workloads]], key = "string" | integer | true/false, # comments. Anything else throws std::runtime_error with the line number.
BenchmarkConfig ParseBenchmarkConfig(const std::string& text);

struct Stats
{
    uint32_t count = 0;
    double min = 0, max = 0, mean = 0, median = 0, stddev = 0, p95 = 0, p99 = 0;
};
Stats Aggregate(std::vector<double> ms);                          // linear-interpolated percentiles (numpy default); empty -> zeros
double TimestampTicksToMs(uint64_t begin, uint64_t end, uint64_t frequency);

// Deterministic native pattern generator (benchmark workloads only; NOT the Python evaluation fixtures).
// kinds: flat, gradient, diagonal, texture, noise, mixed. Throws std::invalid_argument for an unknown kind.
raisr::ImageRgb32F MakePattern(const std::string& kind, uint32_t w, uint32_t h, uint32_t seed);
std::string ImageChecksum(const raisr::ImageRgb32F& im);          // SHA-256 of the float32 payload

struct BenchmarkContext
{
    gpu::D3D12Context* ctx = nullptr;
    std::filesystem::path shaderDir, outputDir;
    std::filesystem::path configPath;
    std::filesystem::path defaultModel;                           // used when a raisr workload gives no model
    bool debugLayer = false;
    std::string sourceRevision, buildConfiguration;
};
// Returns 0 when every workload ran, 1 if any failed (failures are recorded, not hidden).
int RunBenchmark(const BenchmarkContext& bc, const BenchmarkConfig& cfg);

}  // namespace studio
