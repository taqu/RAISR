// GPU-free tests of the model loader / validator / shader compatibility check.
//   raisr_model_tests <export dir> <shader_config.json>
// Corrupted copies of the export are made in a temp directory; every one of them MUST be rejected.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>

#include "raisr/Model.h"
#include "raisr/Sha256.h"
#include "raisr/ShaderParameters.h"

namespace fs = std::filesystem;
static int failures = 0;

#define CHECK(cond) do { if (!(cond)) { ++failures; std::cerr << "FAIL line " << __LINE__ << ": " #cond "\n"; } } while (0)

template <class F> static bool Throws(F&& f)
{
    try { f(); } catch (const raisr::ModelError&) { return true; }
    return false;
}

static void CopyDir(const fs::path& from, const fs::path& to)
{
    fs::remove_all(to);
    fs::create_directories(to);
    for (const char* f : {"metadata.json", "weights_fp32.bin"}) fs::copy_file(from / f, to / f);
}

static std::string Slurp(const fs::path& p) { return raisr::ReadTextFile(p); }
static void Spit(const fs::path& p, const std::string& s) { std::ofstream(p, std::ios::binary) << s; }

static std::string Replace(std::string s, const std::string& a, const std::string& b)
{
    size_t k = s.find(a);
    if (k == std::string::npos) { std::cerr << "test setup: '" << a << "' not found\n"; ++failures; return s; }
    return s.replace(k, a.size(), b);
}

int main(int argc, char** argv)
{
    if (argc < 3) { std::cerr << "usage: raisr_model_tests <export dir> <shader_config.json>\n"; return 2; }
    const fs::path good = argv[1];
    const fs::path tmp = fs::temp_directory_path() / "raisr_model_tests";

    // SHA-256 known answers
    CHECK(raisr::Sha256Hex("", 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(raisr::Sha256Hex("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    // C++ / HLSL cbuffer mirror
    CHECK(sizeof(raisr::RAISRParameters) == 32);

    // 1. the preferred export loads and has the documented dimensions
    raisr::Model m = raisr::LoadModel(good);
    CHECK(m.meta.hashCount == 48 && m.meta.filterSize == 5 && m.meta.Taps() == 25);
    CHECK(m.weights.size() == 4800 && m.meta.WeightBytes() == 19200);
    CHECK(m.meta.angleBins == 8 && m.meta.strengthBins == 3 && m.meta.coherenceBins == 2);
    CHECK(m.meta.strengthThresholds.size() == 2 && m.meta.coherenceThresholds.size() == 1);
    CHECK(m.meta.priorStrength == 1e-3);
    CHECK(m.Weight(47, 24, 3) == m.weights[(47 * 25 + 24) * 4 + 3]);

    // 2. compatible with the compiled shader; incompatible variants rejected
    raisr::ShaderSpec spec = raisr::ParseShaderSpec(raisr::ReadTextFile(argv[2]));
    CHECK(!spec.compileOnly);
    raisr::CheckShaderCompatibility(m.meta, spec);
    { raisr::ShaderSpec s = spec; s.angleBins = 12; CHECK(Throws([&] { raisr::CheckShaderCompatibility(m.meta, s); })); }
    { raisr::ShaderSpec s = spec; s.strengthThresholds[0] *= 1.0001f; CHECK(Throws([&] { raisr::CheckShaderCompatibility(m.meta, s); })); }
    { raisr::ShaderSpec s = spec; s.compileOnly = true; CHECK(Throws([&] { raisr::CheckShaderCompatibility(m.meta, s); })); }
    { raisr::ShaderSpec s = spec; s.lumaWeights[0] = 0.2126f; CHECK(Throws([&] { raisr::CheckShaderCompatibility(m.meta, s); })); }

    // 3. truncated / corrupted / substituted files are rejected
    const fs::path d = tmp / "bad";
    CopyDir(good, d);
    { std::string b = Slurp(d / "weights_fp32.bin"); Spit(d / "weights_fp32.bin", b.substr(0, b.size() - 4)); }
    CHECK(Throws([&] { raisr::LoadModel(d); }));                                   // truncated
    CopyDir(good, d);
    { std::string b = Slurp(d / "weights_fp32.bin"); b[100] ^= 0x01; Spit(d / "weights_fp32.bin", b); }
    CHECK(Throws([&] { raisr::LoadModel(d); }));                                   // one flipped bit -> SHA-256 mismatch
    CopyDir(good, d);
    { std::string b = Slurp(d / "weights_fp32.bin"); b[0] = b[1] = b[2] = '\0'; b[3] = '\x7f'; Spit(d / "weights_fp32.bin", b); }
    CHECK(Throws([&] { raisr::LoadModel(d); }));                                   // altered (also changes the checksum)
    CopyDir(good, d);
    Spit(d / "metadata.json", Replace(Slurp(d / "metadata.json"), "\"variant\": \"V3\"", "\"variant\": \"V2\""));
    CHECK(Throws([&] { raisr::LoadModel(d); }));                                   // wrong variant
    CopyDir(good, d);
    Spit(d / "metadata.json", Replace(Slurp(d / "metadata.json"), "\"hash_count\": 48", "\"hash_count\": 47"));
    CHECK(Throws([&] { raisr::LoadModel(d); }));                                   // inconsistent hash count
    CopyDir(good, d);
    Spit(d / "metadata.json", Replace(Slurp(d / "metadata.json"), "\"boundary\": \"clamp\"", "\"boundary\": \"mirror\""));
    CHECK(Throws([&] { raisr::LoadModel(d); }));                                   // different boundary semantics
    CopyDir(good, d);
    Spit(d / "metadata.json", Replace(Slurp(d / "metadata.json"), "BT.601 full-range YCbCr", "BT.709 limited-range YCbCr"));
    CHECK(Throws([&] { raisr::LoadModel(d); }));                                   // different colour matrix is never substituted
    CopyDir(good, d);
    Spit(d / "metadata.json", "{ not json");
    CHECK(Throws([&] { raisr::LoadModel(d); }));
    CHECK(Throws([&] { raisr::LoadModel(tmp / "does_not_exist"); }));

    // 4. non-finite coefficient detection on an in-memory table
    { std::vector<float> w = m.weights; w[7] = std::numeric_limits<float>::quiet_NaN(); CHECK(Throws([&] { raisr::ValidateWeights(m.meta, w); })); }
    { std::vector<float> w = m.weights; w.pop_back(); CHECK(Throws([&] { raisr::ValidateWeights(m.meta, w); })); }

    fs::remove_all(tmp);
    if (failures) { std::cerr << failures << " check(s) failed\n"; return 1; }
    std::cout << "raisr_model_tests: all checks passed\n";
    return 0;
}
