// Application unit tests (no GPU): benchmark statistics, timestamp conversion, config parsing, metrics, patterns, image IO round trips.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>

#include "Benchmark.h"
#include "ImageIO.h"
#include "Metrics.h"

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { ++g_fail; std::cerr << __FILE__ << ":" << __LINE__ << " CHECK failed: " #c "\n"; } } while (0)
#define THROWS(expr) do { bool t = false; try { expr; } catch (const std::exception&) { t = true; } if (!t) { ++g_fail; std::cerr << __FILE__ << ":" << __LINE__ << " expected exception: " #expr "\n"; } } while (0)
static bool Near(double a, double b, double tol = 1e-12) { return std::fabs(a - b) <= tol; }

int main()
{
    using namespace studio;
    // statistics: 1..100 -> numpy percentiles (linear interpolation)
    std::vector<double> v; for (int i = 1; i <= 100; ++i) v.push_back(i);
    Stats s = Aggregate(v);
    CHECK(s.count == 100 && s.min == 1 && s.max == 100 && Near(s.mean, 50.5) && Near(s.median, 50.5) && Near(s.p95, 95.05) && Near(s.p99, 99.01));
    CHECK(Near(s.stddev, std::sqrt((100.0 * 100.0 - 1.0) / 12.0)));
    CHECK(Aggregate({}).count == 0);
    CHECK(Aggregate({3.0}).median == 3.0);
    { Stats c = Aggregate(std::vector<double>(500, 0.091136)); CHECK(c.median == 0.091136 && c.p95 == 0.091136 && c.p99 == 0.091136 && c.min <= c.median && c.p99 <= c.max); }   // regression: interpolation overshoot by 1 ulp
    // timestamps
    CHECK(Near(TimestampTicksToMs(1000, 1000 + 1000000, 1000000000), 1.0));
    THROWS(TimestampTicksToMs(0, 1, 0));
    // config parsing
    auto c = ParseBenchmarkConfig("[benchmark]\nname = \"x\"  # c\nwarmup_iterations = 3\n[device]\nqueue = \"compute\"\n[[workloads]]\nname=\"a\"\nmethod=\"bilinear\"\n[[workloads]]\nname=\"b\"\nmethod=\"raisr\"\n");
    CHECK(c.workloads.size() == 2 && c.benchmark.v.at("warmup_iterations") == "3" && c.workloads[1].v.at("method") == "raisr" && c.device.v.at("queue") == "compute");
    THROWS(ParseBenchmarkConfig("[benchmark]\nname = 1\n"));                         // no workloads
    THROWS(ParseBenchmarkConfig("[[workloads]]\nname = 1.5\n"));                     // unsupported value
    THROWS(ParseBenchmarkConfig("[bogus]\n"));
    THROWS(ParseBenchmarkConfig("name = 1\n[[workloads]]\nname=\"a\"\n"));           // key outside a section
    THROWS(ParseBenchmarkConfig("[[workloads]]\nname=\"a\"\nname=\"b\"\n"));         // duplicate key
    // patterns
    auto p1 = MakePattern("mixed", 17, 9, 42), p2 = MakePattern("mixed", 17, 9, 42), p3 = MakePattern("mixed", 17, 9, 43);
    CHECK(p1.rgb == p2.rgb && ImageChecksum(p1) == ImageChecksum(p2) && ImageChecksum(p1) != ImageChecksum(p3));
    for (float f : p1.rgb) CHECK(f >= 0.f && f <= 1.f);
    THROWS(MakePattern("nope", 4, 4, 1));
    // metrics
    raisr::ImageRgb32F a = MakePattern("gradient", 16, 16, 1), b = a;
    ErrorMetrics m = ComputeRgbMetrics(a, b, 0);
    CHECK(std::isinf(m.psnr) && m.mse == 0 && m.maxAbs == 0 && JsonNumber(m.psnr) == "\"inf\"");   // perfect reconstruction handled
    b.rgb[(8 * 16 + 8) * 3] += 0.5f;
    m = ComputeRgbMetrics(a, b, 0);
    // the perturbation is added in float32, so the double-precision error is 0.5 only to ~6e-8
    CHECK(Near(m.maxAbs, 0.5, 1e-6) && Near(m.mae, 0.5 / (16 * 16 * 3), 1e-8) && Near(m.mse, 0.25 / (16 * 16 * 3), 1e-8) && Near(m.psnr, 10 * std::log10(1.0 / m.mse), 1e-9));
    THROWS(ComputeRgbMetrics(a, b, 8));                                              // border too large
    b.rgb[(1 * 16 + 1) * 3] += 0.25f;                                                // inside the 2 px border
    CHECK(Near(ComputeRgbMetrics(a, b, 2).maxAbs, 0.5, 1e-6));                              // border-excluded: the (1,1) error is ignored
    raisr::ImageRgb32F tiny = MakePattern("flat", 4, 4, 1);
    THROWS(ComputeRgbMetrics(a, tiny, 0));
    auto ph = ComputePhaseLumaMetrics(a, b, 0);
    CHECK(ph.size() == 4);
    CHECK(ph[0].maxAbs > 0.0 && ph[3].maxAbs > 0.0);                                   // errors at (8,8) -> phase 0 and (1,1) -> phase 3
    // luma of a gray image equals the gray level
    raisr::ImageRgb32F g1 = MakePattern("flat", 4, 4, 1), g2 = g1;
    for (float& f : g2.rgb) f += 0.1f;
    CHECK(Near(ComputeLumaMetrics(g1, g2, 0).mae, 0.1, 1e-6));
    // image IO: npy lossless round trip, PNG round trip within 8-bit quantisation, invalid files rejected
    namespace fs = std::filesystem;
    fs::path tmp = fs::temp_directory_path() / "raisr_studio_unit";
    fs::create_directories(tmp);
    raisr::ImageRgb32F pat = MakePattern("noise", 13, 7, 5);
    SaveImage(tmp / "a.npy", pat);
    ImageInfo info;
    raisr::ImageRgb32F back = LoadImage(tmp / "a.npy", &info);
    CHECK(back.width == 13 && back.height == 7 && back.rgb == pat.rgb && info.bitDepth == 32);
    for (const char* ext : {".png", ".bmp", ".tif"})
    {
        SaveImage(tmp / (std::string("a") + ext), pat);
        raisr::ImageRgb32F q = LoadImage(tmp / (std::string("a") + ext), &info);
        double worst = 0;
        for (size_t i = 0; i < pat.rgb.size(); ++i) worst = std::fmax(worst, std::fabs(q.rgb[i] - pat.rgb[i]));
        CHECK(q.width == 13 && q.height == 7 && worst <= 0.5 / 255.0 + 1e-6);
    }
    SaveImage(tmp / "a.jpg", pat);
    CHECK(LoadImage(tmp / "a.jpg").width == 13);
    THROWS(LoadImage(tmp / "missing.png"));
    { std::ofstream f(tmp / "bad.png", std::ios::binary); f << "not an image"; }
    THROWS(LoadImage(tmp / "bad.png"));
    THROWS(SaveImage(tmp / "a.xyz", pat));
    fs::remove_all(tmp);

    std::cout << (g_fail ? "FAILED" : "all application unit tests passed") << "\n";
    return g_fail ? 1 : 0;
}
