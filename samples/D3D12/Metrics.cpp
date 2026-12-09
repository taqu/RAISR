#include "Metrics.h"

#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace studio {
namespace {
constexpr double kKr = 0.299, kKg = 0.587, kKb = 0.114;

void Check(const raisr::ImageRgb32F& a, const raisr::ImageRgb32F& b, uint32_t border)
{
    if (a.width != b.width || a.height != b.height) throw std::invalid_argument("metric inputs have different dimensions");
    if (a.width <= 2 * border || a.height <= 2 * border) throw std::invalid_argument("border too large for the image");
}

struct Acc
{
    double sum2 = 0, sumAbs = 0, maxAbs = 0;
    uint64_t n = 0;
    void Add(double e) { sum2 += e * e; sumAbs += std::fabs(e); maxAbs = std::fmax(maxAbs, std::fabs(e)); ++n; }
    ErrorMetrics Finish() const
    {
        ErrorMetrics m;
        if (n == 0) return m;
        m.mse = sum2 / static_cast<double>(n);
        m.rmse = std::sqrt(m.mse);
        m.mae = sumAbs / static_cast<double>(n);
        m.maxAbs = maxAbs;
        m.psnr = m.mse == 0 ? std::numeric_limits<double>::infinity() : 10.0 * std::log10(1.0 / m.mse);
        return m;
    }
};

double Luma(const raisr::ImageRgb32F& im, size_t i)
{
    return kKr * im.rgb[i * 3] + kKg * im.rgb[i * 3 + 1] + kKb * im.rgb[i * 3 + 2];
}
}  // namespace

ErrorMetrics ComputeRgbMetrics(const raisr::ImageRgb32F& p, const raisr::ImageRgb32F& g, uint32_t border)
{
    Check(p, g, border);
    Acc a;
    for (uint32_t y = border; y < p.height - border; ++y)
        for (uint32_t x = border; x < p.width - border; ++x)
            for (int c = 0; c < 3; ++c)
            {
                const size_t i = (static_cast<size_t>(y) * p.width + x) * 3 + c;
                a.Add(static_cast<double>(p.rgb[i]) - static_cast<double>(g.rgb[i]));
            }
    return a.Finish();
}

ErrorMetrics ComputeLumaMetrics(const raisr::ImageRgb32F& p, const raisr::ImageRgb32F& g, uint32_t border)
{
    Check(p, g, border);
    Acc a;
    for (uint32_t y = border; y < p.height - border; ++y)
        for (uint32_t x = border; x < p.width - border; ++x)
        {
            const size_t i = static_cast<size_t>(y) * p.width + x;
            a.Add(Luma(p, i) - Luma(g, i));
        }
    return a.Finish();
}

std::vector<ErrorMetrics> ComputePhaseLumaMetrics(const raisr::ImageRgb32F& p, const raisr::ImageRgb32F& g, uint32_t border)
{
    Check(p, g, border);
    Acc a[4];
    for (uint32_t y = border; y < p.height - border; ++y)
        for (uint32_t x = border; x < p.width - border; ++x)
        {
            const size_t i = static_cast<size_t>(y) * p.width + x;
            a[(y & 1) * 2 + (x & 1)].Add(Luma(p, i) - Luma(g, i));
        }
    return {a[0].Finish(), a[1].Finish(), a[2].Finish(), a[3].Finish()};
}

std::string JsonNumber(double v)
{
    if (std::isnan(v)) return "\"nan\"";
    if (std::isinf(v)) return v > 0 ? "\"inf\"" : "\"-inf\"";
    std::ostringstream s;
    s.precision(17);
    s << v;
    return s.str();
}

}  // namespace studio
