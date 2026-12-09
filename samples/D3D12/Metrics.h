// Native reconstruction metrics. Definitions mirror src/raisr/metrics.py (float64 accumulation, peak 1.0, optional border crop, BT.601 luma);
// SSIM is NOT implemented natively: use tools/compare_application_results.py (the authoritative Python backend).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "raisr/Upscaler.h"

namespace studio {

struct ErrorMetrics
{
    double mse = 0, psnr = 0, mae = 0, rmse = 0, maxAbs = 0;   // psnr = +inf for a perfect reconstruction
};

// Border pixels are excluded from every statistic. Throws std::invalid_argument on shape mismatch / border too large.
ErrorMetrics ComputeRgbMetrics(const raisr::ImageRgb32F& pred, const raisr::ImageRgb32F& gt, uint32_t border);
ErrorMetrics ComputeLumaMetrics(const raisr::ImageRgb32F& pred, const raisr::ImageRgb32F& gt, uint32_t border);
// Per output-phase (2*y+x of the HR pixel) luma MAE/MSE, borders excluded.
std::vector<ErrorMetrics> ComputePhaseLumaMetrics(const raisr::ImageRgb32F& pred, const raisr::ImageRgb32F& gt, uint32_t border);

// JSON numbers cannot be inf: the documented machine-readable encoding is the string "inf".
std::string JsonNumber(double v);

}  // namespace studio
