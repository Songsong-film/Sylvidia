#include "Color.h"

#include <algorithm>
#include <cmath>

namespace sy {

static std::array<float, 3> normalised(std::array<double, 3> c) {
    for (auto& v : c) v = std::max(v, 0.0);
    double y = std::max(c[0] * kLuma[0] + c[1] * kLuma[1] + c[2] * kLuma[2], 1e-6);
    return {(float)(c[0] / y), (float)(c[1] / y), (float)(c[2] / y)};
}
std::array<float, 3> cctColor(double T, double tint) {
    T = std::clamp(T, 1667.0, 25000.0);
    double x, y;
    if (T < 4000) { // Planckian locus (Kim et al. cubic spline)
        x = -0.2661239e9 / (T * T * T) - 0.2343589e6 / (T * T) + 0.8776956e3 / T + 0.179910;
        y = T < 2222 ? -1.1063814 * x * x * x - 1.34811020 * x * x + 2.18555832 * x - 0.20219683
                     : -0.9549476 * x * x * x - 1.37418593 * x * x + 2.09137015 * x - 0.16748867;
    } else {        // CIE daylight
        x = T <= 7000 ? -4.6070e9 / (T * T * T) + 2.9678e6 / (T * T) + 0.09911e3 / T + 0.244063
                      : -2.0064e9 / (T * T * T) + 1.9018e6 / (T * T) + 0.24748e3 / T + 0.237040;
        y = -3.0 * x * x + 2.870 * x - 0.275;
    }
    y += tint * 0.03; // + green, - magenta
    double X = x / y, Z = (1 - x - y) / y;
    return normalised({3.2404542 * X - 1.5371385 - 0.4985314 * Z, -0.9692660 * X + 1.8760108 + 0.0415560 * Z, 0.0556434 * X - 0.2040259 + 1.0572252 * Z});
}
std::array<float, 3> swatchColor(double r, double g, double b) {
    auto lin = [](double v) { return std::pow(std::clamp(v, 0.0, 1.0), 2.4); };
    return normalised({lin(r), lin(g), lin(b)});
}

} // namespace sy
