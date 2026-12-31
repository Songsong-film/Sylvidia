#include "Color.h"

#include <algorithm>
#include <cmath>

#include "../kernels/SyShared.h"

namespace sy {

#define D65 0.3127f, 0.3290f
#define D60 0.32168f, 0.33767f
#define P709 0.640f, 0.330f, 0.300f, 0.600f, 0.150f, 0.060f, D65
const ColorSpace kColorSpaces[] = {
    {"DaVinci WG / Intermediate", SY_CURVE_DI, {0.8000f, 0.3130f, 0.1682f, 0.9877f, 0.0790f, -0.1155f, D65}},
    {"ACEScct (AP1)", SY_CURVE_ACESCCT, {0.713f, 0.293f, 0.165f, 0.830f, 0.128f, 0.044f, D60}},
    {"ACEScc (AP1)", SY_CURVE_ACESCC, {0.713f, 0.293f, 0.165f, 0.830f, 0.128f, 0.044f, D60}},
    {"ACEScg (Linear AP1)", SY_CURVE_LINEAR, {0.713f, 0.293f, 0.165f, 0.830f, 0.128f, 0.044f, D60}},
    {"Rec.709 Gamma 2.4", SY_CURVE_G24, {P709}},
    {"Rec.709 Gamma 2.2", SY_CURVE_G22, {P709}},
    {"sRGB", SY_CURVE_SRGB, {P709}},
    {"Linear Rec.709", SY_CURVE_LINEAR, {P709}},
    {"Rec.2020 Gamma 2.4", SY_CURVE_G24, {0.708f, 0.292f, 0.170f, 0.797f, 0.131f, 0.046f, D65}},
    {"ARRI LogC3 (EI 800) / AWG3", SY_CURVE_LOGC3, {0.6840f, 0.3130f, 0.2210f, 0.8480f, 0.0861f, -0.1020f, D65}},
    {"ARRI LogC4 / AWG4", SY_CURVE_LOGC4, {0.7347f, 0.2653f, 0.1424f, 0.8576f, 0.0991f, -0.0308f, D65}},
    {"Sony S-Log3 / S-Gamut3.Cine", SY_CURVE_SLOG3, {0.766f, 0.275f, 0.225f, 0.800f, 0.089f, -0.087f, D65}},
    {"Panasonic V-Log / V-Gamut", SY_CURVE_VLOG, {0.730f, 0.280f, 0.165f, 0.840f, 0.100f, -0.030f, D65}},
    {"RED Log3G10 / RWG", SY_CURVE_LOG3G10, {0.780308f, 0.304253f, 0.121595f, 1.493994f, 0.095612f, -0.084589f, D65}},
    {"Blackmagic Film Gen 5", SY_CURVE_BMDFILM5, {0.7177215f, 0.3171181f, 0.2280410f, 0.8615690f, 0.1005841f, -0.0820452f, 0.3127170f, 0.3290312f}},
};
const int kColorSpaceCount = sizeof(kColorSpaces) / sizeof(kColorSpaces[0]);

Mat3 mul(const Mat3& a, const Mat3& b) {
    Mat3 r{};
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++) r[i * 3 + j] += a[i * 3 + k] * b[k * 3 + j];
    return r;
}
Mat3 inverse(const Mat3& m) {
    double d = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
    return {(m[4] * m[8] - m[5] * m[7]) / d, (m[2] * m[7] - m[1] * m[8]) / d, (m[1] * m[5] - m[2] * m[4]) / d,
            (m[5] * m[6] - m[3] * m[8]) / d, (m[0] * m[8] - m[2] * m[6]) / d, (m[2] * m[3] - m[0] * m[5]) / d,
            (m[3] * m[7] - m[4] * m[6]) / d, (m[1] * m[6] - m[0] * m[7]) / d, (m[0] * m[4] - m[1] * m[3]) / d};
}
static std::array<double, 3> apply(const Mat3& m, double x, double y, double z) {
    return {m[0] * x + m[1] * y + m[2] * z, m[3] * x + m[4] * y + m[5] * z, m[6] * x + m[7] * y + m[8] * z};
}
static std::array<double, 3> whiteXyz(const ColorSpace& c) {
    return {c.prim[6] / c.prim[7], 1.0, (1.0 - c.prim[6] - c.prim[7]) / c.prim[7]};
}
Mat3 rgbToXyz(const ColorSpace& c) {
    Mat3 p{};
    for (int i = 0; i < 3; i++) {
        double x = c.prim[i * 2], y = c.prim[i * 2 + 1];
        p[i] = x; p[3 + i] = y; p[6 + i] = 1 - x - y;
    }
    auto w = whiteXyz(c);
    auto s = apply(inverse(p), w[0], w[1], w[2]);
    for (int r = 0; r < 3; r++) for (int i = 0; i < 3; i++) p[r * 3 + i] *= s[i];
    return p;
}
static Mat3 adapt(const ColorSpace& from, const ColorSpace& to) { // Bradford
    const Mat3 b = {0.8951, 0.2664, -0.1614, -0.7502, 1.7135, 0.0367, 0.0389, -0.0685, 1.0296};
    auto wf = whiteXyz(from), wt = whiteXyz(to);
    auto f = apply(b, wf[0], wf[1], wf[2]), t = apply(b, wt[0], wt[1], wt[2]);
    Mat3 d = {t[0] / f[0], 0, 0, 0, t[1] / f[1], 0, 0, 0, t[2] / f[2]};
    return mul(inverse(b), mul(d, b));
}
static const ColorSpace& rec709() { return kColorSpaces[7]; }

Mat3 toRec709(const ColorSpace& cs) {
    return mul(inverse(rgbToXyz(rec709())), mul(adapt(cs, rec709()), rgbToXyz(cs)));
}
std::array<float, 3> lumaWeights(const ColorSpace& cs) {
    auto m = rgbToXyz(cs);
    return {(float)m[3], (float)m[4], (float)m[5]};
}
static std::array<float, 3> normalised(const ColorSpace& cs, std::array<double, 3> c) {
    auto l = lumaWeights(cs);
    for (auto& v : c) v = std::max(v, 0.0);
    double y = std::max(c[0] * l[0] + c[1] * l[1] + c[2] * l[2], 1e-6);
    return {(float)(c[0] / y), (float)(c[1] / y), (float)(c[2] / y)};
}
std::array<float, 3> cctColor(const ColorSpace& cs, double T, double tint) {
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
    // relative to D65, adapted to the working space white
    ColorSpace d65 = rec709();
    auto toCs = mul(inverse(rgbToXyz(cs)), adapt(d65, cs));
    return normalised(cs, apply(toCs, x / y, 1.0, (1 - x - y) / y));
}
std::array<float, 3> swatchColor(const ColorSpace& cs, double r, double g, double b) {
    auto lin = [](double v) { return std::pow(std::clamp(v, 0.0, 1.0), 2.4); };
    return normalised(cs, apply(inverse(toRec709(cs)), lin(r), lin(g), lin(b)));
}

} // namespace sy
