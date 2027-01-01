#pragma once
#include <array>

namespace sy {

struct ColorSpace {
    const char* label;
    int curve;                      // SY_CURVE_*
    std::array<float, 8> prim;      // Rx Ry Gx Gy Bx By Wx Wy
};
extern const ColorSpace kColorSpaces[];
extern const int kColorSpaceCount;
constexpr int kRec709 = 4;         // Rec.709 Gamma 2.4, the default
inline const ColorSpace& colorSpace(int i) { return kColorSpaces[i >= 0 && i < kColorSpaceCount ? i : kRec709]; }

using Mat3 = std::array<double, 9>;
Mat3 rgbToXyz(const ColorSpace& cs);
Mat3 inverse(const Mat3& m);
Mat3 mul(const Mat3& a, const Mat3& b);

// Linear working space -> linear Rec.709
Mat3 toRec709(const ColorSpace& cs);
// Colour of a black body / daylight source in the space, luminance 1, white = the space's white at 6504 K
std::array<float, 3> cctColor(const ColorSpace& cs, double kelvin, double tint);
// Rec.709 display swatch -> linear working space, luminance normalised to 1
std::array<float, 3> swatchColor(const ColorSpace& cs, double r, double g, double b);
std::array<float, 3> lumaWeights(const ColorSpace& cs);

} // namespace sy
