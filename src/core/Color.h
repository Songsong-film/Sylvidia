#pragma once
#include <array>

namespace sy {

// The plug-in works in Rec.709 with gamma 2.4 (the curve is in kernels/SyKernels.h). Everything
// below is linear light.
constexpr float kLuma[3] = {0.2126f, 0.7152f, 0.0722f};

// Colour of a black body / daylight source, luminance 1, white at 6504 K
std::array<float, 3> cctColor(double kelvin, double tint);
// Display swatch -> linear, luminance normalised to 1
std::array<float, 3> swatchColor(double r, double g, double b);

} // namespace sy
