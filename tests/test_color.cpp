// The Rec.709 curve, light colours, and kernel sanity.
#include <cstdio>

#include "core/Color.h"
#include "gpu/Backend.h"
#include "kernels/SyShared.h"
#include "kernels/SyKernels.h"

int main() {
    using namespace sy;
    int bad = 0;
    auto expect = [&](bool ok, const char* what, double a, double b) { if (!ok) { std::printf("FAIL %s: %g vs %g\n", what, a, b); bad++; } };
    expect(std::fabs(sy_encode(0.18f) - 0.489466) < 1e-4, "middle grey", sy_encode(0.18f), 0.489466);
    for (float x : {-0.005f, 0.0f, 0.0001f, 0.002f, 0.05f, 0.18f, 1.0f, 8.0f}) {
        float y = sy_decode(sy_encode(x));
        expect(std::fabs(y - x) < 2e-5f + 2e-4f * std::fabs(x), "round trip", y, x);
    }
    auto d65 = cctColor(6504, 0), warm = cctColor(3200, 0), swatch = swatchColor(0.5, 0.5, 0.5);
    for (float v : d65) expect(std::fabs(v - 1) < 0.02, "D65 is neutral", v, 1);
    for (float v : swatch) expect(std::fabs(v - 1) < 1e-4, "a grey swatch is neutral", v, 1);
    expect(warm[0] > 1.05 && warm[2] < 0.7, "3200 K is warm", warm[0], warm[2]);
    // the averages of the haze texture stay near one, so strength does not change exposure
    SyParams p{};
    p.texStrength = 0.6f; p.texPivot = 0.5f; p.texScale = 7; p.texTurbulence = 0.3f; p.texFilament = 0.2f; p.texVorticity = 0.4f; p.texCos = p.vortexCos = 1;
    double s = 0;
    for (int i = 0; i < 20000; i++) s += sy_air(&p, F3((i % 100) * 0.031f, (i / 100) * 0.027f, i * 0.0001f));
    expect(std::fabs(s / 20000 - 1) < 0.2, "texture mean", s / 20000, 1);
    std::printf(bad ? "%d failures\n" : "color: ok\n", bad);
    return bad;
}
