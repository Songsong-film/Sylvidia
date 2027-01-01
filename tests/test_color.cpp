// Transfer curves against published 18 % grey code values, round trips, and kernel sanity.
#include <cstdio>

#include "core/Color.h"
#include "gpu/Backend.h"
#include "kernels/SyShared.h"
#include "kernels/SyKernels.h"

int main() {
    using namespace sy;
    int bad = 0;
    auto expect = [&](bool ok, const char* what, double a, double b) { if (!ok) { std::printf("FAIL %s: %g vs %g\n", what, a, b); bad++; } };
    const struct { int curve; const char* name; double grey; } ref[] = {
        {SY_CURVE_DI, "DaVinci Intermediate", 0.336043}, {SY_CURVE_ACESCCT, "ACEScct", 0.413588}, {SY_CURVE_ACESCC, "ACEScc", 0.413588},
        {SY_CURVE_LOGC3, "LogC3", 0.391007}, {SY_CURVE_LOGC4, "LogC4", 0.278396}, {SY_CURVE_SLOG3, "S-Log3", 0.410557},
        {SY_CURVE_VLOG, "V-Log", 0.423311}, {SY_CURVE_LOG3G10, "Log3G10", 0.333333}, {SY_CURVE_BMDFILM5, "BMD Film Gen 5", 0.383562},
        {SY_CURVE_SRGB, "sRGB", 0.461356}};
    for (auto& r : ref) {
        double v = sy_encode(r.curve, 0.18f);
        expect(std::fabs(v - r.grey) < 3e-4, r.name, v, r.grey);
    }
    for (int c = 0; c <= SY_CURVE_G22; c++) for (float x : {-0.005f, 0.0f, 0.0001f, 0.002f, 0.005f, 0.01f, 0.0113f, 0.05f, 0.18f, 1.0f, 8.0f, 60.0f}) {
        if (c == SY_CURVE_ACESCC && x <= 0) continue; // clamps by definition
        float y = sy_decode(c, sy_encode(c, x));
        expect(std::fabs(y - x) < 2e-5f + 2e-4f * std::fabs(x), "round trip", y, x);
    }
    for (int i = 0; i < kColorSpaceCount; i++) {
        auto m = toRec709(kColorSpaces[i]);
        for (int r = 0; r < 3; r++) expect(std::fabs(m[r * 3] + m[r * 3 + 1] + m[r * 3 + 2] - 1) < 1e-4, kColorSpaces[i].label, m[r * 3] + m[r * 3 + 1] + m[r * 3 + 2], 1);
        auto c = cctColor(kColorSpaces[i], 6504, 0), w = cctColor(kColorSpaces[i], 3200, 0);
        for (float v : c) expect(std::fabs(v - 1) < 0.02, "D65 is neutral", v, 1);
        expect(w[0] > 1.05 && w[2] < 0.7, "3200 K is warm", w[0], w[2]);
    }
    // the averages of the haze texture stay near one, so strength does not change exposure
    SyParams p{};
    p.texStrength = 0.6f; p.texPivot = 0.5f; p.texScale = 7; p.texTurbulence = 0.3f; p.texFilament = 0.2f; p.texVorticity = 0.4f; p.texCos = p.vortexCos = 1;
    double s = 0;
    for (int i = 0; i < 20000; i++) s += sy_air(&p, F3((i % 100) * 0.031f, (i / 100) * 0.027f, i * 0.0001f));
    expect(std::fabs(s / 20000 - 1) < 0.2, "texture mean", s / 20000, 1);
    std::printf(bad ? "%d failures\n" : "color: ok\n", bad);
    return bad;
}
