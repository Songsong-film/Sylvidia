// A ray-traced room with known depth and camera, used as ground truth.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

#include "core/Scene.h"

namespace synth {
struct V { double x, y, z; };
inline V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V operator*(V a, double s) { return {a.x * s, a.y * s, a.z * s}; }

inline unsigned hash(int x, int y, int z) {
    unsigned h = x * 0x8da6b343u + y * 0xd8163841u + z * 0xcb1ab31fu;
    h = (h ^ (h >> 15)) * 0x2c1b3c6du; h = (h ^ (h >> 12)) * 0x297a2d39u;
    return h ^ (h >> 15);
}
inline double noise(double x, double y, int s) {
    int ix = (int)std::floor(x), iy = (int)std::floor(y);
    double fx = x - ix, fy = y - iy;
    fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy);
    auto r = [&](int i, int j) { return (hash(i, j, s) & 0xffff) / 65535.0; };
    return (r(ix, iy) * (1 - fx) + r(ix + 1, iy) * fx) * (1 - fy) + (r(ix, iy + 1) * (1 - fx) + r(ix + 1, iy + 1) * fx) * fy;
}

struct Box { V lo, hi; double r, g, b; };
inline const std::vector<Box>& boxes() {
    static const std::vector<Box> b = {
        {{-1.2, -1, 2.6}, {-0.6, 0.6, 3.2}, 0.35, 0.22, 0.16}, {{0.7, -1, 3.6}, {1.5, 0.1, 4.4}, 0.18, 0.25, 0.35},
        {{-0.3, -1, 5.0}, {0.4, 0.9, 5.7}, 0.3, 0.3, 0.26}, {{2.2, -1, 5.5}, {2.9, 1.4, 6.2}, 0.3, 0.2, 0.2},
        {{-3.1, -1, 5.8}, {-2.3, 0.5, 6.6}, 0.2, 0.3, 0.22}};
    return b;
}
// Returns camera-space depth and linear Rec.709 colour. World units are metres.
// actor: where somebody stands, x in metres, or nobody
constexpr double kNobody = 1e9;
inline double shade(V o, V d, float* rgb, double actor = kNobody) {
    double t = 1e9; int hit = -1, axis = 0;
    auto plane = [&](double num, double den, int id, int ax) { double q = num / den; if (den != 0 && q > 1e-3 && q < t) { t = q; hit = id; axis = ax; } };
    if (d.y < 0) plane(-1 - o.y, d.y, 100, 1);
    if (d.y > 0) plane(3 - o.y, d.y, 101, 1);
    if (d.z > 0) plane(9 - o.z, d.z, 102, 2);
    if (d.x > 0) plane(5 - o.x, d.x, 103, 0);
    if (d.x < 0) plane(-5 - o.x, d.x, 104, 0);
    auto& bs = boxes();
    Box person{{actor - 0.42, -1, 1.5}, {actor + 0.42, 0.55, 1.8}, 0.4, 0.28, 0.22};
    const int count = (int)bs.size() + (actor != kNobody);
    for (int i = 0; i < count; i++) {
        const Box& q = i < (int)bs.size() ? bs[i] : person;
        double t0 = 1e-3, t1 = 1e9; int ax = 0;
        const double O[3] = {o.x, o.y, o.z}, D[3] = {d.x, d.y, d.z}, L[3] = {q.lo.x, q.lo.y, q.lo.z}, H[3] = {q.hi.x, q.hi.y, q.hi.z};
        for (int k = 0; k < 3; k++) {
            double iv = 1 / (std::fabs(D[k]) < 1e-12 ? 1e-12 : D[k]), a = (L[k] - O[k]) * iv, b = (H[k] - O[k]) * iv;
            if (a > b) std::swap(a, b);
            if (a > t0) { t0 = a; ax = k; }
            t1 = std::min(t1, b);
        }
        if (t0 < t1 && t0 < t && t0 > 2e-3) { t = t0; hit = i; axis = ax; }
    }
    V p = o + d * t;
    if (hit == (int)bs.size()) p.x -= actor; // the look moves along
    double u = axis == 0 ? p.z : p.x, v = axis == 1 ? p.z : p.y;
    double n = 0.5 * noise(u * 3, v * 3, hit) + 0.3 * noise(u * 9, v * 9, hit + 7) + 0.2 * noise(u * 25, v * 25, hit + 9);
    double c[3] = {0.2, 0.19, 0.18};
    if (hit < 100) { const Box& q = hit < (int)bs.size() ? bs[hit] : person; c[0] = q.r; c[1] = q.g; c[2] = q.b; }
    double e = 0.15 + 1.1 * n * n;
    e *= axis == 0 ? 0.7 : axis == 1 ? 0.9 : 0.55;
    for (int k = 0; k < 3; k++) rgb[k] = (float)(c[k] * e * 0.6);
    if (hit == 102 && p.y > 0.4 && p.y < 2.0) { // windows in the back wall
        double w = p.x - std::floor(p.x / 1.6) * 1.6;
        if (w > 0.4 && w < 1.3 && std::fabs(w - 0.85) > 0.04 && std::fabs(p.y - 1.2) > 0.04) { rgb[0] = 9; rgb[1] = 8; rgb[2] = 6.5f; }
    }
    return t;
}
struct Cam { sy::Pose pose; double fov = 50, actor = kNobody; };
inline Cam camera(double f, bool move = true) {
    Cam c;
    if (!move) return c;
    double yaw = 0.0035 * f + 0.004 * std::sin(f * 0.9), pitch = 0.012 * std::sin(f * 0.13) + 0.003 * std::sin(f * 1.7), roll = 0.004 * std::sin(f * 0.21);
    double cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch), cr = std::cos(roll), sr = std::sin(roll);
    double Y[9] = {cy, 0, sy, 0, 1, 0, -sy, 0, cy}, X[9] = {1, 0, 0, 0, cp, -sp, 0, sp, cp}, Z[9] = {cr, -sr, 0, sr, cr, 0, 0, 0, 1}, T[9];
    auto mul = [](const double* a, const double* b, double* r) { for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { r[i * 3 + j] = 0; for (int k = 0; k < 3; k++) r[i * 3 + j] += a[i * 3 + k] * b[k * 3 + j]; } };
    mul(Y, X, T); mul(T, Z, c.pose.R.data());
    c.pose.t = {-0.016 * f, 0.05 * std::sin(f * 0.1), 0.012 * f + 0.004 * std::sin(f * 1.1)};
    return c;
}
// rgba linear w x h, bottom row first
inline void render(const Cam& c, int w, int h, std::vector<float>& rgba, std::vector<float>& z) {
    rgba.resize((size_t)w * h * 4); z.resize((size_t)w * h);
    double tx = std::tan(c.fov * 3.14159265358979 / 360), ty = tx * h / w;
    auto& R = c.pose.R;
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        double a = (2 * (x + 0.5) / w - 1) * tx, b = (2 * (y + 0.5) / h - 1) * ty;
        V d{R[0] * a + R[1] * b + R[2], R[3] * a + R[4] * b + R[5], R[6] * a + R[7] * b + R[8]};
        size_t i = (size_t)y * w + x;
        z[i] = (float)shade({c.pose.t[0], c.pose.t[1], c.pose.t[2]}, d, &rgba[i * 4], c.actor);
        rgba[i * 4 + 3] = 1;
    }
}
// 3 x 3 supersampled colour, like a real sensor; depth from the pixel centre
inline void renderAA(const Cam& c, int w, int h, std::vector<float>& rgba, std::vector<float>& z) {
    std::vector<float> big, bz;
    render(c, w * 3, h * 3, big, bz);
    rgba.assign((size_t)w * h * 4, 0); z.resize((size_t)w * h);
    for (int y = 0; y < h * 3; y++) for (int x = 0; x < w * 3; x++)
        for (int k = 0; k < 4; k++) rgba[((size_t)(y / 3) * w + x / 3) * 4 + k] += big[((size_t)y * w * 3 + x) * 4 + k] / 9;
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) z[(size_t)y * w + x] = bz[(size_t)(y * 3 + 1) * w * 3 + x * 3 + 1];
}
} // namespace synth
