// Camera solve and depth stabilisation against ground truth.
#include <cstdio>
#include <random>

#include "gpu/Backend.h"
#include "synth.h"

using namespace sy;

static int gSeed = 3;

static int run(const char* name, bool move, Motion motion, double fov, double range, double maxPos, double maxRot, double maxDrift) {
    const int N = 60, W = 512, H = 288;
    SceneBuilder b(100, N, (double)W / H);
    std::mt19937 rng(gSeed);
    std::normal_distribution<float> g(0, 1);
    std::vector<std::array<float, 2>> dist;
    std::vector<std::vector<float>> cs(N), zs(N);
    std::vector<DepthMap> raws(N);
    parallelRows(N, [&](int a, int e) { for (int f = a; f < e; f++) synth::renderAA(synth::camera(f, move), W, H, cs[f], zs[f]); });
    for (int f = 0; f < N; f++) {
        auto &c = cs[f], &z = zs[f];
        std::vector<float> gray((size_t)W * H);
        for (size_t i = 0; i < gray.size(); i++)
            gray[i] = std::log2(1 + 20 * (0.21f * c[i * 4] + 0.72f * c[i * 4 + 1] + 0.07f * c[i * 4 + 2])) / 6 + 0.004f * g(rng);
        // what a monocular network returns: inverse depth with unknown, flickering scale and shift
        float s = 3.0f * (1 + 0.12f * g(rng)), o = 0.4f + 0.08f * g(rng);
        DepthMap d{W, H, {}};
        d.v.resize(z.size());
        for (size_t i = 0; i < z.size(); i++) d.v[i] = s / z[i] + o + 0.006f * g(rng);
        dist.push_back({s, o});
        raws[f] = d;
        const int gw = 128, gh = 72;
        std::vector<float> small((size_t)gw * gh * 4);
        for (int y = 0; y < gh; y++) for (int x = 0; x < gw; x++) for (int q = 0; q < 4; q++) small[((size_t)y * gw + x) * 4 + q] = c[((size_t)(y * 4 + 2) * W + x * 4 + 2) * 4 + q];
        b.addFrame(gray, W, H, d, small, gw, gh);
    }
    Scene sc = b.solve(motion, fov, range);
    // the reconstruction has its own scale: fit it, then compare the paths
    double num = 0, den = 0, len = 0;
    for (int f = 0; f < N; f++) {
        auto t = synth::camera(f, move).pose.t;
        for (int k = 0; k < 3; k++) { num += t[k] * sc.frames[f].pose.t[k]; den += std::pow(sc.frames[f].pose.t[k], 2); }
        len = std::max(len, std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]));
    }
    double k = den > 1e-12 ? num / den : 1, pos = 0, rot = 0;
    for (int f = 0; f < N; f++) {
        auto p = synth::camera(f, move).pose;
        double e = 0, tr = 0;
        for (int q = 0; q < 3; q++) e += std::pow(p.t[q] - k * sc.frames[f].pose.t[q], 2);
        for (int q = 0; q < 9; q++) tr += p.R[q] * sc.frames[f].pose.R[q];
        pos = std::max(pos, std::sqrt(e));
        rot = std::max(rot, std::acos(std::min(1.0, (tr - 1) / 2)) * 57.2958);
    }
    // Stability of the final depth. Near, middle and far surfaces should each keep one value for the
    // whole shot; what is left after a single inverse depth fit over all frames is drift.
    double sx = 0, sy = 0, sxx = 0, sxy = 0, sn = 0;
    std::vector<DepthMap> al(N);
    for (int f = 0; f < N; f++) {
        al[f] = alignDepth(sc, 100 + f, raws[f]);
        for (size_t i = 0; i < zs[f].size(); i += 7) { double x = 1 / zs[f][i], y = al[f].v[i]; sx += x; sy += y; sxx += x * x; sxy += x * y; sn++; }
    }
    double A = (sn * sxy - sx * sy) / (sn * sxx - sx * sx), B = (sy - A * sx) / sn;
    double jump0 = 0, jump1 = 0, drift = 0, last0 = 0;
    std::array<double, 3> last{}, lo, hi;
    lo.fill(1e9); hi.fill(-1e9);
    for (int f = 0; f < N; f++) {
        std::array<double, 3> sum{}, cnt{};
        for (size_t i = 0; i < zs[f].size(); i++) {
            double y = A / zs[f][i] + B;
            int q = std::clamp((int)(y * 3), 0, 2);
            sum[q] += al[f].v[i] - y; cnt[q]++;
        }
        double raw = (dist[f][0] / 4 + dist[f][1]) * sc.frames[0].a;
        if (f) jump0 += std::fabs(raw - last0) / (N - 1);
        last0 = raw;
        for (int q = 0; q < 3; q++) if (cnt[q] > 500) {
            double m = sum[q] / cnt[q];
            if (f) jump1 = jump1 + std::fabs(m - last[q]) / (3 * (N - 1));
            last[q] = m; lo[q] = std::min(lo[q], m); hi[q] = std::max(hi[q], m);
            drift = std::max(drift, hi[q] - lo[q]);
        }
    }
    bool ok = (!move || (pos < maxPos * len && rot < maxRot)) && jump1 < 0.1 * jump0 && drift < maxDrift;
    std::printf("%s %-22s fov %.1f range %.1f | path error %.1f%% of %.2f m, rotation %.2f deg, reprojection %.3f%% | depth jump per frame %.4f -> %.4f, drift %.3f\n",
                ok ? "ok  " : "FAIL", name, sc.fov, sc.range, 100 * pos / std::max(len, 1e-9), len, rot, sc.error, jump0, jump1, drift);
    return !ok;
}

// Somebody walks about close to the camera and covers a good part of the picture. How much of that
// ends up in the camera path?
static int walk(const char* name, int kind) { // 0 tripod, 1 held in place, 2 moving
    const int N = 48, W = 512, H = 288;
    auto camera = [kind](int f) {
        synth::Cam c = synth::camera(f, kind == 2);
        if (kind == 1) {
            const double y = 0.006 * std::sin(f * 0.7) + 0.004 * std::sin(f * 0.23), p = 0.004 * std::sin(f * 0.5);
            c.pose.R = {std::cos(y), std::sin(y) * std::sin(p), std::sin(y) * std::cos(p), 0, std::cos(p), -std::sin(p), -std::sin(y), std::cos(y) * std::sin(p), std::cos(y) * std::cos(p)};
        }
        c.actor = c.pose.t[0] + 0.35 * std::sin(f * 0.11) + 0.1;
        return c;
    };
    std::vector<std::vector<float>> cs(N), zs(N);
    std::vector<DepthMap> raw;
    parallelRows(N, [&](int a, int e) { for (int f = a; f < e; f++) synth::renderAA(camera(f), W, H, cs[f], zs[f]); });
    SceneBuilder b(0, N, (double)W / H);
    std::mt19937 rng(gSeed);
    std::normal_distribution<float> g(0, 1);
    for (int f = 0; f < N; f++) {
        std::vector<float> gray((size_t)W * H);
        for (size_t i = 0; i < gray.size(); i++) gray[i] = std::log2(1 + 20 * (0.21f * cs[f][i * 4] + 0.72f * cs[f][i * 4 + 1] + 0.07f * cs[f][i * 4 + 2])) / 6 + 0.004f * g(rng);
        DepthMap d{W, H, {}};
        const float s = 3.0f * (1 + 0.12f * g(rng)), o = 0.4f + 0.08f * g(rng);
        for (float z : zs[f]) d.v.push_back(s / z + o + 0.006f * g(rng));
        b.addFrame(gray, W, H, d, std::vector<float>(64 * 36 * 4, 0.1f), 64, 36);
        raw.push_back(std::move(d));
    }
    const Scene sc = b.solve(Motion::Handheld, 50, 0);
    // Whatever becomes of the path, the depth must not breathe: disparity = p / z + q. Where no path says
    // otherwise p may drift as the camera gets nearer, but it must not sway.
    std::vector<double> scale;
    for (int f = 0; f < N; f++) {
        const DepthMap d = alignDepth(sc, f, raw[f]);
        double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (size_t i = 0; i < d.v.size(); i += 7) { const double x = 1 / zs[f][i], y = d.v[i]; n++; sx += x; sy += y; sxx += x * x; sxy += x * y; }
        const double p = (n * sxy - sx * sy) / (n * sxx - sx * sx);
        scale.push_back(std::log(std::max(p, 1e-6)));
    }
    double sway = 0;
    for (int f = 4; f < N - 4; f++) sway = std::max(sway, std::fabs(scale[f] - (scale[f - 4] + scale[f + 4]) / 2));
    double num = 0, den = 1e-12, slide = 0, len = 0, rot = 0;
    for (int f = 0; f < N; f++) for (int k = 0; k < 3; k++) { const double t = camera(f).pose.t[k], u = sc.frames[f].pose.t[k]; num += t * u; den += u * u; }
    for (int f = 0; f < N; f++) {
        const sy::Pose p = camera(f).pose, &q = sc.frames[f].pose;
        double e = 0, l = 0, tr = 0;
        for (int k = 0; k < 3; k++) { e += std::pow(p.t[k] - (kind == 2 ? num / den : 1) * q.t[k], 2); l += p.t[k] * p.t[k]; }
        for (int k = 0; k < 9; k++) tr += p.R[k] * q.R[k];
        slide = std::max(slide, std::sqrt(e)); len = std::max(len, std::sqrt(l)); rot = std::max(rot, std::acos(std::min(1.0, (tr - 1) / 2)) * 57.2958);
    }
    const bool ok = (kind == 2 || (slide < 1e-4 && rot < 0.1)) && sway < 0.04;    // the path of a moving camera is still weak here
    std::printf("%s somebody walks past, camera %-14s path error %.4f of %.2f, rotation %.3f deg, depth scale sways by %.1f%%\n", ok ? "ok  " : "FAIL", name, slide, len, rot, sway * 100);
    return !ok;
}

int main(int argc, char** argv) {
    if (argc > 1) gSeed = std::atoi(argv[1]);
    int bad = 0;
    bad += run("handheld, known lens", true, Motion::Handheld, 50, 0, 0.02, 0.6, 0.04);
    bad += run("handheld, automatic", true, Motion::Handheld, 0, 0, 0.03, 1.0, 0.05);
    bad += walk("on a tripod,", 0);
    bad += walk("held in place,", 1);
    bad += walk("moving,", 2);
    bad += run("locked-off camera", false, Motion::Static, 0, 0, 1, 1, 0.02);
    return bad;
}
