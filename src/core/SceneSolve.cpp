// Camera and scene reconstruction without external dependencies:
//  1. corners are tracked with pyramidal Lucas-Kanade (forward/backward checked)
//  2. each corner carries the network's inverse depth, which is only known up to
//     scale and shift per frame
//  3. frame by frame, the camera pose is found by robust reprojection of the
//     landmarks, and then the frame's scale/shift is fitted to the landmarks.
//     This is also what removes depth flicker over the whole clip
//  4. landmarks and poses are refined together by sliding-window bundle adjustment
//  5. field of view and depth range are picked by the lowest reprojection error
#include "DepthFill.h"
#include "Scene.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>

#include "../gpu/Backend.h"

namespace sy {
namespace {
using Vec3 = std::array<double, 3>;
using Img = std::vector<float>;

Vec3 toWorld(const Pose& p, const Vec3& c) {
    Vec3 r;
    for (int i = 0; i < 3; i++) r[i] = p.R[i * 3] * c[0] + p.R[i * 3 + 1] * c[1] + p.R[i * 3 + 2] * c[2] + p.t[i];
    return r;
}
Vec3 toCamera(const Pose& p, const Vec3& w) {
    Vec3 d{w[0] - p.t[0], w[1] - p.t[1], w[2] - p.t[2]}, r;
    for (int i = 0; i < 3; i++) r[i] = p.R[i] * d[0] + p.R[3 + i] * d[1] + p.R[6 + i] * d[2];
    return r;
}
std::array<double, 9> expRot(const Vec3& w) {
    double th = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    double a = th < 1e-9 ? 1 : std::sin(th) / th, b = th < 1e-9 ? 0.5 : (1 - std::cos(th)) / (th * th);
    double x = w[0], y = w[1], z = w[2];
    return {1 - b * (y * y + z * z), b * x * y - a * z, b * x * z + a * y,
            b * x * y + a * z, 1 - b * (x * x + z * z), b * y * z - a * x,
            b * x * z - a * y, b * y * z + a * x, 1 - b * (x * x + y * y)};
}
std::array<double, 9> mul3(const std::array<double, 9>& a, const std::array<double, 9>& b) {
    std::array<double, 9> r{};
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++) r[i * 3 + j] += a[i * 3 + k] * b[k * 3 + j];
    return r;
}
void orthonormalise(std::array<double, 9>& R) { // rows
    auto norm = [&](int i) { double l = std::sqrt(R[i] * R[i] + R[i + 1] * R[i + 1] + R[i + 2] * R[i + 2]); for (int k = 0; k < 3; k++) R[i + k] /= l; };
    norm(0);
    double d = R[0] * R[3] + R[1] * R[4] + R[2] * R[5];
    for (int k = 0; k < 3; k++) R[3 + k] -= d * R[k];
    norm(3);
    R[6] = R[1] * R[5] - R[2] * R[4]; R[7] = R[2] * R[3] - R[0] * R[5]; R[8] = R[0] * R[4] - R[1] * R[3];
}
bool solve6(double A[6][6], double b[6], double x[6]) { // Cholesky
    double L[6][6] = {};
    for (int i = 0; i < 6; i++) for (int j = 0; j <= i; j++) {
        double s = A[i][j];
        for (int k = 0; k < j; k++) s -= L[i][k] * L[j][k];
        if (i == j) { if (s <= 0) return false; L[i][i] = std::sqrt(s); } else L[i][j] = s / L[j][j];
    }
    double y[6];
    for (int i = 0; i < 6; i++) { double s = b[i]; for (int k = 0; k < i; k++) s -= L[i][k] * y[k]; y[i] = s / L[i][i]; }
    for (int i = 5; i >= 0; i--) { double s = y[i]; for (int k = i + 1; k < 6; k++) s -= L[k][i] * x[k]; x[i] = s / L[i][i]; }
    return true;
}
double median(std::vector<double> v) {
    if (v.empty()) return 0;
    auto m = v.begin() + v.size() / 2;
    std::nth_element(v.begin(), m, v.end());
    return *m;
}

// ---- images
float at(const Img& i, int w, int h, float x, float y) {
    x = std::clamp(x, 0.0f, w - 1.001f); y = std::clamp(y, 0.0f, h - 1.001f);
    int ix = (int)x, iy = (int)y;
    float tx = x - ix, ty = y - iy;
    const float* p = &i[(size_t)iy * w + ix];
    return (p[0] * (1 - tx) + p[1] * tx) * (1 - ty) + (p[w] * (1 - tx) + p[w + 1] * tx) * ty;
}
std::vector<Img> pyramid(const Img& g, int w, int h) {
    std::vector<Img> p{g};
    for (int l = 1; l < 5 && std::min(w, h) >= 24; l++) {
        int nw = w / 2, nh = h / 2;
        Img o((size_t)nw * nh);
        const Img& s = p.back();
        for (int y = 0; y < nh; y++) for (int x = 0; x < nw; x++) {
            float v = 0, ws = 0;
            for (int j = -1; j <= 2; j++) for (int i = -1; i <= 2; i++) {
                float k = (i == 0 || i == 1 ? 3.f : 1.f) * (j == 0 || j == 1 ? 3.f : 1.f);
                v += k * s[(size_t)std::clamp(2 * y + j, 0, h - 1) * w + std::clamp(2 * x + i, 0, w - 1)];
                ws += k;
            }
            o[(size_t)y * nw + x] = v / ws;
        }
        p.push_back(std::move(o));
        w = nw; h = nh;
    }
    return p;
}
// Tracks (x, y) in pixels of the finest level from a to b. Returns false when lost.
bool lucasKanade(const std::vector<Img>& a, const std::vector<Img>& b, int w, int h, float x, float y, float& ox, float& oy) {
    const int R = 5;
    float dx = ox - x, dy = oy - y;
    int L = (int)std::min(a.size(), b.size());
    float residual = 0;
    for (int l = L - 1; l >= 0; l--) {
        float s = 1.0f / (1 << l);
        int lw = w >> l, lh = h >> l;
        float px = (x + 0.5f) * s - 0.5f, py = (y + 0.5f) * s - 0.5f;
        float I[(2 * R + 1) * (2 * R + 1)], gx[(2 * R + 1) * (2 * R + 1)], gy[(2 * R + 1) * (2 * R + 1)];
        float xx = 0, xy = 0, yy = 0;
        int n = 0;
        for (int j = -R; j <= R; j++) for (int i = -R; i <= R; i++, n++) {
            I[n] = at(a[l], lw, lh, px + i, py + j);
            gx[n] = 0.5f * (at(a[l], lw, lh, px + i + 1, py + j) - at(a[l], lw, lh, px + i - 1, py + j));
            gy[n] = 0.5f * (at(a[l], lw, lh, px + i, py + j + 1) - at(a[l], lw, lh, px + i, py + j - 1));
            xx += gx[n] * gx[n]; xy += gx[n] * gy[n]; yy += gy[n] * gy[n];
        }
        float det = xx * yy - xy * xy;
        if (det < 1e-7f) { if (l == 0) return false; continue; }
        float ux = dx * s, uy = dy * s;
        for (int it = 0; it < 12; it++) {
            float bx = 0, by = 0, e = 0;
            n = 0;
            for (int j = -R; j <= R; j++) for (int i = -R; i <= R; i++, n++) {
                float d = I[n] - at(b[l], lw, lh, px + ux + i, py + uy + j);
                bx += d * gx[n]; by += d * gy[n]; e += std::fabs(d);
            }
            residual = e / n;
            float mx = (yy * bx - xy * by) / det, my = (xx * by - xy * bx) / det;
            float len = std::sqrt(mx * mx + my * my);
            if (len > 3) { mx *= 3 / len; my *= 3 / len; }
            ux += mx; uy += my;
            if (len < 0.01f) break;
        }
        dx = ux / s; dy = uy / s;
    }
    ox = x + dx; oy = y + dy;
    return residual < 0.06f && ox > 3 && oy > 3 && ox < w - 4 && oy < h - 4;
}
// First-seen patch of a corner: value and gradients, 13 x 13
const int kPatch = 6;
std::vector<float> cutPatch(const Img& g, int w, int h, float x, float y) {
    std::vector<float> p;
    p.reserve(3 * (2 * kPatch + 1) * (2 * kPatch + 1));
    for (int j = -kPatch; j <= kPatch; j++) for (int i = -kPatch; i <= kPatch; i++) {
        p.push_back(at(g, w, h, x + i, y + j));
        p.push_back(0.5f * (at(g, w, h, x + i + 1, y + j) - at(g, w, h, x + i - 1, y + j)));
        p.push_back(0.5f * (at(g, w, h, x + i, y + j + 1) - at(g, w, h, x + i, y + j - 1)));
    }
    return p;
}
// Re-registers a tracked position against that patch, so errors do not add up along a track
void anchorTo(const std::vector<float>& p, const Img& g, int w, int h, float& x, float& y) {
    float ux = x, uy = y, res = 1;
    for (int it = 0; it < 10; it++) {
        float xx = 1e-6f, xy = 0, yy = 1e-6f, bx = 0, by = 0, e = 0, mean = 0;
        const float* q = p.data();
        const int n = (2 * kPatch + 1) * (2 * kPatch + 1);
        float d[(2 * kPatch + 1) * (2 * kPatch + 1)];
        int k = 0;
        for (int j = -kPatch; j <= kPatch; j++) for (int i = -kPatch; i <= kPatch; i++, k++) { d[k] = q[k * 3] - at(g, w, h, ux + i, uy + j); mean += d[k] / n; }
        for (k = 0; k < n; k++) {
            float r = d[k] - mean, gx = q[k * 3 + 1], gy = q[k * 3 + 2];
            xx += gx * gx; xy += gx * gy; yy += gy * gy; bx += r * gx; by += r * gy; e += std::fabs(r);
        }
        res = e / n;
        float det = xx * yy - xy * xy, mx = (yy * bx - xy * by) / det, my = (xx * by - xy * bx) / det;
        if (!(mx * mx + my * my < 4)) return;
        ux += mx; uy += my;
        if (mx * mx + my * my < 1e-4f) break;
    }
    if (res < 0.025f && std::hypot(ux - x, uy - y) < 1.5f) { x = ux; y = uy; }
}
double smooth01(double v) { return std::clamp(v, 0.0, 1.0); }
} // namespace

void normaliseDepth(const DepthMap& raw, float& a, float& b) {
    std::vector<float> s;
    size_t step = std::max<size_t>(1, raw.v.size() / 20000);
    for (size_t i = 0; i < raw.v.size(); i += step) s.push_back(raw.v[i]);
    std::sort(s.begin(), s.end());
    float lo = s[(size_t)(s.size() * 0.01)], hi = s[std::min(s.size() - 1, (size_t)(s.size() * 0.995))];
    float r = hi - lo;
    if (r < 1e-4f * std::max(std::fabs(hi), 1e-3f)) { a = 0; b = 0.5f; return; } // flat map
    a = 0.98f / r;
    b = 0.01f - lo * a;
}

SceneBuilder::SceneBuilder(int firstFrame, int frameCount, double aspect)
    : first_(firstFrame), count_(frameCount), keyStep_(std::max(1, (frameCount + 39) / 40)), aspect_(aspect) {}

void SceneBuilder::addFrame(const std::vector<float>& gray, int w, int h, const DepthMap& depth,
                            const std::vector<float>& color, int gw, int gh) {
    w_ = w; h_ = h;
    auto cur = pyramid(gray, w, h);
    int f = n_++;
    float na, nb;
    normaliseDepth(depth, na, nb);
    norm_.push_back({na, nb});
    float spread = na > 0 ? 1.0f / na : 1.0f;
    thumb_.emplace_back();
    for (int y = 0; y < kThumbH; y++) for (int x = 0; x < kThumbW; x++)
        thumb_.back()[(size_t)y * kThumbW + x] = at(depth.v, depth.w, depth.h, (x + 0.5f) / kThumbW * depth.w - 0.5f, (y + 0.5f) / kThumbH * depth.h - 0.5f);

    auto observe = [&](float x, float y) {
        float u = (x + 0.5f) / w, v = (y + 0.5f) / h;
        float dx = u * depth.w - 0.5f, dy = v * depth.h - 0.5f;
        float d = at(depth.v, depth.w, depth.h, dx, dy);
        float lo = d, hi = d;                           // corners on silhouettes have no usable depth
        for (int k = 0; k < 8; k++) {
            float s = at(depth.v, depth.w, depth.h, dx + 3.0f * std::cos(k * 0.785f), dy + 3.0f * std::sin(k * 0.785f));
            lo = std::min(lo, s); hi = std::max(hi, s);
        }
        return Obs{u, v, d, hi - lo < 0.10f * spread};
    };

    // carry the live tracks over
    std::vector<int> next;
    if (f > 0) {
        std::vector<Obs> found(live_.size());
        std::vector<char> good(live_.size(), 0);
        parallelRows((int)live_.size(), [&](int a, int b) {
            for (int i = a; i < b; i++) {
                const auto& o = tracks_[live_[i]].obs;
                float x = o.back().x * w - 0.5f, y = o.back().y * h - 0.5f, nx = x, ny = y;
                if (o.size() > 1) { nx += (o.back().x - o[o.size() - 2].x) * w; ny += (o.back().y - o[o.size() - 2].y) * h; }
                bool ok = lucasKanade(prev_, cur, w, h, x, y, nx, ny);
                if (!ok) { nx = x; ny = y; ok = lucasKanade(prev_, cur, w, h, x, y, nx, ny); }
                if (!ok) continue;
                float bx = x, by = y;
                if (!lucasKanade(cur, prev_, w, h, nx, ny, bx, by)) continue;
                if (std::hypot(bx - x, by - y) > 0.7f) continue;
                anchorTo(tracks_[live_[i]].patch, cur[0], w, h, nx, ny);
                found[i] = observe(nx, ny);
                good[i] = 1;
            }
        });
        for (size_t i = 0; i < live_.size(); i++) if (good[i]) { tracks_[live_[i]].obs.push_back(found[i]); next.push_back(live_[i]); }
    }
    std::vector<char> kept(tracks_.size(), 0);
    for (int i : next) kept[i] = 1;
    for (int i : live_) if (!kept[i]) std::vector<float>().swap(tracks_[i].patch);
    live_.swap(next);

    // top up with new corners where coverage is thin
    const int cw = std::max(1, w / 24), cells = cw * std::max(1, h / 24);
    std::vector<int> used(cells, 0);
    auto cellOf = [&](float u, float v) { return std::min((int)(v * (cells / cw)), cells / cw - 1) * cw + std::min((int)(u * cw), cw - 1); };
    for (int i : live_) used[cellOf(tracks_[i].obs.back().x, tracks_[i].obs.back().y)]++;
    const Img& g = cur[0];
    struct Corner { float s; int x, y; };
    std::vector<Corner> best(cells, {0, 0, 0});
    for (int y = 8; y < h - 8; y += 1) for (int x = 8; x < w - 8; x += 1) {
        int c = cellOf((x + 0.5f) / w, (y + 0.5f) / h);
        if (used[c]) continue;
        float cx = std::fabs(g[(size_t)y * w + x + 1] - g[(size_t)y * w + x - 1]) + std::fabs(g[(size_t)(y + 1) * w + x] - g[(size_t)(y - 1) * w + x]);
        if (cx < 0.01f) continue;
        float xx = 0, xy = 0, yy = 0;
        for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) {
            size_t p = (size_t)(y + j) * w + x + i;
            float gx = g[p + 1] - g[p - 1], gy = g[p + w] - g[p - w];
            xx += gx * gx; xy += gx * gy; yy += gy * gy;
        }
        float s = 0.5f * (xx + yy - std::sqrt((xx - yy) * (xx - yy) + 4 * xy * xy)); // Shi-Tomasi
        if (s > best[c].s) best[c] = {s, x, y};
    }
    // An absolute limit: next to a bright window everything else would look flat.
    for (auto& c : best) if (c.s > 0.002f) {
        live_.push_back((int)tracks_.size());
        tracks_.push_back({f, {observe((float)c.x, (float)c.y)}, cutPatch(g, w, h, (float)c.x, (float)c.y)});
    }
    watchBlocks(cur[1], w / 2, h / 2);
    prev_ = std::move(cur);

    if (wantsColor(f) && !color.empty()) {
        Key k{f, gw, gh, color, {}};
        k.depth.resize((size_t)gw * gh);
        for (int y = 0; y < gh; y++) for (int x = 0; x < gw; x++) {
            float dx = (x + 0.5f) / gw * depth.w - 0.5f, dy = (y + 0.5f) / gh * depth.h - 0.5f;
            float d = at(depth.v, depth.w, depth.h, dx, dy);
            float step = (float)depth.w / gw;
            float gxx = std::fabs(at(depth.v, depth.w, depth.h, dx + step, dy) - at(depth.v, depth.w, depth.h, dx - step, dy));
            float gyy = std::fabs(at(depth.v, depth.w, depth.h, dx, dy + step) - at(depth.v, depth.w, depth.h, dx, dy - step));
            k.depth[(size_t)y * gw + x] = std::max(gxx, gyy) > 0.10f * spread ? NAN : d; // drop flying points
        }
        keys_.push_back(std::move(k));
    }
}

struct SceneBuilder::Solution {
    std::vector<Pose> pose;
    std::vector<std::array<double, 2>> align;
    std::vector<std::vector<Sample>> samples;
    double cost = 1e30, medianErr = 0;
    std::vector<double> error;                              // of each track, median over its frames
    std::vector<std::vector<float>> geo;                    // disparity of each observation as the solve has it, or NAN
};

static float gridAt(const float* g, float u, float v, float d) {
    const int X = Scene::kGx, Y = Scene::kGy, Z = Scene::kGz;
    const float gx = std::clamp(u, 0.0f, 1.0f) * (X - 1), gy = std::clamp(v, 0.0f, 1.0f) * (Y - 1), gz = std::clamp(d, 0.0f, 1.0f) * (Z - 1);
    const int ix = std::min((int)gx, X - 2), iy = std::min((int)gy, Y - 2), iz = std::min((int)gz, Z - 2);
    const float tx = gx - ix, ty = gy - iy, tz = gz - iz;
    float c = 0;
    for (int k = 0; k < 8; k++) {
        const int a = k & 1, b = k >> 1 & 1, e = k >> 2;
        c += (a ? tx : 1 - tx) * (b ? ty : 1 - ty) * (e ? tz : 1 - tz) * g[((iz + e) * Y + iy + b) * X + ix + a];
    }
    return c;
}

// c: depth of a tracked point over its life, NAN where unknown. Smoothed over time; what jumps is not followed.
constexpr float kSteadySigma = 20;                  // frames
constexpr int kSteadyReach = 50;
static void overTime(const std::vector<float>& c, std::vector<float>& out, float jump) {
    static const auto bell = [&] { std::array<float, kSteadyReach + 1> b; for (int k = 0; k <= kSteadyReach; k++) b[k] = std::exp(-0.5f * k * k / (kSteadySigma * kSteadySigma)); return b; }();
    const int n = (int)c.size();
    out.assign(n, NAN);
    for (int i = 0; i < n; i++) {
        if (std::isnan(c[i])) continue;
        float sum = 0, ws = 0;
        for (int j = std::max(0, i - kSteadyReach); j <= std::min(n - 1, i + kSteadyReach); j++) {
            if (std::isnan(c[j])) continue;
            const float e = (c[j] - c[i]) / jump, w = bell[std::abs(j - i)] / (1 + e * e);
            sum += w * c[j]; ws += w;
        }
        out[i] = sum / ws;
    }
}

// Scale and offset of every frame, such that tracked points keep their depth. The solve sets them from
// the 3D points, which sways with every error of the camera path, above all when somebody moves close to
// the camera. path: the camera path is good enough to say how the depth of a point changes.
void SceneBuilder::steadyAlign(Scene& sc, const Solution& s, bool path) const {
    struct P { float raw, geo; int frame; };
    std::vector<std::vector<P>> line;
    size_t total = 0;
    for (size_t t = 0; t < tracks_.size(); t++) {
        const Track& tr = tracks_[t];
        if (tr.obs.size() < 4) continue;
        std::vector<P> l;
        bool solved = true;
        for (size_t i = 0; i < tr.obs.size(); i++) if (tr.obs[i].ok) {
            l.push_back({tr.obs[i].d, s.geo.empty() ? NAN : s.geo[t][i], tr.start + (int)i});
            solved &= !std::isnan(l.back().geo);
        }
        if (l.size() < 4) continue;
        if (!solved) for (auto& q : l) q.geo = NAN;
        total += l.size();
        line.push_back(std::move(l));
    }
    if (n_ < 3 || total < 200) return;
    // Start and anchor: the solve, or the network's own normalisation if there is no path to go by.
    std::vector<std::array<float, 2>> start(norm_);
    if (path) for (int f = 0; f < n_; f++) start[f] = {sc.frames[f].a, sc.frames[f].b};
    else if (!s.geo.empty()) { // in the units of the solve all the same, as the camera path is
        std::vector<std::array<float, 3>> p;
        for (auto& l : line) for (size_t i = 0; i < l.size(); i += 3) { auto& f = sc.frames[l[i].frame]; auto& n = norm_[l[i].frame]; p.push_back({n[0] * l[i].raw + n[1], f.a * l[i].raw + f.b, 1}); }
        float a = 1, b = 0;
        if (fitDepth(p, 0.1, 1, a, b) && a > 0.4f && a < 2.5f) for (auto& n : start) n = {a * n[0], a * n[1] + b};
    }
    constexpr float kAnchor = 0.005f;
    auto align = [&](bool follow, std::vector<std::array<float, 2>>& ab) {
        ab = start;
        for (int round = 0; round < 15; round++) {
            std::vector<std::vector<std::array<float, 3>>> p(n_);
            std::vector<float> c, w;
            double count = 0, m0 = 0, m1 = 0, v0 = 0, v1 = 0;
            for (auto& l : line) {
                const bool geo = follow && !std::isnan(l[0].geo);
                const int first = l[0].frame;
                c.assign(l.back().frame - first + 1, NAN);
                for (auto& q : l) {
                    const float d = ab[q.frame][0] * q.raw + ab[q.frame][1], d0 = start[q.frame][0] * q.raw + start[q.frame][1];
                    c[q.frame - first] = d - (geo ? q.geo : 0);
                    m0 += d0; v0 += (double)d0 * d0; m1 += d; v1 += (double)d * d; count++;
                }
                overTime(c, w, 0.4f);
                for (auto& q : l) {
                    const float want = w[q.frame - first] + (geo ? q.geo : 0);
                    p[q.frame].push_back({q.raw, want, 1});
                }
            }
            // smoothing shrinks everything a little each time: keep mean and spread
            m0 /= count; m1 /= count; v0 = std::sqrt(std::max(v0 / count - m0 * m0, 1e-12)); v1 = std::sqrt(std::max(v1 / count - m1 * m1, 1e-12));
            const float gain = (float)(v0 / v1), shift = (float)(m0 - gain * m1);
            parallelRows(n_, [&](int f0, int f1) {
                for (int f = f0; f < f1; f++) {
                    float a, b;
                    if (fitDepth(p[f], 0.05, ab[f][0], a, b)) ab[f] = {a, b};
                    for (int k = 0; k < 2; k++) ab[f][k] = (1 - kAnchor) * (gain * ab[f][k] + (k ? shift : 0)) + kAnchor * start[f][k];
                }
            });
        }
    };
    std::vector<std::array<float, 2>> ab;
    align(path, ab);
    for (int f = 0; f < n_; f++) { sc.frames[f].a = ab[f][0]; sc.frames[f].b = ab[f][1]; }
}

// The network judges every network frame anew, so the same wall or person moves to and fro in depth
// over a second or so. What a tracked point shows over its life says how much: its depth is smoothed
// over time, apart from the change the camera path explains, and the grids are bent to follow.
// Whether the depth is right does not matter here, so this also works on things that move by themselves.
void SceneBuilder::steadyWarp(Scene& sc, const Solution& s, bool path) const {
    constexpr int G = Scene::kGrid, X = Scene::kGx, Y = Scene::kGy, Z = Scene::kGz;
    constexpr float kMost = 0.25f;                  // disparity
    if (n_ < 3 || sc.warp.size() != (size_t)n_ * G) return;
    struct P { float x, y, d, geo, want; };
    std::vector<size_t> begin(tracks_.size() + 1, 0);
    for (size_t t = 0; t < tracks_.size(); t++) begin[t + 1] = begin[t] + tracks_[t].obs.size();
    std::vector<P> p(begin.back());
    std::vector<std::vector<size_t>> at(n_);        // points of each frame
    for (size_t t = 0; t < tracks_.size(); t++) {
        const Track& tr = tracks_[t];
        if (tr.obs.size() < 4) continue;
        for (size_t i = 0; i < tr.obs.size(); i++) {
            const int f = tr.start + (int)i;
            const Obs& o = tr.obs[i];
            P& q = p[begin[t] + i];
            q = {o.x, o.y, sc.frames[f].a * o.d + sc.frames[f].b, path && !s.geo.empty() ? s.geo[t][i] : NAN, NAN};
            if (o.ok) at[f].push_back(begin[t] + i);
        }
    }
    std::vector<float> first = sc.warp;
    for (int round = 0; round < 6; round++) {
        parallelRows((int)tracks_.size(), [&](int t0, int t1) {
            std::vector<float> c, w;
            for (int t = t0; t < t1; t++) {
                const Track& tr = tracks_[t];
                const int n = (int)tr.obs.size();
                if (n < 4) continue;
                P* q = &p[begin[t]];
                bool solved = true;
                for (int i = 0; i < n && solved; i++) solved = !tr.obs[i].ok || !std::isnan(q[i].geo);
                c.assign(n, NAN);
                for (int i = 0; i < n; i++) if (tr.obs[i].ok)
                    c[i] = q[i].d + gridAt(&sc.warp[(size_t)(tr.start + i) * G], q[i].x, q[i].y, q[i].d) - (solved ? q[i].geo : 0);
                overTime(c, w, 0.12f);
                for (int i = 0; i < n; i++) if (tr.obs[i].ok) q[i].want = w[i] + (solved ? q[i].geo : 0) - q[i].d;
            }
        });
        parallelRows(n_, [&](int f0, int f1) {
            std::vector<float> sum(G), ws(G), wide(G), ww(G);
            for (int f = f0; f < f1; f++) {
                for (auto* v : {&sum, &ws, &wide, &ww}) std::fill(v->begin(), v->end(), 0.0f);
                float* g = &sc.warp[(size_t)f * G];
                for (size_t k : at[f]) {
                    const P& q = p[k];
                    for (int z = 0; z < Z; z++) {
                        const float dz = (q.d - z / (Z - 1.0f)) / 0.12f;
                        if (std::fabs(dz) > 3) continue;
                        for (int y = 0; y < Y; y++) for (int x = 0; x < X; x++) {
                            const float dx = q.x * (X - 1) - x, dy = q.y * (Y - 1) - y, r2 = dx * dx + dy * dy;
                            const int i = (z * Y + y) * X + x;
                            const float far = 1 / ((1 + 0.15f * r2) * (1 + 0.15f * r2) * (1 + dz * dz));
                            wide[i] += far * q.want; ww[i] += far;
                            if (r2 < 9) { const float w = std::exp(-0.5f * r2 / 0.8f - 0.5f * dz * dz); sum[i] += w * q.want; ws[i] += w; }
                        }
                    }
                }
                for (int i = 0; i < G; i++) {
                    const float base = (wide[i] + 0.5f * first[(size_t)f * G + i]) / (ww[i] + 0.5f);
                    g[i] = std::clamp((sum[i] + 0.5f * base) / (ws[i] + 0.5f), -kMost, kMost);
                }
            }
        });
    }
}


SceneBuilder::Solution SceneBuilder::run(double fov, double range, int step, bool still, bool refine,
                                           const std::vector<std::array<double, 2>>* guess, bool turnOnly) const {
    const double tx = std::tan(fov * M_PI / 360), ty = tx / aspect_, k = range - 1; // 1/zNear - 1
    std::vector<int> fr;
    for (int f = 0; f < n_; f += step) fr.push_back(f);
    int m = (int)fr.size();
    Solution S;
    S.pose.resize(m);
    S.align.resize(m);

    const double kPrior = 3e-5;                         // squared image units per squared relative depth error
    const double kLoose = 0.04;                         // the network may be plain wrong about a surface
    struct Mark { Vec3 ray; int frame; double inv; double prior; bool init = false, adjusted = false; double trust = 0.02; Vec3 X; };
    std::vector<Mark> mark(tracks_.size());
    std::vector<std::vector<int>> vis(m);
    for (size_t t = 0; t < tracks_.size(); t++)
        for (int i = (tracks_[t].start + step - 1) / step; i < m && fr[i] < tracks_[t].start + (int)tracks_[t].obs.size(); i++) vis[i].push_back((int)t);
    auto ob = [&](int t, int i) -> const Obs& { return tracks_[t].obs[fr[i] - tracks_[t].start]; };
    auto place = [&](Mark& a) {
        Vec3 c{a.ray[0] / a.inv, a.ray[1] / a.inv, 1 / a.inv};
        a.X = toWorld(S.pose[a.frame], c);
    };
    auto project = [&](const Pose& p, const Vec3& X, double& u, double& v, double& z) {
        Vec3 c = toCamera(p, X);
        z = c[2];
        if (z < 0.01) return false;
        u = 0.5 + 0.5 * c[0] / (z * tx); v = 0.5 + 0.5 * c[1] / (z * ty);
        return true;
    };

    auto solvePose = [&](int i, Pose p, bool anchor) {
        if (still) return Pose{};
        double scale = 0.01;
        for (int it = 0; it < 14; it++) {
            std::vector<double> errs;
            double A[6][6] = {}, g[6] = {};
            for (int t : vis[i]) {
                const Mark& a = mark[t];
                if (!a.init || a.frame == i) continue;
                Vec3 c = toCamera(p, a.X);
                if (c[2] < 0.01) continue;
                double u = 0.5 * c[0] / (c[2] * tx), v = 0.5 * c[1] / (c[2] * ty) / aspect_;
                const Obs& o = ob(t, i);
                double ru = (o.x - 0.5) - u, rv = (o.y - 0.5) / aspect_ - v;
                double e = std::sqrt(ru * ru + rv * rv);
                errs.push_back(e);
                double w = 1 / (1 + (e / scale) * (e / scale));
                w *= w;
                // camera-frame perturbation: c' = c - w x c - dt
                double iz = 1 / c[2], fu = 0.5 * iz / tx, fv = 0.5 * iz / ty / aspect_;
                double du[3] = {fu, 0, -u * iz}, dv[3] = {0, fv, -v * iz};
                auto row = [&](const double* d, double r) {
                    double J[6] = {-(d[2] * c[1] - d[1] * c[2]), -(d[0] * c[2] - d[2] * c[0]), -(d[1] * c[0] - d[0] * c[1]), -d[0], -d[1], -d[2]};
                    for (int a1 = 0; a1 < 6; a1++) { g[a1] += w * J[a1] * r; for (int b1 = 0; b1 <= a1; b1++) A[a1][b1] += w * J[a1] * J[b1]; }
                };
                row(du, ru); row(dv, rv);
            }
            if (errs.size() < 8) return p;
            double damp = anchor ? 1e-4 : 1e-7;
            for (int a1 = 0; a1 < 6; a1++) { A[a1][a1] += a1 >= 3 && turnOnly ? 1e12 : damp; for (int b1 = a1 + 1; b1 < 6; b1++) A[a1][b1] = A[b1][a1]; }
            double x[6];
            if (!solve6(A, g, x)) break;
            p.R = mul3(p.R, expRot({x[0], x[1], x[2]}));
            orthonormalise(p.R);
            for (int r = 0; r < 3; r++) p.t[r] += p.R[r * 3] * x[3] + p.R[r * 3 + 1] * x[4] + p.R[r * 3 + 2] * x[5];
            scale = std::clamp(2.0 * median(errs), 0.0006, 0.02);
            double n = 0;
            for (double q : x) n += q * q;
            if (n < 1e-14) break;
        }
        return p;
    };
    // Alignment of frame i predicted from frame i-1 through the change of the depth histogram
    auto carry = [&](int i) -> std::array<double, 2> {
        auto &p = norm_[fr[i - 1]], &c = norm_[fr[i]];
        auto ab = S.align[i - 1];
        if (p[0] <= 0 || c[0] <= 0) return ab;
        return {ab[0] * c[0] / p[0], ab[1] + ab[0] * (c[1] - p[1]) / p[0]};
    };
    auto fitAlign = [&](int i, std::array<double, 2> prior) {
        // disparity(raw) = a raw + b against the landmarks in view, robust
        std::vector<std::array<double, 3>> pt;
        for (int t : vis[i]) {
            const Mark& a = mark[t];
            const Obs& o = ob(t, i);
            double u, v, z;
            if (!a.init || !o.ok || (a.frame == i && !a.adjusted) || !project(S.pose[i], a.X, u, v, z)) continue;
            if (std::hypot(u - o.x, (v - o.y) / aspect_) < 0.01) pt.push_back({o.d, (1 / z - 1) / k, a.trust});
        }
        if (pt.size() < 8) return prior;
        double total = 0;
        for (auto& q : pt) total += q[2];
        const double hold = std::min(0.5, 0.05 * total);
        // the prior acts like two landmarks at the ends of the depth range
        const std::array<double, 2> anchor[2] = {{(0.1 - prior[1]) / std::max(1e-9, prior[0]), 0.1}, {(0.9 - prior[1]) / std::max(1e-9, prior[0]), 0.9}};
        std::array<double, 2> best = prior;
        double bestCost = 1e300;
        // The network sometimes changes its mind between frames, so also start from a plain fit.
        for (int attempt = 0; attempt < 2; attempt++) {
            std::array<double, 2> ab = prior;
            bool ok = true;
            for (int it = 0; it < 16 && ok; it++) {
                const double soft = std::max(0.02, 0.2 * std::pow(0.75, it));
                double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
                auto acc = [&](const auto& q, double w) { sw += w; sx += w * q[0]; sy += w * q[1]; sxx += w * q[0] * q[0]; sxy += w * q[0] * q[1]; };
                for (auto& q : pt) {
                    double e = (ab[0] * q[0] + ab[1] - q[1]) / soft;
                    acc(q, q[2] * (attempt == 1 && it == 0 ? 1 : 1 / (1 + e * e)));
                }
                for (auto& q : anchor) acc(q, hold);
                double det = sw * sxx - sx * sx;
                ok = std::fabs(det) > 1e-12;
                if (ok) ab = {(sw * sxy - sx * sy) / det, (sy * sxx - sx * sxy) / det};
            }
            if (!ok || ab[0] <= 0) continue;
            double cost = 0;
            for (auto& q : pt) { double e = (ab[0] * q[0] + ab[1] - q[1]) / 0.04; cost += q[2] * std::log1p(e * e); }
            if (cost < bestCost) { bestCost = cost; best = ab; }
        }
        return best;
    };
    auto start = [&](int i) {
        for (int t : vis[i]) {
            Mark& a = mark[t];
            const Obs& o = ob(t, i);
            if (a.init || !o.ok) continue;
            double d = std::clamp(S.align[i][0] * o.d + S.align[i][1], 0.0, 1.5);
            a.ray = {(2 * o.x - 1) * tx, (2 * o.y - 1) * ty, 1};
            a.frame = i;
            a.inv = a.prior = d * k + 1;
            a.init = true;
            place(a);
        }
    };

    if (guess) S.align[0] = (*guess)[0]; else S.align[0] = {norm_[0][0], norm_[0][1]};
    start(0);
    for (int i = 1; i < m; i++) {
        S.pose[i] = solvePose(i, S.pose[i - 1], true);
        S.align[i] = guess ? (*guess)[fr[i]] : fitAlign(i, carry(i));
        start(i);
    }
    if (refine && !still) {
        // Bundle adjustment over a sliding window: free 3D points, weakly tied to
        // the network depth, eliminated with the Schur complement.
        std::vector<std::vector<int>> seen(mark.size());
        for (int i = 0; i < m; i++) for (int t : vis[i]) seen[t].push_back(i);
        auto adjust = [&](int lo, int hi, int fixed, int iterations) {
            const int nv = hi - lo - fixed, D = nv * 6;
            if (nv <= 0) return;
            std::vector<int> pts;
            for (size_t t = 0; t < mark.size(); t++) {
                if (!mark[t].init || seen[t].empty() || seen[t].back() < lo || seen[t].front() >= hi) continue;
                int c = 0;
                for (int i : seen[t]) c += i >= lo && i < hi;
                if (c >= 2) pts.push_back((int)t);
            }
            struct Obv { int cam; double e, ju[6], jv[6], pu[3], pv[3], ru, rv; };
            auto linear = [&](int t, int i, Obv& o) {
                const Pose& p = S.pose[i];
                Vec3 c = toCamera(p, mark[t].X);
                if (c[2] < 0.02) return false;
                double iz = 1 / c[2], f = 0.5 * iz / tx, u = f * c[0], v = f * c[1];
                const Obs& q = ob(t, i);
                o.ru = (q.x - 0.5) - u; o.rv = (q.y - 0.5) / aspect_ - v;
                o.e = std::hypot(o.ru, o.rv);
                o.cam = i - lo - fixed;
                double du[3] = {f, 0, -u * iz}, dv[3] = {0, f, -v * iz};
                auto cam = [&](const double* d, double* J, double* P) {
                    J[0] = d[1] * c[2] - d[2] * c[1]; J[1] = d[2] * c[0] - d[0] * c[2]; J[2] = d[0] * c[1] - d[1] * c[0];
                    J[3] = -d[0]; J[4] = -d[1]; J[5] = -d[2];
                    for (int k2 = 0; k2 < 3; k2++) P[k2] = d[0] * p.R[k2 * 3] + d[1] * p.R[k2 * 3 + 1] + d[2] * p.R[k2 * 3 + 2];
                };
                cam(du, o.ju, o.pu); cam(dv, o.jv, o.pv);
                return true;
            };
            double scale = 0.002, lambda = 1e-4;
            // Points are independent of each other, so they are worked on in parallel. The number of
            // parts is fixed: sums come out the same whatever the number of cores.
            const int parts = (int)std::clamp<size_t>(pts.size() / 64, 1, 8);
            auto part = [&](int k) { return pts.size() * k / parts; };
            auto evaluate = [&] {
                double sums[8] = {};
                parallelFor(parts, [&](int k) {
                    double s = 0;
                    Obv o;
                    for (size_t n = part(k); n < part(k + 1); n++) {
                        const int t = pts[n];
                        for (int i : seen[t]) if (i >= lo && i < hi) s += linear(t, i, o) ? scale * scale * std::log1p(o.e * o.e / (scale * scale)) : 1e-3;
                        const Mark& a = mark[t];
                        double z = toCamera(S.pose[a.frame], a.X)[2], r = (a.prior - 1 / std::max(z, 0.02)) / a.prior;
                        s += kPrior * kLoose * std::log1p(r * r / kLoose);
                    }
                    sums[k] = s;
                });
                return std::accumulate(sums, sums + parts, 0.0);
            };
            struct Elim { std::array<double, 9> Vi; std::array<double, 3> b; std::vector<std::pair<int, std::array<double, 18>>> W; };
            struct Normal { std::vector<double> H, g, errs; };
            std::vector<Normal> sum(parts);
            std::vector<Elim> el(pts.size());
            double current = -1;
            for (int it = 0; it < iterations; it++) {
                parallelFor(parts, [&](int k) {
                    auto &H = sum[k].H, &g = sum[k].g, &errs = sum[k].errs;
                    H.assign((size_t)D * D, 0.0); g.assign(D, 0.0); errs.clear();
                    for (size_t n = part(k); n < part(k + 1); n++) {
                        int t = pts[n];
                        Elim& E = el[n];
                        E.W.clear();
                        double V[9] = {}, bp[3] = {};
                        for (int i : seen[t]) {
                            if (i < lo || i >= hi) continue;
                            Obv o;
                            if (!linear(t, i, o)) continue;
                            errs.push_back(o.e);
                            double w = 1 / (1 + (o.e / scale) * (o.e / scale));
                            for (int a = 0; a < 3; a++) {
                                bp[a] += w * (o.pu[a] * o.ru + o.pv[a] * o.rv);
                                for (int b2 = 0; b2 < 3; b2++) V[a * 3 + b2] += w * (o.pu[a] * o.pu[b2] + o.pv[a] * o.pv[b2]);
                            }
                            if (o.cam < 0) continue;
                            double* Hc = &H[(size_t)(o.cam * 6) * D + o.cam * 6];
                            std::array<double, 18> W;  // 3 x 6, transposed
                            for (int a = 0; a < 6; a++) {
                                g[o.cam * 6 + a] += w * (o.ju[a] * o.ru + o.jv[a] * o.rv);
                                for (int b2 = 0; b2 < 6; b2++) Hc[a * D + b2] += w * (o.ju[a] * o.ju[b2] + o.jv[a] * o.jv[b2]);
                                for (int b2 = 0; b2 < 3; b2++) W[b2 * 6 + a] = w * (o.ju[a] * o.pu[b2] + o.jv[a] * o.pv[b2]);
                            }
                            E.W.push_back({o.cam, W});
                        }
                        const Mark& a = mark[t];
                        const Pose& ap = S.pose[a.frame];
                        double z = std::max(toCamera(ap, a.X)[2], 0.02), r = (a.prior - 1 / z) / a.prior, d = -1 / (z * z) / a.prior;
                        const double wp = kPrior / (1 + r * r / kLoose);
                        for (int q = 0; q < 3; q++) {
                            double jq = d * ap.R[q * 3 + 2];
                            bp[q] += wp * jq * r;
                            for (int s = 0; s < 3; s++) V[q * 3 + s] += wp * jq * d * ap.R[s * 3 + 2];
                        }
                        for (int q = 0; q < 3; q++) V[q * 4] = V[q * 4] * (1 + lambda) + 1e-9;
                        double det = V[0] * (V[4] * V[8] - V[5] * V[7]) - V[1] * (V[3] * V[8] - V[5] * V[6]) + V[2] * (V[3] * V[7] - V[4] * V[6]);
                        E.Vi = {(V[4] * V[8] - V[5] * V[7]) / det, (V[2] * V[7] - V[1] * V[8]) / det, (V[1] * V[5] - V[2] * V[4]) / det,
                                (V[5] * V[6] - V[3] * V[8]) / det, (V[0] * V[8] - V[2] * V[6]) / det, (V[2] * V[3] - V[0] * V[5]) / det,
                                (V[3] * V[7] - V[4] * V[6]) / det, (V[1] * V[6] - V[0] * V[7]) / det, (V[0] * V[4] - V[1] * V[3]) / det};
                        E.b = {bp[0], bp[1], bp[2]};
                        for (auto& A : E.W) {
                            double Y[18];
                            for (int q = 0; q < 6; q++) for (int s = 0; s < 3; s++)
                                Y[q * 3 + s] = A.second[q] * E.Vi[s] + A.second[6 + q] * E.Vi[3 + s] + A.second[12 + q] * E.Vi[6 + s];
                            for (int q = 0; q < 6; q++) g[A.first * 6 + q] -= Y[q * 3] * bp[0] + Y[q * 3 + 1] * bp[1] + Y[q * 3 + 2] * bp[2];
                            for (auto& B : E.W) {
                                if (B.first > A.first) break; // lower triangle, cameras are in order
                                double* h = &H[(size_t)(A.first * 6) * D + B.first * 6];
                                const double* b0 = B.second.data();
                                for (int q = 0; q < 6; q++, h += D) {
                                    const double y0 = Y[q * 3], y1 = Y[q * 3 + 1], y2 = Y[q * 3 + 2];
                                    for (int s = 0; s < 6; s++) h[s] -= y0 * b0[s] + y1 * b0[6 + s] + y2 * b0[12 + s];
                                }
                            }
                        }
                    }
                });
                auto &H = sum[0].H, &g = sum[0].g, &errs = sum[0].errs;
                for (int k = 1; k < parts; k++) {
                    for (size_t q = 0; q < H.size(); q++) H[q] += sum[k].H[q];
                    for (int q = 0; q < D; q++) g[q] += sum[k].g[q];
                    errs.insert(errs.end(), sum[k].errs.begin(), sum[k].errs.end());
                }
                if (it == 0) { scale = std::clamp(2 * median(errs), 0.0004, 0.004); current = evaluate(); }
                for (int q = 0; q < D; q++) H[(size_t)q * D + q] = H[(size_t)q * D + q] * (1 + lambda) + (q % 6 >= 3 && turnOnly ? 1e12 : 1e-8);
                std::vector<double> x(D);
                bool ok = true;
                for (int i = 0; i < D && ok; i++) { // in-place Cholesky, lower
                    double* Li = &H[(size_t)i * D];
                    for (int j = 0; j <= i; j++) {
                        const double* Lj = &H[(size_t)j * D];
                        double s = Li[j];
                        for (int q = 0; q < j; q++) s -= Li[q] * Lj[q];
                        if (i == j) { if (s <= 0) { ok = false; break; } Li[i] = std::sqrt(s); } else Li[j] = s / Lj[j];
                    }
                }
                if (!ok) { lambda *= 10; continue; }
                for (int i = 0; i < D; i++) { double s = g[i]; for (int q = 0; q < i; q++) s -= H[(size_t)i * D + q] * x[q]; x[i] = s / H[(size_t)i * D + i]; }
                for (int i = D - 1; i >= 0; i--) { double s = x[i]; for (int q = i + 1; q < D; q++) s -= H[(size_t)q * D + i] * x[q]; x[i] = s / H[(size_t)i * D + i]; }

                auto keepPose = S.pose;
                std::vector<Vec3> keepX(pts.size());
                for (size_t n = 0; n < pts.size(); n++) {
                    keepX[n] = mark[pts[n]].X;
                    double r[3] = {el[n].b[0], el[n].b[1], el[n].b[2]};
                    for (auto& A : el[n].W) for (int s = 0; s < 3; s++) for (int q = 0; q < 6; q++) r[s] -= A.second[s * 6 + q] * x[A.first * 6 + q];
                    for (int q = 0; q < 3; q++) mark[pts[n]].X[q] += el[n].Vi[q * 3] * r[0] + el[n].Vi[q * 3 + 1] * r[1] + el[n].Vi[q * 3 + 2] * r[2];
                }
                for (int c = 0; c < nv; c++) {
                    Pose& p = S.pose[lo + fixed + c];
                    const double* d = &x[c * 6];
                    p.R = mul3(p.R, expRot({d[0], d[1], d[2]}));
                    orthonormalise(p.R);
                    for (int r = 0; r < 3; r++) p.t[r] += p.R[r * 3] * d[3] + p.R[r * 3 + 1] * d[4] + p.R[r * 3 + 2] * d[5];
                }
                double now = evaluate();
                if (now < current) {
                    bool done = current - now < 1e-5 * current;
                    current = now; lambda = std::max(lambda * 0.2, 1e-9);
                    if (done) break;
                } else {
                    S.pose = keepPose;
                    for (size_t n = 0; n < pts.size(); n++) mark[pts[n]].X = keepX[n];
                    lambda = std::max(lambda, 1e-6) * 10;
                    if (lambda > 1e4) break;
                }
            }
        };
        const int W = 48, hop = 24, iterations = step == 1 ? 25 : 12;
        for (int lo = 0;; lo += hop) {
            int hi = std::min(lo + W, m);
            if (m - hi < hop / 2) hi = m;
            adjust(lo, hi, lo == 0 ? 1 : W - hop, iterations);
            if (hi == m) break;
            // re-solve what follows against the adjusted window
            for (int i = hi; i < m; i++) {
                S.pose[i] = solvePose(i, i == hi ? S.pose[hi - 1] : S.pose[i - 1], true);
                if (i < std::min(hi + hop, m)) {
                    for (int t : vis[i]) if (mark[t].init && mark[t].frame == i) place(mark[t]);
                } else break;
            }
        }
        for (size_t t = 0; t < mark.size(); t++) {
            Mark& a = mark[t];
            a.adjusted = a.init && seen[t].size() > 3;
            if (!a.init) continue;
            // Only parallax measures depth. Points without it still hold what the network said.
            double wide = 0;
            for (int i : seen[t]) {
                Vec3 p, q;
                for (int c = 0; c < 3; c++) { p[c] = a.X[c] - S.pose[a.frame].t[c]; q[c] = a.X[c] - S.pose[i].t[c]; }
                double pq = p[0] * q[0] + p[1] * q[1] + p[2] * q[2], pp = p[0] * p[0] + p[1] * p[1] + p[2] * p[2], qq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
                wide = std::max(wide, 1 - pq * pq / std::max(pp * qq, 1e-12)); // squared sine of the angle
            }
            a.trust = std::clamp(wide / (0.02 * 0.02), 0.02, 1.0);
        }
        S.align[0] = fitAlign(0, S.align[0]);
        for (int i = 1; i < m; i++) S.align[i] = fitAlign(i, carry(i));
    }
    std::vector<double> errs;
    double cost = 0;
    for (int i = 1; i < m; i++) for (int t : vis[i]) {
        const Mark& a = mark[t];
        if (!a.init || a.frame == i) continue;
        double u, v, z, e = 0.02;
        if (project(S.pose[i], a.X, u, v, z)) e = std::hypot(u - ob(t, i).x, (v - ob(t, i).y) / aspect_);
        errs.push_back(e);
        cost += std::min(e, 0.01);
    }
    S.cost = errs.empty() ? 0 : cost / errs.size();
    if (turnOnly) {
        std::vector<std::vector<double>> each(mark.size());
        for (int i = 0; i < m; i++) for (int t : vis[i]) {
            double u, v, z;
            if (mark[t].init && mark[t].frame != i && project(S.pose[i], mark[t].X, u, v, z)) each[t].push_back(std::hypot(u - ob(t, i).x, (v - ob(t, i).y) / aspect_));
        }
        S.error.assign(mark.size(), 1.0);
        for (size_t t = 0; t < mark.size(); t++) if (!each[t].empty()) S.error[t] = median(each[t]);
    }
    S.medianErr = median(errs);
    if (refine && step == 1) {
        S.samples.resize(m);
        S.geo.resize(tracks_.size());
        for (size_t t = 0; t < tracks_.size(); t++) S.geo[t].assign(tracks_[t].obs.size(), NAN);
        for (int i = 0; i < m; i++) for (int t : vis[i]) {
            const Obs& o = ob(t, i);
            double u, v, z;
            if (!mark[t].init || !o.ok || (int)tracks_[t].obs.size() < std::min(5, m) || !project(S.pose[i], mark[t].X, u, v, z)) continue;
            if (std::hypot(u - o.x, (v - o.y) / aspect_) < 0.004) {
                S.samples[i].push_back({o.x, o.y, o.d, (float)(1 / z)});
                S.geo[t][i - tracks_[t].start] = (float)((1 / z - 1) / k);
            }
        }
    }
    return S;
}

// Is there enough structure above the noise to measure a shift to a tenth of a pixel?
static bool readable(double texture, double n, double noise) { const double real = texture - n * noise / 2; return real > 0.3 * texture && noise < 0.01 * real; }

// Shift of each block of the picture since the first frame. Blocks are large, so that this works in
// dark and grainy places where no corner can be tracked.
void SceneBuilder::watchBlocks(const std::vector<float>& pic, int w, int h) {
    if (start_.empty()) { start_ = pic; blocks_.assign(kBlocksX * kBlocksY, {}); return; }
    const int bw = w / kBlocksX, bh = h / kBlocksY;
    parallelRows(kBlocksY * 8, [&](int r0, int r1) { // blocks of eight rows: one row of blocks each
        for (int r = r0 / 8; r < (r1 + 7) / 8; r++) for (int c = 0; c < kBlocksX; c++) {
            double xx = 0, xy = 0, yy = 0, n = 0, dx = 0, dy = 0, noise = 0;
            for (int pass = 0; pass < 3; pass++) {
                double sg[2] = {}, sr = 0, srr = 0, gr[2] = {};
                xx = xy = yy = n = 0;
                for (int y = std::max(1, r * bh); y < std::min(h - 1, (r + 1) * bh); y++) for (int x = std::max(1, c * bw); x < std::min(w - 1, (c + 1) * bw); x++) {
                    const float* a = &start_[(size_t)y * w + x];
                    const double gx = 0.5 * (a[1] - a[-1]), gy = 0.5 * (a[w] - a[-w]), e = *a - at(pic, w, h, x + (float)dx, y + (float)dy);
                    xx += gx * gx; xy += gx * gy; yy += gy * gy; n++;
                    sg[0] += gx; sg[1] += gy; sr += e; srr += e * e; gr[0] += gx * e; gr[1] += gy * e;
                }
                xx -= sg[0] * sg[0] / n; xy -= sg[0] * sg[1] / n; yy -= sg[1] * sg[1] / n; // the light may change
                gr[0] -= sg[0] * sr / n; gr[1] -= sg[1] * sr / n;
                noise = std::max(1e-9, (srr - sr * sr / n) / n / 2);
                const double det = xx * yy - xy * xy;
                if (pass == 2 || !(det > 1e-12)) break;
                dx = std::clamp(dx + (yy * gr[0] - xy * gr[1]) / det, -3.0, 3.0);
                dy = std::clamp(dy + (xx * gr[1] - xy * gr[0]) / det, -3.0, 3.0);
            }
            // Noise adds to the gradients and makes shifts look smaller than they are
            const double weak = 0.5 * (xx + yy - std::sqrt((xx - yy) * (xx - yy) + 4 * xy * xy)), real = weak - n * noise / 2;
            Block& b = blocks_[(size_t)r * kBlocksX + c];
            b.texture = weak;
            b.noise = std::min(b.noise, noise);
            if (readable(weak, n, noise)) b.calm += std::hypot(dx, dy) * weak / real < 0.3 * w / 256.0;
        }
    });
}

bool SceneBuilder::standsStill() const {
    std::vector<double> moved;
    for (auto& tr : tracks_) {
        double far = 0;
        for (auto& o : tr.obs) far = std::max(far, (double)std::hypot(o.x - tr.obs[0].x, (o.y - tr.obs[0].y) / aspect_));
        if (tr.obs.size() > 1) moved.push_back(far);
    }
    if (moved.empty() || median(moved) < 0.001) return true;
    int cells = 0, still = 0;
    for (auto& b : blocks_) {
        if (!readable(b.texture, double(w_ / 2 / kBlocksX) * (h_ / 2 / kBlocksY), b.noise)) continue;
        cells++;
        still += b.calm * 10 > (n_ - 1) * 6;
    }
    return still >= 6 && still > 0.25 * cells;
}

// A camera that only turns moves near and far alike. When much of the picture, near things included, fits
// that, whatever does not is something moving by itself and no reason to look for a path through the scene.
bool SceneBuilder::onlyTurns(double fov) const {
    const Solution s = run(fov, 12, 1, false, false, nullptr, true);
    int seen[kBlocksX * kBlocksY] = {}, fits[kBlocksX * kBlocksY] = {};
    int all = 0, near = 0;
    for (size_t t = 0; t < tracks_.size(); t++) {
        const Track& tr = tracks_[t];
        if ((int)tr.obs.size() < std::min(n_, 12)) continue;
        const Obs& o = tr.obs[0];
        const int c = std::clamp((int)(o.y * kBlocksY), 0, kBlocksY - 1) * kBlocksX + std::clamp((int)(o.x * kBlocksX), 0, kBlocksX - 1);
        seen[c]++;
        if (s.error[t] > 0.001) continue;
        fits[c]++; all++;
        near += norm_[tr.start][0] * o.d + norm_[tr.start][1] > 0.3;
    }
    int cells = 0, good = 0;
    for (int c = 0; c < kBlocksX * kBlocksY; c++) { cells += seen[c] > 0; good += seen[c] && fits[c] * 2 > seen[c]; }
    return good >= 6 && good > 0.4 * cells && near > 0.2 * all;
}

// With the camera in place every frame shows the same surroundings, so the whole picture can bring the
// depth maps to one scale. Landmarks would do this badly where there are few of them.
std::vector<std::array<double, 2>> SceneBuilder::stillAlign() const {
    std::vector<std::array<double, 2>> out{{norm_[0][0], norm_[0][1]}};
    auto scene = thumb_[0];                             // running mean of what was fitted so far
    for (float& v : scene) v = norm_[0][0] * v + norm_[0][1];
    for (int f = 1; f < n_; f++) {
        std::vector<std::array<float, 3>> p;
        for (size_t i = 0; i < scene.size(); i++) p.push_back({thumb_[f][i], scene[i], 1});
        float s, o;
        if (fitDepth(p, 0.04, norm_[f][0], s, o)) out.push_back({s, o}); else out.push_back({norm_[f][0], norm_[f][1]});
        const float rate = std::max(1.0f / (f + 1), 0.02f);
        for (size_t i = 0; i < scene.size(); i++) {
            const float e = (float)(out[f][0] * thumb_[f][i] + out[f][1]) - scene[i];
            scene[i] += rate * e / (1 + (e / 0.1f) * (e / 0.1f));
        }
    }
    return out;
}

Scene SceneBuilder::solve(Motion motion, double fov, double range) {
    Scene sc;
    sc.first = first_;
    sc.aspect = aspect_;
    if (!n_) return sc;
    bool still = motion == Motion::Static;
    // Without movement in the picture there is nothing to learn about the lens or the path. What moves
    // in front of a camera on a tripod must not be taken for a path either: a camera that moves leaves no
    // large part of the picture in place.
    if (!still) still = standsStill();
    double bf = fov > 0 ? fov : 50, br = range > 0 ? range : 12;
    bool turns = !still && onlyTurns(bf);
    if (!still && !turns && n_ > 2 && (fov <= 0 || range <= 0)) {
        int step = std::max(1, n_ / 24);
        std::vector<std::pair<double, double>> cand;
        for (double f : {20.0, 28.0, 38.0, 50.0, 64.0, 80.0}) for (double r : {2.5, 4.0, 7.0, 12.0, 25.0, 60.0})
            if ((fov <= 0 || f == 20.0) && (range <= 0 || r == 2.5)) cand.push_back({fov > 0 ? fov : f, range > 0 ? range : r});
        double base = run(bf, br, step, false, true).cost;
        std::vector<double> cost(cand.size());
        parallelRows((int)cand.size() * 8, [&](int a, int b) { // blocks of eight rows: one candidate each
            for (int i = a / 8; i < (b + 7) / 8; i++) cost[i] = run(cand[i].first, cand[i].second, step, false, true).cost;
        });
        size_t best = std::min_element(cost.begin(), cost.end()) - cost.begin();
        // fine search around the winner
        std::vector<std::pair<double, double>> near;
        for (double f : {0.85, 1.0, 1.17}) for (double r : {0.7, 0.85, 1.0, 1.2, 1.45})
            if ((fov <= 0 || f == 1.0) && (range <= 0 || r == 1.0)) near.push_back({cand[best].first * f, cand[best].second * r});
        std::vector<double> c2(near.size());
        parallelRows((int)near.size() * 8, [&](int a, int b) {
            for (int i = a / 8; i < (b + 7) / 8; i++) c2[i] = run(near[i].first, near[i].second, step, false, true).cost;
        });
        size_t b2 = std::min_element(c2.begin(), c2.end()) - c2.begin();
        if (c2[b2] < cost[best]) { cand[best] = near[b2]; cost[best] = c2[b2]; }
        if (cost[best] < base * 0.93) { bf = cand[best].first; br = cand[best].second; } // otherwise motion says nothing about the lens
    }
    std::vector<std::array<double, 2>> aligned;
    if (still) aligned = stillAlign();
    Solution s = run(bf, br, 1, still, true, still ? &aligned : nullptr, turns);
    // Inverse depth of the nearest and the farthest surface, in the units of the solve
    auto extent = [&](double& near, double& far) {
        std::vector<float> inv;
        for (auto& key : keys_) for (size_t i = 0; i < key.depth.size(); i += 5)
            if (!std::isnan(key.depth[i])) inv.push_back((float)((s.align[key.index][0] * key.depth[i] + s.align[key.index][1]) * (br - 1) + 1));
        if (inv.size() < 100) return false;
        std::sort(inv.begin(), inv.end());
        near = inv[(size_t)(inv.size() * 0.995)];
        far = std::max((double)inv[(size_t)(inv.size() * 0.02)], near / 80);
        return near > 0;
    };
    // The first guess of the range pulls on the points through the network depth. Solve again
    // from what the motion showed until guess and result agree.
    double near = 1, far = 1;
    bool measured = !still && !turns && extent(near, far);
    auto rescale = [&](double nr) {      // farthest surface at 1, disparity over 0..1
        for (auto& ab : s.align) ab = {ab[0] * (br - 1) / far / (nr - 1), ((ab[1] * (br - 1) + 1) / far - 1) / (nr - 1)};
        for (auto& p : s.pose) for (auto& v : p.t) v *= far;
        for (auto& f : s.samples) for (auto& q : f) q.inv = (float)(q.inv / far);
        br = nr;
    };
    for (int again = 0; measured && again < 4; again++) {
        const double nr = std::clamp(near / far, 1.5, 80.0), change = std::fabs(std::log(nr / br));
        rescale(nr);
        if (again > 0 && change < 0.05) break;
        const auto guess = s.align;
        s = run(bf, br, 1, still, true, &guess);
        measured = extent(near, far);
    }
    if (!still && !turns) {
        // A path that wants the network's depth stretched by another amount in every frame is not one.
        // It happens when somebody close to the camera fills much of the picture. What is left is to follow the turning.
        std::vector<double> q;
        for (int f = 0; f < n_; f++) if (norm_[f][0] > 0) q.push_back(s.align[f][0] / norm_[f][0]);
        std::sort(q.begin(), q.end());
        if (q.size() > 4 && (q[q.size() * 9 / 10] > 2.5 * std::max(q[q.size() / 10], 1e-9) || s.medianErr > 0.005)) {
            turns = true;
            bf = fov > 0 ? fov : 50; br = range > 0 ? range : 12;
            s = run(bf, br, 1, false, true, nullptr, true);
        }
    }
    sc.fov = bf; sc.range = br; sc.error = s.medianErr * 100;
    sc.frames.resize(n_);
    for (int i = 0; i < n_; i++) { sc.frames[i].pose = s.pose[i]; sc.frames[i].a = (float)s.align[i][0]; sc.frames[i].b = (float)s.align[i][1]; }
    sc.warp.assign((size_t)n_ * Scene::kGrid, 0.0f);
    // Where much of the picture does not follow the path, the path may be wrong as well, and the depth
    // must not breathe with it.
    size_t with = 0, all = 0;
    if (!turns && !still) for (size_t t = 0; t < tracks_.size() && t < s.geo.size(); t++) for (size_t i = 0; i < tracks_[t].obs.size(); i++)
        if (tracks_[t].obs[i].ok) { all++; with += !std::isnan(s.geo[t][i]); }
    const bool path = !turns && with * 100 >= all * 86;
    if (!still) steadyAlign(sc, s, path);
    if (path) parallelRows(n_, [&](int f0, int f1) {
        for (int f = f0; f < f1; f++) {
            struct P { float x, y, d, e; };
            std::vector<P> pts;
            for (auto& q : s.samples[f]) {
                float d = sc.frames[f].a * q.d + sc.frames[f].b, target = (float)((q.inv - 1) / (br - 1));
                pts.push_back({q.x, q.y, d, target - d});
            }
            // The bend may only repair small errors of the network. Points that ask for more are on
            // things that move by themselves, where the solved position means nothing.
            const float soft = 0.05f, most = 0.1f;
            float* g = &sc.warp[(size_t)f * Scene::kGrid];
            for (int z = 0; z < Scene::kGz; z++) for (int y = 0; y < Scene::kGy; y++) for (int x = 0; x < Scene::kGx; x++) {
                float sum = 0, ws = 0.35f;      // no correction where there is no evidence
                for (auto& q : pts) {
                    float dx = q.x * (Scene::kGx - 1) - x, dy = q.y * (Scene::kGy - 1) - y, dz = (q.d - z / (Scene::kGz - 1.0f)) / 0.12f;
                    float w = std::exp(-0.5f * (dx * dx + dy * dy) / 1.2f - 0.5f * dz * dz);
                    const float e = q.e / soft;
                    w /= (1 + e * e) * (1 + e * e);
                    sum += w * q.e; ws += w;
                }
                *g++ = std::clamp(sum / ws, -most, most);
            }
        }
    });
    steadyWarp(sc, s, path);
    if (motion == Motion::Smooth) {
        Scene raw = sc;
        for (int i = 0; i < n_; i++) sc.frames[i].pose = smoothPose(raw, first_ + i, 5);
    }
    double tx = std::tan(bf * M_PI / 360), ty = tx / aspect_;
    for (auto& k : keys_) {
        sc.cloudStart.push_back((int)sc.cloud.size());
        const SceneFrame& f = sc.frames[k.index];
        DepthMap disp{k.gw, k.gh, k.depth};
        disp = alignDepth(sc, first_ + k.index, disp);
        for (int y = 0; y < k.gh; y++) for (int x = 0; x < k.gw; x++) {
            float d = disp.v[(size_t)y * k.gw + x];
            if (std::isnan(d)) continue;
            double z = 1 / (smooth01(d) * (br - 1) + 1);
            Vec3 w = toWorld(f.pose, {(2 * (x + 0.5) / k.gw - 1) * tx * z, (2 * (y + 0.5) / k.gh - 1) * ty * z, z});
            const float* c = &k.color[((size_t)y * k.gw + x) * 4];
            sc.cloud.push_back({(float)w[0], (float)w[1], (float)w[2], c[0], c[1], c[2], c[3], (float)(4 * tx * ty * z * z / (k.gw * k.gh))});
        }
    }
    sc.cloudStart.push_back((int)sc.cloud.size());
    return sc;
}

DepthMap alignDepth(const Scene& s, int frame, const DepthMap& raw) {
    DepthMap o{raw.w, raw.h, std::vector<float>(raw.v.size())};
    const SceneFrame& f = s.at(frame);
    const float* g = s.warp.size() == s.frames.size() * Scene::kGrid ? &s.warp[(size_t)(frame - s.first) * Scene::kGrid] : nullptr;
    const int X = Scene::kGx, Y = Scene::kGy, Z = Scene::kGz;
    parallelRows(raw.h, [&](int y0, int y1) {
        for (int y = y0; y < y1; y++) for (int x = 0; x < raw.w; x++) {
            size_t i = (size_t)y * raw.w + x;
            float d = f.a * raw.v[i] + f.b;
            if (g && !std::isnan(d)) {
                float gx = (x + 0.5f) / raw.w * (X - 1), gy = (y + 0.5f) / raw.h * (Y - 1), gz = std::clamp(d, 0.0f, 1.0f) * (Z - 1);
                int ix = std::min((int)gx, X - 2), iy = std::min((int)gy, Y - 2), iz = std::min((int)gz, Z - 2);
                float tx = gx - ix, ty = gy - iy, tz = gz - iz, c = 0;
                for (int k = 0; k < 8; k++) {
                    int a = k & 1, b = k >> 1 & 1, e = k >> 2;
                    c += (a ? tx : 1 - tx) * (b ? ty : 1 - ty) * (e ? tz : 1 - tz) * g[((iz + e) * Y + iy + b) * X + ix + a];
                }
                d += c;
            }
            o.v[i] = d;
        }
    });
    return o;
}

Pose smoothPose(const Scene& s, int frame, double sigma) {
    int n = (int)s.frames.size();
    if (!n) return {};
    int i = std::clamp(frame - s.first, 0, n - 1);
    if (sigma < 0.05) return s.frames[i].pose;
    Pose r;
    r.R.fill(0);
    double ws = 0;
    int rad = (int)std::ceil(sigma * 3);
    for (int k = -rad; k <= rad; k++) {
        int j = i + k;
        if (j < 0 || j >= n || 2 * i - j < 0 || 2 * i - j >= n) continue; // symmetric window: the ends stay put
        double w = std::exp(-k * k / (2 * sigma * sigma));
        for (int q = 0; q < 9; q++) r.R[q] += w * s.frames[j].pose.R[q];
        for (int q = 0; q < 3; q++) r.t[q] += w * s.frames[j].pose.t[q];
        ws += w;
    }
    for (auto& v : r.R) v /= ws;
    for (auto& v : r.t) v /= ws;
    orthonormalise(r.R);
    return r;
}

} // namespace sy
