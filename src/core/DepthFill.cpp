#include "DepthFill.h"

#include <algorithm>
#include <cmath>

#include "../gpu/Backend.h"

namespace sy {
float sampleBilinear(const float* i, int w, int h, float x, float y) {
    x = std::clamp(x, 0.0f, w - 1.001f); y = std::clamp(y, 0.0f, h - 1.001f);
    int ix = (int)x, iy = (int)y;
    float tx = x - ix, ty = y - iy;
    const float* p = i + (size_t)iy * w + ix;
    return (p[0] * (1 - tx) + p[1] * tx) * (1 - ty) + (p[w] * (1 - tx) + p[w + 1] * tx) * ty;
}

namespace {
using Img = std::vector<float>;
inline float at(const float* i, int w, int h, float x, float y) { return sampleBilinear(i, w, h, x, y); }

Img half(const Img& s, int w, int h) {
    int nw = w / 2, nh = h / 2;
    Img o((size_t)nw * nh);
    for (int y = 0; y < nh; y++) for (int x = 0; x < nw; x++) {
        float v = 0;
        for (int j = -1; j <= 2; j++) for (int i = -1; i <= 2; i++)
            v += (i == 0 || i == 1 ? 3.f : 1.f) * (j == 0 || j == 1 ? 3.f : 1.f) * s[(size_t)std::clamp(2 * y + j, 0, h - 1) * w + std::clamp(2 * x + i, 0, w - 1)];
        o[(size_t)y * nw + x] = v / 64;
    }
    return o;
}

constexpr int kPatch = 8, kStride = 4;
constexpr float kKeep = 0.75f;          // of the depth known from earlier network frames
constexpr float kNoise = 0.004f;        // difference in log brightness that says nothing

// Mean-free difference between the patch at (x, y) in a and the one moved by (u, v) in b
float patchCost(const float* a, const float* b, int w, int h, int x, int y, float u, float v) {
    float d[kPatch * kPatch], m = 0;
    int n = 0;
    for (int j = 0; j < kPatch; j++) for (int i = 0; i < kPatch; i++, n++) { d[n] = at(b, w, h, x + i + u, y + j + v) - a[(size_t)(y + j) * w + x + i]; m += d[n]; }
    m /= n;
    float s = 0;
    for (int k = 0; k < n; k++) s += std::fabs(d[k] - m);
    return s / n + 0.3f * std::fabs(m);
}
} // namespace

DepthFill::DepthFill(int w, int h, Estimate estimate, Done done) : w_(w), h_(h), estimate_(std::move(estimate)), done_(std::move(done)) {}

// Patches are searched from coarse to fine (inverse search), then every pixel of the finest level
// takes the motion of the nearby patch that explains its surroundings best.
DepthFill::Flow DepthFill::measure(const Frame& A, const Frame& B) const {
    const int levels = (int)A.pyr.size();
    Img fu, fv;                                                 // patch grid of the last level, pixels
    int gw = 0, gh = 0;
    for (int l = levels - 1; l >= 1; l--) {
        const int w = w_ >> l, h = h_ >> l, nw = (w - kPatch) / kStride + 1, nh = (h - kPatch) / kStride + 1;
        const float *a = A.pyr[l].data(), *b = B.pyr[l].data();
        Img u((size_t)nw * nh), v((size_t)nw * nh);
        parallelRows(nh, [&](int r0, int r1) {
            for (int r = r0; r < r1; r++) for (int c = 0; c < nw; c++) {
                const int x = c * kStride, y = r * kStride;
                float bu = 0, bv = 0, best = patchCost(a, b, w, h, x, y, 0, 0) * 0.9f; // standing still wins a draw
                auto consider = [&](float cu, float cv) { float e = patchCost(a, b, w, h, x, y, cu, cv); if (e < best) { best = e; bu = cu; bv = cv; } };
                if (gw) {
                    const int pc = std::clamp((int)std::lround((x / 2.0 ) / kStride), 0, gw - 1), pr = std::clamp((int)std::lround((y / 2.0) / kStride), 0, gh - 1);
                    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
                        size_t k = (size_t)std::clamp(pr + j, 0, gh - 1) * gw + std::clamp(pc + i, 0, gw - 1);
                        if (fu[k] != 0 || fv[k] != 0) consider(2 * fu[k], 2 * fv[k]);
                    }
                }
                if (best > kNoise) { // Gauss-Newton with the gradients of a
                    float gx[kPatch * kPatch], gy[kPatch * kPatch], mx = 0, my = 0, xx = 1e-6f, xy = 0, yy = 1e-6f;
                    int n = 0;
                    for (int j = 0; j < kPatch; j++) for (int i = 0; i < kPatch; i++, n++) {
                        const int px = x + i, py = y + j;
                        gx[n] = 0.5f * (a[(size_t)py * w + std::min(px + 1, w - 1)] - a[(size_t)py * w + std::max(px - 1, 0)]);
                        gy[n] = 0.5f * (a[(size_t)std::min(py + 1, h - 1) * w + px] - a[(size_t)std::max(py - 1, 0) * w + px]);
                        mx += gx[n]; my += gy[n];
                    }
                    mx /= n; my /= n;
                    for (int k = 0; k < n; k++) { gx[k] -= mx; gy[k] -= my; xx += gx[k] * gx[k]; xy += gx[k] * gy[k]; yy += gy[k] * gy[k]; }
                    const float det = xx * yy - xy * xy, lim = 1e-4f;
                    if (det > lim * lim) {
                        float cu = bu, cv = bv;
                        for (int it = 0; it < 8; it++) {
                            float rx = 0, ry = 0;
                            n = 0;
                            for (int j = 0; j < kPatch; j++) for (int i = 0; i < kPatch; i++, n++) {
                                float d = a[(size_t)(y + j) * w + x + i] - at(b, w, h, x + i + cu, y + j + cv);
                                rx += d * gx[n]; ry += d * gy[n];
                            }
                            float du = (yy * rx - xy * ry) / det, dv = (xx * ry - xy * rx) / det, len = std::sqrt(du * du + dv * dv);
                            if (len > 2) { du *= 2 / len; dv *= 2 / len; }
                            cu += du; cv += dv;
                            if (len < 0.02f) break;
                        }
                        if (std::hypot(cu - bu, cv - bv) < kPatch) consider(cu, cv);
                    }
                }
                u[(size_t)r * nw + c] = bu; v[(size_t)r * nw + c] = bv;
            }
        });
        // one look at the neighbours, which repairs patches that got lost
        fu = u; fv = v; gw = nw; gh = nh;
        parallelRows(nh, [&](int r0, int r1) {
            for (int r = r0; r < r1; r++) for (int c = 0; c < nw; c++) {
                const size_t k = (size_t)r * nw + c;
                float best = patchCost(a, b, w, h, c * kStride, r * kStride, u[k], v[k]) * 0.95f;
                for (int q = 0; q < 4; q++) {
                    int i = c + (q == 0) - (q == 1), j = r + (q == 2) - (q == 3);
                    if (i < 0 || j < 0 || i >= nw || j >= nh) continue;
                    size_t m = (size_t)j * nw + i;
                    if (std::fabs(u[m] - u[k]) + std::fabs(v[m] - v[k]) < 0.1f) continue;
                    float e = patchCost(a, b, w, h, c * kStride, r * kStride, u[m], v[m]);
                    if (e < best) { best = e; fu[k] = u[m]; fv[k] = v[m]; }
                }
            }
        });
    }
    Flow f;
    f.x.resize((size_t)w_ * h_); f.y.resize(f.x.size()); f.ok.assign(f.x.size(), 1.0f);
    const float *a = A.pyr[0].data(), *b = B.pyr[0].data();
    parallelRows(h_, [&](int y0, int y1) {
        for (int y = y0; y < y1; y++) for (int x = 0; x < w_; x++) {
            const float gx = ((x - 0.5f) / 2 - (kPatch - 1) / 2.0f) / kStride, gy = ((y - 0.5f) / 2 - (kPatch - 1) / 2.0f) / kStride;
            const int cx = (int)std::floor(gx), cy = (int)std::floor(gy);
            // The four patches around the pixel, then those next to them where the motion is another
            // one: beside an edge all four can belong to the object on the other side.
            float su = 0, sv = 0, ws = 0, tu[16], tv[16];
            int tried = 0;
            static const int order[16][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {-1, 0}, {-1, 1}, {2, 0}, {2, 1}, {0, -1}, {1, -1}, {0, 2}, {1, 2}, {-1, -1}, {2, -1}, {-1, 2}, {2, 2}};
            for (int q = 0; q < 16; q++) {
                const int i = order[q][0], j = order[q][1];
                size_t k = (size_t)std::clamp(cy + j, 0, gh - 1) * gw + std::clamp(cx + i, 0, gw - 1);
                const float u = 2 * fu[k], v = 2 * fv[k];
                if (q >= 4) {
                    bool known = false;
                    for (int t = 0; t < tried && !known; t++) known = std::fabs(tu[t] - u) + std::fabs(tv[t] - v) < 0.3f;
                    if (known) continue;
                }
                tu[tried] = u; tv[tried++] = v;
                float e = 0;
                for (int n = -1; n <= 1; n++) for (int m = -1; m <= 1; m++)
                    e += std::fabs(at(b, w_, h_, x + m + u, y + n + v) - a[(size_t)std::clamp(y + n, 0, h_ - 1) * w_ + std::clamp(x + m, 0, w_ - 1)]);
                e = e / 9 + kNoise;
                const float dx = gx - (cx + i), dy = gy - (cy + j), wt = std::max(0.05f, (1 - std::fabs(dx))) * std::max(0.05f, (1 - std::fabs(dy))) / (e * e * e * e);
                su += wt * u; sv += wt * v; ws += wt;
            }
            size_t o = (size_t)y * w_ + x;
            f.x[o] = su / ws; f.y[o] = sv / ws;
        }
    });
    return f;
}

// Confidence of f: does the way back lead to the same place?
void DepthFill::confirm(Flow& f, const Flow& g) const {
    parallelRows(h_, [&](int y0, int y1) {
        for (int y = y0; y < y1; y++) for (int x = 0; x < w_; x++) {
            size_t i = (size_t)y * w_ + x;
            const float nx = x + f.x[i], ny = y + f.y[i];
            const float ex = f.x[i] + at(g.x.data(), w_, h_, nx, ny), ey = f.y[i] + at(g.y.data(), w_, h_, nx, ny);
            const float e2 = (ex * ex + ey * ey) / (1.0f + 0.01f * (f.x[i] * f.x[i] + f.y[i] * f.y[i]));
            const bool inside = nx > -1 && ny > -1 && nx < w_ && ny < h_;
            f.ok[i] = inside ? 1 / (1 + e2 * e2) : 0.0f;
        }
    });
}

DepthFill::Flow DepthFill::follow(const Flow& a, const Flow& b) const {
    Flow f = a;
    parallelRows(h_, [&](int y0, int y1) {
        for (int y = y0; y < y1; y++) for (int x = 0; x < w_; x++) {
            size_t i = (size_t)y * w_ + x;
            const float nx = x + a.x[i], ny = y + a.y[i];
            f.x[i] += at(b.x.data(), w_, h_, nx, ny);
            f.y[i] += at(b.y.data(), w_, h_, nx, ny);
            f.ok[i] *= at(b.ok.data(), w_, h_, nx, ny);
        }
    });
    return f;
}

std::vector<std::vector<float>> DepthFill::pyramid(std::vector<float> gray) const {
    std::vector<std::vector<float>> p{std::move(gray)};
    for (int l = 1; l < 6 && std::min(w_, h_) >> l >= 2 * kPatch; l++) p.push_back(half(p.back(), w_ >> (l - 1), h_ >> (l - 1)));
    return p;
}

DepthFill::Flow DepthFill::between(const std::vector<float>& a, const std::vector<float>& b, int w, int h) {
    const DepthFill d(w, h, nullptr, nullptr);
    const Frame fa{0, d.pyramid(a), {}, {}}, fb{1, d.pyramid(b), {}, {}};
    Flow f = d.measure(fa, fb);
    d.confirm(f, d.measure(fb, fa));
    return f;
}

bool fitDepth(std::vector<std::array<float, 3>>& p, double soft, double first, float& scale, float& offset) {
    if (p.size() <= 50) return false;
    bool found = false;
    for (int it = 0; it < 10; it++) {
        double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
        for (auto& q : p) { syy += (double)q[2] * q[1] * q[1]; sw += q[2]; sx += q[2] * q[0]; sy += q[2] * q[1]; sxx += (double)q[2] * q[0] * q[0]; sxy += (double)q[2] * q[0] * q[1]; }
        const double det = sw * sxx - sx * sx;
        if (!(det > 1e-9 * sw * sxx)) break;
        double s = (sw * sxy - sx * sy) / det;
        // Both sides are noisy, and a plain regression comes out a little flat. Frame after frame that
        // would add up, so once the two agree well the ratio of their spreads is taken.
        const double steep = std::sqrt(std::max(sw * syy - sy * sy, 0.0) / det);
        if (s > 0.7 * steep) s = steep;
        if (!(s > 0.2 * first && s < 5 * first)) return false;
        scale = (float)s; offset = (float)((sy - s * sx) / sw);
        found = true;
        for (auto& q : p) { const double e = (scale * q[0] + offset - q[1]) / soft; q[2] = (float)(1 / (1 + e * e)); }
    }
    return found;
}

void DepthFill::add(std::vector<float> gray, std::vector<float> net) {
    Frame f;
    f.index = n_++;
    f.pyr = pyramid(std::move(gray));
    if (open_.empty()) {
        open_.push_back(std::move(f));
        net_ = std::move(net);
        key_ = estimate_(net_);
        estimated_++;
        done_(open_.front().index, open_.front().pyr[0], key_);
        return;
    }
    Frame& last = open_.back();
    f.back = measure(f, last);
    f.fwd = measure(last, f);
    Flow raw = f.back;
    confirm(f.back, f.fwd);
    confirm(f.fwd, raw);
    Flow chain = open_.size() == 1 ? f.back : follow(f.back, chain_);
    // How much of the picture can still be found in the last network frame, and how far it went
    auto known = [&](const Flow& c) { double s = 0; for (float v : c.ok) s += v > 0.4f; return s / c.ok.size(); };
    const bool cut = known(f.back) < 0.5;
    if (cut && open_.size() > 1) close(net_);                   // ends the old shot on its last frame
    const bool due = !cut && ((int)open_.size() >= kLongest || known(chain) < 0.8);
    if (cut) {
        open_.clear();
        anchor_ = {};
        open_.push_back(std::move(f));
        key_ = estimate_(net);
        estimated_++;
        done_(open_.front().index, open_.front().pyr[0], key_);
    } else {
        open_.push_back(std::move(f));
        chain_ = std::move(chain);
        if (due) close(net);
    }
    net_ = std::move(net);
}

void DepthFill::finish() {
    if (open_.size() > 1) close(net_);
    open_.clear();
}

void DepthFill::close(const std::vector<float>& net) {
    DepthMap next = estimate_(net);
    estimated_++;
    const int n = (int)open_.size() - 1, W = next.w, H = next.h;
    // The network's scale and offset differ from one call to the next: b = s a + o on what both show
    float s = 1, o = 0, apart = 0;
    {
        float na, nb;
        normaliseDepth(next, na, nb);
        const double soft = na > 0 ? 0.05 / na : 1;
        apart = (float)soft;
        auto compare = [&](const DepthMap& then, const Flow& c, float& s, float& o) {
            std::vector<std::array<float, 3>> p;
            auto look = [&](const DepthMap& d, float px, float py) { return at(d.v.data(), d.w, d.h, (px + 0.5f) / w_ * d.w - 0.5f, (py + 0.5f) / h_ * d.h - 0.5f); };
            for (int y = 2; y < h_; y += 4) for (int x = 2; x < w_; x += 4) {
                const size_t i = (size_t)y * w_ + x;
                if (c.ok[i] >= 0.5f) p.push_back({look(then, x + c.x[i], y + c.y[i]), look(next, (float)x, (float)y), 1});
            }
            if (fitDepth(p, soft, 1, s, o)) return true;
            s = 1; o = 0;
            return false;
        };
        // The network looks at every picture anew and judges the same thing differently. What was seen
        // before is kept for the most part, unless the depth really changed. Besides the last network
        // frame an older one is asked, against slow drift.
        struct Ref { const DepthMap* map; const Flow* flow; float s, o; };
        std::vector<Ref> refs;
        if (compare(key_, chain_, s, o)) refs.push_back({&key_, &chain_, s, o});
        if (!anchor_.empty()) {
            toAnchor_ = follow(chain_, toAnchor_);
            float s2, o2;
            if (compare(anchor_, toAnchor_, s2, o2)) refs.push_back({&anchor_, &toAnchor_, s2, o2});
        }
        if (!refs.empty()) parallelRows(H, [&](int y0, int y1) {
            for (int y = y0; y < y1; y++) for (int x = 0; x < W; x++) {
                const float px = (x + 0.5f) / W * w_ - 0.5f, py = (y + 0.5f) / H * h_ - 0.5f;
                const size_t i = (size_t)std::clamp((int)(py + 0.5f), 0, h_ - 1) * w_ + std::clamp((int)(px + 0.5f), 0, w_ - 1);
                float& v = next.v[(size_t)y * W + x];
                float sum = 0, ws = 0, most = 0;
                for (auto& r : refs) {
                    const float u = r.s * at(r.map->v.data(), W, H, x + r.flow->x[i] * W / w_, y + r.flow->y[i] * H / h_) + r.o, e = (u - v) / (1.5f * apart), k = r.flow->ok[i] / (1 + e * e * e * e);
                    sum += k * u; ws += k; most = std::max(most, k);
                }
                if (ws > 0) v += kKeep * most * (sum / ws - v);
            }
        });
        size_t known = 0;
        for (float v : toAnchor_.ok) known += v > 0.4f;
        if (anchor_.empty() || ++age_ >= 5 || known * 5 < toAnchor_.ok.size() * 3) { anchor_ = key_; toAnchor_ = chain_; age_ = 0; }
    }
    // from every open frame forward to the new network frame
    std::vector<Flow> ahead(n), behind(n);
    for (int k = n - 1; k >= 1; k--) ahead[k] = k == n - 1 ? open_[k + 1].fwd : follow(open_[k + 1].fwd, ahead[k + 1]);
    const float *first = open_[0].pyr[0].data(), *last = open_[n].pyr[0].data();
    auto unlike = [&](const float* now, const float* then, size_t i, const Flow& f) {
        const int x = (int)(i % w_), y = (int)(i / w_);
        float e = 0;
        for (int v = -1; v <= 1; v++) for (int u = -1; u <= 1; u++)
            e += std::fabs(at(then, w_, h_, x + u + f.x[i], y + v + f.y[i]) - now[(size_t)std::clamp(y + v, 0, h_ - 1) * w_ + std::clamp(x + u, 0, w_ - 1)]);
        return e / 9;
    };
    for (int k = 1; k < n; k++) {
        const float* now = open_[k].pyr[0].data();
        behind[k] = k == 1 ? open_[k].back : follow(open_[k].back, behind[k - 1]);
        const float t = (float)k / n;
        DepthMap d{W, H, std::vector<float>((size_t)W * H)};
        parallelRows(H, [&](int y0, int y1) {
            for (int y = y0; y < y1; y++) for (int x = 0; x < W; x++) {
                const float px = (x + 0.5f) / W * w_ - 0.5f, py = (y + 0.5f) / H * h_ - 0.5f, kx = (float)W / w_, ky = (float)H / h_;
                const size_t i = (size_t)std::clamp((int)(py + 0.5f), 0, h_ - 1) * w_ + std::clamp((int)(px + 0.5f), 0, w_ - 1);
                const Flow &A = behind[k], &B = ahead[k];
                float a = at(key_.v.data(), W, H, x + A.x[i] * kx, y + A.y[i] * ky), b = at(next.v.data(), W, H, x + B.x[i] * kx, y + B.y[i] * ky);
                // both in the units of this frame, half way between the two
                a += t * (s * a + o - a);
                b += (1 - t) * ((b - o) / s - b);
                float wa = (1 - t) * (A.ok[i] + 1e-3f), wb = t * (B.ok[i] + 1e-3f);
                if (std::fabs(a - b) > apart) { // one of the two followed the wrong thing: believe the one that looks the same
                    const float ea = unlike(now, first, i, A), eb = unlike(now, last, i, B), least = std::min(ea, eb), noise = least + 2 * kNoise;
                    wa /= 1 + std::pow((ea - least) / noise, 4.0f) * 20;
                    wb /= 1 + std::pow((eb - least) / noise, 4.0f) * 20;
                }
                d.v[(size_t)y * W + x] = (wa * a + wb * b) / (wa + wb);
            }
        });
        done_(open_[k].index, open_[k].pyr[0], d);
    }
    done_(open_[n].index, open_[n].pyr[0], next);
    Frame newest = std::move(open_.back());
    open_.clear();
    open_.push_back(std::move(newest));
    key_ = next;
}

} // namespace sy
