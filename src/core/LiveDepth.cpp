#include "LiveDepth.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <list>
#include <mutex>

#include "../gpu/Backend.h"
#include "DepthFill.h"

namespace sy {
namespace {
constexpr int kReach = 12;              // frames
constexpr int kFresh = 4, kFar = 32;
constexpr size_t kOwners = 8;
struct Shown { int frame; std::shared_ptr<const DepthMap> raw, map; std::vector<float> gray; double strength, limit; };
struct Clip { const void* owner; int w, h; std::list<Shown> shown; };      // most recent first
std::mutex gLock;
std::list<Clip>& clips() { static auto* c = new std::list<Clip>; return *c; }
} // namespace

std::shared_ptr<const DepthMap> steadyDepth(const void* owner, int frame, const float* rgba, int w, int h, const std::array<float, 3>& luma,
                                            const std::shared_ptr<const DepthMap>& raw, double strength, double limit) {
    const int gw = 512, gh = std::clamp((int)std::lround(512.0 * h / w), 96, 768);
    std::vector<float> gray((size_t)gw * gh);
    parallelRows(gh, [&](int y0, int y1) {
        for (int y = y0; y < y1; y++) for (int x = 0; x < gw; x++) {
            const float fx = std::clamp((x + 0.5f) / gw * w - 0.5f, 0.0f, w - 1.001f), fy = std::clamp((y + 0.5f) / gh * h - 0.5f, 0.0f, h - 1.001f);
            const int ix = (int)fx, iy = (int)fy;
            const float tx = fx - ix, ty = fy - iy;
            float l = 0;
            for (int c = 0; c < 3; c++) {
                const float* p = rgba + ((size_t)iy * w + ix) * 4 + c;
                l += luma[c] * ((p[0] * (1 - tx) + p[4] * tx) * (1 - ty) + (p[w * 4] * (1 - tx) + p[w * 4 + 4] * tx) * ty);
            }
            gray[(size_t)y * gw + x] = std::log2(1 + 20 * std::max(0.0f, l)) / 6;
        }
    });

    std::lock_guard<std::mutex> lock(gLock);
    auto& all = clips();
    auto c = std::find_if(all.begin(), all.end(), [&](const Clip& k) { return k.owner == owner; });
    if (c == all.end()) all.push_front({owner, w, h, {}}); else all.splice(all.begin(), all, c);
    if (all.size() > kOwners) all.pop_back();
    Clip& clip = all.front();
    if (clip.w != w || clip.h != h) { clip.w = w; clip.h = h; clip.shown.clear(); }
    for (auto& s : clip.shown) if (s.frame == frame && s.raw == raw && s.strength == strength && s.limit == limit) return s.map;
    clip.shown.remove_if([&](const Shown& s) { return s.frame == frame || s.strength != strength || s.limit != limit; });

    float a, b;
    normaliseDepth(*raw, a, b);
    auto out = std::make_shared<DepthMap>(*raw);
    // The frame shown next to this one, and one from a while ago against slow drift
    struct Ref { const Shown* s; DepthFill::Flow f; };
    std::vector<Ref> refs;
    auto refer = [&](int from, int to, bool closest) {
        const Shown* best = nullptr;
        for (auto& s : clip.shown) {
            const int d = std::abs(s.frame - frame), e = best ? std::abs(best->frame - frame) : 0;
            if (d >= from && d <= to && (!best || (closest ? d < e : d > e))) best = &s;
        }
        if (!best) return;
        auto f = DepthFill::between(gray, best->gray, gw, gh);
        size_t known = 0;
        for (float v : f.ok) known += v > 0.4f;
        if (known * 2 >= f.ok.size()) refs.push_back({best, std::move(f)});     // else another shot
    };
    if (strength > 0) {
        refer(1, kReach, true);
        if (!refs.empty()) refer(std::abs(refs[0].s->frame - frame) + 5, kFar, false);
    }
    if (!refs.empty()) {
        auto look = [&](const DepthMap& d, float x, float y) { return sampleBilinear(d.v.data(), d.w, d.h, (x + 0.5f) / gw * d.w - 0.5f, (y + 0.5f) / gh * d.h - 0.5f); };
        std::vector<std::array<float, 3>> p;
        for (auto& r : refs) for (int y = 2; y < gh; y += 4) for (int x = 2; x < gw; x += 4) {
            const size_t i = (size_t)y * gw + x;
            if (r.f.ok[i] > 0.5f) p.push_back({look(*raw, (float)x, (float)y), look(*r.s->map, x + r.f.x[i], y + r.f.y[i]), 1});
        }
        float s, o;
        if (fitDepth(p, 0.05, a, s, o)) { a += 0.95f * (s - a); b += 0.95f * (o - b); } // a little of its own scale, against slow drift
        const float keep = (float)std::min(0.95, 1.86 * strength), far = (float)std::max(limit, 1e-3);
        parallelRows(h, [&](int y0, int y1) {
            for (int y = y0; y < y1; y++) for (int x = 0; x < w; x++) {
                const float px = (x + 0.5f) / w * gw - 0.5f, py = (y + 0.5f) / h * gh - 0.5f;
                const size_t i = (size_t)std::clamp((int)(py + 0.5f), 0, gh - 1) * gw + std::clamp((int)(px + 0.5f), 0, gw - 1), here = (size_t)y * w + x;
                float& v = out->v[here];
                v = a * v + b;
                // Carrying a silhouette from frame to frame would soften it a little each time
                const float step = a * (std::fabs(raw->v[here + (x + 2 < w ? 2 : 0)] - raw->v[here - (x > 1 ? 2 : 0)]) + std::fabs(raw->v[here + (y + 2 < h ? 2 * (size_t)w : 0)] - raw->v[here - (y > 1 ? 2 * (size_t)w : 0)])) / 0.1f;
                float sum = 0, ws = 0, most = 0;
                for (auto& r : refs) {
                    const float u = sampleBilinear(r.s->map->v.data(), w, h, x + r.f.x[i] * w / gw, y + r.f.y[i] * h / gh), e = (u - v) / far, k = r.f.ok[i] / (1 + e * e * e * e);
                    sum += k * u; ws += k; most = std::max(most, k);
                }
                if (ws > 0) v += keep / (1 + 0.25f * std::min(step * step, 1.0f)) * most * (sum / ws - v);
            }
        });
    } else for (float& v : out->v) v = a * v + b;
    clip.shown.push_front({frame, raw, out, std::move(gray), strength, limit});
    // the newest few, and of those before every eighth
    int fresh = 0;
    for (auto it = clip.shown.begin(); it != clip.shown.end();) {
        const bool stay = fresh++ < kFresh || (it->frame % 8 == 0 && std::abs(it->frame - frame) <= kFar);
        if (stay) ++it; else it = clip.shown.erase(it);
    }
    return out;
}

void forgetSteadyDepth(const void* owner) {
    std::lock_guard<std::mutex> lock(gLock);
    clips().remove_if([&](const Clip& c) { return c.owner == owner; });
}

} // namespace sy
