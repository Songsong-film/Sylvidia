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
constexpr size_t kFrames = 8, kOwners = 8;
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
    const Shown* near = nullptr;
    if (strength > 0) for (auto& s : clip.shown) if (std::abs(s.frame - frame) <= kReach && (!near || std::abs(s.frame - frame) < std::abs(near->frame - frame))) near = &s;
    DepthFill::Flow f;
    if (near) {
        f = DepthFill::between(gray, near->gray, gw, gh);
        size_t known = 0;
        for (float v : f.ok) known += v > 0.4f;
        if (known * 2 < f.ok.size()) near = nullptr;                        // another shot
    }
    if (near) {
        auto look = [&](const DepthMap& d, float x, float y) { return sampleBilinear(d.v.data(), d.w, d.h, (x + 0.5f) / gw * d.w - 0.5f, (y + 0.5f) / gh * d.h - 0.5f); };
        std::vector<std::array<float, 3>> p;
        for (int y = 2; y < gh; y += 4) for (int x = 2; x < gw; x += 4) {
            const size_t i = (size_t)y * gw + x;
            if (f.ok[i] > 0.5f) p.push_back({look(*raw, (float)x, (float)y), look(*near->map, x + f.x[i], y + f.y[i]), 1});
        }
        float s, o;
        if (fitDepth(p, 0.05, a, s, o)) { a += 0.97f * (s - a); b += 0.97f * (o - b); } // a little of its own scale, against slow drift
        const float keep = (float)std::min(0.95, 1.7 * strength), far = (float)std::max(limit, 1e-3);
        const DepthMap& before = *near->map;
        parallelRows(h, [&](int y0, int y1) {
            for (int y = y0; y < y1; y++) for (int x = 0; x < w; x++) {
                const float px = (x + 0.5f) / w * gw - 0.5f, py = (y + 0.5f) / h * gh - 0.5f;
                const size_t i = (size_t)std::clamp((int)(py + 0.5f), 0, gh - 1) * gw + std::clamp((int)(px + 0.5f), 0, gw - 1);
                float& v = out->v[(size_t)y * w + x];
                v = a * v + b;
                const float u = sampleBilinear(before.v.data(), w, h, x + f.x[i] * w / gw, y + f.y[i] * h / gh), e = (u - v) / far;
                v += keep * f.ok[i] / (1 + e * e * e * e) * (u - v);
            }
        });
    } else for (float& v : out->v) v = a * v + b;
    clip.shown.push_front({frame, raw, out, std::move(gray), strength, limit});
    if (clip.shown.size() > kFrames) clip.shown.pop_back();
    return out;
}

void forgetSteadyDepth(const void* owner) {
    std::lock_guard<std::mutex> lock(gLock);
    clips().remove_if([&](const Clip& c) { return c.owner == owner; });
}

} // namespace sy
