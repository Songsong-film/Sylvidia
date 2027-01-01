#include "Pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>

#include "DepthEngine.h"

namespace sy {
namespace {
using V3 = std::array<double, 3>;
constexpr double kDeg = 3.14159265358979323846 / 180;

V3 toWorld(const Pose& p, const V3& c) {
    V3 r;
    for (int i = 0; i < 3; i++) r[i] = p.R[i * 3] * c[0] + p.R[i * 3 + 1] * c[1] + p.R[i * 3 + 2] * c[2] + p.t[i];
    return r;
}
V3 rotInv(const Pose& p, const V3& d) {
    V3 r;
    for (int i = 0; i < 3; i++) r[i] = p.R[i] * d[0] + p.R[3 + i] * d[1] + p.R[6 + i] * d[2];
    return r;
}
V3 toCamera(const Pose& p, const V3& w) { return rotInv(p, {w[0] - p.t[0], w[1] - p.t[1], w[2] - p.t[2]}); }
V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
V3 unit(const V3& a) { double l = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); l = l > 1e-9 ? l : 1; return {a[0] / l, a[1] / l, a[2] / l}; }

double sstep(double a, double b, double v) { double t = std::clamp((v - a) / std::max(b - a, 1e-6), 0.0, 1.0); return t * t * (3 - 2 * t); }

std::array<float, 3> tintColor(const Tint& t, const ColorSpace& cs) {
    if (t.mode == kColorCct) return cctColor(cs, t.kelvin, t.tint);
    if (t.mode == kColorRgb) return swatchColor(cs, t.rgb[0], t.rgb[1], t.rgb[2]);
    return {1, 1, 1};
}

struct Geometry { double tx, ty, zn; };

// Artist position (x, y on screen, depth 0..1) in the reference frame -> world
V3 placed(const double* p, const Geometry& g) {
    double z = g.zn + p[2] * (1 - g.zn);
    return {(2 * p[0] - 1) * g.tx * z, (2 * p[1] - 1) * g.ty * z, z};
}

// Groups bright cloud points into at most `limit` point emitters. The energy of a surface seen by
// several keyframes is the maximum over them, not the sum.
struct Emit { V3 p; double r, g, b, rad; };
std::vector<Emit> gatherEmitters(const std::vector<CloudPoint>& pts, const std::vector<int>& starts, double lo, double hi,
                                 const std::array<float, 3>& luma, int limit) {
    struct Cell { double w = 0, x = 0, y = 0, z = 0, xx = 0, r = 0, g = 0, b = 0; };
    using Key = std::tuple<int, int, int>;
    std::map<Key, Cell> best;
    const double vox = 0.07;
    for (size_t k = 0; k + 1 < starts.size(); k++) {
        std::map<Key, Cell> cur;
        for (int i = starts[k]; i < starts[k + 1]; i++) {
            const CloudPoint& q = pts[i];
            double m = sstep(lo, hi, q.peak);
            if (m <= 0) continue;
            if (q.peak < 1e5f) m /= 1 + 0.25 * q.peak; // same compression as the extract kernel
            double l = std::max(0.0f, q.r) * luma[0] + std::max(0.0f, q.g) * luma[1] + std::max(0.0f, q.b) * luma[2], w = m * l * q.area;
            if (w <= 0) continue;
            Cell& c = cur[{(int)std::floor(q.x / vox), (int)std::floor(q.y / vox), (int)std::floor(q.z / vox)}];
            c.w += w; c.x += w * q.x; c.y += w * q.y; c.z += w * q.z;
            c.xx += w * ((double)q.x * q.x + (double)q.y * q.y + (double)q.z * q.z);
            c.r += m * q.area * std::max(0.0f, q.r); c.g += m * q.area * std::max(0.0f, q.g); c.b += m * q.area * std::max(0.0f, q.b);
        }
        for (auto& e : cur) { Cell& b = best[e.first]; if (e.second.w > b.w) b = e.second; }
    }
    std::vector<Cell> v;
    for (auto& e : best) v.push_back(e.second);
    std::sort(v.begin(), v.end(), [](const Cell& a, const Cell& b) { return a.w > b.w; });
    for (size_t i = limit; i < v.size(); i++) { // fold the small ones into the nearest kept one
        size_t n = 0; double bd = 1e30;
        for (size_t j = 0; j < (size_t)limit; j++) {
            double d = std::pow(v[j].x / v[j].w - v[i].x / v[i].w, 2) + std::pow(v[j].y / v[j].w - v[i].y / v[i].w, 2) + std::pow(v[j].z / v[j].w - v[i].z / v[i].w, 2);
            if (d < bd) { bd = d; n = j; }
        }
        v[n].r += v[i].r; v[n].g += v[i].g; v[n].b += v[i].b;
    }
    if (v.size() > (size_t)limit) v.resize(limit);
    std::vector<Emit> out;
    for (auto& c : v) {
        V3 p{c.x / c.w, c.y / c.w, c.z / c.w};
        double var = std::max(0.0, c.xx / c.w - (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]));
        out.push_back({p, c.r, c.g, c.b, std::sqrt(var) + 0.012});
    }
    return out;
}

// The analysed cloud is large and the answer only changes with the threshold, so keep recent ones.
std::vector<Emit> sceneEmitters(const ScenePtr& sc, double lo, double hi, const std::array<float, 3>& luma, int limit) {
    struct Item { std::weak_ptr<const Scene> sc; double lo, hi; float l; std::vector<Emit> e; };
    static std::mutex m;
    static auto* cache = new std::vector<Item>;
    {
        std::lock_guard<std::mutex> l(m);
        for (auto& i : *cache) if (i.sc.lock() == sc && i.lo == lo && i.hi == hi && i.l == luma[0]) return i.e;
    }
    auto e = gatherEmitters(sc->cloud, sc->cloudStart, lo, hi, luma, limit);
    std::lock_guard<std::mutex> l(m);
    if (cache->size() >= 8) cache->erase(cache->begin());
    cache->push_back({sc, lo, hi, luma[0], e});
    return e;
}

// Gaussian-in-log-radius weights for the levels of the diffusion pyramid
std::vector<float> levelWeights(int levels, int workHeight, double radius) {
    std::vector<float> w(levels);
    float s = 0;
    for (int k = 0; k < levels; k++) {
        double r = std::log2(1.2 * (1 << k) / (double)workHeight) - std::log2(radius);
        w[k] = (float)std::exp(-r * r / 2.4) + 1e-5f;
        s += w[k];
    }
    for (auto& v : w) v /= s;
    return w;
}

void addLine(SyParams& p, const Pose& cam, const Geometry& g, V3 a, V3 b, float r, float gr, float bl) {
    if (p.lineCount >= SY_MAX_LINES) return;
    a = toCamera(cam, a); b = toCamera(cam, b);
    const double n = 0.02;
    if (a[2] < n && b[2] < n) return;
    auto clip = [&](V3& q, const V3& o) { if (q[2] < n) { double t = (n - q[2]) / (o[2] - q[2]); for (int i = 0; i < 3; i++) q[i] += t * (o[i] - q[i]); } };
    clip(a, b); clip(b, a);
    p.lines[p.lineCount++] = {(float)(0.5 + 0.5 * a[0] / (a[2] * g.tx)), (float)(0.5 + 0.5 * a[1] / (a[2] * g.ty)),
                              (float)(0.5 + 0.5 * b[0] / (b[2] * g.tx)), (float)(0.5 + 0.5 * b[1] / (b[2] * g.ty)), r, gr, bl, 1};
}

int viewOf(int v) {
    switch (v) {
    case kViewDepth: return SY_VIEW_DEPTH;
    case kViewNormals: return SY_VIEW_NORMALS;
    case kViewSources: return SY_VIEW_SOURCES;
    case kViewScatter: return SY_VIEW_SCATTER;
    default: return SY_VIEW_FINAL;
    }
}
} // namespace

void render(Backend& gpu, const Settings& s, const ShotFrame& shot, const HostImage& src, const HostImage* ext,
            const HostImage& dst, int wx1, int wy1, int wx2, int wy2, double pixelAspect) {
    const int W = src.width(), H = src.height();
    if (W < 16 || H < 16) throw std::runtime_error("image too small");
    wx1 = std::max({wx1, src.x1, dst.x1}); wy1 = std::max({wy1, src.y1, dst.y1});
    wx2 = std::min({wx2, src.x2, dst.x2}); wy2 = std::min({wy2, src.y2, dst.y2});
    if (wx2 <= wx1 || wy2 <= wy1) return;
    const ColorSpace& cs = colorSpace(s.colorSpace);
    const auto luma = lumaWeights(cs);
    const double aspect = (double)W / H * pixelAspect;
    const bool ws = s.space == kWorldSpace;
    Geometry g;
    g.tx = std::tan(std::clamp(shot.fov, 5.0, 150.0) * kDeg / 2);
    g.ty = g.tx / aspect;
    g.zn = 1 / std::clamp(shot.range, 1.5, 500.0);
    const Pose cam = ws ? shot.pose : Pose{};

    SyParams p{};
    p.width = W; p.height = H; p.aspect = (float)aspect; p.curve = cs.curve;
    p.lumaR = luma[0]; p.lumaG = luma[1]; p.lumaB = luma[2];
    p.tanX = (float)g.tx; p.tanY = (float)g.ty; p.zNear = (float)g.zn;
    for (int r = 0; r < 3; r++) { for (int c = 0; c < 3; c++) p.c2w[r * 4 + c] = (float)cam.R[r * 3 + c]; p.c2w[r * 4 + 3] = (float)cam.t[r]; }
    p.nearLimit = (float)s.nearLimit; p.farLimit = (float)std::max(s.farLimit, s.nearLimit + 0.001); p.nearFade = (float)std::clamp(s.nearFade, 0.05, 20.0);
    p.extChannel = s.extChannel; p.extNearIsWhite = s.extNearIsWhite; p.extIsDisparity = s.extIsDisparity;
    p.ambient = s.motivation == 1;
    p.thresholdLo = (float)(0.18 * std::pow(2.0, s.threshold));
    p.thresholdHi = (float)(p.thresholdLo * std::pow(2.0, std::max(s.softness, 0.01)));
    p.sourceNearLimit = (float)s.sourceNearLimit;
    p.density = (float)(s.density * 1.4); p.extinction = (float)s.extinction; p.depthResponse = (float)std::clamp(s.depthResponse, 0.05, 8.0);
    p.airGain = (float)s.airLum; p.haloGain = (float)(s.haloLum); p.virtualGain = 1; p.saturation = (float)s.saturation;
    p.airTint = s.airTint.mode != kColorScene;
    auto at = tintColor(s.airTint, cs);
    p.airR = at[0]; p.airG = at[1]; p.airB = at[2];
    p.phase = ws ? s.phase : 0;
    p.screenAirlight = !ws || p.ambient;

    p.boundsOn = ws && s.boundsOn;
    p.bminX = (float)(std::min(s.boundsMin[0], s.boundsMax[0]) * g.tx); p.bmaxX = (float)(std::max(s.boundsMin[0], s.boundsMax[0]) * g.tx);
    p.bminY = (float)(std::min(s.boundsMin[1], s.boundsMax[1]) * g.ty); p.bmaxY = (float)(std::max(s.boundsMin[1], s.boundsMax[1]) * g.ty);
    p.bminZ = (float)std::min(s.boundsMin[2], s.boundsMax[2]); p.bmaxZ = (float)std::max(s.boundsMin[2], s.boundsMax[2]);
    p.boundsFeather = (float)std::max(s.boundsFeather, 1e-3);

    const double t = s.seconds;
    p.texStrength = (float)s.texStrength; p.texPivot = (float)s.texPivot; p.texScale = (float)(7 / std::max(s.texScale, 0.01));
    p.texTurbulence = (float)s.turbulence; p.texFilament = (float)s.filament; p.texVorticity = (float)s.vorticity;
    p.texCos = (float)std::cos(s.texAngle * kDeg); p.texSin = (float)std::sin(s.texAngle * kDeg); p.texNearFade = (float)(s.texNearFade * 0.5); p.texSeed = (float)(s.texSeed % 1000) * 17.31f;
    p.flowX = (float)(s.flow[0] * s.flowSpeed * t); p.flowY = (float)(s.flow[1] * s.flowSpeed * t); p.flowZ = (float)(s.flow[2] * s.flowSpeed * t);
    const double turn = s.vortexRate * t * 10 * kDeg;
    p.vortexCos = (float)std::cos(turn); p.vortexSin = (float)std::sin(turn); p.vortexZ = (float)s.vortexZ; p.evolution = (float)(s.evolution * t * 0.5);

    // shafts
    switch (s.shaftMode) {
    case kShaftPoint: p.shaftMode = ws ? SY_SHAFT_WS_POINT : SY_SHAFT_SS_POINT; break;
    case kShaftAngle: p.shaftMode = ws ? SY_SHAFT_WS_ANGLE : SY_SHAFT_SS_ANGLE; break;
    case kShaftSpot: p.shaftMode = SY_SHAFT_WS_SPOT; break;
    default: p.shaftMode = SY_SHAFT_OFF;
    }
    if (s.shaftLum <= 0 || s.density <= 0) p.shaftMode = SY_SHAFT_OFF;
    p.shaftGain = (float)(s.shaftLum * s.density); p.shaftLength = (float)std::max(s.shaftLength, 0.001);
    p.shaftDecay = (float)s.shaftDecay; p.shaftSpread = (float)s.shaftSpread;
    p.shaftObstruction = (float)std::clamp(s.shaftObstruction, 0.0, 1.0); p.shaftProximity = (float)s.shaftProximity;
    p.shaftU = (float)s.shaftPos[0]; p.shaftV = (float)s.shaftPos[1];
    p.shaftDirU = (float)std::cos(s.shaftAngle * kDeg); p.shaftDirV = (float)std::sin(s.shaftAngle * kDeg);
    V3 lightW = placed(s.shaftPos, g);
    if (s.shaftMode == kShaftAngle) {
        // pitch 0, yaw 0: light arrives from straight ahead, from behind the scene
        double cp = std::cos(s.shaftPitch * kDeg);
        V3 d = rotInv(cam, {cp * std::sin(s.shaftYaw * kDeg), std::sin(s.shaftPitch * kDeg), cp * std::cos(s.shaftYaw * kDeg)});
        p.lightX = (float)d[0]; p.lightY = (float)d[1]; p.lightZ = (float)d[2];
    } else {
        V3 l = toCamera(cam, lightW), a = unit(sub(toCamera(cam, placed(s.aim, g)), l));
        p.lightX = (float)l[0]; p.lightY = (float)l[1]; p.lightZ = (float)l[2];
        p.aimX = (float)a[0]; p.aimY = (float)a[1]; p.aimZ = (float)a[2];
    }
    p.coneCosOuter = (float)std::cos(s.cone * 0.5 * kDeg);
    p.coneCosInner = (float)std::cos(s.cone * 0.5 * (1 - std::clamp(s.coneSoft, 0.01, 1.0)) * kDeg);
    p.shaftTint = s.shaftTint.mode != kColorScene;
    auto st = tintColor(s.shaftTint, cs);
    p.shaftR = st[0]; p.shaftG = st[1]; p.shaftB = st[2];
    p.breakup = (float)s.breakup; p.breakupScale = (float)(2.5 / std::max(s.breakupScale, 0.01)); p.breakupSoft = (float)std::max(s.breakupSoft, 0.02);
    p.breakupPhase = (float)(s.breakupSpeed * t);

    p.dustAmount = (float)(s.dust * 6); p.dustCell = (float)(0.16 * std::pow(2.0, -2.0 * s.dustDensity));
    p.dustSize = (float)(0.004 + 0.03 * s.dustSize) * (0.08f / p.dustCell); p.dustSeed = (float)(s.dustSeed % 10000);
    p.dustX = (float)(0.01 * s.dustSpeed * t); p.dustY = (float)(-0.006 * s.dustSpeed * t); p.dustZ = (float)(0.004 * s.dustSpeed * t);

    p.view = viewOf(s.view);
    p.insetView = s.insetView >= 0 && s.insetView != kViewCloud ? viewOf(s.insetView) : -1;
    p.insetX0 = 0.68f; p.insetX1 = 0.98f; p.insetY0 = 0.03f; p.insetY1 = 0.33f;
    p.depthToAlpha = s.depthToAlpha; p.mixAmount = (float)s.mix;
    V3 virtW = placed(s.virtualPos, g);
    if (s.markSources) {
        auto mark = [&](const V3& c) {
            const float col[3][3] = {{1, 0.15f, 0.1f}, {0.2f, 1, 0.2f}, {0.25f, 0.4f, 1}};
            for (int i = 0; i < 3; i++) {
                V3 a = c, b = c;
                a[i] -= 0.12; b[i] += 0.12;
                addLine(p, cam, g, a, b, col[i][0], col[i][1], col[i][2]);
            }
        };
        if (s.virtualLum > 0) mark(virtW);
        if (p.shaftMode == SY_SHAFT_SS_POINT || p.shaftMode == SY_SHAFT_WS_POINT || p.shaftMode == SY_SHAFT_WS_SPOT) mark(lightW);
    }

    // ---- working resolution
    const int den = s.quality <= 0 ? 4 : s.quality == 1 ? 2 : 1;
    const int w = std::max(8, (W + den - 1) / den), h = std::max(8, (H + den - 1) / den);
    auto pass = [](int pw, int ph, int aw = 0, int ah = 0, int bw = 0, int bh = 0) {
        SyPass q{};
        q.w = pw; q.h = ph; q.aw = aw ? aw : pw; q.ah = ah ? ah : ph; q.bw = bw; q.bh = bh;
        q.compsIn = q.compsOut = 4;
        return q;
    };
    const bool cloudMain = s.view == kViewCloud, cloudInset = !cloudMain && s.insetView == kViewCloud;
    auto shows = [&](int v) { return s.view == v || (s.insetView == v); };
    const bool needScatter = shows(kViewFinal) || shows(kViewScatter);
    // Scene lights first, then the virtual one, which may take its colour from them
    auto addEmitters = [&](const std::vector<Emit>& em) {
        for (auto& e : em) {
            V3 c = toCamera(cam, e.p);
            double zd = (std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]) - g.zn) / (1 - g.zn);
            if (s.sourceNearLimit > 0 && zd < s.sourceNearLimit) continue;
            const double k = 0.16;
            p.emitters[p.emitterCount++] = {(float)c[0], (float)c[1], (float)c[2], (float)e.rad, (float)(e.r * k), (float)(e.g * k), (float)(e.b * k), (float)(s.airFalloff * s.airFalloff * 12)};
        }
        p.virtualIndex = p.emitterCount;
        if (s.virtualLum > 0) {
            V3 c = toCamera(cam, virtW);
            auto col = tintColor(s.virtualTint, cs);
            if (s.virtualTint.mode == kColorScene && p.virtualIndex > 0) { // follow the scene's own light
                double r = 0, gg = 0, b = 0;
                for (int i = 0; i < p.virtualIndex; i++) { r += p.emitters[i].r; gg += p.emitters[i].g; b += p.emitters[i].b; }
                double y = std::max(1e-9, r * luma[0] + gg * luma[1] + b * luma[2]);
                col = {(float)(r / y), (float)(gg / y), (float)(b / y)};
            }
            double k = s.virtualLum * 0.004;
            p.emitters[p.emitterCount++] = {(float)c[0], (float)c[1], (float)c[2], (float)std::max(s.virtualSize, 0.002),
                                            (float)(col[0] * k), (float)(col[1] * k), (float)(col[2] * k), (float)(s.virtualFalloff * s.virtualFalloff * 4)};
        }
    };
    // Without an analysed scene the lights have to be read from the current frame further down.
    // In all other cases the parameters are complete here and go to the GPU once.
    const bool lit3d = needScatter && ws && !p.ambient, ownSources = lit3d && !shot.scene;
    if (needScatter && !ownSources)
        addEmitters(lit3d ? sceneEmitters(shot.scene, p.thresholdLo, p.thresholdHi, luma, SY_MAX_EMITTERS - 2) : std::vector<Emit>{});
    gpu.setParams(p);

    std::shared_ptr<const DepthMap> dm = ext ? nullptr : shot.depth;
    BufferPtr low;
    auto sendDepth = [&] {
        float a = shot.a, b = shot.b;
        if (!shot.hasAlign) normaliseDepth(*dm, a, b);
        std::vector<float> v(dm->v.size());
        for (size_t i = 0; i < v.size(); i++) v[i] = a * dm->v[i] + b;
        low = gpu.filled(v.data(), v.size());
    };
    if (dm && !dm->empty()) sendDepth(); // before any work is queued, so that nothing has to be waited for

    auto lin = gpu.alloc((size_t)W * H * 4);
    SyPass q = pass(W, H);
    q.strideIn = src.stride; q.compsIn = src.comps;
    gpu.run(Kernel::ingest, q, {gpu.wrap(src.data)}, lin);

    // ---- depth
    BufferPtr disp;
    if (ext) {
        q = pass(W, H, ext->width(), ext->height());
        q.strideIn = ext->stride; q.compsIn = ext->comps;
        disp = gpu.alloc((size_t)W * H);
        gpu.run(Kernel::extdepth, q, {gpu.wrap(ext->data)}, disp);
    } else {
        if (!dm && shot.estimate) {
            int nw, nh;
            DepthEngine::inputSize(s.depthModelSize, aspect, nw, nh);
            auto small = gpu.alloc((size_t)nw * nh * 4);
            gpu.run(Kernel::resample, pass(nw, nh, W, H), {lin}, small);
            std::vector<float> cpu((size_t)nw * nh * 4);
            gpu.download(small, cpu.data(), cpu.size());
            dm = shot.estimate(cpu.data(), nw, nh);
            if (dm && !dm->empty()) sendDepth();
        }
        if (low) {
            auto color = gpu.alloc(dm->v.size() * 4), guide = gpu.alloc(dm->v.size() * 4);
            gpu.run(Kernel::resample, pass(dm->w, dm->h, W, H), {lin}, color);
            gpu.run(Kernel::guide, pass(dm->w, dm->h), {color, low}, guide);
            q = pass(W, H, dm->w, dm->h);
            q.f0 = (float)(s.edgeRefine * s.edgeRefine * 12);
            disp = gpu.alloc((size_t)W * H);
            gpu.run(Kernel::refine, q, {guide, lin}, disp);
        } else {
            std::vector<float> flat((size_t)W * H, 0.25f); // no depth: a wall in the middle of the scene
            disp = gpu.filled(flat.data(), flat.size());
        }
    }
    auto separable = [&](Kernel k, int radius, float f0) {
        for (int axis = 0; axis < 2; axis++) {
            auto o = gpu.alloc((size_t)W * H);
            SyPass r = pass(W, H);
            r.axis = axis; r.radius = radius; r.f0 = f0;
            gpu.run(k, r, {disp}, o);
            disp = o;
        }
    };
    if (std::fabs(s.contract) > 1e-3) {
        int r = std::clamp((int)std::lround(std::fabs(s.contract) * 0.012 * H), 1, 48);
        separable(Kernel::morph, r, s.contract > 0 ? 1.0f : -1.0f); // positive grows the foreground
    }
    if (s.soften > 1e-3) {
        float sg = std::max(0.5f, (float)(s.soften * 0.015 * H));
        separable(Kernel::gauss, std::min(60, (int)std::ceil(sg * 2.5f)), sg);
    }
    auto depth = gpu.alloc((size_t)W * H * 2);
    gpu.run(Kernel::depth, pass(W, H), {disp}, depth);
    disp.reset();

    BufferPtr zlow = gpu.alloc((size_t)w * h * 2), air, halo, shafts, dust;
    gpu.run(Kernel::depthdown, pass(w, h, W, H), {depth}, zlow);

    // Without an analysed scene the light sources come from the current frame only.
    std::vector<CloudPoint> live;
    auto small = gpu.alloc((size_t)w * h * 4);
    gpu.run(Kernel::resample, pass(w, h, W, H), {lin}, small);
    if (ownSources || ((cloudMain || cloudInset) && !shot.scene)) {
        const int gw = 160, gh = std::clamp((int)std::lround(160 / aspect), 32, 240);
        auto c = gpu.alloc((size_t)gw * gh * 4), z = gpu.alloc((size_t)gw * gh * 2), e = gpu.alloc((size_t)w * h * 4), ec = gpu.alloc((size_t)gw * gh * 4);
        gpu.run(Kernel::resample, pass(gw, gh, w, h), {small}, c);
        gpu.run(Kernel::depthdown, pass(gw, gh, W, H), {depth}, z);
        gpu.run(Kernel::extract, pass(w, h), {small, zlow}, e);
        gpu.run(Kernel::resample, pass(gw, gh, w, h), {e}, ec);
        std::vector<float> cc((size_t)gw * gh * 4), cz((size_t)gw * gh * 2), ce((size_t)gw * gh * 4);
        gpu.download(c, cc.data(), cc.size()); gpu.download(z, cz.data(), cz.size()); gpu.download(ec, ce.data(), ce.size());
        for (int y = 0; y < gh; y++) for (int x = 0; x < gw; x++) {
            size_t i = (size_t)y * gw + x;
            double zc = cz[i * 2];
            V3 wp = toWorld(cam, {(2 * (x + 0.5) / gw - 1) * g.tx * zc, (2 * (y + 0.5) / gh - 1) * g.ty * zc, zc});
            bool lit = ce[i * 4 + 3] > 1e-3f;
            // keep the energy of the extracted sources; peak only has to pass the threshold again
            const float* o = lit && needScatter ? &ce[i * 4] : &cc[i * 4];
            live.push_back({(float)wp[0], (float)wp[1], (float)wp[2], o[0], o[1], o[2], lit ? 1e6f : 0.0f, (float)(4 * g.tx * g.ty * zc * zc / (gw * gh))});
        }
    }

    if (needScatter) {
        // ---- light sources and the diffusion pyramid
        std::vector<BufferPtr> mip;
        std::vector<std::pair<int, int>> dim;
        auto e0 = gpu.alloc((size_t)w * h * 4);
        gpu.run(Kernel::extract, pass(w, h), {small, zlow}, e0);
        mip.push_back(e0); dim.push_back({w, h});
        while (std::min(dim.back().first, dim.back().second) > 10 && mip.size() < 10) {
            int nw = (dim.back().first + 1) / 2, nh = (dim.back().second + 1) / 2;
            auto o = gpu.alloc((size_t)nw * nh * 4);
            gpu.run(Kernel::down, pass(nw, nh, dim.back().first, dim.back().second), {mip.back()}, o);
            mip.push_back(o); dim.push_back({nw, nh});
        }
        auto diffuse = [&](double radius, float gain) {
            auto lw = levelWeights((int)mip.size(), h, radius);
            BufferPtr acc = mip.back();
            float carry = lw.back() * gain;
            for (int k = (int)mip.size() - 2; k >= 0; k--) {
                auto o = gpu.alloc((size_t)dim[k].first * dim[k].second * 4);
                SyPass r = pass(dim[k].first, dim[k].second, dim[k + 1].first, dim[k + 1].second);
                r.f0 = lw[k] * gain; r.f1 = carry;
                gpu.run(Kernel::up, r, {acc, mip[k]}, o);
                acc = o; carry = 1;
            }
            return acc;
        };
        halo = diffuse(0.004 * std::pow(20.0, 1 - std::clamp(s.haloFalloff, 0.0, 1.0)), 1.0f);

        // ---- airlight
        if (ownSources) { addEmitters(gatherEmitters(live, {0, (int)live.size()}, 1, 2, luma, SY_MAX_EMITTERS - 2)); gpu.setParams(p); }

        BufferPtr veil, points;
        if (p.screenAirlight) veil = diffuse(0.05 * std::pow(12.0, 1 - std::clamp(s.airFalloff, 0.0, 1.0)), (float)(s.airLum * (p.ambient ? 0.5 : 0.3)));
        if (p.emitterCount) {
            points = gpu.alloc((size_t)w * h * 4);
            gpu.run(Kernel::emitters, pass(w, h), {zlow}, points);
        }
        // Both contributions are merged with the pyramid's add kernel at equal size.
        if (veil && points) {
            air = gpu.alloc((size_t)w * h * 4);
            q = pass(w, h, w, h);
            q.f0 = 1; q.f1 = 1;
            gpu.run(Kernel::up, q, {points, veil}, air);
        } else air = veil ? veil : points;
        if (!air) {
            air = gpu.alloc((size_t)w * h * 4);
            q = pass(w, h, w, h); // 0 * a + 0 * b
            gpu.run(Kernel::up, q, {small, small}, air);
        }

        // ---- air texture goes into the fourth channel
        BufferPtr tex;
        if (s.texStrength > 0) {
            auto a = gpu.alloc((size_t)w * h * 4), b = gpu.alloc((size_t)w * h * 4);
            gpu.run(Kernel::air, pass(w, h), {zlow}, a);
            q = pass(w, h); q.radius = 1; q.axis = 0;
            gpu.run(Kernel::denoise, q, {a, zlow}, b);
            q.axis = 1;
            gpu.run(Kernel::denoise, q, {b, zlow}, a);
            tex = a;
        }
        {
            auto o = gpu.alloc((size_t)w * h * 4);
            q = pass(w, h);
            q.radius = tex ? 1 : 0;
            gpu.run(Kernel::pack, q, {air, tex}, o);
            air = o;
        }

        // ---- exposure balance goes into the fourth channel of the halo
        {
            const float amount = (float)std::clamp(s.holdExposure, 0.0, 1.0);
            BufferPtr mean[2];
            if (amount > 0) for (int k = 0; k < 2; k++) {
                const int cw = std::min(w, 32), ch = std::min(h, 18); // averaged in two steps, one cell per GPU thread
                auto a = gpu.alloc((size_t)w * h * 4), b = gpu.alloc((size_t)cw * ch * 4);
                q = pass(w, h); q.radius = k; q.axis = points ? 1 : 0;
                gpu.run(Kernel::meter, q, {small, zlow, air, halo, points}, a);
                gpu.run(Kernel::resample, pass(cw, ch, w, h), {a}, b);
                mean[k] = gpu.alloc(4);
                gpu.run(Kernel::resample, pass(1, 1, cw, ch), {b}, mean[k]);
            }
            auto o = gpu.alloc((size_t)w * h * 4);
            q = pass(w, h); q.f0 = amount;
            gpu.run(Kernel::hold, q, {halo, mean[0], mean[1]}, o);
            halo = o;
        }

        // ---- shafts
        if (p.shaftMode) {
            auto a = gpu.alloc((size_t)w * h * 4), b = gpu.alloc((size_t)w * h * 4);
            if (p.shaftMode == SY_SHAFT_SS_POINT || p.shaftMode == SY_SHAFT_SS_ANGLE) {
                int lv = std::min((int)mip.size() - 1, std::max(2, (int)std::lround(std::log2(h / 45.0))));
                gpu.run(Kernel::shafts2d, pass(w, h, w, h, dim[lv].first, dim[lv].second), {zlow, mip[0], mip[lv]}, a);
            } else gpu.run(Kernel::shafts3d, pass(w, h), {zlow, mip[0]}, a);
            for (int k = 0; k < 2; k++) for (int axis = 0; axis < 2; axis++) {
                q = pass(w, h); q.radius = k + 1; q.axis = axis;
                gpu.run(Kernel::denoise, q, {a, zlow}, b);
                std::swap(a, b);
            }
            shafts = a;
        }

        if (s.dust > 0) {
            dust = gpu.alloc((size_t)W * H);
            gpu.run(Kernel::dust, pass(W, H), {depth}, dust);
        }
    }

    auto window = [&](int ox, int oy, int pw, int ph) { // image coordinates -> host buffer
        SyPass r = pass(pw, ph, w, h);
        r.offX = ox; r.offY = oy;
        r.outX = ox + src.x1 - dst.x1; r.outY = oy + src.y1 - dst.y1;
        r.strideOut = dst.stride; r.compsOut = dst.comps;
        return r;
    };
    auto host = gpu.wrap(dst.data);
    if (!cloudMain)
        gpu.run(Kernel::composite, window(wx1 - src.x1, wy1 - src.y1, wx2 - wx1, wy2 - wy1), {lin, depth, air, halo, shafts, zlow, dust}, host);
    if (cloudMain || cloudInset) {
        int cw = W, ch = H, ox = 0, oy = 0;
        if (cloudInset) { ox = (int)(p.insetX0 * W); oy = (int)(p.insetY0 * H); cw = (int)((p.insetX1 - p.insetX0) * W); ch = (int)((p.insetY1 - p.insetY0) * H); }
        if (ox + src.x1 >= dst.x1 && oy + src.y1 >= dst.y1 && ox + cw + src.x1 <= dst.x2 && oy + ch + src.y1 <= dst.y2) {
            auto img = drawCloud(s, shot, live, cw, ch, p, aspect);
            auto b = gpu.filled(img.data(), img.size());
            gpu.run(Kernel::blit, window(ox, oy, cw, ch), {b}, host);
        }
    }
    gpu.finish();
}

std::vector<float> drawCloud(const Settings& s, const ShotFrame& shot, const std::vector<CloudPoint>& live, int w, int h, const SyParams& p, double aspect) {
    std::vector<float> img((size_t)w * h * 4), zb((size_t)w * h, 1e9f);
    for (size_t i = 0; i < img.size(); i += 4) { img[i] = 0.004f; img[i + 1] = 0.004f; img[i + 2] = 0.005f; img[i + 3] = 1; }
    const std::vector<CloudPoint>& pts = shot.scene ? shot.scene->cloud : live;
    const double tx = p.tanX, ty = tx / aspect;
    Pose view = shot.pose;
    if (s.cloudCamera == 0) { // orbit around the middle of the scene
        double cy = std::cos(s.yaw * kDeg), sy = std::sin(s.yaw * kDeg), ct = std::cos(s.tilt * kDeg), st = std::sin(s.tilt * kDeg), cr = std::cos(s.roll * kDeg), sr = std::sin(s.roll * kDeg);
        const double Y[9] = {cy, 0, -sy, 0, 1, 0, sy, 0, cy}, X[9] = {1, 0, 0, 0, ct, -st, 0, st, ct}, Z[9] = {cr, -sr, 0, sr, cr, 0, 0, 0, 1};
        double T[9];
        auto mul = [](const double* a, const double* b, double* r) { for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { r[i * 3 + j] = 0; for (int k = 0; k < 3; k++) r[i * 3 + j] += a[i * 3 + k] * b[k * 3 + j]; } };
        mul(Y, X, T); mul(T, Z, view.R.data());
        double dist = 1.5 * std::pow(2.0, -s.dolly);
        V3 c{0, 0, 0.55}, f{view.R[2], view.R[5], view.R[8]};
        for (int i = 0; i < 3; i++) view.t[i] = c[i] - f[i] * dist - view.R[i * 3] * s.panX - view.R[i * 3 + 1] * s.panY;
    }
    auto project = [&](const V3& wp, float& x, float& y, float& z) {
        V3 c = toCamera(view, wp);
        if (c[2] < 0.01) return false;
        x = (float)((0.5 + 0.5 * c[0] / (c[2] * tx)) * w); y = (float)((0.5 + 0.5 * c[1] / (c[2] * ty)) * h); z = (float)c[2];
        return true;
    };
    const float ps = std::max(1.0f, s.pointSize * h / 1080.0f + 0.5f);
    for (auto& q : pts) {
        float x, y, z;
        if (!project({q.x, q.y, q.z}, x, y, z)) continue;
        bool lit = q.peak > p.thresholdLo;
        if (s.cloudColor == 2 && !lit) continue;
        float r = q.r, gc = q.g, b = q.b;
        if (s.cloudColor == 1) {
            float d = std::clamp((q.z - p.zNear) / (1 - p.zNear), 0.0f, 1.0f);
            r = std::clamp(1.2f - 1.6f * d, 0.02f, 1.0f); gc = std::clamp(1 - 2.2f * std::fabs(d - 0.45f), 0.02f, 1.0f); b = std::clamp(1.7f * d - 0.35f, 0.02f, 1.0f);
        }
        float rad = std::clamp(ps * 0.6f / z, 0.5f, 12.0f);
        for (int j = (int)std::floor(y - rad); j <= (int)(y + rad); j++) for (int i = (int)std::floor(x - rad); i <= (int)(x + rad); i++) {
            if (i < 0 || j < 0 || i >= w || j >= h) continue;
            size_t k = (size_t)j * w + i;
            if (z >= zb[k]) continue;
            zb[k] = z;
            img[k * 4] = r; img[k * 4 + 1] = gc; img[k * 4 + 2] = b;
        }
    }
    auto line = [&](V3 a, V3 b, float r, float gc, float bl) {
        V3 ca = toCamera(view, a), cb = toCamera(view, b);
        if (ca[2] < 0.02 && cb[2] < 0.02) return;
        auto clip = [&](V3& q, const V3& o) { if (q[2] < 0.02) { double t = (0.02 - q[2]) / (o[2] - q[2]); for (int i = 0; i < 3; i++) q[i] += t * (o[i] - q[i]); } };
        clip(ca, cb); clip(cb, ca);
        double x0 = (0.5 + 0.5 * ca[0] / (ca[2] * tx)) * w, y0 = (0.5 + 0.5 * ca[1] / (ca[2] * ty)) * h, x1 = (0.5 + 0.5 * cb[0] / (cb[2] * tx)) * w, y1 = (0.5 + 0.5 * cb[1] / (cb[2] * ty)) * h;
        int n = (int)std::min(8000.0, std::max(std::fabs(x1 - x0), std::fabs(y1 - y0)) + 1), th = std::max(1, h / 720);
        for (int k = 0; k <= n; k++) {
            int x = (int)(x0 + (x1 - x0) * k / n), y = (int)(y0 + (y1 - y0) * k / n);
            for (int j = 0; j < th; j++) for (int i = 0; i < th; i++) if (x + i >= 0 && y + j >= 0 && x + i < w && y + j < h) {
                float* o = &img[((size_t)(y + j) * w + x + i) * 4];
                o[0] = r; o[1] = gc; o[2] = bl;
            }
        }
    };
    auto frustum = [&](const Pose& c, double d, float r, float gc, float b) {
        V3 o = toWorld(c, {0, 0, 0}), q[4] = {toWorld(c, {-tx * d, -ty * d, d}), toWorld(c, {tx * d, -ty * d, d}), toWorld(c, {tx * d, ty * d, d}), toWorld(c, {-tx * d, ty * d, d})};
        for (int i = 0; i < 4; i++) { line(o, q[i], r, gc, b); line(q[i], q[(i + 1) % 4], r, gc, b); }
    };
    if (s.showCameras) {
        if (shot.scene && s.cloudCamera == 0) {
            int n = (int)shot.scene->frames.size(), step = std::max(1, n / 24);
            for (int i = 0; i < n; i += step) { float t = n > 1 ? (float)i / (n - 1) : 0; frustum(shot.scene->frames[i].pose, 0.05, 0.5f * t, 0.25f, 0.5f * (1 - t)); }
        }
        if (s.cloudCamera == 0) frustum(shot.pose, 0.1, 1, 0.55f, 0.1f);
    }
    Geometry g{tx, ty, p.zNear};
    auto axes = [&](const V3& c) {
        const float col[3][3] = {{1, 0.15f, 0.1f}, {0.2f, 1, 0.2f}, {0.25f, 0.4f, 1}};
        for (int i = 0; i < 3; i++) { V3 a = c, b = c; a[i] -= 0.15; b[i] += 0.15; line(a, b, col[i][0], col[i][1], col[i][2]); }
    };
    if (s.virtualLum > 0) axes(placed(s.virtualPos, g));
    if (s.shaftMode == kShaftPoint || s.shaftMode == kShaftSpot) axes(placed(s.shaftPos, g));
    if (s.shaftMode == kShaftSpot) line(placed(s.shaftPos, g), placed(s.aim, g), 1, 0.8f, 0.2f);
    if (p.boundsOn) {
        const double X[2] = {p.bminX, p.bmaxX}, Y[2] = {p.bminY, p.bmaxY}, Z[2] = {p.bminZ, p.bmaxZ};
        for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) {
            line({X[0], Y[i], Z[j]}, {X[1], Y[i], Z[j]}, 0.5f, 0.5f, 0.5f);
            line({X[i], Y[0], Z[j]}, {X[i], Y[1], Z[j]}, 0.5f, 0.5f, 0.5f);
            line({X[i], Y[j], Z[0]}, {X[i], Y[j], Z[1]}, 0.5f, 0.5f, 0.5f);
        }
    }
    return img;
}

} // namespace sy
