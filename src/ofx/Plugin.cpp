// OpenFX entry points, written against the C API.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <list>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../core/DepthEngine.h"
#include "../core/DepthFill.h"
#include "../core/LiveDepth.h"
#include "../core/Pipeline.h"
#include "Params.h"
#include "ofxGPURender.h"
#include "ofxImageEffect.h"
#include "ofxMessage.h"
#include "ofxProgress.h"
#include "ofxTimeLine.h"

#if defined(_WIN32)
  #define SY_EXPORT extern "C" __declspec(dllexport)
#else
  #define SY_EXPORT extern "C" __attribute__((visibility("default")))
#endif

using namespace sy;

namespace {
OfxHost* gHost = nullptr;
const OfxPropertySuiteV1* gProp = nullptr;
const OfxImageEffectSuiteV1* gFx = nullptr;
const OfxParameterSuiteV1* gParam = nullptr;
const OfxMessageSuiteV1* gMsg = nullptr;
const OfxProgressSuiteV1* gProgress = nullptr;
const OfxTimeLineSuiteV1* gTimeLine = nullptr;

const char* kDepthClip = "Depth";

// Everything goes to a file in the cache folder, or to the one named by SYLVIDIA_LOG
std::string logPath() {
    if (const char* p = std::getenv("SYLVIDIA_LOG")) return p;
    return (std::filesystem::u8path(SceneCache::root()) / "sylvidia.log").u8string();
}
void logLine(const std::string& s) {
    static std::mutex m;
    std::lock_guard<std::mutex> l(m);
    std::fprintf(stderr, "Sylvidia: %s\n", s.c_str());
    static const std::filesystem::path path = [] {
        const auto p = std::filesystem::u8path(logPath());
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
        if (std::filesystem::file_size(p, ec) > (1 << 20) && !ec) std::filesystem::rename(p, std::filesystem::path(p) += ".old", ec);
        return p;
    }();
    char when[32] = "";
    const std::time_t now = std::time(nullptr);
    if (const std::tm* t = std::localtime(&now)) std::strftime(when, sizeof when, "%Y-%m-%d %H:%M:%S", t);
    std::ofstream(path, std::ios::app) << when << "  " << s << '\n';
}

// ---------------------------------------------------------------- parameters

void setStr(OfxPropertySetHandle p, const char* n, const std::string& v, int i = 0) { gProp->propSetString(p, n, i, v.c_str()); }
void setInt(OfxPropertySetHandle p, const char* n, int v, int i = 0) { gProp->propSetInt(p, n, i, v); }
void setDbl(OfxPropertySetHandle p, const char* n, double v, int i = 0) { gProp->propSetDouble(p, n, i, v); }
int getInt(OfxPropertySetHandle p, const char* n, int def = 0, int i = 0) { int v = def; return gProp->propGetInt(p, n, i, &v) == kOfxStatOK ? v : def; }
double getDbl(OfxPropertySetHandle p, const char* n, double def = 0, int i = 0) { double v = def; return gProp->propGetDouble(p, n, i, &v) == kOfxStatOK ? v : def; }
std::string getStr(OfxPropertySetHandle p, const char* n, int i = 0) { char* v = nullptr; return gProp->propGetString(p, n, i, &v) == kOfxStatOK && v ? v : ""; }
void* getPtr(OfxPropertySetHandle p, const char* n) { void* v = nullptr; return gProp->propGetPointer(p, n, 0, &v) == kOfxStatOK ? v : nullptr; }

struct Definer {
    OfxParamSetHandle set;
    std::string parent;
    OfxPropertySetHandle define(const char* type, const std::string& name, const std::string& label, const char* hint) {
        OfxPropertySetHandle p = nullptr;
        if (gParam->paramDefine(set, type, name.c_str(), &p) != kOfxStatOK) throw std::runtime_error("cannot define parameter " + name);
        setStr(p, kOfxPropLabel, label);
        setStr(p, kOfxParamPropScriptName, name);
        if (hint) setStr(p, kOfxParamPropHint, hint);
        if (!parent.empty()) setStr(p, kOfxParamPropParent, parent);
        return p;
    }
    void choiceOf(const std::string& n, const std::string& l, int def, const std::vector<const char*>& o, const char* hint, bool animates) {
        auto p = define(kOfxParamTypeChoice, n, l, hint);
        for (size_t i = 0; i < o.size(); i++) setStr(p, kOfxParamPropChoiceOption, o[i], (int)i);
        setInt(p, kOfxParamPropDefault, def);
        setInt(p, kOfxParamPropAnimates, animates);
    }
    void intOf(const std::string& n, const std::string& l, int def, int lo, int hi, const char* hint) {
        auto p = define(kOfxParamTypeInteger, n, l, hint);
        setInt(p, kOfxParamPropDefault, def);
        for (const char* k : {kOfxParamPropMin, kOfxParamPropDisplayMin}) setInt(p, k, lo);
        for (const char* k : {kOfxParamPropMax, kOfxParamPropDisplayMax}) setInt(p, k, hi);
        setInt(p, kOfxParamPropAnimates, 0);
    }
    void choice(const std::string& n, const std::string& l, int& v, const std::vector<const char*>& o, const char* hint) { choiceOf(n, l, v, o, hint, false); }
    void extraChoice(const std::string& n, const std::string& l, int def, const std::vector<const char*>& o, const char* hint) { choiceOf(n, l, def, o, hint, false); }
    void integer(const std::string& n, const std::string& l, int& v, int lo, int hi, const char* hint) { intOf(n, l, v, lo, hi, hint); }
    void extraInt(const std::string& n, const std::string& l, int def, int lo, int hi, const char* hint) { intOf(n, l, def, lo, hi, hint); }
    void real(const std::string& n, const std::string& l, double& v, double lo, double hi, const char* hint) { real(n, l, v, lo, hi, hint, lo, hi); }
    void real(const std::string& n, const std::string& l, double& v, double lo, double hi, const char* hint, double hardLo, double hardHi) {
        auto p = define(kOfxParamTypeDouble, n, l, hint);
        setStr(p, kOfxParamPropDoubleType, kOfxParamDoubleTypePlain);
        // Auto is what a new node starts with; Settings keeps the values used without analysis
        setDbl(p, kOfxParamPropDefault, n == "fov" || n == "depthRange" ? 0 : v);
        setDbl(p, kOfxParamPropMin, hardLo); setDbl(p, kOfxParamPropMax, hardHi);
        setDbl(p, kOfxParamPropDisplayMin, lo); setDbl(p, kOfxParamPropDisplayMax, hi);
        setDbl(p, kOfxParamPropIncrement, (hi - lo) / 200);
        setInt(p, kOfxParamPropDigits, 3);
    }
    void boolean(const std::string& n, const std::string& l, bool& v, const char* hint) {
        auto p = define(kOfxParamTypeBoolean, n, l, hint);
        setInt(p, kOfxParamPropDefault, v);
        setInt(p, kOfxParamPropAnimates, 0);
    }
    void color(const std::string& n, const std::string& l, double* v, const char* hint) {
        auto p = define(kOfxParamTypeRGB, n, l, hint);
        for (int i = 0; i < 3; i++) setDbl(p, kOfxParamPropDefault, v[i], i);
    }
    void button(const char* n, const char* l, const char* hint) { define(kOfxParamTypePushButton, n, l, hint); }
    void text(const char* n, const char* l, const char* def) {
        auto p = define(kOfxParamTypeString, n, l, nullptr);
        setStr(p, kOfxParamPropStringMode, kOfxParamStringIsSingleLine);
        setStr(p, kOfxParamPropDefault, def);
        setInt(p, kOfxParamPropEnabled, 0);
        setInt(p, kOfxParamPropAnimates, 0);
        setInt(p, kOfxParamPropEvaluateOnChange, 0);
    }
    void group(const char* n, const char* l, bool open) {
        parent.clear();
        auto p = define(kOfxParamTypeGroup, n, l, nullptr);
        setInt(p, kOfxParamPropGroupOpen, open);
        parent = n;
    }
    void end() { parent.clear(); }
};

struct Reader {
    OfxParamSetHandle set;
    double time;
    template <class... A> bool get(const std::string& n, A*... out) {
        OfxParamHandle h = nullptr;
        return gParam->paramGetHandle(set, n.c_str(), &h, nullptr) == kOfxStatOK && gParam->paramGetValueAtTime(h, time, out...) == kOfxStatOK;
    }
    void choice(const std::string& n, const std::string&, int& v, const std::vector<const char*>&, const char*) { get(n, &v); }
    void extraChoice(const std::string&, const std::string&, int, const std::vector<const char*>&, const char*) {}
    void integer(const std::string& n, const std::string&, int& v, int, int, const char*) { get(n, &v); }
    void extraInt(const std::string&, const std::string&, int, int, int, const char*) {}
    void real(const std::string& n, const std::string&, double& v, double, double, const char*, double = 0, double = 0) { get(n, &v); }
    void boolean(const std::string& n, const std::string&, bool& v, const char*) { int i = v; if (get(n, &i)) v = i != 0; }
    void color(const std::string& n, const std::string&, double* v, const char*) { get(n, &v[0], &v[1], &v[2]); }
    void button(const char*, const char*, const char*) {}
    void text(const char*, const char*, const char*) {}
    void group(const char*, const char*, bool) {}
    void end() {}
};

OfxParamSetHandle paramSet(OfxImageEffectHandle fx) { OfxParamSetHandle s = nullptr; gFx->getParamSet(fx, &s); return s; }
int readInt(OfxImageEffectHandle fx, const char* n, double t, int def) { Reader r{paramSet(fx), t}; int v = def; r.get(n, &v); return v; }
std::string readString(OfxImageEffectHandle fx, const char* n) {
    OfxParamHandle h = nullptr;
    char* v = nullptr;
    if (gParam->paramGetHandle(paramSet(fx), n, &h, nullptr) != kOfxStatOK || gParam->paramGetValue(h, &v) != kOfxStatOK || !v) return "";
    return v;
}
void writeString(OfxImageEffectHandle fx, const char* n, const std::string& v) {
    OfxParamHandle h = nullptr;
    if (readString(fx, n) != v && gParam->paramGetHandle(paramSet(fx), n, &h, nullptr) == kOfxStatOK) gParam->paramSetValue(h, v.c_str());
}
void enable(OfxImageEffectHandle fx, std::initializer_list<const char*> names, bool on) {
    for (const char* n : names) {
        OfxParamHandle h = nullptr;
        OfxPropertySetHandle p = nullptr;
        if (gParam->paramGetHandle(paramSet(fx), n, &h, &p) == kOfxStatOK && p) setInt(p, kOfxParamPropEnabled, on);
    }
}

Settings readSettings(OfxImageEffectHandle fx, double time) {
    Settings s;
    Reader r{paramSet(fx), time};
    visitParams(r, s);
    return s;
}

bool connected(OfxImageEffectHandle fx, const char* clip) {
    OfxImageClipHandle c = nullptr;
    OfxPropertySetHandle p = nullptr;
    return gFx->clipGetHandle(fx, clip, &c, &p) == kOfxStatOK && p && getInt(p, kOfxImageClipPropConnected);
}
OfxPropertySetHandle clipProps(OfxImageEffectHandle fx, const char* clip) {
    OfxImageClipHandle c = nullptr;
    OfxPropertySetHandle p = nullptr;
    return gFx->clipGetHandle(fx, clip, &c, &p) == kOfxStatOK ? p : nullptr;
}

// ---------------------------------------------------------------- frames to analyze

// Times this node has been rendered at
struct Rendered { double lo = 1e300, hi = -1e300, last = NAN; };
std::mutex gRenderedLock;
std::string& renderedOn() { static auto* s = new std::string; return *s; } // device of the last render, for Show Details
std::map<const void*, Rendered>& rendered() { static auto* m = new std::map<const void*, Rendered>; return *m; }

struct Range {
    int first = 0, last = -1;
    int cutFirst = 0, cutLast = -1;     // without handles
    bool cutKnown = false;
    Rendered shown;
    std::string how;                    // where the numbers are from
    int count() const { return last - first + 1; }
    std::string text() const {
        if (last < first) return "";
        return std::to_string(first) + "-" + std::to_string(last) + " (" + std::to_string(count()) + " fr)";
    }
};

// OpenFX has no property for "the part of the source that the timeline shows". Hosts tell it in different
// places, so every one that could is looked at, and only an answer that fits the others is believed.
Range framesToAnalyze(OfxImageEffectHandle fx, double time, bool log = false, int mode = -1) {
    Range r;
    auto cp = clipProps(fx, kOfxImageEffectSimpleSourceClipName), op = clipProps(fx, kOfxImageEffectOutputClipName);
    if (!cp) return r;
    struct Span { double a = 1, b = 0; bool ok() const { return std::isfinite(a) && std::isfinite(b) && b >= a && std::fabs(a) < 1e8 && std::fabs(b) < 1e8; } double length() const { return b - a + 1; } };
    auto span = [](OfxPropertySetHandle p, const char* n) { Span s; if (p) { s.a = getDbl(p, n, 1, 0); s.b = getDbl(p, n, 0, 1); } return s; };
    const Span media = span(cp, kOfxImageEffectPropFrameRange), mediaRaw = span(cp, kOfxImageEffectPropUnmappedFrameRange), out = span(op, kOfxImageEffectPropFrameRange), outRaw = span(op, kOfxImageEffectPropUnmappedFrameRange);
    Span line;
    double now = -1;
    if (gTimeLine) {
        if (gTimeLine->getTimeBounds && gTimeLine->getTimeBounds(fx, &line.a, &line.b) != kOfxStatOK) line = {};
        if (gTimeLine->getTime) gTimeLine->getTime(fx, &now);
    }
    OfxPropertySetHandle ip = nullptr;
    gFx->getPropertySet(fx, &ip);
    const double duration = ip ? getDbl(ip, kOfxImageEffectInstancePropEffectDuration, -1) : -1;
    Rendered seen;
    { std::lock_guard<std::mutex> l(gRenderedLock); auto i = rendered().find(fx); if (i != rendered().end()) seen = i->second; }
    r.shown = seen;
    if (log) {
        auto show = [](const Span& s) { char t[64]; std::snprintf(t, sizeof t, s.ok() ? "%g..%g" : "none", s.a, s.b); return std::string(t); };
        char t[700];
        std::snprintf(t, sizeof t, "host %s %s, %s context | source range %s, unmapped %s, %g fps | output range %s, unmapped %s, %g fps | effect duration %g | timeline bounds %s, time %g | action time %g | rendered so far %s, last %g",
                      getStr(gHost->host, kOfxPropName).c_str(), getStr(gHost->host, kOfxPropVersionLabel).c_str(), ip ? getStr(ip, kOfxImageEffectPropContext).c_str() : "?", show(media).c_str(), show(mediaRaw).c_str(),
                      getDbl(cp, kOfxImageEffectPropFrameRate, 0), show(out).c_str(), show(outRaw).c_str(), op ? getDbl(op, kOfxImageEffectPropFrameRate, 0) : 0, duration, show(line).c_str(), now, time, show({seen.lo, seen.hi}).c_str(), seen.last);
        logLine(t);
    }
    if (!media.ok()) return r;
    const int m0 = (int)std::ceil(media.a), m1 = (int)std::floor(media.b);
    r.first = r.cutFirst = m0; r.last = r.cutLast = m1;
    if (mode < 0) mode = readInt(fx, "analyzeRange", time, 0);
    if (mode == 1) { r.how = "whole clip"; return r; }
    if (mode == 2) {
        r.first = std::max(m0, readInt(fx, "rangeStart", time, m0));
        r.last = std::min(m1, readInt(fx, "rangeEnd", time, m1));
        r.how = "custom range";
        return r;
    }
    auto take = [&](const Span& s, const char* how) {
        if (r.cutKnown || !s.ok()) return;
        const double a = std::max(s.a, media.a), b = std::min(s.b, media.b);
        if (b < a) return;
        // another clock: the frame on the screen is one of the clip, but not in this part
        if (seen.last >= media.a && seen.last <= media.b && (seen.last < a - 1 || seen.last > b + 1)) return;
        // The length of a whole timeline that happens to overlap the clip. Only the effect's duration tells.
        if (duration >= 1 && std::fabs(duration - s.length()) > 1.5 && s.a <= media.a && duration < media.length()) return;
        r.cutFirst = (int)std::ceil(a); r.cutLast = (int)std::floor(b);
        r.cutKnown = r.cutLast >= r.cutFirst && (s.a > media.a || s.b < media.b || std::fabs(duration - media.length()) < 1.5);
        if (r.cutKnown) r.how = how; else { r.cutFirst = m0; r.cutLast = m1; }
    };
    take(line, "timeline bounds");
    take(out, "output range");
    take(outRaw, "output range, unmapped");
    if (seen.hi >= seen.lo && std::fabs(seen.hi - seen.lo + 1 - duration) < 0.5) take({seen.lo, seen.hi}, "frames shown so far, as many as the effect is long");
    if (!r.cutKnown) { r.how = "whole clip, the host does not tell which part is used"; return r; }
    const int handles = std::max(0, readInt(fx, "handles", time, 0));
    r.first = std::max(m0, r.cutFirst - handles);
    r.last = std::min(m1, r.cutLast + handles);
    return r;
}

void refreshUi(OfxImageEffectHandle fx, double time) {
    Settings s = readSettings(fx, time);
    bool ws = s.space == kWorldSpace, ext = s.depthSource == kDepthExternal, spot = s.shaftMode == kShaftSpot, on = s.shaftMode != kShaftOff;
    enable(fx, {"phase", "boundsOn"}, ws);
    enable(fx, {"boundsX0", "boundsX1", "boundsY0", "boundsY1", "boundsZ0", "boundsZ1", "boundsFeather"}, ws && s.boundsOn);
    enable(fx, {"extChannel", "extNearIsWhite", "extIsDisparity"}, ext);
    enable(fx, {"depthModelSize", "edgeRefine"}, s.depthSource <= kDepthStable);
    enable(fx, {"deflicker", "deflickerThreshold"}, s.depthSource <= kDepthStable);
    enable(fx, {"threshold", "softness"}, s.motivation == 0);
    enable(fx, {"shaftX", "shaftY"}, on && s.shaftMode != kShaftAngle);
    enable(fx, {"shaftZ"}, spot || (ws && s.shaftMode == kShaftPoint));
    enable(fx, {"aimX", "aimY", "aimZ", "cone", "coneSoft"}, spot);
    enable(fx, {"shaftAngle"}, s.shaftMode == kShaftAngle && !ws);
    enable(fx, {"shaftPitch", "shaftYaw"}, s.shaftMode == kShaftAngle && ws);
    enable(fx, {"shaftLength"}, on && !spot && (!ws || s.shaftMode == kShaftAngle));
    enable(fx, {"shaftSpread"}, on && !ws && !spot);
    enable(fx, {"shaftProximity"}, s.shaftMode == kShaftPoint);
    auto tint = [&](const char* k, const char* t, const char* c, const Tint& v) { enable(fx, {k, t}, v.mode == kColorCct); enable(fx, {c}, v.mode == kColorRgb); };
    tint("airKelvin", "airTint", "airRGB", s.airTint);
    tint("rayKelvin", "rayTint", "rayRGB", s.shaftTint);
    tint("virtualKelvin", "virtualTint", "virtualRGB", s.virtualTint);
    const int mode = readInt(fx, "analyzeRange", time, 0);
    enable(fx, {"handles"}, mode == 0);
    enable(fx, {"rangeStart", "rangeEnd"}, mode == 2);

    const Range r = framesToAnalyze(fx, time);
    writeString(fx, "planned", r.text());
    const std::string id = readString(fx, "sceneId");
    if (id.empty()) return;
    const ScenePtr sc = SceneCache::loadScene(id);
    writeString(fx, "analyzed", sc ? Range{sc->first, sc->first + (int)sc->frames.size() - 1}.text() : "");
    if (!sc) {
        writeString(fx, "state", "Analyze again");
        writeString(fx, "details", "The stored analysis is not on this computer, or it is from an older version. Press Analyze Scene again.");
        writeString(fx, "device", "");
    } else if (r.cutKnown && !(sc->has(r.cutFirst) && sc->has(r.cutLast))) {
        writeString(fx, "state", "Cut changed: analyze");
    } else {
        const std::string state = readString(fx, "state");
        if (state == "Not analyzed" || state == "Analyze again" || state == "Cut changed: analyze") writeString(fx, "state", "Analyzed");
    }
}

// ---------------------------------------------------------------- images

struct Image {
    OfxPropertySetHandle h = nullptr;
    HostImage img;
    Image() = default;
    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;
    ~Image() { if (h) gFx->clipReleaseImage(h); }
    bool fetch(OfxImageEffectHandle fx, const char* clip, double time) {
        OfxImageClipHandle c = nullptr;
        if (gFx->clipGetHandle(fx, clip, &c, nullptr) != kOfxStatOK || gFx->clipGetImage(c, time, nullptr, &h) != kOfxStatOK) { h = nullptr; return false; }
        if (getStr(h, kOfxImageEffectPropPixelDepth) != kOfxBitDepthFloat) throw std::runtime_error("only 32 bit float images are supported");
        std::string comp = getStr(h, kOfxImageEffectPropComponents);
        img.comps = comp == kOfxImageComponentRGBA ? 4 : comp == kOfxImageComponentRGB ? 3 : 1;
        img.data = getPtr(h, kOfxImagePropData);
        img.x1 = getInt(h, kOfxImagePropBounds, 0, 0); img.y1 = getInt(h, kOfxImagePropBounds, 0, 1);
        img.x2 = getInt(h, kOfxImagePropBounds, 0, 2); img.y2 = getInt(h, kOfxImagePropBounds, 0, 3);
        img.stride = getInt(h, kOfxImagePropRowBytes) / 4;
        if (!img.stride) img.stride = img.width() * img.comps;
        return img.data != nullptr && img.width() > 0 && img.height() > 0;
    }
};
// ---------------------------------------------------------------- shot data

using DepthPtr = std::shared_ptr<const DepthMap>;

// Depth of recently seen pictures, so that moving a slider does not run the network again.
DepthPtr estimateCached(const float* rgba, int w, int h, const ColorSpace& cs, int level) {
    uint64_t key = 1469598103934665603ull ^ (uint64_t)level * 7919 ^ (uint64_t)(&cs - kColorSpaces) * 104729 ^ (uint64_t)w << 40 ^ (uint64_t)h << 20;
    for (size_t i = 0; i < (size_t)w * h * 4; i += 3) { uint32_t v; std::memcpy(&v, rgba + i, 4); key = (key ^ (v >> 6)) * 1099511628211ull; }
    static std::mutex m, working;
    static auto* seen = new std::list<std::pair<uint64_t, DepthPtr>>;
    auto find = [&]() -> DepthPtr {
        std::lock_guard<std::mutex> l(m);
        for (auto& e : *seen) if (e.first == key) return e.second;
        return nullptr;
    };
    if (auto d = find()) return d;
    std::lock_guard<std::mutex> one(working); // another render may be estimating this very picture
    if (auto d = find()) return d;
    auto d = std::make_shared<DepthMap>(DepthEngine::get().estimate(rgba, w, h, cs, level));
    std::lock_guard<std::mutex> l(m);
    seen->push_front({key, d});
    if (seen->size() > 12) seen->pop_back();
    return d;
}

// alignDepth, remembering recent results: playback needs each frame five times for the temporal
// average, and a slider move needs the same five frames again.
DepthPtr alignedCached(const ScenePtr& sc, int frame, const DepthPtr& raw) {
    struct Item { std::weak_ptr<const Scene> sc; std::weak_ptr<const DepthMap> raw; DepthPtr map; };
    static std::mutex m;
    static auto* recent = new std::list<Item>;
    {
        std::lock_guard<std::mutex> l(m);
        recent->remove_if([](const Item& i) { return i.sc.expired() || i.raw.expired(); });
        for (auto it = recent->begin(); it != recent->end(); ++it)
            if (it->raw.lock() == raw && it->sc.lock() == sc) { recent->splice(recent->begin(), *recent, it); return it->map; }
    }
    auto d = std::make_shared<DepthMap>(alignDepth(*sc, frame, *raw));
    std::lock_guard<std::mutex> l(m);
    recent->push_front({sc, raw, d});
    if (recent->size() > 12) recent->pop_back();
    return d;
}

// The point cloud holds linear colours, decoded as the clip was understood when it was analysed. They are means
// of many pixels, so this is close but not what another analysis gives.
ScenePtr inSpace(const ScenePtr& sc, int space) {
    if (!sc || sc->space == space) return sc;
    static std::mutex m;
    static auto* made = new std::list<std::pair<std::weak_ptr<const Scene>, ScenePtr>>;
    std::lock_guard<std::mutex> l(m);
    made->remove_if([](const auto& e) { return e.first.expired(); });
    for (auto& e : *made) if (e.first.lock() == sc && e.second->space == space) return e.second;
    auto n = std::make_shared<Scene>(*sc);
    n->space = space;
    const int a = colorSpace(sc->space).curve, b = colorSpace(space).curve;
    for (auto& p : n->cloud) for (float* v : {&p.r, &p.g, &p.b, &p.peak}) *v = decodeValue(b, encodeValue(a, *v));
    made->push_front({sc, n});
    if (made->size() > 8) made->pop_back();
    return n;
}

// Live depth runs from 0 to 1 in every frame. An analysed scene has its own units, in which the lights
// and the camera path are given: the usual relation between the two, from a few stored frames.
std::array<float, 2> sceneUnits(const ScenePtr& sc, const std::string& id) {
    static std::mutex m;
    static auto* known = new std::list<std::pair<std::string, std::array<float, 2>>>;
    {
        std::lock_guard<std::mutex> l(m);
        for (auto& e : *known) if (e.first == id) return e.second;
    }
    std::vector<float> a, b;
    const int n = (int)sc->frames.size();
    for (int k = 0; k < 9; k++) {
        const int f = sc->first + (n - 1) * k / 8;
        const auto d = SceneCache::loadDepth(id, f);
        if (!d) continue;
        float na, nb;
        normaliseDepth(*d, na, nb);
        if (!(na > 0)) continue;
        a.push_back(sc->at(f).a / na);
        b.push_back(sc->at(f).b - a.back() * nb);
    }
    std::array<float, 2> r{1, 0};
    if (!a.empty()) {
        std::nth_element(a.begin(), a.begin() + a.size() / 2, a.end());
        std::nth_element(b.begin(), b.begin() + b.size() / 2, b.end());
        r = {a[a.size() / 2], b[b.size() / 2]};
        if (!(r[0] > 0.1f && r[0] < 10)) r = {1, 0};
    }
    std::lock_guard<std::mutex> l(m);
    known->push_front({id, r});
    if (known->size() > 32) known->pop_back();
    return r;
}

ShotFrame shotFor(OfxImageEffectHandle fx, const Settings& s, double time) {
    ShotFrame f;
    int frame = (int)std::lround(time);
    std::string id = readString(fx, "sceneId");
    ScenePtr sc = id.empty() ? nullptr : inSpace(SceneCache::loadScene(id), s.colorSpace);
    bool inScene = sc && sc->has(frame);
    if (s.space == kWorldSpace && sc && !sc->frames.empty()) {
        f.scene = sc;
        f.pose = smoothPose(*sc, frame, s.stabilize * 12);
        f.fov = sc->fov;
        f.range = sc->range;
    } else {
        f.fov = s.fov > 0 ? s.fov : 50;
        f.range = sc ? sc->range : s.depthRange > 0 ? s.depthRange : 12;
    }
    if (s.depthSource == kDepthOff || s.depthSource == kDepthExternal) return f;

    const ColorSpace& cs = colorSpace(s.colorSpace);
    int level = s.depthModelSize;
    auto steady = [fx, frame, luma = lumaWeights(cs), strength = s.deflicker, limit = s.deflickerThreshold](const float* p, int w, int h, const DepthPtr& raw) {
        return steadyDepth(fx, frame, p, w, h, luma, raw, strength, limit);
    };
    if (sc && !sc->frames.empty()) { const auto u = sceneUnits(sc, id); f.a = u[0]; f.b = u[1]; }
    if (s.depthSource == kDepthLive || id.empty()) {
        f.estimate = [&cs, level, steady](const float* p, int w, int h) { return steady(p, w, h, estimateCached(p, w, h, cs, level)); };
        f.hasAlign = true;
        return f;
    }
    DepthPtr d = SceneCache::loadDepth(id, frame);
    if (!d || !inScene) {               // outside the analysis: kept on disk as the network gave it, steadied every time
        f.estimate = [&cs, level, id, frame, steady, d](const float* p, int w, int h) {
            auto r = d;
            if (!r || r->w != w || r->h != h) {
                r = estimateCached(p, w, h, cs, level);
                if (SceneCache::saveDepth(id, frame, *r)) if (auto kept = SceneCache::loadDepth(id, frame)) r = kept; // the same as next time
            }
            return steady(p, w, h, r);
        };
        f.hasAlign = true;
        return f;
    }
    f.hasAlign = true;
    f.a = 1; f.b = 0;
    DepthPtr centre = alignedCached(sc, frame, d);
    f.depth = centre;                   // a = 1, b = 0
    if (s.deflicker <= 0) return f;

    // temporal average of the aligned maps, rejecting what moved
    struct Near { DepthPtr m; float w; };
    std::vector<Near> near;
    for (int k : {-2, -1, 1, 2}) {
        DepthPtr m = sc->has(frame + k) ? SceneCache::loadDepth(id, frame + k) : nullptr;
        if (m && m->w == d->w && m->h == d->h) near.push_back({alignedCached(sc, frame + k, m), (float)std::pow(s.deflicker, std::abs(k))});
    }
    auto out = std::make_shared<DepthMap>(*centre);
    float it = (float)(1 / std::max(s.deflickerThreshold, 1e-3));
    parallelRows(d->h, [&](int y0, int y1) {
        for (size_t i = (size_t)y0 * d->w; i < (size_t)y1 * d->w; i++) {
            float c = centre->v[i], sum = c, ws = 1;
            for (auto& n : near) {
                float v = n.m->v[i], e = (v - c) * it, w = n.w * std::max(0.0f, 1 - e * e);
                sum += w * v; ws += w;
            }
            out->v[i] = sum / ws;
        }
    });
    f.depth = out;
    return f;
}

// ---------------------------------------------------------------- actions

OfxStatus describe(OfxImageEffectHandle fx) {
    OfxPropertySetHandle p = nullptr;
    gFx->getPropertySet(fx, &p);
    setStr(p, kOfxPropLabel, "Sylvidia");
    setStr(p, kOfxPropShortLabel, "Sylvidia");
    setStr(p, kOfxPropLongLabel, "Sylvidia 3D Light Scattering");
    setStr(p, kOfxPropVersionLabel, SY_VERSION_LABEL);
    const int version[3] = {SY_VERSION_MAJOR, SY_VERSION_MINOR, SY_VERSION_PATCH};
    for (int i = 0; i < 3; i++) setInt(p, kOfxPropVersion, version[i], i);
    setStr(p, kOfxPropPluginDescription, "Sylvidia " SY_VERSION_LABEL ". Depth-aware haze, volumetric light and virtual lights, anchored in the scene.");
    setStr(p, kOfxImageEffectPluginPropGrouping, "Sylvidia");
    setStr(p, kOfxImageEffectPropSupportedContexts, kOfxImageEffectContextFilter, 0);
    setStr(p, kOfxImageEffectPropSupportedContexts, kOfxImageEffectContextGeneral, 1);
    setStr(p, kOfxImageEffectPropSupportedPixelDepths, kOfxBitDepthFloat, 0);
    setInt(p, kOfxImageEffectPropSupportsTiles, 0);
    setInt(p, kOfxImageEffectPropSupportsMultiResolution, 0);
    setInt(p, kOfxImageEffectPropTemporalClipAccess, 1);    // Analyze Scene reads the whole clip
    setInt(p, kOfxImageEffectPluginPropHostFrameThreading, 0);
    setStr(p, kOfxImageEffectPluginRenderThreadSafety, kOfxImageEffectRenderFullySafe);
    // The host picks one of these. Resolve: CUDA on NVIDIA, Metal on the Mac, OpenCL elsewhere.
#ifdef __APPLE__
    setStr(p, kOfxImageEffectPropMetalRenderSupported, "true");
#else
    setStr(p, kOfxImageEffectPropCudaRenderSupported, "true");
    setStr(p, kOfxImageEffectPropCudaStreamSupported, "true");
    setStr(p, kOfxImageEffectPropOpenCLRenderSupported, "true");
#endif
    return kOfxStatOK;
}

OfxStatus describeInContext(OfxImageEffectHandle fx) {
    for (const char* name : {kOfxImageEffectSimpleSourceClipName, kDepthClip, kOfxImageEffectOutputClipName}) {
        OfxPropertySetHandle p = nullptr;
        if (gFx->clipDefine(fx, name, &p) != kOfxStatOK) return kOfxStatErrMissingHostFeature;
        setStr(p, kOfxImageEffectPropSupportedComponents, kOfxImageComponentRGBA, 0);
        setInt(p, kOfxImageEffectPropSupportsTiles, 0);
        if (!std::strcmp(name, kOfxImageEffectSimpleSourceClipName)) setInt(p, kOfxImageEffectPropTemporalClipAccess, 1);
        if (name == kDepthClip) { setInt(p, kOfxImageClipPropOptional, 1); setStr(p, kOfxPropLabel, "External Depth"); }
    }
    Definer d{paramSet(fx), ""};
    Settings s;
    visitParams(d, s);
    for (const char* n : {"sceneId", "details"}) {
        auto p = d.define(kOfxParamTypeString, n, n, nullptr);
        setInt(p, kOfxParamPropSecret, 1);
        setInt(p, kOfxParamPropAnimates, 0);
        setInt(p, kOfxParamPropEvaluateOnChange, std::strcmp(n, "details") != 0);
        setStr(p, kOfxParamPropDefault, "");
    }
    return kOfxStatOK;
}

void showError(OfxImageEffectHandle fx, const std::string& s) {
    logLine(s);
    if (gMsg) gMsg->message(fx, kOfxMessageError, "", "%s", s.c_str());
}

// What the ingest kernel does, with a table instead of transfer functions
void decodeImage(const HostImage& im, int curve, float* out) {
    constexpr int N = 4096;
    std::vector<float> table(N + 2);
    for (int i = 0; i < N + 2; i++) table[i] = decodeValue(curve, (float)i / N);
    auto decode = [&](float v) {
        if (v >= 0 && v <= 1) { const float p = v * N; const int i = (int)p; return table[i] + (table[i + 1] - table[i]) * (p - i); }
        return std::isnan(v) ? 0.0f : std::clamp(decodeValue(curve, v), -1e6f, 1e6f);
    };
    const int W = im.width();
    parallelRows(im.height(), [&](int a, int b) {
        for (int y = a; y < b; y++) for (int x = 0; x < W; x++) {
            const float* s = (const float*)im.data + (size_t)y * im.stride + (size_t)x * im.comps;
            float* o = out + ((size_t)y * W + x) * 4;
            for (int c = 0; c < 3; c++) o[c] = decode(s[c]);
            o[3] = 1;
        }
    });
}

struct Declined : std::runtime_error { using runtime_error::runtime_error; };
struct Report { std::string state, device, details; };
Report analyze(OfxImageEffectHandle fx, double time) {
    Settings s = readSettings(fx, time);
    const ColorSpace& cs = colorSpace(s.colorSpace);
    auto cp = clipProps(fx, kOfxImageEffectSimpleSourceClipName);
    if (!cp) throw std::runtime_error("no source clip");
    double par = getDbl(cp, kOfxImagePropPixelAspectRatio, 1);
    if (!(par > 0)) par = 1;
    const Range range = framesToAnalyze(fx, time, true), used = framesToAnalyze(fx, time, false, 0);
    logLine(used.cutKnown ? "used in the timeline: " + std::to_string(used.cutFirst) + "-" + std::to_string(used.cutLast) + " according to " + used.how : "used in the timeline: unknown");
    int first = range.first, last = range.last;
    if (last < first) throw std::runtime_error("the frame range is empty");
    if (last - first > 100000) throw std::runtime_error("the host reports no usable clip length, set a custom range");
    if (readInt(fx, "analyzeRange", time, 0) == 0 && !range.cutKnown && range.count() > 300 && gMsg) {
        std::string ask = "Resolve does not tell which part of this clip the timeline uses. Analyze the whole clip, " + std::to_string(range.count()) + " frames?\n\nTo analyze less, answer No, set Frames to Custom Range and enter the first and last frame.";
        if (range.shown.hi >= range.shown.lo) ask += " Shown in the viewer so far: " + std::to_string((int)range.shown.lo) + " to " + std::to_string((int)range.shown.hi) + ".";
        if (gMsg->message(fx, kOfxMessageQuestion, "", "%s", ask.c_str()) == kOfxStatReplyNo) throw Declined(ask);
    }
    if (!DepthEngine::get().available()) throw std::runtime_error(DepthEngine::get().error());

    const std::string id = SceneCache::newId();
    struct Progress {
        OfxImageEffectHandle fx;
        bool on;
        Progress(OfxImageEffectHandle f, const std::string& label) : fx(f) { on = gProgress && gProgress->progressStart(fx, label.c_str()) == kOfxStatOK; }
        bool step(double v) { return !on || gProgress->progressUpdate(fx, v) != kOfxStatReplyNo; }
        ~Progress() { if (on) gProgress->progressEnd(fx); }
    } progress(fx, "Sylvidia: analyzing frames " + range.text());
    logLine("analyzing frames " + range.text() + ": " + range.how);

    int count = last - first + 1;
    std::vector<float> before;
    int repeats = 0;
    double aspect = 1;
    using Clock = std::chrono::steady_clock;
    const auto began = Clock::now();
    auto since = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
    const double loadedBefore = DepthEngine::get().loading();
    double tHost = 0, tPrepare = 0, tWork = 0, tDepth = 0, tTrack = 0; // seconds, for the log
    try {
        // This thread gets the frames from the host. Another one measures motion, runs the network
        // where it is needed and tracks the camera, a few frames behind.
        struct Job { std::vector<float> gray, net, color; };
        struct Size { int nw, nh, tw, th, gw, gh; } z{};
        std::unique_ptr<SceneBuilder> builder;
        std::unique_ptr<DepthFill> fill;
        std::mutex m;
        std::condition_variable changed;
        std::deque<Job> jobs;
        std::deque<std::vector<float>> colors;      // of frames whose depth is still open
        bool ended = false;
        std::exception_ptr failed;
        struct Worker { // stops and joins, also when something below throws
            std::thread t; std::mutex& m; std::condition_variable& c; bool stop = false;
            void finish() { if (t.joinable()) t.join(); }
            ~Worker() { { std::lock_guard<std::mutex> l(m); stop = true; } c.notify_all(); finish(); }
        } worker{{}, m, changed};
        auto work = [&] {
            try {
                for (;;) {
                    Job j;
                    {
                        std::unique_lock<std::mutex> l(m);
                        changed.wait(l, [&] { return worker.stop || ended || !jobs.empty(); });
                        if (worker.stop) return;
                        if (jobs.empty()) break;
                        j = std::move(jobs.front());
                        jobs.pop_front();
                    }
                    changed.notify_all();
                    auto t = Clock::now();
                    colors.push_back(std::move(j.color));
                    fill->add(std::move(j.gray), std::move(j.net));
                    tWork += since(t);
                }
                fill->finish();
            } catch (...) {
                std::lock_guard<std::mutex> l(m);
                failed = std::current_exception();
            }
            changed.notify_all();
        };
        for (int f = first; f <= last; f++) {
            if (gFx->abort && gFx->abort(fx)) throw std::runtime_error("cancelled");
            if (!progress.step(0.95 * (f - first) / count)) throw std::runtime_error("cancelled");
            Image src;
            auto t = Clock::now();
            if (!src.fetch(fx, kOfxImageEffectSimpleSourceClipName, f)) {
                // Handles are welcome but not needed, should the host keep them back
                if (f < range.cutFirst && !builder) { first = f + 1; count = last - first + 1; continue; }
                if (f > range.cutLast && builder) { last = f - 1; count = last - first + 1; break; }
                throw std::runtime_error("the host did not deliver frame " + std::to_string(f));
            }
            tHost += since(t);
            t = Clock::now();
            const HostImage& im = src.img;
            const int W = im.width(), H = im.height();
            if (!builder) {
                aspect = (double)W / H * par;
                DepthEngine::inputSize(s.depthModelSize, aspect, z.nw, z.nh);
                z.tw = 512; z.th = std::clamp((int)std::lround(512 / aspect), 96, 768);
                z.gw = 160; z.gh = std::clamp((int)std::lround(160 / aspect), 32, 240);
                builder.reset(new SceneBuilder(first, count, aspect));
                fill.reset(new DepthFill(z.tw, z.th,
                    [&](const std::vector<float>& net) {
                        auto t = Clock::now();
                        DepthMap d = DepthEngine::get().estimate(net.data(), z.nw, z.nh, cs, s.depthModelSize);
                        tDepth += since(t);
                        return d;
                    },
                    [&](int i, const std::vector<float>& gray, const DepthMap& d) {
                        if (!SceneCache::saveDepth(id, first + i, d)) throw std::runtime_error("cannot write to " + SceneCache::root());
                        auto t = Clock::now();
                        builder->addFrame(gray, z.tw, z.th, d, colors.front(), z.gw, z.gh);
                        colors.pop_front();
                        tTrack += since(t);
                    }));
                worker.t = std::thread(work);
            }
            auto cpu = makeCpuBackend();
            auto lin = cpu->alloc((size_t)W * H * 4);
            float* full = (float*)lin->native;
            decodeImage(im, cs.curve, full);
            auto fit = [&](int w, int h) {
                std::vector<float> o((size_t)w * h * 4);
                SyPass r{};
                r.w = w; r.h = h; r.aw = W; r.ah = H;
                cpu->run(Kernel::resample, r, {lin}, cpu->wrap(o.data()));
                return o;
            };
            Job j;
            j.net = fit(z.nw, z.nh);
            const auto g = fit(z.tw, z.th);
            const auto l = lumaWeights(cs);
            j.gray.resize((size_t)z.tw * z.th);
            for (size_t i = 0; i < j.gray.size(); i++)
                j.gray[i] = std::log2(1 + 20 * std::max(0.0f, l[0] * g[i * 4] + l[1] * g[i * 4 + 1] + l[2] * g[i * 4 + 2])) / 6;
            repeats += j.gray == before;
            before = j.gray;
            if (builder->wantsColor(f - first)) {
                j.color = fit(z.gw, z.gh);
                const int gw = z.gw, gh = z.gh;
                parallelRows(gh, [&](int a, int b) {
                    for (int y = a; y < b; y++) for (int x = 0; x < gw; x++) {
                        float peak = 0;
                        for (int v = (int)((int64_t)y * H / gh); v < std::max((int)((int64_t)(y + 1) * H / gh), (int)((int64_t)y * H / gh) + 1); v++)
                            for (int u = (int)((int64_t)x * W / gw); u < std::max((int)((int64_t)(x + 1) * W / gw), (int)((int64_t)x * W / gw) + 1); u++) {
                                const float* c = full + ((size_t)v * W + u) * 4;
                                peak = std::max({peak, l[0] * c[0] + l[1] * c[1] + l[2] * c[2], 0.5f * std::max({c[0], c[1], c[2]})});
                            }
                        j.color[((size_t)y * gw + x) * 4 + 3] = peak;
                    }
                });
            }
            tPrepare += since(t);
            std::unique_lock<std::mutex> lock(m);
            changed.wait(lock, [&] { return failed || jobs.size() < 3; });
            if (failed) std::rethrow_exception(failed);
            jobs.push_back(std::move(j));
            lock.unlock();
            changed.notify_all();
        }
        { std::lock_guard<std::mutex> l(m); ended = true; }
        changed.notify_all();
        worker.finish();
        if (failed) std::rethrow_exception(failed);
        progress.step(0.96);
        Motion kind = (Motion)std::clamp(readInt(fx, "motion", time, 0), 0, 2);
        const double tFrames = since(began);
        Scene sc = builder->solve(kind, s.fov, s.depthRange);
        sc.space = (int)(&cs - kColorSpaces);
        char times[256];
        std::snprintf(times, sizeof times, "analysis of %d frames: %.1f s (host %.1f, prepare %.1f, depth %.1f for %d frames with %.1f to load the network, motion %.1f, tracking %.1f), camera %.1f s", count, tFrames, tHost, tPrepare, tDepth,
                      fill->estimated(), DepthEngine::get().loading() - loadedBefore, tWork - tDepth - tTrack, tTrack, since(began) - tFrames);
        logLine(times);
        double slide = 0, turn = 0; // the largest distance from the first pose
        for (auto& p : sc.frames) {
            const auto &q = p.pose, &o = sc.frames[0].pose;
            double d2 = 0, tr = 0;
            for (int i = 0; i < 3; i++) d2 += (q.t[i] - o.t[i]) * (q.t[i] - o.t[i]);
            for (int i = 0; i < 9; i++) tr += q.R[i] * o.R[i];
            slide = std::max(slide, std::sqrt(d2));
            turn = std::max(turn, std::acos(std::clamp((tr - 1) / 2, -1.0, 1.0)) * 57.29578);
        }
        std::snprintf(times, sizeof times, "camera path: up to %.4f away and %.2f degrees turned", slide, turn);
        logLine(times);
        if (!SceneCache::saveScene(id, sc)) throw std::runtime_error("cannot write to " + SceneCache::root());
        writeString(fx, "sceneId", id);
        const std::string device = DepthEngine::get().provider(), why = DepthEngine::get().error(), slow = DepthEngine::get().slowReason();
        logLine("depth network on " + device + (why.empty() ? "" : " (" + why + ")"));
        char msg[900];
        std::snprintf(msg, sizeof msg, "Frames %d-%d (%d frames: %s)\nTime: %.0f s (reading frames %.0f s, depth network %.0f s for %d frames, motion %.0f s, camera path %.0f s)\nDepth network runs on: %s%s%.300s\nLens: %.0f degrees, track error %.2f%%\nPoint cloud: %zuk points",
                      first, last, count, range.how.c_str(), since(began), tHost + tPrepare, tDepth, fill->estimated(), std::max(0.0, tWork - tDepth), since(began) - tFrames, device.c_str(), slow.empty() ? "" : ", which is slow: ", slow.c_str(), sc.fov, sc.error, sc.cloud.size() / 1000);
        Report rep{"", slow.empty() ? device : device + " (slow)", msg};
        std::snprintf(msg, sizeof msg, "Done in %.0f s", since(began));
        rep.state = msg;
        if (count > 1 && repeats == count - 1) { // a still, or a host that ignores the requested time
            logLine("analysis: the host delivered the same picture for every frame");
            rep.state = "Done, but all same";
            rep.details += "\nEvery frame was the same picture, so camera motion is unknown";
        } else if (range.how.rfind("whole clip,", 0) == 0) rep.details += "\nResolve did not say which part of the clip the timeline uses. Choose Custom Range to analyze less.";
        return rep;
    } catch (...) {
        SceneCache::remove(id);
        throw;
    }
}

OfxStatus instanceChanged(OfxImageEffectHandle fx, OfxPropertySetHandle in) {
    if (getStr(in, kOfxPropType) == kOfxTypeClip) { refreshUi(fx, getDbl(in, kOfxPropTime)); return kOfxStatOK; }
    if (getStr(in, kOfxPropType) != kOfxTypeParameter) return kOfxStatReplyDefault;
    std::string name = getStr(in, kOfxPropName);
    double time = getDbl(in, kOfxPropTime);
    if (name == "analyze") {
        try {
            const Report done = analyze(fx, time);
            writeString(fx, "details", done.details);
            writeString(fx, "device", done.device);
            writeString(fx, "state", done.state);
            refreshUi(fx, time);
        } catch (Declined& e) {
            writeString(fx, "state", "Set Custom Range");
            writeString(fx, "details", e.what());
        } catch (std::exception& e) {
            writeString(fx, "state", std::strcmp(e.what(), "cancelled") ? "Stopped: see details" : "Cancelled");
            writeString(fx, "details", std::string("Analysis stopped: ") + e.what());
            if (std::strcmp(e.what(), "cancelled")) showError(fx, std::string("Analysis stopped: ") + e.what());
        }
        return kOfxStatOK;
    }
    if (name == "clear") {
        SceneCache::remove(readString(fx, "sceneId"));
        writeString(fx, "sceneId", "");
        writeString(fx, "state", "Not analyzed");
        for (const char* n : {"analyzed", "device", "details"}) writeString(fx, n, "");
        return kOfxStatOK;
    }
    if (name == "showDetails") {
        refreshUi(fx, time);            // playing the clip may have told more about the cut
        std::string d = readString(fx, "details"), log = "Log file: " + logPath();
        if (readString(fx, "state") == "Cut changed: analyze") d = "The timeline now uses frames that were not analyzed: " + readString(fx, "planned") + ". Press Analyze Scene again.\n" + d;
        log = "Will analyze: " + framesToAnalyze(fx, time).text() + "\n" + log;
        std::string on;
        { std::lock_guard<std::mutex> l(gRenderedLock); on = renderedOn(); }
        if (d.empty()) d = "This clip has not been analyzed.";
        else if (readInt(fx, "depthSource", time, 0) == kDepthLive) d += "\nDepth Source is Live: only the camera path and the lights of the analysis are used. Choose Stable for its depth";
        if (!on.empty()) d += "\nThe effect renders on: " + on;
        // Resolve shows everything in one paragraph, so the lines need a mark of their own
        std::string text;
        for (char c : d + "\n" + log) text += c == '\n' ? std::string("\n\xE2\x80\xA2 ") : std::string(1, c);
        if (gMsg) gMsg->message(fx, kOfxMessageMessage, "", "%s", text.c_str());
        return kOfxStatOK;
    }
    if (name == "unload") { DepthEngine::get().unload(); return kOfxStatOK; }
    static const char* const drive[] = {"space", "depthSource", "motivation", "shaftMode", "boundsOn", "analyzeRange", "handles", "rangeStart", "rangeEnd", "airMode", "rayMode", "virtualMode"};
    if (std::find(std::begin(drive), std::end(drive), name) != std::end(drive)) refreshUi(fx, time);
    return kOfxStatOK;
}

OfxStatus isIdentity(OfxImageEffectHandle fx, OfxPropertySetHandle in, OfxPropertySetHandle out) {
    double time = getDbl(in, kOfxPropTime);
    Settings s = readSettings(fx, time);
    if (s.view != kViewFinal || s.insetView >= 0 || s.mix > 0 || s.depthToAlpha || s.markSources) return kOfxStatReplyDefault;
    setStr(out, kOfxPropName, kOfxImageEffectSimpleSourceClipName);
    setDbl(out, kOfxPropTime, time);
    return kOfxStatOK;
}

OfxStatus clipPreferences(OfxImageEffectHandle fx, OfxPropertySetHandle out) {
    Settings s = readSettings(fx, 0);
    setInt(out, kOfxImageEffectFrameVarying, s.texStrength > 0 || s.dust > 0 || (s.breakup > 0 && s.breakupSpeed > 0));
    return kOfxStatOK;
}

OfxStatus renderAction(OfxImageEffectHandle fx, OfxPropertySetHandle in) {
    double time = getDbl(in, kOfxPropTime);
    { std::lock_guard<std::mutex> l(gRenderedLock); Rendered& q = rendered()[fx]; q.lo = std::min(q.lo, time); q.hi = std::max(q.hi, time); q.last = time; }
    int win[4];
    for (int i = 0; i < 4; i++) win[i] = getInt(in, kOfxImageEffectPropRenderWindow, 0, i);
    Settings s = readSettings(fx, time);
    Image src, dst, ext;
    if (!src.fetch(fx, kOfxImageEffectSimpleSourceClipName, time) || !dst.fetch(fx, kOfxImageEffectOutputClipName, time)) return kOfxStatFailed;
    bool useExt = s.depthSource == kDepthExternal && connected(fx, kDepthClip) && ext.fetch(fx, kDepthClip, time);
    auto cp = clipProps(fx, kOfxImageEffectSimpleSourceClipName);
    double fps = cp ? getDbl(cp, kOfxImageEffectPropFrameRate, 24) : 24, par = getDbl(src.h, kOfxImagePropPixelAspectRatio, 1);
    s.seconds = time / (fps > 0 ? fps : 24);
    if (!(par > 0)) par = 1;

    ShotFrame shot = shotFor(fx, s, time);
    if (shot.estimate && !DepthEngine::get().available()) {
        static std::once_flag once;
        std::call_once(once, [&] { logLine("no depth estimation: " + DepthEngine::get().error()); });
        shot.estimate = nullptr;
    }

    std::unique_ptr<Backend> gpu;
    try {
        if (getInt(in, kOfxImageEffectPropCudaEnabled)) gpu = makeCudaBackend(getPtr(in, kOfxImageEffectPropCudaStream));
        else if (getInt(in, kOfxImageEffectPropMetalEnabled)) gpu = makeMetalBackend(getPtr(in, kOfxImageEffectPropMetalCommandQueue));
        else if (getInt(in, kOfxImageEffectPropOpenCLEnabled)) gpu = makeOpenCLBackend(getPtr(in, kOfxImageEffectPropOpenCLCommandQueue));
    } catch (std::exception& e) {
        // The pictures are in GPU memory that cannot be reached, so only the host can switch to the CPU.
        logLine(std::string("cannot use the GPU: ") + e.what());
        return kOfxStatGPURenderFailed;
    }
    auto note = [&](const std::string& n) { std::lock_guard<std::mutex> l(gRenderedLock); if (n != renderedOn()) { renderedOn() = n; logLine("rendering with " + n); } };
    if (gpu) {
        try {
            render(*gpu, s, shot, src.img, useExt ? &ext.img : nullptr, dst.img, win[0], win[1], win[2], win[3], par);
            note(gpu->name());
            return kOfxStatOK;
        } catch (std::exception& e) {
            logLine(std::string(gpu->name()) + " render failed, using the CPU for this frame: " + e.what());
        }
        // The pictures live on the GPU: bring them over, render, send the result back.
        try {
            std::vector<float> a((size_t)src.img.stride * src.img.height()), b((size_t)dst.img.stride * dst.img.height()), c;
            gpu->download(gpu->wrap(src.img.data), a.data(), a.size());
            gpu->download(gpu->wrap(dst.img.data), b.data(), b.size());
            HostImage si = src.img, di = dst.img, ei = ext.img;
            si.data = a.data(); di.data = b.data();
            if (useExt) { c.resize((size_t)ei.stride * ei.height()); gpu->download(gpu->wrap(ei.data), c.data(), c.size()); ei.data = c.data(); }
            auto cpu = makeCpuBackend();
            render(*cpu, s, shot, si, useExt ? &ei : nullptr, di, win[0], win[1], win[2], win[3], par);
            gpu->upload(gpu->wrap(dst.img.data), b.data(), b.size());
            gpu->finish();
            return kOfxStatOK;
        } catch (std::exception& e) {
            logLine(std::string("CPU fallback failed: ") + e.what());
            return kOfxStatGPURenderFailed;
        }
    }
    auto cpu = makeCpuBackend();
    render(*cpu, s, shot, src.img, useExt ? &ext.img : nullptr, dst.img, win[0], win[1], win[2], win[3], par);
    note("CPU");
    return kOfxStatOK;
}

OfxStatus mainEntry(const char* action, const void* handle, OfxPropertySetHandle in, OfxPropertySetHandle out) {
    auto fx = (OfxImageEffectHandle)handle;
    try {
        if (!std::strcmp(action, kOfxActionLoad)) {
            if (!gHost) return kOfxStatErrMissingHostFeature;
            backendLog = logLine;
            logLine("version " SY_VERSION_LABEL);
            gFx = (const OfxImageEffectSuiteV1*)gHost->fetchSuite(gHost->host, kOfxImageEffectSuite, 1);
            gProp = (const OfxPropertySuiteV1*)gHost->fetchSuite(gHost->host, kOfxPropertySuite, 1);
            gParam = (const OfxParameterSuiteV1*)gHost->fetchSuite(gHost->host, kOfxParameterSuite, 1);
            gMsg = (const OfxMessageSuiteV1*)gHost->fetchSuite(gHost->host, kOfxMessageSuite, 1);
            gProgress = (const OfxProgressSuiteV1*)gHost->fetchSuite(gHost->host, kOfxProgressSuite, 1);
            gTimeLine = (const OfxTimeLineSuiteV1*)gHost->fetchSuite(gHost->host, kOfxTimeLineSuite, 1);
            return gFx && gProp && gParam ? kOfxStatOK : kOfxStatErrMissingHostFeature;
        }
        if (!std::strcmp(action, kOfxActionUnload)) { DepthEngine::get().unload(); stopWorkers(); return kOfxStatOK; }
        if (!std::strcmp(action, kOfxActionDescribe)) return describe(fx);
        if (!std::strcmp(action, kOfxActionDestroyInstance)) {
            forgetSteadyDepth(fx);
            std::lock_guard<std::mutex> l(gRenderedLock);
            rendered().erase(fx);
            return kOfxStatOK;
        }
        if (!std::strcmp(action, kOfxImageEffectActionDescribeInContext)) return describeInContext(fx);
        if (!std::strcmp(action, kOfxActionCreateInstance) || !std::strcmp(action, kOfxActionBeginInstanceEdit)) { refreshUi(fx, 0); return kOfxStatOK; }
        if (!std::strcmp(action, kOfxActionInstanceChanged)) return instanceChanged(fx, in);
        if (!std::strcmp(action, kOfxImageEffectActionIsIdentity)) return isIdentity(fx, in, out);
        if (!std::strcmp(action, kOfxImageEffectActionGetClipPreferences)) return clipPreferences(fx, out);
        if (!std::strcmp(action, kOfxImageEffectActionRender)) return renderAction(fx, in);
    } catch (std::bad_alloc&) {
        logLine("out of memory");
        return kOfxStatErrMemory;
    } catch (std::exception& e) {
        logLine(std::string(action) + ": " + e.what());
        return kOfxStatFailed;
    }
    return kOfxStatReplyDefault;
}

OfxPlugin gPlugin = {kOfxImageEffectPluginApi, 1, "com.songsongfilm.Sylvidia", SY_VERSION_MAJOR, SY_VERSION_MINOR,
                     [](OfxHost* h) { gHost = h; }, mainEntry};
} // namespace

SY_EXPORT int OfxGetNumberOfPlugins(void) { return 1; }
SY_EXPORT OfxPlugin* OfxGetPlugin(int n) { return n == 0 ? &gPlugin : nullptr; }
SY_EXPORT OfxStatus OfxSetHost(const OfxHost* h) { gHost = const_cast<OfxHost*>(h); return kOfxStatOK; }
