// A small OpenFX host: loads the plug-in, runs its buttons and renders frames
// through CPU, CUDA, OpenCL or Metal memory the way Resolve does.
//
//   ofxhost Sylvidia.ofx --selftest
//   ofxhost Sylvidia.ofx --gpu opencl --frame 10 --press analyze --set view=1 --out depth.ppm
//   ofxhost Sylvidia.ofx --image photo.ppm ...
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "core/Color.h"
#include "gpu/Backend.h"
#include "gpu/DynLib.h"
#include "kernels/SyShared.h"
#include "ofxGPURender.h"
#include "ofxImageEffect.h"
#include "ofxMessage.h"
#include "ofxProgress.h"
#include "ofxTimeLine.h"
#include "synth.h"
namespace k {
#include "kernels/SyKernels.h"
}

// ---------------------------------------------------------------- GPU memory for the host side
struct Gpu {
    virtual ~Gpu() = default;
    virtual void* make(const std::vector<float>& v) = 0;
    virtual void read(void* h, std::vector<float>& v) = 0;
    virtual void drop(void* h) = 0;
    void* queue = nullptr;
};
#ifdef __APPLE__
Gpu* makeMetalGpu();
#else
struct ClGpu : Gpu {
    void* lib; void* ctx = nullptr;
    template <class F> F fn(const char* n) { return reinterpret_cast<F>(sy::libSym(lib, n)); }
    ClGpu() {
#ifdef _WIN32
        lib = sy::libOpen("OpenCL.dll");
#else
        lib = sy::libOpen("libOpenCL.so.1");
#endif
        if (!lib) return;
        void *plat = nullptr, *dev = nullptr; unsigned n = 0; int e = 0;
        fn<int (*)(unsigned, void**, unsigned*)>("clGetPlatformIDs")(1, &plat, &n);
        if (!n) return;
        if (fn<int (*)(void*, unsigned long long, unsigned, void**, unsigned*)>("clGetDeviceIDs")(plat, 0xFFFFFFFF, 1, &dev, &n)) return;
        ctx = fn<void* (*)(const intptr_t*, unsigned, void**, void*, void*, int*)>("clCreateContext")(nullptr, 1, &dev, nullptr, nullptr, &e);
        queue = fn<void* (*)(void*, void*, unsigned long long, int*)>("clCreateCommandQueue")(ctx, dev, 0, &e);
    }
    void* make(const std::vector<float>& v) override { int e; return fn<void* (*)(void*, unsigned long long, size_t, void*, int*)>("clCreateBuffer")(ctx, 1 | 32, v.size() * 4, (void*)v.data(), &e); }
    void read(void* h, std::vector<float>& v) override { fn<int (*)(void*, void*, unsigned, size_t, size_t, void*, unsigned, void*, void*)>("clEnqueueReadBuffer")(queue, h, 1, 0, v.size() * 4, v.data(), 0, nullptr, nullptr); }
    void drop(void* h) override { fn<int (*)(void*)>("clReleaseMemObject")(h); }
};
// Works with the real driver and with tests/mock_cuda.cpp
struct CudaGpu : Gpu {
    void* lib; bool ok = false;
    template <class F> F fn(const char* n) { return reinterpret_cast<F>(sy::libSym(lib, n)); }
    CudaGpu() {
#ifdef _WIN32
        lib = sy::libOpen("nvcuda.dll");
#else
        lib = sy::libOpen("libcuda.so.1");
#endif
        if (!lib) return;
        int dev = 0; void* ctx = nullptr;
        if (fn<int (*)(unsigned)>("cuInit")(0) || fn<int (*)(int*, int)>("cuDeviceGet")(&dev, 0) || fn<int (*)(void**, unsigned, int)>("cuCtxCreate_v2")(&ctx, 0, dev)) return;
        ok = !fn<int (*)(void**, unsigned)>("cuStreamCreate")(&queue, 0);
    }
    void* make(const std::vector<float>& v) override {
        unsigned long long p = 0;
        fn<int (*)(unsigned long long*, size_t)>("cuMemAlloc_v2")(&p, v.size() * 4);
        fn<int (*)(unsigned long long, const void*, size_t)>("cuMemcpyHtoD_v2")(p, v.data(), v.size() * 4);
        return (void*)(uintptr_t)p;
    }
    void read(void* h, std::vector<float>& v) override {
        fn<int (*)(void*)>("cuStreamSynchronize")(queue);
        fn<int (*)(void*, unsigned long long, size_t)>("cuMemcpyDtoH_v2")(v.data(), (unsigned long long)(uintptr_t)h, v.size() * 4);
    }
    void drop(void* h) override { fn<int (*)(unsigned long long)>("cuMemFree_v2")((unsigned long long)(uintptr_t)h); }
};
#endif

// ---------------------------------------------------------------- property sets
struct Props {
    struct Val { std::string s; double d = 0; void* p = nullptr; };
    std::map<std::string, std::vector<Val>> m;
    Val& at(const std::string& n, int i) { auto& v = m[n]; if ((int)v.size() <= i) v.resize(i + 1); return v[i]; }
    Val* find(const char* n, int i) { auto it = m.find(n); return it != m.end() && i < (int)it->second.size() ? &it->second[i] : nullptr; }
};
static Props* P(OfxPropertySetHandle h) { return (Props*)h; }
static OfxStatus setP(OfxPropertySetHandle h, const char* n, int i, void* v) { P(h)->at(n, i).p = v; return kOfxStatOK; }
static OfxStatus setS(OfxPropertySetHandle h, const char* n, int i, const char* v) { P(h)->at(n, i).s = v; return kOfxStatOK; }
static OfxStatus setD(OfxPropertySetHandle h, const char* n, int i, double v) { P(h)->at(n, i).d = v; return kOfxStatOK; }
static OfxStatus setI(OfxPropertySetHandle h, const char* n, int i, int v) { P(h)->at(n, i).d = v; return kOfxStatOK; }
static OfxStatus getP(OfxPropertySetHandle h, const char* n, int i, void** v) { auto* x = P(h)->find(n, i); if (!x) return kOfxStatErrUnknown; *v = x->p; return kOfxStatOK; }
static OfxStatus getS(OfxPropertySetHandle h, const char* n, int i, char** v) { auto* x = P(h)->find(n, i); if (!x) return kOfxStatErrUnknown; *v = &x->s[0]; return kOfxStatOK; }
static OfxStatus getD(OfxPropertySetHandle h, const char* n, int i, double* v) { auto* x = P(h)->find(n, i); if (!x) return kOfxStatErrUnknown; *v = x->d; return kOfxStatOK; }
static OfxStatus getI(OfxPropertySetHandle h, const char* n, int i, int* v) { auto* x = P(h)->find(n, i); if (!x) return kOfxStatErrUnknown; *v = (int)x->d; return kOfxStatOK; }
template <class T, OfxStatus (*F)(OfxPropertySetHandle, const char*, int, T)> OfxStatus setN(OfxPropertySetHandle h, const char* n, int c, const T* v) { for (int i = 0; i < c; i++) F(h, n, i, v[i]); return kOfxStatOK; }
template <class T, OfxStatus (*F)(OfxPropertySetHandle, const char*, int, T*)> OfxStatus getN(OfxPropertySetHandle h, const char* n, int c, T* v) { for (int i = 0; i < c; i++) if (F(h, n, i, v + i)) return kOfxStatErrUnknown; return kOfxStatOK; }
static OfxStatus reset(OfxPropertySetHandle, const char*) { return kOfxStatOK; }
static OfxStatus dims(OfxPropertySetHandle h, const char* n, int* c) { *c = (int)P(h)->m[n].size(); return kOfxStatOK; }
static OfxStatus setSN(OfxPropertySetHandle h, const char* n, int c, const char* const* v) { for (int i = 0; i < c; i++) setS(h, n, i, v[i]); return kOfxStatOK; }
static OfxPropertySuiteV1 propSuite = {setP, setS, setD, setI, setN<void*, setP>, setSN, setN<double, setD>, setN<int, setI>,
                                       getP, getS, getD, getI, getN<void*, getP>, getN<char*, getS>, getN<double, getD>, getN<int, getI>, reset, dims};

// ---------------------------------------------------------------- the effect
struct Param { std::string type; Props props; double v[3] = {0, 0, 0}; std::string s; };
struct Clip { std::string name; Props props; };
struct Effect {
    Props props;
    std::map<std::string, Param> params;
    std::vector<std::string> order;
    std::map<std::string, Clip> clips;
};
static bool temporalAccess(const Clip& c);
static struct State {
    int W = 960, H = 540, frames = 24, first = 0;
    std::string gpuName = "cpu";
    Gpu* gpu = nullptr;
    bool inRender = false, external = false, move = true;
    double now = 0;                     // time of the running action
    bool clipped = false;               // photos stay within 0..1, as in Rec.709 footage
    bool frozen = false;                // a host that delivers one frame whatever was asked for
    std::vector<float> photo;           // linear, optional
    std::string clip;                   // folder of 0000.ppm, 0001.ppm, ...
    std::map<int, std::vector<float>> cache;
    std::vector<float> out;             // encoded, tight
    int curve = SY_CURVE_G24;
    struct { double a = 1, b = 0; } line;   // what the timeline suite tells, nothing if b < a
    double duration = -1;               // of the effect, if the host tells
    int keepFrom = -1000000, keepTo = 1000000; // frames the host is willing to deliver
    int fetched = 0, released = 0, progress = 0;
    std::string lastMessage;
    bool answerNo = false;
} S;

static bool readPpm(const std::string& path);
static std::string clipFrame(int f) { char n[32]; std::snprintf(n, sizeof n, "/%04d.ppm", f); return S.clip + n; }
static const std::vector<float>& source(int f) {
    auto it = S.cache.find(f);
    if (it != S.cache.end()) return it->second;
    if (!S.clip.empty() && !readPpm(clipFrame(f))) { std::printf("cannot read frame %d\n", f); std::exit(1); }
    std::vector<float> c, z;
    if (!S.photo.empty()) c = S.photo;
    else synth::render(synth::camera(f, S.move), S.W, S.H, c, z);
    for (size_t i = 0; i < c.size(); i++) if (i % 4 != 3) c[i] = k::sy_encode(S.curve, c[i]);
    if (S.cache.size() > 64) S.cache.clear();
    return S.cache[f] = c;
}
struct Img { Props p; std::vector<float> pad; void* native = nullptr; bool output = false; };
const int PAD = 32; // extra floats per row, to catch code that ignores the row stride

static OfxStatus clipGetImage(OfxImageClipHandle h, OfxTime t, const OfxRectD*, OfxPropertySetHandle* out) {
    Clip* c = (Clip*)h;
    if (t != S.now && !temporalAccess(*c)) { std::printf("refused frame %g at time %g: no temporal clip access declared\n", t, S.now); return kOfxStatFailed; }
    if (t < S.keepFrom || t > S.keepTo) return kOfxStatFailed;
    if (S.frozen) t = S.now;
    auto* im = new Img;
    im->output = c->name == "Output";
    int stride = S.W * 4 + PAD;
    im->pad.assign((size_t)stride * S.H, -7.0f);
    if (c->name == "Source") { auto& s = source((int)t); for (int y = 0; y < S.H; y++) std::memcpy(&im->pad[(size_t)y * stride], &s[(size_t)y * S.W * 4], S.W * 16); }
    else if (!im->output) { // external depth: exact inverse depth
        std::vector<float> rgb, z;
        synth::render(synth::camera(t, S.move), S.W, S.H, rgb, z);
        for (int y = 0; y < S.H; y++) for (int x = 0; x < S.W; x++) for (int q = 0; q < 4; q++) im->pad[(size_t)y * stride + x * 4 + q] = (1 / z[(size_t)y * S.W + x] - 1 / 9.5f) / (1 / 2.5f - 1 / 9.5f);
    }
    bool gpu = S.inRender && S.gpu;
    im->native = gpu ? S.gpu->make(im->pad) : im->pad.data();
    auto p = (OfxPropertySetHandle)&im->p;
    setP(p, kOfxImagePropData, 0, im->native);
    const int b[4] = {0, 0, S.W, S.H};
    for (int i = 0; i < 4; i++) { setI(p, kOfxImagePropBounds, i, b[i]); setI(p, kOfxImagePropRegionOfDefinition, i, b[i]); }
    setI(p, kOfxImagePropRowBytes, 0, stride * 4);
    setS(p, kOfxImageEffectPropPixelDepth, 0, kOfxBitDepthFloat);
    setS(p, kOfxImageEffectPropComponents, 0, kOfxImageComponentRGBA);
    setD(p, kOfxImagePropPixelAspectRatio, 0, 1);
    *out = p;
    S.fetched++;
    return kOfxStatOK;
}
static OfxStatus clipReleaseImage(OfxPropertySetHandle h) {
    Img* im = (Img*)h; // props is the first member
    bool gpu = im->native != im->pad.data();
    if (gpu) { if (im->output) S.gpu->read(im->native, im->pad); S.gpu->drop(im->native); }
    if (im->output) {
        S.out.resize((size_t)S.W * S.H * 4);
        for (int y = 0; y < S.H; y++) {
            std::memcpy(&S.out[(size_t)y * S.W * 4], &im->pad[(size_t)y * (S.W * 4 + PAD)], S.W * 16);
            for (int i = 0; i < PAD; i++) if (im->pad[(size_t)y * (S.W * 4 + PAD) + S.W * 4 + i] != -7.0f) { std::printf("FAIL wrote past the row\n"); std::exit(9); }
        }
    }
    delete im;
    S.released++;
    return kOfxStatOK;
}
static OfxImageEffectSuiteV1 fxSuite = {
    [](OfxImageEffectHandle h, OfxPropertySetHandle* p) -> OfxStatus { *p = (OfxPropertySetHandle)&((Effect*)h)->props; return kOfxStatOK; },
    [](OfxImageEffectHandle h, OfxParamSetHandle* p) -> OfxStatus { *p = (OfxParamSetHandle)h; return kOfxStatOK; },
    [](OfxImageEffectHandle h, const char* n, OfxPropertySetHandle* p) -> OfxStatus { auto& c = ((Effect*)h)->clips[n]; c.name = n; if (p) *p = (OfxPropertySetHandle)&c.props; return kOfxStatOK; },
    [](OfxImageEffectHandle h, const char* n, OfxImageClipHandle* c, OfxPropertySetHandle* p) -> OfxStatus {
        auto& m = ((Effect*)h)->clips; auto it = m.find(n); if (it == m.end()) return kOfxStatErrBadHandle;
        if (c) *c = (OfxImageClipHandle)&it->second;
        if (p) *p = (OfxPropertySetHandle)&it->second.props;
        return kOfxStatOK; },
    [](OfxImageClipHandle c, OfxPropertySetHandle* p) -> OfxStatus { *p = (OfxPropertySetHandle)&((Clip*)c)->props; return kOfxStatOK; },
    clipGetImage, clipReleaseImage,
    [](OfxImageClipHandle, OfxTime, OfxRectD* r) -> OfxStatus { *r = {0, 0, (double)S.W, (double)S.H}; return kOfxStatOK; },
    [](OfxImageEffectHandle) -> int { return 0; }, nullptr, nullptr, nullptr, nullptr};

static OfxStatus paramDefine(OfxParamSetHandle h, const char* type, const char* n, OfxPropertySetHandle* p) {
    auto* e = (Effect*)h;
    if (e->params.count(n)) { std::printf("FAIL parameter defined twice: %s\n", n); std::exit(9); }
    auto& q = e->params[n];
    q.type = type; e->order.push_back(n);
    if (p) *p = (OfxPropertySetHandle)&q.props;
    return kOfxStatOK;
}
static OfxStatus paramGetHandle(OfxParamSetHandle h, const char* n, OfxParamHandle* o, OfxPropertySetHandle* p) {
    auto& m = ((Effect*)h)->params; auto it = m.find(n);
    if (it == m.end()) { std::printf("FAIL unknown parameter: %s\n", n); std::exit(9); }
    *o = (OfxParamHandle)&it->second; if (p) *p = (OfxPropertySetHandle)&it->second.props;
    return kOfxStatOK;
}
static OfxStatus readParam(Param* q, va_list a) {
    if (q->type == kOfxParamTypeString) *va_arg(a, char**) = &q->s[0];
    else if (q->type == kOfxParamTypeDouble) *va_arg(a, double*) = q->v[0];
    else if (q->type == kOfxParamTypeRGB) for (int i = 0; i < 3; i++) *va_arg(a, double*) = q->v[i];
    else *va_arg(a, int*) = (int)q->v[0];
    return kOfxStatOK;
}
static OfxStatus paramGetValue(OfxParamHandle h, ...) { va_list a; va_start(a, h); auto r = readParam((Param*)h, a); va_end(a); return r; }
static OfxStatus paramGetValueAtTime(OfxParamHandle h, OfxTime t, ...) { va_list a; va_start(a, t); auto r = readParam((Param*)h, a); va_end(a); return r; }
static OfxStatus paramSetValue(OfxParamHandle h, ...) {
    va_list a; va_start(a, h);
    auto* q = (Param*)h;
    if (q->type == kOfxParamTypeString) q->s = va_arg(a, char*); else if (q->type == kOfxParamTypeDouble) q->v[0] = va_arg(a, double); else q->v[0] = va_arg(a, int);
    va_end(a);
    return kOfxStatOK;
}
static OfxParameterSuiteV1 paramSuite = {paramDefine, paramGetHandle, nullptr, nullptr, paramGetValue, paramGetValueAtTime, nullptr, nullptr, paramSetValue,
                                         nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
static OfxStatus message(void*, const char*, const char*, const char* f, ...) { char b[2048]; va_list a; va_start(a, f); std::vsnprintf(b, sizeof b, f, a); va_end(a); S.lastMessage = b; std::printf("message: %s\n", b); return S.answerNo ? kOfxStatReplyNo : kOfxStatOK; }
static OfxMessageSuiteV1 msgSuite = {message};
static OfxProgressSuiteV1 progressSuite = {[](void*, const char*) -> OfxStatus { return kOfxStatOK; }, [](void*, double) -> OfxStatus { S.progress++; return kOfxStatOK; }, [](void*) -> OfxStatus { return kOfxStatOK; }};
static OfxTimeLineSuiteV1 timeSuite = {
    [](void*, double* t) -> OfxStatus { *t = S.now; return kOfxStatOK; },
    [](void*, double) -> OfxStatus { return kOfxStatFailed; },
    [](void*, double* a, double* b) -> OfxStatus { *a = S.line.a; *b = S.line.b; return S.line.b >= S.line.a ? kOfxStatOK : kOfxStatFailed; }};
static const void* fetchSuite(OfxPropertySetHandle, const char* n, int) {
    if (!std::strcmp(n, kOfxPropertySuite)) return &propSuite;
    if (!std::strcmp(n, kOfxImageEffectSuite)) return &fxSuite;
    if (!std::strcmp(n, kOfxParameterSuite)) return &paramSuite;
    if (!std::strcmp(n, kOfxMessageSuite)) return &msgSuite;
    if (!std::strcmp(n, kOfxProgressSuite)) return &progressSuite;
    if (!std::strcmp(n, kOfxTimeLineSuite)) return &timeSuite;
    return nullptr;
}

// ---------------------------------------------------------------- driver
static OfxPlugin* plug;
static Effect fx;
// The standard wants the flag on the effect and on the clip.
static bool temporalAccess(const Clip& c) {
    auto on = [](const Props& p) { auto* v = const_cast<Props&>(p).find(kOfxImageEffectPropTemporalClipAccess, 0); return v && v->d == 1; };
    return on(fx.props) && on(c.props);
}
static OfxStatus call(const char* a, Props* in = nullptr, Props* out = nullptr) { return plug->mainEntry(a, &fx, (OfxPropertySetHandle)in, (OfxPropertySetHandle)out); }
static void need(bool ok, const std::string& what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str()); if (!ok) std::exit(1); }

static void instantiate() {
    for (auto& e : fx.params) {
        Param& q = e.second;
        for (int i = 0; i < 3; i++) if (auto* v = q.props.find(kOfxParamPropDefault, i)) { q.v[i] = v->d; if (!i) q.s = v->s; }
    }
    for (auto& c : fx.clips) {
        auto p = (OfxPropertySetHandle)&c.second.props;
        setI(p, kOfxImageClipPropConnected, 0, c.first != "Depth" || S.external);
        setD(p, kOfxImageEffectPropFrameRange, 0, S.first); setD(p, kOfxImageEffectPropFrameRange, 1, S.first + S.frames - 1);
        setD(p, kOfxImageEffectPropFrameRate, 0, 24); setD(p, kOfxImagePropPixelAspectRatio, 0, 1);
    }
    need(call(kOfxActionCreateInstance) == kOfxStatOK, "create instance");
}
static void report() {
    std::string d = fx.params["details"].s;
    for (char& c : d) if (c == '\n') c = '|';
    std::printf("status: %s | will analyze %s | analyzed %s | depth on %s | details: %s\n", fx.params["state"].s.c_str(), fx.params["planned"].s.c_str(), fx.params["analyzed"].s.c_str(), fx.params["device"].s.c_str(), d.c_str());
}
static void setParam(const std::string& n, double v) {
    if (!fx.params.count(n)) { std::printf("no parameter %s\n", n.c_str()); std::exit(2); }
    fx.params[n].v[0] = v;
    if (n == "workingSpace") { S.curve = sy::kColorSpaces[(int)v].curve; S.cache.clear(); }
    Props in; auto p = (OfxPropertySetHandle)&in;
    setS(p, kOfxPropType, 0, kOfxTypeParameter); setS(p, kOfxPropName, 0, n.c_str()); setD(p, kOfxPropTime, 0, S.first);
    S.now = S.first;
    call(kOfxActionInstanceChanged, &in);
}
static double renderFrame(int f, bool mustPass = true) {
    Props in; auto p = (OfxPropertySetHandle)&in;
    setD(p, kOfxPropTime, 0, f);
    const int b[4] = {0, 0, S.W, S.H};
    for (int i = 0; i < 4; i++) setI(p, kOfxImageEffectPropRenderWindow, i, b[i]);
    if (S.gpu) {
        std::string k = S.gpuName;
        const char* en = k == "cuda" ? kOfxImageEffectPropCudaEnabled : k == "metal" ? kOfxImageEffectPropMetalEnabled : kOfxImageEffectPropOpenCLEnabled;
        const char* qu = k == "cuda" ? kOfxImageEffectPropCudaStream : k == "metal" ? kOfxImageEffectPropMetalCommandQueue : kOfxImageEffectPropOpenCLCommandQueue;
        setI(p, en, 0, 1); setP(p, qu, 0, S.gpu->queue);
    }
    source(f);
    S.now = f;
    S.inRender = true;
    auto t0 = std::chrono::steady_clock::now();
    auto st = call(kOfxImageEffectActionRender, &in);
    S.inRender = false;
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (st != kOfxStatOK && mustPass) { std::printf("FAIL render returned %d\n", st); std::exit(1); }
    return ms;
}
static void writePpm(const std::string& path) {
    std::ofstream o(path, std::ios::binary);
    o << "P6\n" << S.W << " " << S.H << "\n255\n";
    for (int y = S.H - 1; y >= 0; y--) for (int x = 0; x < S.W; x++) for (int c = 0; c < 3; c++) {
        double v = k::sy_decode(S.curve, S.out[((size_t)y * S.W + x) * 4 + c]);
        if (v > 0.6) v = 0.6 + 0.4 * (1 - std::exp(-(v - 0.6) / 0.4));
        v = std::pow(std::max(0.0, v), 1 / 2.2);
        o.put((char)(unsigned char)std::min(255.0, v * 255 + 0.5));
    }
}
static bool readPpm(const std::string& path) {
    std::ifstream i(path, std::ios::binary);
    std::string magic; int mx;
    if (!(i >> magic >> S.W >> S.H >> mx) || magic != "P6") return false;
    i.get();
    std::vector<unsigned char> b((size_t)S.W * S.H * 3);
    i.read((char*)b.data(), (std::streamsize)b.size());
    S.photo.assign((size_t)S.W * S.H * 4, 1);
    for (int y = 0; y < S.H; y++) for (int x = 0; x < S.W; x++) for (int c = 0; c < 3; c++) {
        double v = b[((size_t)(S.H - 1 - y) * S.W + x) * 3 + c] / 255.0;
        v = std::pow(v, 2.4);
        S.photo[((size_t)y * S.W + x) * 4 + c] = (float)(v > 0.85 && !S.clipped ? v * (1 + 12 * (v - 0.85) / 0.15) : v); // give clipped lights some headroom, unless --clipped
    }
    return true;
}
static double diff(const std::vector<float>& a, const std::vector<float>& b, double* worst = nullptr) {
    double s = 0, w = 0;
    for (size_t i = 0; i < a.size(); i++) { double d = std::fabs(a[i] - b[i]); if (!(d == d)) return 1e9; s += d; w = std::max(w, d); }
    if (worst) *worst = w;
    return s / a.size();
}
static void openGpu() {
    if (S.gpuName == "cpu") return;
#ifdef __APPLE__
    S.gpu = makeMetalGpu();
#else
    if (S.gpuName == "cuda") { auto* g = new CudaGpu; S.gpu = g->ok ? g : nullptr; } else { auto* g = new ClGpu; S.gpu = g->queue ? g : nullptr; }
#endif
    if (!S.gpu) { std::printf("SKIP no %s device\n", S.gpuName.c_str()); std::exit(77); }
}

static void selftest() {
    // every scattering path, with exact external depth so no network is involved
    S.W = 480; S.H = 270; S.external = true;
    instantiate();
    auto fresh = [&] { for (auto& e : fx.params) for (int i = 0; i < 3; i++) if (auto* v = e.second.props.find(kOfxParamPropDefault, i)) e.second.v[i] = v->d; fx.params["depthSource"].v[0] = 2; S.curve = SY_CURVE_G24; S.cache.clear(); };
    struct Case { const char* name; std::vector<std::pair<const char*, double>> set; };
    const std::vector<Case> cases = {
        {"2D haze", {{"space", 0}}}, {"3D haze", {{"space", 1}}}, {"ambient", {{"motivation", 1}}},
        {"3D textured, Mie", {{"texStrength", 1}, {"phase", 2}, {"vortexRate", 1}}}, {"2D point rays", {{"space", 0}, {"shaftMode", 1}, {"breakup", 0.7}, {"shaftProximity", 0.8}}},
        {"2D angular rays", {{"space", 0}, {"shaftMode", 2}, {"breakup", 0.5}}}, {"3D point rays", {{"shaftMode", 1}, {"shaftZ", 1.2}}},
        {"3D angular rays", {{"shaftMode", 2}, {"breakup", 0.6}}}, {"3D spot", {{"shaftMode", 3}, {"shaftZ", 0.3}, {"breakup", 0.4}, {"rayMode", 1}, {"rayKelvin", 3200}}},
        {"virtual light + marks", {{"virtualLum", 4}, {"markSources", 1}, {"virtualMode", 2}}}, {"dust", {{"dust", 1}}},
        {"bounds", {{"boundsOn", 1}, {"boundsX0", -0.2}, {"shaftMode", 3}, {"shaftZ", 0.3}}}, {"depth soften + contract", {{"soften", 0.5}, {"contract", 0.5}, {"nearLimit", 0.2}}},
        {"depth view", {{"view", 1}}}, {"normals view", {{"view", 2}}}, {"sources view", {{"view", 3}}}, {"scatter only", {{"view", 4}}}, {"point cloud", {{"view", 5}}},
        {"inset cloud", {{"inset", 6}}}, {"full quality, LogC4", {{"quality", 2}, {"workingSpace", 10}}}, {"draft", {{"quality", 0}, {"threshold", 0.5}}}};
    Gpu* g = S.gpu;
    int bad = 0;
    for (auto& c : cases) {
        fresh();
        S.cache.clear();
        for (auto& p : c.set) setParam(p.first, p.second);
        S.gpu = nullptr;
        double ms = renderFrame(3);
        auto cpu = S.out;
        double range = 0;
        for (float v : cpu) if (!(std::fabs(v) < 1e4f)) range = 1e9;
        double delta = diff(cpu, source(3));
        bool ok = range == 0 && delta > 1e-5;
        std::string note;
        if (g) {
            S.gpu = g;
            double gms = renderFrame(3), worst = 0, d = diff(cpu, S.out, &worst);
            ok = ok && d < 2e-4 && worst < 0.12;
            char b[128];
            std::snprintf(b, sizeof b, ", %s %.0f ms, mean difference %.1e, worst %.1e", S.gpuName.c_str(), gms, d, worst);
            note = b;
        }
        std::printf("%s %-24s cpu %.0f ms%s\n", ok ? "ok  " : "FAIL", c.name, ms, note.c_str());
        bad += !ok;
    }
    S.gpu = g;
    fresh();
    for (const char* n : {"density", "airLum", "haloLum", "virtualLum"}) setParam(n, 0);
    S.cache.clear();
    renderFrame(3);
    double worst = 0; diff(S.out, source(3), &worst);
    std::printf("%s everything at zero leaves the picture alone (worst %.1e)\n", worst < 2e-4 ? "ok  " : "FAIL", worst); bad += worst >= 2e-4;
    // with the defaults the picture is as bright on the display as without the plug-in
    auto brightness = [](const std::vector<float>& v, int space) {
        const sy::ColorSpace& cs = sy::kColorSpaces[space];
        const auto m = sy::toRec709(cs);
        double t = 0;
        for (size_t i = 0; i < v.size(); i += 4) {
            const float c[3] = {k::sy_decode(cs.curve, v[i]), k::sy_decode(cs.curve, v[i + 1]), k::sy_decode(cs.curve, v[i + 2])};
            const float w[3] = {0.2126f, 0.7152f, 0.0722f};
            float l = 0;
            for (int a = 0; a < 3; a++) l += w[a] * std::clamp(float(m[a * 3] * c[0] + m[a * 3 + 1] * c[1] + m[a * 3 + 2] * c[2]), 0.0f, 1.0f);
            t += k::sy_display(l);
        }
        return t / (v.size() / 4);
    };
    for (Gpu* b : {(Gpu*)nullptr, g}) for (int space : {4, 0, 9, 10, 14}) for (double threshold : {1.5, 0.0, 5.0}) for (int ambient : {0, 1}) {
        if (space != 4 && (b || threshold != 1.5)) continue;
        fresh();
        S.gpu = b;
        setParam("workingSpace", space);
        setParam("threshold", threshold); setParam("motivation", ambient);
        renderFrame(3);
        const double before = brightness(source(3), space), after = brightness(S.out, space);
        setParam("holdExposure", 0);
        renderFrame(3);
        const bool ok = std::fabs(after - before) < 0.003;
        std::printf("%s exposure is held, %s, %s, threshold %g: %.4f -> %.4f (not held: %.4f)\n", ok ? "ok  " : "FAIL", sy::kColorSpaces[space].label, ambient ? "ambient" : "highlights", threshold, before, after, brightness(S.out, space));
        bad += !ok;
    }
    fresh();
    for (const char* n : {"density", "airLum", "haloLum", "virtualLum"}) setParam(n, 0);
    // one broken pixel in a float source must stay one broken pixel
    setParam("airLum", 1); setParam("haloLum", 1); setParam("density", 1);
    for (float evil : {NAN, INFINITY, -INFINITY}) {
        S.gpu = nullptr; S.cache.clear();
        renderFrame(3);
        auto clean = S.out;
        auto& in = const_cast<std::vector<float>&>(source(3));
        const size_t at = ((size_t)60 * S.W + 90) * 4;
        in[at] = evil;
        for (Gpu* b : {(Gpu*)nullptr, g}) {
            S.gpu = b;
            renderFrame(3);
            size_t broken = 0, off = 0;
            for (size_t i = 0; i < S.out.size(); i++) { broken += !std::isfinite(S.out[i]); off += std::fabs(S.out[i] - clean[i]) > 0.05; }
            const bool ok = !broken && off < S.out.size() / 50;
            std::printf("%s a source pixel of %g does not spread (%zu values broken, %zu changed)%s\n", ok ? "ok  " : "FAIL", evil, broken, off, b ? (" on " + S.gpuName).c_str() : "");
            bad += !ok;
        }
    }
    S.gpu = g; S.cache.clear();
    need(S.fetched == S.released, "all images released");
    need(!bad, "scattering cases");

    // ---- the analysis button with the real network, if it is in the bundle
    fresh();
    fx.params["depthSource"].v[0] = 1; fx.params["depthModelSize"].v[0] = 0;
    S.gpu = nullptr;
    setParam("analyze", 0);
    report();
    if (fx.params["details"].s.find("not found") != std::string::npos) { std::printf("SKIP analysis, no model in the bundle\n"); return; }
    need(!fx.params["sceneId"].s.empty() && S.progress > S.frames, "scene analysis");
    S.gpu = g;
    for (int v : {0, 1, 5}) { fx.params["view"].v[0] = v; renderFrame(5); need(diff(S.out, source(5)) > 1e-4, "render from the analyzed scene, view " + std::to_string(v)); }
    {   // live depth in an analyzed scene uses the units of that scene
        fx.params["view"].v[0] = 1; S.gpu = nullptr;
        renderFrame(5); const auto stored = S.out;
        fx.params["depthSource"].v[0] = 0;
        renderFrame(5); const double d = diff(S.out, stored);
        need(d < 0.06, "live depth of an analyzed scene is like the stored one: " + std::to_string(d));
        fx.params["depthSource"].v[0] = 1; S.gpu = g;
    }
    { // another colour space for the same picture: the lights found by the analysis follow, if only roughly
        fx.params["view"].v[0] = 4; S.gpu = nullptr;
        auto light = [] { renderFrame(5); double t = 0; for (size_t i = 0; i < S.out.size(); i++) t += i % 4 == 3 ? 0 : S.out[i]; return t / S.out.size(); };
        const double before = light();
        fx.params["workingSpace"].v[0] = 1;
        const double changed = light();
        setParam("clear", 0);
        setParam("analyze", 0);
        const double again = light();
        std::printf("scattered light %.4f, %.4f in ACEScct, %.4f after another analysis\n", before, changed, again);
        need(changed > 0.5 * again && changed < 2 * again, "lights follow a colour space chosen after the analysis");
        fx.params["workingSpace"].v[0] = 4; fx.params["view"].v[0] = 0; S.gpu = g;
    }
    setParam("clear", 0);
    need(fx.params["sceneId"].s.empty(), "clear analysis");
    {   // only the part used in the timeline, however the host tells it
        auto plan = [](double a, double b, double duration, int handles, double outA = 1, double outB = 0) {
            S.line = {a, b}; S.duration = duration;
            setD((OfxPropertySetHandle)&fx.props, kOfxImageEffectInstancePropEffectDuration, 0, duration);
            auto out = (OfxPropertySetHandle)&fx.clips["Output"].props;
            setD(out, kOfxImageEffectPropFrameRange, 0, outB >= outA ? outA : S.first); setD(out, kOfxImageEffectPropFrameRange, 1, outB >= outA ? outB : S.first + S.frames - 1);
            fx.params["analyzeRange"].v[0] = 0;
            setParam("handles", handles);
            return fx.params["planned"].s;
        };
        auto is = [&](const std::string& got, const std::string& want, const char* what) { need(got == want, std::string(what) + ": " + got + (got == want ? "" : ", not " + want)); };
        S.gpu = nullptr;
        renderFrame(7);
        is(plan(1, 0, -1, 0), "0-23 (24 fr)", "a host that tells nothing");
        is(plan(5, 14, 10, 0), "5-14 (10 fr)", "timeline bounds are the cut");
        is(plan(5, 14, -1, 3), "2-17 (16 fr)", "with handles");
        is(plan(5, 14, 10, 8), "0-22 (23 fr)", "handles end with the clip");
        is(plan(1, 0, -1, 2, 5, 14), "3-16 (14 fr)", "output range is the cut");
        is(plan(0, 15, 10, 4), "0-23 (24 fr)", "the length of a timeline is not a cut");
        is(plan(86400, 90000, 10, 4), "0-23 (24 fr)", "nor are times of another clock");
        is(plan(10, 19, 10, 0), "0-23 (24 fr)", "nor a part without the frame on the screen");
        is(plan(0, 23, 24, 5), "0-23 (24 fr)", "a clip in full length");
        renderFrame(5); renderFrame(14);
        plan(1, 0, 12, 0);
        is(plan(1, 0, 12, 0), "3-14 (12 fr)", "frames played so far, if as many as the effect is long");
        plan(5, 14, 10, 4);
        S.keepFrom = 5; S.keepTo = 16;
        setParam("analyze", 0);
        report();
        is(fx.params["analyzed"].s, "5-16 (12 fr)", "handles the host keeps back are left out");
        need(fx.params["state"].s.rfind("Done", 0) == 0, "and the analysis is fine");
        S.keepFrom = -1000000; S.keepTo = 1000000;
        plan(1, 0, 19, 0);
        {   // frames the analysis does not cover come from the disk the second time, and must not change
            fx.params["view"].v[0] = 1;
            std::vector<float> first;
            for (int t : {19, 20, 21}) { renderFrame(t); if (t == 20) first = S.out; }
            renderFrame(20);
            const double d = diff(S.out, first);
            need(d < 1e-4, "a frame outside the analysis looks the same again: " + std::to_string(d));
            fx.params["view"].v[0] = 0;
        }
        setParam("showDetails", 0);
        is(fx.params["planned"].s, "3-21 (19 fr)", "Show Details looks for the cut again after playing");
        plan(7, 20, 14, 0);
        is(fx.params["state"].s, "Cut changed: analyze", "a longer cut is noticed");
        plan(6, 15, 10, 0);
        is(fx.params["state"].s, "Analyzed", "a shorter one is fine");
        for (const char* n : {"state", "planned", "analyzed", "device"}) need(fx.params[n].s.size() <= 22, std::string("short enough for the panel: ") + fx.params[n].s);
        setParam("showDetails", 0);
        need(S.lastMessage.find("Frames 5-16") != std::string::npos && S.lastMessage.find("Log file: ") != std::string::npos, "details in a window");
        setParam("clear", 0);
        {   // a long clip and no idea of the cut: better ask
            auto src = (OfxPropertySetHandle)&fx.clips["Source"].props;
            setD(src, kOfxImageEffectPropFrameRange, 1, S.first + 9999);
            plan(1, 0, -1, 0, 0, 9999);
            S.answerNo = true;
            setParam("analyze", 0);
            S.answerNo = false;
            is(fx.params["state"].s, "Set Custom Range", "10000 frames are not analyzed without asking");
            setD(src, kOfxImageEffectPropFrameRange, 1, S.first + S.frames - 1);
        }
        plan(1, 0, -1, 0);
    }
    S.gpu = nullptr; S.frozen = true;
    fx.params["analyzeRange"].v[0] = 2; fx.params["rangeStart"].v[0] = S.first; fx.params["rangeEnd"].v[0] = S.first + 2;
    setParam("analyze", 0);
    report();
    need(fx.params["details"].s.find("same picture") != std::string::npos, "a host that repeats one frame is reported");
    need(fx.params["details"].s.find("Lens: 50") != std::string::npos, "and no lens is made up from it");
    setParam("clear", 0);
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    void* lib = sy::libOpen(argv[1]);
#ifndef _WIN32
    if (!lib) std::printf("%s\n", dlerror());
#endif
    need(lib, "load plug-in");
    auto n = (int (*)())sy::libSym(lib, "OfxGetNumberOfPlugins");
    auto g = (OfxPlugin * (*)(int)) sy::libSym(lib, "OfxGetPlugin");
    need(n && g && n() == 1, "entry points");
    plug = g(0);
    static Props hostProps;
    static OfxHost host = {(OfxPropertySetHandle)&hostProps, fetchSuite};
    plug->setHost(&host);
    need(plug->mainEntry(kOfxActionLoad, nullptr, nullptr, nullptr) == kOfxStatOK, "load action");
    need(call(kOfxActionDescribe) == kOfxStatOK, "describe");
    if (auto* v = fx.props.find(kOfxPropVersionLabel, 0)) std::printf("version %s\n", v->s.c_str());
    Props ctx; setS((OfxPropertySetHandle)&ctx, kOfxImageEffectPropContext, 0, kOfxImageEffectContextFilter);
    auto dic = call(kOfxImageEffectActionDescribeInContext, &ctx);
    need(dic == kOfxStatOK, "describe in context, " + std::to_string(fx.params.size()) + " parameters");

    bool self = false, ready = false;
    int frame = 0, bench = 0;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&] { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--gpu") { S.gpuName = next(); continue; }
        if (a == "--selftest") { self = true; continue; }
        if (a == "--size") { std::sscanf(next().c_str(), "%dx%d", &S.W, &S.H); continue; }
        if (a == "--frames") { S.frames = std::stoi(next()); continue; }
        if (a == "--external") { S.external = true; continue; }
        if (a == "--clipped") { S.clipped = true; continue; }
        if (a == "--clip") { // frames of a real clip, in Rec.709
            S.clip = next(); S.clipped = true;
            for (S.frames = 0; std::ifstream(clipFrame(S.frames)); S.frames++) {}
            if (!S.frames || !readPpm(clipFrame(0))) { std::printf("cannot read clip\n"); return 2; }
            continue;
        }
        if (a == "--image") { if (!readPpm(next())) { std::printf("cannot read image\n"); return 2; } continue; }
        if (!ready) { openGpu(); instantiate(); ready = true; if (S.external) setParam("depthSource", 2); }
        if (a == "--frame") frame = std::stoi(next());
        else if (a == "--set") { std::string v = next(); size_t e = v.find('='); setParam(v.substr(0, e), std::stod(v.substr(e + 1))); }
        else if (a == "--press") { std::string b = next(); setParam(b, 0); report(); }
        else if (a == "--bench") bench = std::stoi(next());
        else if (a == "--out") { double ms = renderFrame(frame); for (int q = 0; q < bench; q++) ms = std::min(ms, renderFrame(frame)); std::printf("frame %d: %.0f ms\n", frame, ms); writePpm(next()); }
        else if (a == "--raw") { renderFrame(frame); std::ofstream(next(), std::ios::binary).write((const char*)S.out.data(), (std::streamsize)(S.out.size() * 4)); } // RGBA floats, bottom row first
        else { std::printf("unknown option %s\n", a.c_str()); return 2; }
    }
    if (self) { if (!ready) openGpu(); selftest(); }
    call(kOfxActionDestroyInstance);
    plug->mainEntry(kOfxActionUnload, nullptr, nullptr, nullptr);
    std::printf("done\n");
    return 0;
}
