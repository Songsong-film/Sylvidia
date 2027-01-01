#include "DepthEngine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "../gpu/Backend.h"
#include "../gpu/DynLib.h"
#include "onnxruntime_c_api.h"

namespace fs = std::filesystem;

namespace sy {

#ifndef _WIN32
static void anchorSymbol() {}
#endif

std::string bundleContents() {
    if (const char* e = std::getenv("SYLVIDIA_CONTENTS")) return e;
#ifdef _WIN32
    HMODULE m = nullptr;
    static int here;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCWSTR)&here, &m);
    wchar_t buf[2048];
    DWORD n = GetModuleFileNameW(m, buf, 2048);
    return fs::path(std::wstring(buf, n)).parent_path().parent_path().u8string();
#else
    Dl_info i;
    if (!dladdr((void*)&anchorSymbol, &i) || !i.dli_fname) return "";
    std::error_code ec;
    return fs::weakly_canonical(i.dli_fname, ec).parent_path().parent_path().string();
#endif
}

// The CUDA provider looks for NVIDIA's libraries on the system path. Loading the copies in the
// bundle first, dependencies before users, makes it find those instead.
static void preloadCuda(const fs::path& dir) {
#ifdef _WIN32
    const char* names[] = {"cudart64_12.dll", "nvJitLink_120_0.dll", "cublasLt64_12.dll", "cublas64_12.dll", "cufft64_11.dll", "curand64_10.dll", "cudnn64_9.dll"};
#else
    const char* names[] = {"libcudart.so.12", "libnvJitLink.so.12", "libcublasLt.so.12", "libcublas.so.12", "libcufft.so.11", "libcurand.so.10", "libcudnn.so.9"};
#endif
    std::error_code ec;
    for (const char* n : names) if (fs::exists(dir / n, ec)) libOpen((dir / n).u8string());
}

#ifdef _WIN32
// The part of dml_provider_factory.h that is needed to ask for the fastest GPU; the header itself wants
// the Direct3D 12 and DirectML headers.
struct DmlOptions { int preference; uint32_t filter; };     // 1: high performance, 1: GPUs
struct DmlApi { void* other[5]; OrtStatus*(ORT_API_CALL* append)(OrtSessionOptions*, DmlOptions*); };
#endif

struct DepthEngine::Impl {
    std::mutex m;
    bool tried = false;
    std::string err, prov = "none";
    const OrtApi* ort = nullptr;
    void* lib = nullptr;
    OrtEnv* env = nullptr;
    std::string model;
    double loading = 0;                 // seconds spent on preparing sessions
    int skip = 0;                       // providers that already failed
    struct Session { int w, h; OrtSession* s; std::string prov; };
    std::vector<Session> sessions;

    void check(OrtStatus* s) {
        if (!s) return;
        std::string e = ort->GetErrorMessage(s);
        ort->ReleaseStatus(s);
        throw std::runtime_error("Depth network: " + e);
    }

    bool load() {
        if (tried) return ort != nullptr;
        tried = true;
        std::string c = bundleContents();
#if defined(_WIN32)
        fs::path rt = fs::u8path(c) / "Resources" / "runtime" / "win-x64" / "onnxruntime.dll";
#elif defined(__APPLE__)
        fs::path rt = fs::path(c) / "Resources" / "runtime" / "macos" / "libonnxruntime.dylib";
#else
        fs::path rt = fs::path(c) / "Resources" / "runtime" / "linux-x64" / "libonnxruntime.so.1";
#endif
        fs::path mp = fs::u8path(c) / "Resources" / "models" / "depth.onnx";
        std::error_code ec;
        if (!fs::exists(mp, ec)) { err = "depth model not found: " + mp.u8string(); return false; }
        model = mp.u8string();
        lib = libOpen(rt.u8string());
        if (!lib) { err = "cannot load " + rt.u8string(); return false; }
        auto base = (const OrtApiBase* (ORT_API_CALL*)())libSym(lib, "OrtGetApiBase");
        ort = base ? base()->GetApi(ORT_API_VERSION) : nullptr;
        if (!ort) { err = "ONNX Runtime is too old"; return false; }
        OrtStatus* s = ort->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "Sylvidia", &env);
        if (s) { err = ort->GetErrorMessage(s); ort->ReleaseStatus(s); ort = nullptr; return false; }
        return true;
    }

    // Tries the GPU providers first. NVIDIA: CUDA if its provider library was added to
    // the bundle (scripts/add_cuda_depth.py), Windows: DirectML, macOS: CoreML, then CPU.
    OrtSession* session(int w, int h) {
        for (auto& s : sessions) if (s.w == w && s.h == h) { prov = s.prov; return s.s; }
        while (sessions.size() >= 2) { ort->ReleaseSession(sessions.front().s); sessions.erase(sessions.begin()); }
        const auto began = std::chrono::steady_clock::now();
        const char* force = std::getenv("SYLVIDIA_DEPTH_DEVICE");
        for (int k = std::max(skip, force && !std::strcmp(force, "cpu") ? 2 : 0); k < 3; k++) {
            OrtSessionOptions* o = nullptr;
            check(ort->CreateSessionOptions(&o));
            struct Free { const OrtApi* a; OrtSessionOptions* o; ~Free() { a->ReleaseSessionOptions(o); } } free{ort, o};
            check(ort->AddFreeDimensionOverrideByName(o, "batch_size", 1));
            check(ort->AddFreeDimensionOverrideByName(o, "height", h));
            check(ort->AddFreeDimensionOverrideByName(o, "width", w));
            check(ort->SetSessionGraphOptimizationLevel(o, ORT_ENABLE_ALL));
            check(ort->SetIntraOpNumThreads(o, 0)); // one per physical core
            std::string name = "CPU";
            OrtStatus* st = nullptr;
            if (k == 0) {
#ifdef __APPLE__
                continue;
#else
                std::error_code ec;
  #ifdef _WIN32
                fs::path p = fs::u8path(bundleContents()) / "Resources" / "runtime" / "win-x64" / "onnxruntime_providers_cuda.dll";
  #else
                fs::path p = fs::path(bundleContents()) / "Resources" / "runtime" / "linux-x64" / "libonnxruntime_providers_cuda.so";
  #endif
                if (!fs::exists(p, ec)) continue;
                preloadCuda(p.parent_path());
                OrtCUDAProviderOptions cu{};
                cu.arena_extend_strategy = 1;
                cu.do_copy_in_default_stream = 1;
                st = ort->SessionOptionsAppendExecutionProvider_CUDA(o, &cu);
                name = "CUDA";
#endif
            } else if (k == 1) {
#if defined(__APPLE__)
                // Compiling the network for the Mac takes a while, so the result is kept
                std::error_code ec;
                const std::string kept = (fs::path(SceneCache::root()) / ("coreml-" + std::to_string(ORT_API_VERSION) + "-" + std::to_string(fs::file_size(model, ec)))).string();
                fs::create_directories(kept, ec);
                const char* key[] = {"ModelFormat", "MLComputeUnits", "RequireStaticInputShapes", "ModelCacheDirectory"};
                const char* val[] = {"MLProgram", "ALL", "1", kept.c_str()};
                st = ort->SessionOptionsAppendExecutionProvider(o, "CoreML", key, val, ec ? 3 : 4);
                name = "CoreML";
#elif defined(_WIN32)
                auto dml = (OrtStatus * (ORT_API_CALL*)(OrtSessionOptions*, int)) libSym(lib, "OrtSessionOptionsAppendExecutionProvider_DML");
                if (!dml) { err = "ONNX Runtime comes without DirectML"; continue; }
                check(ort->DisableMemPattern(o));
                check(ort->SetSessionExecutionMode(o, ORT_SEQUENTIAL));
                // Device 0 is the one that drives the display: on many laptops the slow one of two
                const DmlApi* api = nullptr;
                DmlOptions fastest{1, 1};
                st = ort->GetExecutionProviderApi("DML", ORT_API_VERSION, (const void**)&api);
                if (!st) st = api->append(o, &fastest);
                if (st) { ort->ReleaseStatus(st); st = dml(o, 0); }
                name = "DirectML";
#else
                continue;
#endif
            }
            OrtSession* s = nullptr;
            if (!st) {
#ifdef _WIN32
                st = ort->CreateSession(env, fs::u8path(model).wstring().c_str(), o, &s);
#else
                st = ort->CreateSession(env, model.c_str(), o, &s);
#endif
            }
            if (st) {
                std::string e = ort->GetErrorMessage(st);
                ort->ReleaseStatus(st);
                if (k == 2) throw std::runtime_error("Depth network: " + e);
                err = name + " unavailable: " + e;
                skip = k + 1;
                continue;
            }
            sessions.push_back({w, h, s, name});
            prov = name;
            loading += std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
            return s;
        }
        throw std::runtime_error("Depth network: no execution provider");
    }

    // rgb: display-referred, top row first
    std::vector<float> infer(const std::vector<float>& chw, int w, int h) {
        for (;;) {
            OrtSession* s = session(w, h);
            OrtMemoryInfo* mi = nullptr;
            check(ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mi));
            int64_t shape[4] = {1, 3, h, w};
            OrtValue *in = nullptr, *out = nullptr;
            OrtStatus* st = ort->CreateTensorWithDataAsOrtValue(mi, const_cast<float*>(chw.data()), chw.size() * 4, shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in);
            ort->ReleaseMemoryInfo(mi);
            check(st);
            const char *ni = "pixel_values", *no = "predicted_depth";
            st = ort->Run(s, nullptr, &ni, (const OrtValue* const*)&in, 1, &no, 1, &out);
            ort->ReleaseValue(in);
            if (st && prov != "CPU") { // a GPU provider that cannot run this graph: move on to the next one
                err = prov + " failed: " + ort->GetErrorMessage(st);
                ort->ReleaseStatus(st);
                skip = prov == "CUDA" ? 1 : 2;
                clear();
                continue;
            }
            check(st);
            float* d = nullptr;
            st = ort->GetTensorMutableData(out, (void**)&d);
            std::vector<float> r;
            if (!st) r.assign(d, d + (size_t)w * h);
            ort->ReleaseValue(out);
            check(st);
            float mx = 0;
            for (float v : r) mx = std::isfinite(v) ? std::max(mx, std::fabs(v)) : INFINITY;
            if ((!std::isfinite(mx) || mx == 0) && prov != "CPU") { // bad half-precision result on some GPUs
                err = prov + " returned an invalid depth map";
                skip = prov == "CUDA" ? 1 : 2;
                clear();
                continue;
            }
            if (!std::isfinite(mx)) throw std::runtime_error("Depth network: invalid depth map");
            return r;
        }
    }
    void clear() {
        for (auto& s : sessions) ort->ReleaseSession(s.s);
        sessions.clear();
    }
};

DepthEngine::DepthEngine() : p_(new Impl) {}
DepthEngine& DepthEngine::get() { static auto* e = new DepthEngine; return *e; }
bool DepthEngine::available() { std::lock_guard<std::mutex> l(p_->m); return p_->load(); }
std::string DepthEngine::error() { std::lock_guard<std::mutex> l(p_->m); return p_->err; }
std::string DepthEngine::provider() { std::lock_guard<std::mutex> l(p_->m); return p_->prov; }
double DepthEngine::loading() { std::lock_guard<std::mutex> l(p_->m); return p_->loading; }
std::string DepthEngine::slowReason() {
    std::lock_guard<std::mutex> l(p_->m);
    if (p_->prov != "CPU") return "";
    const char* force = std::getenv("SYLVIDIA_DEPTH_DEVICE");
    if (force && !std::strcmp(force, "cpu")) return "set by SYLVIDIA_DEPTH_DEVICE";
    if (!p_->err.empty()) return p_->err;
#ifdef __linux__
    return "CUDA files not installed, see the manual";
#else
    return "";
#endif
}
void DepthEngine::unload() {
    std::lock_guard<std::mutex> l(p_->m);
    CudaContextKeeper keep;
    if (!p_->ort) return;
    p_->clear();
    p_->skip = 0;                       // a provider that failed, for lack of memory perhaps, gets another chance
    p_->err.clear();
}

void DepthEngine::inputSize(int level, double aspect, int& w, int& h) {
    static const int kArea[] = {364, 518, 700, 518};
    double s = kArea[std::clamp(level, 0, 3)];
    auto snap = [](double v) { return std::clamp((int)std::lround(v / 14) * 14, 140, 1400); };
    w = snap(s * std::sqrt(aspect)); h = snap(s / std::sqrt(aspect));
    if (level == 3) { w *= 2; h *= 2; }
}

static DepthMap resize(const DepthMap& s, int w, int h) {
    DepthMap o{w, h, std::vector<float>((size_t)w * h)};
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        float fx = std::clamp((x + 0.5f) / w * s.w - 0.5f, 0.0f, s.w - 1.001f), fy = std::clamp((y + 0.5f) / h * s.h - 0.5f, 0.0f, s.h - 1.001f);
        int ix = (int)fx, iy = (int)fy;
        float tx = fx - ix, ty = fy - iy;
        const float* p = &s.v[(size_t)iy * s.w + ix];
        o.v[(size_t)y * w + x] = (p[0] * (1 - tx) + p[1] * tx) * (1 - ty) + (p[s.w] * (1 - tx) + p[s.w + 1] * tx) * ty;
    }
    return o;
}

// Running-mean blur, separable, radius r
static void boxBlur(std::vector<float>& v, int w, int h, int r) {
    std::vector<float> o(v.size());
    auto run = [r](const float* s, float* d, int n, int step) {
        double acc = 0;
        for (int i = -r; i <= r; i++) acc += s[(size_t)std::clamp(i, 0, n - 1) * step];
        for (int i = 0; i < n; i++) {
            d[(size_t)i * step] = (float)(acc / (2 * r + 1));
            acc += s[(size_t)std::min(i + r + 1, n - 1) * step] - s[(size_t)std::max(i - r, 0) * step];
        }
    };
    for (int y = 0; y < h; y++) run(&v[(size_t)y * w], &o[(size_t)y * w], w, 1);
    for (int x = 0; x < w; x++) run(&o[x], &v[x], h, w);
}

DepthMap DepthEngine::estimate(const float* rgba, int w, int h, const ColorSpace& cs, int level) {
    std::lock_guard<std::mutex> l(p_->m);
    CudaContextKeeper keep;
    if (!p_->load()) throw std::runtime_error("Depth network: " + p_->err);
    // Linear working space -> something that looks like an sRGB photograph, which is what the
    // network was trained on. Dark scenes are lifted, highlights rolled off.
    Mat3 m = toRec709(cs);
    double lg = 0;
    size_t n = (size_t)w * h;
    for (size_t i = 0; i < n; i++) lg += std::log(1e-4 + std::clamp(0.2126 * rgba[i * 4] + 0.7152 * rgba[i * 4 + 1] + 0.0722 * rgba[i * 4 + 2], 0.0, 4.0));
    double avg = std::exp(lg / n), gain = std::pow(std::clamp(0.13 / avg, 0.5, 60.0), 0.6);
    if (avg > 0.06 && avg < 0.35) gain = 1;
    std::vector<float> disp(n * 3);
    parallelRows(h, [&](int a, int b) {
        for (int y = a; y < b; y++) for (int x = 0; x < w; x++) {
            const float* s = rgba + ((size_t)y * w + x) * 4;
            for (int c = 0; c < 3; c++) {
                double v = std::max(0.0, gain * (m[c * 3] * s[0] + m[c * 3 + 1] * s[1] + m[c * 3 + 2] * s[2]));
                if (v > 0.7) v = 0.7 + 0.3 * (1 - std::exp(-(v - 0.7) / 0.3));
                v = v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1 / 2.4) - 0.055;
                disp[((size_t)y * w + x) * 3 + c] = (float)v;
            }
        }
    });
    static const float mean[3] = {0.485f, 0.456f, 0.406f}, dev[3] = {0.229f, 0.224f, 0.225f};
    // crop [x0, x0+iw) x [y0, y0+ih) sampled at 1/step, flipped to top-down for the network
    auto crop = [&](int x0, int y0, int iw, int ih, int step) {
        std::vector<float> t((size_t)3 * iw * ih);
        for (int c = 0; c < 3; c++) for (int y = 0; y < ih; y++) for (int x = 0; x < iw; x++) {
            float v = 0;
            for (int j = 0; j < step; j++) for (int i = 0; i < step; i++)
                v += disp[((size_t)std::min(y0 + (ih - 1 - y) * step + j, h - 1) * w + std::min(x0 + x * step + i, w - 1)) * 3 + c];
            t[((size_t)c * ih + y) * iw + x] = (v / (step * step) - mean[c]) / dev[c];
        }
        auto r = p_->infer(t, iw, ih);
        DepthMap d{iw, ih, std::vector<float>(r.size())};
        for (int y = 0; y < ih; y++) std::memcpy(&d.v[(size_t)y * iw], &r[(size_t)(ih - 1 - y) * iw], iw * sizeof(float));
        return d;
    };
    if (level < 3) return crop(0, 0, w, h, 1);

    // Tiled: a global pass fixes the layout, then overlapping tiles at twice the
    // resolution contribute the detail. Each tile is fitted to the global map.
    int tw = w / 2, th = h / 2;
    DepthMap global = crop(0, 0, tw, th, 2), base = resize(global, w, h);
    std::vector<float> sum(n, 0.0f), wsum(n, 0.0f);
    std::vector<DepthMap> tiles;
    for (int k = 0; k < 9; k++) tiles.push_back(crop(k % 3 * (w - tw) / 2, k / 3 * (h - th) / 2, tw, th, 1));
    parallelFor(9, [&](int tile) {
        int x0 = tile % 3 * (w - tw) / 2, y0 = tile / 3 * (h - th) / 2;
        DepthMap& t = tiles[tile];
        double a = 1, b = 0;
        for (int it = 0; it < 5; it++) { // robust scale and shift
            double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, e2 = 0;
            size_t cnt = 0;
            for (int y = 0; y < th; y += 3) for (int x = 0; x < tw; x += 3) {
                double u = t.v[(size_t)y * tw + x], v = base.v[(size_t)(y0 + y) * w + x0 + x], e = a * u + b - v;
                e2 += std::fabs(e); cnt++;
            }
            double s = it ? 1.5 * e2 / cnt + 1e-6 : 1e9;
            for (int y = 0; y < th; y += 3) for (int x = 0; x < tw; x += 3) {
                double u = t.v[(size_t)y * tw + x], v = base.v[(size_t)(y0 + y) * w + x0 + x], e = (a * u + b - v) / s, k = 1 / (1 + e * e);
                sw += k; sx += k * u; sy += k * v; sxx += k * u * u; sxy += k * u * v;
            }
            double det = sw * sxx - sx * sx;
            if (std::fabs(det) < 1e-9 * sw * sw) { a = 0; b = sy / sw; break; }
            a = (sw * sxy - sx * sy) / det; b = (sy * sxx - sx * sxy) / det;
        }
        if (a <= 0) { t.v.clear(); return; } // a featureless tile has nothing to add
        // A tile cannot know how far a sky or a wall is, only its detail counts: remove
        // broad disagreement with the global map.
        std::vector<float> off(t.v.size());
        for (int y = 0; y < th; y++) for (int x = 0; x < tw; x++) {
            size_t q = (size_t)y * tw + x;
            t.v[q] = (float)(a * t.v[q] + b);
            off[q] = t.v[q] - base.v[(size_t)(y0 + y) * w + x0 + x];
        }
        for (int k = 0; k < 2; k++) boxBlur(off, tw, th, tw / 24);
        for (size_t q = 0; q < off.size(); q++) t.v[q] -= off[q];
    });
    for (int tile = 0; tile < 9; tile++) {
        int x0 = tile % 3 * (w - tw) / 2, y0 = tile / 3 * (h - th) / 2;
        const DepthMap& t = tiles[tile];
        if (t.empty()) continue;
        for (int y = 0; y < th; y++) for (int x = 0; x < tw; x++) {
            float ex = std::min(x + 1, tw - x) / (0.25f * tw), ey = std::min(y + 1, th - y) / (0.25f * th);
            float k = std::min(ex, 1.0f) * std::min(ey, 1.0f);
            size_t q = (size_t)(y0 + y) * w + x0 + x;
            sum[q] += k * t.v[(size_t)y * tw + x];
            wsum[q] += k;
        }
    }
    for (size_t i = 0; i < n; i++) base.v[i] = (base.v[i] * 0.25f + sum[i]) / (0.25f + wsum[i]);
    return base;
}

} // namespace sy
