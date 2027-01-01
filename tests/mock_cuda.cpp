// Stand-in for libcuda.so.1 on machines without an NVIDIA GPU. It checks how the
// plug-in drives the CUDA driver API (handles, argument layout, dispatch size,
// PTX symbol names) and runs the kernels on the CPU. It says nothing about
// performance or about the code the real driver generates.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>

#include "gpu/Backend.h"
#include "kernels/SyKernels.h"

#define API extern "C" __attribute__((visibility("default")))
typedef void (*Fn)(const float*, const float*, const float*, const float*, const float*, const float*, const float*, float*, const SyParams*, SyPass, int, int);
#define E(N) {"k_" #N, &sy_b_##N},
static const std::map<std::string, Fn> kernels = {SY_KERNEL_LIST(E)};
static std::map<unsigned long long, size_t> mem;
static std::mutex mtx;
static int ctx, stream;
static thread_local void* current = &ctx;
static void die(const char* s) { std::printf("FAIL mock CUDA: %s\n", s); std::exit(1); }
static bool valid(unsigned long long p) { auto it = mem.upper_bound(p); return it != mem.begin() && (--it, p < it->first + it->second); }

API int cuInit(unsigned) { return 0; }
API int cuDeviceGet(int* d, int) { *d = 0; return 0; }
API int cuCtxCreate_v2(void** c, unsigned, int) { *c = &ctx; return 0; }
API int cuCtxGetCurrent(void** c) { *c = std::getenv("MOCK_CUDA_NO_CONTEXT") ? nullptr : current; return 0; }
API int cuCtxSetCurrent(void* c) { current = c; return 0; }
API int cuCtxSynchronize() { return 0; }
API int cuStreamCreate(void** s, unsigned) { *s = &stream; return 0; }
API int cuStreamSynchronize(void* s) { if (s && s != &stream) die("unknown stream"); return 0; }
API int cuModuleLoadDataEx(void** m, const void* ptx, unsigned, int*, void**) {
    if (std::getenv("MOCK_CUDA_NO_JIT")) return 218; // CUDA_ERROR_INVALID_PTX
    std::string s((const char*)ptx);
    if (s.find(".target sm_") == std::string::npos) die("not PTX");
    *m = new std::string(s);
    return 0;
}
API int cuModuleGetFunction(void** f, void* m, const char* n) {
    auto* s = (std::string*)m;
    if (s->find(".entry " + std::string(n) + "(") == std::string::npos) return 500;
    auto it = kernels.find(n);
    if (it == kernels.end()) return 500;
    *f = (void*)it->second;
    return 0;
}
API int cuMemAlloc_v2(unsigned long long* p, size_t n) { std::lock_guard<std::mutex> l(mtx); *p = (unsigned long long)(uintptr_t)std::malloc(n); mem[*p] = n; return 0; }
API int cuMemFree_v2(unsigned long long p) { std::lock_guard<std::mutex> l(mtx); if (!mem.erase(p)) die("bad free"); std::free((void*)(uintptr_t)p); return 0; }
API int cuMemcpyHtoD_v2(unsigned long long d, const void* s, size_t n) { if (!valid(d) || !valid(d + n - 1)) die("upload outside an allocation"); std::memcpy((void*)(uintptr_t)d, s, n); return 0; }
API int cuMemcpyDtoH_v2(void* d, unsigned long long s, size_t n) { if (!valid(s) || !valid(s + n - 1)) die("download outside an allocation"); std::memcpy(d, (void*)(uintptr_t)s, n); return 0; }
API int cuLaunchKernel(void* f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned shared, void* s, void** a, void** extra) {
    if (s != &stream || gz != 1 || bz != 1 || shared || extra) die("launch arguments");
    void* p[9];
    for (int i = 0; i < 9; i++) { p[i] = *(void**)a[i]; if (p[i] && !valid((uintptr_t)p[i])) die("kernel got a pointer that is not device memory"); }
    SyPass q = *(SyPass*)a[9];
    if ((int)(gx * bx) < q.w || (int)(gy * by) < q.h) die("grid does not cover the image");
    sy::parallelRows(q.h, [&](int y0, int y1) {
        for (int y = y0; y < y1; y++) for (int x = 0; x < q.w; x++)
            ((Fn)f)((float*)p[0], (float*)p[1], (float*)p[2], (float*)p[3], (float*)p[4], (float*)p[5], (float*)p[6], (float*)p[7], (SyParams*)p[8], q, x, y);
    });
    return 0;
}
