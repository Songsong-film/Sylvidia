// CUDA through the driver API, loaded at run time: nothing to link against and
// no CUDA runtime to ship. The kernels are embedded as PTX (scripts/gen_ptx.py)
// and the driver compiles them for whatever GPU is present.
#include "Backend.h"

#ifndef __APPLE__
#include "DynLib.h"
#include "Pool.h"

#ifdef _WIN32
  #define CU_CALL __stdcall
#else
  #define CU_CALL
#endif

namespace sy {
namespace {
typedef int CUresult;
typedef unsigned long long CUdeviceptr;
typedef struct CUctx_st* CUcontext;
typedef struct CUmod_st* CUmodule;
typedef struct CUfunc_st* CUfunction;
typedef struct CUstream_st* CUstream;

struct Api {
    CUresult (CU_CALL *ctxGetCurrent)(CUcontext*);
    CUresult (CU_CALL *ctxSetCurrent)(CUcontext);
    CUresult (CU_CALL *moduleLoadDataEx)(CUmodule*, const void*, unsigned, int*, void**);
    CUresult (CU_CALL *moduleGetFunction)(CUfunction*, CUmodule, const char*);
    CUresult (CU_CALL *memAlloc)(CUdeviceptr*, size_t);
    CUresult (CU_CALL *memFree)(CUdeviceptr);
    CUresult (CU_CALL *memcpyHtoD)(CUdeviceptr, const void*, size_t);
    CUresult (CU_CALL *memcpyDtoH)(void*, CUdeviceptr, size_t);
    CUresult (CU_CALL *streamSync)(CUstream);
    CUresult (CU_CALL *ctxSync)();
    CUresult (CU_CALL *launch)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**, void**);
    bool ok = false;
};

const Api& api() {
    static const Api a = [] {
        Api r{};
#ifdef _WIN32
        void* lib = libOpen("nvcuda.dll");
#else
        void* lib = libOpen("libcuda.so.1");
#endif
        if (!lib) return r;
        r.ok = true;
        auto get = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(libSym(lib, name));
            if (!fn) r.ok = false;
        };
        get(r.ctxGetCurrent, "cuCtxGetCurrent");
        get(r.ctxSetCurrent, "cuCtxSetCurrent");
        get(r.moduleLoadDataEx, "cuModuleLoadDataEx");
        get(r.moduleGetFunction, "cuModuleGetFunction");
        get(r.memAlloc, "cuMemAlloc_v2");
        get(r.memFree, "cuMemFree_v2");
        get(r.memcpyHtoD, "cuMemcpyHtoD_v2");
        get(r.memcpyDtoH, "cuMemcpyDtoH_v2");
        get(r.streamSync, "cuStreamSynchronize");
        get(r.ctxSync, "cuCtxSynchronize");
        get(r.launch, "cuLaunchKernel");
        return r;
    }();
    return a;
}

void check(CUresult r, const char* what) {
    if (r) throw std::runtime_error(std::string("CUDA: ") + what + " failed, error " + std::to_string(r));
}

struct Program {
    CUfunction fn[(int)Kernel::count];
};
using Key = std::pair<CUcontext, CUstream>;
Pool<Key, CUdeviceptr>& pool() { static auto* p = new Pool<Key, CUdeviceptr>; return *p; }

struct CudaBuffer : Buffer {
    Key key;
    CUdeviceptr ptr = 0;
    bool owned = false;
    ~CudaBuffer() override { if (owned) pool().give(key, bytes, ptr); }
};

class CudaBackend : public Backend {
    Key key_;
    Program* prog_ = nullptr;
    BufferPtr params_;
    bool drained_ = false;              // nothing was queued since the last wait

    Program& program() {
        if (prog_) return *prog_;
        static std::mutex m;
        static std::map<CUcontext, Program> cache;
        std::lock_guard<std::mutex> l(m);
        auto it = cache.find(key_.first);
        if (it == cache.end()) {
            CUmodule mod;
            check(api().moduleLoadDataEx(&mod, kKernelPtx, 0, nullptr, nullptr), "cuModuleLoadDataEx");
            Program p;
            for (int i = 0; i < (int)Kernel::count; i++)
                check(api().moduleGetFunction(&p.fn[i], mod, (std::string("k_") + kKernelNames[i]).c_str()), kKernelNames[i]);
            it = cache.emplace(key_.first, p).first;
        }
        prog_ = &it->second;
        return *prog_;
    }
    static CUdeviceptr ptr(const BufferPtr& b) { return b ? static_cast<CudaBuffer*>(b.get())->ptr : 0; }

public:
    explicit CudaBackend(void* stream) {
        if (!api().ok) throw std::runtime_error("CUDA: driver library not available");
        CUcontext c = nullptr;
        check(api().ctxGetCurrent(&c), "cuCtxGetCurrent");
        if (!c) throw std::runtime_error("CUDA: no current context");
        key_ = {c, (CUstream)stream};
    }
    const char* name() const override { return "CUDA"; }
    BufferPtr alloc(size_t floats) override {
        auto b = std::make_shared<CudaBuffer>();
        size_t bytes = floats * sizeof(float);
        if (!pool().take(key_, bytes, b->ptr)) check(api().memAlloc(&b->ptr, bytes), "cuMemAlloc");
        b->key = key_; b->bytes = bytes; b->owned = true;
        return b;
    }
    BufferPtr wrap(void* p) override {
        auto b = std::make_shared<CudaBuffer>();
        b->ptr = (CUdeviceptr)(uintptr_t)p;
        return b;
    }
    // The synchronous copies do not order themselves after the stream, so drain it first. The
    // asynchronous copy is no way around it: it may still read our memory after it has returned.
    void drain() {
        if (!drained_) check(api().streamSync(key_.second), "cuStreamSynchronize");
        drained_ = true;
    }
    void upload(const BufferPtr& d, const float* s, size_t n) override {
        drain();
        check(api().memcpyHtoD(ptr(d), s, n * sizeof(float)), "cuMemcpyHtoD");
    }
    void download(const BufferPtr& s, float* d, size_t n) override {
        drain();
        check(api().memcpyDtoH(d, ptr(s), n * sizeof(float)), "cuMemcpyDtoH");
    }
    void setParams(const SyParams& p) override {
        params_ = alloc((sizeof(SyParams) + 3) / 4);
        upload(params_, reinterpret_cast<const float*>(&p), sizeof(SyParams) / 4);
    }
    void run(Kernel k, const SyPass& pass, std::initializer_list<BufferPtr> in, const BufferPtr& out) override {
        if (!params_) setParams(SyParams{});
        CUdeviceptr a[9] = {};
        int n = 0;
        for (auto& b : in) a[n++] = ptr(b);
        a[7] = ptr(out);
        a[8] = ptr(params_);
        SyPass q = pass;
        drained_ = false;
        void* args[10];
        for (int i = 0; i < 9; i++) args[i] = &a[i];
        args[9] = &q;
        check(api().launch(program().fn[(int)k], (q.w + 15) / 16, (q.h + 15) / 16, 1, 16, 16, 1, 0, key_.second, args, nullptr),
              kKernelNames[(int)k]);
    }
    void finish() override {
        // Without a host stream the default stream was used; the host expects finished work then.
        if (!key_.second) check(api().streamSync(nullptr), "cuStreamSynchronize");
        for (CUdeviceptr p : pool().sweep(key_)) api().memFree(p);
        // Blocks of other streams in this context. A stream handle may be gone by now, so wait
        // for the context instead. Other contexts are left alone: they may have been destroyed.
        auto idle = pool().sweepIdle(key_, [&](const Key& k) { return k.first == key_.first; });
        if (!idle.empty()) check(api().ctxSync(), "cuCtxSynchronize");
        for (CUdeviceptr p : idle) api().memFree(p);
    }
};
} // namespace

std::unique_ptr<Backend> makeCudaBackend(void* stream) { return std::unique_ptr<Backend>(new CudaBackend(stream)); }
CudaContextKeeper::CudaContextKeeper() {
    CUcontext c = nullptr;
    if (api().ok && !api().ctxGetCurrent(&c)) ctx_ = c;
}
CudaContextKeeper::~CudaContextKeeper() {
    CUcontext c = nullptr;
    if (ctx_ && !api().ctxGetCurrent(&c) && c != ctx_) api().ctxSetCurrent((CUcontext)ctx_);
}
} // namespace sy
#else
namespace sy {
std::unique_ptr<Backend> makeCudaBackend(void*) { throw std::runtime_error("CUDA is not available on macOS"); }
CudaContextKeeper::CudaContextKeeper() {}
CudaContextKeeper::~CudaContextKeeper() {}
}
#endif
