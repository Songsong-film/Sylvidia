// OpenCL 1.2 loaded at run time, so the plug-in also starts on systems without it.
#include "Backend.h"

#ifndef __APPLE__
#include <cstdint>
#include <vector>

#include "DynLib.h"
#include "Pool.h"

#ifdef _WIN32
  #define CL_CALL __stdcall
#else
  #define CL_CALL
#endif

namespace sy {
namespace {
typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef struct _cl_context* cl_context;
typedef struct _cl_device_id* cl_device_id;
typedef struct _cl_command_queue* cl_command_queue;
typedef struct _cl_mem* cl_mem;
typedef struct _cl_program* cl_program;
typedef struct _cl_kernel* cl_kernel;
typedef void* cl_event;
enum : cl_uint { CL_QUEUE_CONTEXT = 0x1090, CL_QUEUE_DEVICE = 0x1091, CL_QUEUE_PROPERTIES = 0x1093, CL_PROGRAM_BUILD_LOG = 0x1183 };
enum : cl_ulong { CL_MEM_READ_WRITE = 1, CL_MEM_READ_ONLY = 4, CL_MEM_COPY_HOST_PTR = 32 };

struct Api {
    cl_int (CL_CALL *getQueueInfo)(cl_command_queue, cl_uint, size_t, void*, size_t*);
    cl_program (CL_CALL *createProgram)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
    cl_int (CL_CALL *buildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
    cl_int (CL_CALL *getBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*);
    cl_kernel (CL_CALL *createKernel)(cl_program, const char*, cl_int*);
    cl_int (CL_CALL *releaseKernel)(cl_kernel);
    cl_int (CL_CALL *setKernelArg)(cl_kernel, cl_uint, size_t, const void*);
    cl_int (CL_CALL *enqueueKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*);
    cl_mem (CL_CALL *createBuffer)(cl_context, cl_ulong, size_t, void*, cl_int*);
    cl_int (CL_CALL *releaseMem)(cl_mem);
    cl_int (CL_CALL *readBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*);
    cl_int (CL_CALL *writeBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*);
    cl_int (CL_CALL *flush)(cl_command_queue);
    cl_int (CL_CALL *finish)(cl_command_queue);
    bool ok = false;
};

const Api& api() {
    static const Api a = [] {
        Api r{};
#ifdef _WIN32
        void* lib = libOpen("OpenCL.dll");
#else
        void* lib = libOpen("libOpenCL.so.1");
        if (!lib) lib = libOpen("libOpenCL.so");
#endif
        if (!lib) return r;
        r.ok = true;
        auto get = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(libSym(lib, name));
            if (!fn) r.ok = false;
        };
        get(r.getQueueInfo, "clGetCommandQueueInfo");
        get(r.createProgram, "clCreateProgramWithSource");
        get(r.buildProgram, "clBuildProgram");
        get(r.getBuildInfo, "clGetProgramBuildInfo");
        get(r.createKernel, "clCreateKernel");
        get(r.releaseKernel, "clReleaseKernel");
        get(r.setKernelArg, "clSetKernelArg");
        get(r.enqueueKernel, "clEnqueueNDRangeKernel");
        get(r.createBuffer, "clCreateBuffer");
        get(r.releaseMem, "clReleaseMemObject");
        get(r.readBuffer, "clEnqueueReadBuffer");
        get(r.writeBuffer, "clEnqueueWriteBuffer");
        get(r.flush, "clFlush");
        get(r.finish, "clFinish");
        return r;
    }();
    return a;
}

void check(cl_int r, const std::string& what) {
    if (r) throw std::runtime_error("OpenCL: " + what + " failed, error " + std::to_string(r));
}

// Pooled buffers keep their context alive, so a context pointer in the key is never reused.
using Key = std::pair<cl_context, cl_command_queue>;
Pool<Key, cl_mem>& pool() { static auto* p = new Pool<Key, cl_mem>; return *p; }

struct ClBuffer : Buffer {
    Key key;
    enum { Wrapped, Pooled, Released } kind = Wrapped;
    ~ClBuffer() override {
        if (kind == Pooled) pool().give(key, bytes, (cl_mem)native);
        if (kind == Released) api().releaseMem((cl_mem)native);
    }
};

class OpenCLBackend : public Backend {
    cl_command_queue q_;
    cl_context ctx_ = nullptr;
    cl_device_id dev_ = nullptr;
    cl_ulong props_ = 0;
    cl_program prog_ = nullptr;
    cl_kernel kernels_[(int)Kernel::count] = {};
    BufferPtr params_, dummy_;

    void loadProgram() {
        static std::mutex m;
        static std::map<std::pair<cl_context, cl_device_id>, cl_program> cache;
        std::lock_guard<std::mutex> l(m);
        auto& p = cache[{ctx_, dev_}];
        if (!p) {
            const char* src = reinterpret_cast<const char*>(kKernelSource);
            size_t len = kKernelSourceSize;
            cl_int e = 0;
            cl_program np = api().createProgram(ctx_, 1, &src, &len, &e);
            check(e, "clCreateProgramWithSource");
            e = api().buildProgram(np, 1, &dev_, "-cl-mad-enable -cl-no-signed-zeros", nullptr, nullptr);
            if (e) {
                size_t n = 0;
                api().getBuildInfo(np, dev_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
                std::string log(n, 0);
                api().getBuildInfo(np, dev_, CL_PROGRAM_BUILD_LOG, n, &log[0], nullptr);
                throw std::runtime_error("OpenCL: kernel build failed\n" + log);
            }
            p = np;
        }
        prog_ = p;
    }

public:
    explicit OpenCLBackend(void* queue) : q_((cl_command_queue)queue) {
        if (!api().ok) throw std::runtime_error("OpenCL: library not available");
        check(api().getQueueInfo(q_, CL_QUEUE_CONTEXT, sizeof(ctx_), &ctx_, nullptr), "queue context");
        check(api().getQueueInfo(q_, CL_QUEUE_DEVICE, sizeof(dev_), &dev_, nullptr), "queue device");
        api().getQueueInfo(q_, CL_QUEUE_PROPERTIES, sizeof(props_), &props_, nullptr);
    }
    ~OpenCLBackend() override {
        for (cl_kernel k : kernels_) if (k) api().releaseKernel(k);
    }
    const char* name() const override { return "OpenCL"; }
    BufferPtr alloc(size_t floats) override {
        auto b = std::make_shared<ClBuffer>();
        b->bytes = floats * sizeof(float);
        cl_mem h = nullptr;
        if (!pool().take({ctx_, q_}, b->bytes, h)) {
            cl_int e = 0;
            h = api().createBuffer(ctx_, CL_MEM_READ_WRITE, b->bytes, nullptr, &e);
            check(e, "clCreateBuffer");
        }
        b->native = h; b->key = {ctx_, q_}; b->kind = ClBuffer::Pooled;
        return b;
    }
    BufferPtr wrap(void* p) override {
        auto b = std::make_shared<ClBuffer>();
        b->native = p;
        return b;
    }
    void upload(const BufferPtr& d, const float* s, size_t n) override {
        check(api().writeBuffer(q_, (cl_mem)d->native, 1, 0, n * sizeof(float), s, 0, nullptr, nullptr), "clEnqueueWriteBuffer");
    }
    void download(const BufferPtr& s, float* d, size_t n) override {
        check(api().readBuffer(q_, (cl_mem)s->native, 1, 0, n * sizeof(float), d, 0, nullptr, nullptr), "clEnqueueReadBuffer");
    }
    // Filled while it is created, so there is no wait for what the host has queued before us
    BufferPtr filled(const float* s, size_t n) override {
        auto b = std::make_shared<ClBuffer>();
        cl_int e = 0;
        b->native = api().createBuffer(ctx_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n * sizeof(float), const_cast<float*>(s), &e);
        check(e, "clCreateBuffer");
        b->kind = ClBuffer::Released; // freed by the driver once queued work is done
        return b;
    }
    void setParams(const SyParams& p) override { params_ = filled(reinterpret_cast<const float*>(&p), sizeof(p) / 4); }
    void run(Kernel k, const SyPass& pass, std::initializer_list<BufferPtr> in, const BufferPtr& out) override {
        if (!prog_) loadProgram();
        if (!params_) setParams(SyParams{});
        if (!dummy_) dummy_ = alloc(16);
        cl_kernel& kn = kernels_[(int)k];
        cl_int e = 0;
        if (!kn) { kn = api().createKernel(prog_, (std::string("k_") + kKernelNames[(int)k]).c_str(), &e); check(e, "clCreateKernel"); }
        cl_mem a[9];
        for (auto& m : a) m = (cl_mem)dummy_->native;
        int n = 0;
        for (auto& b : in) { if (b) a[n] = (cl_mem)b->native; n++; }
        a[7] = (cl_mem)out->native;
        a[8] = (cl_mem)params_->native;
        for (cl_uint i = 0; i < 9; i++) check(api().setKernelArg(kn, i, sizeof(cl_mem), &a[i]), "clSetKernelArg");
        check(api().setKernelArg(kn, 9, sizeof(SyPass), &pass), "clSetKernelArg");
        size_t g[2] = {(size_t)pass.w, (size_t)pass.h};
        check(api().enqueueKernel(q_, kn, 2, nullptr, g, nullptr, 0, nullptr, nullptr), kKernelNames[(int)k]);
        if (props_ & 1) check(api().finish(q_), "clFinish"); // out-of-order queue: keep passes in order
    }
    void finish() override {
        check(api().flush(q_), "clFlush");
        for (cl_mem m : pool().sweep({ctx_, q_})) api().releaseMem(m);
        // The driver keeps a released buffer until the commands using it are done.
        for (cl_mem m : pool().sweepIdle({ctx_, q_}, [](const Key&) { return true; })) api().releaseMem(m);
    }
};
} // namespace

std::unique_ptr<Backend> makeOpenCLBackend(void* queue) { return std::unique_ptr<Backend>(new OpenCLBackend(queue)); }
} // namespace sy
#else
namespace sy {
std::unique_ptr<Backend> makeOpenCLBackend(void*) { throw std::runtime_error("OpenCL is not used on macOS"); }
}
#endif
