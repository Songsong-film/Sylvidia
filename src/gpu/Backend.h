#pragma once
#include <cmath>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>

#include "../kernels/SyShared.h"

namespace sy {

enum class Kernel { ingest, extdepth, resample, refine, morph, gauss, depth, depthdown, extract, down, up,
                    air, pack, emitters, shafts2d, shafts3d, denoise, dust, blit, composite, count };
extern const char* const kKernelNames[(int)Kernel::count];   // without the k_ prefix

extern const unsigned char kKernelSource[], kKernelPtx[];
extern const unsigned kKernelSourceSize, kKernelPtxSize;

struct Buffer {
    void* native = nullptr;     // float*, CUdeviceptr, cl_mem or id<MTLBuffer>
    size_t bytes = 0;
    virtual ~Buffer() = default;
};
using BufferPtr = std::shared_ptr<Buffer>;

// One Backend object lives for one render call. All methods throw std::runtime_error.
class Backend {
public:
    virtual ~Backend() = default;
    virtual const char* name() const = 0;
    virtual BufferPtr alloc(size_t floats) = 0;
    virtual BufferPtr wrap(void* hostImage) = 0;      // memory owned by the OFX host
    virtual void upload(const BufferPtr& dst, const float* src, size_t floats) = 0;
    virtual void download(const BufferPtr& src, float* dst, size_t floats) = 0;
    virtual void setParams(const SyParams& p) = 0;
    virtual void run(Kernel k, const SyPass& pass, std::initializer_list<BufferPtr> inputs, const BufferPtr& out) = 0;
    virtual void finish() = 0;                        // submit; must be the last call
};

std::unique_ptr<Backend> makeCpuBackend();
std::unique_ptr<Backend> makeCudaBackend(void* stream);
std::unique_ptr<Backend> makeOpenCLBackend(void* commandQueue);
std::unique_ptr<Backend> makeMetalBackend(void* commandQueue);

extern void (*backendLog)(const std::string&);   // set by the plug-in; may be called from a driver thread

void parallelRows(int rows, const std::function<void(int, int)>& body); // body(first, last)

} // namespace sy
