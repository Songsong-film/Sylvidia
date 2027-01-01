#include "Backend.h"

#include <cstring>

namespace sy {

const char* const kKernelNames[] = {"ingest", "extdepth", "resample", "guide", "refine", "morph", "gauss", "depth", "depthdown",
    "extract", "down", "up", "air", "pack", "emitters", "shafts2d", "shafts3d", "denoise", "dust", "meter", "hold", "blit", "composite"};

namespace cpu {
#include "../kernels/SyKernels.h"

// One function per kernel that covers a band of rows, so the compiler can inline the pixel code.
using Fn = void (*)(const float* const*, float*, const SyParams*, const SyPass&, int, int);
#define SY_ENTRY(N) [](const float* const* i, float* out, const SyParams* P, const SyPass& q, int y0, int y1) { \
    for (int y = y0; y < y1; y++) for (int x = 0; x < q.w; x++) \
        sy_b_##N(i[0], i[1], i[2], i[3], i[4], i[5], i[6], out, P, q, x, y); },
const Fn kTable[] = {SY_KERNEL_LIST(SY_ENTRY)};
static_assert(sizeof(kTable) / sizeof(kTable[0]) == (size_t)Kernel::count, "kernel list out of sync");
} // namespace cpu

float decodeValue(int curve, float v) { return cpu::sy_decode(curve, v); }
float encodeValue(int curve, float v) { return cpu::sy_encode(curve, v); }

void (*backendLog)(const std::string&) = nullptr;

namespace {
struct CpuBuffer : Buffer {
    std::unique_ptr<float[]> store;
};

class CpuBackend : public Backend {
    SyParams params_{};
public:
    const char* name() const override { return "CPU"; }
    BufferPtr alloc(size_t floats) override {
        auto b = std::make_shared<CpuBuffer>();
        b->store.reset(new float[floats]);
        b->native = b->store.get();
        b->bytes = floats * sizeof(float);
        return b;
    }
    BufferPtr wrap(void* p) override {
        auto b = std::make_shared<Buffer>();
        b->native = p;
        return b;
    }
    void upload(const BufferPtr& d, const float* s, size_t n) override { std::memcpy(d->native, s, n * sizeof(float)); }
    void download(const BufferPtr& s, float* d, size_t n) override { std::memcpy(d, s->native, n * sizeof(float)); }
    void setParams(const SyParams& p) override { params_ = p; }
    void run(Kernel k, const SyPass& q, std::initializer_list<BufferPtr> in, const BufferPtr& out) override {
        const float* p[7] = {};
        int n = 0;
        for (auto& b : in) p[n++] = b ? (const float*)b->native : nullptr;
        auto fn = cpu::kTable[(int)k];
        parallelRows(q.h, [&](int a, int b) { fn(p, (float*)out->native, &params_, q, a, b); });
    }
    void finish() override {}
};
} // namespace

std::unique_ptr<Backend> makeCpuBackend() { return std::unique_ptr<Backend>(new CpuBackend); }

} // namespace sy
