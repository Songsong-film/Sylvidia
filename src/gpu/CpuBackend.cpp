#include "Backend.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

namespace sy {

const char* const kKernelNames[] = {"ingest", "extdepth", "resample", "refine", "morph", "gauss", "depth", "depthdown",
    "extract", "down", "up", "air", "pack", "emitters", "shafts2d", "shafts3d", "denoise", "dust", "blit", "composite"};

namespace cpu {
#include "../kernels/SyKernels.h"

using Fn = void (*)(const float*, const float*, const float*, const float*, const float*, const float*, const float*,
                    float*, const SyParams*, SyPass, int, int);
#define SY_ENTRY(N) &sy_b_##N,
const Fn kTable[] = {SY_KERNEL_LIST(SY_ENTRY)};
static_assert(sizeof(kTable) / sizeof(kTable[0]) == (size_t)Kernel::count, "kernel list out of sync");
} // namespace cpu

void (*backendLog)(const std::string&) = nullptr;

void parallelRows(int rows, const std::function<void(int, int)>& body) {
    int n = std::min<int>(std::max(1u, std::thread::hardware_concurrency()), (rows + 7) / 8);
    if (n <= 1) { body(0, rows); return; }
    std::atomic<int> next{0};
    auto work = [&] {
        for (;;) {
            int a = next.fetch_add(8);
            if (a >= rows) return;
            body(a, std::min(a + 8, rows));
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < n; i++) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
}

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
        parallelRows(q.h, [&](int a, int b) {
            for (int y = a; y < b; y++)
                for (int x = 0; x < q.w; x++)
                    fn(p[0], p[1], p[2], p[3], p[4], p[5], p[6], (float*)out->native, &params_, q, x, y);
        });
    }
    void finish() override {}
};
} // namespace

std::unique_ptr<Backend> makeCpuBackend() { return std::unique_ptr<Backend>(new CpuBackend); }

} // namespace sy
