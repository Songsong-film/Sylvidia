#include "Backend.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstring>
#include <map>
#include <mutex>

#include "Pool.h"

// Compiled without ARC: retain/release are explicit because native handles travel as void*.
namespace sy {
namespace {
struct Program {
    id<MTLComputePipelineState> pso[(int)Kernel::count];
};
using Key = std::pair<void*, void*>; // device, queue
Pool<Key, id<MTLBuffer>>& pool() { static auto* p = new Pool<Key, id<MTLBuffer>>; return *p; }

struct MtlBuffer : Buffer {
    Key key;
    enum { Wrapped, Pooled, Owned } kind = Wrapped;
    ~MtlBuffer() override {
        if (kind == Pooled) pool().give(key, bytes, (id<MTLBuffer>)native);
        if (kind == Owned) [(id<MTLBuffer>)native release];
    }
};

std::string failure(id<MTLCommandBuffer> b) {
    NSString* why = [[b error] localizedDescription];
    return std::string("Metal: command buffer failed: ") + (why ? [why UTF8String] : "no reason given");
}

class MetalBackend : public Backend {
    id<MTLCommandQueue> q_;
    id<MTLDevice> dev_;
    id<MTLCommandBuffer> cb_ = nil;
    Program* prog_ = nullptr;
    BufferPtr params_, dummy_;

    Key key() const { return {(void*)dev_, (void*)q_}; }

    void loadProgram() {
        static std::mutex m;
        static std::map<void*, Program> cache;
        std::lock_guard<std::mutex> l(m);
        auto it = cache.find((void*)dev_);
        if (it == cache.end()) {
            @autoreleasepool {
                NSString* src = [[[NSString alloc] initWithBytes:kKernelSource length:kKernelSourceSize encoding:NSUTF8StringEncoding] autorelease];
                NSError* err = nil;
                MTLCompileOptions* opt = [[[MTLCompileOptions alloc] init] autorelease];
                id<MTLLibrary> lib = [dev_ newLibraryWithSource:src options:opt error:&err];
                if (!lib) throw std::runtime_error(std::string("Metal: kernel build failed\n") + [[err localizedDescription] UTF8String]);
                Program p;
                for (int i = 0; i < (int)Kernel::count; i++) {
                    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithFormat:@"k_%s", kKernelNames[i]]];
                    p.pso[i] = f ? [dev_ newComputePipelineStateWithFunction:f error:&err] : nil;
                    [f release];
                    if (!p.pso[i]) throw std::runtime_error(std::string("Metal: cannot create pipeline ") + kKernelNames[i]);
                }
                [lib release];
                it = cache.emplace((void*)dev_, p).first;
            }
        }
        prog_ = &it->second;
    }
    id<MTLCommandBuffer> cb() {
        if (!cb_) {
            @autoreleasepool { cb_ = [[q_ commandBuffer] retain]; }
            if (!cb_) throw std::runtime_error("Metal: no command buffer");
        }
        return cb_;
    }
    void submit(bool wait) {
        if (!cb_) return;
        if (!wait) // errors turn up after the render call has returned
            [cb_ addCompletedHandler:^(id<MTLCommandBuffer> b) {
                if ([b status] == MTLCommandBufferStatusError && backendLog) backendLog(failure(b));
            }];
        [cb_ commit];
        std::string failed;
        if (wait) { [cb_ waitUntilCompleted]; if ([cb_ status] == MTLCommandBufferStatusError) failed = failure(cb_); }
        [cb_ release];
        cb_ = nil;
        if (!failed.empty()) throw std::runtime_error(failed);
    }
    BufferPtr shared(const void* data, size_t bytes) {
        auto b = std::make_shared<MtlBuffer>();
        b->native = (void*)(data ? [dev_ newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared]
                                 : [dev_ newBufferWithLength:bytes options:MTLResourceStorageModeShared]);
        if (!b->native) throw std::runtime_error("Metal: allocation failed");
        b->bytes = bytes;
        b->kind = MtlBuffer::Owned;
        return b;
    }
    void copy(const BufferPtr& s, const BufferPtr& d, size_t bytes) {
        @autoreleasepool {
            id<MTLBlitCommandEncoder> e = [cb() blitCommandEncoder];
            [e copyFromBuffer:(id<MTLBuffer>)s->native sourceOffset:0 toBuffer:(id<MTLBuffer>)d->native destinationOffset:0 size:bytes];
            [e endEncoding];
        }
    }

public:
    explicit MetalBackend(void* queue) : q_((id<MTLCommandQueue>)queue), dev_([q_ device]) {
        if (!dev_) throw std::runtime_error("Metal: no device");
    }
    ~MetalBackend() override { [cb_ release]; }
    const char* name() const override { return "Metal"; }
    BufferPtr alloc(size_t floats) override {
        auto b = std::make_shared<MtlBuffer>();
        b->bytes = floats * sizeof(float);
        id<MTLBuffer> h = nil;
        if (!pool().take(key(), b->bytes, h)) h = [dev_ newBufferWithLength:b->bytes options:MTLResourceStorageModePrivate];
        if (!h) throw std::runtime_error("Metal: allocation failed");
        b->native = (void*)h; b->key = key(); b->kind = MtlBuffer::Pooled;
        return b;
    }
    BufferPtr wrap(void* p) override {
        auto b = std::make_shared<MtlBuffer>();
        b->native = p;
        return b;
    }
    BufferPtr filled(const float* s, size_t n) override { return shared(s, n * 4); }
    void upload(const BufferPtr& d, const float* s, size_t n) override { copy(shared(s, n * 4), d, n * 4); }
    void download(const BufferPtr& s, float* d, size_t n) override {
        auto tmp = shared(nullptr, n * 4);
        copy(s, tmp, n * 4);
        submit(true);
        std::memcpy(d, [(id<MTLBuffer>)tmp->native contents], n * 4);
    }
    void setParams(const SyParams& p) override { params_ = shared(&p, sizeof(p)); }
    void run(Kernel k, const SyPass& pass, std::initializer_list<BufferPtr> in, const BufferPtr& out) override {
        if (!prog_) loadProgram();
        if (!params_) setParams(SyParams{});
        if (!dummy_) dummy_ = alloc(16);
        @autoreleasepool {
            id<MTLComputePipelineState> pso = prog_->pso[(int)k];
            id<MTLComputeCommandEncoder> e = [cb() computeCommandEncoder];
            [e setComputePipelineState:pso];
            const Buffer* a[9];
            for (auto& m : a) m = dummy_.get();
            int n = 0;
            for (auto& b : in) { if (b) a[n] = b.get(); n++; }
            a[7] = out.get();
            a[8] = params_.get();
            for (int i = 0; i < 9; i++) [e setBuffer:(id<MTLBuffer>)a[i]->native offset:0 atIndex:i];
            [e setBytes:&pass length:sizeof(pass) atIndex:9];
            NSUInteger w = [pso threadExecutionWidth], h = [pso maxTotalThreadsPerThreadgroup] / w;
            // dispatchThreads needs non-uniform groups, which every Mac GPU family 2 device has
            if ([dev_ supportsFamily:MTLGPUFamilyMac2] || [dev_ supportsFamily:MTLGPUFamilyApple4])
                [e dispatchThreads:MTLSizeMake(pass.w, pass.h, 1) threadsPerThreadgroup:MTLSizeMake(w, h, 1)];
            else { [e endEncoding]; throw std::runtime_error("Metal: GPU family not supported"); }
            [e endEncoding];
        }
    }
    void finish() override {
        submit(false);
        for (id<MTLBuffer> b : pool().sweep(key())) [b release];
        // Command buffers retain what they use, so releasing is safe at any time.
        for (id<MTLBuffer> b : pool().sweepIdle(key(), [](const Key&) { return true; })) [b release];
    }
};
} // namespace

std::unique_ptr<Backend> makeMetalBackend(void* queue) { return std::unique_ptr<Backend>(new MetalBackend(queue)); }
} // namespace sy
