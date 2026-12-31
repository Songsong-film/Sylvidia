#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstring>
#include <vector>
struct Gpu {
    virtual ~Gpu() = default;
    virtual void* make(const std::vector<float>& v) = 0;
    virtual void read(void* h, std::vector<float>& v) = 0;
    virtual void drop(void* h) = 0;
    void* queue = nullptr;
};
struct MetalGpu : Gpu {
    id<MTLDevice> dev;
    MetalGpu() { dev = MTLCreateSystemDefaultDevice(); if (dev) queue = (void*)[dev newCommandQueue]; }
    void* make(const std::vector<float>& v) override { return (void*)[dev newBufferWithBytes:v.data() length:v.size() * 4 options:MTLResourceStorageModeShared]; }
    void read(void* h, std::vector<float>& v) override {
        id<MTLCommandBuffer> cb = [(id<MTLCommandQueue>)queue commandBuffer]; // runs after the plug-in's work
        [cb commit]; [cb waitUntilCompleted];
        std::memcpy(v.data(), [(id<MTLBuffer>)h contents], v.size() * 4);
    }
    void drop(void* h) override { [(id<MTLBuffer>)h release]; }
};
Gpu* makeMetalGpu() { auto* g = new MetalGpu; if (g->queue) return g; delete g; return nullptr; }
