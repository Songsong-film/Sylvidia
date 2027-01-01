#pragma once
#include <string>

#include "Color.h"
#include "Scene.h"

namespace sy {

// Monocular depth network (Depth Anything V2 Small, Apache-2.0) on ONNX Runtime.
// ONNX Runtime is loaded from the plug-in bundle at run time.
class DepthEngine {
public:
    static DepthEngine& get();
    // False when the model or runtime is missing; error() says why.
    bool available();
    std::string error();
    std::string provider();             // "CUDA", "DirectML", "CoreML", "CPU"
    std::string slowReason();           // why the network runs on the CPU, or empty
    double loading();                   // seconds spent so far on preparing the network
    void unload();

    // Image size estimate() expects for a quality level (0 fast .. 3 fine + tiles)
    static void inputSize(int level, double aspect, int& w, int& h);
    // rgba: linear working-space image of exactly inputSize(), bottom row first.
    // Returns relative inverse depth. Throws std::runtime_error.
    DepthMap estimate(const float* rgba, int w, int h, const ColorSpace& cs, int level);

private:
    struct Impl;
    Impl* p_;
    DepthEngine();
};

std::string bundleContents();           // .../Sylvidia.ofx.bundle/Contents

} // namespace sy
