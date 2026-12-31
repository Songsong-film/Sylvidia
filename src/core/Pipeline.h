#pragma once
#include <functional>
#include <memory>

#include "../gpu/Backend.h"
#include "Color.h"
#include "Scene.h"
#include "Settings.h"

namespace sy {

struct HostImage {
    void* data = nullptr;           // native handle for the backend; pixel (x1, y1)
    int x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    int stride = 0;                 // floats per row
    int comps = 4;
    int width() const { return x2 - x1; }
    int height() const { return y2 - y1; }
};

// What the render needs to know about the shot at this frame.
struct ShotFrame {
    std::shared_ptr<const DepthMap> depth;                  // null: ask estimate()
    std::function<std::shared_ptr<const DepthMap>(const float* rgba, int w, int h)> estimate;
    bool hasAlign = false;
    float a = 1, b = 0;
    ScenePtr scene;
    Pose pose;                      // already stabilised
    double fov = 50, range = 12;
};

// The render graph. Runs on any backend; dst and src share the project's pixel grid.
void render(Backend& gpu, const Settings& s, const ShotFrame& shot, const HostImage& src, const HostImage* external,
            const HostImage& dst, int wx1, int wy1, int wx2, int wy2, double pixelAspect);

// Point cloud viewer, drawn on the CPU. Linear RGBA in the working space.
std::vector<float> drawCloud(const Settings& s, const ShotFrame& shot, const std::vector<CloudPoint>& live, int w, int h,
                             const SyParams& p, double displayAspect);

} // namespace sy
