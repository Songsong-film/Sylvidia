#pragma once
#include <array>
#include <deque>
#include <functional>
#include <memory>
#include <vector>

#include "Scene.h"

namespace sy {

float sampleBilinear(const float* picture, int w, int h, float x, float y);

// Scale and offset that take p[0] to p[1], weighted by p[2] and robust against what moved. soft is the
// error, in the units of p[1], from which a point counts less; first is about the scale to expect.
bool fitDepth(std::vector<std::array<float, 3>>& p, double soft, double first, float& scale, float& offset);

// Runs the depth network on a few frames of a clip and fills the ones between. Dense motion is
// measured from each frame to the next and followed back to the two network frames around; their
// depth is carried along and blended. Where something was hidden in one of them, the other is used.
class DepthFill {
public:
    using Estimate = std::function<DepthMap(const std::vector<float>& net)>;
    using Done = std::function<void(int index, const std::vector<float>& gray, const DepthMap& depth)>;
    static constexpr int kLongest = 12;         // frames from one network frame to the next, at most

    DepthFill(int w, int h, Estimate estimate, Done done);   // size of the gray pictures
    // Frames in order. gray as in SceneBuilder::addFrame, net is handed to estimate() unchanged.
    void add(std::vector<float> gray, std::vector<float> net);
    void finish();
    int estimated() const { return estimated_; }

    struct Flow { std::vector<float> x, y, ok; };            // offsets in pixels and confidence 0..1, w_ x h_
    // For each pixel of a, where it is in b
    static Flow between(const std::vector<float>& a, const std::vector<float>& b, int w, int h);

private:
    struct Frame { int index; std::vector<std::vector<float>> pyr; Flow back, fwd; };  // to the previous / from the previous frame
    Flow measure(const Frame& a, const Frame& b) const;      // for each pixel of a, where it is in b
    void confirm(Flow& f, const Flow& g) const;
    Flow follow(const Flow& first, const Flow& rest) const;
    std::vector<std::vector<float>> pyramid(std::vector<float> gray) const;
    void close(const std::vector<float>& net);               // the newest frame becomes a network frame

    int w_, h_, n_ = 0, estimated_ = 0;
    Estimate estimate_;
    Done done_;
    std::deque<Frame> open_;                                 // from the last network frame on
    DepthMap key_;                                           // depth of open_.front()
    std::vector<float> net_;                                 // of the newest frame
    Flow chain_;                                             // newest frame -> open_.front()
    DepthMap anchor_;                                        // of an older network frame
    Flow toAnchor_;                                          // open_.front() -> that one
    int age_ = 0;                                            // network frames since
};

} // namespace sy
