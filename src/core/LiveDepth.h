#pragma once
#include <memory>
#include <vector>

#include "Scene.h"

namespace sy {

// Depth of a clip that has not been analysed, steadied while it plays. The network judges every frame
// anew, so even a still picture with a little noise gets another scale and other details each time.
// Each frame is therefore brought to the scale of the nearest frame already shown and averaged with it
// where the picture is the same. owner tells nodes apart.
// rgba: linear picture as given to the network, w x h. strength 0..1, limit as in Settings. The result
// is normalised to 0..1.
std::shared_ptr<const DepthMap> steadyDepth(const void* owner, int frame, const float* rgba, int w, int h, const std::array<float, 3>& luma,
                                            const std::shared_ptr<const DepthMap>& raw, double strength, double limit);
void forgetSteadyDepth(const void* owner);

} // namespace sy
