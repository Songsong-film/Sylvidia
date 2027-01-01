#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sy {

// Camera to world. x right, y up, z forward; the far plane of the reference frame is at z = 1.
struct Pose {
    std::array<double, 9> R{1, 0, 0, 0, 1, 0, 0, 0, 1};
    std::array<double, 3> t{0, 0, 0};
};

// Relative inverse depth, bottom row first. near = large.
struct DepthMap {
    int w = 0, h = 0;
    std::vector<float> v;
    bool empty() const { return v.empty(); }
};

struct CloudPoint {
    float x, y, z;      // world
    float r, g, b;      // linear, cell mean
    float peak;         // brightest value inside the cell
    float area;         // surface covered by the cell, facing the camera
};

struct SceneFrame {
    Pose pose;
    float a = 1, b = 0; // raw network output -> normalised disparity
};

struct Scene {
    int first = 0;
    int space = 0;                  // colour space the cloud was decoded with
    double fov = 50, range = 12;    // horizontal degrees, far/near
    double aspect = 16.0 / 9;
    double error = 0;               // median reprojection error, percent of image width
    std::vector<SceneFrame> frames;
    // Per frame, a coarse grid over (x, y, disparity) that bends the network depth onto the
    // solved 3D points where scale and shift alone cannot.
    static constexpr int kGx = 12, kGy = 7, kGz = 6, kGrid = kGx * kGy * kGz;
    std::vector<float> warp;        // frames x kGrid, or empty
    std::vector<int> cloudStart;    // first point of each keyframe, plus end
    std::vector<CloudPoint> cloud;

    bool has(int f) const { return f >= first && f < first + (int)frames.size(); }
    const SceneFrame& at(int f) const { return frames[f - first]; }
};
using ScenePtr = std::shared_ptr<const Scene>;

// Pose with temporal smoothing (Gaussian, sigma in frames)
Pose smoothPose(const Scene& s, int frame, double sigma);

// Raw network output -> stabilised disparity of a frame inside the scene
DepthMap alignDepth(const Scene& s, int frame, const DepthMap& raw);

// Percentile normalisation used whenever no scene alignment exists
void normaliseDepth(const DepthMap& raw, float& a, float& b);

// ---------------------------------------------------------------- tracking and solve

enum class Motion { Handheld, Smooth, Static };

class SceneBuilder {
public:
    SceneBuilder(int firstFrame, int frameCount, double aspect);
    // gray: log-encoded luma, w x h, bottom row first. depth: raw network output of the frame.
    // color: linear RGBA colour grid (gw x gh) with the cell peak in the 4th channel.
    void addFrame(const std::vector<float>& gray, int w, int h, const DepthMap& depth,
                  const std::vector<float>& color, int gw, int gh);
    bool wantsColor(int index) const { return index % keyStep_ == 0; }
    // fov / range <= 0: search for the best value
    Scene solve(Motion motion, double fov, double range);

private:
    struct Obs { float x, y, d; bool ok; };             // uv, raw inverse depth
    struct Track { int start; std::vector<Obs> obs; std::vector<float> patch; }; // patch: first-seen look, against drift
    struct Key { int index; int gw, gh; std::vector<float> color; std::vector<float> depth; };
    struct Solution;
    struct Sample { float x, y, d, inv; };              // landmark in a frame: raw depth and true inverse depth
    void watchBlocks(const std::vector<float>& pic, int w, int h);
    bool standsStill() const;
    std::vector<std::array<double, 2>> stillAlign() const;
    Solution run(double fov, double range, int step, bool still, bool refine,
                 const std::vector<std::array<double, 2>>* guess = nullptr, bool turnOnly = false) const;
    bool onlyTurns(double fov) const;
    void steadyAlign(Scene& sc, const Solution& s, bool path) const;
    void steadyWarp(Scene& sc, const Solution& s, bool path) const;

    int first_, count_, keyStep_, n_ = 0;
    double aspect_;
    int w_ = 0, h_ = 0;
    std::vector<std::vector<float>> prev_;              // image pyramid
    std::vector<Track> tracks_;
    std::vector<int> live_;
    std::vector<Key> keys_;
    static constexpr int kBlocksX = 8, kBlocksY = 6;
    struct Block { double texture = 0, noise = 1e9; int calm = 0; };    // noise of the best match, frames that stay in place
    std::vector<Block> blocks_;
    std::vector<float> start_;                          // the first frame
    static constexpr int kThumbW = 32, kThumbH = 20;
    std::vector<std::array<float, kThumbW * kThumbH>> thumb_;   // raw depth of every frame, small
    std::vector<std::array<float, 2>> norm_;            // per-frame percentile normalisation
};

// ---------------------------------------------------------------- disk cache

class SceneCache {
public:
    static constexpr size_t kSceneMemory = 512u << 20;  // analysed scenes kept in memory, bytes
    static std::string root();                          // SYLVIDIA_CACHE or the per-user cache folder
    static std::string newId();
    static bool saveDepth(const std::string& id, int frame, const DepthMap& d);
    static std::shared_ptr<const DepthMap> loadDepth(const std::string& id, int frame);  // memory cached
    static bool saveScene(const std::string& id, const Scene& s);
    static ScenePtr loadScene(const std::string& id);
    static void remove(const std::string& id);
};

} // namespace sy
