#pragma once
#include <string>

#include "Color.h"

namespace sy {

enum DepthSource { kDepthLive = 0, kDepthStable, kDepthExternal, kDepthOff };
enum Space { kScreenSpace = 0, kWorldSpace };
enum ViewMode { kViewFinal = 0, kViewDepth, kViewNormals, kViewSources, kViewScatter, kViewCloud };
enum ColorMode { kColorScene = 0, kColorCct, kColorRgb };
enum ShaftMode { kShaftOff = 0, kShaftPoint, kShaftAngle, kShaftSpot };

struct Tint {
    int mode = kColorScene;
    double kelvin = 5600, tint = 0;
    double rgb[3] = {1, 1, 1};
};

// Everything the artist can set, as plain values at one frame.
struct Settings {
    int colorSpace = kRec709;
    int space = kWorldSpace;
    int view = kViewFinal;
    int insetView = -1;             // ViewMode or -1
    int quality = 1;                // 0 draft, 1 standard, 2 full
    double mix = 1;

    int depthSource = kDepthStable;
    int depthModelSize = 1;         // 0 fast, 1 standard, 2 fine, 3 fine + tiles
    double edgeRefine = 0.6;
    double deflicker = 0.5, deflickerThreshold = 0.08;
    double nearLimit = 0, farLimit = 1, nearFade = 1;
    double soften = 0, contract = 0;
    int extChannel = 0;
    bool extNearIsWhite = true, extIsDisparity = true;
    bool depthToAlpha = false;

    double fov = 50, depthRange = 12;   // used when the scene has not been analysed
    double stabilize = 0;

    int motivation = 0;             // 0 highlights, 1 ambient
    double threshold = 0.5;         // stops above mid grey
    double softness = 1.5;          // stops
    double sourceNearLimit = 0;
    double density = 1, extinction = 0.35, holdExposure = 1, depthResponse = 0.6;
    double airLum = 2, airFalloff = 0.35;
    double haloLum = 0.25, haloFalloff = 0.35;
    double saturation = 1;
    int phase = 0;
    Tint airTint;

    double texStrength = 0, texPivot = 0.5, texScale = 1;
    double turbulence = 0.3, filament = 0.2, vorticity = 0.4, texAngle = 0, texNearFade = 0.1;
    int texSeed = 1;
    double flowSpeed = 0.3, flow[3] = {1, 0.1, 0}, vortexRate = 0, vortexZ = 0.5, evolution = 0.3;

    int shaftMode = kShaftOff;
    double shaftLum = 1, shaftLength = 0.6, shaftDecay = 1.5, shaftSpread = 0.2;
    double shaftObstruction = 0.5, shaftProximity = 1;
    double shaftPos[3] = {0.5, 1.1, 1.1};       // screen x, y at depth z in the reference frame
    double shaftAngle = 60;                     // screen space, degrees
    double shaftPitch = 35, shaftYaw = 20;      // world space, degrees
    double aim[3] = {0.5, 0.2, 0.5}, cone = 35, coneSoft = 0.4;
    Tint shaftTint;
    double breakup = 0, breakupScale = 1, breakupSoft = 0.5, breakupSpeed = 0;

    double virtualLum = 0, virtualPos[3] = {0.5, 0.8, 0.5}, virtualFalloff = 1, virtualSize = 0.02;
    Tint virtualTint;
    bool markSources = false;

    bool boundsOn = false;
    double boundsMin[3] = {-1, -1, 0}, boundsMax[3] = {1, 1, 1}, boundsFeather = 0.05;

    double dust = 0, dustSize = 0.3, dustDensity = 0.5, dustSpeed = 0.3;
    int dustSeed = 1;

    // point cloud viewer
    int cloudCamera = 0;            // 0 orbit, 1 shot camera
    double tilt = 15, yaw = 25, roll = 0, panX = 0, panY = 0, dolly = 0;
    int cloudColor = 0;             // 0 scene, 1 depth, 2 sources only
    int pointSize = 2;
    bool showCameras = true;

    double seconds = 0;             // time used for motion
};

} // namespace sy
