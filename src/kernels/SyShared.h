// Structures shared verbatim by the C++ host code and every GPU kernel language
// (CUDA C, Metal Shading Language, OpenCL C). Scalars only: no vector members,
// so the layout is identical everywhere.
#ifndef SY_SHARED_H
#define SY_SHARED_H

#define SY_MAX_EMITTERS 64
#define SY_MAX_LINES 8

// Transfer curves (index = "Color Space" menu order, see core/Color.cpp)
#define SY_CURVE_LINEAR 0
#define SY_CURVE_DI 1
#define SY_CURVE_ACESCCT 2
#define SY_CURVE_ACESCC 3
#define SY_CURVE_G24 4
#define SY_CURVE_SRGB 5
#define SY_CURVE_LOGC3 6
#define SY_CURVE_LOGC4 7
#define SY_CURVE_SLOG3 8
#define SY_CURVE_VLOG 9
#define SY_CURVE_LOG3G10 10
#define SY_CURVE_BMDFILM5 11
#define SY_CURVE_G22 12

// What the composite kernel writes
#define SY_VIEW_FINAL 0
#define SY_VIEW_DEPTH 1
#define SY_VIEW_NORMALS 2
#define SY_VIEW_SOURCES 3
#define SY_VIEW_SCATTER 4
#define SY_VIEW_INPUT 5

// Shaft (volumetric light) modes
#define SY_SHAFT_OFF 0
#define SY_SHAFT_SS_POINT 1
#define SY_SHAFT_SS_ANGLE 2
#define SY_SHAFT_WS_POINT 3
#define SY_SHAFT_WS_ANGLE 4
#define SY_SHAFT_WS_SPOT 5

typedef struct SyEmitter {
    float x, y, z;      // camera space, far plane at z = 1
    float radius;
    float r, g, b;      // linear radiance
    float falloff;      // extra exponential falloff per scene unit
} SyEmitter;

typedef struct SyLine {
    float x0, y0, x1, y1; // uv
    float r, g, b;
    float on;
} SyLine;

typedef struct SyParams {
    // image
    int width, height;          // full resolution
    float aspect;               // width/height including pixel aspect
    int curve;
    float lumaR, lumaG, lumaB;
    // camera
    float tanX, tanY;
    float zNear;                // depth of the nearest plane, far is 1
    float c2w[12];              // row major 3x4 camera to world
    // depth remap
    float nearLimit, farLimit, nearFade;
    int extChannel;             // 0 luma, 1 red, 2 alpha
    int extNearIsWhite;
    int extIsDisparity;
    // source selection
    int ambient;
    float thresholdLo, thresholdHi;
    float sourceNearLimit;
    // medium
    float density, extinction, depthResponse;
    float airGain, haloGain, virtualGain;
    float saturation;
    int airTint;  float airR, airG, airB;
    int phase;                  // 0 isotropic, 1 Rayleigh, 2 Mie (forward)
    int emitterCount;
    int virtualIndex;           // emitters >= this index ignore airGain
    int screenAirlight;         // 1: airlight comes from the diffusion pyramid
    // bounds (world space box)
    int boundsOn;
    float bminX, bminY, bminZ, bmaxX, bmaxY, bmaxZ;
    float boundsFeather;
    // air texture
    float texStrength, texPivot, texScale;
    float texTurbulence, texFilament, texVorticity;
    float texCos, texSin, texNearFade, texSeed;
    float flowX, flowY, flowZ, vortexCos, vortexSin, vortexZ, evolution;
    // shafts
    int shaftMode;
    float shaftGain, shaftLength, shaftDecay, shaftSpread;
    float shaftObstruction, shaftProximity;
    float shaftU, shaftV;       // screen-space origin
    float shaftDirU, shaftDirV; // screen-space direction towards the light
    float lightX, lightY, lightZ;      // camera space position, or direction to light
    float aimX, aimY, aimZ;            // camera space unit vector
    float coneCosOuter, coneCosInner;
    int shaftTint; float shaftR, shaftG, shaftB;
    float breakup, breakupScale, breakupSoft, breakupPhase;
    // dust
    float dustAmount, dustSize, dustCell, dustSeed;
    float dustX, dustY, dustZ;
    // output
    int view;
    int insetView;              // -1 = none
    float insetX0, insetY0, insetX1, insetY1;
    int depthToAlpha;
    float mixAmount;
    int lineCount;
    float pad0;
    SyLine lines[SY_MAX_LINES];
    SyEmitter emitters[SY_MAX_EMITTERS];
} SyParams;

// Small per-dispatch block
typedef struct SyPass {
    int w, h;                   // output grid
    int aw, ah;                 // input A size
    int bw, bh;                 // input B size
    int strideIn;               // floats per row for host images
    int strideOut;
    int compsIn, compsOut;
    int offX, offY;             // dispatch grid -> image coordinates
    int outX, outY;             // dispatch grid -> host output buffer
    int axis, radius;
    float f0, f1, f2, f3;
} SyPass;

#endif
