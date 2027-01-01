// The one place where parameters are declared. The same visit defines them for
// the host (describe) and reads them back into Settings (render).
#pragma once
#include <string>
#include <vector>

#include "../core/Color.h"
#include "../core/Settings.h"

namespace sy {

template <class V> void tintParams(V& v, const char* prefix, const char* what, Tint& t) {
    std::string p = prefix, w = what;
    v.choice(p + "Mode", w + " Color", t.mode, {"Use Scene", "Color Temperature", "RGB"}, "Where the color of the scattered light comes from");
    v.real(p + "Kelvin", w + " Temperature", t.kelvin, 1700, 15000, "Color temperature in kelvin", 1700, 25000);
    v.real(p + "Tint", w + " Tint", t.tint, -1, 1, "Magenta (-) to green (+)");
    v.color(p + "RGB", w + " RGB", t.rgb, "Light color, picked as it looks on a Rec.709 display");
}

template <class V> void visitParams(V& v, Settings& s) {
    std::vector<const char*> spaces;
    for (int i = 0; i < kColorSpaceCount; i++) spaces.push_back(kColorSpaces[i].label);
    // Up to 0.1.1 this was "colorSpace" with DaVinci Intermediate as its default. Projects stored that
    // without anyone having chosen it, so the old value is left behind under the old name.
    v.choice("workingSpace", "Color Space", s.colorSpace, spaces, "Color space of the picture that enters the node. Scattering is computed in scene linear light");
    v.choice("space", "Scatter Space", s.space, {"Screen Space (2D)", "World Space (3D)"}, "2D is fast and needs no analysis. 3D anchors light and air to the scene");
    v.choice("view", "Display", s.view, {"Final", "Depth", "Normals", "Light Sources", "Scattered Light Only", "Point Cloud"}, "What the node outputs");
    int inset = s.insetView + 1;
    v.choice("inset", "Inset View", inset, {"Off", "Final", "Depth", "Normals", "Light Sources", "Scattered Light Only", "Point Cloud"}, "A second small view in the corner. Switch off before rendering");
    s.insetView = inset - 1;
    v.choice("quality", "Quality", s.quality, {"Draft (1/4)", "Standard (1/2)", "Full"}, "Resolution at which light is scattered. Edges always follow the full-resolution depth");
    v.real("mix", "Mix", s.mix, 0, 1, "Blend with the original image");

    v.group("gScene", "Scene Analysis", true);
    v.button("analyze", "Analyze Scene", "Computes stable depth, camera path and point cloud for the clip and stores them on disk");
    // Short lines: the panel cuts off long ones. "details" has the whole story.
    v.text("state", "Status", "Not analyzed");
    v.text("planned", "Will Analyze", "");
    v.text("analyzed", "Analyzed", "");
    v.text("device", "Depth Device", "");
    v.button("showDetails", "Show Details", "Everything about the last analysis, and where the log file is");
    v.extraChoice("motion", "Camera Motion", 0, {"Handheld / Complex", "Smooth", "Locked Off"}, "What to expect from the camera path. Used by Analyze Scene");
    // Was "rangeMode" up to 0.1.3, with the whole clip as its default
    v.extraChoice("analyzeRange", "Frames", 0, {"Used in Timeline", "Whole Clip", "Custom Range"}, "Used by Analyze Scene. Whole Clip takes every frame of the source file, also those cut away");
    v.extraInt("handles", "Handles", 0, 0, 1000, "Frames to add before and after the part used in the timeline, as far as the clip has them");
    v.extraInt("rangeStart", "First Frame", 0, 0, 1000000, "First frame of a custom range");
    v.extraInt("rangeEnd", "Last Frame", 100, 0, 1000000, "Last frame of a custom range");
    v.real("fov", "Lens FOV (0 = Auto)", s.fov, 0, 120, "Horizontal field of view in degrees. Auto finds it from the camera motion");
    v.real("depthRange", "Far/Near Ratio (0 = Auto)", s.depthRange, 0, 100, "How many times farther the background is than the nearest object", 0, 500);
    v.real("stabilize", "Smooth Camera Path", s.stabilize, 0, 1, "Removes residual jitter from the solved camera");
    v.button("clear", "Clear Analysis", "Deletes the stored depth and point cloud of this node");
    v.end();

    v.group("gDepth", "Depth", false);
    v.choice("depthSource", "Depth Source", s.depthSource, {"Live (per frame)", "Stable (analyzed)", "External (2nd input)", "Off"},
             "Live estimates the depth of each frame as it is shown and steadies it. Stable uses the depth stored by Analyze Scene");
    v.choice("depthModelSize", "Depth Detail", s.depthModelSize, {"Fast", "Standard", "Fine", "Finest (tiled)"}, "Resolution given to the depth network. Finest adds overlapping tiles and takes about ten times longer than Standard. Analyze again after changing it");
    v.real("edgeRefine", "Edge Refinement", s.edgeRefine, 0, 1, "Snaps depth edges to the edges of the full-resolution picture");
    v.real("deflicker", "Deflicker Strength", s.deflicker, 0, 1, "Averages with neighboring frames: analyzed ones on both sides, or without an analysis the one shown before");
    v.real("deflickerThreshold", "Deflicker Threshold", s.deflickerThreshold, 0.005, 0.5, "Larger differences are treated as motion and left alone. Lower it to remove trails");
    v.real("nearLimit", "Near Limit", s.nearLimit, 0, 1, "2D and Ambient haze starts behind this distance. For light sources in 3D use Haze Bounds");
    v.real("farLimit", "Far Limit", s.farLimit, 0, 1, "Haze reaches full depth here, 2D and Ambient");
    v.real("nearFade", "Near Limit Fade", s.nearFade, 0.1, 4, "Shape of the transition behind the near limit", 0.05, 20);
    v.real("soften", "Soften", s.soften, 0, 1, "Blurs the depth map");
    v.real("contract", "Contract / Expand", s.contract, -1, 1, "Shrinks or grows foreground objects in the depth map");
    v.choice("extChannel", "External Channel", s.extChannel, {"RGB", "Red", "Alpha"}, "Channel of the second input to read");
    v.boolean("extNearIsWhite", "External: Near Is White", s.extNearIsWhite, "Turn off when far objects are white");
    v.boolean("extIsDisparity", "External: Inverse Depth", s.extIsDisparity, "On for AI depth maps such as Resolve's Depth Map. Off for linear distance passes from 3D renders");
    v.boolean("depthToAlpha", "Depth to Alpha", s.depthToAlpha, "Writes the depth matte to the alpha channel, near is white");
    v.end();

    v.group("gHaze", "Light Scattering", true);
    v.choice("motivation", "Motivation", s.motivation, {"Highlights", "Ambient"}, "Highlights scatters visible light sources. Ambient fills scenes that have none");
    v.real("threshold", "Light Source Threshold", s.threshold, -4, 6, "Stops above middle grey where a pixel starts to count as a light source", -8, 12);
    v.real("softness", "Threshold Softness", s.softness, 0, 4, "Width of the transition in stops");
    v.real("sourceNearLimit", "Source Near Limit", s.sourceNearLimit, 0, 1, "Ignores bright objects closer than this depth");
    v.real("density", "Density", s.density, 0, 4, "Amount of haze in the air", 0, 20);
    v.real("extinction", "Extinction", s.extinction, 0, 2, "How much the haze hides what is behind it", 0, 10);
    v.real("holdExposure", "Hold Exposure", s.holdExposure, 0, 1, "1 keeps the average brightness of the picture: haze and halo only take away as much light as they add. 0 uses Extinction as it is. Virtual light, volumetric light and dust still brighten the picture");
    v.real("depthResponse", "Depth Response", s.depthResponse, 0.1, 3, "Below 1 haze builds up close to the camera, above 1 it stays in the background", 0.05, 8);
    v.real("airLum", "Airlight Luminance", s.airLum, 0, 4, "Brightness of the veil around light sources", 0, 50);
    v.real("airFalloff", "Airlight Falloff", s.airFalloff, 0, 1, "Low spreads through the room, high stays near the source");
    v.real("haloLum", "Halo Luminance", s.haloLum, 0, 2, "Brightness of the tight glow on highlights", 0, 20);
    v.real("haloFalloff", "Halo Falloff", s.haloFalloff, 0, 1, "Size of the glow, high is tighter");
    v.choice("phase", "Particle Type (3D)", s.phase, {"Uniform", "Fine Mist (Rayleigh)", "Haze / Smoke (Mie)"}, "How the air scatters. Mie glows strongest when looking towards the light");
    v.real("saturation", "Saturation", s.saturation, 0, 2, "Saturation of the airlight", 0, 4);
    tintParams(v, "air", "Airlight", s.airTint);
    v.end();

    v.group("gTexture", "Air Texture", false);
    v.real("texStrength", "Strength", s.texStrength, 0, 2, "How uneven the haze is", 0, 6);
    v.real("texPivot", "Pivot", s.texPivot, 0, 1, "Balance between dense and clear areas");
    v.real("texScale", "Scale", s.texScale, 0.1, 4, "Size of the pattern", 0.01, 50);
    v.real("turbulence", "Large Pockets", s.turbulence, 0, 1, "Slow, large variations in density");
    v.real("filament", "Wisps", s.filament, 0, 1, "Thread-like smoke");
    v.real("vorticity", "Swirl", s.vorticity, 0, 1, "Curls the pattern");
    v.real("texAngle", "Angle", s.texAngle, -180, 180, "Direction of the pattern");
    v.real("texNearFade", "Near Fade", s.texNearFade, 0, 1, "Softens texture close to the lens");
    v.integer("texSeed", "Seed", s.texSeed, 0, 1000, "Random variation");
    v.real("flowSpeed", "Flow Speed", s.flowSpeed, 0, 3, "Speed of the drifting air", 0, 50);
    v.real("flowX", "Flow X", s.flow[0], -1, 1, "Drift to the right");
    v.real("flowY", "Flow Y", s.flow[1], -1, 1, "Drift upwards");
    v.real("flowZ", "Flow Z", s.flow[2], -1, 1, "Drift away from the camera");
    v.real("evolution", "Evolution", s.evolution, 0, 3, "Speed at which the pattern changes shape", 0, 50);
    v.real("vortexRate", "Vortex Rate", s.vortexRate, -3, 3, "Turns the air around a vertical axis", -50, 50);
    v.real("vortexZ", "Vortex Center Depth", s.vortexZ, 0, 1, "Depth of that axis");
    v.end();

    v.group("gShaft", "Volumetric Light", false);
    v.choice("shaftMode", "Mode", s.shaftMode, {"Off", "Point Source", "Angular", "Spot Light (3D)"},
             "Point and Angular project the scene's own highlights. Spot Light is a new light that objects block");
    v.real("shaftLum", "Luminance", s.shaftLum, 0, 5, "Brightness of the rays", 0, 100);
    v.real("shaftX", "Source X", s.shaftPos[0], -0.5, 1.5, "Horizontal position in the reference frame, 0 left, 1 right", -20, 20);
    v.real("shaftY", "Source Y", s.shaftPos[1], -0.5, 1.5, "Vertical position in the reference frame, 0 bottom, 1 top", -20, 20);
    v.real("shaftZ", "Source Depth (3D)", s.shaftPos[2], 0, 1.5, "0 nearest, 1 farthest. Place it behind windows to pull light through them", -5, 20);
    v.real("aimX", "Aim X (Spot)", s.aim[0], -0.5, 1.5, "Point the spot light looks at", -20, 20);
    v.real("aimY", "Aim Y (Spot)", s.aim[1], -0.5, 1.5, "Point the spot light looks at", -20, 20);
    v.real("aimZ", "Aim Depth (Spot)", s.aim[2], 0, 1.5, "Point the spot light looks at", -5, 20);
    v.real("cone", "Cone Angle (Spot)", s.cone, 1, 150, "Opening angle in degrees");
    v.real("coneSoft", "Cone Softness (Spot)", s.coneSoft, 0, 1, "Soft edge of the cone");
    v.real("shaftAngle", "Angle (2D)", s.shaftAngle, -180, 180, "Direction towards the light in the image");
    v.real("shaftPitch", "Pitch (3D)", s.shaftPitch, -90, 90, "Height of the light in degrees");
    v.real("shaftYaw", "Yaw (3D)", s.shaftYaw, -180, 180, "0 is behind the scene, 180 behind the camera");
    v.real("shaftLength", "Length", s.shaftLength, 0.01, 2, "Reach of the rays", 0.001, 10);
    v.real("shaftDecay", "Decay", s.shaftDecay, 0, 8, "Loss of light along the rays", 0, 50);
    v.real("shaftSpread", "Spread (2D)", s.shaftSpread, 0, 1, "Widens rays with distance");
    v.real("shaftObstruction", "Obstruction", s.shaftObstruction, 0, 1, "How strongly objects block the rays");
    v.real("shaftProximity", "Source Proximity Limit", s.shaftProximity, 0.01, 1, "Only highlights within this distance of the source cast rays. 1 is no limit");
    v.real("breakup", "Break Up Rays", s.breakup, 0, 1, "Filters rays as if through leaves or clouds");
    v.real("breakupScale", "Break Up Scale", s.breakupScale, 0.1, 4, "Size of the openings", 0.01, 50);
    v.real("breakupSoft", "Break Up Softness", s.breakupSoft, 0, 1, "Edge softness of the openings");
    v.real("breakupSpeed", "Break Up Speed", s.breakupSpeed, 0, 2, "Movement of the openings", 0, 50);
    tintParams(v, "ray", "Ray", s.shaftTint);
    v.end();

    v.group("gVirtual", "Virtual Light", false);
    v.real("virtualLum", "Luminance", s.virtualLum, 0, 10, "A light bulb in the haze, 0 is off", 0, 1000);
    v.real("virtualX", "Position X", s.virtualPos[0], -0.5, 1.5, "Horizontal position in the reference frame, 0 left, 1 right", -20, 20);
    v.real("virtualY", "Position Y", s.virtualPos[1], -0.5, 1.5, "Vertical position in the reference frame, 0 bottom, 1 top", -20, 20);
    v.real("virtualZ", "Depth", s.virtualPos[2], 0, 1.5, "0 nearest, 1 farthest", -5, 20);
    v.real("virtualFalloff", "Falloff", s.virtualFalloff, 0, 4, "How local the light is", 0, 20);
    v.real("virtualSize", "Size", s.virtualSize, 0.002, 0.3, "Size of the light source", 0.002, 2);
    tintParams(v, "virtual", "Light", s.virtualTint);
    v.boolean("markSources", "Mark Sources", s.markSources, "Draws axes at the positions of the virtual and volumetric light");
    v.end();

    v.group("gDust", "Dust", false);
    v.real("dust", "Amount", s.dust, 0, 1, "Floating particles, lit by the scattered light", 0, 5);
    v.real("dustSize", "Size", s.dustSize, 0, 1, "Particle size", 0, 4);
    v.real("dustDensity", "Density", s.dustDensity, 0, 1, "Particles per volume");
    v.real("dustSpeed", "Speed", s.dustSpeed, 0, 3, "Drift speed", 0, 50);
    v.integer("dustSeed", "Seed", s.dustSeed, 0, 1000, "Random variation");
    v.end();

    v.group("gBounds", "Haze Bounds (3D)", false);
    v.boolean("boundsOn", "Limit Haze to Box", s.boundsOn, "Scatters light only inside a box. Check it in the point cloud view");
    v.real("boundsX0", "Left", s.boundsMin[0], -2, 2, "In half scene widths", -20, 20);
    v.real("boundsX1", "Right", s.boundsMax[0], -2, 2, "In half scene widths", -20, 20);
    v.real("boundsY0", "Bottom", s.boundsMin[1], -2, 2, "In half scene heights", -20, 20);
    v.real("boundsY1", "Top", s.boundsMax[1], -2, 2, "In half scene heights", -20, 20);
    v.real("boundsZ0", "Front", s.boundsMin[2], -1, 2, "Distance, 0 camera, 1 farthest surface", -10, 10);
    v.real("boundsZ1", "Back", s.boundsMax[2], -1, 2, "Distance, 0 camera, 1 farthest surface", -10, 10);
    v.real("boundsFeather", "Feather", s.boundsFeather, 0, 0.5, "Soft edge for volumetric light");
    v.end();

    v.group("gCloud", "Point Cloud Viewer", false);
    v.choice("cloudCamera", "View Mode", s.cloudCamera, {"Orbit", "Shot Camera"}, "Look around freely or through the solved camera");
    v.real("tilt", "Tilt", s.tilt, -90, 90, "Degrees");
    v.real("yaw", "Yaw", s.yaw, -180, 180, "Degrees");
    v.real("roll", "Roll", s.roll, -180, 180, "Degrees");
    v.real("panX", "Pan X", s.panX, -1, 1, "Move sideways", -10, 10);
    v.real("panY", "Pan Y", s.panY, -1, 1, "Move up and down", -10, 10);
    v.real("dolly", "Dolly", s.dolly, -2, 4, "Move closer", -4, 8);
    v.choice("cloudColor", "Cloud Colors", s.cloudColor, {"Scene", "Depth", "Light Sources Only"}, "How points are colored");
    v.integer("pointSize", "Point Size", s.pointSize, 1, 10, "Radius of each point");
    v.boolean("showCameras", "Show Cameras", s.showCameras, "Draws the camera path, the current camera is orange");
    v.end();

    v.group("gMore", "More (version " SY_VERSION_LABEL ")", false);
    v.button("unload", "Release Depth Model", "Frees the memory used by the depth network. It loads again when needed");
    v.end();
}

} // namespace sy
