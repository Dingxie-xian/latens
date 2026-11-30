#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace flash::rawpipeline {

struct BayerRaster {
    int width;
    int height;
    int activeX;
    int activeY;
    int activeWidth;
    int activeHeight;
    std::array<int, 4> cfa;              // R=0, G=1, B=2
    std::array<int, 4> shadingChannels;  // R=0, Geven=1, Godd=2, B=3
};

struct ShadingGrid {
    int columns;
    int rows;
    std::vector<float> gains;
};

struct RawPlane {
    const uint8_t* samples;
    size_t bytes;
    int rowStride;
    int pixelStride;
    std::array<float, 4> blackLevels;
    int whiteLevel;
    ShadingGrid shading;
};

struct RawCalibration {
    size_t planeBytes;
    std::array<float, 4> inverseWhiteRange;
    float shadingHeadroom;
};

struct ShadingAxisSample {
    int lower;
    int upper;
    float fraction;
};

struct DevelopedFrame {
    std::vector<float> rgb;
    // Maximum of the pre-shading RAW neighborhood used for HDR weighting.
    std::vector<uint8_t> sensorPeak;
    int saturatedPhotosites;
};

enum class RawDevelopmentBackend {
    Cpu = 0,
    VulkanRaw = 1,
    VulkanAmaze = 2,
    Auto = 3,
    Vulkan = 4,
};

enum class RawDemosaic {
    Amaze = 0,
    Rcd = 1,
};

struct DevelopedBracket {
    std::array<DevelopedFrame, 2> frames;
    RawDevelopmentBackend backend;
};

struct SingleDevelopTimings {
    double prepareMs = 0;
    double highlightMs = 0;
    double shadingMs = 0;
    double demosaicMs = 0;
    double transferMs = 0;
};

struct SingleBayerVulkan {
    // The diagnostic entry point can return Bayer. Processing options return interleaved RGB.
    std::vector<float> samples;
    float headroom = 1;
    int saturatedPhotosites = 0;
};

struct SingleDevelopedFrame {
    std::vector<float> rgb;
    int saturatedPhotosites;
    RawDevelopmentBackend backend;
};

RawCalibration validateRawPlane(const RawPlane& raw, const BayerRaster& raster);
ShadingAxisSample shadingSample(int pixel, int activeSize, int mapSize);
std::vector<float> demosaicCpu(
    RawDemosaic demosaic, const float* mosaic, const BayerRaster& raster, float shadingHeadroom
);
std::vector<float> developMergedBayer(std::vector<float>& mosaic, const BayerRaster& raster,
                                     const ShadingGrid& shading, float maxBayerSample);
DevelopedFrame developRaw(const RawPlane& raw, const BayerRaster& raster, RawDemosaic demosaic = RawDemosaic::Rcd);
DevelopedBracket developRawPair(
    const RawPlane& reference, const RawPlane& highlight, const BayerRaster& raster, RawDevelopmentBackend backend,
    RawDemosaic demosaic = RawDemosaic::Rcd
);
SingleDevelopedFrame developSingleRaw(
    const RawPlane& raw, const BayerRaster& raster, const std::array<float, 3>& whiteBalance,
    RawDevelopmentBackend backend, bool highlights, SingleDevelopTimings& timings
);

} // namespace flash::rawpipeline
