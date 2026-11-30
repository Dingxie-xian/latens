#pragma once

#include "raw_input.h"

#include <optional>
#include <vector>

namespace flash::burst {

struct SensorNoise {
    double shot;
    double read;
};

struct RawFrameView {
    RawPlaneView plane;
    std::optional<std::array<SensorNoise, 4>> noise; // Crop order, variance of normalized RAW.
    std::array<float, 3> colorGains{1.f, 1.f, 1.f}; // Camera2 R/G/B, for upstream highlight recovery.
};

struct MergeOptions {
    int maxThreads = 4;
    bool recoverHighlights = true;
    bool rejectSensorFootprints = true; // Disable only for upstream comparisons.
};

enum class MergeStage : size_t { Unpack, Highlights, Align, Warp, Noise, Spatial, Bayer, Count };

struct MergeDiagnostics {
    std::array<double, size_t(MergeStage::Count)> ms{};
    std::array<uint32_t, 2> saturated{}; // In input order, before gain or repair.
    uint32_t clippedCells = 0;
    uint32_t outsideCells = 0;
    uint32_t contributingCells = 0;
    int globalX = 0;
    int globalY = 0;
    float alignmentConfidence = 0.f;
    uint32_t tilesX = 0;
    uint32_t tilesY = 0;
    std::vector<int16_t> tileX; // A positive shift samples the comparison at x - shift.
    std::vector<int16_t> tileY; // Global and tile shifts are in CFA cells (2 sensor pixels).
    float measuredNoise = 0.f;
    float sensorNoise = 0.f;
    float noiseFloor = 0.f; // All noise values are in internal reference code units.
    float minSample = 0.f;
    float maxSample = 0.f;
};

struct MergedBayer {
    BayerGeometry geometry;
    int referenceIndex;
    int64_t referenceExposureNs;
    int iso;
    std::vector<float> samples; // Owned, tightly packed in sensor order. Black=0, short white=1.
    MergeDiagnostics diagnostics;
};

// Synchronous. Input planes are borrowed only until return; samples retain signed headroom.
MergedBayer mergeRawPair(const std::array<RawFrameView, 2>& frames, const BayerGeometry& geometry,
                        const MergeOptions& options = {});

} // namespace flash::burst
