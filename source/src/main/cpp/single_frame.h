#pragma once

#include "raw_develop.h"

namespace flash::rawpipeline {

struct SingleFrameTimings {
    SingleDevelopTimings development;
    double denoiseMs = 0;
    double colorMs = 0;
};

SingleDevelopedFrame processSingleFrame(
    const RawPlane& raw, const BayerRaster& raster, const std::array<float, 3>& whiteBalance,
    const std::array<float, 9>& matrix, float iso, RawDevelopmentBackend backend, bool highlights,
    SingleFrameTimings& timings
);

} // namespace flash::rawpipeline
