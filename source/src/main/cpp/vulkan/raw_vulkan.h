#pragma once

#include "../raw_develop.h"

namespace flash::rawpipeline {

std::array<DevelopedFrame, 2> developRawPairVulkan(
    const RawPlane& reference, const RawPlane& highlight, const BayerRaster& raster, RawDemosaic demosaic,
    bool gpuDemosaic
);

enum class SingleVulkanOutput { Bayer, CpuRcd, GpuRcd };

SingleBayerVulkan developSingleVulkan(const RawPlane& raw, const BayerRaster& raster,
    const std::array<float, 3>& whiteBalance, bool highlights, SingleVulkanOutput output, SingleDevelopTimings& timings);

} // namespace flash::rawpipeline
