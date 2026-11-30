#pragma once

#include "../raw_develop.h"

namespace flash::rawpipeline {

enum class SingleVulkanOutput { Bayer, CpuRcd, GpuRcd };

SingleBayerVulkan developSingleVulkan(const RawPlane& raw, const BayerRaster& raster,
    const std::array<float, 3>& whiteBalance, bool highlights, SingleVulkanOutput output, SingleDevelopTimings& timings);

} // namespace flash::rawpipeline
