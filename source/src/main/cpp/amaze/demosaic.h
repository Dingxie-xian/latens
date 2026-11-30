#pragma once

#include <array>
#include <cstddef>
#include <vector>

namespace flash::rawpipeline {

// The mosaic is linear, black subtracted and normalized. CFA entries are R=0, G=1, B=2
// in row order from the top left. Headroom is 1 without shading gains and at least 1 otherwise.
// Returns interleaved camera RGB in the same linear scale, with no clamp or white balance.
std::vector<float> demosaicAmaze(const float* mosaic, std::size_t sampleCount, int width, int height,
                               const std::array<int, 4>& cfa, float saturationHeadroom);

// Same linear Bayer and output format as AMaZE. RCD keeps the measured samples and
// limits negative interpolated channels to zero. Values above sensor white are retained.
std::vector<float> demosaicRcd(const float* mosaic, std::size_t sampleCount, int width, int height,
                              const std::array<int, 4>& cfa, float shadingHeadroom);

}  // namespace flash::rawpipeline
