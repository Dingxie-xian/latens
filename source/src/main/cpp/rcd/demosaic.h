#pragma once

#include <array>
#include <cstddef>
#include <vector>

namespace flash::rawpipeline {

// The mosaic is linear, black subtracted and normalized. CFA entries are R=0, G=1, B=2
// in row order from the top left. Headroom is 1 without shading gains and at least 1 otherwise.
// Returns interleaved camera RGB without white balance and retains values above sensor white.
std::vector<float> demosaicRcd(const float* mosaic, std::size_t sampleCount, int width, int height,
                              const std::array<int, 4>& cfa, float shadingHeadroom);

}  // namespace flash::rawpipeline
