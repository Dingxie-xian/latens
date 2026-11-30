#include "demosaic.h"

#include "librtprocess.h"
#include "rcd_normalized.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace flash::rawpipeline {
namespace {

constexpr int kChannels = 3;
constexpr int kDimensionMargin = 160;

} // namespace

std::vector<float> demosaicRcd(const float* mosaic, std::size_t sampleCount, int width, int height,
                              const std::array<int, 4>& cfa, float shadingHeadroom) {
    if (width < 2 || height < 2 || width > std::numeric_limits<int>::max() - kDimensionMargin ||
        height > std::numeric_limits<int>::max() - kDimensionMargin ||
        !std::isfinite(shadingHeadroom) || shadingHeadroom < 1.0f) {
        throw std::invalid_argument("Invalid RCD Bayer dimensions or shading headroom");
    }
    const auto pixels = std::uint64_t(width) * height;
    if (!mosaic || sampleCount != pixels || pixels > std::vector<float>().max_size() / kChannels) {
        throw std::invalid_argument("Invalid RCD Bayer buffer");
    }
    const unsigned filters[2][2] = {
        {static_cast<unsigned>(cfa[0]), static_cast<unsigned>(cfa[1])},
        {static_cast<unsigned>(cfa[2]), static_cast<unsigned>(cfa[3])},
    };
    std::vector<float> rgb(static_cast<std::size_t>(pixels) * kChannels);
    const auto result = librtprocess::rcd_demosaic_normalized(
        width, height, mosaic, rgb.data(), filters, shadingHeadroom);
    if (result == RP_WRONG_CFA) throw std::invalid_argument("RCD requires a Bayer RGB pattern");
    if (result != RP_NO_ERROR) throw std::runtime_error("RCD demosaic failed");
    return rgb;
}

}  // namespace flash::rawpipeline
