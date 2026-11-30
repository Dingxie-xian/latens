// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <vector>

namespace flash::rawpipeline {

struct HdrFrameView {
    const std::vector<float>& rgb;     // Unbalanced scene-linear camera RGB, interleaved.
    const std::vector<uint8_t>& peak;  // Pre-shading Bayer footprint maxima; 255 is sensor white.
    double exposureSeconds;
    float iso;
    float aperture;
};

enum class HdrAddResult {
    Added = 0,
    InsufficientOverlap = 1,
    InsufficientDetail = 2,
    LowCorrelation = 3,
    ExcessiveMotion = 4,
    NoConsistentPixels = 5,
};

// Output is unbounded camera RGB in reference exposure units. It may alias reference.rgb
// to merge in place. If registration fails, output contains the reference image.
[[nodiscard]] HdrAddResult mergeHdrPair(int width, int height, const HdrFrameView& reference,
                                       const HdrFrameView& source, bool align, bool rejectMotion,
                                       std::vector<float>& output);

}  // namespace flash::rawpipeline
