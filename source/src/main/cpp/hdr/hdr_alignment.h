// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "hdr_merge.h"
#include <array>
#include <utility>

namespace flash::rawpipeline::hdr {

using Matrix = std::array<std::array<double, 3>, 3>;
constexpr Matrix identity{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};

struct Alignment {
    Matrix matrix = identity;

    std::pair<float, float> map(float x, float y) const;
    double areaScale(double x, double y) const;
};

struct Registration {
    Alignment alignment;
    float gain = 1.0f;
    HdrAddResult status = HdrAddResult::Added;
};

constexpr float normalizePeak(uint8_t value) {
    return value * (1.0f / 255.0f);
}

inline float luminance(const float* rgb) {
    return (rgb[0] + 2.f * rgb[1] + rgb[2]) * 0.25f;
}

struct LuminanceLevel {
    int width;
    int height;
    std::vector<float> values;
};

struct LuminanceSample {
    float x;
    float y;
    float value;
};

class AlignmentReference {
public:
    AlignmentReference(int width, int height, const HdrFrameView& reference);
    Registration align(const HdrFrameView& source, float exposure) const;

private:
    int width_;
    int height_;
    std::vector<std::pair<int, int>> levelSizes_;
    std::vector<std::vector<LuminanceSample>> samples_;
};

}  // namespace flash::rawpipeline::hdr
