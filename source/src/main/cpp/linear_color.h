#pragma once

#include <array>

namespace flash::rawpipeline {

inline void transformLinearRgb(float* rgb, const std::array<float, 9>& matrix) {
    const float r = rgb[0];
    const float g = rgb[1];
    const float b = rgb[2];
    rgb[0] = matrix[0] * r + matrix[1] * g + matrix[2] * b;
    rgb[1] = matrix[3] * r + matrix[4] * g + matrix[5] * b;
    rgb[2] = matrix[6] * r + matrix[7] * g + matrix[8] * b;
}

} // namespace flash::rawpipeline
