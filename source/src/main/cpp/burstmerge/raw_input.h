#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace flash::burst {

struct BayerGeometry {
    int width;
    int height;
    int sensorX;
    int sensorY;
    std::array<int, 4> sensorCfa; // R=0, G=1, B=2 at the full sensor origin.

    int phaseWidth() const noexcept { return width / 2 + width % 2; }
    int phaseHeight() const noexcept { return height / 2 + height % 2; }
    std::array<int, 4> cropCfa() const noexcept;
};

// Bytes start at the first crop pixel. The caller keeps the camera Image alive during the call.
struct RawPlaneView {
    const uint8_t* data;
    size_t bytes;
    int rowStride;
    int pixelStride;
    std::array<float, 4> black; // Row-major CFA sites at the crop origin.
    int white;
    int64_t exposureNs;
    int iso;
};

void validateRawInput(const RawPlaneView& frame, const BayerGeometry& geometry);

// Writes four interleaved position channels at half resolution, with signed black-subtracted
// samples in common code units. A partial CFA cell repeats the nearest sample of its own phase.
// The optional byte per cell holds the four near-white bits in the original sensor domain.
// Caller supplies phaseWidth * phaseHeight * 4 floats and phaseWidth * phaseHeight mask bytes.
uint32_t unpackRawSites(const RawPlaneView& frame, const BayerGeometry& geometry,
                        float codeRange, float exposureScale, float* sites,
                        uint8_t* nearWhite, int threads);

} // namespace flash::burst
