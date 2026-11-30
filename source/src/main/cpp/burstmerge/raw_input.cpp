#include "raw_input.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace flash::burst {

std::array<int, 4> BayerGeometry::cropCfa() const noexcept {
    const int offset = (sensorY & 1) * 2 + (sensorX & 1);
    return {sensorCfa[offset], sensorCfa[offset ^ 1], sensorCfa[offset ^ 2], sensorCfa[offset ^ 3]};
}

void validateRawInput(const RawPlaneView& frame, const BayerGeometry& geometry) {
    const auto& cfa = geometry.sensorCfa;
    const auto red = std::find(cfa.begin(), cfa.end(), 0);
    if (geometry.width < 2 || geometry.height < 2 || geometry.sensorX < 0 || geometry.sensorY < 0 ||
        red == cfa.end() || cfa[(red - cfa.begin()) ^ 3] != 2 ||
        std::count(cfa.begin(), cfa.end(), 1) != 2) {
        throw std::invalid_argument("Expected a valid standard Bayer crop.");
    }
    const auto count = uint64_t(geometry.phaseWidth()) * geometry.phaseHeight() * 4;
    if (count > std::numeric_limits<int32_t>::max() / sizeof(float)) {
        throw std::invalid_argument("Bayer dimensions exceed the native float buffer limit.");
    }
    if (!frame.data || frame.pixelStride < 2 || frame.rowStride < 2) {
        throw std::invalid_argument("Invalid borrowed RAW16 plane or stride.");
    }
    const uint64_t rowBytes = uint64_t(geometry.width - 1) * frame.pixelStride + 2;
    const uint64_t required = uint64_t(geometry.height - 1) * frame.rowStride + rowBytes;
    if (rowBytes > uint64_t(frame.rowStride) || required > frame.bytes) {
        throw std::invalid_argument("RAW16 plane does not cover the final crop pixel.");
    }
    if (frame.exposureNs <= 0 || frame.iso <= 0 || frame.white < 1 || frame.white > 65535 ||
        !std::all_of(frame.black.begin(), frame.black.end(), [&](float level) {
            return std::isfinite(level) && level >= 0.0f && level < frame.white;
        })) {
        throw std::invalid_argument("Invalid RAW16 exposure or black/white calibration.");
    }
}

uint32_t unpackRawSites(const RawPlaneView& frame, const BayerGeometry& geometry,
                        float codeRange, float exposureScale, float* sites,
                        uint8_t* nearWhite, int threads) {
    validateRawInput(frame, geometry);
    if (!sites || !std::isfinite(codeRange) || codeRange <= 0.f ||
        !std::isfinite(exposureScale) || exposureScale <= 0.f || threads < 1) {
        throw std::invalid_argument("Invalid Bayer destination or calibration scale.");
    }
    std::array<float, 4> scale{};
    std::array<float, 4> clip{};
    for (int site = 0; site < 4; ++site) {
        const float range = frame.white - frame.black[site];
        scale[site] = codeRange * exposureScale / range;
        clip[site] = frame.black[site] + (0.98f * range);
    }
    const int width = geometry.phaseWidth();
    const int height = geometry.phaseHeight();
    const int lastOddX = 2 * (geometry.width / 2) - 1;
    const int lastOddY = 2 * (geometry.height / 2) - 1;
    uint32_t saturated = 0;
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(+:saturated) if(height >= 32)
    for (int y = 0; y < height; ++y) {
        const int y0 = 2 * y;
        const int y1 = std::min(y0 + 1, lastOddY);
        const auto* row0 = frame.data + size_t(y0) * frame.rowStride;
        const auto* row1 = frame.data + size_t(y1) * frame.rowStride;
        for (int x = 0; x < width; ++x) {
            const int x0 = 2 * x;
            const int x1 = std::min(x0 + 1, lastOddX);
            const size_t offsets[2]{size_t(x0) * frame.pixelStride, size_t(x1) * frame.pixelStride};
            const uint8_t* rows[2]{row0, row1};
            const size_t cell = size_t(y) * width + x;
            uint8_t mask = 0;
            for (int site = 0; site < 4; ++site) {
                const auto* pixel = rows[site >> 1] + offsets[site & 1];
                const int code = pixel[0] | (int(pixel[1]) << 8);
                sites[cell * 4 + site] = (float(code) - frame.black[site]) * scale[site];
                if (code >= clip[site]) mask |= uint8_t(1u << site);
                if (code >= frame.white && (!(site & 1) || x1 > x0) && (!(site & 2) || y1 > y0)) {
                    ++saturated;
                }
            }
            if (nearWhite) nearWhite[cell] = mask;
        }
    }
    return saturated;
}

} // namespace flash::burst
