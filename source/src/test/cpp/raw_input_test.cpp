#include "raw_input.h"

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using namespace flash::burst;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void expectInvalid(const RawPlaneView& raw, const BayerGeometry& geometry) {
    try {
        validateRawInput(raw, geometry);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("An invalid RAW plane was accepted.");
}

void testPlane(int rowStride, int pixelStride, int white, float exposureScale) {
    const BayerGeometry geometry{3, 3, 1, 3, {0, 1, 1, 2}};
    const int prefix = 11;
    const int bytes = 2 * rowStride + 2 * pixelStride + 2;
    const std::array<float, 4> black{64.f, 77.f, 91.f, 103.f};
    const std::array<int, 9> codes{62, 305, white, 222, 444, 650, white - 1, 111, 225};
    std::vector<uint8_t> buffer(prefix + bytes + 7, 0xEA);
    for (int y = 0; y < 3; ++y) {
        for (int x = 0; x < 3; ++x) {
            const int sample = codes[y * 3 + x];
            const auto start = prefix + y * rowStride + x * pixelStride;
            buffer[start] = uint8_t(sample & 255);
            buffer[start + 1] = uint8_t(sample >> 8);
        }
    }
    const auto saved = buffer;
    const RawPlaneView raw{buffer.data() + prefix, size_t(bytes), rowStride, pixelStride,
                           black, white, 6'324'000, 800};
    std::array<float, 16> sites{};
    std::array<uint8_t, 4> mask{};
    const auto saturated = unpackRawSites(raw, geometry, 900.f, exposureScale, sites.data(), mask.data(), 2);
    require(saturated == 1, "Hard saturation count included a near-white value or repeated padding.");
    require(mask == std::array<uint8_t, 4>{0, 1, 1, 0}, "Near-white flags were not kept by phase.");
    const std::array<int, 16> source{0, 1, 3, 4, 2, 1, 5, 4, 6, 7, 3, 4, 8, 7, 5, 4};
    for (size_t i = 0; i < sites.size(); ++i) {
        const float level = black[i % 4];
        const float expected = (codes[source[i]] - level) / (white - level) * 900.f * exposureScale;
        require(std::abs(sites[i] - expected) < 0.0002f, "RAW phase, stride, black level or unit is wrong.");
    }
    require(buffer == saved, "Borrowed Camera2 data was modified.");

    auto invalid = raw;
    --invalid.bytes;
    expectInvalid(invalid, geometry);
    invalid = raw;
    invalid.rowStride = 2 * pixelStride + 1;
    expectInvalid(invalid, geometry);
    invalid = raw;
    invalid.black[3] = float(white);
    expectInvalid(invalid, geometry);
    invalid = raw;
    invalid.exposureNs = 0;
    expectInvalid(invalid, geometry);
    expectInvalid(raw, {3, 3, 0, 0, {0, 2, 1, 1}});
}

} // namespace

int main() {
    try {
        const std::array<int, 4> rggb{0, 1, 1, 2};
        require(BayerGeometry{3, 3, 0, 0, rggb}.cropCfa() == rggb, "Wrong even phase.");
        require(BayerGeometry{3, 3, 1, 0, rggb}.cropCfa() == std::array<int, 4>{1, 0, 2, 1}, "Wrong X phase.");
        require(BayerGeometry{3, 3, 0, 1, rggb}.cropCfa() == std::array<int, 4>{1, 2, 0, 1}, "Wrong Y phase.");
        require(BayerGeometry{3, 3, 1, 1, rggb}.cropCfa() == std::array<int, 4>{2, 1, 1, 0}, "Wrong XY phase.");
        testPlane(9, 2, 1023, 1.f);
        testPlane(17, 3, 1200, 0.5f);
        std::cout << "RAW input: crop CFA, odd extent, per-site black, two whites/strides, clipping and bounds passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
