#include "demosaic.h"

#include "librtprocess.h"
#include "rcd_normalized.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <new>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace flash::rawpipeline {
namespace {

// These are the pinned upstream AMaZE defaults.
constexpr int kTileSize = 160;
constexpr int kHalo = 16;
constexpr int kTileStride = kTileSize - 2 * kHalo;
constexpr int kChannels = 3;

int workingDimension(int size) {
    if (size < 2 || size > std::numeric_limits<int>::max() - 2 * kTileSize) {
        throw std::invalid_argument("Invalid AMaZE Bayer image dimension");
    }
    // The outer corner reads coordinate 32. A penultimate tile also writes a complete
    // right/bottom halo on entering the reflection branch. Extend inputs that would put
    // that halo beyond the tile. Reflection keeps the Bayer phase of the added samples.
    if (size <= 2 * kHalo) {
        return std::max(size + kHalo, 2 * kHalo + 1);
    }
    const int tail = size % kTileStride;
    return tail > 0 && tail < kHalo ? size + kHalo : size;
}

int reflectedIndex(int index, int size) {
    const std::int64_t period = 2LL * (size - 1);
    const auto phase = index % period;
    return static_cast<int>(std::min(phase, period - phase));
}

#ifdef _OPENMP
class ScopedDemosaicThreadLimit {
public:
    ScopedDemosaicThreadLimit() : previous_(omp_get_max_threads()) {
        omp_set_num_threads(std::min(previous_, 4));
    }
    ~ScopedDemosaicThreadLimit() {
        omp_set_num_threads(previous_);
    }

    ScopedDemosaicThreadLimit(const ScopedDemosaicThreadLimit&) = delete;
    ScopedDemosaicThreadLimit& operator=(const ScopedDemosaicThreadLimit&) = delete;

private:
    int previous_;
};
#endif

}  // namespace

std::vector<float> demosaicAmaze(const float* mosaic, std::size_t sampleCount, int width, int height,
                               const std::array<int, 4>& cfa, float saturationHeadroom) {
    const int workWidth = workingDimension(width);
    const int workHeight = workingDimension(height);
    const auto pixels = std::uint64_t(width) * height;
    const auto workPixels = std::uint64_t(workWidth) * workHeight;
    if (!mosaic || sampleCount != pixels || workPixels > std::numeric_limits<int>::max() ||
        workPixels > std::vector<float>().max_size() / kChannels || !std::isfinite(saturationHeadroom) ||
        saturationHeadroom < 1.0f) {
        throw std::invalid_argument("Invalid AMaZE mosaic size or saturation headroom");
    }

    std::vector<float> reflectedMosaic;
    const float* raw = mosaic;
    if (workWidth != width) {
        reflectedMosaic.resize(std::size_t(workWidth) * height);
        for (int y = 0; y < height; ++y) {
            const auto* src = raw + std::size_t(y) * width;
            auto* dst = reflectedMosaic.data() + std::size_t(y) * workWidth;
            std::copy_n(src, width, dst);
            for (int x = width; x < workWidth; ++x) {
                dst[x] = src[reflectedIndex(x, width)];
            }
        }
        raw = reflectedMosaic.data();
    }

    std::vector<const float*> rawRows(workHeight);
    std::vector<float*> redRows(workHeight), greenRows(workHeight), blueRows(workHeight);
    // Each output row is first laid out as [red row, green row, blue row].
    std::vector<float> rgb(static_cast<std::size_t>(workPixels) * kChannels);
    for (int y = 0; y < workHeight; ++y) {
        const int rawY = y < height ? y : reflectedIndex(y, height);
        rawRows[y] = raw + std::size_t(rawY) * workWidth;
        redRows[y] = rgb.data() + std::size_t(y) * workWidth * kChannels;
        greenRows[y] = redRows[y] + workWidth;
        blueRows[y] = greenRows[y] + workWidth;
    }

    const unsigned filters[2][2] = {
        {static_cast<unsigned>(cfa[0]), static_cast<unsigned>(cfa[1])},
        {static_cast<unsigned>(cfa[2]), static_cast<unsigned>(cfa[3])},
    };
    const std::function<bool(double)> progress = [](double) { return false; };
    const double inverseHeadroom = 1.0 / saturationHeadroom;
    rpError result;
    {
#ifdef _OPENMP
        const ScopedDemosaicThreadLimit limit;
#endif
        result = amaze_demosaic(workWidth, workHeight, 0, 0, workWidth, workHeight,
                                rawRows.data(), redRows.data(), greenRows.data(), blueRows.data(),
                                filters, progress, inverseHeadroom, 0, 1.0f, 1.0f);
    }
    if (result == RP_MEMORY_ERROR) throw std::bad_alloc();
    if (result == RP_WRONG_CFA) throw std::invalid_argument("AMaZE requires a Bayer RGB pattern");
    if (result != RP_NO_ERROR) throw std::runtime_error("AMaZE demosaic failed");

    // Interleave with one scratch row. If extended, this also compacts each row's valid pixels.
    std::vector<float> interleavedRow(std::size_t(width) * kChannels);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            auto* pixel = interleavedRow.data() + std::size_t(x) * kChannels;
            pixel[0] = redRows[y][x];
            pixel[1] = greenRows[y][x];
            pixel[2] = blueRows[y][x];
        }
        const auto rowOffset = std::size_t(y) * width * kChannels;
        std::copy(interleavedRow.begin(), interleavedRow.end(), rgb.data() + rowOffset);
    }
    rgb.resize(static_cast<std::size_t>(pixels) * kChannels);
    return rgb;
}

std::vector<float> demosaicRcd(const float* mosaic, std::size_t sampleCount, int width, int height,
                              const std::array<int, 4>& cfa, float shadingHeadroom) {
    if (width < 2 || height < 2 || width > std::numeric_limits<int>::max() - kTileSize ||
        height > std::numeric_limits<int>::max() - kTileSize ||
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
