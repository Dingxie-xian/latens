// SPDX-License-Identifier: GPL-3.0-only
// CPU adaptation of the FILCamera opposed-channel Vulkan passes in vendor/filcamera.
// Algorithm reference: darktable opposed.c by garagecoder, Iain (G'MIC), and Jens Hannoschwalm.
#include "fil_highlights.h"

#include "raw_parallel.h"
#include <algorithm>
#include <cmath>
#include <memory>

namespace flash::rawpipeline {
namespace {

constexpr int kCell = 3;
constexpr int kRadius = 3;
constexpr int kStatisticsPartitions = 4;

int site(int x, int y) {
    return (y & 1) * 2 + (x & 1);
}

int mirror(int pos, int size) {
    return pos < 0 ? -pos : (pos >= size ? 2 * size - 2 - pos : pos);
}

float opposing(const float* bayer, const BayerRaster& raster, int x, int y, int color) {
    std::array<float, 3> sums{};
    std::array<int, 3> counts{};
    const int columns[]{mirror(x - 1, raster.width), x, mirror(x + 1, raster.width)};
    for (int dy = -1; dy <= 1; ++dy) {
        const int yy = mirror(y + dy, raster.height);
        const auto* row = bayer + size_t(yy) * raster.width;
        for (const int xx : columns) {
            const int neighbor = raster.cfa[site(xx, yy)];
            sums[neighbor] += row[xx];
            ++counts[neighbor];
        }
    }
    const int first = color == 0 ? 1 : 0;
    const int second = color == 2 ? 1 : 2;
    const float a = std::pow(std::max(sums[first] / counts[first], 0.0f), 1.0f / 3.0f);
    const float b = std::pow(std::max(sums[second] / counts[second], 0.0f), 1.0f / 3.0f);
    const float mean = 0.5f * (a + b);
    return mean * mean * mean;
}

} // namespace

void reconstructFilHighlights(float* bayer, const BayerRaster& raster,
                              const std::array<float, 3>& clip) {
    const int width = raster.width;
    const int height = raster.height;
    [[maybe_unused]] const int workers = rawWorkers(size_t(width) * height);
    const int maskWidth = (width + kCell - 1) / kCell;
    const int maskHeight = (height + kCell - 1) / kCell;
    std::vector<uint8_t> mask(size_t(maskWidth) * maskHeight);
    std::vector<uint8_t> horizontal(mask.size());
    std::vector<uint8_t> expanded(mask.size());

    #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (int y = 0; y < maskHeight; ++y) {
        for (int x = 0; x < maskWidth; ++x) {
            uint8_t colors = 0;
            for (int py = y * kCell; py < std::min((y + 1) * kCell, height); ++py) {
                for (int px = x * kCell; px < std::min((x + 1) * kCell, width); ++px) {
                    const int color = raster.cfa[site(px, py)];
                    if (bayer[size_t(py) * width + px] >= clip[color]) colors |= 1u << color;
                }
            }
            mask[size_t(y) * maskWidth + x] = colors;
        }
    }
    #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (int y = 0; y < maskHeight; ++y) {
        for (int x = 0; x < maskWidth; ++x) {
            uint8_t colors = 0;
            for (int xx = std::max(0, x - kRadius); xx <= std::min(maskWidth - 1, x + kRadius); ++xx) {
                colors |= mask[size_t(y) * maskWidth + xx];
            }
            horizontal[size_t(y) * maskWidth + x] = colors;
        }
    }
    #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (int y = 0; y < maskHeight; ++y) {
        for (int x = 0; x < maskWidth; ++x) {
            uint8_t colors = 0;
            for (int yy = std::max(0, y - kRadius); yy <= std::min(maskHeight - 1, y + kRadius); ++yy) {
                colors |= horizontal[size_t(yy) * maskWidth + x];
            }
            expanded[size_t(y) * maskWidth + x] = colors;
        }
    }

    struct Statistics {
        std::array<double, 3> sums{};
        std::array<int, 3> counts{};
    };
    // Keep the original four row partitions and reduction order, independently
    // of how many workers execute them.
    std::array<Statistics, kStatisticsPartitions> partial{};
    #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (int partition = 0; partition < kStatisticsPartitions; ++partition) {
        const int blockRows = height / kStatisticsPartitions;
        const int extraRows = height % kStatisticsPartitions;
        const int start = partition * blockRows + std::min(partition, extraRows);
        const int end = start + blockRows + (partition < extraRows);
        Statistics local;
        for (int y = start; y < end; ++y) {
            const auto* active = expanded.data() + size_t(y / kCell) * maskWidth;
            const auto* row = bayer + size_t(y) * width;
            for (int tile = 0; tile < maskWidth; ++tile) {
                const uint8_t colors = active[tile];
                if (!colors) continue;
                for (int x = tile * kCell; x < std::min((tile + 1) * kCell, width); ++x) {
                    const int color = raster.cfa[site(x, y)];
                    if ((colors & (1u << color)) && row[x] < clip[color] && row[x] > 0.2f * clip[color]) {
                        local.sums[color] += row[x] - opposing(bayer, raster, x, y, color);
                        ++local.counts[color];
                    }
                }
            }
        }
        partial[partition] = local;
    }
    std::array<float, 3> offsets{};
    for (int color = 0; color < 3; ++color) {
        double sum = 0;
        int count = 0;
        for (const auto& worker : partial) {
            sum += worker.sums[color];
            count += worker.counts[color];
        }
        if (count > 100) offsets[color] = static_cast<float>(sum / count);
    }

    // Keep the original neighborhood immutable until all clipped samples are evaluated.
    std::unique_ptr<float[]> recovered(new float[size_t(width) * height]);
    #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (int y = 0; y < height; ++y) {
        const size_t row = size_t(y) * width;
        const auto* clipped = mask.data() + size_t(y / kCell) * maskWidth;
        for (int tile = 0; tile < maskWidth; ++tile) {
            if (!clipped[tile]) continue;
            for (int x = tile * kCell; x < std::min((tile + 1) * kCell, width); ++x) {
                const int color = raster.cfa[site(x, y)];
                const float value = bayer[row + x];
                if (value >= clip[color]) {
                    recovered[row + x] = std::max(value, opposing(bayer, raster, x, y, color) + offsets[color]);
                }
            }
        }
    }
    #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (int y = 0; y < height; ++y) {
        const size_t row = size_t(y) * width;
        const auto* clipped = mask.data() + size_t(y / kCell) * maskWidth;
        for (int tile = 0; tile < maskWidth; ++tile) {
            if (!clipped[tile]) continue;
            for (int x = tile * kCell; x < std::min((tile + 1) * kCell, width); ++x) {
                if (bayer[row + x] >= clip[raster.cfa[site(x, y)]]) bayer[row + x] = recovered[row + x];
            }
        }
    }
}

} // namespace flash::rawpipeline
