#include "raw_develop.h"

#include "raw_parallel.h"
#include "amaze/demosaic.h"
#include "fil_highlights.h"
#include "raw_trace.h"
#include "vulkan/raw_vulkan.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>

#if defined(__aarch64__) && defined(__ARM_NEON) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#include <arm_neon.h>
#define RAWPIPELINE_NEON_RAW16 1
#endif

namespace flash::rawpipeline {

ShadingAxisSample shadingSample(int pixel, int activeSize, int mapSize) {
    const float position = static_cast<float>(pixel) * (mapSize - 1) / (activeSize - 1);
    const int lower = static_cast<int>(position);
    return {lower, std::min(lower + 1, mapSize - 1), position - lower};
}

namespace {

float interpolate(float a, float b, float fraction) {
    return a + (b - a) * fraction;
}

std::vector<ShadingAxisSample> shadingColumns(const BayerRaster& raster, const ShadingGrid& grid) {
    if (grid.gains.empty()) return {};
    std::vector<ShadingAxisSample> columns(raster.width);
    for (int x = 0; x < raster.width; ++x) {
        columns[x] = shadingSample(x + raster.activeX, raster.activeWidth, grid.columns);
    }
    return columns;
}

struct ShadingRow {
    const float* top = nullptr;
    const float* bottom = nullptr;
    float fraction = 0.0f;

    float gain(ShadingAxisSample column, int channel) const {
        const size_t left = size_t(column.lower) * 4 + channel;
        const size_t right = size_t(column.upper) * 4 + channel;
        const float a = interpolate(top[left], top[right], column.fraction);
        const float b = interpolate(bottom[left], bottom[right], column.fraction);
        return interpolate(a, b, fraction);
    }
};

ShadingRow shadingRow(int y, const BayerRaster& raster, const ShadingGrid& grid) {
    const auto rows = shadingSample(y + raster.activeY, raster.activeHeight, grid.rows);
    return {grid.gains.data() + size_t(rows.lower) * grid.columns * 4,
            grid.gains.data() + size_t(rows.upper) * grid.columns * 4, rows.fraction};
}

void applyShading(float* mosaic, const BayerRaster& raster, const ShadingGrid& grid) {
    if (grid.gains.empty()) return;
    const auto columns = shadingColumns(raster, grid);
    #pragma omp parallel for schedule(static) num_threads(4)
    for (int y = 0; y < raster.height; ++y) {
        const auto shading = shadingRow(y, raster, grid);
        auto* line = mosaic + size_t(y) * raster.width;
        for (int x = 0; x < raster.width; ++x) {
            const int channel = raster.shadingChannels[((y & 1) << 1) | (x & 1)];
            line[x] *= shading.gain(columns[x], channel);
        }
    }
}

float finishSingleBayer(float* mosaic, const BayerRaster& raster, const ShadingGrid& grid,
                        const std::array<float, 3>& whiteBalance, bool undoBalance) {
    const auto columns = shadingColumns(raster, grid);
    const bool shade = !columns.empty();
    float maxBayer = 1.0f;
    [[maybe_unused]] const int workers = rawWorkers(size_t(raster.width) * raster.height);
    #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1) reduction(max:maxBayer)
    for (int y = 0; y < raster.height; ++y) {
        const ShadingRow shading = shade ? shadingRow(y, raster, grid) : ShadingRow{};
        const int firstSite = (y & 1) * 2;
        const std::array gains{whiteBalance[raster.cfa[firstSite]], whiteBalance[raster.cfa[firstSite + 1]]};
        auto* row = mosaic + size_t(y) * raster.width;
        for (int x = 0; x < raster.width; ++x) {
            const int phase = x & 1;
            const float restored = undoBalance ? row[x] / gains[phase] : row[x];
            // RCD headroom uses the maximum before lens gain.
            maxBayer = std::max(maxBayer, restored);
            if (shade) row[x] = restored * shading.gain(columns[x], raster.shadingChannels[firstSite + phase]);
            else if (undoBalance) row[x] = restored;
        }
    }
    return maxBayer;
}

float shadingHeadroom(const ShadingGrid& grid) {
    if (grid.gains.empty()) return 1.0f;
    if (grid.columns <= 0 || grid.rows <= 0 || grid.gains.size() != size_t(grid.columns) * grid.rows * 4 ||
        !std::all_of(grid.gains.begin(), grid.gains.end(), [](float gain) {
            return std::isfinite(gain) && gain >= 1.0f;
        })) {
        throw std::invalid_argument("Invalid Camera2 lens shading map.");
    }
    return *std::max_element(grid.gains.begin(), grid.gains.end());
}

// CalibRaw uses a radius of three sensor pixels for a Bayer demosaic footprint.
void expandSensorPeak(std::vector<uint8_t>& peak, int width, int height) {
    constexpr int radius = 3;
    std::vector<uint8_t> horizontal(peak.size());
    #pragma omp parallel for schedule(static) num_threads(4)
    for (int y = 0; y < height; ++y) {
        const size_t row = size_t(y) * width;
        for (int x = 0; x < width; ++x) {
            const int left = std::max(0, x - radius);
            const int right = std::min(width - 1, x + radius);
            uint8_t maximum = 0;
            for (int k = left; k <= right; ++k) maximum = std::max(maximum, peak[row + k]);
            horizontal[row + x] = maximum;
        }
    }
    #pragma omp parallel for schedule(static) num_threads(4)
    for (int y = 0; y < height; ++y) {
        const int top = std::max(0, y - radius);
        const int bottom = std::min(height - 1, y + radius);
        for (int x = 0; x < width; ++x) {
            uint8_t maximum = 0;
            for (int k = top; k <= bottom; ++k) maximum = std::max(maximum, horizontal[size_t(k) * width + x]);
            peak[size_t(y) * width + x] = maximum;
        }
    }
}

struct RowCalibration {
    std::array<float, 2> black;
    std::array<float, 2> inverse;
    std::array<float, 2> gain;
    std::array<float, 2> clip;
    uint16_t white;
};

void prepareSingleRow(const uint8_t* source, float* output, int width, int pixelStride,
                      const RowCalibration& row, bool highlights, int& saturated, int& candidates) {
    int x = 0;
#ifdef RAWPIPELINE_NEON_RAW16
    if (pixelStride == 2 && width >= 8) {
        const auto alternating = [](const std::array<float, 2>& values) {
            const auto pair = vld1_f32(values.data());
            return vcombine_f32(pair, pair);
        };
        const auto black = alternating(row.black);
        const auto inverse = alternating(row.inverse);
        const auto gain = alternating(row.gain);
        const auto clip = alternating(row.clip);
        const auto white = vdupq_n_u16(row.white);
        const auto convert = [&](uint16x4_t codes) {
            const auto code = vcvtq_f32_u32(vmovl_u16(codes));
            const auto normalized = vmaxq_f32(vdupq_n_f32(0), vmulq_f32(vsubq_f32(code, black), inverse));
            return highlights ? vmulq_f32(normalized, gain) : normalized;
        };
        for (; x <= width - 8; x += 8) {
            const auto raw = vreinterpretq_u16_u8(vld1q_u8(source + size_t(x) * 2));
            const auto first = convert(vget_low_u16(raw));
            const auto second = convert(vget_high_u16(raw));
            vst1q_f32(output + x, first);
            vst1q_f32(output + x + 4, second);
            saturated += vaddvq_u16(vshrq_n_u16(vcgeq_u16(raw, white), 15));
            if (highlights && !candidates) {
                candidates = vmaxvq_u32(vorrq_u32(vcgeq_f32(first, clip), vcgeq_f32(second, clip))) != 0;
            }
        }
    }
#endif
    for (; x < width; ++x) {
        const auto* sample = source + size_t(x) * pixelStride;
        const int code = int(sample[0]) | (int(sample[1]) << 8);
        const int lane = x & 1;
        const float normalized = std::max(0.0f, (code - row.black[lane]) * row.inverse[lane]);
        const float value = highlights ? normalized * row.gain[lane] : normalized;
        output[x] = value;
        saturated += code >= row.white;
        candidates |= highlights && value >= row.clip[lane];
    }
}

SingleDevelopedFrame developSingleCpu(
    const RawPlane& raw, const BayerRaster& raster, const std::array<float, 3>& whiteBalance,
    bool highlights, SingleDevelopTimings& timings
) {
    const auto calibration = validateRawPlane(raw, raster);
    const auto prepareStarted = PipelineClock::now();
    const int width = raster.width;
    const int height = raster.height;
    [[maybe_unused]] const int workers = rawWorkers(size_t(width) * height);
    const std::array<float, 3> clip{0.987f * whiteBalance[0], 0.987f * whiteBalance[1], 0.987f * whiteBalance[2]};
    std::unique_ptr<float[]> mosaic;
    int saturated = 0;
    int candidates = 0;
    {
        TraceSection trace("Flash FIL CPU prepare");
        // Every sample is written below. Avoid clearing a whole float Bayer image first.
        mosaic.reset(new float[size_t(width) * height]);
        #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1) reduction(+:saturated) reduction(|:candidates)
        for (int y = 0; y < height; ++y) {
            const auto* sourceRow = raw.samples + size_t(y) * raw.rowStride;
            const int site = (y & 1) * 2;
            const int even = raster.cfa[site];
            const int odd = raster.cfa[site + 1];
            const RowCalibration row{
                {raw.blackLevels[site], raw.blackLevels[site + 1]},
                {calibration.inverseWhiteRange[site], calibration.inverseWhiteRange[site + 1]},
                {whiteBalance[even], whiteBalance[odd]}, {clip[even], clip[odd]}, uint16_t(raw.whiteLevel),
            };
            prepareSingleRow(sourceRow, mosaic.get() + size_t(y) * width, width, raw.pixelStride, row,
                             highlights, saturated, candidates);
        }
    }
    timings.prepareMs = elapsedMs(prepareStarted);

    if (candidates) {
        TraceSection trace("Flash FIL CPU highlights");
        const auto started = PipelineClock::now();
        reconstructFilHighlights(mosaic.get(), raster, clip);
        timings.highlightMs = elapsedMs(started);
    }

    float maxBayer;
    {
        TraceSection trace("Flash FIL CPU lens shading");
        const auto started = PipelineClock::now();
        maxBayer = finishSingleBayer(mosaic.get(), raster, raw.shading, whiteBalance, highlights);
        timings.shadingMs = elapsedMs(started);
    }

    TraceSection trace("Flash CPU RCD");
    const auto started = PipelineClock::now();
    auto rgb = demosaicCpu(RawDemosaic::Rcd, mosaic.get(), raster, calibration.shadingHeadroom * maxBayer);
    timings.demosaicMs = elapsedMs(started);
    return {std::move(rgb), saturated, RawDevelopmentBackend::Cpu};
}

} // namespace

RawCalibration validateRawPlane(const RawPlane& raw, const BayerRaster& raster) {
    const int width = raster.width;
    const int height = raster.height;
    if (width < 2 || height < 2 || raster.activeX < 0 || raster.activeY < 0 ||
        width > raster.activeWidth - raster.activeX || height > raster.activeHeight - raster.activeY ||
        !raw.samples || raw.rowStride <= 0 || raw.pixelStride < 2) {
        throw std::invalid_argument("Invalid RAW plane or sensor bounds.");
    }
    const size_t rowBytes = size_t(width - 1) * raw.pixelStride + 2;
    const size_t required = size_t(height - 1) * raw.rowStride + rowBytes;
    if (rowBytes > size_t(raw.rowStride) || required > raw.bytes) {
        throw std::invalid_argument("Camera2 RAW plane does not cover the active crop.");
    }

    RawCalibration calibration{required, {}, 1.0f};
    for (int i = 0; i < 4; ++i) {
        const float black = raw.blackLevels[i];
        if (raw.whiteLevel > 65535 || !std::isfinite(black) || black < 0.0f || black >= raw.whiteLevel) {
            throw std::invalid_argument("Invalid RAW16 black or white level.");
        }
        calibration.inverseWhiteRange[i] = 1.0f / (raw.whiteLevel - black);
    }
    calibration.shadingHeadroom = shadingHeadroom(raw.shading);
    return calibration;
}

std::vector<float> developMergedBayer(std::vector<float>& mosaic, const BayerRaster& raster,
                                     const ShadingGrid& shading, float maxBayerSample) {
    if (raster.width < 2 || raster.height < 2 || raster.activeX < 0 || raster.activeY < 0 ||
        raster.width > raster.activeWidth - raster.activeX || raster.height > raster.activeHeight - raster.activeY ||
        mosaic.size() != size_t(raster.width) * raster.height ||
        !std::all_of(raster.shadingChannels.begin(), raster.shadingChannels.end(), [](int c) { return c >= 0 && c < 4; })) {
        throw std::invalid_argument("Invalid merged Bayer crop for RCD.");
    }
    const float headroom = shadingHeadroom(shading) * std::max(1.0f, maxBayerSample);
    applyShading(mosaic.data(), raster, shading);
    return demosaicCpu(RawDemosaic::Rcd, mosaic.data(), raster, headroom);
}

std::vector<float> demosaicCpu(
    RawDemosaic demosaic, const float* mosaic, const BayerRaster& raster, float shadingHeadroom
) {
    const size_t count = size_t(raster.width) * raster.height;
    switch (demosaic) {
        case RawDemosaic::Amaze:
            return demosaicAmaze(mosaic, count, raster.width, raster.height, raster.cfa, shadingHeadroom);
        case RawDemosaic::Rcd:
            return demosaicRcd(mosaic, count, raster.width, raster.height, raster.cfa, shadingHeadroom);
    }
    throw std::invalid_argument("Unknown RAW demosaic algorithm.");
}

DevelopedFrame developRaw(const RawPlane& raw, const BayerRaster& raster, RawDemosaic demosaic) {
    const auto calibration = validateRawPlane(raw, raster);
    const int width = raster.width;
    const int height = raster.height;
    std::vector<float> mosaic(size_t(width) * height);
    std::vector<uint8_t> peak(mosaic.size());
    int saturated = 0;
    #pragma omp parallel for schedule(static) num_threads(4) reduction(+:saturated)
    for (int y = 0; y < height; ++y) {
        const auto* row = raw.samples + size_t(y) * raw.rowStride;
        for (int x = 0; x < width; ++x) {
            const auto* sample = row + size_t(x) * raw.pixelStride;
            const int code = int(sample[0]) | (int(sample[1]) << 8);
            const int site = ((y & 1) << 1) | (x & 1);
            const size_t index = size_t(y) * width + x;
            const float signal = std::clamp(
                (code - raw.blackLevels[site]) * calibration.inverseWhiteRange[site], 0.0f, 1.0f
            );
            mosaic[index] = signal;
            const bool isSaturated = code >= raw.whiteLevel;
            saturated += isSaturated;
            peak[index] = isSaturated ? 255 : std::min(254, static_cast<int>(signal * 255.0f + 0.5f));
        }
    }
    expandSensorPeak(peak, width, height);
    applyShading(mosaic.data(), raster, raw.shading);
    auto rgb = demosaicCpu(demosaic, mosaic.data(), raster, calibration.shadingHeadroom);
    return {std::move(rgb), std::move(peak), saturated};
}

DevelopedBracket developRawPair(
    const RawPlane& reference, const RawPlane& highlight, const BayerRaster& raster, RawDevelopmentBackend backend,
    RawDemosaic demosaic
) {
    if (demosaic != RawDemosaic::Amaze && demosaic != RawDemosaic::Rcd) {
        throw std::invalid_argument("Unknown RAW demosaic algorithm.");
    }
    switch (backend) {
        case RawDevelopmentBackend::Auto:
            try {
                return {developRawPairVulkan(reference, highlight, raster, demosaic, false),
                        RawDevelopmentBackend::VulkanRaw};
            } catch (const std::runtime_error&) {
                // Both frames are retried on CPU when Vulkan initialization or execution fails.
            } catch (const std::bad_alloc&) {
                // Vulkan intermediates have already been released.
            }
            [[fallthrough]];
        case RawDevelopmentBackend::Cpu:
            return {{developRaw(reference, raster, demosaic), developRaw(highlight, raster, demosaic)},
                    RawDevelopmentBackend::Cpu};
        case RawDevelopmentBackend::VulkanRaw:
            return {developRawPairVulkan(reference, highlight, raster, demosaic, false), backend};
        case RawDevelopmentBackend::VulkanAmaze:
            if (demosaic != RawDemosaic::Amaze) {
                throw std::invalid_argument("Use the Vulkan backend to run RCD on the GPU.");
            }
            [[fallthrough]];
        case RawDevelopmentBackend::Vulkan:
            return {developRawPairVulkan(reference, highlight, raster, demosaic, true), backend};
    }
    throw std::invalid_argument("Unknown RAW development backend.");
}

SingleDevelopedFrame developSingleRaw(
    const RawPlane& raw, const BayerRaster& raster, const std::array<float, 3>& whiteBalance,
    RawDevelopmentBackend backend, bool highlights, SingleDevelopTimings& timings
) {
    std::array<int, 3> colors{};
    for (size_t i = 0; i < raster.cfa.size(); ++i) {
        const int color = raster.cfa[i];
        if (color < 0 || color > 2 || raster.shadingChannels[i] < 0 || raster.shadingChannels[i] > 3) {
            throw std::invalid_argument("Invalid single-frame Bayer CFA.");
        }
        ++colors[color];
    }
    if (colors != std::array{1, 2, 1} || (raster.cfa[0] == 1) != (raster.cfa[3] == 1) ||
        !std::all_of(whiteBalance.begin(), whiteBalance.end(), [](float value) {
            return value > 0.0f && std::isfinite(value);
        })) {
        throw std::invalid_argument("Expected a Bayer CFA and three positive white-balance gains.");
    }

    timings = {};
    if (backend == RawDevelopmentBackend::Cpu) {
        return developSingleCpu(raw, raster, whiteBalance, highlights, timings);
    }
    if (backend != RawDevelopmentBackend::Auto && backend != RawDevelopmentBackend::VulkanRaw &&
        backend != RawDevelopmentBackend::Vulkan) {
        throw std::invalid_argument("Single-frame development requires an RCD backend.");
    }

    const bool gpuRcd = backend == RawDevelopmentBackend::Vulkan;
    try {
        TraceSection trace("Flash FIL Vulkan develop");
        const auto output = gpuRcd ? SingleVulkanOutput::GpuRcd : SingleVulkanOutput::CpuRcd;
        auto developed = developSingleVulkan(raw, raster, whiteBalance, highlights, output, timings);
        return {std::move(developed.samples), developed.saturatedPhotosites,
                gpuRcd ? RawDevelopmentBackend::Vulkan : RawDevelopmentBackend::VulkanRaw};
    } catch (const std::runtime_error&) {
        if (backend != RawDevelopmentBackend::Auto) throw;
        timings = {};
        return developSingleCpu(raw, raster, whiteBalance, highlights, timings);
    } catch (const std::bad_alloc&) {
        if (backend != RawDevelopmentBackend::Auto) throw;
        timings = {};
        return developSingleCpu(raw, raster, whiteBalance, highlights, timings);
    }
}

} // namespace flash::rawpipeline
