#include "memory_merge.h"

#include "burstmerge/internal/align/align.h"
#include "burstmerge/internal/core/pipeline_frame.h"
#include "burstmerge/internal/core/task_executor.h"
#include "burstmerge/internal/merge/spatial.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace flash::burst {
namespace {

using namespace burstmerge;
using Clock = std::chrono::steady_clock;

float estimateSensorFloor(const FloatImage& reference, const RawFrameView& ref,
                          const RawFrameView& comparison, float range, float comparisonScale) {
    if (!ref.noise || !comparison.noise) return 0.f;
    for (const auto* profile : {&*ref.noise, &*comparison.noise}) {
        for (const auto& model : *profile) {
            if (!std::isfinite(model.shot) || !std::isfinite(model.read) || model.shot < 0 || model.read < 0) {
                return 0.f;
            }
        }
    }

    std::array<double, 4> sum{};
    size_t count = 0;
    const auto stepX = std::max(1u, reference.width / 64);
    const auto stepY = std::max(1u, reference.height / 64);
    for (uint32_t y = stepY / 2; y < reference.height; y += stepY) {
        for (uint32_t x = stepX / 2; x < reference.width; x += stepX) {
            for (int c = 0; c < 4; ++c) {
                sum[c] += std::clamp(reference.At(x, y, c) / range, 0.f, 1.f);
            }
            ++count;
        }
    }

    // A scene-wide lower-bound estimate for the difference between two independent 5×5
    // means. The comparison variance is converted to the reference exposure by scale².
    double variance = 0.0;
    const double scale = comparisonScale;
    for (int c = 0; c < 4; ++c) {
        const double refSignal = sum[c] / count;
        const double cmpSignal = std::min(1.0, refSignal / scale);
        const auto& r = (*ref.noise)[c];
        const auto& s = (*comparison.noise)[c];
        variance = std::max(variance, r.shot * refSignal + r.read + scale * scale * (s.shot * cmpSignal + s.read));
    }
    const double estimated = range * std::sqrt(variance / 25.0);
    return estimated <= std::numeric_limits<float>::max() ? static_cast<float>(estimated) : 0.f;
}

bool validColorGains(const std::array<float, 3>& gains) {
    return std::all_of(gains.begin(), gains.end(), [&](float gain) {
        return gain > 0.f && std::isfinite(gain) && std::isfinite(gain / gains[1]);
    });
}

} // namespace

MergedBayer mergeRawPair(const std::array<RawFrameView, 2>& frames, const BayerGeometry& geometry,
                        const MergeOptions& options) {
    for (const auto& frame : frames) {
        validateRawInput(frame.plane, geometry);
        if (!validColorGains(frame.colorGains)) throw std::invalid_argument("Invalid Bayer highlight color gains.");
    }
    if (frames[0].plane.iso != frames[1].plane.iso || frames[0].plane.exposureNs == frames[1].plane.exposureNs) {
        throw std::invalid_argument("BurstMerge requires two distinct exposure times at the same ISO.");
    }
    if (options.maxThreads < 1 || options.maxThreads > 4) {
        throw std::invalid_argument("BurstMerge uses one to four CPU threads.");
    }
    const int referenceIndex = frames[0].plane.exposureNs < frames[1].plane.exposureNs ? 0 : 1;
    const int comparisonIndex = 1 - referenceIndex;
    const auto& ref = frames[referenceIndex];
    const auto& cmp = frames[comparisonIndex];
    const float comparisonScale = static_cast<float>(double(ref.plane.exposureNs) / cmp.plane.exposureNs);
    const float range = ref.plane.white - std::accumulate(ref.plane.black.begin(), ref.plane.black.end(), 0.f) / 4.f;
    const Settings upstream;

    // A process can have several callers but only one burst workspace in flight.
    static std::mutex workspaceSlot;
    const std::lock_guard<std::mutex> lock(workspaceSlot);
    const ThreadLimit threadLimit(options.maxThreads);
    const int threads = static_cast<int>(ParallelismHint());
    MergeDiagnostics stats;
    auto stageStart = Clock::now();
    const auto finishStage = [&](MergeStage stage) {
        const auto now = Clock::now();
        stats.ms[size_t(stage)] = std::chrono::duration<double, std::milli>(now - stageStart).count();
        stageStart = now;
    };

    FloatImage mergedPlanes;
    {
        const auto width = static_cast<uint32_t>(geometry.phaseWidth());
        const auto height = static_cast<uint32_t>(geometry.phaseHeight());
        const auto cells = size_t(width) * height;
        FloatImage reference{width, height, 4, std::vector<float>(cells * 4)};
        FloatImage comparison{width, height, 4, std::vector<float>(cells * 4)};
        std::vector<uint8_t> sensorClip(options.rejectSensorFootprints ? cells : 0);
        stats.saturated[referenceIndex] = unpackRawSites(ref.plane, geometry, range, 1.f,
                                                       reference.data.data(), nullptr, threads);
        stats.saturated[comparisonIndex] = unpackRawSites(cmp.plane, geometry, range, comparisonScale,
            comparison.data.data(), sensorClip.empty() ? nullptr : sensorClip.data(), threads);
        finishStage(MergeStage::Unpack);

        if (options.recoverHighlights) {
            const auto cfa = geometry.cropCfa();
            RecoverBayerHighlights(reference, range, ref.colorGains, cfa);
            RecoverBayerHighlights(comparison, range * comparisonScale, cmp.colorGains, cfa);
        }
        finishStage(MergeStage::Highlights);

        AlignParams align;
        align.tile_size = upstream.tile_size;
        align.search_distance = upstream.search_distance;
        align.mode = AlignmentMode::Standard;
        align.cfa_period = 1; // Images are already split into CFA positions.
        auto alignment = EstimateTranslation(ConvertPlanesToGrayscale(reference),
                                             ConvertPlanesToGrayscale(comparison), align);
        stats.globalX = alignment.shift_x;
        stats.globalY = alignment.shift_y;
        stats.alignmentConfidence = alignment.confidence;
        stats.tilesX = alignment.tiles_x;
        stats.tilesY = alignment.tiles_y;
        finishStage(MergeStage::Align);

        std::vector<uint8_t> rejected(options.rejectSensorFootprints ? cells : 0);
        const BayerWarpFootprint footprint{sensorClip.data(), rejected.data(),
                                          geometry.width % 2 != 0, geometry.height % 2 != 0};
        std::vector<FloatImage> warped;
        warped.push_back(WarpAligned(comparison, alignment, rejected.empty() ? nullptr : &footprint));
        comparison = {};
        std::vector<uint8_t>().swap(sensorClip);
        stats.tileX = std::move(alignment.tile_shift_x);
        stats.tileY = std::move(alignment.tile_shift_y);
        uint32_t clipped = 0;
        uint32_t outside = 0;
        #pragma omp parallel for schedule(static) num_threads(threads) reduction(+:clipped,outside) if(rejected.size() >= 32768)
        for (size_t i = 0; i < rejected.size(); ++i) {
            clipped += (rejected[i] & BayerWarpFootprint::kClipped) != 0;
            outside += (rejected[i] & BayerWarpFootprint::kOutside) != 0;
        }
        stats.clippedCells = clipped;
        stats.outsideCells = outside;
        finishStage(MergeStage::Warp);

        const FloatImage referenceBlur = BoxBlur(reference, 2);
        const float formulaCap = std::max(PipelineConstants::kNoiseFloorMin,
                                          upstream.noise_reduction * PipelineConstants::kNoiseFormulaMul);
        stats.measuredNoise = EstimateNoiseFloor(reference, referenceBlur, 2);
        stats.sensorNoise = estimateSensorFloor(reference, ref, cmp, range, comparisonScale);
        stats.noiseFloor = std::min(formulaCap, std::max(stats.measuredNoise, stats.sensorNoise));
        finishStage(MergeStage::Noise);

        const uint8_t* rejectMask = rejected.empty() ? nullptr : rejected.data();
        SpatialMergeParams spatial;
        spatial.mode = upstream.spatial_mode;
        spatial.noise_reduction = upstream.noise_reduction;
        spatial.robustness = ComputeRobustness(upstream.noise_reduction);
        spatial.noise_floor = stats.noiseFloor;
        spatial.highlight_threshold = range * PipelineConstants::kHighlightFactor;
        spatial.clip_threshold = range * PipelineConstants::kClipFactor;
        spatial.guide_block_size = 2;
        spatial.num_scales = 1;
        spatial.exposure_scales = &comparisonScale;
        spatial.exposure_weighted = true; // The caller explicitly supplied a bracket, including narrow brackets.
        spatial.comparison_reject_masks = rejectMask ? &rejectMask : nullptr;
        spatial.standard_reference_blur = &referenceBlur;
        spatial.contributing_cells = &stats.contributingCells;
        SpatialMergeInto(reference, warped, spatial, reference);
        mergedPlanes = std::move(reference);
        finishStage(MergeStage::Spatial);
    }

    auto mosaic = ConvertPlaneImageToMosaic(mergedPlanes, geometry.width, geometry.height, 2);
    const float inverseRange = 1.f / range;
    float minSample = std::numeric_limits<float>::infinity();
    float maxSample = -std::numeric_limits<float>::infinity();
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(min:minSample) reduction(max:maxSample) if(mosaic.data.size() >= 32768)
    for (size_t i = 0; i < mosaic.data.size(); ++i) {
        const float value = mosaic.data[i] * inverseRange;
        mosaic.data[i] = value;
        minSample = std::min(minSample, value);
        maxSample = std::max(maxSample, value);
    }
    stats.minSample = minSample;
    stats.maxSample = maxSample;
    finishStage(MergeStage::Bayer);
    return {geometry, referenceIndex, ref.plane.exposureNs, ref.plane.iso,
            std::move(mosaic.data), std::move(stats)};
}

} // namespace flash::burst
