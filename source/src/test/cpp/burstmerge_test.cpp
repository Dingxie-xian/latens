#include "memory_merge.h"

#include "burstmerge/internal/align/align.h"
#include "burstmerge/internal/core/pipeline_frame.h"
#include "burstmerge/internal/core/task_executor.h"
#include "burstmerge/internal/merge/spatial.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/resource.h>

using namespace flash::burst;
using namespace burstmerge;

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct Pair {
    BayerGeometry geometry{};
    std::array<std::vector<uint8_t>, 2> storage;
    std::array<RawFrameView, 2> frames{};
};

float scene(int x, int y, int site) {
    const uint32_t hash = (uint32_t(x) * 483047u) ^ (uint32_t(y) * 934987u);
    const float texture = float((hash ^ (hash >> 7)) & 255) / 255.f;
    const float wave = std::sin(x * 0.27f) * std::cos(y * 0.19f);
    return 0.075f + 0.04f * wave + 0.10f * texture + 0.02f * site;
}

Pair makePair(bool moving, bool cameraCalibration) {
    Pair result;
    result.geometry = {384, 320, 3, 5, {0, 1, 1, 2}};
    const int width = result.geometry.width;
    const int height = result.geometry.height;
    for (int i = 0; i < 2; ++i) {
        const int row = width * 2 + 8 + 16 * i;
        const int white = i == 0 && cameraCalibration ? 1400 : 1024;
        const auto black = cameraCalibration ? std::array<float, 4>{32, 64, 92, 120}
                                             : std::array<float, 4>{64, 64, 64, 64};
        auto& bytes = result.storage[i];
        bytes.resize(size_t(row) * (height - 1) + 2 * width);
        auto& frame = result.frames[i];
        frame.plane = {bytes.data(), bytes.size(), row, 2, black, white, i == 0 ? 12'000'000 : 6'000'000, 800};
        if (cameraCalibration) frame.noise = std::array<SensorNoise, 4>{{{0.002, 1.e-5}, {0.002, 1.e-5},
                                                                        {0.003, 1.e-5}, {0.002, 1.e-5}}};
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const int site = ((y & 1) << 1) | (x & 1);
                int cx = x / 2;
                int cy = y / 2;
                if (moving && i == 0) {
                    cx += 2;
                    cy -= 1;
                    if (cx >= 128 && cy < 64) ++cx;
                }
                float signal = scene(cx, cy, site);
                if (cx >= 110 && cx < 140 && cy >= 90 && cy < 120) signal = 0.78f + 0.012f * site;
                if (cx >= 30 && cx < 42 && cy >= 115 && cy < 130) signal = 0.004f + 0.001f * site;
                if (moving && i == 0 && cx >= 72 && cx < 96 && cy >= 60 && cy < 90) signal = 0.42f;
                const float exposure = i == 0 ? 2.f : 1.f;
                const int code = std::clamp(int(std::lround(black[site] + signal * exposure * (white - black[site]))), 0, white);
                bytes[size_t(y) * row + 2 * x] = uint8_t(code & 255);
                bytes[size_t(y) * row + 2 * x + 1] = uint8_t(code >> 8);
            }
        }
    }
    return result;
}

// Reference orchestration for an even, uniformly calibrated two-frame bracket, using the
// original mosaic split, guide, alignment, clip estimate and Spatial defaults.
FloatImage desktopReference(const Pair& pair) {
    const ThreadLimit limit(1);
    const auto width = uint32_t(pair.geometry.width);
    const auto height = uint32_t(pair.geometry.height);
    std::array<FloatImage, 2> planes;
    const float scale = 0.5f;
    const float range = 960.f;
    for (size_t i = 0; i < 2; ++i) {
        const auto& raw = pair.frames[i].plane;
        FloatImage mosaic{width, height, 1, std::vector<float>(size_t(width) * height)};
        for (uint32_t y = 0; y < height; ++y) {
            for (uint32_t x = 0; x < width; ++x) {
                const auto* sample = raw.data + size_t(y) * raw.rowStride + x * 2;
                mosaic.At(x, y) = float(sample[0] | (int(sample[1]) << 8));
            }
        }
        planes[i] = ConvertMosaicToPlaneImage(mosaic, 2);
        for (float& pixel : planes[i].data) pixel = (pixel - 64.f) * (i == 0 ? scale : 1.f);
    }
    const auto& ref = planes[1];
    AlignParams align;
    align.tile_size = Settings{}.tile_size;
    auto motion = EstimateTranslation(ConvertPlanesToGrayscale(ref), ConvertPlanesToGrayscale(planes[0]), align);
    SpatialMergeParams spatial;
    spatial.robustness = ComputeRobustness(Settings{}.noise_reduction);
    spatial.noise_floor = std::min(EstimateNoiseFloor(ref, 2), 52.f);
    spatial.highlight_threshold = range * PipelineConstants::kHighlightFactor;
    spatial.clip_threshold = range * PipelineConstants::kClipFactor;
    spatial.num_scales = 1;
    spatial.exposure_scales = &scale;
    spatial.exposure_weighted = true;
    auto result = ConvertPlaneImageToMosaic(SpatialMerge(ref, {WarpAligned(planes[0], motion)}, spatial), width, height, 2);
    for (float& value : result.data) value /= range;
    return result;
}

void checkOriginalMath() {
    auto pair = makePair(false, false);
    const auto expected = desktopReference(pair);
    const auto actual = mergeRawPair(pair.frames, pair.geometry, {2, false, false});
    float maxDiff = 0.f;
    for (size_t i = 0; i < actual.samples.size(); ++i) {
        maxDiff = std::max(maxDiff, std::abs(actual.samples[i] - expected.data[i]));
    }
    require(maxDiff < 0.000001f, "Memory path changed upstream arithmetic under matching assumptions.");
    const auto oneThread = mergeRawPair(pair.frames, pair.geometry, {1, false, false});
    require(actual.samples == oneThread.samples, "Spatial output changed with the thread count.");
    std::cout << "upstream_compatible_max_delta=" << maxDiff << '\n';
}

void checkClampedBoxBlur() {
    FloatImage fourSites{7, 5, 4, std::vector<float>(7 * 5 * 4)};
    FloatImage oneSite{7, 5, 1, std::vector<float>(7 * 5)};
    for (size_t i = 0; i < oneSite.data.size(); ++i) {
        for (int c = 0; c < 4; ++c) fourSites.data[i * 4 + c] = std::sin(float(i + c)) * 300.f;
    }
    const auto optimized = BoxBlur(fourSites, 2);
    for (int c = 0; c < 4; ++c) {
        for (size_t i = 0; i < oneSite.data.size(); ++i) oneSite.data[i] = fourSites.data[i * 4 + c];
        const auto scalar = BoxBlur(oneSite, 2);
        for (size_t i = 0; i < scalar.data.size(); ++i) {
            require(optimized.data[i * 4 + c] == scalar.data[i], "The Bayer blur differs from the upstream clamped window.");
        }
    }
}

void checkStaticHighlightsAndCalibration() {
    auto pair = makePair(false, true);
    // Read-noise prior increases the noise floor even in this nearly noiseless synthetic frame.
    for (auto& frame : pair.frames) for (auto& model : *frame.noise) model.read = 0.035;
    const auto result = mergeRawPair(pair.frames, pair.geometry);
    const auto& stats = result.diagnostics;
    require(result.referenceIndex == 1 && result.referenceExposureNs == 6'000'000 && result.iso == 800,
            "Shortest capture was not selected as the reference.");
    require(result.geometry.cropCfa() == std::array<int, 4>{2, 1, 1, 0}, "Bayer phase changed after reassembly.");
    require(stats.globalX == 0 && stats.globalY == 0 && !stats.tileX.empty(), "Static bracket registered incorrectly.");
    require(stats.saturated[0] > 3000 && stats.saturated[1] == 0 && stats.clippedCells > 800,
            "Long-exposure saturation was lost.");
    require(stats.sensorNoise > stats.measuredNoise && stats.noiseFloor <= 52.f, "The sensor noise prior was not applied within the upstream cap.");
    const auto value = [&](int x, int y) { return result.samples[size_t(y) * result.geometry.width + x]; };
    require(std::abs(value(230, 190) - 0.78f) < 0.002f, "A clipped long exposure contaminated the short highlight.");
    require(std::abs(value(68, 240) - 0.004f) < 0.002f, "The static shadow changed its exposure or CFA gain.");
    require(result.diagnostics.minSample < 0.01f && result.diagnostics.maxSample > 0.8f,
            "Output failed to retain the Bayer scene range.");
    auto invalid = pair.frames;
    invalid[1].plane.iso++;
    bool rejected = false;
    try { mergeRawPair(invalid, pair.geometry); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "The core accepted changing ISO.");
    std::cout << "static clip_cells=" << stats.clippedCells << " bayer=" << stats.minSample << ',' << stats.maxSample
              << " measured_noise=" << stats.measuredNoise << " sensor_noise=" << stats.sensorNoise
              << " applied=" << stats.noiseFloor << '\n';
}

void checkClippedWarpFootprint() {
    const FloatImage reference{64, 32, 4, std::vector<float>(64 * 32 * 4, 220.f)};
    auto comparison = reference;
    constexpr int x = 57;
    constexpr int y = 10;
    comparison.At(x, y, 0) = 480.f;
    std::vector<uint8_t> sourceMask(64 * 32), destinationMask(sourceMask.size());
    sourceMask[y * 64 + x] = 1;
    AlignmentResult alignment;
    alignment.tile_size = 32;
    alignment.tiles_x = 2;
    alignment.tiles_y = 1;
    alignment.tile_shift_x = {0, 2};
    alignment.tile_shift_y = {0, 0};
    const BayerWarpFootprint footprint{sourceMask.data(), destinationMask.data(), false, false};
    const auto aligned = WarpAligned(comparison, alignment, &footprint);
    constexpr size_t destination = y * 64 + x;
    require(aligned.At(x, y, 0) < 470.f && aligned.At(x, y, 0) > 220.f &&
            destinationMask[destination] == BayerWarpFootprint::kClipped,
            "An interpolated clip disappeared from the sensor footprint.");
    const float scale = 0.5f;
    SpatialMergeParams params;
    params.clip_threshold = 940.f;
    params.exposure_scales = &scale;
    params.num_scales = 1;
    params.exposure_weighted = true;
    const auto legacy = SpatialMerge(reference, {aligned}, params);
    const auto* mask = destinationMask.data();
    params.comparison_reject_masks = &mask;
    const auto masked = SpatialMerge(reference, {aligned}, params);
    require(legacy.At(x, y, 0) > 230.f && masked.At(x, y, 0) == 220.f,
            "The sensor-domain footprint did not veto a diluted clipped sample.");
    std::cout << "footprint_legacy=" << legacy.At(x, y, 0) << " footprint_adapted=" << masked.At(x, y, 0) << '\n';
}

void checkMotion() {
    auto pair = makePair(true, true);
    const auto result = mergeRawPair(pair.frames, pair.geometry, {4, false, true});
    const auto& stats = result.diagnostics;
    size_t localChanges = 0;
    for (size_t i = 0; i < stats.tileX.size(); ++i) {
        localChanges += stats.tileX[i] != stats.globalX || stats.tileY[i] != stats.globalY;
    }
    require(stats.globalX == 2 && stats.globalY == -1 && localChanges > 0, "Registration did not track global and local motion.");
    require(stats.outsideCells > 0, "Warp did not flag samples outside the overlap.");
    const int x = 163;
    const int y = 151;
    const int site = ((y & 1) << 1) | (x & 1);
    const auto value = result.samples[size_t(y) * result.geometry.width + x];
    const float original = scene(x / 2, y / 2, site);
    const float average = (original + 2.f * 0.42f) / 3.f;
    require(std::abs(value - original) < std::abs(average - original) * 0.45f,
            "Local motion was fused like an ordinary exposure average.");
    std::cout << "motion_global=" << stats.globalX << ',' << stats.globalY << " local_changes=" << localChanges
              << " robust=" << value << " ref=" << original << " weighted_average=" << average << '\n';
}

void checkOddCropAndNoComparison() {
    const BayerGeometry geometry{5, 3, 2, 3, {0, 1, 1, 2}};
    const std::array<float, 4> black{64, 70, 72, 80};
    std::array<uint8_t, 36> longRaw{}, shortRaw{};
    std::array<int, 15> shortCodes{28, 250, 300, 420, 520, 600, 645, 778, 840, 1027, 240, 370, 510, 650, 830};
    for (int y = 0; y < geometry.height; ++y) {
        for (int x = 0; x < geometry.width; ++x) {
            const size_t index = size_t(y) * 12 + 2 * x;
            longRaw[index] = 0;
            longRaw[index + 1] = 4; // 1024, every long photosite is clipped.
            const int code = shortCodes[y * geometry.width + x];
            shortRaw[index] = uint8_t(code & 255);
            shortRaw[index + 1] = uint8_t(code >> 8);
        }
    }
    const std::array<RawFrameView, 2> pair{{
        {{longRaw.data(), 34, 12, 2, black, 1024, 12'000'000, 100}, {}},
        {{shortRaw.data(), 34, 12, 2, black, 1024, 6'000'000, 100}, {}},
    }};
    const auto result = mergeRawPair(pair, geometry, {1, false, true});
    require(result.samples.size() == shortCodes.size() && result.diagnostics.contributingCells == 0,
            "A fully clipped comparison contributed to the odd Bayer crop.");
    for (int y = 0; y < geometry.height; ++y) {
        for (int x = 0; x < geometry.width; ++x) {
            const auto index = y * geometry.width + x;
            const float level = black[(y % 2) * 2 + x % 2];
            const float expected = (shortCodes[index] - level) / (1024.f - level);
            require(std::abs(result.samples[index] - expected) < 0.000001f, "Odd Bayer reassembly lost a signed RAW sample.");
        }
    }
    require(result.diagnostics.minSample < 0.f && result.diagnostics.maxSample > 1.f,
            "The merged float Bayer lost below-black or above-white values.");
}

Pair readReplay(const std::string& directory) {
    std::ifstream meta(directory + "/pair.txt");
    Pair pair;
    auto& geometry = pair.geometry;
    meta >> geometry.width >> geometry.height >> geometry.sensorX >> geometry.sensorY;
    for (auto& c : geometry.sensorCfa) meta >> c;
    for (size_t i = 0; i < 2; ++i) {
        auto& frame = pair.frames[i];
        auto& raw = frame.plane;
        meta >> raw.rowStride >> raw.pixelStride >> raw.white >> raw.exposureNs >> raw.iso;
        for (auto& level : raw.black) meta >> level;
        for (auto& gain : frame.colorGains) meta >> gain;
        std::array<SensorNoise, 4> noise{};
        for (auto& model : noise) meta >> model.shot >> model.read;
        if (noise[0].shot >= 0) frame.noise = noise;
        std::ifstream file(directory + "/" + std::to_string(i) + ".raw16", std::ios::binary | std::ios::ate);
        require(file && file.tellg() > 0 && file.tellg() <= std::numeric_limits<int>::max(), "Missing or invalid replay RAW16.");
        auto& bytes = pair.storage[i];
        bytes.resize(size_t(file.tellg()));
        file.seekg(0);
        require(bool(file.read(reinterpret_cast<char*>(bytes.data()), bytes.size())), "Truncated replay RAW16.");
        raw.data = bytes.data();
        raw.bytes = bytes.size();
    }
    require(bool(meta), "Invalid replay pair.txt metadata.");
    return pair;
}

void replay(const char* path, int runs, int threads, const char* output) {
    const auto pair = readReplay(path);
    for (int run = 0; run < runs; ++run) {
        const auto merged = mergeRawPair(pair.frames, pair.geometry, {threads});
        const auto& d = merged.diagnostics;
        const auto [minX, maxX] = std::minmax_element(d.tileX.begin(), d.tileX.end());
        const auto [minY, maxY] = std::minmax_element(d.tileY.begin(), d.tileY.end());
        rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        std::cout << std::fixed << std::setprecision(6) << "run=" << run << " threads=" << threads
                  << " ref=" << merged.referenceIndex << " ref_ns=" << merged.referenceExposureNs
                  << " iso=" << merged.iso << " peak_rss_kib=" << usage.ru_maxrss
                  << " global=" << d.globalX << ',' << d.globalY << " confidence=" << d.alignmentConfidence
                  << " tiles=" << d.tilesX << 'x' << d.tilesY << " tile_x=" << *minX << ',' << *maxX
                  << " tile_y=" << *minY << ',' << *maxY << " saturated=" << d.saturated[0] << ',' << d.saturated[1]
                  << " clip_cells=" << d.clippedCells << " outside_cells=" << d.outsideCells
                  << " contributing_cells=" << d.contributingCells
                  << " noise=" << d.measuredNoise << ',' << d.sensorNoise << ',' << d.noiseFloor
                  << " bayer=" << d.minSample << ',' << d.maxSample << " stage_ms=";
        for (size_t i = 0; i < d.ms.size(); ++i) std::cout << (i == 0 ? "" : ",") << d.ms[i];
        std::cout << std::endl;
        if (output && run == runs - 1) {
            std::ofstream file(output, std::ios::binary);
            require(bool(file.write(reinterpret_cast<const char*>(merged.samples.data()), merged.samples.size() * sizeof(float))),
                    "Could not write replay output.");
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 1) {
            require(argc == 4 || argc == 5, "Usage: burstmerge_test [replay_directory runs threads [output.f32]]");
            replay(argv[1], std::stoi(argv[2]), std::stoi(argv[3]), argc == 5 ? argv[4] : nullptr);
        } else {
            checkClampedBoxBlur();
            checkOriginalMath();
            checkStaticHighlightsAndCalibration();
            checkClippedWarpFootprint();
            checkMotion();
            checkOddCropAndNoComparison();
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
