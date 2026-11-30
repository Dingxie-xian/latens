// SPDX-License-Identifier: GPL-3.0-or-later
// Port of CalibRaw's hdr.rs. See vendor/calibraw/NOTICE.md for revision and changes.
#include "hdr_merge.h"
#include "hdr_alignment.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace flash::rawpipeline {
namespace {

constexpr float envelopeOffset = 3000.f / 65535.f;
constexpr float fallbackWeight = 1e-4f;
constexpr int fallbackSelectivity = 8;
constexpr int gainBins = 4096;
constexpr float gainLogRange = 1.f;
constexpr int cellSize = 8;
constexpr int minCellSamples = 16;
constexpr int threads = 4;

struct Exposure {
    double light;  // s / f², proportional to photons received.
    double scale;  // Includes sensor gain (ISO).
};

Exposure readExposure(const HdrFrameView& frame, size_t pixels) {
    if (frame.rgb.size() != pixels * 3 || frame.peak.size() != pixels) {
        throw std::invalid_argument("HDR frame dimensions do not match the RGB and sensor peak buffers");
    }
    if (!(std::isfinite(frame.exposureSeconds) && frame.exposureSeconds > 0.0 &&
          std::isfinite(frame.aperture) && frame.aperture > 0.f &&
          std::isfinite(frame.iso) && frame.iso > 0.f)) {
        throw std::invalid_argument("HDR merge requires positive shutter speed, aperture and ISO");
    }
    const double aperture = frame.aperture;
    const double light = frame.exposureSeconds / (aperture * aperture);
    const double scale = light * frame.iso;
    if (!(std::isfinite(light) && light > 0.0 && std::isfinite(scale) && scale > 0.0)) {
        throw std::invalid_argument("Invalid HDR exposure scale");
    }
    if (!std::all_of(frame.rgb.begin(), frame.rgb.end(), [](float v) { return std::isfinite(v); })) {
        throw std::invalid_argument("HDR source contains non-finite camera RGB");
    }
    return {light, scale};
}

float envelope(float peak) {
    const float x = std::clamp(peak + envelopeOffset, 0.f, 1.f);
    if (x < 0.5f) {
        const float t = x / 0.5f - 1.f;
        return 1.f - t * t;
    }
    const float t = (1.f - x) / 0.5f;
    return t * t * (3.f - 2.f * t);
}

bool saturated(float peak) {
    return peak + envelopeOffset >= 1.f;
}

float smoothstep(float low, float high, float x) {
    const float t = std::clamp((x - low) / (high - low), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

std::array<float, 4> catmullRom(float t) {
    const float t2 = t * t, t3 = t2 * t;
    return {0.5f * (-t3 + 2.f * t2 - t),
            0.5f * (3.f * t3 - 5.f * t2 + 2.f),
            0.5f * (-3.f * t3 + 4.f * t2 + t),
            0.5f * (t3 - t2)};
}

struct WarpedSample {
    std::array<float, 3> rgb{};
    float peak = 0.f;
    bool covered = false;
};

// Evaluating only the samples each pass needs avoids a full warped floating-point frame.
class WarpSampler {
public:
    WarpSampler(int width, int height, const HdrFrameView& frame, hdr::Alignment alignment)
        : width_(width), height_(height), frame_(frame), alignment_(alignment),
          identity_(alignment.matrix == hdr::identity) {}

    WarpedSample at(int x, int y) const {
        if (identity_) {
            const size_t pos = size_t(y) * width_ + x;
            const auto* pixel = &frame_.rgb[pos * 3];
            return {{pixel[0], pixel[1], pixel[2]}, hdr::normalizePeak(frame_.peak[pos]), true};
        }
        const auto [sx, sy] = alignment_.map(float(x), float(y));
        if (!(sx >= 0.f && sy >= 0.f && sx <= width_ - 1 && sy <= height_ - 1)) return {};

        const int ox = static_cast<int>(sx), oy = static_cast<int>(sy);
        const auto wx = catmullRom(sx - ox);
        const auto wy = catmullRom(sy - oy);
        std::array<size_t, 4> columns;
        for (int k = 0; k < 4; ++k) columns[k] = std::clamp(ox + k - 1, 0, width_ - 1);
        WarpedSample sample;
        uint8_t peak = 0;
        for (int dy = 0; dy < 4; ++dy) {
            if (wy[dy] == 0.f) continue;
            const size_t row = size_t(std::clamp(oy + dy - 1, 0, height_ - 1)) * width_;
            for (int dx = 0; dx < 4; ++dx) {
                const float weight = wy[dy] * wx[dx];
                if (weight == 0.f) continue;
                const size_t tap = row + columns[dx];
                const auto* pixel = &frame_.rgb[3 * tap];
                for (int c = 0; c < 3; ++c) sample.rgb[c] += weight * pixel[c];
                peak = std::max(peak, frame_.peak[tap]);
            }
        }
        sample.peak = hdr::normalizePeak(peak);
        sample.covered = true;
        return sample;
    }

private:
    int width_;
    int height_;
    const HdrFrameView& frame_;
    hdr::Alignment alignment_;
    bool identity_;
};

bool wellExposed(float peak) {
    return peak >= 0.01f && peak < 0.9f;
}

// Recover exposure error from the median log brightness ratio over reliable overlap.
std::optional<float> measuredGain(int width, int height, const HdrFrameView& reference,
                                  const WarpSampler& source, float exposure) {
    constexpr float binWidth = 2.f * gainLogRange / gainBins;
    const double pixels = double(width) * height;
    const int stride = std::max(1, int(std::ceil(std::sqrt(pixels / 262144.0))));
    const int rows = (height - 1) / stride + 1;
    std::array<std::array<int, gainBins + 1>, threads> histograms{};
    #pragma omp parallel for schedule(static) num_threads(threads) if(rows >= 64)
    for (int part = 0; part < threads; ++part) {
        auto& histogram = histograms[part];
        for (int row = rows * part / threads; row < rows * (part + 1) / threads; ++row) {
            const int y = row * stride;
            for (int x = 0; x < width; x += stride) {
                const size_t p = size_t(y) * width + x;
                if (!wellExposed(hdr::normalizePeak(reference.peak[p]))) continue;
                const auto sample = source.at(x, y);
                if (!sample.covered || !wellExposed(sample.peak)) continue;
                const float sourceY = hdr::luminance(sample.rgb.data());
                const float referenceY = hdr::luminance(&reference.rgb[3 * p]);
                if (sourceY <= 0.f || referenceY <= 0.f) continue;
                const float ratio = std::log((sourceY / exposure) / referenceY);
                if (std::abs(ratio) < gainLogRange) {
                    const int bin = std::min(gainBins, int(std::round((ratio + gainLogRange) / binWidth)));
                    ++histogram[bin];
                }
            }
        }
    }
    auto& histogram = histograms[0];
    for (int part = 1; part < threads; ++part) {
        for (int i = 0; i <= gainBins; ++i) histogram[i] += histograms[part][i];
    }
    const int total = std::accumulate(histogram.begin(), histogram.end(), 0);
    if (total < 256) return std::nullopt;
    const float median = total * 0.5f;
    int below = 0;
    for (int i = 0; i <= gainBins; ++i) {
        const int count = histogram[i];
        if (below + count >= median) {
            const float fraction = (median - below) / count;
            return std::exp((i - 0.5f + fraction) * binWidth - gainLogRange);
        }
        below += count;
    }
    return std::nullopt;
}

float cellAgreement(int width, int height, int cx, int cy, const HdrFrameView& reference,
                    const WarpSampler& source, float exposure) {
    constexpr float noiseShot = 1e-3f;
    constexpr float noiseRead = 1e-6f;
    constexpr float noiseSigmas = 4.f;
    constexpr float relativeTolerance = 0.1f;
    constexpr float contradiction = 0.7f * (1.f - envelopeOffset);
    int both = 0, clipped = 0, contradicting = 0;
    float sourceSum = 0.f, referenceSum = 0.f;
    for (int y = cy * cellSize; y < std::min((cy + 1) * cellSize, height); ++y) {
        for (int x = cx * cellSize; x < std::min((cx + 1) * cellSize, width); ++x) {
            const auto sample = source.at(x, y);
            if (!sample.covered || saturated(sample.peak)) continue;
            const size_t p = size_t(y) * width + x;
            if (saturated(hdr::normalizePeak(reference.peak[p]))) {
                ++clipped;
                if (sample.peak / exposure < contradiction) ++contradicting;
            } else {
                ++both;
                sourceSum += hdr::luminance(sample.rgb.data()) / exposure;
                referenceSum += hdr::luminance(&reference.rgb[3 * p]);
            }
        }
    }
    float agreement = 1.f;
    if (both >= minCellSamples) {
        const float sourceMean = sourceSum / both, referenceMean = referenceSum / both;
        const float sourceVariance = (noiseShot * std::max(sourceMean, 0.f) * exposure + noiseRead) /
                                     (exposure * exposure);
        const float referenceVariance = noiseShot * std::max(referenceMean, 0.f) + noiseRead;
        const float tolerance = noiseSigmas * std::sqrt((sourceVariance + referenceVariance) / both) +
                                relativeTolerance * std::max({sourceMean, referenceMean, 0.f});
        agreement = 1.f - smoothstep(tolerance, 2.f * tolerance, std::abs(sourceMean - referenceMean));
    }
    if (clipped >= minCellSamples) {
        const float share = float(contradicting) / clipped;
        agreement = std::min(agreement, 1.f - smoothstep(0.1f, 0.3f, share));
    }
    return agreement;
}

class MotionAgreement {
public:
    MotionAgreement(int width, int height, const HdrFrameView& reference,
                    const WarpSampler& source, float exposure)
        : columns_((width - 1) / cellSize + 1), rows_((height - 1) / cellSize + 1),
          weights_(size_t(columns_) * rows_) {
        std::vector<float> cells(weights_.size());
        #pragma omp parallel for schedule(static) num_threads(threads) if(rows_ >= 8)
        for (int cy = 0; cy < rows_; ++cy) {
            for (int cx = 0; cx < columns_; ++cx) {
                cells[size_t(cy) * columns_ + cx] = cellAgreement(width, height, cx, cy, reference,
                                                                 source, exposure);
            }
        }
        // Extend a motion rejection one cell into its surroundings before feathering.
        #pragma omp parallel for schedule(static) num_threads(threads) if(rows_ >= 8)
        for (int cy = 0; cy < rows_; ++cy) {
            for (int cx = 0; cx < columns_; ++cx) {
                float minAgreement = 1.f;
                for (int y = std::max(cy - 1, 0); y <= std::min(cy + 1, rows_ - 1); ++y) {
                    for (int x = std::max(cx - 1, 0); x <= std::min(cx + 1, columns_ - 1); ++x) {
                        minAgreement = std::min(minAgreement, cells[size_t(y) * columns_ + x]);
                    }
                }
                weights_[size_t(cy) * columns_ + cx] = minAgreement;
            }
        }
    }

    float at(int x, int y) const {
        const float ax = std::clamp((x + 0.5f) / cellSize - 0.5f, 0.f, float(columns_ - 1));
        const float ay = std::clamp((y + 0.5f) / cellSize - 0.5f, 0.f, float(rows_ - 1));
        const int x0 = int(ax), y0 = int(ay);
        const int x1 = std::min(x0 + 1, columns_ - 1), y1 = std::min(y0 + 1, rows_ - 1);
        const float fx = ax - x0, fy = ay - y0;
        const auto top = &weights_[size_t(y0) * columns_], bottom = &weights_[size_t(y1) * columns_];
        return (1.f - fy) * ((1.f - fx) * top[x0] + fx * top[x1]) +
               fy * ((1.f - fx) * bottom[x0] + fx * bottom[x1]);
    }

private:
    int columns_;
    int rows_;
    std::vector<float> weights_;
};

}  // namespace

HdrAddResult mergeHdrPair(int width, int height, const HdrFrameView& reference,
                          const HdrFrameView& source, bool align, bool rejectMotion,
                          std::vector<float>& output) {
    if (width <= 0 || height <= 0 ||
        uint64_t(width) * height > uint64_t(std::numeric_limits<int>::max()) / 3) {
        throw std::invalid_argument("Invalid HDR frame size");
    }
    if (&output == &source.rgb) throw std::invalid_argument("HDR output cannot alias the warped source");
    const size_t pixels = size_t(width) * height;
    const auto ref = readExposure(reference, pixels), src = readExposure(source, pixels);
    const float exposure = float(src.scale / ref.scale), light = float(src.light / ref.light);
    const float shortestPreference = std::pow(exposure, float(-fallbackSelectivity));
    const float epsilon = fallbackWeight * std::min(1.f, light);
    if (!(std::isfinite(light) && epsilon > 0.f && std::isfinite(exposure) && exposure > 0.f &&
          std::isfinite(shortestPreference) && shortestPreference > 0.f)) {
        throw std::invalid_argument("Invalid relative exposure for HDR merge");
    }

    const auto registration = align ? hdr::AlignmentReference(width, height, reference).align(source, exposure)
                                    : hdr::Registration{};
    if (registration.status != HdrAddResult::Added) {
        if (&output != &reference.rgb) output = reference.rgb;
        return registration.status;
    }
    const WarpSampler warped(width, height, source, registration.alignment);
    const float gain = measuredGain(width, height, reference, warped, exposure).value_or(registration.gain);
    const float calibratedExposure = exposure * gain;
    const float scale = 1.f / calibratedExposure;
    if (!(std::isfinite(scale) && scale > 0.f &&
          std::isfinite(calibratedExposure * calibratedExposure) &&
          calibratedExposure * calibratedExposure > 0.f)) {
        throw std::invalid_argument("Invalid measured exposure for HDR merge");
    }

    std::optional<MotionAgreement> motion;
    if (rejectMotion) motion.emplace(width, height, reference, warped, calibratedExposure);
    if (&output != &reference.rgb) output.resize(pixels * 3);
    int sourceUsed = 0;
    int nonFinite = 0;
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(|:sourceUsed,nonFinite) if(height >= 64)
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t p = size_t(y) * width + x;
            const auto* base = &reference.rgb[p * 3];
            auto* out = &output[p * 3];
            const float consistency = motion ? motion->at(x, y) : 1.f;
            const auto sample = consistency > 0.f ? warped.at(x, y) : WarpedSample{};
            if (!sample.covered) {
                if (base != out) std::copy_n(base, 3, out);
                continue;
            }

            sourceUsed = 1;
            const float baseWeight = envelope(hdr::normalizePeak(reference.peak[p]));
            const float sourceWeight = light * envelope(sample.peak) * consistency;
            const float sourceFallback = shortestPreference * consistency;
            for (int c = 0; c < 3; ++c) {
                const float value = sample.rgb[c] * scale;
                const float sum = baseWeight * base[c] + sourceWeight * value;
                // Blend smoothly toward the shorter exposure when both measurement weights vanish.
                const float fallback = (base[c] + sourceFallback * value) / (1.f + sourceFallback);
                const float result = (sum + epsilon * fallback) / (baseWeight + sourceWeight + epsilon);
                out[c] = result;
                nonFinite |= !std::isfinite(result);
            }
        }
    }
    if (nonFinite) throw std::overflow_error("HDR radiance exceeded floating-point range");
    return sourceUsed ? HdrAddResult::Added : HdrAddResult::NoConsistentPixels;
}

}  // namespace flash::rawpipeline
