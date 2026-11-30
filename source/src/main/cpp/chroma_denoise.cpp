#include "chroma_denoise.h"

#include "raw_parallel.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(RAWPIPELINE_FORCE_SCALAR_CHROMA)
#include <arm_neon.h>
#define RAWPIPELINE_NEON_CHROMA 1
#endif

namespace flash::rawpipeline {
namespace {

constexpr int cellSize = 4;
constexpr float chromaFloor = 0.040f;
constexpr float redLuma = 0.2126f;
constexpr float greenLuma = 0.7152f;
constexpr float blueLuma = 0.0722f;

float luminance(float red, float green, float blue) {
    return redLuma * red + greenLuma * green + blueLuma * blue;
}

float smooth(float low, float high, float value) {
    const float t = std::clamp((value - low) / (high - low), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float colorDistance(Chroma first, Chroma second) {
    return std::max(std::abs(first.cr - second.cr), std::abs(first.cb - second.cb));
}

Chroma interpolate(Chroma first, Chroma second, float t) {
    return {first.cr + (second.cr - first.cr) * t, first.cb + (second.cb - first.cb) * t};
}

float chromaTolerance(float luma, float isoStrength) {
    return 0.19f + 0.23f * (1.0f - smooth(0.075f, 0.28f, luma)) + 0.05f * isoStrength;
}

float guideWeight(float firstY, float secondY, float colorDifference, float colorTolerance) {
    const float lumaDistance = (firstY - secondY) / (0.011f + 0.10f * std::max(firstY, secondY));
    const float colorEdge = std::max(0.0f, colorDifference - colorTolerance) * 11.0f;
    return 1.0f / (1.0f + lumaDistance * lumaDistance + colorEdge * colorEdge);
}

#ifdef RAWPIPELINE_NEON_CHROMA
using Four = float32x4_t;

struct FourChroma {
    Four cr;
    Four cb;
};

Four constant(float x) {
    return vdupq_n_f32(x);
}

Four smoothFour(Four low, Four high, Four value) {
    const Four t = vminq_f32(constant(1.0f),
                            vmaxq_f32(constant(0.0f), vdivq_f32(vsubq_f32(value, low), vsubq_f32(high, low))));
    return vmulq_f32(vmulq_f32(t, t), vfmaq_n_f32(constant(3.0f), t, -2.0f));
}

Four lerpFour(Four from, Four to, Four weight) {
    return vfmaq_f32(from, vsubq_f32(to, from), weight);
}

Four colorDistanceFour(FourChroma first, FourChroma second) {
    return vmaxq_f32(vabdq_f32(first.cr, second.cr), vabdq_f32(first.cb, second.cb));
}

bool finiteRgb(const float32x4x3_t& rgb) {
    const auto limit = constant(std::numeric_limits<float>::max());
    const auto rg = vandq_u32(vcleq_f32(vabsq_f32(rgb.val[0]), limit), vcleq_f32(vabsq_f32(rgb.val[1]), limit));
    return vminvq_u32(vandq_u32(rg, vcleq_f32(vabsq_f32(rgb.val[2]), limit))) != 0;
}
#endif

}  // namespace

ChromaDenoise::AxisSample ChromaDenoise::locate(int pixel, int gridSize) {
    const float gridPosition = std::clamp((pixel + 0.5f) / cellSize - 0.5f, 0.0f, float(gridSize - 1));
    const int first = static_cast<int>(gridPosition);
    return {first, std::min(first + 1, gridSize - 1), gridPosition - first};
}

ChromaDenoise::ChromaDenoise(const std::vector<float>& rgb, int width, int height, float iso)
    : width_((width + cellSize - 1) / cellSize),
      height_((height + cellSize - 1) / cellSize),
      isoStrength_(std::clamp(std::log2(std::max(iso, 100.0f) / 100.0f) / 5.0f, 0.0f, 1.0f)),
      cells_(size_t(width_) * height_),
      filtered_(cells_.size()),
      guideEdges_(cells_.size()),
      columns_(width),
      rows_(height) {
    std::vector<Chroma> source(cells_.size());
    [[maybe_unused]] const int workers = rawWorkers(size_t(width) * height);
    #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (int y = 0; y < height_; ++y) {
        const int firstY = y * cellSize;
        const int lastY = std::min(firstY + cellSize, height);
        for (int x = 0; x < width_; ++x) {
            const int firstX = x * cellSize;
            const int lastX = std::min(firstX + cellSize, width);
            float red = 0.0f;
            float green = 0.0f;
            float blue = 0.0f;
            for (int row = firstY; row < lastY; ++row) {
                const auto* pixel = rgb.data() + (size_t(row) * width + firstX) * 3;
                for (int col = firstX; col < lastX; ++col, pixel += 3) {
                    red += pixel[0];
                    green += pixel[1];
                    blue += pixel[2];
                }
            }
            const float scale = 1.0f / ((lastX - firstX) * (lastY - firstY));
            const float luma = luminance(red, green, blue) * scale;
            const float guideLuma = std::max(luma, 0.0f);
            const float normalization = 1.0f / (guideLuma + chromaFloor);
            const Chroma chroma{(red * scale - luma) * normalization, (blue * scale - luma) * normalization};
            const int index = y * width_ + x;
            cells_[index] = {guideLuma, chroma};
            source[index] = chroma;
        }
    }
    // Estimate color at increasing scales using the same luma and color edges at every pass.
    const int coarsestStep = iso >= 400.0f ? 8 : 4;
    for (int step = 1; step <= coarsestStep; step *= 2) {
        filterScale(step, source, filtered_);
        source.swap(filtered_);
    }
    // Keep the final ping-pong buffer; no third copy of the filtered colors.
    filtered_.swap(source);
    #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (int y = 0; y < height_; ++y) {
        const int below = std::min(y + 1, height_ - 1) * width_;
        for (int x = 0; x < width_; ++x) {
            const int right = std::min(x + 1, width_ - 1);
            const int index = y * width_ + x;
            const auto& tl = cells_[index];
            const auto& tr = cells_[y * width_ + right];
            const auto& bl = cells_[below + x];
            const auto& br = cells_[below + right];
            const float lowY = std::min({tl.luma, tr.luma, bl.luma, br.luma});
            const float highY = std::max({tl.luma, tr.luma, bl.luma, br.luma});
            const float colorRange = std::max({
                colorDistance(tl.guide, tr.guide), colorDistance(tl.guide, bl.guide),
                colorDistance(tl.guide, br.guide)
            });
            guideEdges_[index] = highY - lowY > 0.011f + 0.08f * lowY ||
                colorRange > 0.55f * chromaTolerance(lowY, isoStrength_);
        }
    }
    for (int x = 0; x < width; ++x) columns_[x] = locate(x, width_);
    for (int y = 0; y < height; ++y) rows_[y] = locate(y, height_);
}

void ChromaDenoise::filterScale(int step, const std::vector<Chroma>& input, std::vector<Chroma>& output) const {
    [[maybe_unused]] const int workers = rawWorkers(columns_.size() * rows_.size());
    #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (int y = 0; y < height_; ++y) {
        const int above = std::max(y - step, 0) * width_;
        const int below = std::min(y + step, height_ - 1) * width_;
        const int row = y * width_;
        for (int x = 0; x < width_; ++x) {
            const int center = row + x;
            const auto& guide = cells_[center];
            const float tolerance = chromaTolerance(guide.luma, isoStrength_);
            const int neighbors[] = {
                row + std::max(x - step, 0), row + std::min(x + step, width_ - 1), above + x, below + x
            };
            float weightSum = 2.0f;
            Chroma sum{2.0f * input[center].cr, 2.0f * input[center].cb};
            for (int neighbor : neighbors) {
                const auto& adjacent = cells_[neighbor];
                const float weight = guideWeight(guide.luma, adjacent.luma,
                                                 colorDistance(guide.guide, adjacent.guide), tolerance);
                weightSum += weight;
                sum.cr += weight * input[neighbor].cr;
                sum.cb += weight * input[neighbor].cb;
            }
            const float inverse = 1.0f / weightSum;
            output[center] = {sum.cr * inverse, sum.cb * inverse};
        }
    }
}

Chroma ChromaDenoise::apply(int x, int y, float luma, Chroma original) const {
    const auto column = columns_[x];
    const auto row = rows_[y];
    const int top = row.first * width_;
    const int bottom = row.second * width_;
    const float normalization = 1.0f / (luma + chromaFloor);
    const Chroma normalized{original.cr * normalization, original.cb * normalization};
    const float tolerance = chromaTolerance(luma, isoStrength_);
    const int index = top + column.first;
    Chroma average;
    if (guideEdges_[index]) {
        const int indices[] = {index, top + column.second, bottom + column.first, bottom + column.second};
        const float spatial[] = {
            (1.0f - column.fraction) * (1.0f - row.fraction), column.fraction * (1.0f - row.fraction),
            (1.0f - column.fraction) * row.fraction, column.fraction * row.fraction
        };
        float weightSum = 0.0f;
        Chroma sum{};
        const float inverseLumaTolerance = 1.0f / (0.011f + 0.10f * luma);
        for (int i = 0; i < 4; ++i) {
            const auto& cell = cells_[indices[i]];
            const float lumaDistance = (luma - cell.luma) * inverseLumaTolerance;
            const float colorEdge = 11.0f * std::max(0.0f, colorDistance(normalized, cell.guide) - tolerance);
            const float weight = spatial[i] / (1.0f + lumaDistance * lumaDistance + colorEdge * colorEdge);
            weightSum += weight;
            sum.cr += weight * filtered_[indices[i]].cr;
            sum.cb += weight * filtered_[indices[i]].cb;
        }
        const float inverse = 1.0f / weightSum;
        average = {sum.cr * inverse, sum.cb * inverse};
    } else {
        // Flat cells can interpolate the filtered colors without a per-pixel edge search.
        const auto above = interpolate(filtered_[index], filtered_[top + column.second], column.fraction);
        const auto below = interpolate(filtered_[bottom + column.first],
                                       filtered_[bottom + column.second], column.fraction);
        average = interpolate(above, below, row.fraction);
    }
    const float shadow = 1.0f - smooth(0.055f, 0.31f, luma);
    const float amount = std::min(0.97f, 0.31f + 0.57f * shadow + 0.17f * isoStrength_);
    const float colorDetail = smooth(tolerance, tolerance + 0.34f, colorDistance(normalized, average));
    const float blend = amount * (1.0f - 0.55f * colorDetail);
    return {
        original.cr + (average.cr * (luma + chromaFloor) - original.cr) * blend,
        original.cb + (average.cb * (luma + chromaFloor) - original.cb) * blend
    };
}

#ifdef RAWPIPELINE_NEON_CHROMA
bool ChromaDenoise::applyFour(float* pixel, int x, AxisSample row) const {
    // A four-pixel horizontal group shares its guide cell and four neighbors.
    const auto column = columns_[x];
    const auto last = columns_[x + 3];
    if (column.first != last.first || column.second != last.second) return false;

    const auto rgb = vld3q_f32(pixel);
    if (!finiteRgb(rgb)) return false;
    // Match the ARM64 scalar contraction order. Use full-precision division.
    const Four rg = vfmaq_n_f32(vmulq_n_f32(rgb.val[1], greenLuma), rgb.val[0], redLuma);
    const Four luma = vfmaq_n_f32(rg, rgb.val[2], blueLuma);
    const Four guide = vmaxq_f32(luma, constant(0.0f));
    const FourChroma original{vsubq_f32(rgb.val[0], luma), vsubq_f32(rgb.val[2], luma)};
    const Four brightness = vaddq_f32(guide, constant(chromaFloor));
    const Four normalize = vdivq_f32(constant(1.0f), brightness);
    const FourChroma normalized{vmulq_f32(original.cr, normalize), vmulq_f32(original.cb, normalize)};
    const Four tolerance = vfmaq_n_f32(
        vfmaq_n_f32(constant(0.19f), vsubq_f32(constant(1.0f), smoothFour(constant(0.075f), constant(0.28f), guide)),
                    0.23f),
        constant(isoStrength_), 0.05f);

    const int top = row.first * width_;
    const int bottom = row.second * width_;
    const int indices[]{top + column.first, top + column.second, bottom + column.first, bottom + column.second};
    // Float fractions of a 4-pixel cell are binary-exact. The last group can hit a clamp.
    const float fractions[]{column.fraction, columns_[x + 1].fraction, columns_[x + 2].fraction, last.fraction};
    const Four fx = vld1q_f32(fractions);
    FourChroma average;
    if (guideEdges_[indices[0]]) {
        const Four invLumaTolerance = vdivq_f32(constant(1.0f), vfmaq_n_f32(constant(0.011f), guide, 0.10f));
        const Four left = vsubq_f32(constant(1.0f), fx);
        const Four spatial[]{
            vmulq_n_f32(left, 1.0f - row.fraction), vmulq_n_f32(fx, 1.0f - row.fraction),
            vmulq_n_f32(left, row.fraction), vmulq_n_f32(fx, row.fraction),
        };
        Four weightSum = constant(0.0f);
        FourChroma sum{constant(0.0f), constant(0.0f)};
        for (int i = 0; i < 4; ++i) {
            const auto& cell = cells_[indices[i]];
            const auto& filtered = filtered_[indices[i]];
            const Four dl = vmulq_f32(vsubq_f32(guide, constant(cell.luma)), invLumaTolerance);
            const Four dc = vmulq_n_f32(vmaxq_f32(constant(0.0f), vsubq_f32(
                colorDistanceFour(normalized, {constant(cell.guide.cr), constant(cell.guide.cb)}), tolerance)), 11.0f);
            const Four weight = vdivq_f32(spatial[i], vfmaq_f32(vfmaq_f32(constant(1.0f), dl, dl), dc, dc));
            weightSum = vaddq_f32(weightSum, weight);
            sum.cr = vfmaq_n_f32(sum.cr, weight, filtered.cr);
            sum.cb = vfmaq_n_f32(sum.cb, weight, filtered.cb);
        }
        const Four inverse = vdivq_f32(constant(1.0f), weightSum);
        average = {vmulq_f32(sum.cr, inverse), vmulq_f32(sum.cb, inverse)};
    } else {
        const auto sample = [&](float a, float b, float c, float d) {
            return lerpFour(lerpFour(constant(a), constant(b), fx), lerpFour(constant(c), constant(d), fx),
                            constant(row.fraction));
        };
        const auto& tl = filtered_[indices[0]];
        const auto& tr = filtered_[indices[1]];
        const auto& bl = filtered_[indices[2]];
        const auto& br = filtered_[indices[3]];
        average = {sample(tl.cr, tr.cr, bl.cr, br.cr), sample(tl.cb, tr.cb, bl.cb, br.cb)};
    }
    const Four shadow = vsubq_f32(constant(1.0f), smoothFour(constant(0.055f), constant(0.31f), guide));
    const Four amount = vminnmq_f32(constant(0.97f),
        vfmaq_n_f32(vfmaq_n_f32(constant(0.31f), shadow, 0.57f), constant(isoStrength_), 0.17f));
    const Four detail = smoothFour(tolerance, vaddq_f32(tolerance, constant(0.34f)),
                                   colorDistanceFour(normalized, average));
    const Four blend = vmulq_f32(amount, vfmaq_n_f32(constant(1.0f), detail, -0.55f));
    const Four cr = vfmaq_f32(original.cr, vfmaq_f32(vnegq_f32(original.cr), average.cr, brightness), blend);
    const Four cb = vfmaq_f32(original.cb, vfmaq_f32(vnegq_f32(original.cb), average.cb, brightness), blend);
    const Four green = vsubq_f32(luma, vdivq_f32(vfmaq_n_f32(vmulq_n_f32(cb, blueLuma), cr, redLuma),
                                                constant(greenLuma)));
    const float32x4x3_t output{{vaddq_f32(luma, cr), green, vaddq_f32(luma, cb)}};
    if (!finiteRgb(output)) return false;
    vst3q_f32(pixel, output);
    return true;
}
#endif

void ChromaDenoise::applyRow(float* row, int width, int y) const {
    const auto scalarPixel = [&](int x) {
        float* pixel = row + size_t(x) * 3;
        const float luma = luminance(pixel[0], pixel[1], pixel[2]);
        const Chroma filtered = apply(x, y, std::max(luma, 0.0f), {pixel[0] - luma, pixel[2] - luma});
        pixel[0] = luma + filtered.cr;
        pixel[1] = luma - (redLuma * filtered.cr + blueLuma * filtered.cb) / greenLuma;
        pixel[2] = luma + filtered.cb;
    };
    int x = 0;
#ifdef RAWPIPELINE_NEON_CHROMA
    const auto vertical = rows_[y];
    for (; x < std::min(2, width); ++x) scalarPixel(x);
    for (; x <= width - 4; x += 4) {
        if (!applyFour(row + size_t(x) * 3, x, vertical)) {
            for (int j = 0; j < 4; ++j) scalarPixel(x + j);
        }
    }
#endif
    for (; x < width; ++x) scalarPixel(x);
}

void denoiseChroma(std::vector<float>& rgb, int width, int height, float iso) {
    const ChromaDenoise denoise(rgb, width, height, iso);
    [[maybe_unused]] const int workers = rawWorkers(size_t(width) * height);
    #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (int y = 0; y < height; ++y) {
        denoise.applyRow(rgb.data() + size_t(y) * width * 3, width, y);
    }
}

}  // namespace flash::rawpipeline
