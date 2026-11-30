// SPDX-License-Identifier: GPL-3.0-or-later
// Port of CalibRaw's alignment.rs. See vendor/calibraw/NOTICE.md for revision and changes.
#include "hdr_alignment.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>

namespace flash::rawpipeline::hdr {
namespace {

constexpr int finestEdge = 1024;
constexpr int coarsestEdge = 32;
constexpr int homographyEdge = 128;
constexpr int verificationEdge = 512;
constexpr int maxSamples = 1 << 17;
constexpr float clipped = 0.95f;
constexpr float black = 0.004f;
constexpr float nan = std::numeric_limits<float>::quiet_NaN();
constexpr int threads = 4;
constexpr int parameters = 9;
using Parameters = std::array<double, parameters>;
using Gradient = std::array<float, 3>;

int ceilDiv(int n, int d) {
    return (n - 1) / d + 1;
}

Matrix multiply(const Matrix& a, const Matrix& b) {
    Matrix result{};
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            for (int i = 0; i < 3; ++i) result[row][col] += a[row][i] * b[i][col];
        }
    }
    return result;
}

Alignment similarity(int width, int height, float x, float y, double rotation, float scale) {
    const double a = scale * std::cos(rotation), b = scale * std::sin(rotation);
    const double cx = (width - 1) * 0.5, cy = (height - 1) * 0.5;
    return {Matrix{{{a, -b, cx - a * cx + b * cy + x},
                    {b, a, cy - b * cx - a * cy + y}, {0, 0, 1}}}};
}

bool inside(int width, int height, float x, float y) {
    return x >= 0.f && y >= 0.f && x <= width - 1 && y <= height - 1;
}

struct Model {
    Alignment alignment;
    double bias = 0.0;

    Model onGrid(double factor) const {
        const double offset = 0.5 * (factor - 1.0);
        const Matrix fine{{{factor, 0, offset}, {0, factor, offset}, {0, 0, 1}}};
        const Matrix coarse{{{1.0 / factor, 0, -offset / factor},
                             {0, 1.0 / factor, -offset / factor}, {0, 0, 1}}};
        return {{multiply(multiply(fine, alignment.matrix), coarse)}, bias};
    }
};

LuminanceLevel downsample(const LuminanceLevel& in) {
    const int width = ceilDiv(in.width, 2), height = ceilDiv(in.height, 2);
    LuminanceLevel out{width, height, std::vector<float>(size_t(width) * height, nan)};
    #pragma omp parallel for schedule(static) num_threads(threads) if(height >= 64)
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float sum = 0.f;
            int count = 0;
            for (int sy = 2 * y; sy < std::min(2 * y + 2, in.height); ++sy) {
                for (int sx = 2 * x; sx < std::min(2 * x + 2, in.width); ++sx) {
                    const float v = in.values[size_t(sy) * in.width + sx];
                    if (std::isfinite(v)) {
                        sum += v;
                        ++count;
                    }
                }
            }
            if (count >= 2) out.values[size_t(y) * width + x] = sum / count;
        }
    }
    return out;
}

std::vector<LuminanceLevel> pyramid(int width, int height, const HdrFrameView& frame, float exposure) {
    const int stride = ceilDiv(std::max(width, height), finestEdge);
    const int w = ceilDiv(width, stride), h = ceilDiv(height, stride);
    LuminanceLevel first{w, h, std::vector<float>(size_t(w) * h, nan)};
    #pragma omp parallel for schedule(static) num_threads(threads) if(h >= 64)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float sum = 0.f;
            int count = 0;
            bool hasClip = false;
            for (int sy = y * stride; sy < std::min((y + 1) * stride, height); ++sy) {
                for (int sx = x * stride; sx < std::min((x + 1) * stride, width); ++sx) {
                    const size_t i = size_t(sy) * width + sx;
                    hasClip |= normalizePeak(frame.peak[i]) >= clipped;
                    sum += luminance(&frame.rgb[3 * i]);
                    ++count;
                }
            }
            const float mean = sum / count;
            if (!hasClip && mean > black) first.values[size_t(y) * w + x] = std::log(mean / exposure);
        }
    }
    std::vector<LuminanceLevel> levels;
    levels.push_back(std::move(first));
    while (std::min(levels.back().width, levels.back().height) >= 2 * coarsestEdge) {
        auto next = downsample(levels.back());
        levels.push_back(std::move(next));
    }
    return levels;
}

std::vector<LuminanceSample> sampleLevel(const LuminanceLevel& level) {
    const auto valid = std::count_if(level.values.begin(), level.values.end(),
                                    [](float v) { return std::isfinite(v); });
    const int stride = std::max(1, static_cast<int>(std::ceil(std::sqrt(double(valid) / maxSamples))));
    std::vector<LuminanceSample> samples;
    samples.reserve(valid / (stride * stride) + 1);
    for (int y = 0; y < level.height; y += stride) {
        for (int x = 0; x < level.width; x += stride) {
            const float value = level.values[size_t(y) * level.width + x];
            if (std::isfinite(value)) samples.push_back({float(x), float(y), value});
        }
    }
    return samples;
}

class GradientLevel {
public:
    explicit GradientLevel(const LuminanceLevel& level)
        : width(level.width), height(level.height), values_(level.values.size(), {nan, nan, nan}) {
        #pragma omp parallel for schedule(static) num_threads(threads) if(height >= 64)
        for (int y = 1; y < height - 1; ++y) {
            for (int x = 1; x < width - 1; ++x) {
                const size_t i = size_t(y) * width + x;
                values_[i] = {level.values[i],
                              0.5f * (level.values[i + 1] - level.values[i - 1]),
                              0.5f * (level.values[i + width] - level.values[i - width])};
            }
        }
    }

    std::optional<Gradient> sample(float x, float y) const {
        if (!inside(width, height, x, y)) return std::nullopt;
        const int i = static_cast<int>(x), j = static_cast<int>(y);
        const int i1 = std::min(i + 1, width - 1), j1 = std::min(j + 1, height - 1);
        const float fx = x - i, fy = y - j;
        const auto& tl = values_[size_t(j) * width + i];
        const auto& tr = values_[size_t(j) * width + i1];
        const auto& bl = values_[size_t(j1) * width + i];
        const auto& br = values_[size_t(j1) * width + i1];
        Gradient result;
        for (int c = 0; c < 3; ++c) {
            result[c] = (1.f - fy) * ((1.f - fx) * tl[c] + fx * tr[c]) +
                         fy * ((1.f - fx) * bl[c] + fx * br[c]);
            // A masked tap invalidates the sample even at zero weight.
            if (!std::isfinite(result[c])) return std::nullopt;
        }
        return result;
    }

    const int width;
    const int height;

private:
    std::vector<Gradient> values_;
};

struct Candidate {
    Model model;
    float cost = std::numeric_limits<float>::infinity();
    float motion = std::numeric_limits<float>::infinity();
};

bool better(const Candidate& a, const Candidate& b) {
    return a.cost < b.cost || (a.cost == b.cost && a.motion < b.motion);
}

std::pair<float, float> searchCost(const std::vector<LuminanceSample>& samples,
                                  const GradientLevel& source, const Alignment& alignment,
                                  std::vector<float>& residuals) {
    residuals.clear();
    size_t overlap = 0;
    float sum = 0.f;
    for (const auto& sample : samples) {
        const auto [x, y] = alignment.map(sample.x, sample.y);
        if (inside(source.width, source.height, x, y)) ++overlap;
        if (const auto value = source.sample(x, y)) {
            const float residual = (*value)[0] - sample.value;
            residuals.push_back(residual);
            sum += residual;
        }
    }
    if (residuals.size() < 32 || 2 * overlap < samples.size()) {
        return {std::numeric_limits<float>::infinity(), 0.f};
    }
    const float mean = sum / residuals.size();
    float cost = 0.f;
    for (float residual : residuals) {
        const float delta = residual - mean;
        cost += std::min(delta * delta, 0.25f);
    }
    return {cost / residuals.size(), mean};
}

Model search(const std::vector<LuminanceSample>& samples, const GradientLevel& source) {
    constexpr std::array<float, 3> scales{0.96f, 1.f, 1.04f};
    constexpr int steps = 9;
    constexpr int radius = 8;
    constexpr double radians = 0.017453292519943295;
    std::array<Candidate, scales.size() * steps> best{};
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int i = 0; i < static_cast<int>(best.size()); ++i) {
        const float scale = scales[i / steps];
        const double rotation = (i % steps - 4) * (0.5 * radians);
        std::vector<float> residuals;
        residuals.reserve(samples.size());
        for (int y = -radius; y <= radius; ++y) {
            for (int x = -radius; x <= radius; ++x) {
                const auto alignment = similarity(source.width, source.height, float(x), float(y),
                                                  rotation, scale);
                const auto [cost, bias] = searchCost(samples, source, alignment, residuals);
                if (!std::isfinite(cost)) continue;
                const float motion = std::abs(x) + std::abs(y) + float(std::abs(rotation)) +
                                     std::abs(scale - 1.f);
                const Candidate candidate{{alignment, bias}, cost, motion};
                if (better(candidate, best[i])) best[i] = candidate;
            }
        }
    }
    return std::min_element(best.begin(), best.end(), better)->model;
}

struct Normalization {
    double cx;
    double cy;
    double radius;

    Matrix toNormalized() const {
        return {{{1.0 / radius, 0, -cx / radius}, {0, 1.0 / radius, -cy / radius}, {0, 0, 1}}};
    }

    Matrix toPixels() const {
        return {{{radius, 0, cx}, {0, radius, cy}, {0, 0, 1}}};
    }

    Parameters pack(Model model) const {
        const auto h = multiply(multiply(toNormalized(), model.alignment.matrix), toPixels());
        const double scale = 1.0 / h[2][2];
        return {h[0][0] * scale, h[0][1] * scale, h[0][2] * scale,
                h[1][0] * scale, h[1][1] * scale, h[1][2] * scale,
                h[2][0] * scale, h[2][1] * scale, model.bias};
    }

    Model unpack(const Parameters& p) const {
        const Matrix h{{{p[0], p[1], p[2]}, {p[3], p[4], p[5]}, {p[6], p[7], 1.0}}};
        return {{multiply(multiply(toPixels(), h), toNormalized())}, p[8]};
    }
};

struct NormalEquations {
    std::array<Parameters, parameters> hessian{};
    Parameters gradient{};
    double cost = 0.0;
    double absolute = 0.0;
    size_t count = 0;

    void combine(const NormalEquations& part) {
        for (int i = 0; i < parameters; ++i) {
            for (int j = i; j < parameters; ++j) hessian[i][j] += part.hessian[i][j];
            gradient[i] += part.gradient[i];
        }
        cost += part.cost;
        absolute += part.absolute;
        count += part.count;
    }

    double meanCost() const {
        return count ? cost / count : std::numeric_limits<double>::infinity();
    }

    std::optional<Parameters> step(bool homography, double lambda) const {
        std::array<Parameters, parameters> basis{};
        const int n = homography ? parameters : 5;
        if (homography) {
            for (int i = 0; i < n; ++i) basis[i][i] = 1.0;
        } else {
            basis[0][2] = basis[1][5] = basis[2][0] = basis[2][4] = basis[3][3] = basis[4][8] = 1.0;
            basis[3][1] = -1.0;
        }
        // Project into the stage's free parameters, then solve with partial pivoting.
        std::array<std::array<double, parameters + 1>, parameters> m{};
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < parameters; ++k) {
                if (basis[i][k] == 0.0) continue;
                m[i][n] -= basis[i][k] * gradient[k];
                for (int j = 0; j < n; ++j) {
                    m[i][j] += basis[i][k] *
                               std::inner_product(hessian[k].begin(), hessian[k].end(),
                                                  basis[j].begin(), 0.0);
                }
            }
            m[i][i] += lambda * m[i][i] + 1e-12;
        }
        for (int col = 0; col < n; ++col) {
            int pivot = col;
            for (int i = col + 1; i < n; ++i) {
                if (std::abs(m[i][col]) > std::abs(m[pivot][col])) pivot = i;
            }
            std::swap(m[col], m[pivot]);
            if (std::abs(m[col][col]) < 1e-18) return std::nullopt;
            for (int i = col + 1; i < n; ++i) {
                const double factor = m[i][col] / m[col][col];
                for (int j = col; j <= n; ++j) m[i][j] -= factor * m[col][j];
            }
        }
        Parameters delta{};
        Parameters result{};
        for (int i = n - 1; i >= 0; --i) {
            double remaining = m[i][n];
            for (int j = i + 1; j < n; ++j) remaining -= m[i][j] * delta[j];
            delta[i] = remaining / m[i][i];
            if (!std::isfinite(delta[i])) return std::nullopt;
            for (int k = 0; k < parameters; ++k) result[k] += basis[i][k] * delta[i];
        }
        return result;
    }
};

NormalEquations linearize(const std::vector<LuminanceSample>& samples, const GradientLevel& source,
                          const Normalization& frame, const Parameters& p, double huber) {
    std::array<NormalEquations, threads> parts{};
    #pragma omp parallel for schedule(static) num_threads(threads) if(samples.size() >= 4096)
    for (int part = 0; part < threads; ++part) {
        const size_t first = samples.size() * part / threads;
        const size_t last = samples.size() * (part + 1) / threads;
        auto& out = parts[part];
        for (size_t i = first; i < last; ++i) {
            const auto& sample = samples[i];
            const double u = (sample.x - frame.cx) / frame.radius;
            const double v = (sample.y - frame.cy) / frame.radius;
            const double w = p[6] * u + p[7] * v + 1.0;
            if (w <= 0.0) continue;
            const double su = (p[0] * u + p[1] * v + p[2]) / w;
            const double sv = (p[3] * u + p[4] * v + p[5]) / w;
            const auto gradient = source.sample(float(frame.cx + frame.radius * su),
                                                float(frame.cy + frame.radius * sv));
            if (!gradient) continue;
            const auto [value, gx, gy] = *gradient;
            const double residual = double(value - sample.value) - p[8];
            const double gu = gx * frame.radius / w, gv = gy * frame.radius / w;
            const double perspective = -(gu * su + gv * sv);
            const Parameters jacobian{gu * u, gu * v, gu, gv * u, gv * v, gv,
                                      perspective * u, perspective * v, -1.0};
            const double magnitude = std::abs(residual);
            const double weight = magnitude <= huber ? 1.0 : huber / magnitude;
            out.cost += magnitude <= huber ? 0.5 * residual * residual
                                           : huber * (magnitude - 0.5 * huber);
            for (int k = 0; k < parameters; ++k) {
                const double weightedJacobian = weight * jacobian[k];
                for (int j = k; j < parameters; ++j) {
                    out.hessian[k][j] += weightedJacobian * jacobian[j];
                }
                out.gradient[k] += weightedJacobian * residual;
            }
            out.absolute += magnitude;
            ++out.count;
        }
    }
    NormalEquations normal;
    for (const auto& part : parts) normal.combine(part);
    for (int i = 0; i < parameters; ++i) {
        for (int j = 0; j < i; ++j) normal.hessian[i][j] = normal.hessian[j][i];
    }
    const double prior = 1e-2 * normal.count;
    for (int i : {6, 7}) {
        normal.hessian[i][i] += prior;
        normal.gradient[i] += prior * p[i];
        normal.cost += 0.5 * prior * p[i] * p[i];
    }
    return normal;
}

Model refine(const std::vector<LuminanceSample>& samples, const GradientLevel& source, Model model) {
    const Normalization frame{(source.width - 1) * 0.5, (source.height - 1) * 0.5,
                              0.5 * std::hypot(source.width, source.height)};
    auto p = frame.pack(model);
    const auto initial = linearize(samples, source, frame, p, std::numeric_limits<double>::infinity());
    if (initial.count < 32) return model;
    const double huber = 1.345 * std::max(1.25 * initial.absolute / initial.count, 0.01);
    auto current = linearize(samples, source, frame, p, huber);
    const bool homography = std::max(source.width, source.height) >= homographyEdge;
    double lambda = 1e-3;
    for (int iteration = 0; iteration < 40; ++iteration) {
        const auto step = current.step(homography, lambda);
        if (!step) break;
        const auto& d = *step;
        Parameters candidate;
        for (int i = 0; i < parameters; ++i) candidate[i] = p[i] + d[i];
        const auto next = linearize(samples, source, frame, candidate, huber);
        if (next.count * 2 >= current.count && next.meanCost() <= current.meanCost()) {
            p = candidate;
            current = next;
            lambda = std::max(lambda * 0.25, 1e-7);
            const double motion = frame.radius *
                std::max({std::abs(d[2]), std::abs(d[5]), std::abs(d[0]) + std::abs(d[1]),
                          std::abs(d[3]) + std::abs(d[4]), std::abs(d[6]) + std::abs(d[7])});
            if (motion < 1e-3) break;
        } else {
            lambda *= 8.0;
            if (lambda > 1e6) break;
        }
    }
    return frame.unpack(p);
}

HdrAddResult verify(const std::vector<LuminanceSample>& samples, const GradientLevel& source,
                    const Alignment& alignment) {
    size_t overlap = 0, count = 0;
    double meanA = 0.0, meanB = 0.0, varianceA = 0.0, varianceB = 0.0, covariance = 0.0;
    for (auto sample : samples) {
        const auto [x, y] = alignment.map(sample.x, sample.y);
        if (inside(source.width, source.height, x, y)) ++overlap;
        if (const auto value = source.sample(x, y)) {
            ++count;
            const double a = sample.value, b = (*value)[0];
            const double deltaA = a - meanA, deltaB = b - meanB;
            meanA += deltaA / count;
            meanB += deltaB / count;
            varianceA += deltaA * (a - meanA);
            varianceB += deltaB * (b - meanB);
            covariance += deltaA * (b - meanB);
        }
    }
    if (2 * overlap < samples.size() || count < 64) return HdrAddResult::InsufficientOverlap;
    if (varianceA <= 1e-6 * count || varianceB <= 1e-6 * count) return HdrAddResult::InsufficientDetail;
    if (covariance / std::sqrt(varianceA * varianceB) < 0.6) return HdrAddResult::LowCorrelation;
    return HdrAddResult::Added;
}

bool plausible(const Alignment& alignment, int width, int height) {
    const float w = float(width - 1), h = float(height - 1), cx = w * 0.5f, cy = h * 0.5f;
    const auto [x, y] = alignment.map(cx, cy);
    if (!(std::abs(x - cx) < 0.15f * width && std::abs(y - cy) < 0.15f * height)) return false;
    constexpr float maxArea = 1.5f;
    const float maxShift = 0.25f * std::max(width, height);
    const std::array<std::pair<float, float>, 5> points{{{0, 0}, {w, 0}, {0, h}, {w, h}, {cx, cy}}};
    for (const auto& [px, py] : points) {
        const auto [sx, sy] = alignment.map(px, py);
        const double area = alignment.areaScale(px, py);
        if (!(std::hypot(sx - px, sy - py) < maxShift && area >= 1.0 / maxArea && area < maxArea)) {
            return false;
        }
    }
    return true;
}

}  // namespace

std::pair<float, float> Alignment::map(float x, float y) const {
    const auto& m = matrix;
    const double w = m[2][0] * x + m[2][1] * y + m[2][2];
    if (w <= 0.0) return {nan, nan};
    return {float((m[0][0] * x + m[0][1] * y + m[0][2]) / w),
            float((m[1][0] * x + m[1][1] * y + m[1][2]) / w)};
}

double Alignment::areaScale(double x, double y) const {
    const auto& m = matrix;
    const double w = m[2][0] * x + m[2][1] * y + m[2][2];
    const double determinant = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
                               m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                               m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    return determinant / (w * w * w);
}

AlignmentReference::AlignmentReference(int width, int height, const HdrFrameView& reference)
    : width_(width), height_(height) {
    const auto levels = pyramid(width, height, reference, 1.f);
    for (const auto& level : levels) {
        levelSizes_.emplace_back(level.width, level.height);
        samples_.push_back(sampleLevel(level));
    }
}

Registration AlignmentReference::align(const HdrFrameView& source, float exposure) const {
    std::vector<GradientLevel> sourceLevels;
    for (const auto& level : pyramid(width_, height_, source, exposure)) {
        sourceLevels.emplace_back(level);
    }
    const float low = std::log(1.5f * black / exposure);
    const float high = std::log(clipped / (1.5f * exposure));
    std::vector<std::vector<LuminanceSample>> measurable;
    for (const auto& level : samples_) {
        auto& filtered = measurable.emplace_back();
        filtered.reserve(level.size());
        for (auto sample : level) {
            if (sample.value >= low && sample.value < high) filtered.push_back(sample);
        }
    }
    const int coarsest = static_cast<int>(levelSizes_.size()) - 1;
    auto model = search(measurable[coarsest], sourceLevels[coarsest]);
    for (int level = coarsest; level >= 0; --level) {
        if (level < coarsest) model = model.onGrid(2.0);
        model = refine(measurable[level], sourceLevels[level], model);
    }
    int qualityLevel = 0;
    while (qualityLevel < coarsest &&
           std::max(levelSizes_[qualityLevel].first, levelSizes_[qualityLevel].second) > verificationEdge) {
        ++qualityLevel;
    }
    const auto quality = verify(measurable[qualityLevel], sourceLevels[qualityLevel],
                                model.onGrid(std::ldexp(1.0, -qualityLevel)).alignment);
    if (quality != HdrAddResult::Added) return {{}, 1.f, quality};
    const auto full = model.onGrid(ceilDiv(std::max(width_, height_), finestEdge));
    if (!plausible(full.alignment, width_, height_)) return {{}, 1.f, HdrAddResult::ExcessiveMotion};
    const float gain = float(std::exp(full.bias));
    if (!(std::isfinite(gain) && gain > 0.f)) return {{}, 1.f, HdrAddResult::LowCorrelation};
    return {full.alignment, gain, HdrAddResult::Added};
}

}  // namespace flash::rawpipeline::hdr
