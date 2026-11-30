#pragma once

#include <cstdint>
#include <vector>

namespace flash::rawpipeline {

struct Chroma {
    float cr;
    float cb;
};

// Operates on color differences from scene-linear luminance. The caller owns Y.
class ChromaDenoise {
public:
    ChromaDenoise(const std::vector<float>& rgb, int width, int height, float iso);
    void applyRow(float* row, int width, int y) const;
    Chroma apply(int x, int y, float luma, Chroma original) const;

private:
    struct Cell {
        float luma;
        Chroma guide;
    };

    struct AxisSample {
        int first;
        int second;
        float fraction;
    };

    bool applyFour(float* pixel, int x, AxisSample row) const;
    static AxisSample locate(int pixel, int gridSize);
    void filterScale(int step, const std::vector<Chroma>& input, std::vector<Chroma>& output) const;

    int width_;
    int height_;
    float isoStrength_;
    std::vector<Cell> cells_;
    std::vector<Chroma> filtered_;
    std::vector<uint8_t> guideEdges_;
    std::vector<AxisSample> columns_;
    std::vector<AxisSample> rows_;
};

void denoiseChroma(std::vector<float>& rgb, int width, int height, float iso);

}  // namespace flash::rawpipeline
