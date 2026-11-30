/*
 *  This file is part of RawTherapee.
 *
 *  Copyright (c) 2017-2018 Luis Sanz Rodriguez (luis.sanz.rodriguez(at)gmail(dot)com) and Ingo Weyrich (heckflosse67@gmx.de)
 *
 *  RawTherapee is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  RawTherapee is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with RawTherapee.  If not, see <http://www.gnu.org/licenses/>.
 */
#include "raw_parallel.h"

#include "rcd_normalized.h"

#include <algorithm>
#include <cmath>
#include <memory>

#include "bayerhelper.h"
#include "opthelper.h"
#include "rt_math.h"

#ifdef _OPENMP
#include <omp.h>
#endif

/*
* RATIO CORRECTED DEMOSAICING
* Luis Sanz Rodriguez (luis.sanz.rodriguez(at)gmail(dot)com)
*
* Release 2.3 @ 171125
*
* Original code from https://github.com/LuisSR/RCD-Demosaicing
* Licensed under the GNU GPL version 3
*/

// Tiled version by Ingo Weyrich (heckflosse67@gmx.de)
// Luis Sanz Rodriguez significantly optimised the v 2.3 code and simplified the directional
// coefficients in an exact, shorter and more performant formula.
// In cooperation with Hanno Schwalm (hanno@schwalm-bremen.de) and Luis Sanz Rodriguez this has been tuned for performance.

// Adapted on 2026-11-21 for Camera2's normalized Bayer, tiled workspace reuse and direct
// interleaved RGB output. See the vendored UPSTREAM.md for the revision and changes.
namespace librtprocess {
namespace {

constexpr int tileBorder = 9;
constexpr int tileSize = 194;
constexpr int tileSizeN = tileSize - 2 * tileBorder;
constexpr int tilePixels = tileSize * tileSize;
constexpr int w1 = tileSize, w2 = 2 * tileSize, w3 = 3 * tileSize, w4 = 4 * tileSize;
constexpr float eps = 1e-5f;
constexpr float epssq = 1e-10f;

struct TileScratch {
    float mosaic[tilePixels];
    float channels[3][tilePixels];
    float vh[tilePixels];
    float pq[tilePixels / 2];
    float pHighPass[3][tileSize / 2];
    float qHighPass[3][tileSize / 2];
};

void interpolateBorderSpan(const float* raw, float* rgb, int width, int height,
                           const unsigned cfa[2][2], int row, int first, int end) {
    const int y0 = std::max(0, row - 1);
    const int y1 = std::min(height - 1, row + 1);
    for (int x = first; x < end; ++x) {
        const int x0 = std::max(0, x - 1);
        const int x1 = std::min(width - 1, x + 1);
        float sum[3]{};
        int count[3]{};
        for (int y = y0; y <= y1; ++y) {
            const auto* rawRow = raw + std::size_t(y) * width;
            for (int col = x0; col <= x1; ++col) {
                const unsigned channel = fc(cfa, y, col);
                sum[channel] += rawRow[col];
                ++count[channel];
            }
        }
        const auto position = std::size_t(row) * width + x;
        const unsigned observed = fc(cfa, row, x);
        for (unsigned c = 0; c < 3; ++c) {
            rgb[position * 3 + c] = c == observed ? raw[position] : sum[c] / count[c];
        }
    }
}

}  // namespace

rpError rcd_demosaic_normalized(int width, int height, const float* raw, float* output,
                               const unsigned cfarray[2][2], float shadingHeadroom) {
    if (!validateBayerCfa(3, cfarray)) return RP_WRONG_CFA;
    const int insideHeight = height - 2 * tileBorder;
    const int insideWidth = width - 2 * tileBorder;
    const bool hasInterior = insideHeight > 0 && insideWidth > 0;
#ifdef _OPENMP
    int threadCount = 1;
#endif
    if (hasInterior) {
        const int numTh = (insideHeight - 1) / tileSizeN + 1;
        const int numTw = (insideWidth - 1) / tileSizeN + 1;
        const float inverseHeadroom = 1.f / shadingHeadroom;
#ifdef _OPENMP
        threadCount = std::min(flash::rawpipeline::rawWorkers(std::size_t(width) * height), numTh * numTw);
        auto workspace = std::make_unique<TileScratch[]>(threadCount);
        #pragma omp parallel for schedule(dynamic, 2) collapse(2) num_threads(threadCount) if(threadCount > 1)
#else
        auto workspace = std::make_unique<TileScratch[]>(1);
#endif
        for (int tr = 0; tr < numTh; ++tr) {
            for (int tc = 0; tc < numTw; ++tc) {
#ifdef _OPENMP
                auto& tile = workspace[omp_get_thread_num()];
#else
                auto& tile = workspace[0];
#endif
                const int rowStart = tr * tileSizeN;
                const int rowEnd = std::min(rowStart + tileSize, height);
                const int colStart = tc * tileSizeN;
                const int colEnd = std::min(colStart + tileSize, width);
                const int tileRows = rowEnd - rowStart;
                const int tilecols = colEnd - colStart;
                auto* cfa = tile.mosaic;
                auto* rgb = tile.channels;
                auto* VH_Dir = tile.vh;
                auto* PQ_Dir = tile.pq;
                auto* lpf = PQ_Dir; // reuse buffer; the two passes do not overlap
                // A partial tile must not read directions left by the previous use of this workspace.
                std::fill_n(VH_Dir, tilePixels, 0.f);
                std::fill_n(PQ_Dir, tilePixels / 2, 0.f);

                for (int row = rowStart; row < rowEnd; row++) {
                    const int c0 = fc(cfarray, row, colStart);
                    const int c1 = fc(cfarray, row, colStart + 1);
                    const auto* samples = raw + std::size_t(row) * width;
                    for (int col = colStart, indx = (row - rowStart) * tileSize; col < colEnd; ++col, ++indx) {
                        cfa[indx] = rgb[c0][indx] = rgb[c1][indx] = LIM01(samples[col] * inverseHeadroom);
                    }
                }

                // Step 1: Find cardinal and diagonal interpolation directions
                float bufferV[3][tileSize - 8];

                // Step 1.1: Calculate the square of the vertical and horizontal color difference high pass filter
                for (int row = 3; row < std::min(tileRows - 3, 5); ++row) {
                    for (int col = 4, indx = row * tileSize + col; col < tilecols - 4; ++col, ++indx) {
                        bufferV[row - 3][col - 4] = SQR((cfa[indx - w3] - cfa[indx - w1] - cfa[indx + w1] + cfa[indx + w3]) - 3.f * (cfa[indx - w2] + cfa[indx + w2])  + 6.f * cfa[indx]);
                    }
                }

                // Step 1.2: Obtain the vertical and horizontal directional discrimination strength
                float bufferH[tileSize - 6] ALIGNED16;
                float* V0 = bufferV[0];
                float* V1 = bufferV[1];
                float* V2 = bufferV[2];
                for (int row = 4; row < tileRows - 4; ++row) {
                    for (int col = 3, indx = row * tileSize + col; col < tilecols - 3; ++col, ++indx) {
                        bufferH[col - 3] = SQR((cfa[indx -  3] - cfa[indx -  1] - cfa[indx +  1] + cfa[indx +  3]) - 3.f * (cfa[indx -  2] + cfa[indx +  2]) + 6.f * cfa[indx]);
                    }
                    for (int col = 4, indx = (row + 1) * tileSize + col; col < tilecols - 4; ++col, ++indx) {
                        V2[col - 4] = SQR((cfa[indx - w3] - cfa[indx - w1] - cfa[indx + w1] + cfa[indx + w3]) - 3.f * (cfa[indx - w2] + cfa[indx + w2])  + 6.f * cfa[indx]);
                    }
                    for (int col = 4, indx = row * tileSize + col; col < tilecols - 4; ++col, ++indx) {

                        float V_Stat = std::max(epssq, V0[col - 4] + V1[col - 4] + V2[col - 4]);
                        float H_Stat = std::max(epssq, bufferH[col -  4] + bufferH[col - 3] + bufferH[col -  2]);

                        VH_Dir[indx] = V_Stat / (V_Stat + H_Stat);
                    }
                    // rotate pointers from row0, row1, row2 to row1, row2, row0
                    std::swap(V0, V2);
                    std::swap(V0, V1);
                }

                // Step 2: Low pass filter incorporating green, red and blue local samples from the raw data
                for (int row = 2; row < tileRows - 2; ++row) {
                    for (int col = 2 + (fc(cfarray, row, 0) & 1), indx = row * tileSize + col, lpindx = indx / 2; col < tilecols - 2; col += 2, indx += 2, ++lpindx) {
                        lpf[lpindx] = cfa[indx] +
                                      0.5f * (cfa[indx - w1] + cfa[indx + w1] + cfa[indx - 1] + cfa[indx + 1]) +
                                      0.25f * (cfa[indx - w1 - 1] + cfa[indx - w1 + 1] + cfa[indx + w1 - 1] + cfa[indx + w1 + 1]);
                    }
                }

                // Step 3: Populate the green channel at blue and red CFA positions
                for (int row = 4; row < tileRows - 4; ++row) {
                    for (int col = 4 + (fc(cfarray, row, 0) & 1), indx = row * tileSize + col, lpindx = indx / 2; col < tilecols - 4; col += 2, indx += 2, ++lpindx) {
                        // Cardinal gradients
                        const float cfai = cfa[indx];
                        const float N_Grad = eps + (std::fabs(cfa[indx - w1] - cfa[indx + w1]) + std::fabs(cfai - cfa[indx - w2])) + (std::fabs(cfa[indx - w1] - cfa[indx - w3]) + std::fabs(cfa[indx - w2] - cfa[indx - w4]));
                        const float S_Grad = eps + (std::fabs(cfa[indx - w1] - cfa[indx + w1]) + std::fabs(cfai - cfa[indx + w2])) + (std::fabs(cfa[indx + w1] - cfa[indx + w3]) + std::fabs(cfa[indx + w2] - cfa[indx + w4]));
                        const float W_Grad = eps + (std::fabs(cfa[indx -  1] - cfa[indx +  1]) + std::fabs(cfai - cfa[indx -  2])) + (std::fabs(cfa[indx -  1] - cfa[indx -  3]) + std::fabs(cfa[indx -  2] - cfa[indx -  4]));
                        const float E_Grad = eps + (std::fabs(cfa[indx -  1] - cfa[indx +  1]) + std::fabs(cfai - cfa[indx +  2])) + (std::fabs(cfa[indx +  1] - cfa[indx +  3]) + std::fabs(cfa[indx +  2] - cfa[indx +  4]));

                        // Cardinal pixel estimations
                        const float lpfi = lpf[lpindx];
                        const float N_Est = cfa[indx - w1] * (lpfi + lpfi) / (eps + lpfi + lpf[lpindx - w1]);
                        const float S_Est = cfa[indx + w1] * (lpfi + lpfi) / (eps + lpfi + lpf[lpindx + w1]);
                        const float W_Est = cfa[indx -  1] * (lpfi + lpfi) / (eps + lpfi + lpf[lpindx -  1]);
                        const float E_Est = cfa[indx +  1] * (lpfi + lpfi) / (eps + lpfi + lpf[lpindx +  1]);

                        // Vertical and horizontal estimations
                        const float V_Est = (S_Grad * N_Est + N_Grad * S_Est) / (N_Grad + S_Grad);
                        const float H_Est = (W_Grad * E_Est + E_Grad * W_Est) / (E_Grad + W_Grad);

                        // G@B and G@R interpolation
                        // Refined vertical and horizontal local discrimination
                        const float VH_Central_Value = VH_Dir[indx];
                        const float VH_Neighbourhood_Value = 0.25f * ((VH_Dir[indx - w1 - 1] + VH_Dir[indx - w1 + 1]) + (VH_Dir[indx + w1 - 1] + VH_Dir[indx + w1 + 1]));

                        const float VH_Disc = std::fabs(0.5f - VH_Central_Value) < std::fabs(0.5f - VH_Neighbourhood_Value) ? VH_Neighbourhood_Value : VH_Central_Value;
                        rgb[1][indx] = intp(VH_Disc, H_Est, V_Est);
                    }
                }

                /**
                * STEP 4: Populate the red and blue channels
                */

                // Steps 4.0 and 4.1. Each discrimination row consumes only three
                // high-pass rows. Keep those rows in the worker's tile workspace.
                const auto diagonals = [&](int row, int slot) {
                    auto& p = tile.pHighPass[slot];
                    auto& q = tile.qHighPass[slot];
                    for (int col = 3, idx = row * tileSize + col; col < tilecols - 3; col += 2, idx += 2) {
                        p[col / 2] = SQR((cfa[idx - w3 - 3] - cfa[idx - w1 - 1] - cfa[idx + w1 + 1] + cfa[idx + w3 + 3]) - 3.f * (cfa[idx - w2 - 2] + cfa[idx + w2 + 2]) + 6.f * cfa[idx]);
                        q[col / 2] = SQR((cfa[idx - w3 + 3] - cfa[idx - w1 + 1] - cfa[idx + w1 - 1] + cfa[idx + w3 - 3]) - 3.f * (cfa[idx - w2 + 2] + cfa[idx + w2 - 2]) + 6.f * cfa[idx]);
                    }
                    // The original full planes were zero outside the computed span.
                    const int last = (tilecols - 3) / 2;
                    p[0] = q[0] = 0.f;
                    p[last] = q[last] = 0.f;
                };

                diagonals(3, 0);
                diagonals(4, 1);
                int above = 0;
                int center = 1;
                int below = 2;
                for (int row = 4; row < tileRows - 4; ++row) {
                    diagonals(row + 1, below);
                    const auto& p = tile.pHighPass;
                    const auto& q = tile.qHighPass;
                    for (int col = 4 + (fc(cfarray, row, 0) & 1); col < tilecols - 4; col += 2) {
                        const int x = col / 2;
                        const int left = (col - 1) / 2;
                        const float P_Stat = std::max(epssq, p[above][left] + p[center][x] + p[below][left + 1]);
                        const float Q_Stat = std::max(epssq, q[above][left + 1] + q[center][x] + q[below][left]);
                        PQ_Dir[row * (tileSize / 2) + x] = P_Stat / (P_Stat + Q_Stat);
                    }
                    const int next = above;
                    above = center;
                    center = below;
                    below = next;
                }

                // Step 4.2: Populate the red and blue channels at blue and red CFA positions
                for (int row = 4; row < tileRows - 4; ++row) {
                    for (int col = 4 + (fc(cfarray, row, 0) & 1), indx = row * tileSize + col, c = 2 - fc(cfarray, row, col), pqindx = indx / 2, pqindx2 = (indx - w1 - 1) / 2, pqindx3 = (indx + w1 - 1) / 2; col < tilecols - 4; col += 2, indx += 2, ++pqindx, ++pqindx2, ++pqindx3) {

                        // Refined P/Q diagonal local discrimination
                        float PQ_Central_Value   = PQ_Dir[pqindx];
                        float PQ_Neighbourhood_Value = 0.25f * (PQ_Dir[pqindx2] + PQ_Dir[pqindx2 + 1] + PQ_Dir[pqindx3] + PQ_Dir[pqindx3 + 1]);

                        float PQ_Disc = (std::fabs(0.5f - PQ_Central_Value) < std::fabs(0.5f - PQ_Neighbourhood_Value)) ? PQ_Neighbourhood_Value : PQ_Central_Value;

                        // Diagonal gradients
                        float NW_Grad = eps + std::fabs(rgb[c][indx - w1 - 1] - rgb[c][indx + w1 + 1]) + std::fabs(rgb[c][indx - w1 - 1] - rgb[c][indx - w3 - 3]) + std::fabs(rgb[1][indx] - rgb[1][indx - w2 - 2]);
                        float NE_Grad = eps + std::fabs(rgb[c][indx - w1 + 1] - rgb[c][indx + w1 - 1]) + std::fabs(rgb[c][indx - w1 + 1] - rgb[c][indx - w3 + 3]) + std::fabs(rgb[1][indx] - rgb[1][indx - w2 + 2]);
                        float SW_Grad = eps + std::fabs(rgb[c][indx - w1 + 1] - rgb[c][indx + w1 - 1]) + std::fabs(rgb[c][indx + w1 - 1] - rgb[c][indx + w3 - 3]) + std::fabs(rgb[1][indx] - rgb[1][indx + w2 - 2]);
                        float SE_Grad = eps + std::fabs(rgb[c][indx - w1 - 1] - rgb[c][indx + w1 + 1]) + std::fabs(rgb[c][indx + w1 + 1] - rgb[c][indx + w3 + 3]) + std::fabs(rgb[1][indx] - rgb[1][indx + w2 + 2]);

                        // Diagonal colour differences
                        float NW_Est = rgb[c][indx - w1 - 1] - rgb[1][indx - w1 - 1];
                        float NE_Est = rgb[c][indx - w1 + 1] - rgb[1][indx - w1 + 1];
                        float SW_Est = rgb[c][indx + w1 - 1] - rgb[1][indx + w1 - 1];
                        float SE_Est = rgb[c][indx + w1 + 1] - rgb[1][indx + w1 + 1];

                        // P/Q estimations
                        float P_Est = (NW_Grad * SE_Est + SE_Grad * NW_Est) / (NW_Grad + SE_Grad);
                        float Q_Est = (NE_Grad * SW_Est + SW_Grad * NE_Est) / (NE_Grad + SW_Grad);

                        // R@B and B@R interpolation
                        rgb[c][indx] = rgb[1][indx] + intp(PQ_Disc, Q_Est, P_Est);
                    }
                }

                // Step 4.3: Populate red and blue for the exported green CFA sites. Nearer
                // the tile edge, their far RGB taps have not all been interpolated.
                for (int row = tileBorder; row < tileRows - tileBorder; ++row) {
                    const int greenPhase = fc(cfarray, row, 1) & 1;
                    const int firstGreen = tileBorder + ((tileBorder ^ greenPhase) & 1);
                    for (int col = firstGreen, indx = row * tileSize + col; col < tilecols - tileBorder; col += 2, indx += 2) {

                        // Refined vertical and horizontal local discrimination
                        float VH_Central_Value = VH_Dir[indx];
                        float VH_Neighbourhood_Value = 0.25f * ((VH_Dir[indx - w1 - 1] + VH_Dir[indx - w1 + 1]) + (VH_Dir[indx + w1 - 1] + VH_Dir[indx + w1 + 1]));

                        float VH_Disc = (std::fabs(0.5f - VH_Central_Value) < std::fabs(0.5f - VH_Neighbourhood_Value)) ? VH_Neighbourhood_Value : VH_Central_Value;
                        float rgb1 = rgb[1][indx];
                        float N1 = eps + std::fabs(rgb1 - rgb[1][indx - w2]);
                        float S1 = eps + std::fabs(rgb1 - rgb[1][indx + w2]);
                        float W1 = eps + std::fabs(rgb1 - rgb[1][indx -  2]);
                        float E1 = eps + std::fabs(rgb1 - rgb[1][indx +  2]);

                        float rgb1mw1 = rgb[1][indx - w1];
                        float rgb1pw1 = rgb[1][indx + w1];
                        float rgb1m1 = rgb[1][indx - 1];
                        float rgb1p1 = rgb[1][indx + 1];
                        for (int c = 0; c <= 2; c += 2) {
                            // Cardinal gradients
                            float SNabs = std::fabs(rgb[c][indx - w1] - rgb[c][indx + w1]);
                            float EWabs = std::fabs(rgb[c][indx -  1] - rgb[c][indx +  1]);
                            float N_Grad = N1 + SNabs + std::fabs(rgb[c][indx - w1] - rgb[c][indx - w3]);
                            float S_Grad = S1 + SNabs + std::fabs(rgb[c][indx + w1] - rgb[c][indx + w3]);
                            float W_Grad = W1 + EWabs + std::fabs(rgb[c][indx -  1] - rgb[c][indx -  3]);
                            float E_Grad = E1 + EWabs + std::fabs(rgb[c][indx +  1] - rgb[c][indx +  3]);

                            // Cardinal colour differences
                            float N_Est = rgb[c][indx - w1] - rgb1mw1;
                            float S_Est = rgb[c][indx + w1] - rgb1pw1;
                            float W_Est = rgb[c][indx -  1] - rgb1m1;
                            float E_Est = rgb[c][indx +  1] - rgb1p1;

                            // Vertical and horizontal estimations
                            float V_Est = (N_Grad * S_Est + S_Grad * N_Est) / (N_Grad + S_Grad);
                            float H_Est = (E_Grad * W_Est + W_Grad * E_Est) / (E_Grad + W_Grad);

                            // R@G and B@G interpolation
                            rgb[c][indx] = rgb1 + intp(VH_Disc, H_Est, V_Est);
                        }
                    }
                }

                for (int row = tileBorder; row < tileRows - tileBorder; ++row) {
                    auto* out = output + (std::size_t(rowStart + row) * width + colStart) * 3;
                    for (int col = tileBorder; col < tilecols - tileBorder; ++col) {
                        const int idx = row * tileSize + col;
                        out[3 * col] = std::max(0.f, rgb[0][idx] * shadingHeadroom);
                        out[3 * col + 1] = std::max(0.f, rgb[1][idx] * shadingHeadroom);
                        out[3 * col + 2] = std::max(0.f, rgb[2][idx] * shadingHeadroom);
                    }
                }
            }
        }
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(threadCount) if(threadCount > 1)
#endif
    for (int y = 0; y < height; ++y) {
        if (!hasInterior || y < tileBorder || y >= height - tileBorder) {
            interpolateBorderSpan(raw, output, width, height, cfarray, y, 0, width);
        } else {
            interpolateBorderSpan(raw, output, width, height, cfarray, y, 0, tileBorder);
            interpolateBorderSpan(raw, output, width, height, cfarray, y, width - tileBorder, width);
        }
    }
    return RP_NO_ERROR;
}

}  // namespace librtprocess

