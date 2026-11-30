// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "librtprocess.h"

namespace librtprocess {

// Android pipeline variant of RCD. Bayer and output RGB are contiguous row-major floats.
// Bayer is already black-subtracted and divided by the sensor white range.
rpError rcd_demosaic_normalized(int width, int height, const float* raw, float* rgb,
                               const unsigned cfa[2][2], float shadingHeadroom);

}  // namespace librtprocess
