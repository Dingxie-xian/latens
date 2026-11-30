# FILCamera opposed highlight reconstruction

Copyright 2026 FILCamera contributors. The source in this directory and the FIL
shader adapter are distributed under GPL-3.0-only. See [LICENSE.txt](LICENSE.txt).

The optimized `highlights.glsl` comes from the local FILCamera single-frame
package based on FILCamera revision `27429cb7cfbf4c6922184d33ecad896add8d619e`.
Its algorithm reference is darktable's `src/iop/hlreconstruct/opposed.c`
(garagecoder, Iain (G'MIC), and Jens Hannoschwalm, GPL-3.0-or-later).
The FILCamera Vulkan code is independently expressed. No darktable source,
application render shaders, film engine, or film assets are used here.

The adapter uses the six optimized highlight passes from the package. It
accepts Camera2 crop-relative RAW16 byte strides and calibration, counts sites
at the sensor white code, and returns the reconstruction from white-balanced
space to sensor space before multiplying by the Camera2 lens shading grid.
The Vulkan device, queue and downstream RCD come from the RAW pipeline.

`src/main/cpp/fil_highlights.cpp` is the CPU adaptation of the same opposed
reconstruction. It uses the same 3 × 3 clipping grid, separable dilation,
opposed-channel estimate and offset thresholds. CPU and GPU floating-point
reductions can round differently.
