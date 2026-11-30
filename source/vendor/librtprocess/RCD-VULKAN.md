# Vulkan RCD

[rcd.comp](../../src/main/cpp/vulkan/shaders/rcd.comp) adapts the ratio correction, directional filters and channel interpolation from [librtprocess rcd.cc at 9a858270acb2096e2e403d932760ee688fcac425](https://github.com/CarVac/librtprocess/blob/9a858270acb2096e2e403d932760ee688fcac425/src/demosaic/rcd.cc). RCD was developed by [Luis Sanz Rodriguez](https://github.com/LuisSR/RCD-Demosaicing). The CPU implementation carries copyright 2017–2018 Luis Sanz Rodriguez and Ingo Weyrich. This shader adaptation uses GPL-3.0-or-later. See [LICENSE.txt](LICENSE.txt).

A workgroup calculates a 16 by 16 output tile with a 10 pixel halo. It stores intermediates in 13,792 bytes of workgroup memory. Each tile reads the input mosaic in full image coordinates, including across output band boundaries. The shader uses the upstream per-channel neighborhood mean on the outer nine sensor pixels and calculates the entire RCD neighborhood at internal tile joins.

The shader divides samples by the per-frame lens shading headroom at input and multiplies the demosaiced result back by that headroom. Interpolation uses the upstream normalized-domain constants and keeps the original linear scale, including values above 1.
