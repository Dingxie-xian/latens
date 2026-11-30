# librtprocess demosaicing

This directory uses [CarVac/librtprocess 9a858270acb2096e2e403d932760ee688fcac425](https://github.com/CarVac/librtprocess/tree/9a858270acb2096e2e403d932760ee688fcac425).
AMaZE, the shared border source, and their upstream headers are unmodified.

AMaZE was developed by Emil J. Martinec for RawTherapee. Copyright and other contributors are identified in the individual source files. See [LICENSE.txt](LICENSE.txt) for the distribution terms.

[Ratio Corrected Demosaicing (RCD)](https://github.com/CarVac/librtprocess/blob/9a858270acb2096e2e403d932760ee688fcac425/src/demosaic/rcd.cc) is by Luis Sanz Rodriguez and Ingo Weyrich, with contributions recorded in the source. The pinned source SHA-256 before adaptation was `eab58c2bf6aeff51697e118664d01a6e2a97948c757042d2eb68cdaabfd92683`.

RCD's directional interpolation, tile size, nine-pixel halos, and same-CFA border averages come from that source. The Android adaptation accepts normalized Bayer, scales lens shading headroom within each tile, reuses workspace across OpenMP workers, and writes interleaved RGB directly. It bounds border sampling for small rasters and clears directional halo reads in reused, partial tiles so the output is independent of scheduling.
