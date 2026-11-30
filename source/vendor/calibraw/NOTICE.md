# CalibRaw HDR

The C++ alignment and fusion code under `src/main/cpp/hdr` is a port of
Duecki and the CalibRaw contributors' GPL-3.0-or-later code at commit
`77e26590d43cfef0d6566d7f2af1feaa1da7bb15`. The original license is in
[COPYING](COPYING).

- [HDR weights, exposure calibration, and deghosting](https://github.com/Duecki1/CalibRaw/blob/77e26590d43cfef0d6566d7f2af1feaa1da7bb15/crates/calibraw-core/src/pipeline/hdr.rs)
- [Homography registration and resampling](https://github.com/Duecki1/CalibRaw/blob/77e26590d43cfef0d6566d7f2af1feaa1da7bb15/crates/calibraw-core/src/pipeline/alignment.rs)
- [Bracket orchestration and sensor footprint](https://github.com/Duecki1/CalibRaw/blob/77e26590d43cfef0d6566d7f2af1feaa1da7bb15/crates/calibraw-gpu/src/pipeline/raw_merge.rs)

Modified on 2026-11-21 for direct Camera2 input and Android NDK use. The port
accepts developed AMaZE camera RGB and an 8-bit sensor footprint map. It uses
the footprint during alignment masking and caps the alignment pyramid at
1024 px. Warp samples are evaluated on demand and motion weights use a grid
of 8 × 8 cells. The two input exposures allow evaluation of both CalibRaw
weighted sums per pixel and writing in place over the reference RGB.
Alignment failures are reported separately and return the reference image.
Calibration uses a regular sample grid on large frames. Color development
and file I/O happen outside this code.

The exposure envelope follows darktable's [RAW HDR merge](https://github.com/darktable-org/darktable/blob/release-5.6.0/src/control/jobs/control_jobs.c)
as credited by CalibRaw. CalibRaw measures gain between bracket frames after
HDRMerge and bases its motion rejection on the temporal merge of Hasinoff et al.,
*Burst photography for high dynamic range and low-light imaging on mobile
cameras* (2016).
