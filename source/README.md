# RAW Pipeline v0.2.0 source

This is the buildable Android ARM64 source for the published RAW Pipeline v0.2.0 AAR. Its default single-frame path is Camera2 RAW16 calibration → FILCamera-derived highlight reconstruction → optional lens shading → RCD → chroma denoise → white balance and linear Float32 RGB. The library also provides additional compatibility interfaces; see the component notices for the included implementations and their licenses.

## Build

Use JDK 17 or 21, Android SDK 36, NDK 28.2.13676358 and CMake 3.22.1. Set the Android SDK path, then run `./gradlew assembleRelease` (Windows: `gradlew.bat assembleRelease`). The resulting ARM64 AAR is in `build/outputs/aar/`. For a serial build without OpenMP, add `-PrawPipelineOpenMp=OFF`.

## Single-frame API

Create `RawSingleCapture` from the target camera characteristics and RAW size. Add its surface to the Camera2 session and call `capture` with a settled preview result and worker executor. Inside the capture callback call `RawPipeline.process(captured, SingleRawOptions())`; process the borrowed camera image before returning. Close the resulting `LinearRgbImage` when finished. `copyRowsTo` copies Float32 RGB rows to the caller's buffer.

## License and notices

Original project contributions in this published snapshot are offered under AGPL-3.0-only unless a file identifies an existing component or another applicable license. The AGPL text is in [vendor/burstmerge/LICENSE](vendor/burstmerge/LICENSE). The combined library contains GPL-3.0-only and GPL-3.0-or-later components, as well as other components under their own terms. GPLv3 and AGPLv3 components are combined under section 13 of those licenses; the original licenses remain applicable to their respective parts.

See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md), the license files and source headers under `vendor/`, and the supplementary [Boost-licensed helper notice](vendor/librtprocess/BOOST-NOTICE.md). Complete upstream notice inventories for FILCamera, Rawr and CalibRaw are retained in their respective vendor directories; they can describe upstream components not included in this library. Distributors should provide the corresponding source and notices and review their applicable obligations.

`SOURCE_MANIFEST.json` records the source files in this snapshot and the SHA-256 of the original measured AAR. The implementation and build inputs are from the original v0.2.0 snapshot; public-facing documentation and supplemental license notices were updated for distribution.
