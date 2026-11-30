# RAW Pipeline v0.2.1 source

This is the buildable Android ARM64 source for the published RAW Pipeline v0.2.1 AAR. Its default single-frame path is Camera2 RAW16 calibration → FILCamera-derived highlight reconstruction → optional lens shading → RCD → chroma denoise → white balance and linear Float32 RGB.

## Build

Use JDK 17 or 21, Android SDK 36, NDK 28.2.13676358 and CMake 3.22.1. Set the Android SDK path, then run `./gradlew assembleRelease` (Windows: `gradlew.bat assembleRelease`). The resulting ARM64 AAR is in `build/outputs/aar/`. For a serial build without OpenMP, add `-PrawPipelineOpenMp=OFF`.

## Single-frame API

Create `RawSingleCapture` from the target camera characteristics and RAW size. Add its surface to the Camera2 session and call `capture` with a settled preview result and worker executor. Inside the capture callback call `RawPipeline.process(captured, SingleRawOptions())`; process the borrowed camera image before returning. Close the resulting `LinearRgbImage` when finished. `copyRowsTo` copies Float32 RGB rows to the caller's buffer.

## License and notices

Original project contributions in v0.2.1 are offered under [GPL-3.0-only](LICENSE). Upstream files retain their component licenses.

See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md), the license files and source headers under `vendor/`, and the supplementary [Boost-licensed helper notice](vendor/librtprocess/BOOST-NOTICE.md). The FILCamera directory includes its original notice inventory. Distributors should provide the corresponding source and notices and review their applicable obligations.

`SOURCE_MANIFEST.json` records the source hashes and the SHA-256 of the release AAR.
