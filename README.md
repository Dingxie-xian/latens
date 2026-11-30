# RAW Pipeline

**A minimal, performance-focused Android Camera2 RAW development library.**

RAW Pipeline v0.2.0 turns one Camera2 Bayer `RAW_SENSOR` frame into scene-linear, interleaved Float32 RGB for downstream computational photography. It keeps the sensor orientation and preserves negative values and highlight headroom. Its design follows **minimal necessary processing**: a short development path that prepares a high-precision image for later algorithms, rather than a complete camera, editor, or JPEG rendering application.

[中文说明](README.zh-CN.md) · [Technology and implementation](docs/TECHNOLOGY.md) · [Performance and measurement limits](docs/PERFORMANCE.md) · [Snapshot validation](docs/VALIDATION.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Single-frame pipeline

```text
Camera2 RAW_SENSOR + matching per-frame metadata
  → RAW16 unpack, CFA / geometry, black and white levels, saturation
  → FILCamera-derived single-frame highlight reconstruction
  → optional lens shading correction
  → RCD demosaic
  → chroma denoise
  → white balance + color transform
  → scene-linear RGB Float32, in sensor orientation
```

The default color transform targets linear sRGB when suitable Camera2 metadata is available; applications can provide an explicit transform. Both highlight reconstruction and lens shading correction can be disabled. Fully clipped information cannot be recovered from a single RAW frame.

The project brings these stages together in a single Android library, with Camera2 metadata handling, device-aware CPU/GPU execution and memory optimizations. The single-frame API runs the path shown above. Additional compatibility interfaces are available in the same library; component attribution and licensing are documented in [third-party notices](THIRD_PARTY_NOTICES.md).

## Performance-oriented execution

- ARM64 CPU path, including FP32 NEON for selected operations and bounded OpenMP parallelism.
- `AUTO` prefers a Vulkan RAW / highlight / lens-shading front end with CPU RCD and later CPU stages; it falls back to CPU when the automatic GPU path cannot be used. `CPU`, `VULKAN_RAW` and `VULKAN` can also be requested explicitly.
- Fused RAW calibration and combined color operations, reusable buffers, and direct native-memory access reduce unnecessary work and copies.
- On three phones, preliminary foreground tests with the same 3840×2880 synthetic RAW measured an `AUTO` warm median of **174–241 ms** in the normal scene. That is processing time, not shutter-to-photo time. Hardware, temperature, image content and route matter; see the [measurement details and test conditions](docs/PERFORMANCE.md).

Supported build target: Android 10 / API 29 or later, `arm64-v8a`, and a Camera2 device exposing a compatible Bayer `RAW_SENSOR` stream. Vulkan is optional for the CPU path. Real-camera capture and output have been tested on Xiaomi 13; synthetic processing and preview have also been exercised on additional phones. Other devices and sensors need validation.

## Use the AAR

The [v0.2.0 AAR](artifacts/rawpipeline-v0.2.0-release.aar) is the original measured ARM64 artifact, SHA-256 `78d695e69f8e2eeba2d6ef6a8b3c44576e2e6ab118d780944cb99cd13f0f9f92`. Add it to the host application's `libs` folder and include it as a local dependency. The host needs the Kotlin standard library.

```kotlin
dependencies {
    implementation(files("libs/rawpipeline-v0.2.0-release.aar"))
}
```

Create `RawSingleCapture` for the camera's `CameraCharacteristics` and RAW size, include its `surface` in the Camera2 session, and supply a settled preview capture result. Perform processing on a worker executor:

```kotlin
import app.flash.rawpipeline.RawPipeline
import app.flash.rawpipeline.RawSingleCapture
import app.flash.rawpipeline.SingleRawOptions
import java.nio.FloatBuffer

val rawCapture = RawSingleCapture(characteristics, rawSize)
// Include rawCapture.surface when creating session, then use a settled previewResult.
rawCapture.capture(session, previewResult, workerExecutor) { result ->
    result.mapCatching { captured ->
        RawPipeline.process(captured, SingleRawOptions()).use { image ->
            val firstRow = FloatBuffer.allocate(image.width * 3)
            image.copyRowsTo(firstRow, firstRow = 0, rowCount = 1)
            firstRow.flip()
            consumeLinearRgb(firstRow, image.width, image.workingColorSpace)
        }
    }.onFailure { error -> reportCaptureError(error) }
}
```

`characteristics`, `rawSize`, `session`, `previewResult`, `workerExecutor`, `consumeLinearRgb` and `reportCaptureError` belong to the host app. Process or copy the captured RAW before the capture callback returns; the camera `Image` is then released automatically. Close each `LinearRgbImage` after use. `copyRowsTo` copies the requested rows; the host must manage its own output buffer.

## Build from source

Requirements: JDK 17 or 21, Android SDK platform 36, Android NDK `28.2.13676358`, CMake `3.22.1`, and Gradle 8.13 through the supplied wrapper. Set `ANDROID_HOME` or configure a local Android SDK path. The first build may download Gradle and Maven dependencies.

```sh
cd source
./gradlew assembleRelease
```

On Windows use `gradlew.bat assembleRelease`. The output is `source/build/outputs/aar/rawpipeline-release.aar`. To build without OpenMP, use `./gradlew assembleRelease -PrawPipelineOpenMp=OFF`. A rebuilt binary can differ from the measured AAR; do not assume a matching hash without verifying it.

The `source/` implementation and build inputs preserve the v0.2.0 snapshot used for the measured artifact. Its public-facing documentation and supplemental license notices were updated for distribution; `SOURCE_MANIFEST.json` records the corresponding source files in each snapshot. The [validation notes](docs/VALIDATION.md) explain its relationship to the original local snapshot.

## License and attribution

Original project contributions in this published snapshot are offered under **AGPL-3.0-only**, except where a file identifies an existing component or another applicable license. The full AGPL text is in [LICENSE](LICENSE). The combined AAR also includes GPL-3.0-only and GPL-3.0-or-later components, plus other third-party material under their own terms. The GPLv3 and AGPLv3 components are combined under section 13 of those licenses; the original licenses of those parts remain in force. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the retained source headers before redistribution.

The source code, build scripts and license notices for the published AAR are in this repository. Distributing a modified application or binary that incorporates this library may trigger corresponding-source and other copyleft obligations. Network interaction with a modified AGPL-covered program can trigger additional source-offer obligations. Review the actual licenses and the way your application combines the code.
