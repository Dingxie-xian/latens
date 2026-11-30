# Latens — Android RAW Image Processing Pipeline

**A minimal RAW → scene-linear RGB pipeline for Android.**

Latens is a minimal RAW development library that preserves the latent image. It is a lightweight Camera2 `RAW_SENSOR` to scene-linear RGB processing pipeline for Android computational photography. Formerly named RAW Pipeline, this Android RAW image processing library converts one Bayer RAW frame and matching camera metadata into interleaved Float32 RGB. It keeps the sensor orientation and preserves negative values and highlight headroom. Its design follows **minimal necessary processing**: a short development path that prepares a high-precision image for later algorithms, rather than a complete camera, editor, or JPEG rendering application.

For HDR and other computational photography workflows, Latens provides a single-frame linear RGB base with optional highlight reconstruction, RCD demosaicing, lens shading correction, and chroma denoising.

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

The project brings these stages together in a single Android library, with Camera2 metadata handling, device-aware CPU/GPU execution and memory optimizations. Component attribution and licensing are documented in [third-party notices](THIRD_PARTY_NOTICES.md).

## Performance-oriented execution

- ARM64 CPU path, including FP32 NEON for selected operations and bounded OpenMP parallelism.
- `AUTO` prefers a Vulkan RAW / highlight / lens-shading front end with CPU RCD and later CPU stages; it falls back to CPU when the automatic GPU path cannot be used. `CPU`, `VULKAN_RAW` and `VULKAN` can also be requested explicitly.
- Fused RAW calibration and combined color operations, reusable buffers, and direct native-memory access reduce unnecessary work and copies.
- On three phones, v0.2.0 foreground tests with the same 3840×2880 synthetic RAW measured an `AUTO` warm median of **174–241 ms** in the normal scene. That is processing time, not shutter-to-photo time. Hardware, temperature, image content and route matter; see the [measurement details and test conditions](docs/PERFORMANCE.md).

Supported build target: Android 10 / API 29 or later, `arm64-v8a`, and a Camera2 device exposing a compatible Bayer `RAW_SENSOR` stream. Vulkan is optional for the CPU path. Real-camera capture and output have been tested on Xiaomi 13; synthetic processing and preview have also been exercised on additional phones. Other devices and sensors need validation.

## Use the AAR

The [v0.3.0 AAR](artifacts/latens-v0.3.0-release.aar) targets ARM64. SHA-256: `41336656edc934b1b6c97984a39f2d1b95f86f2207b5db0bdb3f872e4d113eaf`. Add it to the host application's `libs` folder and include it as a local dependency. The host needs the Kotlin standard library.

```kotlin
dependencies {
    implementation(files("libs/latens-v0.3.0-release.aar"))
}
```

Create `RawSingleCapture` for the camera's `CameraCharacteristics` and RAW size, include its `surface` in the Camera2 session, and supply a settled preview capture result. Perform processing on a worker executor:

```kotlin
import com.dingxie.latens.RawPipeline
import com.dingxie.latens.RawSingleCapture
import com.dingxie.latens.SingleRawOptions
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

When upgrading from v0.2.1, replace imports from `app.flash.rawpipeline` with `com.dingxie.latens` and use the new AAR. The previous package remains available in the [v0.2.1 release](https://github.com/Dingxie-xian/latens-raw/releases/tag/v0.2.1).

## Build from source

Requirements: JDK 17 or 21, Android SDK platform 36, Android NDK `28.2.13676358`, CMake `3.22.1`, and Gradle 8.13 through the supplied wrapper. Set `ANDROID_HOME` or configure a local Android SDK path. The first build may download Gradle and Maven dependencies.

```sh
cd source
./gradlew assembleRelease
```

On Windows use `gradlew.bat assembleRelease`. The output is `source/build/outputs/aar/latens-release.aar`. To build without OpenMP, use `./gradlew assembleRelease -PrawPipelineOpenMp=OFF`. Rebuilt binaries may have a different hash from the release AAR.

The [validation notes](docs/VALIDATION.md) describe the single-frame release. The [compat/v0.2.0 branch](https://github.com/Dingxie-xian/latens-raw/tree/compat/v0.2.0) provides the previous bracket and demosaicing APIs.

## License and attribution

Original project contributions in v0.3.0 are licensed under **GPL-3.0-only**. Third-party code retains its file and component licenses. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md) for the full texts, credits and provenance.

Corresponding source for the AAR is provided with the release. Follow GPLv3's source and notice requirements when distributing the library.
