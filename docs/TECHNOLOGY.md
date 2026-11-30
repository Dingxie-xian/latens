# Technology and processing details

The single-frame API uses Camera2 RAW_SENSOR, per-capture metadata and Bayer geometry. It handles RAW16 strides, the CFA arrangement, per-frame black/white calibration and saturation before lens gain. The FILCamera-derived opposed-channel reconstruction runs on calibrated Bayer data; lens shading then precedes RCD. Chroma denoise, white balance and a color transform finish the path. The result is interleaved RGB Float32 in sensor orientation and may contain negative or above-one values.

`RawSingleCapture` pairs the Camera2 image and metadata using sensor timestamps. Its callback borrows the camera image until the callback returns. `RawPipeline.process` is synchronous and returns an independently owned `LinearRgbImage` that must be closed. Alternatively, callers with their own capture code can provide a matching `RawSensorFrame` and `CameraCharacteristics`.

## Execution routes

| Option | RAW / reconstruction / lens shading | Demosaic and remaining stages |
|---|---|---|
| `CPU` | CPU | CPU RCD, chroma denoise and color |
| `VULKAN_RAW` | Vulkan | CPU RCD, chroma denoise and color |
| `VULKAN` | Vulkan | Vulkan RCD, then CPU chroma denoise and color |
| `AUTO` | Prefer `VULKAN_RAW`; fallback to CPU when needed | CPU RCD, chroma denoise and color |

Query `LinearRgbImage.developmentBackend` for the route actually selected. Explicit GPU modes can fail on unsupported devices; `AUTO` provides the documented fallback. Device capabilities and memory limits are queried by the implementation. GPU synchronization and readback remain part of a complete processing-time measurement.

The implementation combines compatible per-pixel operations, uses ARM64 FP32 NEON for selected loops and bounded OpenMP CPU workers, and reuses buffers in supported paths. `rawPipelineOpenMp=OFF` provides a serial build. `rawPipelineMaxWorkers=1..6` controls the build-time maximum; the default is four. These choices do not make every stage GPU-accelerated, nor do they establish that one route will be fastest on every phone.

## Scope and dependencies

Core code is Kotlin plus C++17 / JNI, GLSL and SPIR-V, built by Android Gradle Plugin, CMake and the Android NDK. The main branch builds the single-frame library. The previous compatibility APIs are available on [compat/v0.2.0](https://github.com/Dingxie-xian/raw-pipeline/tree/compat/v0.2.0). See [third-party notices](../THIRD_PARTY_NOTICES.md) for the included components, provenance and licenses.

The source is a standalone Android library, not a capture UI, file decoder, JPEG encoder or full imaging application. It requires a compatible Camera2 Bayer RAW stream; real sensor support, metadata quality and GPU behavior vary between devices.
