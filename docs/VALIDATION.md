# Release validation

v0.2.1 packages the same single-frame processing path as v0.2.0. The production build contains the single-frame Camera2 entry point, FILCamera highlight reconstruction, lens shading, RCD, chroma denoise and color transformation. The old capture bracket, BurstMerge, CalibRaw HDR and AMaZE APIs are available on [compat/v0.2.0](https://github.com/Dingxie-xian/raw-pipeline/tree/compat/v0.2.0) and in the [v0.2.0 release](https://github.com/Dingxie-xian/raw-pipeline/releases/tag/v0.2.0). Apps using those legacy APIs should keep using that version. Apps using `RawPipeline.process(..., SingleRawOptions())` can use the new AAR.

| Check | Result |
| --- | --- |
| Android ARM64 build | `assembleRelease`, `assembleDebugAndroidTest` and `lintRelease` passed on JDK 21, SDK 36, NDK 28.2.13676358 and CMake 3.22.1. Lint reported one ChromeOS x86_64 coverage warning. |
| Same-input output | On Xiaomi 13, two 4096×3072 RAW fixtures ran through the native single-frame entry of both AARs with the display on and the test app in the foreground. All 12 corresponding full Float32 RGB SHA-256 hashes matched. The cases covered CPU, VULKAN_RAW, VULKAN and AUTO, plus highlight and shading bypass cases. Negative and above-one RGB samples were preserved. |
| Camera2 integration | A test app linked to the new release AAR captured and processed two frames on CPU and two on AUTO. AUTO selected VULKAN_RAW. All four were 4096×3072 and completed through the public Kotlin single-frame API. |
| AAR size | 726,484 → 450,486 bytes, a reduction of 38.0%. |

The [cross-device timings](PERFORMANCE.md) are the historical v0.2.0 single-frame measurements. The v0.2.1 replay verifies output equivalence for the tested cases. Those results do not remeasure latency or qualify additional devices.

The release asset and its corresponding source are identified by SHA-256 in [SOURCE_MANIFEST.json](../source/SOURCE_MANIFEST.json) and in the release's checksum file. To inspect the previous snapshot and build record, use the [v0.2.0 validation notes](https://github.com/Dingxie-xian/raw-pipeline/blob/v0.2.0/docs/VALIDATION.md).
