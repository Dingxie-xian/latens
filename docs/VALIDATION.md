# Release validation

## Latens v0.3.0

The v0.3.0 release renames the Android package to `com.dingxie.latens` and the AAR and native library to Latens. It uses the v0.2.1 single-frame processing algorithms. The Android ARM64 release, instrumentation build and lint passed with JDK 21, SDK 36, NDK 28.2.13676358 and CMake 3.22.1. The corresponding source archive was independently rebuilt.

On Xiaomi 13, with the screen on and the test activity in the foreground, 12 same-input 4096×3072 replay cases matched the v0.2.1 full Float32 RGB output by SHA-256. They covered CPU, VULKAN_RAW, VULKAN and AUTO, plus highlight and shading bypass cases. An app using the renamed AAR also captured and processed two Camera2 frames on CPU and two on AUTO, which selected VULKAN_RAW. This verifies the tested output and integration; latency was not remeasured for v0.3.0.

## RAW Pipeline v0.2.1

v0.2.1 packages the same single-frame processing path as v0.2.0. The production build contains the single-frame Camera2 entry point, FILCamera highlight reconstruction, lens shading, RCD, chroma denoise and color transformation. The old capture bracket, BurstMerge, CalibRaw HDR and AMaZE APIs are available on [compat/v0.2.0](https://github.com/Dingxie-xian/latens-raw/tree/compat/v0.2.0) and in the [v0.2.0 release](https://github.com/Dingxie-xian/latens-raw/releases/tag/v0.2.0). Apps using those legacy APIs should keep using that version. Single-frame apps can continue using the v0.2.1 AAR with its original package.

| Check | Result |
| --- | --- |
| Android ARM64 build | `assembleRelease`, `assembleDebugAndroidTest` and `lintRelease` passed on JDK 21, SDK 36, NDK 28.2.13676358 and CMake 3.22.1. Lint reported one ChromeOS x86_64 coverage warning. |
| Same-input output | On Xiaomi 13, two 4096×3072 RAW fixtures ran through the native single-frame entry of both AARs with the display on and the test app in the foreground. All 12 corresponding full Float32 RGB SHA-256 hashes matched. The cases covered CPU, VULKAN_RAW, VULKAN and AUTO, plus highlight and shading bypass cases. Negative and above-one RGB samples were preserved. |
| Camera2 integration | A test app linked to the new release AAR captured and processed two frames on CPU and two on AUTO. AUTO selected VULKAN_RAW. All four were 4096×3072 and completed through the public Kotlin single-frame API. |
| AAR size | 726,484 → 450,486 bytes, a reduction of 38.0%. |

The [cross-device timings](PERFORMANCE.md) are the historical v0.2.0 single-frame measurements. The v0.2.1 replay verifies output equivalence for the tested cases. Those results do not remeasure latency or qualify additional devices.

The v0.3.0 release asset and its corresponding source are identified by SHA-256 in [SOURCE_MANIFEST.json](../source/SOURCE_MANIFEST.json) and in the release's checksum file. To inspect the previous snapshot and build record, use the [v0.2.0 validation notes](https://github.com/Dingxie-xian/latens-raw/blob/v0.2.0/docs/VALIDATION.md).
