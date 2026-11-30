# Third-party notices and source provenance

The original license texts, file headers and attribution notices remain attached to the included code. This document summarizes the v0.2.1 source snapshot; it does not replace individual license texts or grant additional rights.

| Component | Use in this snapshot | Upstream and applicable terms |
|---|---|---|
| FILCamera contributors | Opposed-channel single-frame highlight reconstruction shader and an adapted CPU implementation. The reconstruction algorithm references work by garagecoder, Iain (G'MIC), and Jens Hannoschwalm in darktable. | [FILCamera `27429cb7`](https://github.com/c52e/filcamera/tree/27429cb7cfbf4c6922184d33ecad896add8d619e); adapted FILCamera implementation GPL-3.0-only. [Original license](source/vendor/filcamera/LICENSE.txt), [provenance and modifications](source/vendor/filcamera/UPSTREAM.md). The referenced darktable algorithm is GPL-3.0-or-later; the FILCamera GPU implementation is independently expressed. |
| librtprocess / RawTherapee contributors | RCD demosaic for CPU and Vulkan. RCD is attributed to Luis Sanz Rodriguez and Ingo Weyrich. | [librtprocess `9a858270`](https://github.com/CarVac/librtprocess/tree/9a858270acb2096e2e403d932760ee688fcac425); GPL-3.0-or-later. [License](source/vendor/librtprocess/LICENSE.txt), [changes](source/vendor/librtprocess/UPSTREAM.md), [RCD Vulkan attribution](source/vendor/librtprocess/RCD-VULKAN.md). |
| Naoki Shibata and contributors; Ingo Weyrich | SLEEF-derived helper headers bundled in the librtprocess source, including `helpersse2.h`, `sleef.h`, and `sleefsseavx.h`; the individual headers retain their copyright and modification notices. | Boost Software License 1.0. [Full license text](licenses/Boost-1.0.txt), [source-tree notice](source/vendor/librtprocess/BOOST-NOTICE.md). |
| adityawarmanfw and Rawr contributors | Reference for Camera2 RAW16 input and calibration. | [Rawr `5b9f5cef`](https://github.com/adityawarmanfw/rawr/tree/5b9f5cef0f03dbef2dab7fdc9d2664bbcc518078). |
| Android NDK / LLVM, OpenMP and compiler runtimes | Native Android build and the published AAR; default build statically links the NDK OpenMP runtime. | Android NDK r28c `28.2.13676358`; retain [toolchain notice](source/vendor/android-ndk-r28c/NOTICE.toolchain) and [NDK notice](source/vendor/android-ndk-r28c/NOTICE). Individual licenses are identified within those files. |
| Kotlin standard library and JetBrains annotations | Kotlin API and its standard-library dependency supplied by the host. | Apache-2.0; versions and upstream references are recorded in [the module dependency inventory](source/THIRD_PARTY_LICENSES.md). |
| Gradle, Android Gradle Plugin and CMake | Build tools, not a claim that their complete source is embedded in the AAR. | Gradle and AGP: Apache-2.0; CMake: BSD-3-Clause. Exact build versions are recorded in [the module dependency inventory](source/THIRD_PARTY_LICENSES.md). |

The complete [FILCamera upstream notices](licenses/upstream/FILCamera-THIRD_PARTY_NOTICES.md) are preserved at the pinned revision. They also describe other features of the upstream application.

See [GPLv3](LICENSE), [Boost 1.0](licenses/Boost-1.0.txt) and the individual component notices. The older [compat/v0.2.0 snapshot](https://github.com/Dingxie-xian/raw-pipeline/tree/compat/v0.2.0) carries its own notices and licenses.
