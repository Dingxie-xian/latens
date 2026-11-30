# 第三方来源和许可证

本清单适用于 `modkuai`。原许可证及源文件中的版权声明按各自组件保留。`BurstMerge` 移植部分随上游 AGPL-3.0 提供，已有 CalibRaw 文件继续采用 GPL-3.0-or-later。

| 组件 | 上游固定版本和许可证 | 本模块的文件及改动 |
| --- | --- | --- |
| FILCamera | 本地 FILCamera 单帧接入包，基于 `27429cb7cfbf4c6922184d33ecad896add8d619e` · [GPL-3.0-only 许可文本](vendor/filcamera/LICENSE.txt) | 复用优化版 opposed 重建着色器，适配 Camera2 元数据和 Vulkan 资源。CPU 回退按同一算法移植。[来源与适配](vendor/filcamera/UPSTREAM.md) |
| BurstMerge | [HeMu32/BurstMerge `1f845f972b88b35b91333b5de364ff25e9de9600`](https://github.com/HeMu32/BurstMerge/tree/1f845f972b88b35b91333b5de364ff25e9de9600) · [原始 AGPL-3.0](vendor/burstmerge/LICENSE) | CPU Standard + Spatial。Frequency 和 Dense 的原始实现随源码提供。[文件级改动和归属](vendor/burstmerge/UPSTREAM.md) |
| CalibRaw | [Duecki1/CalibRaw `77e26590d43cfef0d6566d7f2af1feaa1da7bb15`](https://github.com/Duecki1/CalibRaw/tree/77e26590d43cfef0d6566d7f2af1feaa1da7bb15) · [原始 GPL-3.0-or-later 项目许可文本](vendor/calibraw/COPYING) | [CalibRaw Android C++](src/main/cpp/hdr)。既有 RGB 对照路径。[原始归属、改动和 darktable 来源](vendor/calibraw/NOTICE.md) |
| librtprocess | [CarVac/librtprocess `9a858270acb2096e2e403d932760ee688fcac425`](https://github.com/CarVac/librtprocess/tree/9a858270acb2096e2e403d932760ee688fcac425) · [GPL-3.0-or-later 许可文本](vendor/librtprocess/LICENSE.txt) | CPU AMaZE、边界和头文件按原样使用。RCD 既有改动位于 `src/demosaic/rcd.cc`、`src/include/rcd_normalized.h` 和 Vulkan 着色器。[原作者和改动](vendor/librtprocess/UPSTREAM.md) · [RCD 着色器](vendor/librtprocess/RCD-VULKAN.md) |
| Rawr | [adityawarmanfw/rawr `5b9f5cef0f03dbef2dab7fdc9d2664bbcc518078`](https://github.com/adityawarmanfw/rawr/tree/5b9f5cef0f03dbef2dab7fdc9d2664bbcc518078) · [GPL-3.0-only 许可文本](vendor/rawr-amaze/COPYING) | 已有 Rawr Vulkan AMaZE 和 RAW16 校准参考。WGSL、SPIR-V 重建脚本、原始归属以及 Android 输入、输出适配均在对应目录。[归属及改动](vendor/rawr-amaze/UPSTREAM.md) · [版权声明](vendor/rawr-amaze/NOTICE-RAWR) · [组件 NOTICE](vendor/rawr-amaze/NOTICE.md) |
| LLVM OpenMP、C++ 运行库及编译器运行库 | [Android LLVM `97a699bf4812a18fb657c2779f5296a4ab2694d2`](https://android.googlesource.com/toolchain/llvm-project/+/97a699bf4812a18fb657c2779f5296a4ab2694d2)，来自 Android NDK r28c `28.2.13676358`。各项许可见原始 [NOTICE.toolchain](vendor/android-ndk-r28c/NOTICE.toolchain) 和 [NOTICE](vendor/android-ndk-r28c/NOTICE)。 | NDK 原装静态 OpenMP 和工具链运行库。源码无本地改动；CMake 统一链接设置。 |
| Kotlin 标准库 | [JetBrains/kotlin `693c44ee79f62895a9b92bdd60fdd7a9bc29a975`](https://github.com/JetBrains/kotlin/tree/693c44ee79f62895a9b92bdd60fdd7a9bc29a975) · `2.2.20` · [Apache-2.0](https://github.com/JetBrains/kotlin/blob/693c44ee79f62895a9b92bdd60fdd7a9bc29a975/license/LICENSE.txt) | Kotlin 构建插件和标准库按版本解析，无源码改动。AAR 消费者提供标准库。标准库 JAR 的 SHA-256 为 `8836ccffd3585fadda9901244b20d42901d2f3cd581058d8434e2ffabcf3a3e7`。 |
| JetBrains annotations | [JetBrains/java-annotations](https://github.com/JetBrains/java-annotations) · `org.jetbrains:annotations:13.0` · Apache-2.0 | Kotlin 标准库的传递依赖，按 Maven 构件固定且未改动。JAR 的 SHA-256 为 `ace2a10dc8e2d5fd34925ecac03e4988b2c0f851650c94b8cef49ba1bd111478`。 |

本模块用 [Gradle `073314332697ba45c16c0a0ce1891fa6794179ff`](https://github.com/gradle/gradle/tree/073314332697ba45c16c0a0ce1891fa6794179ff) 的 8.13 Wrapper、[Android Gradle Plugin](https://android.googlesource.com/platform/tools/base/) `8.11.1`、Android SDK 36、NDK r28c、[CMake](https://github.com/Kitware/CMake) `3.22.1` 和 JDK 17 或 21 构建。Gradle 和 AGP 采用 Apache-2.0，CMake 采用 BSD-3-Clause。AGP 用原始 Google Maven 构件固定，JAR 的 SHA-256 为 `3f71d6d3bf4226a2c83131fe28980842f834b84375f04bf124cb00ab72506ea2`。既有 GLSL 文件通过同版 NDK 内的 `glslc` 生成 SPIR-V。Rawr WGSL 及已有 SPIR-V 随源码提供，重建脚本记录需要的外部工具。

可选 DNG 样本回放只在桌面测试使用。它读取现有样本的传感器码值，不进入 APK。测试环境包括 [rawpy 0.27.0 `326494be83cb721d641579c1c68e6a2a0ba04e14`](https://github.com/letmaik/rawpy/tree/326494be83cb721d641579c1c68e6a2a0ba04e14)（MIT，并使用 LibRaw）、[tifffile 2026.6.1 `83b0db69fe458ccb0b4ea6f4f2053329127422b8`](https://github.com/cgohlke/tifffile/tree/83b0db69fe458ccb0b4ea6f4f2053329127422b8)（BSD-3-Clause）及 [NumPy 2.4.6 `b832a09cf2a169c833dd2371e7c07aa00b293242`](https://github.com/numpy/numpy/tree/b832a09cf2a169c833dd2371e7c07aa00b293242)（BSD-3-Clause，安装包附依赖声明）。三者均按发布版使用，未修改源码。

## 对应源码归档

从 `modkuai` 根目录运行以下命令。归档包含本模块的源码、Gradle Wrapper、CMake、着色器及其脚本、第三方许可证和测试。`SOURCE_MANIFEST.json` 记录被归档文件与对应 AAR 的 SHA-256。

```powershell
.\gradlew.bat assembleRelease
python tools/package_source.py build/outputs/source/rawpipeline-source.zip --artifact build/outputs/aar/rawpipeline-release.aar
```

未来发行宿主 APK 时同步归档**构建该 APK 的宿主源码和构建脚本**、实际使用的本模块源码、第三方声明和构建配置，并给该版本的 APK 提供对应源码下载入口。保留版本、APK 与源码归档的散列。上面的归档脚本覆盖独立 `modkuai`，宿主的发行过程需要把宿主纳入同一版本记录。

## v0.2.0 调度调整

本地改造的 RCD 保留 librtprocess 原有来源和许可，P/Q 高通结果按三行复用。随库保留的 BurstMerge 任务执行器增加无 OpenMP 构建开关。版本未新增第三方组件。
