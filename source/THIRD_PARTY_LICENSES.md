# 第三方来源和许可证

本清单适用于 RAW Pipeline v0.2.1。各组件沿用原许可证，源文件中的版权声明随源码保留。

| 组件 | 上游固定版本和许可证 | 本模块的文件及改动 |
| --- | --- | --- |
| FILCamera | 本地 FILCamera 单帧接入包，基于 `27429cb7cfbf4c6922184d33ecad896add8d619e` · [GPL-3.0-only 许可文本](vendor/filcamera/LICENSE.txt) | 复用优化版 opposed 重建着色器，适配 Camera2 元数据和 Vulkan 资源。CPU 回退按同一算法移植。[来源与适配](vendor/filcamera/UPSTREAM.md) |
| librtprocess | [CarVac/librtprocess `9a858270acb2096e2e403d932760ee688fcac425`](https://github.com/CarVac/librtprocess/tree/9a858270acb2096e2e403d932760ee688fcac425) · [GPL-3.0-or-later 许可文本](vendor/librtprocess/LICENSE.txt) | RCD 的 CPU 改动位于 `src/demosaic/rcd.cc`、`src/include/rcd_normalized.h` 和 Vulkan 着色器。[原作者和改动](vendor/librtprocess/UPSTREAM.md) · [RCD 着色器](vendor/librtprocess/RCD-VULKAN.md) |
| Rawr | [adityawarmanfw/rawr `5b9f5cef0f03dbef2dab7fdc9d2664bbcc518078`](https://github.com/adityawarmanfw/rawr/tree/5b9f5cef0f03dbef2dab7fdc9d2664bbcc518078) | Camera2 RAW16 接入与校准参考。 |
| LLVM OpenMP、C++ 运行库及编译器运行库 | [Android LLVM `97a699bf4812a18fb657c2779f5296a4ab2694d2`](https://android.googlesource.com/toolchain/llvm-project/+/97a699bf4812a18fb657c2779f5296a4ab2694d2)，来自 Android NDK r28c `28.2.13676358`。各项许可见原始 [NOTICE.toolchain](vendor/android-ndk-r28c/NOTICE.toolchain) 和 [NOTICE](vendor/android-ndk-r28c/NOTICE)。 | NDK 原装静态 OpenMP 和工具链运行库。源码无本地改动；CMake 统一链接设置。 |
| Kotlin 标准库 | [JetBrains/kotlin `693c44ee79f62895a9b92bdd60fdd7a9bc29a975`](https://github.com/JetBrains/kotlin/tree/693c44ee79f62895a9b92bdd60fdd7a9bc29a975) · `2.2.20` · [Apache-2.0](https://github.com/JetBrains/kotlin/blob/693c44ee79f62895a9b92bdd60fdd7a9bc29a975/license/LICENSE.txt) | Kotlin 构建插件和标准库按版本解析，无源码改动。AAR 消费者提供标准库。标准库 JAR 的 SHA-256 为 `8836ccffd3585fadda9901244b20d42901d2f3cd581058d8434e2ffabcf3a3e7`。 |
| JetBrains annotations | [JetBrains/java-annotations](https://github.com/JetBrains/java-annotations) · `org.jetbrains:annotations:13.0` · Apache-2.0 | Kotlin 标准库的传递依赖，按 Maven 构件固定且未改动。JAR 的 SHA-256 为 `ace2a10dc8e2d5fd34925ecac03e4988b2c0f851650c94b8cef49ba1bd111478`。 |

本模块用 [Gradle `073314332697ba45c16c0a0ce1891fa6794179ff`](https://github.com/gradle/gradle/tree/073314332697ba45c16c0a0ce1891fa6794179ff) 的 8.13 Wrapper、[Android Gradle Plugin](https://android.googlesource.com/platform/tools/base/) `8.11.1`、Android SDK 36、NDK r28c、[CMake](https://github.com/Kitware/CMake) `3.22.1` 和 JDK 17 或 21 构建。Gradle 和 AGP 采用 Apache-2.0，CMake 采用 BSD-3-Clause。AGP 用原始 Google Maven 构件固定，JAR 的 SHA-256 为 `3f71d6d3bf4226a2c83131fe28980842f834b84375f04bf124cb00ab72506ea2`。既有 GLSL 文件通过同版 NDK 内的 `glslc` 生成 SPIR-V。

## 对应源码归档

从本模块目录运行以下命令。归档包含本模块的源码、Gradle Wrapper、CMake、着色器及其脚本、第三方许可证和测试。`SOURCE_MANIFEST.json` 记录被归档文件与对应 AAR 的 SHA-256。

```powershell
.\gradlew.bat assembleRelease
python tools/package_source.py build/outputs/source/rawpipeline-source.zip --artifact build/outputs/aar/rawpipeline-release.aar
```

未来发行宿主 APK 时同步归档**构建该 APK 的宿主源码和构建脚本**、实际使用的本模块源码、第三方声明和构建配置，并给该版本的 APK 提供对应源码下载入口。保留版本、APK 与源码归档的散列。上面的归档脚本覆盖本库，宿主的发行过程需要把宿主纳入同一版本记录。
