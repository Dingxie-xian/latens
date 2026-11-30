# Latens — Android RAW Processing Pipeline

**面向 Android Camera2 的极简、高性能 RAW 显影管线。**

Latens（原名 RAW Pipeline）将一帧 Android Camera2 Bayer `RAW_SENSOR` 和同帧相机元数据转换为场景线性的 Float32 RGB，为 HDR 和其他计算摄影算法提供高精度底图。它遵循“最小必要处理”：保留传感器方向、负值和超过 1.0 的高光余量，专注 RAW 显影，不承担完整相机应用或 JPEG 风格渲染的职责。

[English](README.md) · [技术与实现](docs/TECHNOLOGY.md) · [性能及测试边界](docs/PERFORMANCE.md) · [第三方来源与许可证](THIRD_PARTY_NOTICES.md)

```text
Camera2 RAW_SENSOR 与同帧元数据
  → RAW16 解包、CFA/传感器几何、黑白电平与饱和标记
  → FILCamera 单帧高光重建
  → 可选镜头阴影校正
  → RCD 去马赛克
  → 色度降噪
  → 白平衡与色彩变换
  → 传感器方向的线性 RGB Float32
```

当 Camera2 元数据足够时，默认目标是线性 sRGB；调用方也可以传入自己的变换。高光重建和镜头阴影均可关闭。单张 RAW 中完全饱和而缺失的真实细节无法凭空恢复。

项目围绕单帧显影组织这些步骤，并针对 Camera2 元数据、Android CPU／GPU 调度和内存访问进行了适配与优化。组件来源和许可见[第三方声明](THIRD_PARTY_NOTICES.md)。

## 计算与性能

- 面向 ARM64：关键运算使用 FP32 NEON，并使用有上限的 OpenMP 并行；可构建不依赖 OpenMP 的串行版本。
- `AUTO` 优先使用 Vulkan 执行 RAW 前处理、高光重建和镜头阴影，RCD 与后续阶段使用 CPU；自动路线无法使用时回退 CPU。也提供显式 CPU 和 Vulkan 选项。
- 融合 RAW 校准、合并色彩运算并复用缓冲，减少不必要的整图读写。
- v0.2.0 在三台手机上使用相同的 3840×2880 合成 RAW 进行前台测试，普通场景下 `AUTO` 热态中位数约 **174–241 毫秒**。这是处理时间，并非完整拍照时间；不同设备、场景和测试条件会有差异，见[性能说明](docs/PERFORMANCE.md)。

支持 Android 10 / API 29 及以上、`arm64-v8a`，相机需提供兼容的 Bayer RAW_SENSOR。CPU 路线不要求 Vulkan。真实 Camera2 拍摄与输出已在小米 13 验证；其他数台手机已完成合成 RAW 处理和取景测试，其他传感器和设备仍需验证。

## 接入与构建

从 [v0.3.0 AAR](artifacts/latens-v0.3.0-release.aar) 引入库，在 Camera2 会话中配置 `RawSingleCapture.surface`，然后在采集回调内用 `RawPipeline.process(capture, SingleRawOptions())` 显影。结果 `LinearRgbImage` 使用后须关闭；通过 `copyRowsTo` 按行复制 Float32 RGB。请参阅 [英文首页示例](README.md#use-the-aar)和[技术说明](docs/TECHNOLOGY.md)。从 v0.2.1 升级时，需要将 `app.flash.rawpipeline` 导入路径改为 `com.dingxie.latens`。旧包名仍可使用 [v0.2.1 发行版](https://github.com/Dingxie-xian/latens-raw/releases/tag/v0.2.1)。

使用 JDK 17 或 21、Android SDK 36、NDK `28.2.13676358` 和 CMake `3.22.1`，在 `source` 目录运行：

```sh
./gradlew assembleRelease
```

Windows 使用 `gradlew.bat assembleRelease`。首次构建可能下载 Gradle 与 Maven 依赖。构建产物为 `source/build/outputs/aar/latens-release.aar`。重新构建的 AAR 可能与发布包有不同的哈希。旧双帧与去马赛克接口见 [compat/v0.2.0 分支](https://github.com/Dingxie-xian/latens-raw/tree/compat/v0.2.0)。

## 开源许可

v0.3.0 的项目原创部分采用 **GPL-3.0-only**。上游代码沿用各自的许可证。[LICENSE](LICENSE) 提供 GPLv3 全文，原作者、代码来源和修改记录见[第三方声明](THIRD_PARTY_NOTICES.md)。

发布页提供 AAR 的对应源码。再分发本库时请按 GPLv3 提供对应源码和许可声明。
