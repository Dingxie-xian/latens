# BurstMerge 原始来源和 Android 改动

- 上游 [HeMu32/BurstMerge](https://github.com/HeMu32/BurstMerge)，固定提交 [`1f845f972b88b35b91333b5de364ff25e9de9600`](https://github.com/HeMu32/BurstMerge/tree/1f845f972b88b35b91333b5de364ff25e9de9600)。
- [原始 AGPL-3.0 许可证](LICENSE)按字节保留，SHA-256 为 `8486a10c4393cee1c25392769ddd3b2d6c242d6ec7928e1414efff7dfb2f07ef`。各文件中的版权、来源和第三方归属说明随原文件保留。
- 本目录移入 `libburstmerge/include` 和用于 CPU 配准、融合、浮点图像及相机入口参考的 `src` 文件。`align_dense.cpp` 编译进核心并保留分支。`freq_align.cpp`、`frequency.cpp`、`fft_util.cpp` 及其头文件按上游内容保留，本阶段构建关闭 Frequency。

下表记录 2026-11-21 的 Android 移植对上游文件的改动。与本表无关的已引入上游源码保持原样。

| 上游文件（相对于 `libburstmerge`） | 改动 |
| --- | --- |
| `src/align/align.cpp` | 添加 `BURSTMERGE_NO_FREQUENCY` 构建开关和禁用分支的错误。Standard 的金字塔全局搜索和对 `RefineTileField` 的调用保留。 |
| `src/align/align_warp.cpp`、`include/burstmerge/internal/align/align.h` | 新增可选 Bayer 饱和及越界足迹。按同一组四个 tile 位移采样源数据和标志，保留上游插值权重。 |
| `src/core/float_image.cpp` | ARM64 对半分辨率四位置的 5×5 box blur 同时计算四个浮点通道，沿用原边界钳位和累加顺序。其他输入走原实现。 |
| `src/core/pipeline_frame.cpp`、`include/burstmerge/internal/core/pipeline_frame.h` | 给 Bayer 高光恢复提供不依赖 `RawMetadata` 的入口。允许噪声估计复用已算过的同一张模糊图，并固定不同并行分块的抽样行相位。 |
| `src/core/task_executor.cpp`、`include/burstmerge/internal/core/task_executor.h` | 增加调用线程的 OpenMP 并行度上限。并行组按实际任务数分配线程。 |
| `src/merge/spatial.cpp`、`include/burstmerge/internal/merge/spatial.h` | 原来的鲁棒权重、高光一致性、色度抑制、曝光倍率和裁切门保留。追加可选的相机足迹拒绝掩码、参考模糊图复用和实际融合格点数，多通道跳过原先未读取的单通道 guide，允许直接写回参考缓冲。 |

[Android 适配](../../src/main/cpp/burstmerge)放在上游目录之外。`raw_input.cpp` 直接按步幅读 RAW16。`memory_merge.cpp` 按上游两帧流程编排和复用算法，提供固定 ISO 的实际快门比例、逐 CFA 黑白电平和 Camera2 噪声输入。核心不需要 Adobe DNG SDK 或 PocketFFT，因此上游文件入口和频域实现不纳入此阶段构建。
