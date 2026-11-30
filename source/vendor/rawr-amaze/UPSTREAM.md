# Rawr Vulkan AMaZE

- 上游版本 [Rawr `5b9f5cef0f03dbef2dab7fdc9d2664bbcc518078`](https://github.com/adityawarmanfw/rawr/tree/5b9f5cef0f03dbef2dab7fdc9d2664bbcc518078/native/raw_demosaic/amaze)
- 许可与作者资料 [COPYING](COPYING)、[Rawr NOTICE](NOTICE-RAWR)、[raw_demosaic NOTICE](NOTICE.md)
- 保留上游的 `amaze.wgsl`、预编译 SPIR-V 和对应的重建脚本。Flash 调整了 Vulkan 输入与输出接口并接入 Android 构建。

Flash 的 Vulkan 前处理将逐帧标定后的浮点 CFA 直接传给 AMaZE。输出着色器按设备的存储缓冲区范围将 RGB32F 写入一个或多个连续行带，供 CPU 合成使用。AMaZE 分块的边界沿用上游网格。
