#pragma once

#include "../raw_develop.h"
#include "vulkan_compute.h"

#include <memory>

namespace flash::rawpipeline {

// One frame in flight, serialized by the owning RAW Vulkan context.
class FilPipeline {
public:
    static constexpr uint32_t storageBindings = 4;

    FilPipeline(VkDevice device, VkPipelineCache cache, const VkPhysicalDeviceProperties& properties,
                const VkPhysicalDeviceMemoryProperties& memory, VkDeviceSize bufferLimit);
    ~FilPipeline();
    FilPipeline(const FilPipeline&) = delete;
    FilPipeline& operator=(const FilPipeline&) = delete;

    void upload(const RawPlane& raw, const BayerRaster& raster, const RawCalibration& calibration,
                const std::array<float, 3>& whiteBalance, bool highlights);
    void record(VkCommandBuffer command, VkQueryPool timestamps) const;
    const vkcompute::Buffer& bayer() const;
    const vkcompute::Buffer& parameters() const;
    SingleBayerVulkan readReport(float shadingHeadroom) const;

private:
    struct FrameBuffers;

    void release();
    void makePipelines(bool highlights);

    VkDevice device_;
    VkPipelineCache cache_;
    VkPhysicalDeviceLimits limits_;
    VkPhysicalDeviceMemoryProperties memory_;
    VkDeviceSize bufferLimit_;
    uint32_t localY_;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet set_ = VK_NULL_HANDLE;
    std::array<VkPipeline, 8> pipelines_{};
    std::unique_ptr<FrameBuffers> buffers_;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    bool highlights_ = false;
};

} // namespace flash::rawpipeline
