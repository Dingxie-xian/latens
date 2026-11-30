#pragma once

#include "amaze/Amaze.hpp"

#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace flash::rawpipeline::vkcompute {

uint32_t ceilDiv(uint32_t value, uint32_t divisor);
void check(VkResult result, const char* operation);
std::vector<uint32_t> amazeShader(std::string_view name);
VkPipeline createComputePipeline(VkDevice device, VkPipelineCache cache, VkPipelineLayout layout,
                                 const char* name, const VkSpecializationInfo* specialization = nullptr);
void computeBarrier(VkCommandBuffer command, VkPipelineStageFlags stage, VkAccessFlags access);

enum class BufferMemory { Device, Upload, Readback };

inline uint32_t selectMemory(const VkPhysicalDeviceMemoryProperties& props, uint32_t allowed, BufferMemory use) {
    const VkMemoryPropertyFlags required = use == BufferMemory::Device ?
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    const VkMemoryPropertyFlags preferred = use == BufferMemory::Readback ?
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT : VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    int fallback = -1;
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        const auto flags = props.memoryTypes[i].propertyFlags;
        if (!(allowed & (1u << i)) || (flags & required) != required) continue;
        if (use == BufferMemory::Device || (flags & preferred)) return i;
        if (fallback < 0) fallback = static_cast<int>(i);
    }
    if (fallback >= 0) return static_cast<uint32_t>(fallback);
    throw std::runtime_error("Vulkan has no compatible RAW buffer memory.");
}

class Buffer {
public:
    Buffer(VkDevice device, const VkPhysicalDeviceMemoryProperties& props, VkDeviceSize bytes, BufferMemory use)
        : device_(device), bytes_(bytes) {
        try {
            VkBufferCreateInfo bufferInfo{};
            bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bufferInfo.size = bytes;
            bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            check(vkCreateBuffer(device_, &bufferInfo, nullptr, &buffer_), "Create RAW buffer");
            VkMemoryRequirements requirements{};
            vkGetBufferMemoryRequirements(device_, buffer_, &requirements);
            const uint32_t type = selectMemory(props, requirements.memoryTypeBits, use);
            VkMemoryAllocateInfo allocation{};
            allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            allocation.allocationSize = requirements.size;
            allocation.memoryTypeIndex = type;
            check(vkAllocateMemory(device_, &allocation, nullptr, &memory_), "Allocate RAW buffer");
            check(vkBindBufferMemory(device_, buffer_, memory_, 0), "Bind RAW buffer");
            properties_ = props.memoryTypes[type].propertyFlags;
            if (use != BufferMemory::Device) {
                check(vkMapMemory(device_, memory_, 0, VK_WHOLE_SIZE, 0, &mapped_), "Map RAW buffer");
            }
        } catch (...) {
            release();
            throw;
        }
    }
    ~Buffer() { release(); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void* mapped() const { return mapped_; }
    bool hostCached() const { return (properties_ & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0; }
    VkDescriptorBufferInfo descriptor() const { return {buffer_, 0, bytes_}; }
    amaze::BufferView view() const { return {buffer_, 0, bytes_}; }
    void flush() const {
        if (properties_ & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) return;
        const VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, memory_, 0, VK_WHOLE_SIZE};
        check(vkFlushMappedMemoryRanges(device_, 1, &range), "Flush RAW upload");
    }
    void invalidate() const {
        if (properties_ & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) return;
        const VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, memory_, 0, VK_WHOLE_SIZE};
        check(vkInvalidateMappedMemoryRanges(device_, 1, &range), "Invalidate RAW readback");
    }

private:
    void release() {
        if (mapped_) vkUnmapMemory(device_, memory_);
        if (buffer_) vkDestroyBuffer(device_, buffer_, nullptr);
        if (memory_) vkFreeMemory(device_, memory_, nullptr);
    }

    VkDevice device_;
    VkDeviceSize bytes_;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    void* mapped_ = nullptr;
    VkMemoryPropertyFlags properties_ = 0;
};


} // namespace flash::rawpipeline::vkcompute
