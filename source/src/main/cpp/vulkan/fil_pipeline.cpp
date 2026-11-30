// SPDX-License-Identifier: GPL-3.0-only
#include "fil_pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace flash::rawpipeline {
namespace {

using vkcompute::Buffer;
using vkcompute::BufferMemory;
using vkcompute::ceilDiv;
using vkcompute::check;
using vkcompute::computeBarrier;
using vkcompute::createComputePipeline;

constexpr uint32_t kLocalX = 16;
constexpr uint32_t kWideLocalY = 16;
constexpr uint32_t kNarrowLocalY = 8;
constexpr uint32_t kHighlightSharedBytes = 2 * 768 * sizeof(float) + sizeof(uint32_t);
constexpr uint32_t kBindingCount = 4;
constexpr uint32_t kPreparePipeline = 0;
constexpr uint32_t kFinishPipeline = 7;
// Match the frozen FILCamera highlight layout and fil_single.comp.
constexpr uint32_t kMaxBayer = 53;
constexpr uint32_t kSaturatedCount = 54;
constexpr uint32_t kParamHeader = 55;
constexpr std::array<const char*, 8> kShaderNames{
    "fil_single_0.comp", "fil_single_6.comp", "fil_single_12.comp", "fil_single_7.comp",
    "fil_single_8.comp", "fil_single_9.comp", "fil_single_10.comp", "fil_single_13.comp",
};

struct FrameLayout {
    size_t rawBytes;
    size_t bayerBytes;
    size_t paramWords;
    size_t recoveredBytes;

    bool operator==(const FrameLayout& other) const {
        return rawBytes == other.rawBytes && bayerBytes == other.bayerBytes &&
               paramWords == other.paramWords && recoveredBytes == other.recoveredBytes;
    }
};

uint32_t floatWord(float value) {
    uint32_t word;
    std::memcpy(&word, &value, sizeof(word));
    return word;
}

float wordFloat(uint32_t word) {
    float value;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

void stamp(VkCommandBuffer command, VkQueryPool pool, uint32_t index) {
    if (pool) vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, pool, index);
}

void uploadAxes(uint32_t* out, const BayerRaster& raster, const ShadingGrid& grid) {
    const auto appendAxis = [&out](int extent, int origin, int active, int map) {
        for (int i = 0; i < extent; ++i) {
            const auto sample = shadingSample(i + origin, active, map);
            *out++ = uint32_t(sample.lower);
            *out++ = uint32_t(sample.upper);
            *out++ = floatWord(sample.fraction);
        }
    };
    appendAxis(raster.width, raster.activeX, raster.activeWidth, grid.columns);
    appendAxis(raster.height, raster.activeY, raster.activeHeight, grid.rows);
}

} // namespace

struct FilPipeline::FrameBuffers {
    FrameBuffers(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const FrameLayout& layout)
        : layout(layout), raw(device, memory, layout.rawBytes, BufferMemory::Upload),
          params(device, memory, layout.paramWords * sizeof(uint32_t), BufferMemory::Readback),
          bayer(device, memory, layout.bayerBytes, BufferMemory::Readback),
          recovered(device, memory, layout.recoveredBytes, BufferMemory::Device) {}

    FrameLayout layout;
    Buffer raw;
    Buffer params;
    Buffer bayer;
    Buffer recovered;
};

FilPipeline::FilPipeline(VkDevice device, VkPipelineCache cache, const VkPhysicalDeviceProperties& properties,
                         const VkPhysicalDeviceMemoryProperties& memory, VkDeviceSize bufferLimit)
    : device_(device), cache_(cache), limits_(properties.limits), memory_(memory), bufferLimit_(bufferLimit),
      localY_(limits_.maxComputeWorkGroupInvocations >= kLocalX * kWideLocalY &&
              limits_.maxComputeWorkGroupSize[1] >= kWideLocalY ? kWideLocalY : kNarrowLocalY) {
    if (limits_.maxComputeWorkGroupSize[0] < kLocalX || limits_.maxComputeWorkGroupSize[1] < localY_ ||
        limits_.maxComputeWorkGroupInvocations < kLocalX * localY_ ||
        limits_.maxDescriptorSetStorageBuffers < kBindingCount) {
        throw std::runtime_error("This Vulkan device does not support the FIL compute groups and bindings.");
    }
    try {
        std::array<VkDescriptorSetLayoutBinding, kBindingCount> bindings{};
        for (uint32_t i = 0; i < kBindingCount; ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo setInfo{};
        setInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        setInfo.bindingCount = bindings.size();
        setInfo.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(device_, &setInfo, nullptr, &setLayout_), "Create FIL descriptor layout");
        VkPipelineLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &setLayout_;
        check(vkCreatePipelineLayout(device_, &layoutInfo, nullptr, &layout_), "Create FIL pipeline layout");

        const VkDescriptorPoolSize count{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kBindingCount};
        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.maxSets = 1;
        poolInfo.poolSizeCount = 1;
        poolInfo.pPoolSizes = &count;
        check(vkCreateDescriptorPool(device_, &poolInfo, nullptr, &pool_), "Create FIL descriptor pool");
        VkDescriptorSetAllocateInfo allocate{};
        allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocate.descriptorPool = pool_;
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &setLayout_;
        check(vkAllocateDescriptorSets(device_, &allocate, &set_), "Allocate FIL descriptors");
    } catch (...) {
        release();
        throw;
    }
}

FilPipeline::~FilPipeline() { release(); }

void FilPipeline::release() {
    buffers_.reset();
    for (auto pipeline : pipelines_) if (pipeline) vkDestroyPipeline(device_, pipeline, nullptr);
    if (pool_) vkDestroyDescriptorPool(device_, pool_, nullptr);
    if (layout_) vkDestroyPipelineLayout(device_, layout_, nullptr);
    if (setLayout_) vkDestroyDescriptorSetLayout(device_, setLayout_, nullptr);
}

void FilPipeline::makePipelines(bool highlights) {
    const VkSpecializationMapEntry entry{0, 0, sizeof(localY_)};
    const VkSpecializationInfo info{1, &entry, sizeof(localY_), &localY_};
    for (size_t i = 0; i < pipelines_.size(); ++i) {
        if (!pipelines_[i] && (highlights || i == kPreparePipeline || i == kFinishPipeline)) {
            pipelines_[i] = createComputePipeline(device_, cache_, layout_, kShaderNames[i], &info);
        }
    }
}

void FilPipeline::upload(const RawPlane& raw, const BayerRaster& raster, const RawCalibration& calibration,
                         const std::array<float, 3>& whiteBalance, bool highlights) {
    const auto width = uint32_t(raster.width);
    const auto height = uint32_t(raster.height);
    const auto groupX = ceilDiv(width, kLocalX);
    const auto groupY = ceilDiv(height, localY_);
    if (groupX > limits_.maxComputeWorkGroupCount[0] || groupY > limits_.maxComputeWorkGroupCount[1] ||
        (highlights && limits_.maxComputeSharedMemorySize < kHighlightSharedBytes)) {
        throw std::runtime_error("FIL image exceeds this Vulkan device's compute group limits.");
    }
    if (!std::all_of(raster.cfa.begin(), raster.cfa.end(), [](int c) { return c >= 0 && c < 3; }) ||
        !std::all_of(raster.shadingChannels.begin(), raster.shadingChannels.end(),
                     [](int c) { return c >= 0 && c < 4; }) ||
        !std::all_of(whiteBalance.begin(), whiteBalance.end(), [](float gain) {
            return std::isfinite(gain) && gain > 0.0f;
        })) {
        throw std::invalid_argument("FIL needs valid Bayer sites and positive finite white-balance gains.");
    }
    const size_t bayerBytes = size_t(width) * height * sizeof(float);
    const size_t rawBytes = (calibration.planeBytes + 3) & ~size_t(3);
    const size_t maskCells = highlights ? size_t(ceilDiv(width, 3)) * ceilDiv(height, 3) : 0;
    const size_t partialWords = highlights ? 6 * size_t(groupX) * groupY : 0;
    const size_t shadingWords = raw.shading.gains.empty() ? 0 :
        raw.shading.gains.size() + 3 * (size_t(width) + height);
    const size_t paramWords = kParamHeader + shadingWords + 3 * maskCells + partialWords + (highlights ? 3 : 0);
    if (std::max({rawBytes, bayerBytes, paramWords * sizeof(uint32_t)}) > bufferLimit_) {
        throw std::runtime_error("FIL image exceeds this Vulkan device's storage buffer size.");
    }
    makePipelines(highlights);
    const FrameLayout bufferLayout{rawBytes, bayerBytes, paramWords, highlights ? bayerBytes : sizeof(float)};
    if (!buffers_ || !(buffers_->layout == bufferLayout)) {
        buffers_.reset();
        buffers_ = std::make_unique<FrameBuffers>(device_, memory_, bufferLayout);
        const std::array<VkDescriptorBufferInfo, kBindingCount> inputs{
            buffers_->raw.descriptor(), buffers_->params.descriptor(), buffers_->bayer.descriptor(),
            buffers_->recovered.descriptor(),
        };
        std::array<VkWriteDescriptorSet, kBindingCount> writes{};
        for (uint32_t i = 0; i < kBindingCount; ++i) {
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set_, i, 0, 1,
                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &inputs[i], nullptr};
        }
        vkUpdateDescriptorSets(device_, writes.size(), writes.data(), 0, nullptr);
    }

    width_ = width;
    height_ = height;
    highlights_ = highlights;
    std::memcpy(buffers_->raw.mapped(), raw.samples, calibration.planeBytes);
    buffers_->raw.flush();

    auto* params = static_cast<uint32_t*>(buffers_->params.mapped());
    std::fill_n(params, kParamHeader, 0u);
    params[0] = width;
    params[1] = height;
    params[6] = uint32_t(raw.rowStride);
    params[7] = uint32_t(raw.pixelStride);
    params[8] = shadingWords != 0 ? uint32_t(raw.shading.columns) : 0;
    params[9] = shadingWords != 0 ? uint32_t(raw.shading.rows) : 0;
    params[14] = kParamHeader;
    constexpr std::array<int, 4> wbChannel{0, 1, 1, 2};
    for (size_t i = 0; i < 4; ++i) {
        params[10 + i] = uint32_t(raster.shadingChannels[i]);
        // FIL's R=0, G=1 or 2, B=3. LSC's physical green sites are independent.
        params[16 + i] = raster.cfa[i] == 2 ? 3u : uint32_t(raster.cfa[i]);
        params[20 + i] = floatWord(raw.blackLevels[i]);
        params[25 + i] = floatWord(whiteBalance[wbChannel[i]]);
    }
    params[24] = floatWord(float(raw.whiteLevel));
    params[29] = highlights ? 1u : 0u;
    if (highlights) {
        params[46] = uint32_t(kParamHeader + shadingWords);
        params[47] = params[46] + uint32_t(maskCells);
        params[48] = params[47] + uint32_t(maskCells);
        params[49] = params[48] + uint32_t(partialWords);
        params[15] = params[49] + 3;
        params[50] = groupX;
        params[51] = groupY;
    }
    params[kMaxBayer] = floatWord(1.0f);
    if (shadingWords != 0) {
        std::memcpy(params + kParamHeader, raw.shading.gains.data(), raw.shading.gains.size() * sizeof(float));
        uploadAxes(params + kParamHeader + raw.shading.gains.size(), raster, raw.shading);
    }
    buffers_->params.flush();
}

void FilPipeline::record(VkCommandBuffer command, VkQueryPool timestamps) const {
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set_, 0, nullptr);
    const uint32_t fullX = ceilDiv(width_, kLocalX);
    const uint32_t fullY = ceilDiv(height_, localY_);
    const uint32_t maskX = ceilDiv(ceilDiv(width_, 3), kLocalX);
    const uint32_t maskY = ceilDiv(ceilDiv(height_, 3), localY_);
    const auto pass = [&](uint32_t pipeline, uint32_t x, uint32_t y) {
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[pipeline]);
        vkCmdDispatch(command, x, y, 1);
        computeBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    };
    pass(kPreparePipeline, ceilDiv(width_, 2 * kLocalX), fullY);
    stamp(command, timestamps, 1);
    if (highlights_) {
        pass(1, maskX, maskY); // 3x3 RAW clip masks.
        pass(2, maskX, maskY); // Horizontal dilation.
        pass(3, maskX, maskY); // Vertical dilation.
        pass(4, fullX, fullY); // Opposed-channel partial statistics.
        pass(5, 1, 1);       // Reduce statistics into three offsets.
        pass(6, fullX, fullY); // Extend clipped samples in balanced space.
    }
    stamp(command, timestamps, 2);
    pass(kFinishPipeline, fullX, fullY);
    stamp(command, timestamps, 3);
}

const Buffer& FilPipeline::bayer() const { return buffers_->bayer; }
const Buffer& FilPipeline::parameters() const { return buffers_->params; }

SingleBayerVulkan FilPipeline::readReport(float shadingHeadroom) const {
    buffers_->params.invalidate();
    const auto* params = static_cast<const uint32_t*>(buffers_->params.mapped());
    SingleBayerVulkan result;
    result.headroom = wordFloat(params[kMaxBayer]) * shadingHeadroom;
    result.saturatedPhotosites = static_cast<int>(params[kSaturatedCount]);
    return result;
}

} // namespace flash::rawpipeline
