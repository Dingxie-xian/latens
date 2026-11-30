#include "vulkan_compute.h"
#include "raw_shaders.h"

#include <stdexcept>
#include <string>
#include <string_view>

namespace flash::rawpipeline::vkcompute {

uint32_t ceilDiv(uint32_t value, uint32_t divisor) {
    return value / divisor + (value % divisor != 0);
}

void check(VkResult result, const char* operation) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed (Vulkan " + std::to_string(result) + ").");
    }
}

const RawShader& rawShader(std::string_view name) {
    for (const auto& shader : rawShaders) {
        if (shader.name == name) return shader;
    }
    throw std::runtime_error("Missing embedded Vulkan shader " + std::string(name) + ".");
}

std::vector<uint32_t> amazeShader(std::string_view name) {
    const auto& shader = rawShader(name);
    return {shader.words, shader.words + shader.count};
}

VkPipeline createComputePipeline(VkDevice device, VkPipelineCache cache, VkPipelineLayout layout, const char* name,
                                 const VkSpecializationInfo* specialization) {
    const auto& shader = rawShader(name);
    VkShaderModuleCreateInfo moduleInfo{};
    moduleInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    moduleInfo.codeSize = shader.count * sizeof(uint32_t);
    moduleInfo.pCode = shader.words;
    VkShaderModule module = VK_NULL_HANDLE;
    check(vkCreateShaderModule(device, &moduleInfo, nullptr, &module), "Load RAW shader");
    VkComputePipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = "main";
    info.stage.pSpecializationInfo = specialization;
    info.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    const auto result = vkCreateComputePipelines(device, cache, 1, &info, nullptr, &pipeline);
    vkDestroyShaderModule(device, module, nullptr);
    if (result != VK_SUCCESS && pipeline) vkDestroyPipeline(device, pipeline, nullptr);
    check(result, name);
    return pipeline;
}

void computeBarrier(VkCommandBuffer command, VkPipelineStageFlags stage, VkAccessFlags access) {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = access;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, stage, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}


} // namespace flash::rawpipeline::vkcompute
