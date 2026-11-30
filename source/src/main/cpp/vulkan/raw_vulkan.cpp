#include "raw_vulkan.h"

#include "../rcd/demosaic.h"
#include "../raw_trace.h"
#include "fil_pipeline.h"
#include "vulkan_compute.h"

#include <algorithm>
#include <array>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace flash::rawpipeline {
namespace {

using vkcompute::Buffer;
using vkcompute::BufferMemory;
using vkcompute::ceilDiv;
using vkcompute::check;
using vkcompute::computeBarrier;
using vkcompute::createComputePipeline;

struct DispatchGeometry {
    uint32_t width;
    uint32_t height;
};

uint32_t outputBandRows(const DispatchGeometry& geometry, VkDeviceSize maxRange, uint32_t rowAlignment) {
    const VkDeviceSize rowBytes = VkDeviceSize(geometry.width) * 3 * sizeof(float);
    const auto maxRows = maxRange / rowBytes;
    if (maxRows >= geometry.height) return geometry.height;
    const auto maxBandRows = uint32_t(maxRows) / rowAlignment * rowAlignment;
    if (!maxBandRows) throw std::runtime_error("Vulkan storage range is too small for one demosaic tile row.");
    const auto bandCount = ceilDiv(geometry.height, maxBandRows);
    return ceilDiv(ceilDiv(geometry.height, bandCount), rowAlignment) * rowAlignment;
}

struct RgbBufferView {
    std::vector<VkDescriptorBufferInfo> bands;
    uint32_t width;
    uint32_t height;
};

class RgbReadback {
public:
    RgbReadback(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const DispatchGeometry& geometry,
                uint32_t bandRows) : view_{{}, geometry.width, geometry.height} {
        for (uint32_t y = 0; y < geometry.height; y += bandRows) {
            const size_t samples = size_t(geometry.width) * std::min(bandRows, geometry.height - y) * 3;
            auto buffer = std::make_unique<Buffer>(device, memory, samples * sizeof(float), BufferMemory::Readback);
            view_.bands.push_back(buffer->descriptor());
            bands_.push_back(std::move(buffer));
        }
    }

    const RgbBufferView& view() const { return view_; }

    std::vector<float> read() const {
        std::vector<float> result;
        result.reserve(size_t(view_.width) * view_.height * 3);
        for (size_t i = 0; i < bands_.size(); ++i) {
            const auto& band = *bands_[i];
            band.invalidate();
            const auto* start = static_cast<const float*>(band.mapped());
            result.insert(result.end(), start, start + view_.bands[i].range / sizeof(float));
        }
        return result;
    }

private:
    RgbBufferView view_;
    std::vector<std::unique_ptr<Buffer>> bands_;
};

class RcdPipeline {
public:
    static constexpr uint32_t outputTile = 16;
    static constexpr uint32_t sharedBytes = 13792; // Matches the tile storage in rcd.comp.

    RcdPipeline(VkDevice device, VkPipelineCache cache) : device_(device) {
        try {
            const std::array<VkDescriptorSetLayoutBinding, 3> bindings{{
                {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            }};
            VkDescriptorSetLayoutCreateInfo sets{};
            sets.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            sets.bindingCount = bindings.size();
            sets.pBindings = bindings.data();
            check(vkCreateDescriptorSetLayout(device_, &sets, nullptr, &setLayout_), "Create RCD descriptor layout");

            const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Constants)};
            VkPipelineLayoutCreateInfo layout{};
            layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            layout.setLayoutCount = 1;
            layout.pSetLayouts = &setLayout_;
            layout.pushConstantRangeCount = 1;
            layout.pPushConstantRanges = &range;
            check(vkCreatePipelineLayout(device_, &layout, nullptr, &layout_), "Create RCD pipeline layout");
            pipeline_ = createComputePipeline(device_, cache, layout_, "rcd_fil.comp");
        } catch (...) {
            release();
            throw;
        }
    }
    ~RcdPipeline() { release(); }
    RcdPipeline(const RcdPipeline&) = delete;
    RcdPipeline& operator=(const RcdPipeline&) = delete;

    void bindBuffers(const Buffer& bayer, const RgbBufferView& rgb, const Buffer& filParameters) {
        if (sets_.size() < rgb.bands.size()) allocateSets(uint32_t(rgb.bands.size()));
        const auto input = bayer.descriptor();
        const auto parameters = filParameters.descriptor();
        for (size_t i = 0; i < rgb.bands.size(); ++i) {
            const auto& output = rgb.bands[i];
            const std::array<VkWriteDescriptorSet, 3> writes{{
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_[i], 0, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &input, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_[i], 1, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &output, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_[i], 2, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &parameters, nullptr},
            }};
            vkUpdateDescriptorSets(device_, writes.size(), writes.data(), 0, nullptr);
        }
    }

    void record(VkCommandBuffer cmd, const BayerRaster& raster, const RgbBufferView& rgb,
                float inverseHeadroom) const {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
        Constants constants{
            {rgb.width, rgb.height, 0, 0},
            {uint32_t(raster.cfa[0]), uint32_t(raster.cfa[1]), uint32_t(raster.cfa[2]), uint32_t(raster.cfa[3])},
            inverseHeadroom,
        };
        const VkDeviceSize rowBytes = VkDeviceSize(rgb.width) * 3 * sizeof(float);
        for (size_t i = 0; i < rgb.bands.size(); ++i) {
            constants.image[3] = uint32_t(rgb.bands[i].range / rowBytes);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &sets_[i], 0, nullptr);
            vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Constants), &constants);
            vkCmdDispatch(cmd, ceilDiv(rgb.width, outputTile), ceilDiv(constants.image[3], outputTile), 1);
            constants.image[2] += constants.image[3];
        }
    }

private:
    struct Constants {
        std::array<uint32_t, 4> image;
        std::array<uint32_t, 4> cfa;
        float inverseHeadroom;
    };
    static_assert(sizeof(Constants) == 36);

    void allocateSets(uint32_t count) {
        if (pool_) vkDestroyDescriptorPool(device_, std::exchange(pool_, VK_NULL_HANDLE), nullptr);
        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, count * 3};
        VkDescriptorPoolCreateInfo pool{};
        pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pool.maxSets = count;
        pool.poolSizeCount = 1;
        pool.pPoolSizes = &size;
        check(vkCreateDescriptorPool(device_, &pool, nullptr, &pool_), "Create RCD descriptor pool");
        const std::vector<VkDescriptorSetLayout> layouts(count, setLayout_);
        sets_.resize(count);
        VkDescriptorSetAllocateInfo allocate{};
        allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocate.descriptorPool = pool_;
        allocate.descriptorSetCount = count;
        allocate.pSetLayouts = layouts.data();
        check(vkAllocateDescriptorSets(device_, &allocate, sets_.data()), "Allocate RCD descriptors");
    }

    void release() {
        if (pool_) vkDestroyDescriptorPool(device_, pool_, nullptr);
        if (pipeline_) vkDestroyPipeline(device_, pipeline_, nullptr);
        if (layout_) vkDestroyPipelineLayout(device_, layout_, nullptr);
        if (setLayout_) vkDestroyDescriptorSetLayout(device_, setLayout_, nullptr);
    }

    VkDevice device_;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> sets_;
};

class RawVulkan {
public:
    RawVulkan() {
        try {
            createDevice();
        } catch (...) {
            release();
            throw;
        }
    }
    ~RawVulkan() { release(); }
    RawVulkan(const RawVulkan&) = delete;
    RawVulkan& operator=(const RawVulkan&) = delete;

    SingleBayerVulkan developSingle(const RawPlane& raw, const BayerRaster& raster,
                                    const RawCalibration& calibration, const std::array<float, 3>& whiteBalance,
                                    bool highlights, SingleVulkanOutput output, SingleDevelopTimings& timings) {
        const bool gpuRcd = output == SingleVulkanOutput::GpuRcd;
        {
            const TraceSection trace("FIL Vulkan upload/setup");
            const auto started = PipelineClock::now();
            if (!fil_) {
                fil_ = std::make_unique<FilPipeline>(device_, cache_, properties_, memory_, bufferLimit_);
                if (timestampBits_) {
                    VkQueryPoolCreateInfo query{};
                    query.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
                    query.queryType = VK_QUERY_TYPE_TIMESTAMP;
                    query.queryCount = 5;
                    if (vkCreateQueryPool(device_, &query, nullptr, &timestamps_) != VK_SUCCESS) {
                        timestamps_ = VK_NULL_HANDLE;
                    }
                }
            }
            fil_->upload(raw, raster, calibration, whiteBalance, highlights);
            if (gpuRcd) {
                const DispatchGeometry geometry{uint32_t(raster.width), uint32_t(raster.height)};
                const auto bandRows = outputBandRows(geometry, bufferLimit_, RcdPipeline::outputTile);
                configureRcd(geometry, bandRows);
                if (!filRgb_ || filRgb_->view().width != geometry.width || filRgb_->view().height != geometry.height) {
                    filRgb_.reset();
                    filRgb_ = std::make_unique<RgbReadback>(device_, memory_, geometry, bandRows);
                }
                rcd_->bindBuffers(fil_->bayer(), filRgb_->view(), fil_->parameters());
            } else {
                filRgb_.reset();
            }
            timings.transferMs = elapsedMs(started);
        }
        {
            const TraceSection trace("FIL Vulkan submit/wait");
            beginCommands();
            if (timestamps_) {
                vkCmdResetQueryPool(command_, timestamps_, 0, 5);
                vkCmdWriteTimestamp(command_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, timestamps_, 0);
            }
            fil_->record(command_, timestamps_);
            if (gpuRcd) {
                rcd_->record(command_, raster, filRgb_->view(), 1.0f / calibration.shadingHeadroom);
            }
            if (timestamps_) vkCmdWriteTimestamp(command_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, timestamps_, 4);
            computeBarrier(command_, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            submitAndWait();
        }
        timings.prepareMs = -1;
        timings.highlightMs = highlights ? -1 : 0;
        timings.shadingMs = -1;
        timings.demosaicMs = gpuRcd ? -1 : 0;
        std::array<uint64_t, 5> ticks{};
        if (timestamps_ && vkGetQueryPoolResults(device_, timestamps_, 0, ticks.size(), sizeof(ticks), ticks.data(),
                                                sizeof(ticks[0]), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            const uint64_t mask = timestampBits_ == 64 ? UINT64_MAX : (uint64_t{1} << timestampBits_) - 1;
            const auto interval = [&](size_t first) {
                return double((ticks[first + 1] - ticks[first]) & mask) * properties_.limits.timestampPeriod / 1.0e6;
            };
            timings.prepareMs = interval(0);
            timings.highlightMs = highlights ? interval(1) : 0;
            timings.shadingMs = interval(2);
            if (gpuRcd) timings.demosaicMs = interval(3);
        }
        SingleBayerVulkan result;
        const float* mappedBayer = nullptr;
        {
            const TraceSection trace("FIL Vulkan readback");
            const auto started = PipelineClock::now();
            result = fil_->readReport(calibration.shadingHeadroom);
            if (gpuRcd) {
                result.samples = filRgb_->read();
            } else {
                const Buffer& bayer = fil_->bayer();
                bayer.invalidate();
                mappedBayer = static_cast<const float*>(bayer.mapped());
                if (output == SingleVulkanOutput::Bayer || !bayer.hostCached()) {
                    const size_t count = size_t(raster.width) * raster.height;
                    result.samples.assign(mappedBayer, mappedBayer + count);
                    mappedBayer = result.samples.data();
                }
            }
            timings.transferMs += elapsedMs(started);
        }
        if (output == SingleVulkanOutput::CpuRcd) {
            // The queue is complete and the shared context lock keeps this mapping alive
            // and unchanged until CPU RCD finishes. Uncached mappings are copied above.
            const TraceSection trace("Flash CPU RCD");
            const auto started = PipelineClock::now();
            result.samples = demosaicRcd(mappedBayer, size_t(raster.width) * raster.height,
                                         raster.width, raster.height, raster.cfa, result.headroom);
            timings.demosaicMs = elapsedMs(started);
        }
        return result;
    }

private:
    void createDevice() {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "Flash RAW Pipeline";
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo create{};
        create.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        create.pApplicationInfo = &app;
        check(vkCreateInstance(&create, nullptr, &instance_), "Create RAW Vulkan instance");
        uint32_t count = 0;
        check(vkEnumeratePhysicalDevices(instance_, &count, nullptr), "Count RAW Vulkan devices");
        std::vector<VkPhysicalDevice> candidates(count);
        check(vkEnumeratePhysicalDevices(instance_, &count, candidates.data()), "Enumerate RAW Vulkan devices");
        for (auto candidate : candidates) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(candidate, &props);
            if (props.apiVersion < VK_API_VERSION_1_1 || props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU ||
                props.limits.maxPerStageDescriptorStorageBuffers < FilPipeline::storageBindings) continue;
            uint32_t familyCount = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &familyCount, nullptr);
            std::vector<VkQueueFamilyProperties> families(familyCount);
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &familyCount, families.data());
            const auto family = std::find_if(families.begin(), families.end(), [](const auto& item) {
                return item.queueCount && (item.queueFlags & VK_QUEUE_COMPUTE_BIT);
            });
            if (family == families.end()) continue;
            physical_ = candidate;
            properties_ = props;
            queueFamily_ = static_cast<uint32_t>(family - families.begin());
            timestampBits_ = family->timestampValidBits;
            break;
        }
        if (!physical_) throw std::runtime_error("No compatible hardware Vulkan 1.1 compute queue is available.");
        vkGetPhysicalDeviceMemoryProperties(physical_, &memory_);
        VkPhysicalDeviceMaintenance3Properties maintenance{};
        maintenance.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
        VkPhysicalDeviceProperties2 extended{};
        extended.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        extended.pNext = &maintenance;
        vkGetPhysicalDeviceProperties2(physical_, &extended);
        bufferLimit_ = std::min<VkDeviceSize>(properties_.limits.maxStorageBufferRange, maintenance.maxMemoryAllocationSize);
        const float priority = 1.0f;
        VkDeviceQueueCreateInfo queueInfo{};
        queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queueInfo.queueFamilyIndex = queueFamily_;
        queueInfo.queueCount = 1;
        queueInfo.pQueuePriorities = &priority;
        VkDeviceCreateInfo deviceInfo{};
        deviceInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        deviceInfo.queueCreateInfoCount = 1;
        deviceInfo.pQueueCreateInfos = &queueInfo;
        check(vkCreateDevice(physical_, &deviceInfo, nullptr, &device_), "Create RAW Vulkan device");
        vkGetDeviceQueue(device_, queueFamily_, 0, &queue_);

        VkCommandPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolInfo.queueFamilyIndex = queueFamily_;
        poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        check(vkCreateCommandPool(device_, &poolInfo, nullptr, &commands_), "Create RAW command pool");
        VkCommandBufferAllocateInfo commandAllocate{};
        commandAllocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        commandAllocate.commandPool = commands_;
        commandAllocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        commandAllocate.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(device_, &commandAllocate, &command_), "Allocate RAW command buffer");
        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        check(vkCreateFence(device_, &fenceInfo, nullptr, &fence_), "Create RAW completion fence");
        VkPipelineCacheCreateInfo cacheInfo{};
        cacheInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        check(vkCreatePipelineCache(device_, &cacheInfo, nullptr, &cache_), "Create RAW Vulkan pipeline cache");
    }

    void configureRcd(const DispatchGeometry& geometry, uint32_t bandRows) {
        const auto& limits = properties_.limits;
        if (limits.maxComputeSharedMemorySize < RcdPipeline::sharedBytes) {
            throw std::runtime_error("This Vulkan GPU has insufficient shared memory for RCD.");
        }
        if (ceilDiv(geometry.width, RcdPipeline::outputTile) > limits.maxComputeWorkGroupCount[0] ||
            ceilDiv(bandRows, RcdPipeline::outputTile) > limits.maxComputeWorkGroupCount[1]) {
            throw std::runtime_error("RCD image exceeds this Vulkan device's dispatch limits.");
        }
        if (!rcd_) rcd_ = std::make_unique<RcdPipeline>(device_, cache_);
    }

    void beginCommands() {
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkResetCommandPool(device_, commands_, 0), "Reset RAW command buffer");
        check(vkBeginCommandBuffer(command_, &begin), "Begin RAW commands");
    }

    void submitAndWait() {
        check(vkEndCommandBuffer(command_), "End RAW commands");
        check(vkResetFences(device_, 1, &fence_), "Reset RAW completion fence");
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command_;
        check(vkQueueSubmit(queue_, 1, &submit, fence_), "Submit RAW GPU work");
        const VkResult waited = vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX);
        if (waited != VK_SUCCESS) {
            vkDeviceWaitIdle(device_);
            check(waited, "Wait for RAW GPU work");
        }
    }

    void release() {
        rcd_.reset();
        filRgb_.reset();
        fil_.reset();
        if (timestamps_) vkDestroyQueryPool(device_, timestamps_, nullptr);
        if (cache_) vkDestroyPipelineCache(device_, cache_, nullptr);
        if (fence_) vkDestroyFence(device_, fence_, nullptr);
        if (commands_) vkDestroyCommandPool(device_, commands_, nullptr);
        if (device_) vkDestroyDevice(device_, nullptr);
        if (instance_) vkDestroyInstance(instance_, nullptr);
    }

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties_{};
    VkPhysicalDeviceMemoryProperties memory_{};
    VkDeviceSize bufferLimit_ = 0;
    uint32_t queueFamily_ = 0;
    uint32_t timestampBits_ = 0;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool commands_ = VK_NULL_HANDLE;
    VkCommandBuffer command_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkPipelineCache cache_ = VK_NULL_HANDLE;
    VkQueryPool timestamps_ = VK_NULL_HANDLE;
    std::unique_ptr<RcdPipeline> rcd_;
    std::unique_ptr<FilPipeline> fil_;
    std::unique_ptr<RgbReadback> filRgb_;
};

struct SharedVulkan {
    std::mutex mutex;
    std::unique_ptr<RawVulkan> gpu;
};

SharedVulkan& sharedVulkan() {
    static SharedVulkan state;
    return state;
}

template<typename Work>
decltype(auto) withRawVulkan(Work&& work) {
    auto& state = sharedVulkan();
    // Serialize descriptor updates and scratch reuse across callers.
    const std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.gpu) state.gpu = std::make_unique<RawVulkan>();
    try {
        return work(*state.gpu);
    } catch (...) {
        // Recreate on the next request if the device or command failed partway.
        state.gpu.reset();
        throw;
    }
}

} // namespace

SingleBayerVulkan developSingleVulkan(const RawPlane& raw, const BayerRaster& raster,
    const std::array<float, 3>& whiteBalance, bool highlights, SingleVulkanOutput output, SingleDevelopTimings& timings) {
    const auto calibration = validateRawPlane(raw, raster);
    return withRawVulkan([&](RawVulkan& gpu) {
        return gpu.developSingle(raw, raster, calibration, whiteBalance, highlights, output, timings);
    });
}

} // namespace flash::rawpipeline
