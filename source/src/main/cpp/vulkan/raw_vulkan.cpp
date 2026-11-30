#include "raw_vulkan.h"

#include "../amaze/demosaic.h"
#include "../raw_trace.h"
#include "amaze/Amaze.hpp"
#include "fil_pipeline.h"
#include "vulkan_compute.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace flash::rawpipeline {
namespace {

constexpr std::array<uint32_t, 2> kPrepareGroup{16, 8};
constexpr std::array<uint32_t, 2> kExpandGroup{8, 8};
constexpr size_t kRawBindings = 4;
constexpr VkDeviceSize kAmazeScratchBudget = 64 * 1024 * 1024;

using vkcompute::amazeShader;
using vkcompute::Buffer;
using vkcompute::BufferMemory;
using vkcompute::ceilDiv;
using vkcompute::check;
using vkcompute::computeBarrier;
using vkcompute::createComputePipeline;

struct CalibrationConstants {
    std::array<uint32_t, 4> plane;
    std::array<uint32_t, 4> grid;
    std::array<int32_t, 4> gainChannel;
    std::array<float, 4> black;
    std::array<float, 4> inverseRange;
};
static_assert(sizeof(CalibrationConstants) == 80);


amaze::BayerPattern amazePattern(const std::array<int, 4>& cfa) {
    constexpr std::array<std::array<int, 4>, 4> patterns{{
        {{0, 1, 1, 2}}, {{1, 0, 2, 1}}, {{1, 2, 0, 1}}, {{2, 1, 1, 0}},
    }};
    const auto it = std::find(patterns.begin(), patterns.end(), cfa);
    if (it == patterns.end()) throw std::invalid_argument("Vulkan AMaZE requires a Bayer RGB pattern.");
    return static_cast<amaze::BayerPattern>(it - patterns.begin());
}

struct DispatchGeometry {
    uint32_t width;
    uint32_t height;
    uint32_t wordColumns = ceilDiv(width, 4);
    uint32_t prepareX = ceilDiv(wordColumns, kPrepareGroup[0]);
    uint32_t prepareY = ceilDiv(height, kPrepareGroup[1]);
    uint32_t expandX = ceilDiv(wordColumns, kExpandGroup[0]);
    uint32_t expandY = ceilDiv(height, kExpandGroup[1]);
    size_t pixels = size_t(width) * height;
    size_t peakWords = size_t(wordColumns) * height;
    size_t countWords = size_t(prepareX) * prepareY;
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

class RgbReadback {
public:
    RgbReadback(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const DispatchGeometry& geometry,
                uint32_t bandRows) : view_{{}, geometry.width, geometry.height} {
        for (uint32_t y = 0; y < geometry.height; y += bandRows) {
            const size_t samples = size_t(geometry.width) * std::min(bandRows, geometry.height - y) * 3;
            auto buffer = std::make_unique<Buffer>(device, memory, samples * sizeof(float), BufferMemory::Readback);
            view_.bands.push_back(buffer->view());
            bands_.push_back(std::move(buffer));
        }
    }

    const amaze::LinearRgbBufferView& view() const { return view_; }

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
    amaze::LinearRgbBufferView view_;
    std::vector<std::unique_ptr<Buffer>> bands_;
};

struct RawBuffers {
    Buffer raw;
    Buffer gains;
    Buffer bayer;
    Buffer peaks;
    std::unique_ptr<RgbReadback> rgb;
};

void uploadShading(const Buffer& upload, const ShadingGrid& grid, const BayerRaster& raster) {
    if (grid.gains.empty()) return;
    auto* destination = static_cast<float*>(upload.mapped());
    std::memcpy(destination, grid.gains.data(), grid.gains.size() * sizeof(float));
    destination += grid.gains.size();
    const auto appendAxis = [&destination](int extent, int origin, int active, int map) {
        for (int i = 0; i < extent; ++i) {
            const auto sample = shadingSample(i + origin, active, map);
            destination[0] = float(sample.lower);
            destination[1] = float(sample.upper);
            destination[2] = sample.fraction;
            destination[3] = 0.0f;
            destination += 4;
        }
    };
    appendAxis(raster.width, raster.activeX, raster.activeWidth, grid.columns);
    appendAxis(raster.height, raster.activeY, raster.activeHeight, grid.rows);
    upload.flush();
}


class RcdPipeline {
public:
    static constexpr uint32_t outputTile = 16;
    static constexpr uint32_t sharedBytes = 13792; // Matches the tile storage in rcd.comp.

    RcdPipeline(VkDevice device, VkPipelineCache cache) : device_(device), cache_(cache) {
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
            pipeline_ = createComputePipeline(device_, cache, layout_, "rcd.comp");
        } catch (...) {
            release();
            throw;
        }
    }
    ~RcdPipeline() { release(); }
    RcdPipeline(const RcdPipeline&) = delete;
    RcdPipeline& operator=(const RcdPipeline&) = delete;

    void bindBuffers(const Buffer& bayer, const amaze::LinearRgbBufferView& rgb,
                     const Buffer* filParameters = nullptr) {
        if (filParameters && !filPipeline_) {
            filPipeline_ = createComputePipeline(device_, cache_, layout_, "rcd_fil.comp");
        }
        if (sets_.size() < rgb.bands.size()) allocateSets(uint32_t(rgb.bands.size()));
        const auto input = bayer.descriptor();
        const auto parameters = filParameters ? filParameters->descriptor() : VkDescriptorBufferInfo{};
        for (size_t i = 0; i < rgb.bands.size(); ++i) {
            const auto& band = rgb.bands[i];
            const VkDescriptorBufferInfo output{band.buffer, band.offset, band.range};
            const std::array<VkWriteDescriptorSet, 3> writes{{
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_[i], 0, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &input, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_[i], 1, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &output, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_[i], 2, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &parameters, nullptr},
            }};
            vkUpdateDescriptorSets(device_, filParameters ? 3 : 2, writes.data(), 0, nullptr);
        }
    }

    void record(VkCommandBuffer cmd, const BayerRaster& raster, const amaze::LinearRgbBufferView& rgb,
                float inverseHeadroom, bool filHeadroom = false) const {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, filHeadroom ? filPipeline_ : pipeline_);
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
        if (filPipeline_) vkDestroyPipeline(device_, filPipeline_, nullptr);
        if (pipeline_) vkDestroyPipeline(device_, pipeline_, nullptr);
        if (layout_) vkDestroyPipelineLayout(device_, layout_, nullptr);
        if (setLayout_) vkDestroyDescriptorSetLayout(device_, setLayout_, nullptr);
    }

    VkDevice device_;
    VkPipelineCache cache_;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkPipeline filPipeline_ = VK_NULL_HANDLE;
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

    std::array<DevelopedFrame, 2> develop(
        const RawPlane& reference, const RawPlane& highlight, const BayerRaster& raster,
        const RawCalibration& referenceCalibration, const RawCalibration& highlightCalibration, RawDemosaic demosaic,
        bool gpuDemosaic
    ) {
        if (!prepare_) createPipelines();
        const DispatchGeometry geometry{uint32_t(raster.width), uint32_t(raster.height)};
        const size_t rawBytes = (std::max(referenceCalibration.planeBytes, highlightCalibration.planeBytes) + 3) & ~size_t(3);
        const size_t gainCount = std::max(reference.shading.gains.size(), highlight.shading.gains.size());
        const size_t axisCount = (size_t(geometry.width) + geometry.height) * 4;
        const size_t gainBytes = sizeof(float) * (gainCount ? gainCount + axisCount : 4);
        const size_t bayerBytes = geometry.pixels * sizeof(float);
        const size_t peakBytes = (2 * geometry.peakWords + geometry.countWords) * sizeof(uint32_t);
        const auto& limits = properties_.limits;
        if (std::max({rawBytes, gainBytes, bayerBytes, peakBytes}) > bufferLimit_ ||
            geometry.expandX > limits.maxComputeWorkGroupCount[0] ||
            geometry.expandY > limits.maxComputeWorkGroupCount[1]) {
            throw std::runtime_error("RAW frame exceeds this Vulkan device's compute buffer limits.");
        }
        const bool gpuRcd = gpuDemosaic && demosaic == RawDemosaic::Rcd;
        const uint32_t rowAlignment = gpuRcd ? RcdPipeline::outputTile : amaze::AmazePipeline::outputTileRows;
        const uint32_t bandRows = gpuDemosaic ? outputBandRows(geometry, bufferLimit_, rowAlignment) : 0;
        if (gpuRcd) {
            configureRcd(geometry, bandRows);
        } else if (gpuDemosaic) {
            configureAmaze(geometry, amazePattern(raster.cfa), bandRows);
        }
        RawBuffers buffers{
            {device_, memory_, rawBytes, BufferMemory::Upload},
            {device_, memory_, gainBytes, BufferMemory::Upload},
            {device_, memory_, bayerBytes, gpuDemosaic ? BufferMemory::Device : BufferMemory::Readback},
            {device_, memory_, peakBytes, BufferMemory::Readback},
            gpuDemosaic ? std::make_unique<RgbReadback>(device_, memory_, geometry, bandRows) : nullptr,
        };
        const std::array<VkDescriptorBufferInfo, kRawBindings> inputs{
            buffers.raw.descriptor(), buffers.gains.descriptor(), buffers.bayer.descriptor(),
            buffers.peaks.descriptor(),
        };
        std::array<VkWriteDescriptorSet, kRawBindings> writes{};
        for (uint32_t i = 0; i < writes.size(); ++i) {
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptor_, i, 0, 1,
                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &inputs[i], nullptr};
        }
        vkUpdateDescriptorSets(device_, writes.size(), writes.data(), 0, nullptr);
        if (gpuRcd) rcd_->bindBuffers(buffers.bayer, buffers.rgb->view());
        return {
            developFrame(reference, raster, geometry, referenceCalibration, buffers, demosaic),
            developFrame(highlight, raster, geometry, highlightCalibration, buffers, demosaic),
        };
    }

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
                rcd_->bindBuffers(fil_->bayer(), filRgb_->view(), &fil_->parameters());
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
                rcd_->record(command_, raster, filRgb_->view(), 1.0f / calibration.shadingHeadroom, true);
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
            result.samples = demosaicCpu(RawDemosaic::Rcd, mappedBayer, raster, result.headroom);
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
                props.limits.maxPerStageDescriptorStorageBuffers < kRawBindings) continue;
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

    void createPipelines() {
        std::array<VkDescriptorSetLayoutBinding, kRawBindings> bindings{};
        for (uint32_t i = 0; i < bindings.size(); ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo setInfo{};
        setInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        setInfo.bindingCount = bindings.size();
        setInfo.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(device_, &setInfo, nullptr, &setLayout_), "Create RAW descriptor layout");

        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CalibrationConstants)};
        VkPipelineLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &setLayout_;
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &range;
        check(vkCreatePipelineLayout(device_, &layoutInfo, nullptr, &pipelineLayout_), "Create RAW pipeline layout");

        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kRawBindings};
        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.maxSets = 1;
        poolInfo.poolSizeCount = 1;
        poolInfo.pPoolSizes = &size;
        check(vkCreateDescriptorPool(device_, &poolInfo, nullptr, &descriptors_), "Create RAW descriptor pool");
        VkDescriptorSetAllocateInfo allocate{};
        allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocate.descriptorPool = descriptors_;
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &setLayout_;
        check(vkAllocateDescriptorSets(device_, &allocate, &descriptor_), "Allocate RAW descriptors");

        prepare_ = createComputePipeline(device_, cache_, pipelineLayout_, "raw16_prepare.comp");
        expand_ = createComputePipeline(device_, cache_, pipelineLayout_, "raw16_expand_peak.comp");
    }

    void configureAmaze(const DispatchGeometry& geometry, amaze::BayerPattern pattern, uint32_t bandRows) {
        const auto& limits = properties_.limits;
        if (limits.maxPerStageDescriptorStorageBuffers < 6 || limits.maxComputeWorkGroupInvocations < 256 ||
            limits.maxComputeWorkGroupSize[0] < 16 || limits.maxComputeWorkGroupSize[1] < 16) {
            throw std::runtime_error("This Vulkan GPU does not expose the workgroup resources required by AMaZE.");
        }
        if (amaze_ && amaze_->config().width == geometry.width &&
            amaze_->config().height == geometry.height && amaze_->config().pattern == pattern) return;
        amaze_.reset();
        amaze::PipelineConfig config{};
        config.width = geometry.width;
        config.height = geometry.height;
        config.pattern = pattern;
        config.inputMode = amaze::InputMode::NormalizedFloatBuffer;
        config.outputBandRows = bandRows;
        VkDeviceSize localHeap = 0;
        for (uint32_t i = 0; i < memory_.memoryHeapCount; ++i) {
            const auto& heap = memory_.memoryHeaps[i];
            if (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) localHeap = std::max(localHeap, heap.size);
        }
        const VkDeviceSize scratchBudget = std::min({kAmazeScratchBudget, bufferLimit_, localHeap / 32});
        config.tileSlots = uint32_t(std::max<VkDeviceSize>(1, std::min<VkDeviceSize>(
            limits.maxComputeWorkGroupCount[2], scratchBudget / amaze::AmazePipeline::scratchBytesPerTile)));
        amaze_ = std::make_unique<amaze::AmazePipeline>(
            amaze::VulkanContext{physical_, device_, queueFamily_, nullptr, cache_}, amazeShader, config);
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

    DevelopedFrame developFrame(
        const RawPlane& raw, const BayerRaster& raster, const DispatchGeometry& geometry,
        const RawCalibration& calibration, const RawBuffers& buffers, RawDemosaic demosaic
    ) {
        // The owned upload buffer preserves the Camera2 row and pixel strides.
        std::memcpy(buffers.raw.mapped(), raw.samples, calibration.planeBytes);
        buffers.raw.flush();
        uploadShading(buffers.gains, raw.shading, raster);

        const CalibrationConstants constants{
            {geometry.width, geometry.height, uint32_t(raw.rowStride), uint32_t(raw.pixelStride)},
            {raw.shading.gains.empty() ? 0u : uint32_t(raw.shading.columns), uint32_t(raw.shading.rows),
             uint32_t(raw.whiteLevel), geometry.wordColumns},
            raster.shadingChannels, raw.blackLevels, calibration.inverseWhiteRange,
        };
        beginCommands();
        vkCmdBindDescriptorSets(command_, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout_, 0, 1, &descriptor_, 0, nullptr);
        vkCmdPushConstants(command_, pipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), &constants);
        vkCmdBindPipeline(command_, VK_PIPELINE_BIND_POINT_COMPUTE, prepare_);
        vkCmdDispatch(command_, geometry.prepareX, geometry.prepareY, 1);
        computeBarrier(command_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        vkCmdBindPipeline(command_, VK_PIPELINE_BIND_POINT_COMPUTE, expand_);
        vkCmdDispatch(command_, geometry.expandX, geometry.expandY, 1);
        if (buffers.rgb) {
            const float scale = 1.0f / calibration.shadingHeadroom;
            if (demosaic == RawDemosaic::Rcd) {
                rcd_->record(command_, raster, buffers.rgb->view(), scale);
            } else {
                // Rawr's AMaZE working thresholds are set at 0.8 / 1.0. Export reverses this gain before HDR.
                amaze_->record(command_,
                               {buffers.bayer.view(), geometry.width, geometry.height, amaze_->config().pattern},
                               buffers.rgb->view(), {scale, scale, scale});
            }
        }
        computeBarrier(command_, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        submitAndWait();

        buffers.peaks.invalidate();
        const auto* words = static_cast<const uint32_t*>(buffers.peaks.mapped());
        const auto* counts = words + 2 * geometry.peakWords;
        const int saturated = std::accumulate(counts, counts + geometry.countWords, 0u);
        std::vector<uint8_t> peak;
        const auto* bytes = reinterpret_cast<const uint8_t*>(words);
        if (geometry.width % 4 == 0) {
            peak.assign(bytes, bytes + geometry.pixels);
        } else {
            peak.resize(geometry.pixels);
            for (uint32_t y = 0; y < geometry.height; ++y) {
                std::memcpy(peak.data() + size_t(y) * geometry.width,
                            bytes + size_t(y) * geometry.wordColumns * 4, geometry.width);
            }
        }

        if (buffers.rgb) return {buffers.rgb->read(), std::move(peak), saturated};
        buffers.bayer.invalidate();
        const auto* samples = static_cast<const float*>(buffers.bayer.mapped());
        std::vector<float> cachedSamples;
        if (!buffers.bayer.hostCached()) {
            cachedSamples.assign(samples, samples + geometry.pixels);
            samples = cachedSamples.data();
        }
        auto rgb = demosaicCpu(demosaic, samples, raster, calibration.shadingHeadroom);
        return {std::move(rgb), std::move(peak), saturated};
    }

    void release() {
        amaze_.reset();
        rcd_.reset();
        filRgb_.reset();
        fil_.reset();
        if (timestamps_) vkDestroyQueryPool(device_, timestamps_, nullptr);
        if (expand_) vkDestroyPipeline(device_, expand_, nullptr);
        if (prepare_) vkDestroyPipeline(device_, prepare_, nullptr);
        if (descriptors_) vkDestroyDescriptorPool(device_, descriptors_, nullptr);
        if (pipelineLayout_) vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
        if (setLayout_) vkDestroyDescriptorSetLayout(device_, setLayout_, nullptr);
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
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptors_ = VK_NULL_HANDLE;
    VkDescriptorSet descriptor_ = VK_NULL_HANDLE;
    VkPipeline prepare_ = VK_NULL_HANDLE;
    VkPipeline expand_ = VK_NULL_HANDLE;
    VkQueryPool timestamps_ = VK_NULL_HANDLE;
    std::unique_ptr<amaze::AmazePipeline> amaze_;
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
    // Descriptor updates and scratch reuse are serialized across both single and pair capture.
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

std::array<DevelopedFrame, 2> developRawPairVulkan(
    const RawPlane& reference, const RawPlane& highlight, const BayerRaster& raster, RawDemosaic demosaic,
    bool gpuDemosaic
) {
    const auto referenceCalibration = validateRawPlane(reference, raster);
    const auto highlightCalibration = validateRawPlane(highlight, raster);
    return withRawVulkan([&](RawVulkan& gpu) {
        return gpu.develop(reference, highlight, raster, referenceCalibration, highlightCalibration, demosaic, gpuDemosaic);
    });
}

SingleBayerVulkan developSingleVulkan(const RawPlane& raw, const BayerRaster& raster,
    const std::array<float, 3>& whiteBalance, bool highlights, SingleVulkanOutput output, SingleDevelopTimings& timings) {
    const auto calibration = validateRawPlane(raw, raster);
    return withRawVulkan([&](RawVulkan& gpu) {
        return gpu.developSingle(raw, raster, calibration, whiteBalance, highlights, output, timings);
    });
}

} // namespace flash::rawpipeline
