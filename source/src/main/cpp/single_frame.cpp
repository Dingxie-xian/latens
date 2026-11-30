#include "single_frame.h"

#include "raw_parallel.h"
#include "chroma_denoise.h"
#include "linear_color.h"
#include "raw_trace.h"

namespace flash::rawpipeline {

SingleDevelopedFrame processSingleFrame(
    const RawPlane& raw, const BayerRaster& raster, const std::array<float, 3>& whiteBalance,
    const std::array<float, 9>& matrix, float iso, RawDevelopmentBackend backend, bool highlights,
    SingleFrameTimings& timings
) {
    auto developed = developSingleRaw(raw, raster, whiteBalance, backend, highlights, timings.development);
    {
        TraceSection trace("Flash chroma denoise");
        const auto started = PipelineClock::now();
        denoiseChroma(developed.rgb, raster.width, raster.height, iso);
        timings.denoiseMs = elapsedMs(started);
    }
    {
        TraceSection trace("Flash linear color transform");
        const auto started = PipelineClock::now();
        const size_t samples = developed.rgb.size();
        [[maybe_unused]] const int workers = rawWorkers(samples / 3);
        #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
        for (size_t i = 0; i < samples; i += 3) {
            transformLinearRgb(developed.rgb.data() + i, matrix);
        }
        timings.colorMs = elapsedMs(started);
    }
    return developed;
}

} // namespace flash::rawpipeline
