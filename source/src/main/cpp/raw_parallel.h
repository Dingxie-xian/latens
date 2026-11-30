#pragma once

#include <algorithm>
#include <cstddef>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace flash::rawpipeline {

inline int rawWorkers(std::size_t pixels) {
#ifdef _OPENMP
    // Small rasters and calls inside an existing team run inline.
    if (pixels >= 256 * 256 && !omp_in_parallel()) {
        return std::min({RAWPIPELINE_MAX_WORKERS, omp_get_max_threads(), omp_get_thread_limit()});
    }
#else
    (void) pixels;
#endif
    return 1;
}

} // namespace flash::rawpipeline
