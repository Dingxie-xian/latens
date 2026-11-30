#pragma once

#include <chrono>

#ifdef __ANDROID__
#include <android/trace.h>
#endif

namespace flash::rawpipeline {

using PipelineClock = std::chrono::steady_clock;

inline double elapsedMs(PipelineClock::time_point started) {
    return std::chrono::duration<double, std::milli>(PipelineClock::now() - started).count();
}

class TraceSection {
public:
    explicit TraceSection(const char* name) {
#ifdef __ANDROID__
        ATrace_beginSection(name);
#else
        (void) name;
#endif
    }

    ~TraceSection() {
#ifdef __ANDROID__
        ATrace_endSection();
#endif
    }

    TraceSection(const TraceSection&) = delete;
    TraceSection& operator=(const TraceSection&) = delete;
};

} // namespace flash::rawpipeline
