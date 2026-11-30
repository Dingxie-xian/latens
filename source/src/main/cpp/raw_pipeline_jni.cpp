#include <jni.h>

#include "chroma_denoise.h"
#include "burstmerge/memory_merge.h"
#include "hdr/hdr_merge.h"
#include "linear_color.h"
#include "raw_develop.h"
#include "raw_trace.h"
#include "single_frame.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <utility>

namespace flash::rawpipeline {
namespace {

constexpr jsize kBurstSummaryCount = 14;
constexpr jsize kBurstExtraMetrics = 6;
constexpr jsize kBurstMetricsCount = static_cast<jsize>(burst::MergeStage::Count) + kBurstExtraMetrics;

struct PendingJavaException {};

void checkJava(JNIEnv& env) {
    if (env.ExceptionCheck()) throw PendingJavaException{};
}

void reportError(JNIEnv& env, const char* type, const char* message) {
    if (env.ExceptionCheck()) return;
    if (const auto cls = env.FindClass(type)) env.ThrowNew(cls, message);
}

template <size_t Count>
std::array<int, Count> getInts(JNIEnv& env, jintArray values) {
    if (!values || env.GetArrayLength(values) != Count) {
        throw std::invalid_argument("Invalid RAW pipeline integer metadata.");
    }
    std::array<int, Count> items{};
    env.GetIntArrayRegion(values, 0, Count, items.data());
    checkJava(env);
    return items;
}

template <size_t Count>
std::array<float, Count> getFloats(JNIEnv& env, jfloatArray values) {
    if (!values || env.GetArrayLength(values) != Count) {
        throw std::invalid_argument("Invalid RAW pipeline float metadata.");
    }
    std::array<float, Count> items{};
    env.GetFloatArrayRegion(values, 0, Count, items.data());
    checkJava(env);
    return items;
}

struct BorrowedBytes {
    const uint8_t* data;
    size_t size;
};

BorrowedBytes borrowDirectBytes(JNIEnv& env, jobject buffer) {
    if (!buffer) throw std::invalid_argument("Missing Camera2 RAW plane buffer.");
    const auto* bytes = static_cast<const uint8_t*>(env.GetDirectBufferAddress(buffer));
    const auto capacity = env.GetDirectBufferCapacity(buffer);
    if (!bytes || capacity < 0) throw std::invalid_argument("Expected a direct Camera2 RAW plane buffer.");
    const auto cls = env.GetObjectClass(buffer);
    checkJava(env);
    const auto position = env.GetMethodID(cls, "position", "()I");
    checkJava(env);
    const auto limit = env.GetMethodID(cls, "limit", "()I");
    checkJava(env);
    const auto start = env.CallIntMethod(buffer, position);
    checkJava(env);
    const auto end = env.CallIntMethod(buffer, limit);
    checkJava(env);
    env.DeleteLocalRef(cls);
    if (start < 0 || end < start || end > capacity) {
        throw std::invalid_argument("Invalid Camera2 RAW buffer window.");
    }
    return {bytes + start, size_t(end - start)};
}

jfieldID getField(JNIEnv& env, jclass cls, const char* name, const char* type) {
    const auto field = env.GetFieldID(cls, name, type);
    checkJava(env);
    return field;
}

struct InputFields {
    jfieldID plane;
    jfieldID rowStride;
    jfieldID pixelStride;
    jfieldID blackLevels;
    jfieldID whiteLevel;
    jfieldID shadingGains;
    jfieldID shadingColumns;
    jfieldID shadingRows;
    jfieldID exposureSeconds;
    jfieldID iso;
    jfieldID aperture;

    InputFields(JNIEnv& env, jclass cls)
        : plane(getField(env, cls, "plane", "Ljava/nio/ByteBuffer;")),
          rowStride(getField(env, cls, "rowStride", "I")),
          pixelStride(getField(env, cls, "pixelStride", "I")),
          blackLevels(getField(env, cls, "blackLevels", "[F")),
          whiteLevel(getField(env, cls, "whiteLevel", "I")),
          shadingGains(getField(env, cls, "shadingGains", "[F")),
          shadingColumns(getField(env, cls, "shadingColumns", "I")),
          shadingRows(getField(env, cls, "shadingRows", "I")),
          exposureSeconds(getField(env, cls, "exposureSeconds", "D")),
          iso(getField(env, cls, "iso", "I")),
          aperture(getField(env, cls, "aperture", "F")) {}
};

struct BracketInput {
    RawPlane plane;
    double seconds;
    float iso;
    float aperture;

    HdrFrameView hdrView(const DevelopedFrame& frame) const {
        return {frame.rgb, frame.sensorPeak, seconds, iso, aperture};
    }
};

ShadingGrid readShadingGrid(JNIEnv& env, jfloatArray map, int columns, int rows) {
    if (!map) throw std::invalid_argument("Missing Camera2 shading metadata.");
    std::vector<float> gains(env.GetArrayLength(map));
    if (!gains.empty()) env.GetFloatArrayRegion(map, 0, gains.size(), gains.data());
    checkJava(env);
    return {columns, rows, std::move(gains)};
}

BracketInput readInput(JNIEnv& env, jobject frame, const InputFields& fields, bool includeShading = true) {
    if (!frame) throw std::invalid_argument("Missing Camera2 RAW frame.");
    const auto buffer = env.GetObjectField(frame, fields.plane);
    checkJava(env);
    const auto bytes = borrowDirectBytes(env, buffer);
    env.DeleteLocalRef(buffer);

    const auto black = static_cast<jfloatArray>(env.GetObjectField(frame, fields.blackLevels));
    checkJava(env);
    const auto blackLevels = getFloats<4>(env, black);
    env.DeleteLocalRef(black);
    ShadingGrid shading{};
    if (includeShading) {
        const auto map = static_cast<jfloatArray>(env.GetObjectField(frame, fields.shadingGains));
        checkJava(env);
        shading = readShadingGrid(env, map, env.GetIntField(frame, fields.shadingColumns),
                                  env.GetIntField(frame, fields.shadingRows));
        env.DeleteLocalRef(map);
    }

    return {
        {
            bytes.data, bytes.size,
            env.GetIntField(frame, fields.rowStride),
            env.GetIntField(frame, fields.pixelStride),
            blackLevels,
            env.GetIntField(frame, fields.whiteLevel),
            std::move(shading),
        },
        env.GetDoubleField(frame, fields.exposureSeconds),
        static_cast<float>(env.GetIntField(frame, fields.iso)),
        env.GetFloatField(frame, fields.aperture),
    };
}

burst::RawFrameView readBurstInput(JNIEnv& env, jobject frame, jclass cls, const InputFields& fields) {
    const auto input = readInput(env, frame, fields, false);
    const auto& raw = input.plane;
    const auto exposure = env.GetLongField(frame, getField(env, cls, "exposureTimeNs", "J"));
    const auto iso = env.GetIntField(frame, fields.iso);
    const auto noise = static_cast<jdoubleArray>(env.GetObjectField(frame, getField(env, cls, "noiseProfile", "[D")));
    checkJava(env);
    std::optional<std::array<burst::SensorNoise, 4>> profile;
    if (noise) {
        if (env.GetArrayLength(noise) != 8) throw std::invalid_argument("Invalid Camera2 noise profile size.");
        std::array<jdouble, 8> coefficients;
        env.GetDoubleArrayRegion(noise, 0, coefficients.size(), coefficients.data());
        checkJava(env);
        env.DeleteLocalRef(noise);
        profile.emplace();
        for (size_t i = 0; i < profile->size(); ++i) {
            (*profile)[i] = {coefficients[i * 2], coefficients[i * 2 + 1]};
        }
    }
    const auto gains = static_cast<jfloatArray>(env.GetObjectField(frame, getField(env, cls, "highlightColorGains", "[F")));
    checkJava(env);
    const auto gainValues = getFloats<3>(env, gains);
    env.DeleteLocalRef(gains);
    return {{raw.samples, raw.bytes, raw.rowStride, raw.pixelStride, raw.blackLevels,
             raw.whiteLevel, exposure, iso}, profile, gainValues};
}

std::vector<float> developAndMerge(
    const BracketInput& reference, const BracketInput& highlight, const BayerRaster& raster,
    RawDevelopmentBackend backend, RawDemosaic demosaic, std::array<jint, 2>& saturation,
    std::array<jint, 2>& processingResult
) {
    auto bracket = developRawPair(reference.plane, highlight.plane, raster, backend, demosaic);
    auto& [base, shortFrame] = bracket.frames;
    saturation = {base.saturatedPhotosites, shortFrame.saturatedPhotosites};
    const auto mergeResult = mergeHdrPair(
        raster.width, raster.height, reference.hdrView(base), highlight.hdrView(shortFrame),
        true, true, base.rgb
    );
    processingResult = {static_cast<jint>(mergeResult), static_cast<jint>(bracket.backend)};
    return std::move(base.rgb);
}

void applyColor(std::vector<float>& rgb, const std::array<float, 9>& matrix) {
    const size_t samples = rgb.size();
    #pragma omp parallel for schedule(static) num_threads(4)
    for (size_t i = 0; i < samples; i += 3) {
        transformLinearRgb(rgb.data() + i, matrix);
    }
}

template <typename Work>
jlong runNative(JNIEnv& env, Work&& work) {
    try {
        return work();
    } catch (const PendingJavaException&) {
        return 0;
    } catch (const std::bad_alloc&) {
        reportError(env, "java/lang/OutOfMemoryError", "Insufficient native memory for RAW development.");
    } catch (const std::invalid_argument& e) {
        reportError(env, "java/lang/IllegalArgumentException", e.what());
    } catch (const std::exception& e) {
        reportError(env, "java/lang/IllegalStateException", e.what());
    }
    return 0;
}

void writeBurstReport(JNIEnv& env, const burst::MergedBayer& bayer, jintArray summary, jdoubleArray metrics) {
    const auto& s = bayer.diagnostics;
    const auto [minX, maxX] = std::minmax_element(s.tileX.begin(), s.tileX.end());
    const auto [minY, maxY] = std::minmax_element(s.tileY.begin(), s.tileY.end());
    const std::array<jint, kBurstSummaryCount> ints{
        bayer.referenceIndex, jint(s.saturated[0]), jint(s.saturated[1]), jint(s.clippedCells), jint(s.outsideCells),
        s.globalX, s.globalY, jint(s.tilesX), jint(s.tilesY), *minX, *maxX, *minY, *maxY, jint(s.contributingCells),
    };
    const std::array<jdouble, kBurstExtraMetrics> extra{s.alignmentConfidence, s.measuredNoise, s.sensorNoise, s.noiseFloor,
                                      s.minSample, s.maxSample};
    env.SetIntArrayRegion(summary, 0, ints.size(), ints.data());
    checkJava(env);
    env.SetDoubleArrayRegion(metrics, 0, s.ms.size(), s.ms.data());
    checkJava(env);
    env.SetDoubleArrayRegion(metrics, s.ms.size(), extra.size(), extra.data());
    checkJava(env);
}

} // namespace
} // namespace flash::rawpipeline

extern "C" JNIEXPORT jlong JNICALL
Java_app_flash_rawpipeline_NativePipeline_processSingle(
    JNIEnv* jni, jobject, jobject frame, jintArray bounds, jintArray cfa, jintArray shadingChannels,
    jfloatArray whiteBalance, jfloatArray colorMatrix, jint backend, jboolean highlights,
    jintArray summary, jdoubleArray stageMs
) {
    using namespace flash::rawpipeline;
    auto& env = *jni;
    return runNative(env, [&] {
        if (!frame || !summary || !stageMs || env.GetArrayLength(summary) != 2 || env.GetArrayLength(stageMs) != 8) {
            throw std::invalid_argument("Invalid single-frame RAW request or timing report.");
        }
        TraceSection trace("Flash single RAW to linear RGB");
        const auto started = PipelineClock::now();
        const auto cls = env.GetObjectClass(frame);
        checkJava(env);
        const InputFields fields(env, cls);
        const auto input = readInput(env, frame, fields);
        const auto rect = getInts<6>(env, bounds);
        const BayerRaster raster{rect[0], rect[1], rect[2], rect[3], rect[4], rect[5],
                                 getInts<4>(env, cfa), getInts<4>(env, shadingChannels)};
        const auto gains = getFloats<3>(env, whiteBalance);
        const auto matrix = getFloats<9>(env, colorMatrix);
        SingleFrameTimings measured;
        auto developed = processSingleFrame(input.plane, raster, gains, matrix, input.iso,
                                            static_cast<RawDevelopmentBackend>(backend), highlights == JNI_TRUE, measured);
        auto pixels = std::make_unique<std::vector<float>>(std::move(developed.rgb));
        const std::array<jint, 2> report{developed.saturatedPhotosites, static_cast<jint>(developed.backend)};
        const auto& development = measured.development;
        const std::array<jdouble, 8> timings{
            development.prepareMs, development.highlightMs, development.shadingMs, development.demosaicMs,
            development.transferMs, measured.denoiseMs, measured.colorMs, elapsedMs(started),
        };
        env.SetIntArrayRegion(summary, 0, report.size(), report.data());
        checkJava(env);
        env.SetDoubleArrayRegion(stageMs, 0, timings.size(), timings.data());
        checkJava(env);
        return reinterpret_cast<jlong>(pixels.release());
    });
}

extern "C" JNIEXPORT jlong JNICALL
Java_app_flash_rawpipeline_NativePipeline_process(
    JNIEnv* jni, jobject, jobjectArray frames, jintArray bounds, jintArray cfa, jintArray shadingChannels,
    jfloatArray colorMatrix, jint backend, jint demosaic, jintArray saturatedPhotosites, jintArray processingResult
) {
    using namespace flash::rawpipeline;
    JNIEnv& env = *jni;
    return runNative(env, [&] {
        const auto base = env.GetObjectArrayElement(frames, 0);
        checkJava(env);
        const auto highlight = env.GetObjectArrayElement(frames, 1);
        checkJava(env);
        const InputFields fields(env, env.GetObjectClass(base));
        const auto reference = readInput(env, base, fields);
        const auto source = readInput(env, highlight, fields);
        const auto rect = getInts<6>(env, bounds);
        const BayerRaster raster{
            rect[0], rect[1], rect[2], rect[3], rect[4], rect[5],
            getInts<4>(env, cfa), getInts<4>(env, shadingChannels),
        };
        const auto matrix = getFloats<9>(env, colorMatrix);
        std::array<jint, 2> saturation{};
        std::array<jint, 2> result{};
        auto pixels = std::make_unique<std::vector<float>>(
            developAndMerge(reference, source, raster, static_cast<RawDevelopmentBackend>(backend),
                            static_cast<RawDemosaic>(demosaic), saturation, result)
        );
        denoiseChroma(*pixels, raster.width, raster.height, reference.iso);
        applyColor(*pixels, matrix);
        env.SetIntArrayRegion(saturatedPhotosites, 0, saturation.size(), saturation.data());
        checkJava(env);
        env.SetIntArrayRegion(processingResult, 0, result.size(), result.data());
        checkJava(env);
        return reinterpret_cast<jlong>(pixels.release());
    });
}

extern "C" JNIEXPORT jlong JNICALL
Java_app_flash_rawpipeline_NativePipeline_mergeBayer(
    JNIEnv* jni, jobject, jobjectArray frames, jintArray crop, jintArray sensorCfa,
    jint maxThreads, jboolean recoverHighlights, jintArray summary, jdoubleArray metrics
) {
    using namespace flash;
    using namespace flash::rawpipeline;
    auto& env = *jni;
    return runNative(env, [&] {
        if (!frames || env.GetArrayLength(frames) != 2 || !summary || !metrics ||
            env.GetArrayLength(summary) != kBurstSummaryCount || env.GetArrayLength(metrics) != kBurstMetricsCount) {
            throw std::invalid_argument("Invalid two-frame Bayer merge request.");
        }
        const auto first = env.GetObjectArrayElement(frames, 0);
        checkJava(env);
        const auto second = env.GetObjectArrayElement(frames, 1);
        checkJava(env);
        if (!first || !second) throw std::invalid_argument("Both RAW_SENSOR frames must be present.");
        const auto cls = env.GetObjectClass(first);
        checkJava(env);
        const InputFields fields(env, cls);
        const std::array<burst::RawFrameView, 2> inputs{
            readBurstInput(env, first, cls, fields), readBurstInput(env, second, cls, fields),
        };
        const auto rect = getInts<4>(env, crop);
        const burst::BayerGeometry geometry{rect[0], rect[1], rect[2], rect[3], getInts<4>(env, sensorCfa)};
        auto bayer = std::make_unique<burst::MergedBayer>(
            burst::mergeRawPair(inputs, geometry, {maxThreads, recoverHighlights == JNI_TRUE})
        );
        writeBurstReport(env, *bayer, summary, metrics);
        return reinterpret_cast<jlong>(bayer.release());
    });
}

extern "C" JNIEXPORT jobject JNICALL
Java_app_flash_rawpipeline_NativePipeline_viewBayer(JNIEnv* env, jobject, jlong handle) {
    const auto& samples = reinterpret_cast<const flash::burst::MergedBayer*>(handle)->samples;
    return env->NewDirectByteBuffer(const_cast<float*>(samples.data()), jlong(samples.size() * sizeof(float)));
}

extern "C" JNIEXPORT void JNICALL
Java_app_flash_rawpipeline_NativePipeline_releaseBayer(JNIEnv*, jobject, jlong handle) {
    delete reinterpret_cast<flash::burst::MergedBayer*>(handle);
}

extern "C" JNIEXPORT jlong JNICALL
Java_app_flash_rawpipeline_NativePipeline_developBayer(
    JNIEnv* jni, jobject, jlong handle, jintArray bounds, jintArray shadingChannels,
    jfloatArray shadingGains, jint gridColumns, jint gridRows, jfloatArray colorMatrix, jdoubleArray stageMs
) {
    using namespace flash::rawpipeline;
    using Clock = std::chrono::steady_clock;
    auto& env = *jni;
    return runNative(env, [&] {
        if (!handle || !stageMs || env.GetArrayLength(stageMs) != 2) {
            throw std::invalid_argument("Missing owned Bayer buffer or development report.");
        }
        auto& bayer = *reinterpret_cast<flash::burst::MergedBayer*>(handle);
        const auto rect = getInts<6>(env, bounds);
        if (rect[0] != bayer.geometry.width || rect[1] != bayer.geometry.height) {
            throw std::invalid_argument("Bayer and RCD geometry disagree.");
        }
        const BayerRaster raster{rect[0], rect[1], rect[2], rect[3], rect[4], rect[5],
                                 bayer.geometry.cropCfa(), getInts<4>(env, shadingChannels)};
        const auto shading = readShadingGrid(env, shadingGains, gridColumns, gridRows);
        const auto matrix = getFloats<9>(env, colorMatrix);
        const auto start = Clock::now();
        auto rgb = std::make_unique<std::vector<float>>(
            developMergedBayer(bayer.samples, raster, shading, bayer.diagnostics.maxSample)
        );
        std::vector<float>().swap(bayer.samples);
        const auto demosaiced = Clock::now();
        denoiseChroma(*rgb, raster.width, raster.height, static_cast<float>(bayer.iso));
        applyColor(*rgb, matrix);
        const std::array<jdouble, 2> timings{
            std::chrono::duration<double, std::milli>(demosaiced - start).count(),
            std::chrono::duration<double, std::milli>(Clock::now() - demosaiced).count(),
        };
        env.SetDoubleArrayRegion(stageMs, 0, timings.size(), timings.data());
        checkJava(env);
        return reinterpret_cast<jlong>(rgb.release());
    });
}

extern "C" JNIEXPORT jobject JNICALL
Java_app_flash_rawpipeline_NativePipeline_viewPixels(JNIEnv* env, jobject, jlong handle) {
    auto& rgb = *reinterpret_cast<std::vector<float>*>(handle);
    return env->NewDirectByteBuffer(rgb.data(), jlong(rgb.size() * sizeof(float)));
}

extern "C" JNIEXPORT void JNICALL
Java_app_flash_rawpipeline_NativePipeline_releasePixels(JNIEnv*, jobject, jlong handle) {
    delete reinterpret_cast<std::vector<float>*>(handle);
}
