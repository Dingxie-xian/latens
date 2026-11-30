#include <jni.h>

#include "raw_develop.h"
#include "raw_trace.h"
#include "single_frame.h"

#include <array>
#include <memory>
#include <stdexcept>
#include <utility>

namespace flash::rawpipeline {
namespace {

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
    jfieldID iso;

    InputFields(JNIEnv& env, jclass cls)
        : plane(getField(env, cls, "plane", "Ljava/nio/ByteBuffer;")),
          rowStride(getField(env, cls, "rowStride", "I")),
          pixelStride(getField(env, cls, "pixelStride", "I")),
          blackLevels(getField(env, cls, "blackLevels", "[F")),
          whiteLevel(getField(env, cls, "whiteLevel", "I")),
          shadingGains(getField(env, cls, "shadingGains", "[F")),
          shadingColumns(getField(env, cls, "shadingColumns", "I")),
          shadingRows(getField(env, cls, "shadingRows", "I")),
          iso(getField(env, cls, "iso", "I")) {}
};

ShadingGrid readShadingGrid(JNIEnv& env, jfloatArray map, int columns, int rows) {
    if (!map) throw std::invalid_argument("Missing Camera2 shading metadata.");
    std::vector<float> gains(env.GetArrayLength(map));
    if (!gains.empty()) env.GetFloatArrayRegion(map, 0, gains.size(), gains.data());
    checkJava(env);
    return {columns, rows, std::move(gains)};
}

RawPlane readInput(JNIEnv& env, jobject frame, const InputFields& fields) {
    if (!frame) throw std::invalid_argument("Missing Camera2 RAW frame.");
    const auto buffer = env.GetObjectField(frame, fields.plane);
    checkJava(env);
    const auto bytes = borrowDirectBytes(env, buffer);
    env.DeleteLocalRef(buffer);

    const auto black = static_cast<jfloatArray>(env.GetObjectField(frame, fields.blackLevels));
    checkJava(env);
    const auto blackLevels = getFloats<4>(env, black);
    env.DeleteLocalRef(black);
    const auto map = static_cast<jfloatArray>(env.GetObjectField(frame, fields.shadingGains));
    checkJava(env);
    auto shading = readShadingGrid(env, map, env.GetIntField(frame, fields.shadingColumns),
                                   env.GetIntField(frame, fields.shadingRows));
    env.DeleteLocalRef(map);

    return {
        bytes.data, bytes.size,
        env.GetIntField(frame, fields.rowStride),
        env.GetIntField(frame, fields.pixelStride),
        blackLevels,
        env.GetIntField(frame, fields.whiteLevel),
        std::move(shading),
    };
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
        const auto iso = static_cast<float>(env.GetIntField(frame, fields.iso));
        auto developed = processSingleFrame(input, raster, gains, matrix, iso,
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

extern "C" JNIEXPORT jobject JNICALL
Java_app_flash_rawpipeline_NativePipeline_viewPixels(JNIEnv* env, jobject, jlong handle) {
    auto& rgb = *reinterpret_cast<std::vector<float>*>(handle);
    return env->NewDirectByteBuffer(rgb.data(), jlong(rgb.size() * sizeof(float)));
}

extern "C" JNIEXPORT void JNICALL
Java_app_flash_rawpipeline_NativePipeline_releasePixels(JNIEnv*, jobject, jlong handle) {
    delete reinterpret_cast<std::vector<float>*>(handle);
}
