package app.flash.rawpipeline

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.media.Image
import android.os.Trace
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/** A RAW_SENSOR Image and the TotalCaptureResult with the same sensor timestamp. */
data class RawSensorFrame(val image: Image, val result: TotalCaptureResult)

/** Apply one white balance and a row-major 3x3 matrix from camera RGB to a linear working space. */
class CameraColorTransform(
    val workingColorSpace: String,
    whiteBalanceRgb: FloatArray,
    cameraToWorkingRgb: FloatArray,
) {
    internal val whiteBalance: FloatArray = whiteBalanceRgb.copyOf()
    internal val combinedMatrix: FloatArray

    init {
        require(workingColorSpace.isNotBlank()) { "Name the linear working color space." }
        require(whiteBalance.size == 3 && whiteBalance.all { it.isFinite() && it > 0f }) {
            "Expected three positive white balance gains."
        }
        require(cameraToWorkingRgb.size == 9) { "Expected a row-major 3x3 color matrix." }
        combinedMatrix = FloatArray(9) { i -> cameraToWorkingRgb[i] * whiteBalance[i % 3] }
        require(combinedMatrix.all { it.isFinite() }) { "Expected finite color matrix coefficients." }
    }

    companion object {
        fun fromCamera2(reference: CaptureResult): CameraColorTransform {
            val gains = requireNotNull(reference.get(CaptureResult.COLOR_CORRECTION_GAINS)) {
                "Camera2 did not report white balance gains. Supply a CameraColorTransform."
            }
            val matrix = requireNotNull(reference.get(CaptureResult.COLOR_CORRECTION_TRANSFORM)) {
                "Camera2 did not report a color matrix. Supply a CameraColorTransform."
            }
            return CameraColorTransform(
                "Linear sRGB",
                floatArrayOf(gains.red, (gains.greenEven + gains.greenOdd) * 0.5f, gains.blue),
                FloatArray(9) { i -> matrix.getElement(i % 3, i / 3).toFloat() },
            )
        }
    }
}

enum class RawDevelopmentBackend(internal val nativeCode: Int) {
    /** RAW calibration and RCD demosaicing on the CPU. */
    CPU(0),
    /** Vulkan RAW16 unpack, calibration and saturation mask, followed by CPU demosaicing. */
    VULKAN_RAW(1),
    /** Prefer Vulkan RAW with CPU RCD, with a full CPU fallback. */
    AUTO(3),
    /** RAW calibration and RCD demosaicing on the GPU. */
    VULKAN(4),
}

data class SingleRawOptions(
    val lensShadingCorrection: Boolean = true,
    /** Defaults to the captured frame's Camera2 white balance and linear sRGB matrix. */
    val colorTransform: CameraColorTransform? = null,
    val developmentBackend: RawDevelopmentBackend = RawDevelopmentBackend.AUTO,
    val highlightReconstruction: Boolean = true,
)

/** Stage durations in milliseconds. The native total includes setup and synchronization. */
data class SingleRawTimings(
    val prepareMs: Double,
    val highlightMs: Double,
    val lensShadingMs: Double,
    val demosaicMs: Double,
    val transferMs: Double,
    val denoiseMs: Double,
    val colorMs: Double,
    val totalNativeMs: Double,
)

data class SingleRawReport(
    val highlightReconstructionEnabled: Boolean,
    val timings: SingleRawTimings,
)

enum class HdrFrameUse {
    REFERENCE,
}

data class RawFrameReport(
    val timestampNs: Long,
    val exposureTimeNs: Long,
    val iso: Int,
    val relativeExposureEv: Double,
    val usedDynamicBlackLevel: Boolean,
    val usedDynamicWhiteLevel: Boolean,
    val whiteLevel: Int,
    /** Sensor photosites at or above the white level, counted before lens gain. */
    val saturatedPhotosites: Int,
    val lensShading: LensShadingStatus,
    val hdrUse: HdrFrameUse,
)

/** Owns float RGB in sensor orientation, in a scene-linear working space. Call close after use. */
class LinearRgbImage internal constructor(
    val geometry: RawSensorGeometry,
    val workingColorSpace: String,
    /** The backend that processed these frames. */
    val developmentBackend: RawDevelopmentBackend,
    val frames: List<RawFrameReport>,
    /** The camera HAL may already supply partially corrected Bayer samples. */
    val sensorLensShadingApplied: Boolean?,
    private var handle: Long,
) : Closeable {
    var singleRaw: SingleRawReport? = null
        private set

    internal constructor(
        geometry: RawSensorGeometry,
        workingColorSpace: String,
        developmentBackend: RawDevelopmentBackend,
        frame: RawFrameReport,
        sensorLensShadingApplied: Boolean?,
        handle: Long,
        singleRaw: SingleRawReport,
    ) : this(geometry, workingColorSpace, developmentBackend, listOf(frame), sensorLensShadingApplied, handle) {
        this.singleRaw = singleRaw
    }

    val width: Int get() = geometry.imageRegion.width
    val height: Int get() = geometry.imageRegion.height

    /** Append rows of signed, interleaved RGB float samples to destination at its current position. */
    @Synchronized
    fun copyRowsTo(destination: FloatBuffer, firstRow: Int = 0, rowCount: Int = height - firstRow) {
        check(handle != 0L) { "The linear image is closed." }
        require(firstRow in 0..height && rowCount in 0..(height - firstRow)) { "Invalid RGB row interval." }
        val firstSample = firstRow * width * 3
        val sampleCount = rowCount * width * 3
        require(!destination.isReadOnly && destination.remaining() >= sampleCount) {
            "Provide a writable destination with room for $sampleCount float samples."
        }
        val pixels = NativePipeline.viewPixels(handle).order(ByteOrder.nativeOrder()).asFloatBuffer()
        pixels.position(firstSample)
        pixels.limit(firstSample + sampleCount)
        destination.put(pixels)
    }

    @Synchronized
    override fun close() {
        if (handle == 0L) return
        NativePipeline.releasePixels(handle)
        handle = 0L
    }
}

object RawPipeline {
    /** Develop one captured RAW while its Image is still borrowed by the capture callback. */
    fun process(capture: CapturedRawSingle, options: SingleRawOptions = SingleRawOptions()): LinearRgbImage =
        process(capture.frame, capture.characteristics, options)

    /** Develop one RAW through FILCamera and RCD. Keep the caller-owned Image open until this returns. */
    fun process(
        frame: RawSensorFrame,
        characteristics: CameraCharacteristics,
        options: SingleRawOptions = SingleRawOptions(),
    ): LinearRgbImage {
        Trace.beginSection("RawPipeline.singleToLinearRgb")
        try {
            val input = Camera2RawInput.from(frame, characteristics, options.lensShadingCorrection)
            val geometry = input.geometry
            requireRgbSize(geometry)
            val cfa = geometry.cropCfa()
            val color = options.colorTransform ?: CameraColorTransform.fromCamera2(frame.result)
            val summary = IntArray(2)
            val timings = DoubleArray(8)
            val handle = NativePipeline.processSingle(
                input, geometry.nativeBounds(), cfa, geometry.shadingChannels(cfa), color.whiteBalance,
                color.combinedMatrix, options.developmentBackend.nativeCode, options.highlightReconstruction,
                summary, timings,
            )
            check(handle != 0L) { "The native single RAW pipeline returned no output." }
            try {
                val backend = RawDevelopmentBackend.entries.first {
                    it != RawDevelopmentBackend.AUTO && it.nativeCode == summary[1]
                }
                return LinearRgbImage(
                    geometry, color.workingColorSpace, backend, input.report(summary[0]),
                    characteristics.get(CameraCharacteristics.SENSOR_INFO_LENS_SHADING_APPLIED), handle,
                    SingleRawReport(
                        options.highlightReconstruction,
                        SingleRawTimings(
                            prepareMs = timings[0],
                            highlightMs = timings[1],
                            lensShadingMs = timings[2],
                            demosaicMs = timings[3],
                            transferMs = timings[4],
                            denoiseMs = timings[5],
                            colorMs = timings[6],
                            totalNativeMs = timings[7],
                        ),
                    ),
                )
            } catch (failure: Throwable) {
                NativePipeline.releasePixels(handle)
                throw failure
            }
        } finally {
            Trace.endSection()
        }
    }

    private fun RawSensorGeometry.cropCfa() = IntArray(4) { bayerPattern.colorAt(sensorSite(it)) }

    private fun RawSensorGeometry.shadingChannels(cfa: IntArray) = IntArray(4) { cropSite ->
        when (cfa[cropSite]) {
            0 -> 0
            2 -> 3
            else -> 1 + (sensorSite(cropSite) shr 1)
        }
    }

    private fun requireRgbSize(geometry: RawSensorGeometry) {
        require(geometry.imageRegion.width.toLong() * geometry.imageRegion.height <= Int.MAX_VALUE / 12) {
            "The RGB output would exceed the maximum direct buffer size."
        }
    }

    private fun Camera2RawInput.report(saturated: Int) =
        RawFrameReport(
            timestampNs, exposureTimeNs, iso, 0.0, hasDynamicBlackLevel, hasDynamicWhiteLevel,
            whiteLevel, saturated, shadingStatus, HdrFrameUse.REFERENCE,
        )
}

internal object NativePipeline {
    init {
        System.loadLibrary("rawpipeline")
    }

    external fun processSingle(
        frame: Camera2RawInput,
        bounds: IntArray,
        cfa: IntArray,
        shadingChannels: IntArray,
        whiteBalance: FloatArray,
        colorMatrix: FloatArray,
        backend: Int,
        highlights: Boolean,
        summary: IntArray,
        stageMs: DoubleArray,
    ): Long

    external fun viewPixels(handle: Long): ByteBuffer
    external fun releasePixels(handle: Long)
}
