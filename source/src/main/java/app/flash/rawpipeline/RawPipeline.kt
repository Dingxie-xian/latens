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
import kotlin.math.abs
import kotlin.math.log2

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
    /** RAW calibration and the selected demosaicing algorithm on the CPU. */
    CPU(0),
    /** Vulkan RAW16 unpack, calibration and saturation mask, followed by CPU demosaicing. */
    VULKAN_RAW(1),
    /** Vulkan RAW16 unpack, calibration, saturation mask and Rawr's AMaZE. */
    VULKAN_AMAZE(2),
    /** Prefer Vulkan RAW with CPU demosaicing, with a full CPU fallback. */
    AUTO(3),
    /** RAW calibration and the selected demosaicing algorithm on the GPU. */
    VULKAN(4),
}

enum class RawDemosaic(internal val nativeCode: Int) {
    AMAZE(0),
    RCD(1),
}

data class RawPipelineOptions(
    val lensShadingCorrection: Boolean = true,
    /** Defaults to the reference frame's Camera2 white balance and linear sRGB matrix. */
    val colorTransform: CameraColorTransform? = null,
    val developmentBackend: RawDevelopmentBackend = RawDevelopmentBackend.CPU,
    val demosaic: RawDemosaic = if (developmentBackend == RawDevelopmentBackend.VULKAN_AMAZE) {
        RawDemosaic.AMAZE
    } else RawDemosaic.RCD,
)

data class SingleRawOptions(
    val lensShadingCorrection: Boolean = true,
    /** Defaults to the captured frame's Camera2 white balance and linear sRGB matrix. */
    val colorTransform: CameraColorTransform? = null,
    val developmentBackend: RawDevelopmentBackend = RawDevelopmentBackend.AUTO,
    val highlightReconstruction: Boolean = true,
) {
    init {
        require(developmentBackend != RawDevelopmentBackend.VULKAN_AMAZE) {
            "Single RAW processing uses RCD. Choose CPU, VULKAN_RAW, VULKAN or AUTO."
        }
    }
}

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
    MERGED,
    INSUFFICIENT_OVERLAP,
    INSUFFICIENT_DETAIL,
    LOW_CORRELATION,
    EXCESSIVE_MOTION,
    NO_CONSISTENT_PIXELS,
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
    val burstMerge: BurstRgbReport? = null,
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
    const val HIGHLIGHT_EV = -0.7
    internal const val EV_TOLERANCE = 0.12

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
                    geometry, color.workingColorSpace, backend, input.report(0.0, summary[0], HdrFrameUse.REFERENCE),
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

    /** Process on a worker. With RawBurstCapture, call this before its capture callback returns. */
    fun process(bracket: CapturedRawBracket, options: RawPipelineOptions = RawPipelineOptions()): LinearRgbImage {
        val reference = bracket.frames[bracket.referenceIndex]
        val highlight = bracket.frames[1 - bracket.referenceIndex]
        return process(
            RawSensorFrame(reference.image, reference.result),
            RawSensorFrame(highlight.image, highlight.result),
            bracket.characteristics,
            options,
        )
    }

    /** Merge before demosaicing. Call while the Camera2 bracket still owns both Images. */
    fun mergeBayer(bracket: CapturedRawBracket, options: BurstMergeOptions = BurstMergeOptions()): FloatBayerRaw =
        mergeBayer(bracket.sensorFrame(0), bracket.sensorFrame(1), bracket.characteristics, options)

    /** The caller owns both Images and must keep them open through this synchronous worker call. */
    fun mergeBayer(
        first: RawSensorFrame,
        second: RawSensorFrame,
        characteristics: CameraCharacteristics,
        options: BurstMergeOptions = BurstMergeOptions(),
    ): FloatBayerRaw {
        val inputs = readPair(first, second, characteristics, correctShading = false, withBurstMetadata = true)
        val (handle, report) = mergeInputPlanes(inputs, options)
        try {
            val reference = inputs[report.referenceIndex]
            return FloatBayerRaw(reference.geometry, reference.exposureTimeNs, reference.iso, report, handle)
        } catch (failure: Throwable) {
            NativePipeline.releaseBayer(handle)
            throw failure
        }
    }

    /** Merge the RAW pair and develop the result through CPU RCD once. */
    fun processBurstMerge(
        bracket: CapturedRawBracket,
        options: BurstMergeOptions = BurstMergeOptions(),
        lensShadingCorrection: Boolean = true,
        colorTransform: CameraColorTransform? = null,
    ): LinearRgbImage = processBurstMerge(
        bracket.sensorFrame(0), bracket.sensorFrame(1), bracket.characteristics,
        options, lensShadingCorrection, colorTransform,
    )

    /** Use an existing fixed-ISO pair. The output exposure follows the shortest capture result. */
    fun processBurstMerge(
        first: RawSensorFrame,
        second: RawSensorFrame,
        characteristics: CameraCharacteristics,
        options: BurstMergeOptions = BurstMergeOptions(),
        lensShadingCorrection: Boolean = true,
        colorTransform: CameraColorTransform? = null,
    ): LinearRgbImage {
        val inputs = readPair(first, second, characteristics, lensShadingCorrection, withBurstMetadata = true)
        val shortIndex = if (inputs[0].exposureTimeNs < inputs[1].exposureTimeNs) 0 else 1
        val reference = inputs[shortIndex]
        val color = colorTransform ?: CameraColorTransform.fromCamera2(if (shortIndex == 0) first.result else second.result)
        val geometry = reference.geometry
        requireRgbSize(geometry)
        val (bayer, mergeReport) = mergeInputPlanes(inputs, options)
        try {
            val timings = DoubleArray(2)
            val rgb = NativePipeline.developBayer(
                bayer, geometry.nativeBounds(), geometry.shadingChannels(geometry.cropCfa()),
                reference.shadingGains, reference.shadingColumns, reference.shadingRows, color.combinedMatrix, timings,
            )
            check(rgb != 0L) { "The native RCD path returned no output." }
            try {
                val reports = inputs.mapIndexed { index, input ->
                    val use = when {
                        index == shortIndex -> HdrFrameUse.REFERENCE
                        mergeReport.contributingComparisonCells == 0 -> HdrFrameUse.NO_CONSISTENT_PIXELS
                        else -> HdrFrameUse.MERGED
                    }
                    val shading = if (index == shortIndex || !lensShadingCorrection) reference.shadingStatus
                                  else LensShadingStatus.DEFERRED_TO_REFERENCE
                    input.report(log2(input.exposureSeconds / reference.exposureSeconds),
                        mergeReport.saturatedPhotosites[index], use, shading)
                }
                return LinearRgbImage(
                    geometry, color.workingColorSpace, RawDevelopmentBackend.CPU, reports,
                    characteristics.get(CameraCharacteristics.SENSOR_INFO_LENS_SHADING_APPLIED), rgb,
                    BurstRgbReport(mergeReport, timings[0], timings[1]),
                )
            } catch (failure: Throwable) {
                NativePipeline.releasePixels(rgb)
                throw failure
            }
        } finally {
            NativePipeline.releaseBayer(bayer)
        }
    }

    /** Process a 0 EV and -0.7 EV pair from an existing session. The caller owns both Images. */
    fun process(
        reference: RawSensorFrame,
        highlight: RawSensorFrame,
        characteristics: CameraCharacteristics,
        options: RawPipelineOptions = RawPipelineOptions(),
    ): LinearRgbImage {
        val inputs = readPair(reference, highlight, characteristics, options.lensShadingCorrection)
        val (base, short) = inputs
        val relativeEv = log2(sceneExposure(short) / sceneExposure(base))
        require(abs(relativeEv - HIGHLIGHT_EV) <= EV_TOLERANCE) {
            "The shorter RAW frame measured $relativeEv EV relative to the reference. Expected $HIGHLIGHT_EV EV."
        }

        val geometry = base.geometry
        requireRgbSize(geometry)
        val cfa = geometry.cropCfa()
        val color = options.colorTransform ?: CameraColorTransform.fromCamera2(reference.result)
        val saturatedPhotosites = IntArray(2)
        val processingResult = IntArray(2)
        val handle = NativePipeline.process(
            inputs, geometry.nativeBounds(), cfa, geometry.shadingChannels(cfa),
            color.combinedMatrix, options.developmentBackend.nativeCode, options.demosaic.nativeCode,
            saturatedPhotosites, processingResult,
        )
        check(handle != 0L) { "The native RAW pipeline returned no output." }
        try {
            val shortFrameUse = when (processingResult[0]) {
                0 -> HdrFrameUse.MERGED
                1 -> HdrFrameUse.INSUFFICIENT_OVERLAP
                2 -> HdrFrameUse.INSUFFICIENT_DETAIL
                3 -> HdrFrameUse.LOW_CORRELATION
                4 -> HdrFrameUse.EXCESSIVE_MOTION
                5 -> HdrFrameUse.NO_CONSISTENT_PIXELS
                else -> error("Unknown HDR registration result: ${processingResult[0]}")
            }
            val backend = RawDevelopmentBackend.entries.first {
                it != RawDevelopmentBackend.AUTO && it.nativeCode == processingResult[1]
            }
            val reports = listOf(
                base.report(0.0, saturatedPhotosites[0], HdrFrameUse.REFERENCE),
                short.report(relativeEv, saturatedPhotosites[1], shortFrameUse),
            )
            return LinearRgbImage(
                geometry, color.workingColorSpace, backend, reports,
                characteristics.get(CameraCharacteristics.SENSOR_INFO_LENS_SHADING_APPLIED), handle,
            )
        } catch (failure: Throwable) {
            NativePipeline.releasePixels(handle)
            throw failure
        }
    }

    private fun CapturedRawBracket.sensorFrame(index: Int) = frames[index].let { RawSensorFrame(it.image, it.result) }

    private fun readPair(
        first: RawSensorFrame, second: RawSensorFrame, characteristics: CameraCharacteristics,
        correctShading: Boolean, withBurstMetadata: Boolean = false,
    ): Array<Camera2RawInput> {
        val physicalId = CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID
        require(first.result.get(physicalId) == second.result.get(physicalId)) { "The bracket changed physical cameras." }
        val a = Camera2RawInput.from(first, characteristics, correctShading, withBurstMetadata)
        val b = Camera2RawInput.from(second, characteristics, correctShading, withBurstMetadata)
        require(a.timestampNs != b.timestampNs && a.geometry == b.geometry) {
            "The bracket needs two different frames with identical Bayer geometry."
        }
        if (withBurstMetadata) {
            require(a.iso == b.iso && a.exposureTimeNs != b.exposureTimeNs) {
                "BurstMerge requires two distinct exposure times at the same ISO."
            }
            require(a.aperture == b.aperture &&
                first.result.get(CaptureResult.LENS_FOCAL_LENGTH) == second.result.get(CaptureResult.LENS_FOCAL_LENGTH) &&
                first.result.get(CaptureResult.LENS_FILTER_DENSITY) == second.result.get(CaptureResult.LENS_FILTER_DENSITY)
            ) { "BurstMerge requires fixed optical settings." }
        }
        return arrayOf(a, b)
    }

    private fun mergeInputPlanes(inputs: Array<Camera2RawInput>, options: BurstMergeOptions): Pair<Long, BurstMergeReport> {
        val geometry = inputs[0].geometry
        val crop = geometry.imageRegion
        val summary = IntArray(14)
        val metrics = DoubleArray(13)
        val handle = NativePipeline.mergeBayer(
            inputs, intArrayOf(crop.width, crop.height, crop.left, crop.top),
            IntArray(4) { geometry.bayerPattern.colorAt(it) }, options.maxThreads, options.recoverHighlights, summary, metrics,
        )
        check(handle != 0L) { "The native RAW merge returned no Bayer image." }
        try {
            return handle to BurstMergeReport(
                summary[0],
                BurstAlignmentReport(summary[5], summary[6], summary[7], summary[8],
                    summary[9]..summary[10], summary[11]..summary[12], metrics[7]),
                listOf(summary[1], summary[2]), summary[3], summary[4], summary[13], metrics[8], metrics[9], metrics[10],
                metrics[11].toFloat(), metrics[12].toFloat(),
                BurstMergeTimings(metrics[0], metrics[1], metrics[2], metrics[3], metrics[4], metrics[5], metrics[6]),
            )
        } catch (failure: Throwable) {
            NativePipeline.releaseBayer(handle)
            throw failure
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

    private fun sceneExposure(frame: Camera2RawInput) =
        frame.exposureSeconds * frame.iso / (frame.aperture.toDouble() * frame.aperture)

    private fun Camera2RawInput.report(
        ev: Double, saturated: Int, hdrUse: HdrFrameUse, lensShading: LensShadingStatus = shadingStatus,
    ) =
        RawFrameReport(
            timestampNs, exposureTimeNs, iso, ev, hasDynamicBlackLevel, hasDynamicWhiteLevel,
            whiteLevel, saturated, lensShading, hdrUse,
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

    external fun process(
        frames: Array<Camera2RawInput>,
        bounds: IntArray,
        cfa: IntArray,
        shadingChannels: IntArray,
        colorMatrix: FloatArray,
        backend: Int,
        demosaic: Int,
        saturatedPhotosites: IntArray,
        processingResult: IntArray,
    ): Long

    external fun viewPixels(handle: Long): ByteBuffer
    external fun releasePixels(handle: Long)
    external fun mergeBayer(
        frames: Array<Camera2RawInput>, crop: IntArray, sensorCfa: IntArray,
        maxThreads: Int, recoverHighlights: Boolean, summary: IntArray, metrics: DoubleArray,
    ): Long
    external fun viewBayer(handle: Long): ByteBuffer
    external fun releaseBayer(handle: Long)
    external fun developBayer(
        handle: Long, bounds: IntArray, shadingChannels: IntArray, shadingGains: FloatArray,
        gridColumns: Int, gridRows: Int, colorMatrix: FloatArray, stageMs: DoubleArray,
    ): Long
}
