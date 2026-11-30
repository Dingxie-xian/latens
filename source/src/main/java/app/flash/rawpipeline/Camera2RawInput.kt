package app.flash.rawpipeline

import android.graphics.ImageFormat
import android.graphics.Rect
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureResult
import android.media.Image
import android.os.Build
import android.util.Size
import java.nio.ByteBuffer

/** Bayer arrangement at the top left of the full sensor pixel array. */
enum class BayerPattern(private val tile: IntArray) {
    RGGB(intArrayOf(0, 1, 1, 2)),
    GRBG(intArrayOf(1, 0, 2, 1)),
    GBRG(intArrayOf(1, 2, 0, 1)),
    BGGR(intArrayOf(2, 1, 1, 0));

    internal fun colorAt(site: Int): Int = tile[site]
}

/** Rectangle in full sensor coordinates. Right and bottom are exclusive. */
data class SensorRegion(val left: Int, val top: Int, val right: Int, val bottom: Int) {
    val width: Int get() = right - left
    val height: Int get() = bottom - top
}

data class RawSensorGeometry(
    val pixelArraySize: Size,
    val preCorrectionActiveArray: SensorRegion,
    val imageRegion: SensorRegion,
    val sensorOrientationDegrees: Int,
    val bayerPattern: BayerPattern,
) {
    internal fun sensorSite(cropSite: Int): Int {
        val x = imageRegion.left + (cropSite and 1)
        val y = imageRegion.top + (cropSite shr 1)
        return ((y and 1) shl 1) or (x and 1)
    }

    internal fun nativeBounds() = intArrayOf(
        imageRegion.width, imageRegion.height,
        imageRegion.left - preCorrectionActiveArray.left,
        imageRegion.top - preCorrectionActiveArray.top,
        preCorrectionActiveArray.width, preCorrectionActiveArray.height,
    )
}

enum class LensShadingStatus { APPLIED, DISABLED, MAP_UNAVAILABLE, DEFERRED_TO_REFERENCE }

// The JNI array keeps this object and its Image reachable. The caller keeps the Image open.
internal class Camera2RawInput private constructor(
    @JvmField val imageOwner: Image,
    @JvmField val plane: ByteBuffer,
    @JvmField val rowStride: Int,
    @JvmField val pixelStride: Int,
    @JvmField val blackLevels: FloatArray,
    @JvmField val whiteLevel: Int,
    @JvmField val shadingGains: FloatArray,
    @JvmField val shadingColumns: Int,
    @JvmField val shadingRows: Int,
    @JvmField val exposureSeconds: Double,
    @JvmField val iso: Int,
    @JvmField val aperture: Float,
    @JvmField val noiseProfile: DoubleArray?,
    @JvmField val highlightColorGains: FloatArray,
    val geometry: RawSensorGeometry,
    @JvmField val exposureTimeNs: Long,
    val timestampNs: Long,
    val hasDynamicBlackLevel: Boolean,
    val hasDynamicWhiteLevel: Boolean,
    val shadingStatus: LensShadingStatus,
) {
    companion object {
        fun from(
            frame: RawSensorFrame,
            characteristics: CameraCharacteristics,
            correctShading: Boolean,
            includeBurstMetadata: Boolean = false,
        ): Camera2RawInput {
            val image = frame.image
            val result = frame.result
            require(image.format == ImageFormat.RAW_SENSOR) { "Expected Camera2 RAW_SENSOR (unpacked RAW16)." }
            val timestamp = requireNotNull(result.get(CaptureResult.SENSOR_TIMESTAMP)) {
                "CaptureResult is missing SENSOR_TIMESTAMP."
            }
            require(image.timestamp == timestamp) { "RAW image and CaptureResult timestamps do not match." }

            val (geometry, crop) = geometry(image, result, characteristics)
            val source = image.planes.single()
            val plane = slicePlane(source, crop, image.width)

            val dynamicWhite = result.get(CaptureResult.SENSOR_DYNAMIC_WHITE_LEVEL)
            val white = dynamicWhite ?: requireNotNull(characteristics.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)) {
                "Camera2 did not report a sensor white level."
            }
            require(white in 1..65535) { "Invalid RAW16 white level: $white." }
            val dynamicBlack = result.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL)
            val sensorBlack = dynamicBlack ?: requireNotNull(
                characteristics.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)
            ) { "Camera2 did not report a sensor black level." }.let { pattern ->
                FloatArray(4) { i -> pattern.getOffsetForIndex(i and 1, i shr 1).toFloat() }
            }
            require(sensorBlack.size == 4 && sensorBlack.all { it.isFinite() && it >= 0f && it < white }) {
                "Camera2 returned invalid Bayer black levels for white level $white."
            }
            val black = FloatArray(4) { sensorBlack[geometry.sensorSite(it)] }
            val shading = if (correctShading) result.get(CaptureResult.STATISTICS_LENS_SHADING_CORRECTION_MAP)
            else null
            val gains = shading?.let { map ->
                FloatArray(map.gainFactorCount).also { map.copyGainFactors(it, 0) }
            } ?: FloatArray(0)
            require(gains.all { it.isFinite() && it >= 1f }) { "Camera2 returned invalid lens shading gains." }
            val shadingStatus = when {
                !correctShading -> LensShadingStatus.DISABLED
                shading == null -> LensShadingStatus.MAP_UNAVAILABLE
                else -> LensShadingStatus.APPLIED
            }
            val time = requireNotNull(result.get(CaptureResult.SENSOR_EXPOSURE_TIME)) {
                "CaptureResult is missing SENSOR_EXPOSURE_TIME."
            }
            val iso = requireNotNull(result.get(CaptureResult.SENSOR_SENSITIVITY)) {
                "CaptureResult is missing SENSOR_SENSITIVITY."
            }
            require(time > 0 && iso > 0) { "Expected a positive capture exposure time and ISO." }
            val aperture = result.get(CaptureResult.LENS_APERTURE)
                ?: characteristics.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES)?.singleOrNull()
                ?: 1f
            require(aperture.isFinite() && aperture > 0f) { "Invalid lens aperture: $aperture." }

            val noise = if (includeBurstMetadata) {
                result.get(CaptureResult.SENSOR_NOISE_PROFILE)?.takeIf { profile ->
                    profile.size == 4 && profile.all { pair ->
                        pair.first.isFinite() && pair.first >= 0.0 && pair.second.isFinite() && pair.second >= 0.0
                    }
                }?.let { profile ->
                    DoubleArray(8) { i ->
                        val pair = profile[geometry.sensorSite(i / 2)]
                        if ((i and 1) == 0) pair.first else pair.second
                    }
                }
            } else null
            val highlightGains = if (includeBurstMetadata) {
                result.get(CaptureResult.COLOR_CORRECTION_GAINS)?.let {
                    floatArrayOf(it.red, (it.greenEven + it.greenOdd) * 0.5f, it.blue)
                }?.takeIf { it.all { gain -> gain.isFinite() && gain > 0f } }
            } else null

            return Camera2RawInput(
                image, plane, source.rowStride, source.pixelStride, black, white,
                gains, shading?.columnCount ?: 0, shading?.rowCount ?: 0,
                time * 1e-9, iso, aperture, noise, highlightGains ?: floatArrayOf(1f, 1f, 1f),
                geometry, time, timestamp,
                dynamicBlack != null, dynamicWhite != null, shadingStatus,
            )
        }

        private fun geometry(
            image: Image,
            result: CaptureResult,
            characteristics: CameraCharacteristics,
        ): Pair<RawSensorGeometry, Rect> {
            if (Build.VERSION.SDK_INT >= 31) {
                require(result.get(CaptureResult.SENSOR_PIXEL_MODE) != CaptureResult.SENSOR_PIXEL_MODE_MAXIMUM_RESOLUTION) {
                    "The RAW pipeline requires the default Bayer pixel mode."
                }
            }
            if (Build.VERSION.SDK_INT >= 34) {
                require(result.get(CaptureResult.SCALER_RAW_CROP_REGION) == null) {
                    "Use a regular RAW_SENSOR output surface rather than the CROPPED_RAW stream use case."
                }
            }
            val cfaCode = characteristics.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
            val bayer = when (cfaCode) {
                CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_RGGB -> BayerPattern.RGGB
                CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GRBG -> BayerPattern.GRBG
                CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GBRG -> BayerPattern.GBRG
                CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_BGGR -> BayerPattern.BGGR
                else -> throw IllegalArgumentException("Unsupported Camera2 CFA: $cfaCode.")
            }
            val active = requireNotNull(
                characteristics.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE)
            ) { "Camera2 is missing the pre-correction active pixel array." }
            val full = requireNotNull(characteristics.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)) {
                "Camera2 is missing the full pixel array size."
            }
            require(!active.isEmpty && Rect(0, 0, full.width, full.height).contains(active)) {
                "Camera2 reported invalid sensor bounds."
            }
            val width = image.width
            val height = image.height
            val inBuffer = Rect(image.cropRect)
            require(!inBuffer.isEmpty && Rect(0, 0, width, height).contains(inBuffer)) {
                "Camera2 reported a crop outside of the RAW plane."
            }
            val fullArray = width == full.width && height == full.height
            val activeOnly = width == active.width() && height == active.height()
            require(fullArray || activeOnly) {
                "RAW_SENSOR size ${width}×${height} has no known offset in the sensor array."
            }
            val offsetX = if (fullArray) 0 else active.left
            val offsetY = if (fullArray) 0 else active.top
            val sensorRegion = Rect(inBuffer).apply { offset(offsetX, offsetY) }
            require(sensorRegion.intersect(active) && sensorRegion.width() >= 2 && sensorRegion.height() >= 2) {
                "The RAW buffer does not contain a Bayer image in the active array."
            }
            val crop = Rect(sensorRegion).apply { offset(-offsetX, -offsetY) }
            val orientation = characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
            return RawSensorGeometry(full, active.toRegion(), sensorRegion.toRegion(), orientation, bayer) to crop
        }

        private fun slicePlane(plane: Image.Plane, crop: Rect, rawWidth: Int): ByteBuffer {
            val row = plane.rowStride
            val pixel = plane.pixelStride
            val buffer = plane.buffer.duplicate()
            require(buffer.isDirect && pixel >= 2 && row >= (rawWidth - 1L) * pixel + 2L) {
                "Invalid Camera2 RAW16 plane strides."
            }
            val start = buffer.position() + crop.top.toLong() * row + crop.left.toLong() * pixel
            val end = start + (crop.height() - 1L) * row + (crop.width() - 1L) * pixel + 2L
            require(start >= 0 && end <= buffer.limit()) { "Truncated Camera2 RAW16 plane." }
            buffer.position(start.toInt())
            buffer.limit(end.toInt())
            return buffer.slice()
        }

        private fun Rect.toRegion() = SensorRegion(left, top, right, bottom)
    }
}
