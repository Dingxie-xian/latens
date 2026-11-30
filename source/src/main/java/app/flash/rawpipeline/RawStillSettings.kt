package app.flash.rawpipeline

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult

/** Request settings shared by single-frame and bracketed Bayer capture. */
internal class RawStillSettings(private val characteristics: CameraCharacteristics) {
    private val requestKeys = characteristics.availableCaptureRequestKeys.orEmpty().toSet()

    fun CaptureRequest.Builder.applyRawStillSettings(reference: TotalCaptureResult) {
        applyOpticalSettings(reference)
        applyWhiteBalanceSettings(reference)
        requestRawMetadata()
    }

    private fun CaptureRequest.Builder.applyOpticalSettings(reference: TotalCaptureResult) {
        val focus = reference.get(CaptureResult.LENS_FOCUS_DISTANCE)
        val minimumFocus = characteristics.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE)
        if (characteristics.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)
                ?.contains(CaptureRequest.CONTROL_AF_MODE_OFF) == true
        ) {
            setIfAvailable(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
            if (focus != null && minimumFocus != null && minimumFocus > 0f && focus in 0f..minimumFocus) {
                setIfAvailable(CaptureRequest.LENS_FOCUS_DISTANCE, focus)
            }
        }
        setIfAvailable(CaptureRequest.LENS_FOCAL_LENGTH, reference.get(CaptureResult.LENS_FOCAL_LENGTH))
        setIfAvailable(CaptureRequest.LENS_APERTURE, reference.get(CaptureResult.LENS_APERTURE))
        setIfAvailable(CaptureRequest.LENS_FILTER_DENSITY, reference.get(CaptureResult.LENS_FILTER_DENSITY))
        setIfAvailable(
            CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE,
            reference.get(CaptureResult.LENS_OPTICAL_STABILIZATION_MODE),
        )
    }

    private fun CaptureRequest.Builder.applyWhiteBalanceSettings(reference: TotalCaptureResult) {
        val mode = reference.get(CaptureResult.CONTROL_AWB_MODE) ?: CaptureRequest.CONTROL_AWB_MODE_AUTO
        val gains = reference.get(CaptureResult.COLOR_CORRECTION_GAINS)
        val transform = reference.get(CaptureResult.COLOR_CORRECTION_TRANSFORM)
        val manualRequestKeys = listOf(
            CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.COLOR_CORRECTION_MODE,
            CaptureRequest.COLOR_CORRECTION_GAINS, CaptureRequest.COLOR_CORRECTION_TRANSFORM,
        )
        if (mode == CaptureRequest.CONTROL_AWB_MODE_OFF && gains != null && transform != null &&
            requestKeys.containsAll(manualRequestKeys)
        ) {
            set(CaptureRequest.CONTROL_AWB_MODE, mode)
            set(CaptureRequest.COLOR_CORRECTION_MODE, CaptureRequest.COLOR_CORRECTION_MODE_TRANSFORM_MATRIX)
            set(CaptureRequest.COLOR_CORRECTION_GAINS, gains)
            set(CaptureRequest.COLOR_CORRECTION_TRANSFORM, transform)
        } else {
            val automaticMode = if (mode == CaptureRequest.CONTROL_AWB_MODE_OFF) {
                CaptureRequest.CONTROL_AWB_MODE_AUTO
            } else {
                mode
            }
            setIfAvailable(CaptureRequest.CONTROL_AWB_MODE, automaticMode)
            if (characteristics.get(CameraCharacteristics.CONTROL_AWB_LOCK_AVAILABLE) == true) {
                setIfAvailable(CaptureRequest.CONTROL_AWB_LOCK, true)
            }
        }
    }

    private fun CaptureRequest.Builder.requestRawMetadata() {
        val shadingOn = CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE_ON
        if (characteristics.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_LENS_SHADING_MAP_MODES)
                ?.contains(shadingOn) != false
        ) {
            setIfAvailable(CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE, shadingOn)
        }
        val distortionOff = CaptureRequest.DISTORTION_CORRECTION_MODE_OFF
        if (characteristics.get(CameraCharacteristics.DISTORTION_CORRECTION_AVAILABLE_MODES)
                ?.contains(distortionOff) == true
        ) {
            setIfAvailable(CaptureRequest.DISTORTION_CORRECTION_MODE, distortionOff)
        }
    }

    fun <T> CaptureRequest.Builder.setIfAvailable(key: CaptureRequest.Key<T>, value: T?) {
        if (value != null && key in requestKeys) set(key, value)
    }
}
