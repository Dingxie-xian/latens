package app.flash.rawpipeline

import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CaptureFailure
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.media.Image
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Size
import android.view.Surface
import java.io.Closeable
import java.util.TreeMap
import java.util.concurrent.CancellationException
import java.util.concurrent.Executor
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.TimeoutException
import java.util.concurrent.atomic.AtomicBoolean

/** A matched RAW image and metadata, borrowed until the capture callback returns. */
class CapturedRawSingle internal constructor(
    val frame: RawSensorFrame,
    val characteristics: CameraCharacteristics,
    /** Entry to [RawSingleCapture.capture], on the elapsed realtime clock. */
    val shutterStartNs: Long,
    /** Arrival of both the image and its matching result, on the same clock. */
    val rawReadyNs: Long,
)

/**
 * One normally exposed Bayer snapshot. Configure [surface] as an exclusive RAW_SENSOR output
 * using sensor timestamps. Use the same camera for the characteristics, session and metering
 * result, and close the host session before closing this reader.
 * A capture keeps its slot until the completion callback returns and the reader releases its image.
 */
class RawSingleCapture(
    private val characteristics: CameraCharacteristics,
    rawSize: Size,
) : Closeable {
    private val stillSettings = RawStillSettings(characteristics)
    private val streamMap = requireNotNull(
        characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP),
    ) { "Camera2 stream configuration is missing" }
    private val capabilities = characteristics.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
    private val manualSensor =
        capabilities?.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR) == true

    init {
        require(capabilities?.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_RAW) == true) {
            "Camera2 RAW support is required"
        }
        val cfa = characteristics.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
        require(cfa != null && cfa in CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_RGGB..
            CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_BGGR
        ) { "A Bayer RAW_SENSOR output is required" }
        require(streamMap.getOutputSizes(ImageFormat.RAW_SENSOR)?.contains(rawSize) == true) {
            "Camera2 does not offer a RAW_SENSOR output at $rawSize"
        }
    }

    private val streamMinDuration = streamMap.getOutputMinFrameDuration(ImageFormat.RAW_SENSOR, rawSize)
    private val streamStall = streamMap.getOutputStallDuration(ImageFormat.RAW_SENSOR, rawSize)
    private val reader = ImageReader.newInstance(rawSize.width, rawSize.height, ImageFormat.RAW_SENSOR, 3)
    val surface: Surface = reader.surface
    private val thread = HandlerThread(TAG).apply { start() }
    private val handler = Handler(thread.looper)
    private val closed = AtomicBoolean()

    // Only the acquisition handler changes this state. A delivery claim guards the worker's image.
    private var pending: Pending? = null
    private var delivery: Delivery? = null
    private var readerClosed = false

    init {
        reader.setOnImageAvailableListener(::receiveImages, handler)
    }

    /**
     * Submit one still request based on a settled preview result. Process or copy the image
     * inside [onComplete] on [callbackExecutor]. It is closed automatically when the callback
     * returns. If the executor rejects delivery, failure is reported on the acquisition thread.
     */
    fun capture(
        session: CameraCaptureSession,
        reference: TotalCaptureResult,
        callbackExecutor: Executor,
        onComplete: (Result<CapturedRawSingle>) -> Unit,
    ) {
        val shutterStartNs = SystemClock.elapsedRealtimeNanos()
        check(!closed.get()) { "RAW capture is closed" }
        val completion = RawCaptureCompletion(TAG, callbackExecutor, onComplete)
        check(handler.post { submit(session, reference, shutterStartNs, completion) }) { "RAW capture is closed" }
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) handler.post {
            pending?.let { fail(it, CancellationException("RAW capture was closed")) }
            val lease = delivery
            if (lease == null) {
                releaseReader()
            } else if (lease.claimed.compareAndSet(false, true)) {
                release(lease)
            }
        }
    }

    private fun submit(
        session: CameraCaptureSession,
        reference: TotalCaptureResult,
        shutterStartNs: Long,
        completion: RawCaptureCompletion<CapturedRawSingle>,
    ) {
        if (closed.get()) {
            completion.failure(CancellationException("RAW capture was closed"))
            return
        }
        if (pending != null || delivery != null) {
            completion.failure(IllegalStateException("A RAW capture is already in progress"))
            return
        }
        val exposure = reference.get(CaptureResult.SENSOR_EXPOSURE_TIME)?.takeIf { it > 0L }
        val iso = reference.get(CaptureResult.SENSOR_SENSITIVITY)?.takeIf { it > 0 }
        val duration = maxOf(streamMinDuration, exposure ?: 0L, reference.get(CaptureResult.SENSOR_FRAME_DURATION) ?: 0L)
        val physicalId = reference.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID)
        val shot = Pending(completion, physicalId, shutterStartNs)
        shot.timeout = Runnable { fail(shot, TimeoutException("No matched Camera2 RAW frame arrived")) }
        pending = shot
        try {
            val request = session.device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                addTarget(surface)
                set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO)
                with(stillSettings) {
                    if (manualSensor && exposure != null && iso != null) {
                        set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                        set(CaptureRequest.SENSOR_EXPOSURE_TIME, exposure)
                        set(CaptureRequest.SENSOR_SENSITIVITY, iso)
                        val maxDuration = characteristics.get(CameraCharacteristics.SENSOR_INFO_MAX_FRAME_DURATION)
                        setIfAvailable(CaptureRequest.SENSOR_FRAME_DURATION, maxDuration?.let { minOf(it, duration) } ?: duration)
                    } else {
                        set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                        setIfAvailable(
                            CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION,
                            reference.get(CaptureResult.CONTROL_AE_EXPOSURE_COMPENSATION),
                        )
                    }
                    setIfAvailable(CaptureRequest.CONTROL_ENABLE_ZSL, false)
                    setIfAvailable(CaptureRequest.FLASH_MODE, CaptureRequest.FLASH_MODE_OFF)
                    applyRawStillSettings(reference)
                }
            }.build()
            session.capture(request, captureCallback(shot), handler)
            handler.postDelayed(shot.timeout, 5_000L + duration / 1_000_000L + streamStall / 1_000_000L)
        } catch (error: Exception) {
            fail(shot, error)
        }
    }

    private fun captureCallback(shot: Pending) = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(
            session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult,
        ) {
            if (pending !== shot) return
            val timestamp = result.get(CaptureResult.SENSOR_TIMESTAMP)
            val physicalId = result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID)
            if (timestamp == null || timestamp <= 0L || shot.result != null) {
                fail(shot, IllegalStateException("Invalid or duplicate Camera2 RAW capture result"))
                return
            }
            if (shot.physicalId != null && physicalId != null && shot.physicalId != physicalId) {
                fail(shot, IllegalStateException("Camera2 changed physical cameras after metering"))
                return
            }
            shot.result = result
            shot.timestamp = timestamp
            val image = shot.images.remove(timestamp)
            if (image != null) finish(shot, image, result) else shot.discardImages()
        }

        override fun onCaptureFailed(
            session: CameraCaptureSession, request: CaptureRequest, failure: CaptureFailure,
        ) {
            fail(shot, IllegalStateException("Camera2 RAW capture failed (reason ${failure.reason})"))
        }

        override fun onCaptureBufferLost(
            session: CameraCaptureSession, request: CaptureRequest, target: Surface, frameNumber: Long,
        ) {
            if (target == surface) fail(shot, IllegalStateException("Camera2 lost RAW buffer for frame $frameNumber"))
        }

        override fun onCaptureSequenceAborted(session: CameraCaptureSession, sequenceId: Int) {
            fail(shot, IllegalStateException("Camera2 aborted RAW sequence $sequenceId"))
        }
    }

    private fun receiveImages(source: ImageReader) {
        if (readerClosed) return
        while (true) {
            val image = try {
                source.acquireNextImage()
            } catch (error: IllegalStateException) {
                pending?.let { fail(it, error) }
                return
            } ?: return
            val shot = pending
            val timestamp = image.timestamp
            val result = shot?.result
            when {
                shot == null || timestamp <= 0L -> image.close()
                result == null -> {
                    shot.images.put(timestamp, image)?.close()
                    // Keep one ImageReader slot available while waiting for the result.
                    if (shot.images.size > 2) shot.images.pollFirstEntry()?.value?.close()
                }
                timestamp == shot.timestamp -> finish(shot, image, result)
                else -> image.close()
            }
        }
    }

    private fun finish(shot: Pending, image: Image, result: TotalCaptureResult) {
        val readyNs = SystemClock.elapsedRealtimeNanos()
        clearPending(shot)
        val capture = CapturedRawSingle(
            RawSensorFrame(image, result), characteristics, shot.shutterStartNs, readyNs,
        )
        val lease = Delivery(capture)
        delivery = lease
        try {
            shot.completion.executor.execute {
                if (lease.claimed.compareAndSet(false, true)) {
                    try {
                        shot.completion.notify(if (closed.get()) {
                            Result.failure(CancellationException("RAW capture was closed"))
                        } else {
                            Result.success(lease.capture)
                        })
                    } finally {
                        handler.post { release(lease) }
                    }
                } else {
                    shot.completion.notify(Result.failure(CancellationException("RAW capture was closed")))
                }
            }
        } catch (error: RejectedExecutionException) {
            if (lease.claimed.compareAndSet(false, true)) {
                release(lease)
                shot.completion.notify(Result.failure(error))
            }
        }
    }

    private fun fail(shot: Pending, error: Exception) {
        if (pending !== shot) return
        clearPending(shot)
        shot.completion.failure(error)
    }

    private fun clearPending(shot: Pending) {
        pending = null
        handler.removeCallbacks(shot.timeout)
        shot.discardImages()
    }

    private fun release(lease: Delivery) {
        lease.capture.frame.image.close()
        delivery = null
        if (closed.get()) releaseReader()
    }

    private fun releaseReader() {
        if (readerClosed) return
        readerClosed = true
        reader.setOnImageAvailableListener(null, null)
        reader.close()
        thread.quitSafely()
    }

    private class Pending(
        val completion: RawCaptureCompletion<CapturedRawSingle>,
        val physicalId: String?,
        val shutterStartNs: Long,
    ) {
        val images = TreeMap<Long, Image>()
        var result: TotalCaptureResult? = null
        var timestamp = 0L
        lateinit var timeout: Runnable

        fun discardImages() {
            images.values.forEach(Image::close)
            images.clear()
        }
    }

    private class Delivery(val capture: CapturedRawSingle) {
        val claimed = AtomicBoolean()
    }

    private companion object {
        const val TAG = "RawSingleCapture"
    }
}
