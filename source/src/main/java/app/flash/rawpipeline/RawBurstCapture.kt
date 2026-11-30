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
import android.util.Size
import android.view.Surface
import java.io.Closeable
import java.util.Collections
import java.util.TreeMap
import java.util.concurrent.CancellationException
import java.util.concurrent.Executor
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.TimeoutException
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.log2
import kotlin.math.pow
import kotlin.math.roundToLong

/** A RAW_SENSOR image and its matching result. The image is borrowed for the capture callback. */
class CapturedRawFrame internal constructor(
    val image: Image,
    val result: TotalCaptureResult,
    val requestedOffsetEv: Double,
)

/** Frames in request order, with the zero EV frame designated as the merge reference. */
class CapturedRawBracket internal constructor(
    val characteristics: CameraCharacteristics,
    frames: List<CapturedRawFrame>,
) {
    val frames: List<CapturedRawFrame> = Collections.unmodifiableList(frames)
    val referenceIndex: Int = 0
}

/**
 * Adds RAW bracket capture to a host Camera2 session. Configure [surface] as an exclusive
 * logical/default RAW output using sensor timestamps. Use the characteristics and a settled
 * metering result from the same camera. Close the host session before releasing its outputs.
 *
 * One capture is in flight through the end of its callback. The callback must read its images
 * on the supplied worker executor before returning. The reader releases them automatically.
 */
class RawBurstCapture(
    private val characteristics: CameraCharacteristics,
    rawSize: Size,
) : Closeable {
    private val stillSettings = RawStillSettings(characteristics)
    private val streamMap = requireNotNull(
        characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP),
    ) { "Camera2 stream configuration is missing" }
    private val exposureRange = requireNotNull(
        characteristics.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE),
    ) { "Camera2 exposure time range is missing" }
    private val isoRange = requireNotNull(
        characteristics.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE),
    ) { "Camera2 sensitivity range is missing" }

    init {
        val capabilities = characteristics.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
        require(capabilities?.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_RAW) == true &&
            capabilities.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR)
        ) { "Camera2 RAW and manual sensor controls are required" }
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
    private val maxFrameDuration = characteristics.get(CameraCharacteristics.SENSOR_INFO_MAX_FRAME_DURATION)
    private val reader = ImageReader.newInstance(
        rawSize.width, rawSize.height, ImageFormat.RAW_SENSOR, BRACKET_OFFSETS_EV.size + 1,
    )
    val surface: Surface = reader.surface

    private val thread = HandlerThread("RawBurstCapture").apply { start() }
    private val handler = Handler(thread.looper)
    private val closed = AtomicBoolean(false)

    // Only the acquisition handler changes these. Delivery's claim protects the worker lease.
    private var pending: PendingBracket? = null
    private var delivery: Delivery? = null
    private var readerClosed = false

    init {
        reader.setOnImageAvailableListener(::receiveImages, handler)
    }

    /**
     * Captures the metered 0 EV reference followed by the −0.7 EV highlight exposure.
     * A common ISO is selected as close as possible to the metered ISO while keeping both exposures
     * within the sensor's limits. Camera2's actual exposures and ISO are exposed in each result.
     * If the executor rejects dispatch, its failure is reported on the acquisition thread.
     */
    fun capture(
        session: CameraCaptureSession,
        reference: TotalCaptureResult,
        callbackExecutor: Executor,
        onComplete: (Result<CapturedRawBracket>) -> Unit,
    ) {
        check(!closed.get()) { "RAW capture is closed" }
        val completion = RawCaptureCompletion(TAG, callbackExecutor, onComplete)
        check(handler.post { submit(session, reference, completion) }) { "RAW capture is closed" }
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
        completion: RawCaptureCompletion<CapturedRawBracket>,
    ) {
        if (closed.get()) {
            completion.failure(CancellationException("RAW capture was closed"))
            return
        }
        if (pending != null || delivery != null) {
            completion.failure(IllegalStateException("A RAW bracket is already in progress"))
            return
        }
        val plan = try {
            planBracket(reference)
        } catch (error: IllegalStateException) {
            completion.failure(error)
            return
        }
        val batch = PendingBracket(plan, reference, completion)
        batch.timeout = Runnable {
            fail(batch, TimeoutException("Received ${batch.paired} of ${plan.frames.size} paired RAW frames"))
        }
        pending = batch
        try {
            val requests = plan.frames.mapIndexed { index, frame ->
                session.device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                    addTarget(surface)
                    set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO)
                    set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                    set(CaptureRequest.SENSOR_EXPOSURE_TIME, frame.exposureNs)
                    set(CaptureRequest.SENSOR_SENSITIVITY, plan.iso)
                    with(stillSettings) {
                        setIfAvailable(CaptureRequest.SENSOR_FRAME_DURATION, frame.durationNs)
                        setIfAvailable(CaptureRequest.FLASH_MODE, CaptureRequest.FLASH_MODE_OFF)
                        setTag(index)
                        applyRawStillSettings(reference)
                    }
                }.build()
            }
            session.captureBurst(requests, captureCallback(batch), handler)
            handler.postDelayed(batch.timeout, plan.timeoutMs)
        } catch (error: Exception) {
            fail(batch, error)
        }
    }

    private fun planBracket(reference: TotalCaptureResult): BracketPlan {
        val meteredTime = reference.get(CaptureResult.SENSOR_EXPOSURE_TIME)
        val meteredIso = reference.get(CaptureResult.SENSOR_SENSITIVITY)
        check(meteredTime != null && meteredTime > 0 && meteredIso != null && meteredIso > 0) {
            "A preview result with metered exposure time and ISO is required"
        }
        val shorterScale = 2.0.pow(BRACKET_OFFSETS_EV[1])
        val meteredExposure = meteredTime.toDouble() * meteredIso
        val lowerIso = maxOf(
            isoRange.lower.toDouble(),
            ceil(meteredExposure / exposureRange.upper),
        )
        val upperIso = minOf(
            isoRange.upper.toDouble(),
            floor(meteredExposure * shorterScale / exposureRange.lower),
        )
        check(lowerIso <= upperIso) { "No common sensor ISO can cover all requested EV offsets" }
        val iso = meteredIso.coerceIn(lowerIso.toInt(), upperIso.toInt())
        val baseTime = meteredExposure / iso
        val normalDuration = maxOf(streamMinDuration, reference.get(CaptureResult.SENSOR_FRAME_DURATION) ?: 0L)
        val frames = BRACKET_OFFSETS_EV.map { offset ->
            val exposure = (baseTime * 2.0.pow(offset)).roundToLong().coerceIn(exposureRange.lower, exposureRange.upper)
            val requestedDuration = maxOf(exposure, normalDuration)
            val duration = maxFrameDuration?.let { minOf(it, requestedDuration) } ?: requestedDuration
            check(duration >= exposure) { "Exposure at $offset EV exceeds the maximum Camera2 frame duration" }
            BracketFramePlan(offset, exposure, duration)
        }
        check(frames[0].exposureNs > frames[1].exposureNs) { "Bracket exposures round to the same sensor time" }
        val captureMs = ceil(frames.sumOf { (it.durationNs.toDouble() + streamStall) / 1_000_000.0 }).toLong()
        return BracketPlan(iso, frames, 5_000L + captureMs)
    }

    private fun captureCallback(batch: PendingBracket) = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureStarted(
            session: CameraCaptureSession, request: CaptureRequest, timestamp: Long, frameNumber: Long,
        ) {
            if (pending === batch && request.tag == 0) batch.discardBefore(timestamp)
        }

        override fun onCaptureCompleted(
            session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult,
        ) {
            if (pending !== batch) return
            val index = request.tag as? Int
            val timestamp = result.get(CaptureResult.SENSOR_TIMESTAMP)
            if (index == null || index !in batch.frames.indices || timestamp == null || timestamp <= 0L ||
                batch.frames[index] != null || batch.results.containsKey(timestamp)
            ) {
                fail(batch, IllegalStateException("Invalid or duplicate Camera2 sensor result for RAW bracket"))
                return
            }
            if (index == 0) batch.discardBefore(timestamp)
            batch.results[timestamp] = IndexedResult(index, result)
            pair(batch, timestamp)
        }

        override fun onCaptureFailed(
            session: CameraCaptureSession, request: CaptureRequest, failure: CaptureFailure,
        ) {
            fail(batch, IllegalStateException("Camera2 failed RAW frame ${request.tag} (reason ${failure.reason})"))
        }

        override fun onCaptureBufferLost(
            session: CameraCaptureSession, request: CaptureRequest, target: Surface, frameNumber: Long,
        ) {
            if (target == surface) fail(batch, IllegalStateException("Camera2 lost RAW buffer for frame $frameNumber"))
        }

        override fun onCaptureSequenceAborted(session: CameraCaptureSession, sequenceId: Int) {
            fail(batch, IllegalStateException("Camera2 aborted RAW bracket sequence $sequenceId"))
        }

        override fun onCaptureSequenceCompleted(session: CameraCaptureSession, sequenceId: Int, frameNumber: Long) {
            if (pending !== batch) return
            batch.sequenceComplete = true
            finishIfComplete(batch)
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
            val batch = pending
            val timestamp = image.timestamp
            if (batch == null || timestamp <= 0L || timestamp < batch.firstTimestamp) {
                image.close()
                continue
            }
            val previous = batch.images.put(timestamp, image)
            if (previous != null) {
                previous.close()
                fail(batch, IllegalStateException("Duplicate RAW image sensor timestamp $timestamp"))
                continue
            }
            pair(batch, timestamp)
            // A timed-out sequence can still produce a buffer. Keep one spare reader slot and
            // evict the oldest unmatched image when more images arrive than this burst can own.
            if (pending === batch && batch.images.size + batch.paired > batch.frames.size) {
                batch.images.pollFirstEntry()?.value?.close()
            }
        }
    }

    private fun pair(batch: PendingBracket, timestamp: Long) {
        val indexed = batch.results[timestamp] ?: return
        val image = batch.images.remove(timestamp) ?: return
        batch.results.remove(timestamp)
        check(batch.frames[indexed.index] == null)
        batch.frames[indexed.index] = CapturedRawFrame(image, indexed.result, batch.plan.frames[indexed.index].offset)
        batch.paired++
        finishIfComplete(batch)
    }

    private fun finishIfComplete(batch: PendingBracket) {
        if (!batch.sequenceComplete || batch.paired != batch.frames.size) return
        val frames = batch.frames.requireNoNulls().toList()
        try {
            validateBracket(batch.reference, frames)
        } catch (error: IllegalStateException) {
            fail(batch, error)
            return
        }
        clearPending(batch)
        val lease = Delivery(CapturedRawBracket(characteristics, frames))
        delivery = lease
        try {
            batch.completion.executor.execute {
                if (lease.claimed.compareAndSet(false, true)) {
                    try {
                        if (closed.get()) {
                            batch.completion.notify(Result.failure(CancellationException("RAW capture was closed")))
                        } else {
                            batch.completion.notify(Result.success(lease.bracket))
                        }
                    } finally {
                        handler.post { release(lease) }
                    }
                } else {
                    batch.completion.notify(Result.failure(CancellationException("RAW capture was closed")))
                }
            }
        } catch (error: RejectedExecutionException) {
            if (lease.claimed.compareAndSet(false, true)) {
                release(lease)
                batch.completion.notify(Result.failure(error))
            }
        }
    }

    private fun validateBracket(reference: TotalCaptureResult, frames: List<CapturedRawFrame>) {
        val results = frames.map { it.result }
        val isoValues = results.map { it.get(CaptureResult.SENSOR_SENSITIVITY) }
        check(isoValues.first()?.let { it > 0 } == true && isoValues.distinct().size == 1) {
            "Camera2 did not report one common ISO for the RAW bracket: $isoValues"
        }
        val exposureTimes = results.map { result ->
            checkNotNull(result.get(CaptureResult.SENSOR_EXPOSURE_TIME)?.takeIf { it > 0L }) {
                "Camera2 did not report actual exposure time"
            }
        }
        val actualEv = log2(exposureTimes[1].toDouble() / exposureTimes[0])
        val expectedEv = BRACKET_OFFSETS_EV[1]
        check(abs(actualEv - expectedEv) <= RawPipeline.EV_TOLERANCE) {
            "Camera2 reported $actualEv EV for the RAW frame requested at $expectedEv EV"
        }
        val physicalCameras = (results + reference)
            .mapNotNull { it.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID) }
        check(physicalCameras.distinct().size <= 1) { "Camera2 changed physical cameras for the RAW bracket" }
        checkSingleOpticalSetting(results, CaptureResult.LENS_FOCAL_LENGTH)
        checkSingleOpticalSetting(results, CaptureResult.LENS_APERTURE)
        checkSingleOpticalSetting(results, CaptureResult.LENS_FILTER_DENSITY)
    }

    private fun checkSingleOpticalSetting(results: List<TotalCaptureResult>, key: CaptureResult.Key<Float>) {
        check(results.mapNotNull { it.get(key) }.distinct().size <= 1) {
            "Camera2 changed ${key.name} during the RAW bracket"
        }
    }

    private fun fail(batch: PendingBracket, error: Exception) {
        if (pending !== batch) return
        clearPending(batch)
        batch.frames.forEach { it?.image?.close() }
        batch.completion.failure(error)
    }

    private fun clearPending(batch: PendingBracket) {
        pending = null
        handler.removeCallbacks(batch.timeout)
        batch.images.values.forEach(Image::close)
        batch.images.clear()
        batch.results.clear()
    }

    private fun release(lease: Delivery) {
        lease.bracket.frames.forEach { it.image.close() }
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

    private data class BracketFramePlan(val offset: Double, val exposureNs: Long, val durationNs: Long)
    private data class BracketPlan(
        val iso: Int, val frames: List<BracketFramePlan>, val timeoutMs: Long,
    )
    private data class IndexedResult(val index: Int, val result: TotalCaptureResult)

    private class PendingBracket(
        val plan: BracketPlan, val reference: TotalCaptureResult, val completion: RawCaptureCompletion<CapturedRawBracket>,
    ) {
        val frames = arrayOfNulls<CapturedRawFrame>(plan.frames.size)
        val images = TreeMap<Long, Image>()
        val results = mutableMapOf<Long, IndexedResult>()
        var paired = 0
        var sequenceComplete = false
        var firstTimestamp = Long.MIN_VALUE
            private set
        lateinit var timeout: Runnable

        fun discardBefore(timestamp: Long) {
            firstTimestamp = timestamp
            while (images.isNotEmpty() && images.firstKey() < timestamp) {
                images.pollFirstEntry()?.value?.close()
            }
        }
    }

    private class Delivery(val bracket: CapturedRawBracket) {
        val claimed = AtomicBoolean(false)
    }

    private companion object {
        const val TAG = "RawBurstCapture"
        val BRACKET_OFFSETS_EV = listOf(0.0, RawPipeline.HIGHLIGHT_EV)
    }
}
