package app.flash.rawpipeline

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.app.Instrumentation
import android.content.pm.PackageManager
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.media.ImageReader
import android.os.Bundle
import android.os.Debug
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.os.Trace
import android.util.Log
import android.util.Size
import android.view.Surface
import java.io.File
import java.nio.FloatBuffer
import java.util.concurrent.CompletableFuture
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class BurstSmokeActivity : Activity() {
    override fun onResume() {
        super.onResume()
        foreground.complete(this)
    }

    companion object {
        internal val foreground = CompletableFuture<BurstSmokeActivity>()
    }
}

class BurstMergeInstrumentation : Instrumentation() {
    private var parameters = Bundle()

    override fun onCreate(arguments: Bundle?) {
        super.onCreate(arguments)
        parameters = arguments ?: Bundle()
        start()
    }

    override fun onStart() {
        val result = Bundle()
        val code = try {
            runCameraTest()
            result.putString("stream", "\nRAW Camera2, JNI and RCD passed.\n")
            Activity.RESULT_OK
        } catch (failure: Throwable) {
            Log.e(TAG, "BurstMerge camera test failed", failure)
            result.putString("stream", "\n${Log.getStackTraceString(failure)}\n")
            Activity.RESULT_CANCELED
        }
        finish(code, result)
    }

    private fun runCameraTest() {
        val context = targetContext
        val repetitions = parameters.getString("runs")?.toInt()?.coerceIn(1, 20) ?: 2
        val threads = parameters.getString("threads")?.toInt() ?: 4
        val mode = parameters.getString("mode") ?: "both"
        val checkBayer = parameters.getString("checkBayer", "true") == "true"
        require(mode in listOf("burst", "calib", "both", "fil"))
        Log.i(TAG, "Waiting for BurstSmokeActivity to be launched from adb")
        val activity = BurstSmokeActivity.foreground.get(20, TimeUnit.SECONDS)
        check(context.checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            "Grant CAMERA to the test package before running the instrumentation."
        }
        val manager = context.getSystemService(CameraManager::class.java)
        val cameraId = parameters.getString("cameraId", "0")
        val characteristics = manager.getCameraCharacteristics(cameraId)
        val streams = checkNotNull(characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP))
        val rawSize = streams.getOutputSizes(ImageFormat.RAW_SENSOR).maxBy { it.width.toLong() * it.height }
        val previewSizes = streams.getOutputSizes(ImageFormat.YUV_420_888)
        val previewSize = previewSizes.firstOrNull { it == Size(640, 480) } ?: previewSizes.minBy { it.width * it.height }
        val thread = HandlerThread("BurstSmokeCamera").apply { start() }
        val handler = Handler(thread.looper)
        val worker = Executors.newSingleThreadExecutor()
        var retainedBayer: FloatBayerRaw? = null
        try {
            CameraUse(manager, cameraId, handler).use { camera ->
                ImageReader.newInstance(previewSize.width, previewSize.height, ImageFormat.YUV_420_888, 3).use { preview ->
                    preview.setOnImageAvailableListener({ it.acquireLatestImage()?.close() }, handler)
                    if (mode == "fil") {
                        RawSingleCapture(characteristics, rawSize).use { raw ->
                            createSession(camera.device, handler, preview.surface, raw.surface).use { session ->
                                val meter = meter(camera.device, session, preview.surface, handler)
                                runSingleTest(raw, session, meter, worker, repetitions)
                            }
                        }
                        return
                    }
                    RawBurstCapture(characteristics, rawSize).use { raw ->
                        createSession(camera.device, handler, preview.surface, raw.surface).use { session ->
                            val meter = meter(camera.device, session, preview.surface, handler)
                            val finished = CompletableFuture<Unit>()
                            val started = SystemClock.elapsedRealtimeNanos()
                            raw.capture(session, meter, worker) { capture ->
                                try {
                                    val bracket = capture.getOrThrow()
                                    val captureMs = (SystemClock.elapsedRealtimeNanos() - started) / 1e6
                                    Log.i(TAG, "Camera2 size=$rawSize capture_ms=$captureMs meta=${bracket.frames.map {
                                        listOf(it.result.get(CaptureResult.SENSOR_EXPOSURE_TIME), it.result.get(CaptureResult.SENSOR_SENSITIVITY),
                                            it.image.planes[0].rowStride, it.image.planes[0].pixelStride)
                                    }}")
                                    if (checkBayer) {
                                        retainedBayer = RawPipeline.mergeBayer(bracket, BurstMergeOptions(threads))
                                        val reversed = listOf(bracket.frames[1], bracket.frames[0]).map { RawSensorFrame(it.image, it.result) }
                                        RawPipeline.mergeBayer(reversed[0], reversed[1], characteristics, BurstMergeOptions(threads)).use {
                                            check(it.report.referenceIndex == 0 && it.referenceExposureTimeNs == retainedBayer?.referenceExposureTimeNs)
                                            check(it.report.minSample == retainedBayer?.report?.minSample)
                                            check(it.report.maxSample == retainedBayer?.report?.maxSample)
                                        }
                                    }
                                    for (run in 0 until repetitions) {
                                        val algorithms = when (mode) {
                                            "burst" -> listOf("burst")
                                            "calib" -> listOf("calib")
                                            else -> if (run % 2 == 0) listOf("burst", "calib") else listOf("calib", "burst")
                                        }
                                        for (algorithm in algorithms) measure(bracket, algorithm, run, threads)
                                    }
                                    finished.complete(Unit)
                                } catch (failure: Throwable) {
                                    finished.completeExceptionally(failure)
                                }
                            }
                            finished.get(90, TimeUnit.SECONDS)
                        }
                    }
                }
            }
            retainedBayer?.let { bayer ->
                val destination = FloatBuffer.allocate(bayer.width + 2)
                destination.position(2)
                bayer.copyRowsTo(destination, bayer.height / 2, 1)
                check(destination.position() == bayer.width + 2 && destination.array().all { it.isFinite() })
                check(bayer.report.referenceIndex == 1 && bayer.report.alignment.tileColumns > 1)
                check(bayer.report.minSample <= bayer.report.maxSample)
                Log.i(TAG, "Owned Bayer read after capture: CFA=${bayer.bayerPattern} ${bayer.report}")
                bayer.close()
                bayer.close()
                check(runCatching { bayer.copyRowsTo(destination, 0, 1) }.exceptionOrNull() is IllegalStateException)
            }
        } finally {
            retainedBayer?.close()
            worker.shutdown()
            thread.quitSafely()
            runOnMainSync { activity.finish() }
        }
    }

    private fun runSingleTest(
        raw: RawSingleCapture, session: CameraCaptureSession, meter: TotalCaptureResult,
        worker: java.util.concurrent.Executor, repetitions: Int,
    ) {
        val backend = RawDevelopmentBackend.valueOf(parameters.getString("backend", "AUTO"))
        val shading = parameters.getString("shading", "true") == "true"
        val options = SingleRawOptions(lensShadingCorrection = shading, developmentBackend = backend)
        for (run in 0 until repetitions) {
            val finished = CompletableFuture<Unit>()
            val traceName = "Flash test capture and verification"
            Trace.beginAsyncSection(traceName, run)
            val started = SystemClock.elapsedRealtimeNanos()
            raw.capture(session, meter, worker) { result ->
                try {
                    val captured = result.getOrThrow()
                    val processingStarted = SystemClock.elapsedRealtimeNanos()
                    RawPipeline.process(captured, options).use { rgb ->
                        val done = SystemClock.elapsedRealtimeNanos()
                        val report = checkNotNull(rgb.singleRaw)
                        val meta = rgb.frames.single()
                        check(meta.timestampNs == captured.frame.image.timestamp && report.highlightReconstructionEnabled)
                        val row = FloatBuffer.allocate(rgb.width * 3)
                        rgb.copyRowsTo(row, rgb.height / 2, 1)
                        check(row.array().all(Float::isFinite) && row.array().any { it != 0f })
                        fun ms(nanos: Long) = nanos / 1e6
                        Log.i(TAG, "FIL run=$run requested=$backend backend=${rgb.developmentBackend} " +
                            "size=${rgb.width}x${rgb.height} capture_ms=${ms(captured.rawReadyNs - started)} " +
                            "worker_ms=${ms(processingStarted - captured.rawReadyNs)} " +
                            "process_ms=${ms(done - processingStarted)} total_ms=${ms(done - started)} " +
                            "iso=${meta.iso} exposure_ms=${ms(meta.exposureTimeNs)} " +
                            "saturated=${meta.saturatedPhotosites} shading=${meta.lensShading} timings=${report.timings}")
                    }
                    finished.complete(Unit)
                } catch (failure: Throwable) {
                    finished.completeExceptionally(failure)
                } finally { Trace.endAsyncSection(traceName, run) }
            }
            finished.get(15, TimeUnit.SECONDS)
            if (run + 1 < repetitions) Thread.sleep(250)
        }
    }

    private fun measure(bracket: CapturedRawBracket, algorithm: String, run: Int, threads: Int) {
        val color = CameraColorTransform("Test camera RGB", floatArrayOf(1f, 1f, 1f),
            floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f))
        Trace.beginSection("RawPipeline.$algorithm")
        val t0 = SystemClock.elapsedRealtimeNanos()
        try {
            val image = if (algorithm == "burst") RawPipeline.processBurstMerge(bracket, BurstMergeOptions(threads), colorTransform = color)
                        else RawPipeline.process(bracket, RawPipelineOptions(colorTransform = color))
            image.use {
                val elapsed = (SystemClock.elapsedRealtimeNanos() - t0) / 1e6
                val row = FloatBuffer.allocate(it.width * 3)
                it.copyRowsTo(row, it.height / 2, 1)
                check(row.array().all(Float::isFinite) && row.array().any { v -> v != 0f })
                if (algorithm == "burst") check(it.burstMerge?.lensShadingAndRcdMs?.let { ms -> ms > 0 } == true &&
                    it.frames[1].hdrUse == HdrFrameUse.REFERENCE)
                else check(it.burstMerge == null && it.frames[0].hdrUse == HdrFrameUse.REFERENCE)
                val peak = File("/proc/self/status").useLines { lines -> lines.first { line -> line.startsWith("VmHWM:") }.trim() }
                Log.i(TAG, "algorithm=$algorithm run=$run ms=$elapsed $peak live_heap_bytes=${Debug.getNativeHeapAllocatedSize()} " +
                    "frames=${it.frames} details=${it.burstMerge}")
            }
        } finally {
            Trace.endSection()
        }
    }

    private class CameraUse(manager: CameraManager, id: String, handler: Handler) : AutoCloseable {
        val device: CameraDevice

        init {
            val opened = CompletableFuture<CameraDevice>()
            @SuppressLint("MissingPermission")
            manager.openCamera(id, object : CameraDevice.StateCallback() {
                override fun onOpened(device: CameraDevice) { if (!opened.complete(device)) device.close() }
                override fun onDisconnected(device: CameraDevice) { device.close(); opened.completeExceptionally(IllegalStateException("Camera disconnected")) }
                override fun onError(device: CameraDevice, error: Int) { device.close(); opened.completeExceptionally(IllegalStateException("Camera error $error")) }
            }, handler)
            try {
                device = opened.get(12, TimeUnit.SECONDS)
            } catch (failure: Throwable) {
                opened.cancel(false)
                throw failure
            }
        }

        override fun close() = device.close()
    }

    @Suppress("DEPRECATION")
    private fun createSession(camera: CameraDevice, handler: Handler, preview: Surface, raw: Surface): CameraCaptureSession {
        val configured = CompletableFuture<CameraCaptureSession>()
        camera.createCaptureSession(listOf(preview, raw), object : CameraCaptureSession.StateCallback() {
            override fun onConfigured(session: CameraCaptureSession) { if (!configured.complete(session)) session.close() }
            override fun onConfigureFailed(session: CameraCaptureSession) { session.close(); configured.completeExceptionally(IllegalStateException("RAW session configure failed")) }
        }, handler)
        try {
            return configured.get(12, TimeUnit.SECONDS)
        } catch (failure: Throwable) {
            configured.cancel(false)
            throw failure
        }
    }

    private fun meter(camera: CameraDevice, session: CameraCaptureSession, surface: Surface, handler: Handler): TotalCaptureResult {
        val settled = CompletableFuture<TotalCaptureResult>()
        var frames = 0
        val request = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply { addTarget(surface) }.build()
        session.setRepeatingRequest(request, object : CameraCaptureSession.CaptureCallback() {
            override fun onCaptureCompleted(session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
                if (++frames >= 12 && result.get(CaptureResult.SENSOR_EXPOSURE_TIME) != null) settled.complete(result)
            }
        }, handler)
        return settled.get(12, TimeUnit.SECONDS)
    }

    private companion object {
        const val TAG = "BurstMergeSmoke"
    }
}
