package app.flash.rawpipeline

import java.io.Closeable
import java.nio.ByteOrder
import java.nio.FloatBuffer

data class BurstMergeOptions(
    val maxThreads: Int = 4,
    val recoverHighlights: Boolean = true,
) {
    init {
        require(maxThreads in 1..4) { "BurstMerge requires a CPU thread limit from 1 to 4." }
    }
}

/** Shifts use CFA cells, each spanning 2×2 sensor pixels. */
data class BurstAlignmentReport(
    val globalX: Int,
    val globalY: Int,
    val tileColumns: Int,
    val tileRows: Int,
    val tileX: IntRange,
    val tileY: IntRange,
    val confidence: Double,
)

data class BurstMergeTimings(
    val unpackMs: Double,
    val highlightsMs: Double,
    val alignmentMs: Double,
    val warpMs: Double,
    val noiseMs: Double,
    val spatialMs: Double,
    val bayerMs: Double,
)

data class BurstMergeReport(
    val referenceIndex: Int,
    val alignment: BurstAlignmentReport,
    /** RAW sites at or above sensor white, reported in caller input order. */
    val saturatedPhotosites: List<Int>,
    val clippedComparisonCells: Int,
    val outsideComparisonCells: Int,
    val contributingComparisonCells: Int,
    /** Noise estimates are expressed in internal reference sensor code units. */
    val imageNoiseEstimate: Double,
    val sensorNoiseEstimate: Double,
    val spatialNoiseFloor: Double,
    val minSample: Float,
    val maxSample: Float,
    val timings: BurstMergeTimings,
)

data class BurstRgbReport(
    val merge: BurstMergeReport,
    val lensShadingAndRcdMs: Double,
    val chromaAndColorMs: Double,
)

/**
 * Owned, tightly packed Float32 Bayer in sensor orientation, before lens shading, white balance
 * or demosaicing. Zero is black, 1 is the shortest exposure's nominal white. Samples may be
 * negative or above 1. This result can outlive the input Images. Call [close] after use.
 */
class FloatBayerRaw internal constructor(
    val geometry: RawSensorGeometry,
    val referenceExposureTimeNs: Long,
    val iso: Int,
    val report: BurstMergeReport,
    private var handle: Long,
) : Closeable {
    val width: Int get() = geometry.imageRegion.width
    val height: Int get() = geometry.imageRegion.height

    /** CFA at the top left of this output, including any offset of the active crop. */
    val bayerPattern: BayerPattern = BayerPattern.entries.first { pattern ->
        (0..3).all { pattern.colorAt(it) == geometry.bayerPattern.colorAt(geometry.sensorSite(it)) }
    }

    @Synchronized
    fun copyRowsTo(destination: FloatBuffer, firstRow: Int = 0, rowCount: Int = height - firstRow) {
        check(handle != 0L) { "The Bayer result is closed." }
        require(firstRow in 0..height && rowCount in 0..(height - firstRow)) { "Invalid Bayer row interval." }
        val firstSample = firstRow * width
        val count = rowCount * width
        require(!destination.isReadOnly && destination.remaining() >= count) {
            "Provide a writable destination with room for $count float samples."
        }
        val pixels = NativePipeline.viewBayer(handle).order(ByteOrder.nativeOrder()).asFloatBuffer()
        pixels.position(firstSample)
        pixels.limit(firstSample + count)
        destination.put(pixels)
    }

    @Synchronized
    override fun close() {
        if (handle == 0L) return
        NativePipeline.releaseBayer(handle)
        handle = 0L
    }
}
