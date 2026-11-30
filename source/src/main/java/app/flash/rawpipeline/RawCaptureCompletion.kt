package app.flash.rawpipeline

import android.util.Log
import java.util.concurrent.Executor
import java.util.concurrent.RejectedExecutionException

internal class RawCaptureCompletion<T>(
    private val tag: String,
    val executor: Executor,
    private val callback: (Result<T>) -> Unit,
) {
    fun failure(error: Exception) {
        try {
            executor.execute { notify(Result.failure(error)) }
        } catch (rejected: RejectedExecutionException) {
            error.addSuppressed(rejected)
            notify(Result.failure(error))
        }
    }

    fun notify(result: Result<T>) {
        try {
            callback(result)
        } catch (error: RuntimeException) {
            Log.e(tag, "RAW capture completion callback failed", error)
        }
    }
}
