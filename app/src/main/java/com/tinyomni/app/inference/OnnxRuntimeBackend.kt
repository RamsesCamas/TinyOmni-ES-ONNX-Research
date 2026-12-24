package com.tinyomni.app.inference

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.ExifInterface
import android.util.Log
import com.tinyomni.app.data.ModelStorage
import com.tinyomni.app.domain.InferenceMode
import com.tinyomni.app.domain.InferenceRequest
import com.tinyomni.app.domain.InferenceResult
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.coroutines.coroutineContext
import kotlin.math.min

/**
 * Implementación real de [InferenceBackend] con [TinyOmniEngine] (ONNX Runtime, q4 por defecto).
 *
 * El motor se carga perezosamente en el primer `run()` porque abrir las 4 sesiones tarda varios
 * segundos y consume ~1 GB de RAM. Las inferencias se serializan con un [Mutex] (las sesiones de
 * ORT no se usan en paralelo aquí) y corren en [Dispatchers.Default].
 *
 * Las rutas de [InferenceRequest] apuntan a una foto en disco y, en Preguntar, a un WAV PCM de
 * 16 bits, mono, 16 kHz de como máximo 10 s. La captura con CameraX/AudioRecord llega en los
 * días 6–8; este backend ya permite probar el motor con archivos.
 */
class OnnxRuntimeBackend(
    private val storage: ModelStorage,
    private val variant: String = ModelStorage.DEFAULT_VARIANT,
    private val threads: Int = DEFAULT_THREADS,
) : InferenceBackend {

    override val name: String = "TinyOmni $variant (ONNX Runtime)"

    private val mutex = Mutex()

    @Volatile
    private var engine: TinyOmniEngine? = null

    override suspend fun run(
        request: InferenceRequest,
        onTextDelta: ((String) -> Unit)?,
    ): InferenceResult = withContext(Dispatchers.Default) {
        mutex.withLock {
            coroutineContext.ensureActive()
            val t0 = System.nanoTime()
            val eng = ensureEngine()
            val loadMs = (System.nanoTime() - t0) / 1_000_000.0

            val imageFile = File(
                request.imagePath ?: throw IllegalArgumentException("Falta la ruta de la foto"),
            )
            require(imageFile.isFile) { "No existe la foto: ${imageFile.absolutePath}" }
            val bitmap = decodeBitmap(imageFile)
                ?: throw IllegalArgumentException("No se pudo decodificar la foto: ${imageFile.absolutePath}")
            val imageU8 = try {
                ImagePreprocess.bitmapToNhwc(bitmap)
            } finally {
                bitmap.recycle()
            }

            val pcm: FloatArray? = when (request.mode) {
                InferenceMode.DESCRIBIR -> null
                InferenceMode.PREGUNTAR -> {
                    val audioFile = File(
                        request.audioPath ?: throw IllegalArgumentException("Falta la ruta del audio"),
                    )
                    require(audioFile.isFile) { "No existe el audio: ${audioFile.absolutePath}" }
                    AudioPcm.loadWav16k(audioFile, eng.prompts.audioSamples)
                }
            }

            val job = coroutineContext[Job]
            val result = eng.run(
                mode = request.mode,
                imageU8 = imageU8,
                pcm = pcm,
                onTextDelta = onTextDelta,
                isCancelled = { job?.isActive == false },
            )
            val wallMs = (System.nanoTime() - t0) / 1_000_000.0
            Log.i(
                TAG,
                "run(${request.mode}): texto=\"${result.text}\" tokens=${result.tokens.size} " +
                    "parada=${result.stopReason} carga=${"%.0f".format(loadMs)} ms " +
                    "motor=${"%.0f".format(result.timings.tTotalMs)} ms total=${"%.0f".format(wallMs)} ms",
            )
            InferenceResult(text = result.text, isMock = false)
        }
    }

    private fun ensureEngine(): TinyOmniEngine {
        engine?.let { return it }
        synchronized(this) {
            engine?.let { return it }
            require(storage.isVariantReady(variant)) {
                "Modelo no listo en ${storage.variantDir(variant).absolutePath}: " +
                    "faltan grafos, pesos o JSON (ver ModelStorage.GRAPH_FILES)"
            }
            return TinyOmniEngine(storage.modelsDir, variant, threads).also { engine = it }
        }
    }

    override fun close() {
        synchronized(this) {
            engine?.close()
            engine = null
        }
    }

    private fun decodeBitmap(file: File): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.absolutePath, bounds)
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null
        var sample = 1
        val minSide = min(bounds.outWidth, bounds.outHeight)
        while (minSide / (sample * 2) >= ImagePreprocess.SIZE) sample *= 2
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val bitmap = BitmapFactory.decodeFile(file.absolutePath, opts) ?: return null
        return applyExifRotation(file, bitmap)
    }

    /** CameraX guarda la orientación en el EXIF del JPEG; BitmapFactory no la aplica. */
    private fun applyExifRotation(file: File, bitmap: Bitmap): Bitmap {
        val degrees = try {
            when (
                ExifInterface(file.absolutePath).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL,
                )
            ) {
                ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                else -> 0f
            }
        } catch (_: Throwable) {
            0f
        }
        if (degrees == 0f) return bitmap
        val matrix = Matrix().apply { postRotate(degrees) }
        val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        if (rotated !== bitmap) bitmap.recycle()
        return rotated
    }

    companion object {
        const val DEFAULT_THREADS = 4
        private const val TAG = "OnnxRuntimeBackend"
    }
}
