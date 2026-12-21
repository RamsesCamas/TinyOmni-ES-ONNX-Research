package com.tinyomni.app.capture

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import com.tinyomni.app.inference.AudioPcm
import java.io.ByteArrayOutputStream
import java.io.File

/**
 * Graba del micrófono en PCM 16 bits, mono, 16 kHz con AudioRecord y lo guarda como WAV.
 *
 * La ventana del modelo es de 10 s (160 000 muestras): al llegar al tope la grabación se corta
 * sola y [stop] devuelve lo capturado. Si el audio dura menos, `AudioPcm` lo rellena con ceros.
 */
class AudioRecorder(
    private val sampleRate: Int = AudioPcm.SAMPLE_RATE,
    private val maxSamples: Int = 160_000,
) {
    private var record: AudioRecord? = null
    private var thread: Thread? = null

    @Volatile
    private var stopRequested = false
    private var outputFile: File? = null

    val isRecording: Boolean
        get() = thread?.isAlive == true

    /** Empieza a grabar en segundo plano hacia [output]. Lanza excepción si el micrófono falla. */
    @Synchronized
    @SuppressLint("MissingPermission")
    fun start(output: File) {
        check(thread == null) { "Ya hay una grabación en curso" }
        val minBuf = AudioRecord.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        require(minBuf > 0) { "El micrófono no soporta 16 kHz mono PCM 16 bits (minBuf=$minBuf)" }
        val bufferBytes = maxOf(minBuf, sampleRate / 5 * 2) // ~200 ms
        val rec = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            bufferBytes,
        )
        if (rec.state != AudioRecord.STATE_INITIALIZED) {
            rec.release()
            throw IllegalStateException("No se pudo inicializar el micrófono")
        }
        record = rec
        outputFile = output
        stopRequested = false
        thread = Thread({
            val pcm = ByteArrayOutputStream(maxSamples * 2)
            val shorts = ShortArray(bufferBytes / 2)
            val bytes = ByteArray(shorts.size * 2)
            var samples = 0
            try {
                rec.startRecording()
                while (!stopRequested && samples < maxSamples) {
                    val want = minOf(shorts.size, maxSamples - samples)
                    val n = rec.read(shorts, 0, want)
                    if (n <= 0) break
                    for (i in 0 until n) {
                        val v = shorts[i].toInt()
                        bytes[i * 2] = (v and 0xFF).toByte()
                        bytes[i * 2 + 1] = ((v shr 8) and 0xFF).toByte()
                    }
                    pcm.write(bytes, 0, n * 2)
                    samples += n
                }
            } catch (_: Throwable) {
                // Se conserva lo que se haya alcanzado a grabar.
            } finally {
                runCatching { rec.stop() }
                runCatching { rec.release() }
            }
            runCatching { WavWriter.write(output, pcm.toByteArray(), sampleRate) }
        }, "AudioRecorder").also { it.start() }
    }

    /**
     * Detiene la grabación, espera a que se escriba el WAV y devuelve el archivo.
     * Devuelve null si no había grabación o si no se alcanzó a capturar ninguna muestra.
     */
    @Synchronized
    fun stop(): File? {
        val t = thread ?: return null
        stopRequested = true
        t.join(5_000)
        thread = null
        record = null
        val f = outputFile
        outputFile = null
        return f?.takeIf { it.isFile && it.length() > 44 }
    }

    /** Cancela la grabación en curso y borra el archivo. */
    @Synchronized
    fun cancel() {
        stopRequested = true
        thread?.join(2_000)
        thread = null
        record = null
        outputFile?.delete()
        outputFile = null
    }
}
