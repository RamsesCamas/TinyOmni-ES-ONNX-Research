package com.tinyomni.app.inference

import java.io.File
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Audio PCM de 16 bits, mono, 16 kHz → `FloatArray` en [-1, 1] dividiendo entre 32768.
 *
 * El modelo espera siempre la ventana fija de 10 s (`prompts.audio_samples` = 160 000 muestras):
 * si el audio es más corto se rellena con ceros y si es más largo se recorta (trampa 3 del
 * contrato: no se recorta a la duración exacta, se rellena hasta la ventana).
 */
object AudioPcm {
    const val SAMPLE_RATE = 16_000

    fun loadWav16k(file: File, nSamples: Int = 160_000): FloatArray =
        file.inputStream().buffered().use { loadWav16k(it, nSamples) }

    fun loadWav16k(input: InputStream, nSamples: Int = 160_000): FloatArray =
        fromWavBytes(input.readBytes(), nSamples)

    /** Convierte PCM16 little-endian crudo (sin cabecera) a float32 normalizado y rellenado. */
    fun fromPcm16(pcm16: ByteArray, nSamples: Int = 160_000): FloatArray {
        val frames = pcm16.size / 2
        val out = FloatArray(nSamples)
        val bb = ByteBuffer.wrap(pcm16).order(ByteOrder.LITTLE_ENDIAN)
        val n = minOf(frames, nSamples)
        for (i in 0 until n) {
            out[i] = bb.getShort(i * 2).toFloat() / 32768.0f
        }
        return out
    }

    /** Lee un WAV RIFF/WAVE PCM de 16 bits, mono, 16 kHz y devuelve `nSamples` muestras float32. */
    fun fromWavBytes(data: ByteArray, nSamples: Int = 160_000): FloatArray {
        require(data.size >= 12) { "WAV demasiado corto (${data.size} bytes)" }
        require(ascii(data, 0, 4) == "RIFF" && ascii(data, 8, 4) == "WAVE") {
            "No es un WAV RIFF/WAVE"
        }
        val bb = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
        var pos = 12
        var audioFormat = -1
        var channels = -1
        var sampleRate = -1
        var bitsPerSample = -1
        var dataOffset = -1
        var dataBytes = 0

        while (pos + 8 <= data.size) {
            val id = ascii(data, pos, 4)
            val declaredSize = bb.getInt(pos + 4)
            val body = pos + 8
            // Un chunk de datos puede venir truncado al final del archivo: se usa lo disponible.
            val size = if (id == "data") minOf(declaredSize.toLong(), (data.size - body).toLong()).toInt()
            else declaredSize
            require(size >= 0 && body.toLong() + size <= data.size) {
                "Chunk WAV '$id' con tamaño inválido ($declaredSize)"
            }
            when (id) {
                "fmt " -> {
                    require(size >= 16) { "Chunk 'fmt ' demasiado corto ($size bytes)" }
                    audioFormat = bb.getShort(body).toInt() and 0xFFFF
                    channels = bb.getShort(body + 2).toInt() and 0xFFFF
                    sampleRate = bb.getInt(body + 4)
                    bitsPerSample = bb.getShort(body + 14).toInt() and 0xFFFF
                    if (audioFormat == 0xFFFE && size >= 26) {
                        // WAVE_FORMAT_EXTENSIBLE: el formato real es el primer campo del SubFormat GUID.
                        audioFormat = bb.getShort(body + 24).toInt() and 0xFFFF
                    }
                }
                "data" -> {
                    dataOffset = body
                    dataBytes = size
                }
            }
            pos = body + size + (size and 1) // los chunks se alinean a 2 bytes
        }

        require(audioFormat == 1) { "Se requiere WAV PCM (format=1); recibido format=$audioFormat" }
        require(channels == 1) { "Se requiere WAV mono; recibido channels=$channels" }
        require(sampleRate == SAMPLE_RATE) { "Se requiere WAV de $SAMPLE_RATE Hz; recibido $sampleRate Hz" }
        require(bitsPerSample == 16) { "Se requiere WAV PCM de 16 bits; recibido $bitsPerSample bits" }
        require(dataOffset >= 0) { "El WAV no tiene chunk 'data'" }

        return fromPcm16(
            pcm16 = data.copyOfRange(dataOffset, dataOffset + dataBytes),
            nSamples = nSamples,
        )
    }

    private fun ascii(data: ByteArray, offset: Int, length: Int): String =
        String(data, offset, length, Charsets.US_ASCII)
}
