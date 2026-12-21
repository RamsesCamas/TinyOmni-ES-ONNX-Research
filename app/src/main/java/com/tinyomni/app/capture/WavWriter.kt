package com.tinyomni.app.capture

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Escribe WAV PCM de 16 bits, mono, 16 kHz (el formato que lee `AudioPcm.fromWavBytes`).
 * La cabecera son 44 bytes; los datos van en little-endian tal como los entrega AudioRecord.
 */
object WavWriter {

    fun write(file: File, pcm16: ByteArray, sampleRate: Int = 16_000) {
        file.parentFile?.mkdirs()
        file.outputStream().buffered().use { out ->
            out.write(header(pcm16.size, sampleRate))
            out.write(pcm16)
        }
    }

    fun header(
        dataBytes: Int,
        sampleRate: Int = 16_000,
        channels: Int = 1,
        bitsPerSample: Int = 16,
    ): ByteArray {
        val blockAlign = channels * bitsPerSample / 8
        val byteRate = sampleRate * blockAlign
        val bb = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        bb.put("RIFF".toByteArray(Charsets.US_ASCII))
        bb.putInt(36 + dataBytes)
        bb.put("WAVE".toByteArray(Charsets.US_ASCII))
        bb.put("fmt ".toByteArray(Charsets.US_ASCII))
        bb.putInt(16)                       // tamaño del chunk fmt
        bb.putShort(1)                      // PCM
        bb.putShort(channels.toShort())
        bb.putInt(sampleRate)
        bb.putInt(byteRate)
        bb.putShort(blockAlign.toShort())
        bb.putShort(bitsPerSample.toShort())
        bb.put("data".toByteArray(Charsets.US_ASCII))
        bb.putInt(dataBytes)
        return bb.array()
    }
}
