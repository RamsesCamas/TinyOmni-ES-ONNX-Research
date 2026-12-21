package com.tinyomni.app.capture

import com.tinyomni.app.inference.AudioPcm
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files

class WavWriterTest {

    @Test
    fun escribir_wav_es_legible_por_AudioPcm() {
        val dir = Files.createTempDirectory("wavtest").toFile()
        try {
            val samples = shortArrayOf(0, 1000, -1000, 32767, -32768)
            val pcm = ByteArray(samples.size * 2)
            val bb = ByteBuffer.wrap(pcm).order(ByteOrder.LITTLE_ENDIAN)
            samples.forEach { bb.putShort(it) }

            val file = File(dir, "pregunta.wav")
            WavWriter.write(file, pcm, 16_000)

            assertEquals(44 + pcm.size, file.length().toInt())
            val floats = AudioPcm.fromWavBytes(file.readBytes(), nSamples = 160_000)
            assertEquals(160_000, floats.size)
            assertEquals(0f, floats[0], 1e-6f)
            assertEquals(1000 / 32768f, floats[1], 1e-6f)
            assertEquals(-1000 / 32768f, floats[2], 1e-6f)
            assertEquals(32767 / 32768f, floats[3], 1e-6f)
            assertEquals(-1f, floats[4], 1e-6f)
            assertEquals(0f, floats[5], 1e-6f)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun cabecera_tiene_los_campos_riff_wave_pcm() {
        val header = WavWriter.header(dataBytes = 320_000)
        assertEquals(44, header.size)
        assertEquals("RIFF", String(header, 0, 4, Charsets.US_ASCII))
        assertEquals("WAVE", String(header, 8, 4, Charsets.US_ASCII))
        val bb = ByteBuffer.wrap(header).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals(36 + 320_000, bb.getInt(4))
        assertEquals(16, bb.getInt(16))
        assertEquals(1, bb.getShort(20).toInt())
        assertEquals(1, bb.getShort(22).toInt())
        assertEquals(16_000, bb.getInt(24))
        assertEquals(32_000, bb.getInt(28))
        assertEquals(2, bb.getShort(32).toInt())
        assertEquals(16, bb.getShort(34).toInt())
        assertEquals(320_000, bb.getInt(40))
        assertTrue(header.isNotEmpty())
    }
}
