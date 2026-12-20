package com.tinyomni.app.inference

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs

class AudioPcmTest {

    private fun chunk(id: String, body: ByteArray): ByteArray {
        val out = ByteArrayOutputStream()
        out.write(id.toByteArray(Charsets.US_ASCII))
        out.write(le32(body.size))
        out.write(body)
        if (body.size % 2 == 1) out.write(0) // relleno de alineación
        return out.toByteArray()
    }

    private fun le16(v: Int) = byteArrayOf((v and 0xFF).toByte(), ((v shr 8) and 0xFF).toByte())
    private fun le32(v: Int) = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v).array()

    private fun wav(
        samples: ShortArray,
        format: Int = 1,
        channels: Int = 1,
        rate: Int = 16000,
        bits: Int = 16,
        extraChunk: Boolean = false,
    ): ByteArray {
        val fmt = ByteArrayOutputStream()
        fmt.write(le16(format))
        fmt.write(le16(channels))
        fmt.write(le32(rate))
        fmt.write(le32(rate * channels * bits / 8))
        fmt.write(le16(channels * bits / 8))
        fmt.write(le16(bits))
        val data = ByteBuffer.allocate(samples.size * 2).order(ByteOrder.LITTLE_ENDIAN)
            .also { bb -> samples.forEach { bb.putShort(it) } }.array()
        val out = ByteArrayOutputStream()
        out.write("RIFF".toByteArray(Charsets.US_ASCII))
        out.write(le32(0))
        out.write("WAVE".toByteArray(Charsets.US_ASCII))
        out.write(chunk("fmt ", fmt.toByteArray()))
        if (extraChunk) out.write(chunk("LIST", byteArrayOf(1, 2, 3))) // tamaño impar + relleno
        out.write(chunk("data", data))
        val bytes = out.toByteArray()
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).putInt(4, bytes.size - 8)
        return bytes
    }

    @Test
    fun convierte_pcm16_a_float_y_rellena_con_ceros() {
        val samples = shortArrayOf(0, 32767, -32768, 16384, -16384)
        val x = AudioPcm.fromWavBytes(wav(samples, extraChunk = true), nSamples = 8)
        assertEquals(8, x.size)
        assertEquals(0f, x[0])
        assertEquals(32767f / 32768f, x[1])
        assertEquals(-1f, x[2])
        assertEquals(0.5f, x[3])
        assertEquals(-0.5f, x[4])
        for (i in 5 until 8) assertEquals(0f, x[i], 0f)
    }

    @Test
    fun recorta_si_hay_mas_muestras_que_la_ventana() {
        val samples = shortArrayOf(100, 200, 300, 400)
        val x = AudioPcm.fromWavBytes(wav(samples), nSamples = 2)
        assertEquals(2, x.size)
        assertArrayEquals(floatArrayOf(100f / 32768f, 200f / 32768f), x, 0f)
    }

    @Test
    fun pcm16_crudo_directo() {
        val bytes = ByteBuffer.allocate(6).order(ByteOrder.LITTLE_ENDIAN)
            .putShort(32767).putShort(-32768).putShort(8192).array()
        val x = AudioPcm.fromPcm16(bytes, nSamples = 4)
        assertEquals(32767f / 32768f, x[0])
        assertEquals(-1f, x[1])
        assertEquals(0.25f, x[2])
        assertEquals(0f, x[3])
    }

    @Test
    fun rechaza_wav_que_no_sea_pcm16_mono_16k() {
        val samples = shortArrayOf(1, 2)
        assertThrows(IllegalArgumentException::class.java) { AudioPcm.fromWavBytes(wav(samples, channels = 2)) }
        assertThrows(IllegalArgumentException::class.java) { AudioPcm.fromWavBytes(wav(samples, rate = 44100)) }
        assertThrows(IllegalArgumentException::class.java) { AudioPcm.fromWavBytes(wav(samples, bits = 8)) }
        assertThrows(IllegalArgumentException::class.java) { AudioPcm.fromWavBytes(wav(samples, format = 3)) }
        assertThrows(IllegalArgumentException::class.java) { AudioPcm.fromWavBytes("no es wav".toByteArray()) }
        val sinData = wav(samples)
        // Quitar el chunk de datos recortando antes de "data"
        val idx = String(sinData, Charsets.ISO_8859_1).indexOf("data")
        assertThrows(IllegalArgumentException::class.java) { AudioPcm.fromWavBytes(sinData.copyOf(idx)) }
    }

    @Test
    fun pcm_del_caso_dorado_tiene_la_ventana_esperada_si_esta_disponible() {
        var dir: java.io.File? = java.io.File(System.getProperty("user.dir") ?: ".").absoluteFile
        var file: java.io.File? = null
        repeat(5) {
            val candidate = java.io.File(dir, "TinyOmni-ES_pasantia_Santaella/modelo/golden/inputs/p1_billete/pcm.npy")
            if (candidate.isFile) file = candidate
            dir = dir?.parentFile
        }
        org.junit.Assume.assumeTrue("golden pcm.npy no disponible; prueba omitida", file != null)
        val npy = com.tinyomni.app.data.Npy.read(file!!)
        val pcm = npy.asFloats()
        assertEquals(160_000, pcm.size)
        assertArrayEquals(intArrayOf(1, 160000), npy.shape)
        // Las muestras están en [-1, 1] y el final es silencio de relleno (el WAV dura ~3 s).
        var maxAbs = 0f
        for (v in pcm) maxAbs = maxOf(maxAbs, abs(v))
        assertTrue("muestra fuera de rango: $maxAbs", maxAbs <= 1f)
        assertTrue("el audio dorado no puede ser todo silencio", maxAbs > 0.01f)
        assertEquals(0f, pcm[pcm.size - 1], 0f)
    }
}
