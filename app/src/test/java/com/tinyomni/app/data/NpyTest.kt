package com.tinyomni.app.data

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

class NpyTest {

    private fun buildNpy(
        dtype: String,
        shape: List<Int>,
        payload: ByteArray,
        version: Int = 1,
        fortran: Boolean = false,
    ): ByteArray {
        val shapeText = if (shape.size == 1) "(${shape[0]},)" else "(${shape.joinToString(", ")},)"
        val header = "{'descr': '$dtype', 'fortran_order': ${if (fortran) "True" else "False"}, 'shape': $shapeText, }"
        // NumPy alinea la cabecera a 64 bytes (v1) o a 64 bytes (v2) con espacios y un '\n' final.
        val headerStart = if (version == 1) 10 else 12
        var headerLen = header.toByteArray(Charsets.US_ASCII).size + 1
        while ((headerStart + headerLen) % 64 != 0) headerLen++
        val headerBytes = (header + " ".repeat(headerLen - header.length - 1) + "\n").toByteArray(Charsets.US_ASCII)
        val out = ByteArrayOutputStream()
        out.write(byteArrayOf(0x93.toByte(), 'N'.code.toByte(), 'U'.code.toByte(), 'M'.code.toByte(), 'P'.code.toByte(), 'Y'.code.toByte()))
        out.write(byteArrayOf(version.toByte(), 0))
        if (version == 1) {
            out.write(headerBytes.size and 0xFF)
            out.write((headerBytes.size shr 8) and 0xFF)
        } else {
            val len = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(headerBytes.size).array()
            out.write(len)
        }
        out.write(headerBytes)
        out.write(payload)
        return out.toByteArray()
    }

    @Test
    fun lee_float32_de_dos_dimensiones() {
        val values = floatArrayOf(1.5f, -2.25f, 0f, 3.75f, 4f, 5f)
        val payload = ByteBuffer.allocate(values.size * 4).order(ByteOrder.LITTLE_ENDIAN)
            .also { it.asFloatBuffer().put(values) }.array()
        val npy = Npy.parse(buildNpy("<f4", listOf(2, 3), payload))

        assertEquals("<f4", npy.dtype)
        assertArrayEquals(intArrayOf(2, 3), npy.shape)
        assertEquals(6, npy.size)
        assertArrayEquals(values, npy.asFloats(), 0f)
    }

    @Test
    fun lee_int64_y_uint8() {
        val longs = longArrayOf(248046L, -1L, 0L, 1234567890123L)
        val payloadLong = ByteBuffer.allocate(longs.size * 8).order(ByteOrder.LITTLE_ENDIAN)
            .also { it.asLongBuffer().put(longs) }.array()
        val npyLong = Npy.parse(buildNpy("<i8", listOf(2, 2), payloadLong))
        assertArrayEquals(longs, npyLong.asLongs())

        val bytes = byteArrayOf(0, 127, -1, -128)
        val npyBytes = Npy.parse(buildNpy("|u1", listOf(1, 2, 2), bytes))
        assertArrayEquals(bytes, npyBytes.asUint8())
        assertEquals(4, npyBytes.size)
    }

    @Test
    fun lee_cabecera_version_2() {
        val values = floatArrayOf(7f, 8f)
        val payload = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).also { it.asFloatBuffer().put(values) }.array()
        val npy = Npy.parse(buildNpy("<f4", listOf(2), payload, version = 2))
        assertArrayEquals(intArrayOf(2), npy.shape)
        assertArrayEquals(values, npy.asFloats(), 0f)
    }

    @Test
    fun rechaza_fortran_order_y_archivos_corruptos() {
        val payload = ByteArray(8)
        assertThrows(IllegalArgumentException::class.java) {
            Npy.parse(buildNpy("<f4", listOf(2), payload, fortran = true))
        }
        val valid = buildNpy("<f4", listOf(2), payload)
        assertThrows(IllegalArgumentException::class.java) { Npy.parse(valid.copyOf(valid.size - 1)) }
        assertThrows(IllegalArgumentException::class.java) { Npy.parse(byteArrayOf(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)) }
        assertThrows(IllegalArgumentException::class.java) {
            Npy.parse(buildNpy("<f2", listOf(1), ByteArray(2)))
        }
    }

    @Test
    fun rechaza_lectura_con_tipo_equivocado() {
        val payload = ByteArray(4)
        val npy = Npy.parse(buildNpy("<f4", listOf(1), payload))
        assertThrows(IllegalArgumentException::class.java) { npy.asLongs() }
        assertThrows(IllegalArgumentException::class.java) { npy.asUint8() }
    }
}
