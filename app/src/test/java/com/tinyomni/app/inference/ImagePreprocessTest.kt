package com.tinyomni.app.inference

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class ImagePreprocessTest {

    @Test
    fun recorte_central_cuadrado() {
        assertArrayEquals(intArrayOf(0, 0, 3), ImagePreprocess.centerCropSquare(4, 3))
        assertArrayEquals(intArrayOf(0, 1, 3), ImagePreprocess.centerCropSquare(3, 5))
        assertArrayEquals(intArrayOf(0, 0, 448), ImagePreprocess.centerCropSquare(448, 448))
        assertArrayEquals(intArrayOf(100, 0, 1000), ImagePreprocess.centerCropSquare(1200, 1000))
        assertArrayEquals(intArrayOf(0, 100, 1000), ImagePreprocess.centerCropSquare(1000, 1200))
        // Lados impares: división entera como en reference.py ((w - s) // 2).
        assertArrayEquals(intArrayOf(1, 0, 3), ImagePreprocess.centerCropSquare(5, 3))
    }

    @Test
    fun extrae_rgb_en_orden_nhwc_descartando_alfa() {
        // ARGB: 0x80FF4020 → R=FF, G=40, B=20 (el alfa 0x80 se ignora).
        val pixels = intArrayOf(
            0x80FF4020.toInt(),
            0x00112233,
            0xFFFFFFFF.toInt(),
            0x00000000,
        )
        val out = ImagePreprocess.pixelsToNhwc(pixels)
        assertEquals(12, out.size)
        val expected = byteArrayOf(
            0xFF.toByte(), 0x40, 0x20,
            0x11, 0x22, 0x33,
            0xFF.toByte(), 0xFF.toByte(), 0xFF.toByte(),
            0, 0, 0,
        )
        assertArrayEquals(expected, out)
        assertEquals(448 * 448 * 3, ImagePreprocess.PIXELS)
    }
}
