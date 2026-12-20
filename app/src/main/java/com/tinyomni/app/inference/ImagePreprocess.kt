package com.tinyomni.app.inference

import android.graphics.Bitmap

/**
 * Preproceso de imagen para `image_encoder.onnx`: recorte central cuadrado 448×448,
 * RGB, uint8, layout NHWC `[1, 448, 448, 3]` (trampa 6 del contrato: no BGR, no normalizar;
 * el grafo ya normaliza con (x − 127.5) / 127.5).
 *
 * El recorte y escalado replican la intención de `load_image_448` de `reference.py`
 * (recorte central del lado menor y escalado a 448×448); Android usa su filtro bilineal
 * (`filter=true`) frente al bicúbico de Pillow, así que los píxeles pueden variar ligeramente.
 */
object ImagePreprocess {
    const val SIZE = 448
    const val CHANNELS = 3
    const val PIXELS = SIZE * SIZE * CHANNELS
    val INPUT_SHAPE = longArrayOf(1, SIZE.toLong(), SIZE.toLong(), CHANNELS.toLong())

    /** Devuelve `[x, y, lado]` del cuadrado central de una imagen de `width` × `height`. */
    fun centerCropSquare(width: Int, height: Int): IntArray {
        require(width > 0 && height > 0) { "Dimensiones de imagen inválidas: ${width}x$height" }
        val side = minOf(width, height)
        return intArrayOf((width - side) / 2, (height - side) / 2, side)
    }

    /**
     * Extrae R, G y B (en ese orden, descartando alfa) de píxeles ARGB empaquetados de Android
     * (`Bitmap.getPixels`) y los coloca como uint8 NHWC (`[H][W][C]` aplanado).
     */
    fun pixelsToNhwc(pixels: IntArray): ByteArray {
        val out = ByteArray(pixels.size * CHANNELS)
        var j = 0
        for (p in pixels) {
            out[j++] = ((p shr 16) and 0xFF).toByte() // R
            out[j++] = ((p shr 8) and 0xFF).toByte()  // G
            out[j++] = (p and 0xFF).toByte()          // B
        }
        return out
    }

    /** Recorta al cuadrado central, escala a 448×448 y devuelve uint8 NHWC de 602 112 bytes. */
    fun bitmapToNhwc(source: Bitmap): ByteArray {
        val w = source.width
        val h = source.height
        val (left, top, side) = centerCropSquare(w, h).let { Triple(it[0], it[1], it[2]) }
        val cropped = if (side == w && side == h) source else Bitmap.createBitmap(source, left, top, side, side)
        val scaled = if (side == SIZE) cropped else Bitmap.createScaledBitmap(cropped, SIZE, SIZE, true)
        try {
            val pixels = IntArray(SIZE * SIZE)
            scaled.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
            return pixelsToNhwc(pixels)
        } finally {
            if (scaled !== source) scaled.recycle()
            if (cropped !== source && cropped !== scaled) cropped.recycle()
        }
    }
}
