package com.tinyomni.app.data

import java.io.File
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Arreglo leído de un archivo `.npy` (formato NumPy, orden C, little-endian).
 *
 * Formato: 6 bytes mágicos (`\x93NUMPY`), 2 de versión y 2 de longitud de cabecera
 * (4 si la versión es 2.x/3.x). La cabecera es texto con `descr`, `fortran_order` y `shape`.
 * Los datos van a continuación en orden C. En `golden/` solo aparecen `<f4`, `<i8` y `|u1`.
 */
class NpyArray(
    val dtype: String,
    val shape: IntArray,
    val bytes: ByteArray,
) {
    /** Número total de elementos (producto de las dimensiones). */
    val size: Int = shape.fold(1) { acc, d -> acc * d }

    fun asFloats(): FloatArray {
        require(dtype == "<f4") { "Se esperaba float32 (<f4), no '$dtype'" }
        require(bytes.size == size * 4) {
            "Tamaño de datos incoherente: ${bytes.size} bytes para ${size} float32"
        }
        val out = FloatArray(size)
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(out)
        return out
    }

    fun asLongs(): LongArray {
        require(dtype == "<i8") { "Se esperaba int64 (<i8), no '$dtype'" }
        require(bytes.size == size * 8) {
            "Tamaño de datos incoherente: ${bytes.size} bytes para ${size} int64"
        }
        val out = LongArray(size)
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asLongBuffer().get(out)
        return out
    }

    fun asUint8(): ByteArray {
        require(dtype == "|u1") { "Se esperaba uint8 (|u1), no '$dtype'" }
        require(bytes.size == size) {
            "Tamaño de datos incoherente: ${bytes.size} bytes para ${size} uint8"
        }
        return bytes.copyOf()
    }
}

object Npy {
    private val MAGIC = byteArrayOf(
        0x93.toByte(),
        'N'.code.toByte(),
        'U'.code.toByte(),
        'M'.code.toByte(),
        'P'.code.toByte(),
        'Y'.code.toByte(),
    )

    private val DESCR_RE = Regex("""'descr'\s*:\s*'([^']+)'""")
    private val FORTRAN_RE = Regex("""'fortran_order'\s*:\s*(True|False)""")
    private val SHAPE_RE = Regex("""'shape'\s*:\s*\(([^)]*)\)""")

    private val DTYPE_BYTES = mapOf(
        "<f4" to 4,
        "<f8" to 8,
        "<i8" to 8,
        "<i4" to 4,
        "<i2" to 2,
        "|u1" to 1,
        "|i1" to 1,
    )

    fun read(file: File): NpyArray = file.inputStream().buffered().use { read(it) }

    /** Lee todo el flujo (el archivo cabe en memoria: los `.npy` de golden pesan como mucho ~3 MB). */
    fun read(input: InputStream): NpyArray = parse(input.readBytes())

    fun parse(data: ByteArray): NpyArray {
        require(data.size >= 10) { "Archivo .npy demasiado corto (${data.size} bytes)" }
        for (i in MAGIC.indices) {
            require(data[i] == MAGIC[i]) { "No es un archivo .npy: firma mágica incorrecta" }
        }
        val major = data[6].toInt() and 0xFF
        val headerStart: Int
        val headerLen: Int
        when (major) {
            1 -> {
                headerStart = 10
                headerLen = le16(data, 8)
            }
            2, 3 -> {
                require(data.size >= 12) { "Cabecera .npy v$major incompleta" }
                headerStart = 12
                headerLen = le32(data, 8)
            }
            else -> throw IllegalArgumentException("Versión de .npy no soportada: $major")
        }
        require(headerLen >= 0 && headerStart + headerLen <= data.size) {
            "Cabecera .npy corrupta (longitud $headerLen)"
        }
        val header = String(data, headerStart, headerLen, Charsets.US_ASCII)

        val dtype = DESCR_RE.find(header)?.groupValues?.get(1)
            ?: throw IllegalArgumentException("Cabecera .npy sin 'descr': $header")
        val fortran = FORTRAN_RE.find(header)?.groupValues?.get(1)?.toBoolean()
            ?: throw IllegalArgumentException("Cabecera .npy sin 'fortran_order': $header")
        require(!fortran) { "No se soportan arreglos .npy en orden Fortran" }
        val shapeText = SHAPE_RE.find(header)?.groupValues?.get(1)
            ?: throw IllegalArgumentException("Cabecera .npy sin 'shape': $header")
        val dims = shapeText.split(',')
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .map { it.toInt() }
            .toIntArray()
        dims.forEach { require(it >= 0) { "Dimensión negativa en .npy: $shapeText" } }

        val itemBytes = DTYPE_BYTES[dtype]
            ?: throw IllegalArgumentException("Tipo .npy no soportado: $dtype")
        val count = dims.fold(1L) { acc, d -> acc * d }
        val expected = count * itemBytes
        val dataStart = headerStart + headerLen
        val available = (data.size - dataStart).toLong()
        require(available == expected) {
            "Datos .npy de tamaño inesperado: $available bytes, se esperaban $expected ($dtype, forma $shapeText)"
        }
        return NpyArray(dtype, dims, data.copyOfRange(dataStart, dataStart + expected.toInt()))
    }

    private fun le16(data: ByteArray, offset: Int): Int =
        (data[offset].toInt() and 0xFF) or ((data[offset + 1].toInt() and 0xFF) shl 8)

    private fun le32(data: ByteArray, offset: Int): Int =
        (data[offset].toInt() and 0xFF) or
            ((data[offset + 1].toInt() and 0xFF) shl 8) or
            ((data[offset + 2].toInt() and 0xFF) shl 16) or
            ((data[offset + 3].toInt() and 0xFF) shl 24)
}
