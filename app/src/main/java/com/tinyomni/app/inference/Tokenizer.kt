package com.tinyomni.app.inference

import java.io.BufferedReader
import java.io.File
import java.io.InputStream
import java.io.InputStreamReader
import java.io.Reader
import java.io.StringReader

/**
 * Detokenizador byte-level de Qwen (equivalente a `Detokenizer` de `reference.py`).
 *
 * Lee `tokenizer.json` en streaming con un lector JSON mínimo propio: el archivo pesa ~18 MB y
 * la mayor parte son los `merges`, que aquí se saltan sin construir objetos. Solo se guarda
 * `model.vocab` (id → bytes) y `added_tokens` (especiales → sin texto; no especiales → su
 * contenido UTF-8). Los ids de relleno del vocabulario no tienen entrada y producen bytes vacíos.
 */
class Detokenizer internal constructor(
    private val tokenBytes: Array<ByteArray?>,
    private val special: Set<Int>,
) {
    /** Número de ids con entrada en la tabla (incluye huecos de relleno). */
    val tableSize: Int get() = tokenBytes.size

    /** Bytes UTF-8 que produce un token; vacío para especiales y para ids de relleno. */
    fun bytesOf(tokenId: Int): ByteArray {
        if (tokenId in special) return EMPTY
        if (tokenId < 0 || tokenId >= tokenBytes.size) return EMPTY
        return tokenBytes[tokenId] ?: EMPTY
    }

    fun decode(ids: Iterable<Int>): String {
        // Acumulamos bytes para no romper caracteres multibyte que cruzan tokens.
        val buffer = java.io.ByteArrayOutputStream()
        for (id in ids) {
            val b = bytesOf(id)
            if (b.isNotEmpty()) buffer.write(b)
        }
        if (buffer.size() == 0) return ""
        return String(buffer.toByteArray(), Charsets.UTF_8)
    }

    fun decode(ids: IntArray): String = decode(ids.asList())

    companion object {
        private val EMPTY = ByteArray(0)

        fun fromTokenizerJson(file: File): Detokenizer =
            file.inputStream().buffered().use { fromTokenizerJson(it) }

        fun fromTokenizerJson(input: InputStream): Detokenizer {
            val reader = BufferedReader(InputStreamReader(input, Charsets.UTF_8), 1 shl 16)
            return parse(TokJsonReader(reader))
        }

        /** Útil en pruebas: el JSON ya está en memoria. */
        fun fromTokenizerJson(json: String): Detokenizer =
            parse(TokJsonReader(StringReader(json)))

        private fun parse(json: TokJsonReader): Detokenizer {
            val byteDecoder = byteDecoderTable()
            val table = TokenTable()
            var added: List<AddedTokenLocal>? = null

            json.expect('{')
            if (json.peekNonWs() == '}'.code) {
                json.nextNonWs()
            } else {
                while (true) {
                    val key = json.readString()
                    json.expect(':')
                    when (key) {
                        "added_tokens" -> added = json.parseAddedTokens()
                        "model" -> json.parseModel(byteDecoder, table)
                        else -> json.skipValue()
                    }
                    when (val sep = json.nextNonWs()) {
                        ','.code -> continue
                        '}'.code -> break
                        else -> json.fail("se esperaba ',' o '}' y llegó código $sep")
                    }
                }
            }

            var maxId = table.maxId
            added?.forEach { if (it.id > maxId) maxId = it.id }
            if (maxId < 0) return Detokenizer(emptyArray(), emptySet())
            table.ensureCapacity(maxId)
            val tokens = table.slots.copyOf(maxId + 1)
            val special = HashSet<Int>()
            added?.forEach { a ->
                if (a.special) {
                    special.add(a.id)
                } else {
                    tokens[a.id] = a.content.toByteArray(Charsets.UTF_8)
                }
            }
            return Detokenizer(tokens, special)
        }

        /** Tabla estándar de GPT-2: cada byte 0..255 ↔ un carácter Unicode imprimible. */
        private fun byteDecoderTable(): IntArray {
            val bs = ArrayList<Int>(256)
            for (b in 33..126) bs.add(b)
            for (b in 161..172) bs.add(b)
            for (b in 174..255) bs.add(b)
            val cs = bs.toMutableList()
            var n = 0
            for (b in 0..255) {
                if (b !in bs) {
                    bs.add(b)
                    cs.add(256 + n)
                    n++
                }
            }
            val table = IntArray(512) { -1 }
            for (i in bs.indices) table[cs[i]] = bs[i]
            return table
        }
    }
}

/**
 * Búfer para emitir texto token a token sin partir caracteres UTF-8 multibyte (ñ, á, ¿...).
 * Port literal de `Utf8Stream` de `reference.py`.
 */
class Utf8Stream {
    private var pending: ByteArray = EMPTY

    fun push(data: ByteArray): String {
        if (data.isEmpty() && pending.isEmpty()) return ""
        val buf = if (pending.isEmpty()) data else pending + data
        var cut = buf.size
        var i = buf.size - 1
        while (i >= 0 && i >= buf.size - 4) {
            val b = buf[i].toInt() and 0xFF
            if (b and 0xC0 == 0x80) { // byte de continuación
                i--
                continue
            }
            val need = when {
                b < 0x80 -> 1
                (b shr 5) == 0b110 -> 2
                (b shr 4) == 0b1110 -> 3
                (b shr 3) == 0b11110 -> 4
                else -> 1
            }
            if (buf.size - i < need) cut = i
            break
        }
        pending = if (cut == buf.size) EMPTY else buf.copyOfRange(cut, buf.size)
        return String(buf, 0, cut, Charsets.UTF_8)
    }

    fun flush(): String {
        if (pending.isEmpty()) return ""
        val out = String(pending, Charsets.UTF_8)
        pending = EMPTY
        return out
    }

    val hasPending: Boolean get() = pending.isNotEmpty()

    private companion object {
        val EMPTY = ByteArray(0)
    }
}

// ---------------------------------------------------------------------------------------------
// Lector JSON mínimo en streaming (suficiente para tokenizer.json y para el fixture de pruebas)
// ---------------------------------------------------------------------------------------------
internal class TokJsonReader(private val reader: Reader) {
    private var peeked: Int = NOT_READ

    private fun peek(): Int {
        if (peeked == NOT_READ) peeked = reader.read()
        return peeked
    }

    private fun read(): Int {
        val c = peek()
        peeked = NOT_READ
        return c
    }

    private fun skipWs() {
        while (true) {
            when (peek()) {
                ' '.code, '\n'.code, '\r'.code, '\t'.code -> read()
                else -> return
            }
        }
    }

    fun peekNonWs(): Int {
        skipWs()
        return peek()
    }

    /** Consume el siguiente carácter que no sea espacio. */
    fun nextNonWs(): Int {
        skipWs()
        return read()
    }

    fun expect(ch: Char) {
        val c = nextNonWs()
        if (c != ch.code) fail("se esperaba '$ch' y llegó ${describeChar(c)}")
    }

    fun fail(message: String): Nothing = throw IllegalArgumentException("JSON de tokenizer: $message")

    fun readString(): String {
        skipWs()
        val q = read()
        if (q != '"'.code) fail("se esperaba una cadena y llegó ${describeChar(q)}")
        val sb = StringBuilder(24)
        while (true) {
            val c = read()
            when {
                c == -1 -> fail("cadena sin cerrar")
                c == '"'.code -> return sb.toString()
                c == '\\'.code -> {
                    when (val e = read()) {
                        '"'.code -> sb.append('"')
                        '\\'.code -> sb.append('\\')
                        '/'.code -> sb.append('/')
                        'b'.code -> sb.append('\b')
                        'f'.code -> sb.append('\u000C')
                        'n'.code -> sb.append('\n')
                        'r'.code -> sb.append('\r')
                        't'.code -> sb.append('\t')
                        'u'.code -> {
                            var v = 0
                            repeat(4) {
                                val h = hexValue(read())
                                if (h < 0) fail("escape \\u con dígito no hexadecimal")
                                v = (v shl 4) or h
                            }
                            sb.append(v.toChar())
                        }
                        else -> fail("escape desconocido: \\${describeChar(e)}")
                    }
                }
                else -> sb.append(c.toChar())
            }
        }
    }

    fun readInt(): Int {
        skipWs()
        var sign = 1
        var c = peek()
        if (c == '-'.code) {
            sign = -1
            read()
            c = peek()
        }
        var v = 0L
        var digits = 0
        while (c in '0'.code..'9'.code) {
            v = v * 10 + (c - '0'.code)
            digits++
            if (v > Int.MAX_VALUE + 1L) fail("entero fuera de rango")
            read()
            c = peek()
        }
        if (digits == 0) fail("se esperaba un entero y llegó ${describeChar(c)}")
        if (v == Int.MAX_VALUE + 1L && sign == 1) fail("entero fuera de rango")
        return (sign * v).toInt()
    }

    fun readBoolean(): Boolean {
        skipWs()
        return when (read()) {
            't'.code -> {
                readLiteral("rue")
                true
            }
            'f'.code -> {
                readLiteral("alse")
                false
            }
            else -> fail("se esperaba un booleano")
        }
    }

    private fun readLiteral(rest: String) {
        for (ch in rest) {
            val c = read()
            if (c != ch.code) fail("literal inválido (se esperaba '$ch')")
        }
    }

    fun skipValue() {
        when (val c = peekNonWs()) {
            '{'.code -> skipObject()
            '['.code -> skipArray()
            '"'.code -> readString()
            't'.code -> {
                read()
                readLiteral("rue")
            }
            'f'.code -> {
                read()
                readLiteral("alse")
            }
            'n'.code -> {
                read()
                readLiteral("ull")
            }
            else -> skipNumber(c)
        }
    }

    private fun skipObject() {
        expect('{')
        if (peekNonWs() == '}'.code) {
            read()
            return
        }
        while (true) {
            readString()
            expect(':')
            skipValue()
            when (val c = nextNonWs()) {
                ','.code -> continue
                '}'.code -> return
                else -> fail("objeto mal formado (llegó ${describeChar(c)})")
            }
        }
    }

    private fun skipArray() {
        expect('[')
        if (peekNonWs() == ']'.code) {
            read()
            return
        }
        while (true) {
            skipValue()
            when (val c = nextNonWs()) {
                ','.code -> continue
                ']'.code -> return
                else -> fail("arreglo mal formado (llegó ${describeChar(c)})")
            }
        }
    }

    private fun skipNumber(first: Int? = null) {
        var c = first ?: peek()
        var consumed = false
        while (c == '-'.code || c == '+'.code || c == '.'.code || c == 'e'.code || c == 'E'.code ||
            c in '0'.code..'9'.code
        ) {
            read()
            consumed = true
            c = peek()
        }
        if (!consumed) fail("valor JSON inesperado (llegó ${describeChar(c)})")
    }

    fun parseModel(byteDecoder: IntArray, table: TokenTable) {
        expect('{')
        if (peekNonWs() == '}'.code) {
            read()
            return
        }
        while (true) {
            val key = readString()
            expect(':')
            if (key == "vocab") {
                parseVocab(byteDecoder, table)
            } else {
                skipValue()
            }
            when (val sep = nextNonWs()) {
                ','.code -> continue
                '}'.code -> return
                else -> fail("objeto 'model' mal formado (llegó ${describeChar(sep)})")
            }
        }
    }

    private fun parseVocab(byteDecoder: IntArray, table: TokenTable) {
        expect('{')
        if (peekNonWs() == '}'.code) {
            read()
            return
        }
        while (true) {
            val token = readString()
            expect(':')
            val id = readInt()
            table.set(id, tokenToBytesLocal(token, byteDecoder))
            when (val sep = nextNonWs()) {
                ','.code -> continue
                '}'.code -> return
                else -> fail("objeto 'vocab' mal formado (llegó ${describeChar(sep)})")
            }
        }
    }

    fun parseAddedTokens(): List<AddedTokenLocal> {
        val out = ArrayList<AddedTokenLocal>()
        expect('[')
        if (peekNonWs() == ']'.code) {
            read()
            return out
        }
        while (true) {
            expect('{')
            var id = -1
            var content: String? = null
            var special = false
            if (peekNonWs() == '}'.code) {
                read()
            } else {
                while (true) {
                    val key = readString()
                    expect(':')
                    when (key) {
                        "id" -> id = readInt()
                        "content" -> content = readString()
                        "special" -> special = readBoolean()
                        else -> skipValue()
                    }
                    when (val sep = nextNonWs()) {
                        ','.code -> continue
                        '}'.code -> break
                        else -> fail("objeto de 'added_tokens' mal formado (llegó ${describeChar(sep)})")
                    }
                }
            }
            if (id < 0 || content == null) fail("entrada de 'added_tokens' sin id o sin content")
            out.add(AddedTokenLocal(id, content, special))
            when (val sep = nextNonWs()) {
                ','.code -> continue
                ']'.code -> return out
                else -> fail("arreglo 'added_tokens' mal formado (llegó ${describeChar(sep)})")
            }
        }
    }

    private fun tokenToBytesLocal(token: String, decoder: IntArray): ByteArray {
        val out = ByteArray(token.length)
        for (i in token.indices) {
            val code = token[i].code
            val b = if (code < decoder.size) decoder[code] else -1
            if (b < 0) fail("carácter fuera de la tabla byte-level: U+${code.toString(16)}")
            out[i] = b.toByte()
        }
        return out
    }

    companion object {
        private const val NOT_READ = -2

        private fun hexValue(c: Int): Int = when (c) {
            in '0'.code..'9'.code -> c - '0'.code
            in 'a'.code..'f'.code -> c - 'a'.code + 10
            in 'A'.code..'F'.code -> c - 'A'.code + 10
            else -> -1
        }

        private fun describeChar(c: Int): String = when (c) {
            -1 -> "fin de archivo"
            in 32..126 -> "'${c.toChar()}'"
            else -> "código $c"
        }
    }
}

/** Entrada de `added_tokens` (nombre distinto al privado de Detokenizer para el visor internal). */
internal data class AddedTokenLocal(val id: Int, val content: String, val special: Boolean)

/** Tabla creciente id → bytes usada mientras se lee `model.vocab`. */
internal class TokenTable {
    var slots: Array<ByteArray?> = arrayOfNulls(1024)
    var maxId: Int = -1

    fun ensureCapacity(id: Int) {
        if (id < slots.size) return
        var n = slots.size
        while (n <= id) n *= 2
        slots = slots.copyOf(n)
    }

    fun set(id: Int, value: ByteArray) {
        require(id >= 0) { "Id de token negativo: $id" }
        ensureCapacity(id)
        slots[id] = value
        if (id > maxId) maxId = id
    }
}
