package com.tinyomni.app.inference

import org.json.JSONArray
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

class DetokenizerTest {

    private data class DetokCase(val ids: List<Int>, val text: String, val splitIds: List<Int>)

    private fun loadCases(): List<DetokCase> {
        val raw = javaClass.getResourceAsStream("/detok_cases.json")!!.readBytes().toString(Charsets.UTF_8)
        val arr = JSONArray(raw)
        return (0 until arr.length()).map { i ->
            val o = arr.getJSONObject(i)
            val ids = o.getJSONArray("ids").let { a -> (0 until a.length()).map { a.getInt(it) } }
            val splitArr = o.optJSONArray("ids_que_parten_utf8")
            val split = if (splitArr != null) (0 until splitArr.length()).map { splitArr.getInt(it) } else emptyList()
            DetokCase(ids, o.getString("text"), split)
        }
    }

    private fun fixtureDetokenizer(): Detokenizer {
        val json = javaClass.getResourceAsStream("/detok_fixture_tokenizer.json")!!
            .readBytes().toString(Charsets.UTF_8)
        return Detokenizer.fromTokenizerJson(json)
    }

    @Test
    fun decode_y_streaming_coinciden_con_los_casos_dorados() {
        val detok = fixtureDetokenizer()
        val cases = loadCases()
        assertTrue(cases.size >= 10)

        for (case in cases) {
            assertEquals("decode de ${case.ids}", case.text, detok.decode(case.ids))

            val stream = Utf8Stream()
            val out = StringBuilder()
            for (id in case.ids) out.append(stream.push(detok.bytesOf(id)))
            out.append(stream.flush())
            assertEquals("streaming de ${case.ids}", case.text, out.toString())
            assertFalse("pendiente tras flush en ${case.ids}", stream.hasPending)
        }
    }

    @Test
    fun los_tokens_que_parten_utf8_no_son_utf8_validos_por_si_solos() {
        val detok = fixtureDetokenizer()
        var splitCases = 0
        for (case in loadCases()) {
            if (case.splitIds.isEmpty()) continue
            splitCases++
            for (id in case.splitIds) {
                val alone = String(detok.bytesOf(id), Charsets.UTF_8)
                assertTrue("El token $id debería partir un carácter UTF-8", alone.contains('\uFFFD'))
            }
            val stream = Utf8Stream()
            val out = StringBuilder()
            for (id in case.ids) out.append(stream.push(detok.bytesOf(id)))
            out.append(stream.flush())
            assertEquals(case.text, out.toString())
        }
        assertTrue("detok_cases.json debería traer casos con tokens que parten UTF-8", splitCases >= 2)
    }

    @Test
    fun especiales_relleno_y_agregados_no_especiales() {
        val detok = fixtureDetokenizer()
        // Especiales: no producen texto.
        assertEquals(0, detok.bytesOf(248046).size) // <|im_end|>
        assertEquals(0, detok.bytesOf(248070).size) // <|audio_start|>
        assertEquals(0, detok.bytesOf(248076).size) // <|audio_pad|>
        // Añadido no especial: su contenido UTF-8 tal cual.
        assertEquals("\u003cthink\u003e", detok.bytesOf(248068).toString(Charsets.UTF_8))
        assertEquals("</tool_response>", detok.bytesOf(248067).toString(Charsets.UTF_8))
        // Relleno del vocabulario y fuera de rango: bytes vacíos.
        assertEquals(0, detok.bytesOf(248200).size)
        assertEquals(0, detok.bytesOf(-1).size)
        assertEquals(0, detok.bytesOf(999_999).size)
        assertEquals("", detok.decode(listOf(248046)))
        // 1624 = " Ã" (espacio + 0xC3) y 109 = "±" (0xB1): juntos forman " ñ".
        assertEquals(" ñ", detok.decode(listOf(1624, 109)))
        // Y en streaming, el primer token no emite todavía la ñ.
        val s = Utf8Stream()
        assertEquals(" ", s.push(detok.bytesOf(1624)))
        assertEquals("ñ", s.push(detok.bytesOf(109)))
        assertEquals("", s.flush())
    }

    @Test
    fun utf8_stream_buffers_multibyte() {
        val s = Utf8Stream()
        // ñ = C3 B1
        assertEquals("", s.push(byteArrayOf(0xC3.toByte())))
        assertTrue(s.hasPending)
        assertEquals("ñ", s.push(byteArrayOf(0xB1.toByte())))
        assertFalse(s.hasPending)
        // € = E2 82 AC
        assertEquals("", s.push(byteArrayOf(0xE2.toByte())))
        assertEquals("", s.push(byteArrayOf(0x82.toByte())))
        assertEquals("€", s.push(byteArrayOf(0xAC.toByte())))
        // 😀 = F0 9F 98 80
        assertEquals("", s.push(byteArrayOf(0xF0.toByte(), 0x9F.toByte(), 0x98.toByte())))
        assertEquals("😀", s.push(byteArrayOf(0x80.toByte())))
        // Texto + inicio de carácter incompleto: se emite solo lo completo.
        assertEquals("hola", s.push(byteArrayOf('h'.code.toByte(), 'o'.code.toByte(), 'l'.code.toByte(), 'a'.code.toByte(), 0xC3.toByte())))
        assertEquals("ñ", s.push(byteArrayOf(0xB1.toByte())))
        assertEquals("", s.flush())
    }

    @Test
    fun utf8_stream_flush_descarta_pendiente_incompleto() {
        val s = Utf8Stream()
        assertEquals("", s.push(byteArrayOf(0xE2.toByte(), 0x82.toByte())))
        assertEquals("\uFFFD", s.flush())
        assertFalse(s.hasPending)
        assertEquals("", s.flush())
    }

    @Test
    fun tokenizer_completo_del_repositorio() {
        val tokenizer = findModeloFile("tokenizer.json")
        assumeTrue("tokenizer.json del repositorio no disponible; prueba omitida", tokenizer != null)
        val detok = Detokenizer.fromTokenizerJson(tokenizer!!)
        val cases = loadCases()
        for (case in cases) {
            assertEquals(case.text, detok.decode(case.ids))
            val stream = Utf8Stream()
            val out = StringBuilder()
            for (id in case.ids) out.append(stream.push(detok.bytesOf(id)))
            out.append(stream.flush())
            assertEquals(case.text, out.toString())
        }
        assertEquals(248077, detok.tableSize) // hasta <|audio_pad|> (248076)
        assertEquals("\u003cthink\u003e", detok.bytesOf(248068).toString(Charsets.UTF_8))
        assertEquals(0, detok.bytesOf(248200).size)
        assertEquals(0, detok.bytesOf(248044).size)
    }

    private fun findModeloFile(name: String): File? {
        var dir: File? = File(System.getProperty("user.dir") ?: ".").absoluteFile
        repeat(5) {
            val candidate = File(dir, "TinyOmni-ES_pasantia_Santaella/modelo/$name")
            if (candidate.isFile) return candidate
            dir = dir?.parentFile
        }
        return null
    }
}
