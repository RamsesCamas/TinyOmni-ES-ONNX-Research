package com.tinyomni.app.inference

import com.tinyomni.app.domain.InferenceMode
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

class TinyOmniPromptsTest {

    private fun mode(
        ids: List<Int>,
        positions: List<List<Int>>,
        imageSpan: List<Int>,
        audioSpan: List<Int>?,
        next: Int,
        scheme: String = "1d",
    ): JSONObject {
        val o = JSONObject()
        o.put("text", "texto de prueba")
        o.put("chat_template", "plantilla")
        o.put("positions_scheme", scheme)
        o.put("input_ids", JSONArray(ids))
        o.put("length", ids.size)
        if (imageSpan.isEmpty()) o.put("image_pad_span", JSONObject.NULL) else o.put("image_pad_span", JSONArray(imageSpan))
        if (audioSpan == null) o.put("audio_pad_span", JSONObject.NULL) else o.put("audio_pad_span", JSONArray(audioSpan))
        o.put("position_ids", JSONArray(positions.map { JSONArray(it) }))
        o.put("next_position", next)
        return o
    }

    private fun syntheticJson(): String {
        val sizes = listOf(3, 6)
        val root = JSONObject()
        root.put("version", 2)
        root.put("image_size", 448)
        root.put("image_layout", "NHWC uint8 RGB")
        root.put("image_tokens", 196)
        root.put("sample_rate", 16000)
        root.put("audio_samples", 160000)
        root.put("audio_tokens", 500)
        root.put("eos_token_ids", JSONArray(listOf(248046, 248044)))
        root.put("max_new_tokens", 64)
        val gen = JSONObject()
        gen.put("max_new_tokens", 48)
        gen.put("prefill_chunk", 4)
        gen.put("repetition_stop", JSONObject().put("ngram", 4).put("count", 3))
        root.put("generation", gen)
        val modes = JSONObject()
        modes.put(
            "describir",
            mode(
                ids = listOf(10, 11, 20, 21, 22, 12).map { if (it == 20) 248056 else it },
                positions = List(3) { t -> (0 until 6).map { it + t } },
                imageSpan = listOf(2, 5),
                audioSpan = null,
                next = 9,
                scheme = "mrope",
            ),
        )
        modes.put(
            "preguntar",
            mode(
                ids = listOf(1, 200, 201, 202, 203, 5),
                positions = listOf(List(6) { it }, List(6) { it }, List(6) { it }),
                imageSpan = listOf(3, 4),
                audioSpan = listOf(1, 3),
                next = 6,
            ),
        )
        root.put("modes", modes)
        // sizes no se usa: es solo para que el compilador no optimice listas de prueba.
        assertEquals(2, sizes.size)
        return root.toString()
    }

    @Test
    fun parsea_plantillas_generacion_y_eos() {
        val p = TinyOmniPrompts.parse(syntheticJson())
        assertEquals(2, p.version)
        assertEquals(448, p.imageSize)
        assertEquals(196, p.imageTokens)
        assertEquals(16000, p.sampleRate)
        assertEquals(160000, p.audioSamples)
        assertEquals(500, p.audioTokens)
        assertEquals(setOf(248046, 248044), p.eosTokenIds)
        assertEquals(48, p.generation.maxNewTokens)
        assertEquals(4, p.generation.prefillChunk)
        assertNotNull(p.generation.repetitionStop)
        assertEquals(4, p.generation.repetitionStop!!.ngram)
        assertEquals(3, p.generation.repetitionStop!!.count)

        val desc = p.mode("describir")
        assertEquals(6, desc.length)
        assertEquals(2, desc.imagePadStart)
        assertEquals(5, desc.imagePadEnd)
        assertEquals(3, desc.imageTokens)
        assertFalse(desc.hasAudio)
        assertEquals(-1, desc.audioPadStart)
        assertEquals(0, desc.audioTokens)
        assertEquals(9, desc.nextPosition)
        assertEquals("mrope", desc.positionsScheme)
        assertArrayEquals(longArrayOf(0, 1, 2, 3, 4, 5), desc.positionIds[0])
        assertArrayEquals(longArrayOf(2, 3, 4, 5, 6, 7), desc.positionIds[2])
        assertEquals(InferenceMode.DESCRIBIR, desc.mode())
        assertArrayEquals(longArrayOf(10, 11, 248056, 21, 22, 12), desc.inputIds)

        val preg = p.mode(InferenceMode.PREGUNTAR)
        assertTrue(preg.hasAudio)
        assertEquals(1, preg.audioPadStart)
        assertEquals(3, preg.audioPadEnd)
        assertEquals(2, preg.audioTokens)
        assertEquals(6, preg.nextPosition)
        assertEquals(InferenceMode.PREGUNTAR, preg.mode())
        assertNull(p.modes["otro"])
    }

    @Test
    fun genera_error_si_falta_un_modo_o_el_modo_es_desconocido() {
        val p = TinyOmniPrompts.parse(syntheticJson())
        try {
            p.mode("inexistente")
            throw AssertionError("Debió fallar con un modo desconocido")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message!!.contains("inexistente"))
        }
        val jsonSinGeneracion = JSONObject(syntheticJson()).also { it.remove("generation") }
        val p2 = TinyOmniPrompts.parse(jsonSinGeneracion.toString())
        assertEquals(64, p2.generation.maxNewTokens)
        assertEquals(0, p2.generation.prefillChunk)
        assertNull(p2.generation.repetitionStop)
    }

    @Test
    fun prompts_json_real_del_repositorio() {
        val file = findModeloFile("prompts.json")
        assumeTrue("prompts.json del repositorio no disponible; prueba omitida", file != null)
        val p = TinyOmniPrompts.load(file!!)
        assertEquals(2, p.version)
        assertEquals(setOf(248046, 248044), p.eosTokenIds)
        assertEquals(64, p.generation.maxNewTokens)
        assertEquals(256, p.generation.prefillChunk)
        assertEquals(RepetitionStop(4, 3), p.generation.repetitionStop)

        val d = p.mode(InferenceMode.DESCRIBIR)
        assertEquals(216, d.length)
        assertEquals(216, d.inputIds.size)
        assertEquals(4, d.imagePadStart)
        assertEquals(200, d.imagePadEnd)
        assertFalse(d.hasAudio)
        assertEquals(34, d.nextPosition)
        assertEquals(3, d.positionIds.size)
        assertTrue(d.positionIds.all { it.size == 216 })

        val q = p.mode(InferenceMode.PREGUNTAR)
        assertEquals(725, q.length)
        assertEquals(725, q.inputIds.size)
        assertEquals(1, q.audioPadStart)
        assertEquals(501, q.audioPadEnd)
        assertEquals(506, q.imagePadStart)
        assertEquals(702, q.imagePadEnd)
        assertEquals(725, q.nextPosition)
        assertArrayEquals(longArrayOf(0, 1, 2, 3, 4, 5), q.positionIds[0].copyOf(6))
        assertArrayEquals(q.positionIds[0], q.positionIds[2])
        assertEquals(160000, p.audioSamples)
        assertEquals(500, p.audioTokens)
        assertEquals(196, p.imageTokens)
        assertEquals(448, p.imageSize)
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
