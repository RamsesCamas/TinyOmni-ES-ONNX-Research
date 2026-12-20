package com.tinyomni.app.inference

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.tinyomni.app.data.ModelStorage
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Detokenizador real (`models/tokenizer.json`, ~18 MB) frente a `golden/detok_cases.json`
 * en el dispositivo: decodificación completa y streaming con `Utf8Stream` (caracteres UTF-8
 * partidos entre tokens, p. ej. «ñ» = 1624 + 109).
 */
@RunWith(AndroidJUnit4::class)
class DetokenizerDeviceTest {

    private val tag = "DetokenizerDeviceTest"

    @Test
    fun detokenizer_real_decodifica_los_casos_dorados() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val assets = instrumentation.context.assets
        val targetContext = instrumentation.targetContext
        val externalRoot = targetContext.getExternalFilesDir(null)
            ?: throw AssertionError("getExternalFilesDir(null) devolvió null")
        val modelsDir = File(externalRoot, ModelStorage.DIR_NAME)
        val tokenizerFile = File(modelsDir, ModelStorage.TOKENIZER_FILE)
        if (!tokenizerFile.isFile) {
            throw AssertionError(
                "Falta ${tokenizerFile.absolutePath}. Copia tokenizer.json a models/ antes de este test.",
            )
        }

        val detok = Detokenizer.fromTokenizerJson(tokenizerFile)
        val cases = JSONArray(assets.open("golden/detok_cases.json").use { it.readBytes().toString(Charsets.UTF_8) })
        assertEquals("Tamaño de tabla inesperado para tokenizer.json", 248077, detok.tableSize)
        // Tokens especiales: no aportan texto; tokens añadidos no especiales sí.
        assertEquals(0, detok.bytesOf(248046).size) // <|im_end|>
        assertEquals(0, detok.bytesOf(248044).size) // <|endoftext|>
        assertEquals(0, detok.bytesOf(248076).size) // <|audio_pad|>
        assertEquals("\u003cthink\u003e", detok.bytesOf(248068).toString(Charsets.UTF_8))
        assertEquals("", detok.decode(listOf(248046, 248044)))

        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val resultsDir = File(externalRoot, "resultados").apply { mkdirs() }
        val resultFile = File(resultsDir, "detok_device_$stamp.jsonl")
        var okCount = 0
        val failures = ArrayList<String>()
        resultFile.outputStream().bufferedWriter(Charsets.UTF_8).use { writer ->
            for (i in 0 until cases.length()) {
                val c = cases.getJSONObject(i)
                val ids = c.getJSONArray("ids").let { a -> (0 until a.length()).map { a.getInt(it) } }
                val expected = c.getString("text")
                val decodeOk = detok.decode(ids) == expected

                val stream = Utf8Stream()
                val out = StringBuilder()
                for (id in ids) out.append(stream.push(detok.bytesOf(id)))
                out.append(stream.flush())
                val streamOk = out.toString() == expected && !stream.hasPending

                val splitArr = c.optJSONArray("ids_que_parten_utf8")
                var splitOk = true
                if (splitArr != null) {
                    for (k in 0 until splitArr.length()) {
                        val alone = String(detok.bytesOf(splitArr.getInt(k)), Charsets.UTF_8)
                        if (!alone.contains('\uFFFD')) splitOk = false
                    }
                }
                val ok = decodeOk && streamOk && splitOk
                if (ok) okCount++ else {
                    failures.add(
                        "caso $i: decodeOk=$decodeOk streamOk=$streamOk splitOk=$splitOk " +
                            "esperado=\"$expected\" decode=\"${detok.decode(ids)}\" stream=\"$out\"",
                    )
                }
                val row = JSONObject()
                    .put("case_index", i)
                    .put("ids_count", ids.size)
                    .put("split_utf8_count", splitArr?.length() ?: 0)
                    .put("decode_ok", decodeOk)
                    .put("stream_ok", streamOk)
                    .put("split_tokens_ok", splitOk)
                    .put("ok", ok)
                    .put("text", expected)
                writer.write(row.toString())
                writer.newLine()
                writer.flush()
            }
            val summary = JSONObject()
                .put("type", "summary")
                .put("cases_total", cases.length())
                .put("cases_ok", okCount)
                .put("table_size", detok.tableSize)
                .put("tokenizer_bytes", tokenizerFile.length())
                .put("passed", okCount == cases.length())
                .put("failures", JSONArray(failures))
            writer.write(summary.toString())
            writer.newLine()
            writer.flush()
        }
        Log.i(tag, "Detokenizer: $okCount/${cases.length()} casos OK -> ${resultFile.absolutePath}")
        assertFalse("Fallos de detokenizador: $failures", okCount != cases.length())
        assertTrue(failures.isEmpty())
    }
}
