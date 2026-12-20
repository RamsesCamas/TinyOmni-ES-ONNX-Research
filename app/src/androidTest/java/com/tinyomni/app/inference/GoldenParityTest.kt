package com.tinyomni.app.inference

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.tinyomni.app.data.ModelStorage
import com.tinyomni.app.data.Npy
import com.tinyomni.app.domain.InferenceMode
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs

/**
 * Paridad de la app contra `golden/` (variante q4), en el emulador o en un teléfono real.
 *
 * Requisitos previos (los modelos NO se empaquetan en el APK de pruebas):
 *   adb push <modelo>/onnx/q4     /sdcard/Android/data/com.tinyomni.app/files/models/q4
 *   adb push <modelo>/prompts.json    /sdcard/Android/data/com.tinyomni.app/files/models/
 *   adb push <modelo>/tokenizer.json  /sdcard/Android/data/com.tinyomni.app/files/models/
 *
 * El test replica `check()` de `reference.py`:
 *  - `image_features`, `audio_features` e `inputs_embeds` dentro de las tolerancias de q4;
 *  - `position_ids` idénticos;
 *  - teacher forcing: se alimentan los tokens del golden y en cada paso de la traza (máx. 32)
 *    el argmax de `logits` debe coincidir; se perdona el segundo candidato solo si su margen
 *    en el golden era menor que `tie_margin` (0.5).
 * Se exige al menos `min_cases_ok` (4 de 5) casos OK. Además se registran (sin bloquear) la
 * generación greedy completa, el top-5 del primer paso, el texto y los tiempos.
 *
 * El resultado se escribe en `files/resultados/parity_q4_<fecha>.jsonl` (una fila por caso y
 * una fila final `summary`) y también en Logcat con la etiqueta `GoldenParityTest`.
 */
@RunWith(AndroidJUnit4::class)
class GoldenParityTest {

    private val tag = "GoldenParityTest"

    @Test
    fun paridad_dorada_q4_con_teacher_forcing() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val assets = instrumentation.context.assets
        val targetContext = instrumentation.targetContext

        val externalRoot = targetContext.getExternalFilesDir(null)
            ?: throw AssertionError("getExternalFilesDir(null) devolvió null en este dispositivo")
        val modelsDir = File(externalRoot, ModelStorage.DIR_NAME)
        val storage = ModelStorage(modelsDir)
        if (!storage.isVariantReady("q4")) {
            val missing = ArrayList<String>()
            ModelStorage.GRAPH_FILES.forEach {
                val f = File(storage.variantDir("q4"), it)
                if (!f.isFile) missing.add(f.absolutePath)
            }
            if (!storage.promptsFile().isFile) missing.add(storage.promptsFile().absolutePath)
            if (!storage.tokenizerFile().isFile) missing.add(storage.tokenizerFile().absolutePath)
            throw AssertionError(
                "El modelo q4 no está listo en ${modelsDir.absolutePath}. Faltan: $missing. " +
                    "Copia modelo/onnx/q4 a models/q4 y prompts.json y tokenizer.json a models/.",
            )
        }

        val tolerances = JSONObject(readAsset(assets, "golden/q4/tolerances.json"))
        val tolImage = tolerances.getDouble("image_features_max_abs")
        val tolAudio = tolerances.getDouble("audio_features_max_abs")
        val tolEmbeds = tolerances.getDouble("inputs_embeds_max_abs")
        val tieMargin = tolerances.getDouble("tie_margin")
        val parityTokens = tolerances.getInt("parity_tokens")
        val minCasesOk = tolerances.getInt("min_cases_ok")

        val cases = JSONArray(readAsset(assets, "golden/cases.json"))
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val resultsDir = File(externalRoot, "resultados").apply { mkdirs() }
        val resultFile = File(resultsDir, "parity_q4_$stamp.jsonl")
        Log.i(tag, "Inicio paridad q4; modelos=${modelsDir.absolutePath}; salida=${resultFile.absolutePath}")

        val engine = TinyOmniEngine(modelsDir, "q4", 4)
        val tLoadMs = engine.tLoadMs
        Log.i(tag, "Motor cargado en ${fmt(tLoadMs)} ms (ORT ${engine.env.version}, 4 hilos)")

        var nOk = 0
        val failures = ArrayList<String>()
        val rows = ArrayList<JSONObject>()
        val writer = resultFile.outputStream().bufferedWriter(Charsets.UTF_8)
        try {
            writer.write(
                JSONObject()
                    .put("type", "header")
                    .put("variant", "q4")
                    .put("threads", 4)
                    .put("onnxruntime", engine.env.version)
                    .put("t_load_ms", round3(tLoadMs))
                    .put("timestamp", stamp)
                    .put("device", deviceInfo(targetContext))
                    .put("process_peak_rss_kb_after_load", procStatusKb("VmHWM"))
                    .toString(),
            )
            writer.newLine()
            writer.flush()

            for (i in 0 until cases.length()) {
                val c = cases.getJSONObject(i)
                val id = c.getString("id")
                val modeName = c.getString("mode")
                val mode = when (modeName) {
                    TinyOmniPrompts.MODE_DESCRIBIR -> InferenceMode.DESCRIBIR
                    TinyOmniPrompts.MODE_PREGUNTAR -> InferenceMode.PREGUNTAR
                    else -> throw AssertionError("Modo desconocido en cases.json: $modeName")
                }

                val row = JSONObject()
                row.put("case", id)
                row.put("mode", modeName)
                try {
                    val inputsPrefix = "golden/inputs/$id"
                    val goldenPrefix = "golden/q4/$id"

                    val imageU8 = Npy.read(assets.open("$inputsPrefix/image_u8.npy")).asUint8()
                    val pcm: FloatArray? = if (mode == InferenceMode.PREGUNTAR) {
                        val npy = Npy.read(assets.open("$inputsPrefix/pcm.npy"))
                        check(npy.shape.contentEquals(intArrayOf(1, 160_000))) {
                            "pcm.npy de $id con forma inesperada: ${npy.shape.contentToString()}"
                        }
                        npy.asFloats()
                    } else {
                        null
                    }

                    Log.i(tag, "Caso $id ($modeName): inicio run()")
                    val tRun0 = System.nanoTime()
                    val r = engine.run(mode = mode, imageU8 = imageU8, pcm = pcm)
                    val wallRunMs = (System.nanoTime() - tRun0) / 1_000_000.0
                    Log.i(
                        tag,
                        "Caso $id: run() ${fmt(wallRunMs)} ms, ${r.tokens.size} tokens, " +
                            "motivo=${r.stopReason}, texto=\"${r.text}\"",
                    )

                    // --- Paridad numérica de las etapas ---
                    val gImage = Npy.read(assets.open("$goldenPrefix/image_features.npy")).asFloats()
                    val imageMaxAbs = maxAbsDiff(r.imageFeatures.data, gImage)
                    val imageOk = imageMaxAbs <= tolImage
                    row.put("image_max_abs", round6(imageMaxAbs))
                    row.put("image_tol", tolImage)
                    row.put("image_ok", imageOk)

                    var audioOk = true
                    if (pcm != null) {
                        val gAudio = Npy.read(assets.open("$goldenPrefix/audio_features.npy")).asFloats()
                        val audioMaxAbs = maxAbsDiff(r.audioFeatures!!.data, gAudio)
                        audioOk = audioMaxAbs <= tolAudio
                        row.put("audio_max_abs", round6(audioMaxAbs))
                        row.put("audio_tol", tolAudio)
                        row.put("audio_ok", audioOk)
                    }

                    val gPos = Npy.read(assets.open("$goldenPrefix/position_ids.npy")).asLongs()
                    val posEqual = r.positionIds.contentEquals(gPos)
                    row.put("position_ids_equal", posEqual)
                    row.put("position_ids_len", r.positionIds.size)

                    val gEmbeds = Npy.read(assets.open("$goldenPrefix/inputs_embeds.npy")).asFloats()
                    val embedsMaxAbs = maxAbsDiff(r.inputsEmbeds.data, gEmbeds)
                    val embedsOk = embedsMaxAbs <= tolEmbeds
                    row.put("embeds_max_abs", round6(embedsMaxAbs))
                    row.put("embeds_tol", tolEmbeds)
                    row.put("embeds_ok", embedsOk)

                    // --- Generación greedy contra el golden ---
                    val expected = JSONObject(readAsset(assets, "$goldenPrefix/expected.json"))
                    val expectedTokens = expected.getJSONArray("tokens").let { a ->
                        (0 until a.length()).map { a.getInt(it) }
                    }
                    val tokensEqual = r.tokens.take(parityTokens) == expectedTokens.take(parityTokens)
                    row.put("tokens_equal", tokensEqual)
                    row.put("tokens_generated", r.tokens.size)
                    row.put("tokens_expected", expectedTokens.size)
                    row.put("tokens", JSONArray(r.tokens))
                    row.put("tokens_expected_list", JSONArray(expectedTokens))

                    // --- Teacher forcing sobre trace_32 ---
                    val traceArr = expected.getJSONArray("trace_32")
                    val trace = (0 until traceArr.length()).map { k ->
                        val step = traceArr.getJSONArray(k)
                        Triple(step.getInt(0), step.getInt(1), step.getDouble(2))
                    }
                    val forced = expectedTokens.take(trace.size - 1)
                    val tForced0 = System.nanoTime()
                    val dev = engine.forcedArgmax(
                        inputsEmbeds = r.inputsEmbeds.data,
                        positionIds = r.positionIds,
                        nextPosition = r.nextPosition,
                        seqLen = r.seqLen,
                        forced = forced,
                    )
                    val forcedMs = (System.nanoTime() - tForced0) / 1_000_000.0
                    val steps = minOf(trace.size, dev.size)
                    var stepsOk = 0
                    val ties = ArrayList<Int>()
                    val forcedDetail = ArrayList<Int>()
                    for (k in 0 until steps) {
                        val (g1, g2, gm) = trace[k]
                        forcedDetail.add(dev[k])
                        if (dev[k] == g1) {
                            stepsOk++
                        } else if (dev[k] == g2 && gm < tieMargin) {
                            stepsOk++
                            ties.add(k)
                        }
                    }
                    val forcedOk = steps > 0 && stepsOk == steps && dev.size == trace.size
                    val tieAccepted = forcedOk && !tokensEqual
                    row.put("trace_len", trace.size)
                    row.put("forced_steps_ok", "$stepsOk/$steps")
                    row.put("forced_ties", JSONArray(ties))
                    row.put("forced_ok", forcedOk)
                    row.put("tie_accepted", tieAccepted)
                    row.put("forced_ms", round3(forcedMs))
                    row.put("dev_argmax", JSONArray(forcedDetail))
                    row.put("golden_trace", traceArr)

                    // --- Top-5 del primer paso (informativo, no bloquea) ---
                    val top5Dev = GreedyMath.topK(r.firstLogits, 5)
                    val top5Golden = expected.getJSONArray("top5_first_step").let { a ->
                        IntArray(a.length()) { a.getInt(it) }
                    }
                    val top5Equal = top5Dev.contentEquals(top5Golden)
                    row.put("top5_dev", JSONArray(top5Dev.toList()))
                    row.put("top5_golden", JSONArray(top5Golden.toList()))
                    row.put("top5_equal", top5Equal)
                    val goldenTop5Logits = expected.optJSONArray("top5_first_step_logits")
                    if (goldenTop5Logits != null) {
                        val devTop5Logits = ArrayList<Double>()
                        for (idx in top5Dev) devTop5Logits.add(round3(r.firstLogits[idx].toDouble()))
                        row.put("top5_dev_logits", JSONArray(devTop5Logits))
                        row.put("top5_golden_logits", goldenTop5Logits)
                    }

                    row.put("stop_reason", r.stopReason)
                    row.put("stop_reason_expected", expected.optString("stop_reason", ""))
                    row.put("text", r.text)
                    row.put("text_expected", expected.optString("text", ""))
                    row.put("text_equal", r.text == expected.optString("text", ""))
                    row.put("first_logits_len", r.firstLogits.size)

                    // --- Tiempos ---
                    row.put("t_image_ms", round3(r.timings.tImageMs))
                    if (r.timings.tAudioMs != null) row.put("t_audio_ms", round3(r.timings.tAudioMs!!))
                    row.put("t_embed_ms", round3(r.timings.tEmbedMs))
                    row.put("t_prefill_ms", round3(r.timings.tPrefillMs))
                    row.put("t_decode_ms", round3(r.timings.tDecodeMs))
                    row.put("prefill_tokens", r.timings.prefillTokens)
                    row.put("decode_tokens", r.timings.decodeTokens)
                    row.put("decode_tok_s", round3(r.timings.decodeTokPerSec))
                    row.put("t_total_ms", round3(r.timings.tTotalMs))
                    row.put("sim_wall_run_ms", round3(wallRunMs))
                    row.put("process_peak_rss_kb", procStatusKb("VmHWM"))
                    row.put("process_rss_kb", procStatusKb("VmRSS"))

                    val ok = imageOk && audioOk && posEqual && embedsOk && forcedOk
                    row.put("ok", ok)
                    if (ok) {
                        nOk++
                    } else {
                        failures.add(
                            "$id: imageOk=$imageOk(${fmt(imageMaxAbs)}<=${fmt(tolImage)}) audioOk=$audioOk " +
                                "pos=$posEqual embedsOk=$embedsOk(${fmt(embedsMaxAbs)}<=${fmt(tolEmbeds)}) " +
                                "forced=$stepsOk/$steps (tokens_equal=$tokensEqual top5_equal=$top5Equal)",
                        )
                    }
                } catch (e: Throwable) {
                    row.put("ok", false)
                    row.put("error", e.toString())
                    failures.add("$id: excepción ${e.javaClass.simpleName}: ${e.message}")
                    Log.e(tag, "Caso $id falló con excepción", e)
                }
                rows.add(row)
                writer.write(row.toString())
                writer.newLine()
                writer.flush()
                Log.i(
                    tag,
                    "Caso $id: ok=${row.optBoolean("ok")} image=${row.opt("image_max_abs")} " +
                        "embeds=${row.opt("embeds_max_abs")} forced=${row.opt("forced_steps_ok")} " +
                        "tokens_equal=${row.opt("tokens_equal")} top5_equal=${row.opt("top5_equal")}",
                )
            }

            val allOk = nOk >= minCasesOk
            val summary = JSONObject()
                .put("type", "summary")
                .put("variant", "q4")
                .put("threads", 4)
                .put("onnxruntime", engine.env.version)
                .put("t_load_ms", round3(tLoadMs))
                .put("timestamp", stamp)
                .put("cases_total", cases.length())
                .put("cases_ok", nOk)
                .put("min_cases_ok", minCasesOk)
                .put("passed", allOk)
                .put("failures", JSONArray(failures))
                .put("result_file", resultFile.absolutePath)
            writer.write(summary.toString())
            writer.newLine()
            writer.flush()
            Log.i(tag, "RESULTADO q4: $nOk/${cases.length()} casos OK (se requieren $minCasesOk) -> ${resultFile.absolutePath}")

            assertTrue(
                "Paridad q4 falló: $nOk/${cases.length()} casos OK (se requieren $minCasesOk). " +
                    "Fallos: ${failures.joinToString(" | ")}. Resultados en ${resultFile.absolutePath}",
                allOk,
            )
        } finally {
            runCatching { writer.close() }
            runCatching { engine.close() }
            Log.i(tag, "Fin paridad q4; resultados en ${resultFile.absolutePath}")
        }
    }

    private fun readAsset(assets: android.content.res.AssetManager, path: String): String =
        assets.open(path).use { it.readBytes().toString(Charsets.UTF_8) }

    private fun maxAbsDiff(a: FloatArray, b: FloatArray): Double {
        require(a.size == b.size) {
            "Tamaños distintos: app=${a.size} vs golden=${b.size}"
        }
        var m = 0.0
        for (i in a.indices) {
            val d = abs(a[i].toDouble() - b[i].toDouble())
            if (d > m) m = d
        }
        return m
    }

    private fun deviceInfo(context: Context): JSONObject {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val mi = ActivityManager.MemoryInfo()
        if (am != null) am.getMemoryInfo(mi)
        val rt = Runtime.getRuntime()
        return JSONObject()
            .put("manufacturer", Build.MANUFACTURER)
            .put("model", Build.MODEL)
            .put("device", Build.DEVICE)
            .put("hardware", Build.HARDWARE)
            .put("android_release", Build.VERSION.RELEASE)
            .put("sdk_int", Build.VERSION.SDK_INT)
            .put("abis", Build.SUPPORTED_ABIS.joinToString(","))
            .put("available_processors", rt.availableProcessors())
            .put("total_mem_mb", if (am != null) round3(mi.totalMem / 1e6) else JSONObject.NULL)
            .put("avail_mem_mb", if (am != null) round3(mi.availMem / 1e6) else JSONObject.NULL)
            .put("low_memory", if (am != null) mi.lowMemory else JSONObject.NULL)
            .put("java_max_mem_mb", round3(rt.maxMemory() / 1e6))
    }

    /** Lee un contador de `/proc/self/status` (VmHWM = pico RSS, VmRSS = RSS actual) en kB. */
    private fun procStatusKb(field: String): Long {
        return try {
            val statusFile = File("/proc/self/status")
            if (!statusFile.isFile) return -1L
            statusFile.bufferedReader().useLines { lines ->
                for (line in lines) {
                    if (line.startsWith("$field:")) {
                        val parts = line.substringAfter(':').trim().split(Regex("\\s+"))
                        return parts.firstOrNull()?.toLongOrNull() ?: -1L
                    }
                }
            }
            -1L
        } catch (_: Throwable) {
            -1L
        }
    }

    private fun round3(v: Double): Double = Math.round(v * 1000.0) / 1000.0
    private fun round6(v: Double): Double = Math.round(v * 1_000_000.0) / 1_000_000.0
    private fun fmt(v: Double): String = String.format(Locale.US, "%.6f", v)
}
