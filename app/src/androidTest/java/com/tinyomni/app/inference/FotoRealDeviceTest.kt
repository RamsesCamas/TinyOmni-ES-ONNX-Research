package com.tinyomni.app.inference

import android.app.ActivityManager
import android.content.Context
import android.graphics.BitmapFactory
import android.os.Build
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.tinyomni.app.data.ModelStorage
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

/**
 * Prueba con una foto real tomada con la cámara de la laptop (`foto_laptop_2.jpg`,
 * 640×480) y una pregunta en audio (`pregunta_2.wav`, 16 kHz mono 16 bits, "¿Qué objetos
 * tiene en las manos?").
 *
 * A diferencia de `GoldenParityTest`, que usa los .npy ya preprocesados, esta prueba pasa
 * por el preproceso real de la app (`ImagePreprocess.bitmapToNhwc` sobre el JPEG y
 * `AudioPcm.fromWavBytes` sobre el WAV) y corre el motor q4 completo en Describir y
 * Preguntar. Las respuestas de referencia están en `reales/expected.json`: las de la PC
 * (`reference.py`) y las que dio `telefono.py` en el emulador el 19/12.
 *
 * El resultado se escribe en `files/resultados/fotos_reales_<fecha>.jsonl` y en Logcat
 * con la etiqueta `FotoRealDeviceTest`.
 */
@RunWith(AndroidJUnit4::class)
class FotoRealDeviceTest {

    private val tag = "FotoRealDeviceTest"

    @Test
    fun foto_real_camara_laptop_q4() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val assets = instrumentation.context.assets
        val targetContext = instrumentation.targetContext

        val externalRoot = targetContext.getExternalFilesDir(null)
            ?: throw AssertionError("getExternalFilesDir(null) devolvió null en este dispositivo")
        val modelsDir = File(externalRoot, ModelStorage.DIR_NAME)
        val storage = ModelStorage(modelsDir)
        if (!storage.isVariantReady("q4")) {
            throw AssertionError(
                "El modelo q4 no está listo en ${modelsDir.absolutePath}. " +
                    "Copia modelo/onnx/q4 a models/q4 y prompts.json y tokenizer.json a models/.",
            )
        }

        val expected = JSONObject(readAsset(assets, "reales/expected.json"))
        val refPc = expected.getJSONObject("reference_pc")
        val refTel = expected.getJSONObject("reference_telefono_py")
        val photoName = expected.getString("photo")
        val wavName = expected.getString("wav")
        val question = expected.getString("question")

        // --- Preproceso real de la app sobre la foto JPEG y el WAV ---
        val bitmap = assets.open("reales/$photoName").use { BitmapFactory.decodeStream(it) }
            ?: throw AssertionError("No se pudo decodificar reales/$photoName")
        val imageW = bitmap.width
        val imageH = bitmap.height
        val imageU8 = ImagePreprocess.bitmapToNhwc(bitmap)
        bitmap.recycle()
        val pcm = AudioPcm.fromWavBytes(assets.open("reales/$wavName").use { it.readBytes() })

        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val resultsDir = File(externalRoot, "resultados").apply { mkdirs() }
        val resultFile = File(resultsDir, "fotos_reales_$stamp.jsonl")
        Log.i(
            tag,
            "Inicio foto real: $photoName (${imageW}x${imageH}) + $wavName; " +
                "modelos=${modelsDir.absolutePath}; salida=${resultFile.absolutePath}",
        )

        val engine = TinyOmniEngine(modelsDir, "q4", 4)
        val tLoadMs = engine.tLoadMs
        Log.i(tag, "Motor cargado en ${fmt(tLoadMs)} ms (ORT ${engine.env.version}, 4 hilos)")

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
                    .put("photo", photoName)
                    .put("photo_width", imageW)
                    .put("photo_height", imageH)
                    .put("photo_sha256", sha256(assets.open("reales/$photoName")))
                    .put("wav", wavName)
                    .put("question", question)
                    .put("image_u8_len", imageU8.size)
                    .put("pcm_samples", pcm.size)
                    .put("device", deviceInfo(targetContext))
                    .toString(),
            )
            writer.newLine()
            writer.flush()

            var allOk = true
            for ((modeName, mode) in listOf(
                "describir" to InferenceMode.DESCRIBIR,
                "preguntar" to InferenceMode.PREGUNTAR,
            )) {
                val row = JSONObject()
                row.put("type", "case")
                row.put("case", modeName)
                row.put("mode", modeName)
                try {
                    Log.i(tag, "Caso $modeName ($photoName): inicio run()")
                    val t0 = System.nanoTime()
                    val r = engine.run(
                        mode = mode,
                        imageU8 = imageU8,
                        pcm = if (mode == InferenceMode.PREGUNTAR) pcm else null,
                    )
                    val wallMs = (System.nanoTime() - t0) / 1_000_000.0
                    val pcText = refPc.getString(modeName)
                    val telText = refTel.getString(modeName)
                    val textOk = r.text.isNotBlank() && r.tokens.isNotEmpty()
                    row.put("text", r.text)
                    row.put("text_pc", pcText)
                    row.put("text_telefono_py", telText)
                    row.put("text_equal_pc", r.text == pcText)
                    row.put("text_equal_telefono_py", r.text == telText)
                    row.put("tokens", JSONArray(r.tokens))
                    row.put("stop_reason", r.stopReason)
                    row.put("t_image_ms", round3(r.timings.tImageMs))
                    if (r.timings.tAudioMs != null) row.put("t_audio_ms", round3(r.timings.tAudioMs!!))
                    row.put("t_embed_ms", round3(r.timings.tEmbedMs))
                    row.put("t_prefill_ms", round3(r.timings.tPrefillMs))
                    row.put("t_decode_ms", round3(r.timings.tDecodeMs))
                    row.put("prefill_tokens", r.timings.prefillTokens)
                    row.put("decode_tokens", r.timings.decodeTokens)
                    row.put("decode_tok_s", round3(r.timings.decodeTokPerSec))
                    row.put("t_total_ms", round3(r.timings.tTotalMs))
                    row.put("sim_wall_run_ms", round3(wallMs))
                    row.put("process_peak_rss_kb", procStatusKb("VmHWM"))
                    row.put("ok", textOk)
                    if (!textOk) allOk = false
                    Log.i(
                        tag,
                        "Caso $modeName: texto=\"${r.text}\" (igual_pc=${r.text == pcText}, " +
                            "igual_telefono_py=${r.text == telText}) tokens=${r.tokens.size} " +
                            "parada=${r.stopReason} total=${fmt(r.timings.tTotalMs)} ms " +
                            "decode=${fmt(r.timings.decodeTokPerSec)} tok/s ok=$textOk",
                    )
                } catch (e: Throwable) {
                    row.put("ok", false)
                    row.put("error", e.toString())
                    allOk = false
                    Log.e(tag, "Caso $modeName falló con excepción", e)
                }
                writer.write(row.toString())
                writer.newLine()
                writer.flush()
            }

            val summary = JSONObject()
                .put("type", "summary")
                .put("variant", "q4")
                .put("threads", 4)
                .put("onnxruntime", engine.env.version)
                .put("t_load_ms", round3(tLoadMs))
                .put("timestamp", stamp)
                .put("photo", photoName)
                .put("wav", wavName)
                .put("question", question)
                .put("passed", allOk)
                .put("result_file", resultFile.absolutePath)
            writer.write(summary.toString())
            writer.newLine()
            writer.flush()
            Log.i(tag, "RESULTADO foto real: ${if (allOk) "OK" else "FALLO"} -> ${resultFile.absolutePath}")
            assertTrue("La foto real no produjo texto en algún modo; ver ${resultFile.absolutePath}", allOk)
        } finally {
            runCatching { writer.close() }
            runCatching { engine.close() }
            Log.i(tag, "Fin foto real; resultados en ${resultFile.absolutePath}")
        }
    }

    private fun readAsset(assets: android.content.res.AssetManager, path: String): String =
        assets.open(path).use { it.readBytes().toString(Charsets.UTF_8) }

    private fun sha256(input: java.io.InputStream): String {
        val md = java.security.MessageDigest.getInstance("SHA-256")
        input.use { stream ->
            val buf = ByteArray(8192)
            while (true) {
                val n = stream.read(buf)
                if (n <= 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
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
    private fun fmt(v: Double): String = String.format(Locale.US, "%.3f", v)
}
