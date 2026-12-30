package com.tinyomni.app

import android.app.Application
import android.os.Debug
import android.os.Process
import android.util.Log
import com.tinyomni.app.data.ModelInstaller
import com.tinyomni.app.data.ModelStorage
import com.tinyomni.app.domain.InferenceMode
import com.tinyomni.app.inference.ImagePreprocess
import com.tinyomni.app.inference.ModelRuntime
import com.tinyomni.app.inference.OnnxRuntimeBackend
import com.tinyomni.app.inference.TinyOmniEngine
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch

/**
 * Dueña del motor ONNX durante toda la vida del proceso.
 *
 * Al abrir la app ([onCreate]) arranca en segundo plano la carga única: copiar el modelo si
 * falta → crear las 4 sesiones ONNX → inferencia corta de calentamiento → Listo. El ViewModel
 * y la pantalla solo observan el estado y usan el motor ya cargado, así que rotar la pantalla,
 * volver a la actividad o repetir consultas no vuelve a cargarlo.
 *
 * Al quedar Listo se registra en logcat el tiempo total (`t_load_ms`) y la memoria del
 * proceso (PSS) después del calentamiento.
 */
class TinyOmniApplication : Application() {

    private val appScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    lateinit var modelRuntime: ModelRuntime<TinyOmniEngine>
        private set

    /** Backend de inferencia real; reutiliza el motor compartido que ya está listo. */
    val backend: OnnxRuntimeBackend by lazy {
        OnnxRuntimeBackend(engineProvider = modelRuntime::awaitEngine)
    }

    override fun onCreate() {
        super.onCreate()
        val external = getExternalFilesDir(null)
            ?: error("getExternalFilesDir(null) devolvió null")
        val storage = ModelStorage.fromExternalFilesDir(external)
        val installer = ModelInstaller(this, storage)
        val runtime = ModelRuntime(
            scope = appScope,
            dispatcher = Dispatchers.IO,
            modelFilesReady = { installer.isReady() },
            prepareModel = { onProgress ->
                if (!installer.installIfNeeded(onProgress)) {
                    throw IllegalStateException("No se pudo preparar el modelo")
                }
            },
            createEngine = {
                TinyOmniEngine(storage.modelsDir, ModelStorage.DEFAULT_VARIANT, DEFAULT_THREADS)
            },
            warmUp = { engine -> warmUp(engine) },
            closeEngine = { engine -> engine.close() },
            logInfo = { message -> Log.i(TAG, message) },
            logError = { message, error -> Log.e(TAG, message, error) },
        )
        modelRuntime = runtime

        // Las pruebas instrumentadas avisan antes que no precarguen: ellas crean su propio
        // TinyOmniEngine y no deben duplicar ~1 GB de memoria ni competir por la CPU.
        if (System.getProperty(SKIP_PRELOAD_PROPERTY) == "true") {
            Log.i(TAG, "carga_omitida (pruebas instrumentadas)")
            return
        }

        Log.i(TAG, "carga_inicio pid=${Process.myPid()}")
        runtime.start()
        appScope.launch {
            runCatching { runtime.awaitReady() }
                .onSuccess { logPssAfterWarmUp() }
        }
    }

    /** Inferencia corta con una entrada fija: calienta pesos y páginas sin afectar consultas. */
    private suspend fun warmUp(engine: TinyOmniEngine): String {
        val t0 = System.nanoTime()
        val result = engine.run(
            mode = InferenceMode.DESCRIBIR,
            imageU8 = WARM_IMAGE,
            maxNewTokens = 1,
        )
        val ms = (System.nanoTime() - t0) / 1_000_000.0
        return "ok ms=${"%.0f".format(ms)} tokens=${result.tokens.size} texto=\"${result.text}\""
    }

    private fun logPssAfterWarmUp() {
        runCatching {
            val info = Debug.MemoryInfo()
            Debug.getMemoryInfo(info)
            val pssKb = info.totalPss
            Log.i(
                TAG,
                "memoria_tras_calentamiento pss_kb=$pssKb " +
                    "pss_mib=${"%.1f".format(pssKb / 1024.0)} pid=${Process.myPid()}",
            )
        }.onFailure { Log.w(TAG, "No se pudo leer la memoria del proceso", it) }
    }

    companion object {
        /** Propiedad de sistema que activa el runner de pruebas para omitir la precarga. */
        const val SKIP_PRELOAD_PROPERTY = "tinyomni.skipModelPreload"
        const val DEFAULT_THREADS = 4
        private const val TAG = "TinyOmniApplication"
        private val WARM_IMAGE = ByteArray(ImagePreprocess.PIXELS) { 127 }
    }
}
