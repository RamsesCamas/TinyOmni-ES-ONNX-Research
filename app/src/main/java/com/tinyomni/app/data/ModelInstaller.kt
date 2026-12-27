package com.tinyomni.app.data

import android.content.Context
import android.util.Log
import java.io.File
import java.io.IOException

/**
 * Copia el modelo q4 que va dentro del APK (`assets/models`) a la carpeta de la app la primera
 * vez que se abre. ONNX Runtime necesita leer los `.onnx` y `.onnx_data` como archivos en disco,
 * por eso no basta con tenerlos en assets.
 *
 * Si la copia se interrumpe no queda el marcador `.model_ready` y se vuelve a intentar completa.
 */
class ModelInstaller(
    private val context: Context,
    private val storage: ModelStorage,
) {
    private val marker = File(storage.modelsDir, READY_MARKER)

    fun isReady(): Boolean = marker.isFile && storage.isVariantReady()

    /** Copia lo necesario y devuelve true si el modelo quedó listo. */
    fun installIfNeeded(onProgress: (String) -> Unit = {}): Boolean {
        if (isReady()) return true

        val target = storage.modelsDir
        ensureDir(target)
        onProgress("Copiando datos del modelo…")
        copyAsset("$ASSET_DIR/${ModelStorage.PROMPTS_FILE}", storage.promptsFile())
        copyAsset("$ASSET_DIR/${ModelStorage.TOKENIZER_FILE}", storage.tokenizerFile())

        val variantDir = storage.variantDir()
        ensureDir(variantDir)
        for (name in ModelStorage.GRAPH_FILES) {
            onProgress("Copiando $name…")
            copyAsset("$ASSET_DIR/${ModelStorage.DEFAULT_VARIANT}/$name", File(variantDir, name))
        }

        if (!storage.isVariantReady()) return false
        marker.writeText("ok")
        Log.i(TAG, "Modelo copiado a ${storage.modelsDir.absolutePath}")
        return true
    }

    private fun ensureDir(dir: File) {
        if (!dir.isDirectory && !dir.mkdirs()) {
            throw IOException("No se pudo crear la carpeta ${dir.absolutePath}")
        }
    }

    private fun copyAsset(assetPath: String, dest: File) {
        val tmp = File(dest.parentFile, dest.name + ".tmp")
        try {
            context.assets.open(assetPath).use { input ->
                tmp.outputStream().buffered(BUFFER_BYTES).use { output ->
                    input.copyTo(output, BUFFER_BYTES)
                }
            }
            if (dest.exists() && !dest.delete()) {
                throw IOException("No se pudo reemplazar ${dest.name}")
            }
            if (!tmp.renameTo(dest)) {
                throw IOException("No se pudo mover ${dest.name} a su carpeta final")
            }
        } catch (t: Throwable) {
            tmp.delete()
            throw t
        }
    }

    companion object {
        private const val TAG = "ModelInstaller"
        private const val READY_MARKER = ".model_ready"
        private const val BUFFER_BYTES = 1 shl 20
        const val ASSET_DIR = "models"
    }
}
