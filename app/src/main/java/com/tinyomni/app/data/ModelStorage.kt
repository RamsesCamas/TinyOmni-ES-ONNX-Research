package com.tinyomni.app.data

import java.io.File

/**
 * Rutas de los archivos del modelo en el teléfono.
 * En desarrollo viven en getExternalFilesDir("models") y se copian con adb push:
 *   models/q4/ (cada .onnx con su .onnx_data), models/prompts.json, models/tokenizer.json
 */
class ModelStorage(private val modelsDir: File) {

    fun variantDir(variant: String = DEFAULT_VARIANT): File = File(modelsDir, variant)

    fun promptsFile(): File = File(modelsDir, PROMPTS_FILE)

    fun tokenizerFile(): File = File(modelsDir, TOKENIZER_FILE)

    /** Comprueba que estén los 4 grafos con sus pesos externos y los dos JSON. */
    fun isVariantReady(variant: String = DEFAULT_VARIANT): Boolean {
        val dir = variantDir(variant)
        val graphsOk = GRAPH_FILES.all { File(dir, it).isFile }
        return graphsOk && promptsFile().isFile && tokenizerFile().isFile
    }

    companion object {
        const val DIR_NAME = "models"
        const val DEFAULT_VARIANT = "q4"
        const val PROMPTS_FILE = "prompts.json"
        const val TOKENIZER_FILE = "tokenizer.json"

        val GRAPH_FILES = listOf(
            "image_encoder.onnx",
            "image_encoder.onnx_data",
            "audio_encoder.onnx",
            "audio_encoder.onnx_data",
            "embed_tokens.onnx",
            "embed_tokens.onnx_data",
            "decoder.onnx",
            "decoder.onnx_data",
        )

        /** Equivale a ModelStorage(context.getExternalFilesDir("models")!!). */
        fun fromExternalFilesDir(externalFilesDir: File): ModelStorage =
            ModelStorage(File(externalFilesDir, DIR_NAME))
    }
}
