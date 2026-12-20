package com.tinyomni.app.inference

import com.tinyomni.app.domain.InferenceMode
import org.json.JSONObject
import java.io.File

/** Plantilla y metadatos de un modo (`modes.<nombre>` de prompts.json). */
class ModePrompt(
    val name: String,
    val text: String,
    val positionsScheme: String,
    val inputIds: LongArray,
    val length: Int,
    /** Tramo [inicio, fin) de `input_ids` que ocupan los tokens de imagen. */
    val imagePadStart: Int,
    val imagePadEnd: Int,
    /** Tramo [inicio, fin) de `input_ids` que ocupan los tokens de audio; -1 si el modo no lleva audio. */
    val audioPadStart: Int,
    val audioPadEnd: Int,
    /** `position_ids` de la plantilla: 3 filas de longitud S. */
    val positionIds: Array<LongArray>,
    /** Posición del primer token generado (34 en Describir por M-RoPE; 725 en Preguntar). */
    val nextPosition: Int,
) {
    val hasAudio: Boolean get() = audioPadStart >= 0
    val imageTokens: Int get() = imagePadEnd - imagePadStart
    val audioTokens: Int get() = if (hasAudio) audioPadEnd - audioPadStart else 0

    fun mode(): InferenceMode = TinyOmniPrompts.modeFromName(name)
}

data class RepetitionStop(val ngram: Int, val count: Int)

data class GenerationConfig(
    val maxNewTokens: Int,
    /** Tamaño de bloque del prefill; 0 significa "de una vez" (equivalente a S). */
    val prefillChunk: Int,
    val repetitionStop: RepetitionStop?,
)

/** Contenido de `prompts.json` (v2, TinyOmni-ES 0.8B). */
class TinyOmniPrompts(
    val version: Int,
    val imageSize: Int,
    val imageTokens: Int,
    val sampleRate: Int,
    val audioSamples: Int,
    val audioTokens: Int,
    val eosTokenIds: Set<Int>,
    val generation: GenerationConfig,
    val modes: Map<String, ModePrompt>,
) {
    fun mode(name: String): ModePrompt =
        modes[name] ?: throw IllegalArgumentException("Modo desconocido en prompts.json: $name")

    fun mode(mode: InferenceMode): ModePrompt = mode(modeName(mode))

    companion object {
        const val MODE_DESCRIBIR = "describir"
        const val MODE_PREGUNTAR = "preguntar"

        fun modeName(mode: InferenceMode): String = when (mode) {
            InferenceMode.DESCRIBIR -> MODE_DESCRIBIR
            InferenceMode.PREGUNTAR -> MODE_PREGUNTAR
        }

        internal fun modeFromName(name: String): InferenceMode = when (name) {
            MODE_DESCRIBIR -> InferenceMode.DESCRIBIR
            MODE_PREGUNTAR -> InferenceMode.PREGUNTAR
            else -> throw IllegalArgumentException("Modo desconocido: $name")
        }

        fun load(file: File): TinyOmniPrompts = parse(file.readText(Charsets.UTF_8))

        fun parse(jsonText: String): TinyOmniPrompts {
            val root = JSONObject(jsonText)
            val eos = LinkedHashSet<Int>()
            val eosArr = root.getJSONArray("eos_token_ids")
            for (i in 0 until eosArr.length()) eos.add(eosArr.getInt(i))

            val genObj = root.optJSONObject("generation")
            val maxNew = genObj?.optInt("max_new_tokens", root.optInt("max_new_tokens", 64))
                ?: root.optInt("max_new_tokens", 64)
            val prefillChunk = genObj?.optInt("prefill_chunk", 0) ?: 0
            val rsObj = genObj?.optJSONObject("repetition_stop")
            val repetitionStop = if (rsObj != null) {
                RepetitionStop(rsObj.getInt("ngram"), rsObj.getInt("count"))
            } else {
                null
            }

            val modesObj = root.getJSONObject("modes")
            val modes = LinkedHashMap<String, ModePrompt>()
            val modeNames = modesObj.keys()
            while (modeNames.hasNext()) {
                val name = modeNames.next()
                modes[name] = parseMode(name, modesObj.getJSONObject(name))
            }

            return TinyOmniPrompts(
                version = root.optInt("version", 0),
                imageSize = root.getInt("image_size"),
                imageTokens = root.getInt("image_tokens"),
                sampleRate = root.getInt("sample_rate"),
                audioSamples = root.getInt("audio_samples"),
                audioTokens = root.getInt("audio_tokens"),
                eosTokenIds = eos,
                generation = GenerationConfig(maxNew, prefillChunk, repetitionStop),
                modes = modes,
            )
        }

        private fun parseMode(name: String, obj: JSONObject): ModePrompt {
            val inputIds = obj.getJSONArray("input_ids").let { arr ->
                LongArray(arr.length()) { arr.getLong(it) }
            }
            val length = obj.optInt("length", inputIds.size)
            val img = obj.getJSONArray("image_pad_span")
            val imgStart = img.getInt(0)
            val imgEnd = img.getInt(1)
            val audArr = obj.optJSONArray("audio_pad_span")
            val audStart = if (audArr != null) audArr.getInt(0) else -1
            val audEnd = if (audArr != null) audArr.getInt(1) else -1
            val posArr = obj.getJSONArray("position_ids")
            val positionIds = Array(posArr.length()) { t ->
                val row = posArr.getJSONArray(t)
                LongArray(row.length()) { row.getLong(it) }
            }
            return ModePrompt(
                name = name,
                text = obj.optString("text", ""),
                positionsScheme = obj.optString("positions_scheme", ""),
                inputIds = inputIds,
                length = length,
                imagePadStart = imgStart,
                imagePadEnd = imgEnd,
                audioPadStart = audStart,
                audioPadEnd = audEnd,
                positionIds = positionIds,
                nextPosition = obj.getInt("next_position"),
            )
        }
    }
}
