package com.tinyomni.app.inference

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OnnxTensorLike
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtLoggingLevel
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import com.tinyomni.app.domain.InferenceMode
import kotlinx.coroutines.CancellationException
import java.io.File
import java.nio.ByteBuffer
import java.nio.FloatBuffer
import java.nio.LongBuffer

/** Tensor float32 en memoria de Kotlin (copia propia; no depende de la memoria nativa de ORT). */
class FloatTensor(val shape: LongArray, val data: FloatArray) {
    val size: Int get() = data.size
}

/** Resultado del bucle greedy de `generate()`. */
class GenerationOutput(
    val tokens: List<Int>,
    val firstLogits: FloatArray,
    val stopReason: String,
    val trace: List<GenerationTraceStep>,
    val prefillTokens: Int,
    val tPrefillMs: Double,
    val tDecodeMs: Double,
    val decodeTokens: Int,
    val decodeTokPerSec: Double,
)

/** Plantilla ya ensamblada: embeddings de entrada, `position_ids` [3][S] aplanado y S. */
class Assembly(
    val inputsEmbeds: FloatArray,
    val positionIds: LongArray,
    val nextPosition: Int,
    val seqLen: Int,
)

/** Tiempos por etapa con las mismas fronteras que `reference.py` (en milisegundos). */
data class RunTimings(
    val tImageMs: Double,
    val tAudioMs: Double?,
    val tEmbedMs: Double,
    val tPrefillMs: Double,
    val tDecodeMs: Double,
    val tTotalMs: Double,
    val prefillTokens: Int,
    val decodeTokens: Int,
    val decodeTokPerSec: Double,
    val stopReason: String,
) {
    fun asMap(): LinkedHashMap<String, Any> {
        val m = LinkedHashMap<String, Any>()
        m["t_image_ms"] = tImageMs
        if (tAudioMs != null) m["t_audio_ms"] = tAudioMs
        m["t_embed_ms"] = tEmbedMs
        m["t_prefill_ms"] = tPrefillMs
        m["prefill_tokens"] = prefillTokens
        m["decode_tokens"] = decodeTokens
        m["decode_tok_s"] = decodeTokPerSec
        m["stop_reason"] = stopReason
        m["t_total_ms"] = tTotalMs
        return m
    }
}

/** Resultado completo de una consulta (equivale al diccionario que devuelve `TinyOmni.run`). */
class EngineRunResult(
    val tokens: List<Int>,
    val text: String,
    val firstLogits: FloatArray,
    val imageFeatures: FloatTensor,
    val audioFeatures: FloatTensor?,
    val inputsEmbeds: FloatTensor,
    /** `position_ids` [3][S] aplanado (fila 0, fila 1, fila 2). */
    val positionIds: LongArray,
    val positionIdsShape: LongArray,
    val nextPosition: Int,
    val seqLen: Int,
    val timings: RunTimings,
    val stopReason: String,
    val trace: List<GenerationTraceStep>,
)

/**
 * Motor TinyOmni-ES sobre ONNX Runtime (Java API de `onnxruntime-android`), con las 4 sesiones,
 * el ensamblado de la plantilla, el prefill por bloques y el bucle greedy de `reference.py`.
 *
 * Los tensores `present_*` de una ejecución del decoder se pasan como `past_*` de la siguiente
 * sin copiarlos a arreglos de Kotlin (trampa 13). El `Result` anterior se cierra justo después
 * de que el nuevo `run` termine, porque sus tensores ya se consumieron como `past_*`.
 *
 * No es seguro llamar a `run()`/`generate()` en paralelo sobre la misma instancia; se serializa
 * desde [OnnxRuntimeBackend]. El [OrtEnvironment] es el singleton del proceso y no se cierra.
 */
class TinyOmniEngine(
    val modelsDir: File,
    val variant: String = "q4",
    val threads: Int = 4,
) : AutoCloseable {

    val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    val prompts: TinyOmniPrompts = TinyOmniPrompts.load(File(modelsDir, "prompts.json"))
    val detokenizer: Detokenizer = Detokenizer.fromTokenizerJson(File(modelsDir, "tokenizer.json"))

    /** Tiempo de creación de las 4 sesiones (ms), como `t_load_ms` de `reference.py`. */
    val tLoadMs: Double

    private val options: OrtSession.SessionOptions
    private val imageSession: OrtSession
    private val audioSession: OrtSession
    private val embedSession: OrtSession
    private val decoderSession: OrtSession

    /** Formas de los `past_*` en cero (48 estados): KV `[1,2,0,256]`, conv y recurrent. */
    private val pastShapes: List<Pair<String, LongArray>>
    /** `past_*` → `present_*` (48 pares). */
    private val presentToPast: List<Pair<String, String>>
    private val hasNextToken: Boolean

    @Volatile
    private var closed = false

    private class LoadedSessions(
        val image: OrtSession,
        val audio: OrtSession,
        val embed: OrtSession,
        val decoder: OrtSession,
    )

    private data class DecoderMeta(
        val pastShapes: List<Pair<String, LongArray>>,
        val presentToPast: List<Pair<String, String>>,
        val hasNextToken: Boolean,
    )

    init {
        val variantDir = File(modelsDir, variant)
        require(variantDir.isDirectory) { "No existe la carpeta de modelos: ${variantDir.absolutePath}" }
        require(prompts.modes.isNotEmpty()) { "prompts.json no define modos" }

        val t0 = nowMs()
        options = OrtSession.SessionOptions()
        val loaded = try {
            options.setIntraOpNumThreads(threads)
            options.setInterOpNumThreads(1)
            options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            options.setSessionLogLevel(OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR)
            loadSessions(variantDir, options)
        } catch (e: Throwable) {
            runCatching { options.close() }
            throw e
        }
        imageSession = loaded.image
        audioSession = loaded.audio
        embedSession = loaded.embed
        decoderSession = loaded.decoder
        val meta = try {
            inspectDecoder(decoderSession)
        } catch (e: Throwable) {
            loaded.closeAll()
            runCatching { options.close() }
            throw e
        }
        pastShapes = meta.pastShapes
        presentToPast = meta.presentToPast
        hasNextToken = meta.hasNextToken
        tLoadMs = nowMs() - t0
    }

    private fun loadSessions(variantDir: File, opts: OrtSession.SessionOptions): LoadedSessions {
        val opened = ArrayList<OrtSession>(4)
        try {
            fun open(name: String): OrtSession {
                val file = File(variantDir, "$name.onnx")
                require(file.isFile) { "Falta el grafo: ${file.absolutePath}" }
                // Desde la ruta del archivo: así ORT encuentra el .onnx_data de al lado.
                return env.createSession(file.absolutePath, opts).also { opened.add(it) }
            }
            val image = open("image_encoder")
            val audio = open("audio_encoder")
            val embed = open("embed_tokens")
            val decoder = open("decoder")
            return LoadedSessions(image, audio, embed, decoder)
        } catch (e: Throwable) {
            for (i in opened.indices.reversed()) runCatching { opened[i].close() }
            throw e
        }
    }

    private fun LoadedSessions.closeAll() {
        runCatching { decoder.close() }
        runCatching { embed.close() }
        runCatching { audio.close() }
        runCatching { image.close() }
    }

    private fun inspectDecoder(session: OrtSession): DecoderMeta {
        val inputShapes = HashMap<String, LongArray>()
        for ((name, node) in session.inputInfo) {
            val info = node.info as? TensorInfo ?: continue
            val raw = info.shape
            // En la API Java las dimensiones simbólicas llegan como -1 (batch_size, past_sequence_length).
            // Igual que reference.py: batch_size → 1 y cualquier otra simbólica → 0.
            val shape = LongArray(raw.size) { i ->
                val d = raw[i]
                when {
                    d > 0 -> d
                    i == 0 -> 1L
                    else -> 0L
                }
            }
            inputShapes[name] = shape
        }
        for (required in listOf("inputs_embeds", "attention_mask", "position_ids")) {
            require(required in inputShapes) { "El decoder no declara la entrada '$required'" }
        }
        val past = inputShapes.filterKeys { it.startsWith("past_") }.map { it.key to it.value }
        require(past.isNotEmpty()) { "El decoder no declara estados past_*" }

        val outputNames = session.outputNames
        require("logits" in outputNames) { "El decoder no declara la salida 'logits'" }
        val pairs = ArrayList<Pair<String, String>>(past.size)
        for (outName in outputNames) {
            if (!outName.startsWith("present")) continue
            val pastName = when {
                outName.startsWith("present_conv.") -> "past_conv." + outName.substringAfter('.')
                outName.startsWith("present_recurrent.") -> "past_recurrent." + outName.substringAfter('.')
                outName.startsWith("present.") -> "past_key_values." + outName.substringAfter('.')
                else -> throw IllegalStateException("Salida present_* desconocida: $outName")
            }
            require(pastName in inputShapes) {
                "La salida '$outName' no tiene entrada past_* correspondiente ('$pastName')"
            }
            pairs.add(pastName to outName)
        }
        require(pairs.size == past.size) {
            "Estados del decoder incompletos: ${past.size} entradas past_* y ${pairs.size} salidas present_*"
        }
        return DecoderMeta(past, pairs, "next_token" in outputNames)
    }

    // -----------------------------------------------------------------------------------------
    // Etapas
    // -----------------------------------------------------------------------------------------

    /** `image` uint8 [1,448,448,3] NHWC RGB → `image_features` float32 [196,1024]. */
    fun imageFeatures(imageU8: ByteArray): FloatTensor {
        val size = prompts.imageSize
        require(imageU8.size == size * size * 3) {
            "La imagen debe ser uint8 [1,$size,$size,3] ($size*$size*3 bytes); llegaron ${imageU8.size}"
        }
        val input = OnnxTensor.createTensor(
            env,
            ByteBuffer.wrap(imageU8),
            longArrayOf(1, size.toLong(), size.toLong(), 3),
            OnnxJavaType.UINT8,
        )
        try {
            imageSession.run(mapOf("image" to input)).use { res ->
                val data = readFloatOutput(res, "image_features")
                require(data.size == prompts.imageTokens * EMBED_DIM) {
                    "image_features con ${data.size} valores; se esperaban ${prompts.imageTokens} x $EMBED_DIM"
                }
                return FloatTensor(
                    longArrayOf(prompts.imageTokens.toLong(), EMBED_DIM.toLong()),
                    data,
                )
            }
        } finally {
            input.close()
        }
    }

    /** `pcm` float32 [audio_samples] en [-1,1] → `audio_features` float32 [1,500,1024]. */
    fun audioFeatures(pcm: FloatArray): FloatTensor {
        require(pcm.size == prompts.audioSamples) {
            "El audio debe tener ${prompts.audioSamples} muestras (ventana fija de 10 s); llegaron ${pcm.size}"
        }
        val input = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(pcm),
            longArrayOf(1, prompts.audioSamples.toLong()),
        )
        try {
            audioSession.run(mapOf("pcm" to input)).use { res ->
                val data = readFloatOutput(res, "audio_features")
                require(data.size == prompts.audioTokens * EMBED_DIM) {
                    "audio_features con ${data.size} valores; se esperaban ${prompts.audioTokens} x $EMBED_DIM"
                }
                return FloatTensor(
                    longArrayOf(1, prompts.audioTokens.toLong(), EMBED_DIM.toLong()),
                    data,
                )
            }
        } finally {
            input.close()
        }
    }

    /** `embed_tokens(input_ids=[ids])` → float32 [N,1024] aplanado. */
    fun embed(ids: LongArray): FloatArray {
        require(ids.isNotEmpty()) { "embed necesita al menos un id" }
        val input = OnnxTensor.createTensor(
            env,
            LongBuffer.wrap(ids),
            longArrayOf(1, ids.size.toLong()),
        )
        try {
            embedSession.run(mapOf("input_ids" to input)).use { res ->
                val data = readFloatOutput(res, "inputs_embeds")
                require(data.size == ids.size * EMBED_DIM) {
                    "inputs_embeds con ${data.size} valores; se esperaban ${ids.size} x $EMBED_DIM"
                }
                return data
            }
        } finally {
            input.close()
        }
    }

    /**
     * Embeddings de la plantilla con las filas de los placeholders reemplazadas por las
     * características de imagen (y audio en Preguntar). `inputs_embeds` resultante es [S,1024].
     */
    fun assemble(
        mode: InferenceMode,
        imageFeatures: FloatTensor,
        audioFeatures: FloatTensor? = null,
    ): Assembly {
        val p = prompts.mode(mode)
        val s = p.length
        require(p.inputIds.size == s) {
            "Plantilla ${p.name}: input_ids tiene ${p.inputIds.size} entradas y length=$s"
        }
        require(p.imageTokens == prompts.imageTokens) {
            "Plantilla ${p.name}: image_pad_span ocupa ${p.imageTokens} filas y se esperaban ${prompts.imageTokens}"
        }
        require(imageFeatures.data.size == prompts.imageTokens * EMBED_DIM) {
            "image_features con ${imageFeatures.data.size} valores; se esperaban ${prompts.imageTokens} x $EMBED_DIM"
        }

        val embeds = embed(p.inputIds)
        copyRows(
            dst = embeds,
            dstRow = p.imagePadStart,
            src = imageFeatures.data,
            rows = p.imageTokens,
        )

        if (p.hasAudio) {
            require(mode == InferenceMode.PREGUNTAR) { "Solo el modo preguntar lleva audio" }
            require(audioFeatures != null) { "El modo preguntar necesita audio_features" }
            require(p.audioTokens == prompts.audioTokens) {
                "Plantilla ${p.name}: audio_pad_span ocupa ${p.audioTokens} filas y se esperaban ${prompts.audioTokens}"
            }
            require(audioFeatures.data.size == prompts.audioTokens * EMBED_DIM) {
                "audio_features con ${audioFeatures.data.size} valores; se esperaban ${prompts.audioTokens} x $EMBED_DIM"
            }
            copyRows(
                dst = embeds,
                dstRow = p.audioPadStart,
                src = audioFeatures.data,
                rows = prompts.audioTokens,
            )
        } else {
            require(mode != InferenceMode.PREGUNTAR || audioFeatures == null) {
                "Plantilla sin tramo de audio no puede recibir audio_features"
            }
        }

        val positions = LongArray(3 * s)
        require(p.positionIds.size == 3) { "position_ids debe tener 3 filas" }
        for (t in 0 until 3) {
            require(p.positionIds[t].size == s) {
                "position_ids[$t] tiene ${p.positionIds[t].size} columnas y se esperaba $s"
            }
            System.arraycopy(p.positionIds[t], 0, positions, t * s, s)
        }
        return Assembly(embeds, positions, p.nextPosition, s)
    }

    // -----------------------------------------------------------------------------------------
    // Bucle greedy
    // -----------------------------------------------------------------------------------------

    /**
     * Generación greedy (v1.1.0) con prefill por bloques, `next_token`, freno de repeticiones,
     * máximo de tokens y parada en los dos EOS. Réplica de `TinyOmni.generate` de `reference.py`.
     *
     * [onToken] recibe cada token generado (antes de un posible recorte por repetición).
     * [isCancelled] se consulta entre bloques del prefill y entre pasos del decoder (cada run
     * es atómico); si devuelve true se lanza [CancellationException] y se liberan los estados.
     */
    fun generate(
        inputsEmbeds: FloatArray,
        positionIds: LongArray,
        nextPosition: Int,
        seqLen: Int,
        maxNewTokens: Int? = null,
        onToken: ((Int) -> Unit)? = null,
        isCancelled: (() -> Boolean)? = null,
    ): GenerationOutput {
        require(seqLen >= 0) { "seqLen negativo" }
        require(inputsEmbeds.size == seqLen * EMBED_DIM) {
            "inputs_embeds con ${inputsEmbeds.size} valores para S=$seqLen y dimensión $EMBED_DIM"
        }
        require(positionIds.size == 3 * seqLen) {
            "position_ids con ${positionIds.size} valores para S=$seqLen (se esperaban ${3 * seqLen})"
        }
        val gen = prompts.generation
        val maxNew = maxNewTokens ?: gen.maxNewTokens
        require(maxNew >= 0) { "maxNewTokens no puede ser negativo" }
        val eos = prompts.eosTokenIds
        val rs = gen.repetitionStop
        val brake = rs?.let { RepetitionBrake(it.ngram, it.count) }
        val ngram = rs?.ngram ?: 0

        val state = StepState()
        try {
            val tPrefill0 = nowMs()
            val prefillRes = prefill(
                state, inputsEmbeds, positionIds, seqLen, gen.prefillChunk, isCancelled,
            )
            val tPrefillMs = nowMs() - tPrefill0
            val prefillTokens = seqLen

            val firstLogits = readLastLogits(prefillRes)
            val trace = ArrayList<GenerationTraceStep>(32)
            noteTrace(prefillRes, trace)
            var tok = readNextToken(prefillRes, firstLogits)

            val tokens = ArrayList<Int>()
            var total = seqLen
            var pos = nextPosition
            var reason = "max_new_tokens"

            val tDecode0 = nowMs()
            while (tokens.size < maxNew) {
                checkCancelled(isCancelled)
                if (tok in eos) {
                    reason = "eos"
                    break
                }
                tokens.add(tok)
                onToken?.invoke(tok)

                if (brake != null && tokens.size >= ngram) {
                    val cutAt = brake.onToken(tokens)
                    if (cutAt >= 0) {
                        while (tokens.size > cutAt) tokens.removeAt(tokens.size - 1)
                        reason = "repeticion"
                        break
                    }
                }

                if (tokens.size == maxNew) break

                total += 1
                val stepRes = decodeStep(
                    state = state,
                    token = tok,
                    total = total,
                    position = pos,
                    isCancelled = isCancelled,
                )
                pos += 1
                noteTrace(stepRes, trace)
                tok = readNextToken(stepRes, null)
            }
            val tDecodeMs = nowMs() - tDecode0
            val decodeTokens = tokens.size
            val decodeTokPerSec = if (decodeTokens > 1 && tDecodeMs > 0.0) {
                (decodeTokens - 1) / (tDecodeMs / 1000.0)
            } else {
                0.0
            }
            return GenerationOutput(
                tokens = tokens,
                firstLogits = firstLogits,
                stopReason = reason,
                trace = trace,
                prefillTokens = prefillTokens,
                tPrefillMs = tPrefillMs,
                tDecodeMs = tDecodeMs,
                decodeTokens = decodeTokens,
                decodeTokPerSec = decodeTokPerSec,
            )
        } finally {
            state.close()
        }
    }

    /**
     * Teacher forcing para paridad: alimenta los tokens [forced] (los del golden) y devuelve,
     * en cada paso, el índice argmax de `logits` (len(forced) + 1 pasos). Mismo prefill por
     * bloques que [generate].
     */
    fun forcedArgmax(
        inputsEmbeds: FloatArray,
        positionIds: LongArray,
        nextPosition: Int,
        seqLen: Int,
        forced: List<Int>,
        isCancelled: (() -> Boolean)? = null,
    ): IntArray {
        require(inputsEmbeds.size == seqLen * EMBED_DIM) {
            "inputs_embeds con ${inputsEmbeds.size} valores para S=$seqLen y dimensión $EMBED_DIM"
        }
        require(positionIds.size == 3 * seqLen) {
            "position_ids con ${positionIds.size} valores para S=$seqLen (se esperaban ${3 * seqLen})"
        }
        val state = StepState()
        try {
            val prefillRes = prefill(
                state, inputsEmbeds, positionIds, seqLen, prompts.generation.prefillChunk, isCancelled,
            )
            val out = IntArray(forced.size + 1)
            out[0] = GreedyMath.argmax(readLastLogits(prefillRes))
            var total = seqLen
            var pos = nextPosition
            for ((i, t) in forced.withIndex()) {
                checkCancelled(isCancelled)
                total += 1
                val stepRes = decodeStep(state, t, total, pos, isCancelled)
                pos += 1
                out[i + 1] = GreedyMath.argmax(readLastLogits(stepRes))
            }
            return out
        } finally {
            state.close()
        }
    }

    // -----------------------------------------------------------------------------------------
    // Pipeline completo
    // -----------------------------------------------------------------------------------------

    /**
     * Ejecuta una consulta: imagen (y audio si Preguntar) → ensamblado → generación.
     * Si se pasa [onTextDelta], emite texto token a token con [Utf8Stream]; si el motivo de
     * parada es "repeticion", el texto final ([EngineRunResult.text]) es más corto que lo ya
     * emitido y la UI debe reemplazarlo.
     */
    fun run(
        mode: InferenceMode,
        imageU8: ByteArray,
        pcm: FloatArray? = null,
        maxNewTokens: Int? = null,
        onTextDelta: ((String) -> Unit)? = null,
        isCancelled: (() -> Boolean)? = null,
    ): EngineRunResult {
        val t0 = nowMs()
        checkCancelled(isCancelled)
        val tImg0 = nowMs()
        val img = imageFeatures(imageU8)
        val tImageMs = nowMs() - tImg0

        var tAudioMs: Double? = null
        val aud: FloatTensor? = if (mode == InferenceMode.PREGUNTAR) {
            requireNotNull(pcm) { "El modo preguntar necesita audio PCM" }
            val tAud0 = nowMs()
            val a = audioFeatures(pcm)
            tAudioMs = nowMs() - tAud0
            a
        } else {
            null
        }

        val tEmb0 = nowMs()
        val asm = assemble(mode, img, aud)
        val tEmbedMs = nowMs() - tEmb0

        val stream = if (onTextDelta != null) Utf8Stream() else null
        val gen = generate(
            inputsEmbeds = asm.inputsEmbeds,
            positionIds = asm.positionIds,
            nextPosition = asm.nextPosition,
            seqLen = asm.seqLen,
            maxNewTokens = maxNewTokens,
            onToken = { tok ->
                if (stream != null && onTextDelta != null) {
                    val piece = stream.push(detokenizer.bytesOf(tok))
                    if (piece.isNotEmpty()) onTextDelta(piece)
                }
            },
            isCancelled = isCancelled,
        )
        if (stream != null && onTextDelta != null) {
            val tail = stream.flush()
            if (tail.isNotEmpty()) onTextDelta(tail)
        }
        val tTotalMs = nowMs() - t0
        val text = detokenizer.decode(gen.tokens)
        val timings = RunTimings(
            tImageMs = tImageMs,
            tAudioMs = tAudioMs,
            tEmbedMs = tEmbedMs,
            tPrefillMs = gen.tPrefillMs,
            tDecodeMs = gen.tDecodeMs,
            tTotalMs = tTotalMs,
            prefillTokens = gen.prefillTokens,
            decodeTokens = gen.decodeTokens,
            decodeTokPerSec = gen.decodeTokPerSec,
            stopReason = gen.stopReason,
        )
        return EngineRunResult(
            tokens = gen.tokens,
            text = text,
            firstLogits = gen.firstLogits,
            imageFeatures = img,
            audioFeatures = aud,
            inputsEmbeds = FloatTensor(
                longArrayOf(1, asm.seqLen.toLong(), EMBED_DIM.toLong()),
                asm.inputsEmbeds,
            ),
            positionIds = asm.positionIds,
            positionIdsShape = longArrayOf(3, 1, asm.seqLen.toLong()),
            nextPosition = asm.nextPosition,
            seqLen = asm.seqLen,
            timings = timings,
            stopReason = gen.stopReason,
            trace = gen.trace,
        )
    }

    override fun close() {
        if (closed) return
        closed = true
        val first = runCatching { decoderSession.close() }.exceptionOrNull()
        var err = first
        fun attempt(block: () -> Unit) {
            val e = runCatching { block() }.exceptionOrNull()
            val existing = err
            if (existing == null) {
                if (e != null) err = e
            } else if (e != null) {
                existing.addSuppressed(e)
            }
        }
        attempt { embedSession.close() }
        attempt { audioSession.close() }
        attempt { imageSession.close() }
        // SessionOptions debe cerrarse después de todas las sesiones que lo usan.
        attempt { options.close() }
        val failure: Throwable? = err
        if (failure != null) throw IllegalStateException("Error al cerrar el motor", failure)
    }

    // -----------------------------------------------------------------------------------------
    // Internos del decoder
    // -----------------------------------------------------------------------------------------

    /**
     * Estado de una generación: `past_*` (al principio ceros propios; después, los `present_*`
     * del último `Result`) y el `Result` pendiente dueño de esos tensores.
     */
    private inner class StepState {
        private var past: Map<String, OnnxTensor>
        var pendingResult: OrtSession.Result? = null
            private set

        init {
            val zeros = LinkedHashMap<String, OnnxTensor>()
            try {
                for ((name, shape) in pastShapes) {
                    var count = 1L
                    for (d in shape) count *= d
                    require(count <= Int.MAX_VALUE) { "Estado demasiado grande: $name" }
                    val tensor = OnnxTensor.createTensor(
                        env,
                        FloatBuffer.wrap(FloatArray(count.toInt())),
                        shape,
                    )
                    zeros[name] = tensor
                }
            } catch (e: Throwable) {
                zeros.values.forEach { runCatching { it.close() } }
                throw e
            }
            past = zeros
        }

        fun run(
            embeds: OnnxTensor,
            attentionMask: OnnxTensor,
            positionIds: OnnxTensor,
        ): OrtSession.Result {
            val feed = HashMap<String, OnnxTensorLike>(past.size + 3)
            feed["inputs_embeds"] = embeds
            feed["attention_mask"] = attentionMask
            feed["position_ids"] = positionIds
            feed.putAll(past)
            // Si run falla, el estado anterior sigue vivo y se cerrará en close().
            val res = decoderSession.run(feed)
            // El run ha terminado: los past_* anteriores ya no se necesitan.
            val oldResult = pendingResult
            pendingResult = null
            if (oldResult != null) {
                oldResult.close()
            } else {
                past.values.forEach { runCatching { it.close() } }
            }
            past = emptyMap()
            try {
                val newPast = LinkedHashMap<String, OnnxTensor>(presentToPast.size)
                for ((pastName, presentName) in presentToPast) {
                    newPast[pastName] = resultTensor(res, presentName)
                }
                past = newPast
                pendingResult = res
                return res
            } catch (e: Throwable) {
                runCatching { res.close() }
                throw e
            }
        }

        fun close() {
            val res = pendingResult
            pendingResult = null
            if (res != null) {
                runCatching { res.close() }
            } else {
                past.values.forEach { runCatching { it.close() } }
            }
            past = emptyMap()
        }
    }

    private fun prefill(
        state: StepState,
        inputsEmbeds: FloatArray,
        positionIds: LongArray,
        seqLen: Int,
        prefillChunk: Int,
        isCancelled: (() -> Boolean)?,
    ): OrtSession.Result {
        val chunk = if (prefillChunk > 0) prefillChunk else maxOf(seqLen, 1)
        var done = 0
        while (done < seqLen) {
            checkCancelled(isCancelled)
            val c = minOf(chunk, seqLen - done)
            val embedsData = inputsEmbeds.copyOfRange(done * EMBED_DIM, (done + c) * EMBED_DIM)
            val posData = positionSlice(positionIds, seqLen, done, c)
            val embeds = OnnxTensor.createTensor(
                env,
                FloatBuffer.wrap(embedsData),
                longArrayOf(1, c.toLong(), EMBED_DIM.toLong()),
            )
            val pos = OnnxTensor.createTensor(
                env,
                LongBuffer.wrap(posData),
                longArrayOf(3, 1, c.toLong()),
            )
            val mask = OnnxTensor.createTensor(
                env,
                LongBuffer.wrap(ones(done + c)),
                longArrayOf(1, (done + c).toLong()),
            )
            try {
                state.run(embeds, mask, pos)
            } finally {
                embeds.close()
                pos.close()
                mask.close()
            }
            done += c
        }
        return state.pendingResult ?: throw IllegalStateException("prefill sin resultado del decoder")
    }

    private fun decodeStep(
        state: StepState,
        token: Int,
        total: Int,
        position: Int,
        isCancelled: (() -> Boolean)?,
    ): OrtSession.Result {
        checkCancelled(isCancelled)
        val tokenEmbeds = embed(longArrayOf(token.toLong()))
        val embeds = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(tokenEmbeds),
            longArrayOf(1, 1, EMBED_DIM.toLong()),
        )
        val mask = OnnxTensor.createTensor(
            env,
            LongBuffer.wrap(ones(total)),
            longArrayOf(1, total.toLong()),
        )
        val pos = OnnxTensor.createTensor(
            env,
            LongBuffer.wrap(longArrayOf(position.toLong(), position.toLong(), position.toLong())),
            longArrayOf(3, 1, 1),
        )
        try {
            return state.run(embeds, mask, pos)
        } finally {
            embeds.close()
            mask.close()
            pos.close()
        }
    }

    private fun readLastLogits(res: OrtSession.Result): FloatArray {
        val tensor = resultTensor(res, "logits")
        val fb = tensor.floatBuffer
        fb.rewind()
        val out = FloatArray(fb.remaining())
        fb.get(out)
        return out
    }

    private fun readNextToken(res: OrtSession.Result, lastLogits: FloatArray?): Int {
        if (hasNextToken) {
            val tensor = resultTensor(res, "next_token")
            val lb = tensor.longBuffer
            lb.rewind()
            require(lb.remaining() >= 1) { "next_token vacío" }
            return lb.get(0).toInt()
        }
        // Respaldo si un grafo antiguo no trae next_token (v1.1.0 siempre lo trae).
        val logits = lastLogits ?: readLastLogits(res)
        return GreedyMath.argmax(logits)
    }

    private fun noteTrace(res: OrtSession.Result, trace: MutableList<GenerationTraceStep>) {
        if (trace.size >= TRACE_STEPS) return
        val logits = readLastLogits(res)
        trace.add(GreedyMath.topTwo(logits))
    }

    private fun resultTensor(res: OrtSession.Result, name: String): OnnxTensor {
        val opt = res.get(name)
        require(opt.isPresent) { "El resultado del decoder no contiene '$name'" }
        return opt.get() as? OnnxTensor
            ?: throw IllegalStateException("La salida '$name' no es un tensor")
    }

    private fun readFloatOutput(res: OrtSession.Result, name: String): FloatArray {
        val opt = res.get(name)
        require(opt.isPresent) { "El resultado no contiene '$name'" }
        val tensor = opt.get() as? OnnxTensor
            ?: throw IllegalStateException("La salida '$name' no es un tensor")
        val fb = tensor.floatBuffer
        fb.rewind()
        val out = FloatArray(fb.remaining())
        fb.get(out)
        return out
    }

    private fun checkCancelled(isCancelled: (() -> Boolean)?) {
        if (isCancelled != null && isCancelled()) {
            throw CancellationException("Inferencia cancelada")
        }
    }

    companion object {
        const val EMBED_DIM = 1024
        private const val TRACE_STEPS = 32

        internal fun nowMs(): Double = System.nanoTime() / 1_000_000.0

        private fun ones(n: Int): LongArray = LongArray(n) { 1L }

        private fun positionSlice(
            positionIds: LongArray,
            seqLen: Int,
            done: Int,
            c: Int,
        ): LongArray {
            val out = LongArray(3 * c)
            for (t in 0 until 3) {
                System.arraycopy(positionIds, t * seqLen + done, out, t * c, c)
            }
            return out
        }

        private fun copyRows(dst: FloatArray, dstRow: Int, src: FloatArray, rows: Int) {
            require(dstRow >= 0 && rows >= 0 && (dstRow + rows) * EMBED_DIM <= dst.size)
            require(rows * EMBED_DIM <= src.size)
            System.arraycopy(src, 0, dst, dstRow * EMBED_DIM, rows * EMBED_DIM)
        }
    }
}
