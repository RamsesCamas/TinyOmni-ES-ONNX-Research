package com.tinyomni.app.inference

import com.tinyomni.app.domain.InferenceMode
import com.tinyomni.app.domain.InferenceRequest
import com.tinyomni.app.domain.InferenceResult
import kotlinx.coroutines.delay

/**
 * Motor falso para los primeros días: devuelve respuestas fijas con demoras
 * parecidas a las de una inferencia real, sin cargar ningún modelo.
 */
class MockBackend(
    private val describeDelayMs: Long = 2_500L,
    private val askDelayMs: Long = 3_500L,
) : InferenceBackend {

    override val name: String = "MockBackend"

    override suspend fun run(
        request: InferenceRequest,
        onTextDelta: ((String) -> Unit)?,
    ): InferenceResult {
        return when (request.mode) {
            InferenceMode.DESCRIBIR -> {
                delay(describeDelayMs)
                InferenceResult(text = RESPUESTA_DESCRIBIR, isMock = true)
            }

            InferenceMode.PREGUNTAR -> {
                delay(askDelayMs)
                InferenceResult(text = RESPUESTA_PREGUNTAR, isMock = true)
            }
        }
    }

    companion object {
        const val RESPUESTA_DESCRIBIR =
            "Acercamiento de una cama con un almohadón de color naranja con un león y la palabra TEXAS"
        const val RESPUESTA_PREGUNTAR =
            "Foto de un número de 20 de un billete de papel"
    }
}
