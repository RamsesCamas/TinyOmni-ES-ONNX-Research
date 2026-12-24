package com.tinyomni.app.inference

import com.tinyomni.app.domain.InferenceRequest
import com.tinyomni.app.domain.InferenceResult

/**
 * Frontera entre la app y el motor de inferencia.
 * La UI solo conoce esta interfaz: MockBackend hoy, OnnxRuntimeBackend después.
 */
interface InferenceBackend {
    /** Nombre corto para mostrar en la interfaz. */
    val name: String

    /** Ejecuta una consulta. Debe ser cancelable (corrutina). */
    suspend fun run(
        request: InferenceRequest,
        onTextDelta: ((String) -> Unit)? = null,
    ): InferenceResult

    /** Libera las sesiones o recursos del motor. */
    fun close() {}
}
