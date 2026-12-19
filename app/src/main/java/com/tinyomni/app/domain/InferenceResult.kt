package com.tinyomni.app.domain

/** Respuesta del motor. [isMock] distingue las respuestas simuladas de las reales. */
data class InferenceResult(
    val text: String,
    val isMock: Boolean = false,
)
