package com.tinyomni.app.domain

/**
 * Lo que se le pide al motor de inferencia.
 * Por ahora las rutas son opcionales porque MockBackend no lee archivos.
 */
data class InferenceRequest(
    val mode: InferenceMode,
    val imagePath: String? = null,
    val audioPath: String? = null,
)
