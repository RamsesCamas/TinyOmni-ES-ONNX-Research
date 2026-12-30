package com.tinyomni.app.domain

/**
 * Estado del modelo y del motor ONNX compartido por toda la app (vive en la Application).
 * La UI lo muestra y lo anuncia por voz: preparando → cargando motor → listo, o error.
 */
sealed interface ModelState {
    /** Todavía no se ha pedido cargar (estado inicial antes de abrir la app). */
    data object Idle : ModelState

    /** Copiando los archivos del modelo desde assets (solo la primera vez). */
    data class PreparingModel(val message: String) : ModelState

    /** Creando las 4 sesiones de ONNX Runtime y haciendo la inferencia de calentamiento. */
    data object LoadingEngine : ModelState

    /** Motor cargado y caliente: ya se pueden hacer consultas sin pagar la carga. */
    data object Ready : ModelState

    /** Falló la preparación, la carga o el calentamiento; [message] explica por qué. */
    data class Failed(val message: String) : ModelState
}
