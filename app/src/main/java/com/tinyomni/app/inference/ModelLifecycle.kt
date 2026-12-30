package com.tinyomni.app.inference

import com.tinyomni.app.domain.ModelState
import kotlinx.coroutines.flow.StateFlow

/**
 * Contrato mínimo que necesita la UI para conocer y esperar el estado del modelo.
 *
 * Lo implementa [ModelRuntime], que es dueño la Application y vive lo que dura el proceso:
 * ni el ViewModel ni la pantalla crean ni cierran el motor.
 */
interface ModelLifecycle {
    /** Estado actual; emite cada cambio hasta quedar en [ModelState.Ready] o [ModelState.Failed]. */
    val state: StateFlow<ModelState>

    /** Arranca la carga en segundo plano si no está hecha ni en curso. Idempotente. */
    fun start()

    /** Reintenta la carga después de un error. */
    fun retry()

    /**
     * Suspende hasta que el modelo esté listo.
     * Lanza [IllegalStateException] con el motivo si la carga terminó en error.
     */
    suspend fun awaitReady()
}
