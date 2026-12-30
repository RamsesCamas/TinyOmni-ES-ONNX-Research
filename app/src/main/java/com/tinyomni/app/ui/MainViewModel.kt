package com.tinyomni.app.ui

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.tinyomni.app.domain.InferenceMode
import com.tinyomni.app.domain.InferenceRequest
import com.tinyomni.app.domain.ModelState
import com.tinyomni.app.inference.InferenceBackend
import com.tinyomni.app.inference.ModelLifecycle
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

data class MainUiState(
    val backendName: String = "",
    val isRunning: Boolean = false,
    val lastMode: InferenceMode? = null,
    val response: String? = null,
    val error: String? = null,
    /** Estado del modelo compartido (Application): preparando, cargando motor, listo o error. */
    val modelState: ModelState = ModelState.Ready,
    /** Hay una consulta esperando a que el modelo termine de cargarse. */
    val isWaitingForModel: Boolean = false,
)

class MainViewModel(
    private val backend: InferenceBackend,
    private val modelLifecycle: ModelLifecycle? = null,
) : ViewModel() {

    private val _uiState = MutableStateFlow(
        MainUiState(
            backendName = backend.name,
            modelState = modelLifecycle?.state?.value ?: ModelState.Ready,
        ),
    )
    val uiState: StateFlow<MainUiState> = _uiState.asStateFlow()

    private var job: Job? = null

    init {
        val lifecycle = modelLifecycle
        if (lifecycle != null) {
            viewModelScope.launch {
                lifecycle.state.collect { state ->
                    _uiState.update { it.copy(modelState = state) }
                }
            }
            // La Application ya la arrancó al abrir; start() es idempotente y cubre el caso
            // de que el ViewModel se cree sin pasar por ahí (pruebas o vistas previas).
            lifecycle.start()
        }
    }

    /** Reintenta la carga del modelo tras un error (botón Reintentar). */
    fun retryModel() {
        modelLifecycle?.retry()
    }

    fun run(
        mode: InferenceMode,
        imagePath: String? = null,
        audioPath: String? = null,
    ) {
        val state = _uiState.value
        if (state.isRunning) return
        // Con el modelo en error no se lanza nada: la tarjeta de error ofrece Reintentar.
        if (state.modelState is ModelState.Failed) return

        job = viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isRunning = true,
                    lastMode = mode,
                    response = null,
                    error = null,
                    isWaitingForModel = false,
                )
            }
            try {
                if (modelLifecycle != null && modelLifecycle.state.value !is ModelState.Ready) {
                    // El toque llegó antes de Listo: la consulta espera, no se pierde ni cierra la app.
                    _uiState.update {
                        if (it.isRunning && it.lastMode == mode) {
                            it.copy(isWaitingForModel = true)
                        } else {
                            it
                        }
                    }
                    modelLifecycle.awaitReady()
                    _uiState.update { it.copy(isWaitingForModel = false) }
                }
                val result = backend.run(
                    InferenceRequest(mode = mode, imagePath = imagePath, audioPath = audioPath),
                ) { delta ->
                    // El motor emite desde su hilo; StateFlow.update es atómico y seguro.
                    _uiState.update { state ->
                        if (state.isRunning && state.lastMode == mode) {
                            state.copy(response = (state.response ?: "") + delta)
                        } else {
                            state
                        }
                    }
                }
                _uiState.update {
                    it.copy(isRunning = false, isWaitingForModel = false, response = result.text)
                }
            } catch (e: CancellationException) {
                _uiState.update {
                    it.copy(isRunning = false, isWaitingForModel = false, response = null)
                }
                throw e
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(
                        isRunning = false,
                        isWaitingForModel = false,
                        response = null,
                        error = e.message ?: "Falló la inferencia",
                    )
                }
            } finally {
                job = null
            }
        }
    }

    /** Cancela la inferencia en curso (o la espera del modelo). */
    fun cancel() {
        job?.cancel()
    }

    override fun onCleared() {
        job?.cancel()
        // El motor ONNX es compartido y vive en la Application: NO se cierra aquí.
        // Si se cerrara, al salir de la pantalla se perdería para todo el proceso.
    }
}
