package com.tinyomni.app.ui

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.tinyomni.app.data.ModelInstaller
import com.tinyomni.app.domain.InferenceMode
import com.tinyomni.app.domain.InferenceRequest
import com.tinyomni.app.inference.InferenceBackend
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

data class MainUiState(
    val backendName: String = "",
    val isRunning: Boolean = false,
    val lastMode: InferenceMode? = null,
    val response: String? = null,
    val error: String? = null,
    val modelReady: Boolean = true,
    val isPreparingModel: Boolean = false,
    val modelStatus: String? = null,
    val modelError: String? = null,
)

class MainViewModel(
    private val backend: InferenceBackend,
    private val modelInstaller: ModelInstaller? = null,
) : ViewModel() {

    private val _uiState = MutableStateFlow(
        MainUiState(
            backendName = backend.name,
            modelReady = modelInstaller == null || modelInstaller.isReady(),
        ),
    )
    val uiState: StateFlow<MainUiState> = _uiState.asStateFlow()

    private var job: Job? = null
    private var prepareJob: Job? = null

    init {
        if (modelInstaller != null && !_uiState.value.modelReady) prepareModel()
    }

    /** Copia el modelo incluido en assets la primera vez (o reintenta si falló). */
    fun prepareModel() {
        val installer = modelInstaller ?: return
        if (prepareJob?.isActive == true) return

        prepareJob = viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isPreparingModel = true,
                    modelReady = false,
                    modelError = null,
                    modelStatus = "Preparando el modelo…",
                )
            }
            try {
                val ok = withContext(Dispatchers.IO) {
                    installer.installIfNeeded { status ->
                        _uiState.update { it.copy(modelStatus = status) }
                    }
                }
                if (!ok) error("No se pudo preparar el modelo")
                _uiState.update {
                    it.copy(
                        isPreparingModel = false,
                        modelReady = true,
                        modelStatus = null,
                        modelError = null,
                    )
                }
            } catch (e: CancellationException) {
                _uiState.update { it.copy(isPreparingModel = false) }
                throw e
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(
                        isPreparingModel = false,
                        modelReady = false,
                        modelStatus = null,
                        modelError = e.message ?: "No se pudo preparar el modelo",
                    )
                }
            } finally {
                prepareJob = null
            }
        }
    }

    fun run(
        mode: InferenceMode,
        imagePath: String? = null,
        audioPath: String? = null,
    ) {
        val state = _uiState.value
        if (state.isRunning || state.isPreparingModel || !state.modelReady) return

        job = viewModelScope.launch {
            _uiState.update {
                it.copy(isRunning = true, lastMode = mode, response = null, error = null)
            }
            try {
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
                _uiState.update { it.copy(isRunning = false, response = result.text) }
            } catch (e: CancellationException) {
                _uiState.update { it.copy(isRunning = false, response = null) }
                throw e
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(
                        isRunning = false,
                        response = null,
                        error = e.message ?: "Falló la inferencia",
                    )
                }
            } finally {
                job = null
            }
        }
    }

    /** Cancela la inferencia en curso (el motor consulta la cancelación entre bloques y pasos). */
    fun cancel() {
        job?.cancel()
    }

    override fun onCleared() {
        job?.cancel()
        prepareJob?.cancel()
        backend.close()
    }
}
