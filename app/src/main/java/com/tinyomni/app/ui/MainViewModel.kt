package com.tinyomni.app.ui

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.tinyomni.app.domain.InferenceMode
import com.tinyomni.app.domain.InferenceRequest
import com.tinyomni.app.inference.InferenceBackend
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
)

class MainViewModel(
    private val backend: InferenceBackend,
) : ViewModel() {

    private val _uiState = MutableStateFlow(MainUiState(backendName = backend.name))
    val uiState: StateFlow<MainUiState> = _uiState.asStateFlow()

    private var job: Job? = null

    fun run(
        mode: InferenceMode,
        imagePath: String? = null,
        audioPath: String? = null,
    ) {
        if (_uiState.value.isRunning) return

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
        backend.close()
    }
}
