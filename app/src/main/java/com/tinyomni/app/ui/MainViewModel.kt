package com.tinyomni.app.ui

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.tinyomni.app.domain.InferenceMode
import com.tinyomni.app.domain.InferenceRequest
import com.tinyomni.app.inference.InferenceBackend
import kotlinx.coroutines.CancellationException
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

    fun run(mode: InferenceMode) {
        if (_uiState.value.isRunning) return

        viewModelScope.launch {
            _uiState.update {
                it.copy(isRunning = true, lastMode = mode, response = null, error = null)
            }
            try {
                val result = backend.run(InferenceRequest(mode = mode))
                _uiState.update { it.copy(isRunning = false, response = result.text) }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(isRunning = false, error = e.message ?: "Falló la inferencia")
                }
            }
        }
    }

    override fun onCleared() {
        backend.close()
    }
}
