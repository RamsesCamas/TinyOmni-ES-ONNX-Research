package com.tinyomni.app.ui

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.viewModels
import androidx.compose.runtime.getValue
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import com.tinyomni.app.data.ModelInstaller
import com.tinyomni.app.data.ModelStorage
import com.tinyomni.app.domain.InferenceMode
import com.tinyomni.app.inference.OnnxRuntimeBackend
import com.tinyomni.app.ui.theme.TinyOmniTheme

class MainActivity : ComponentActivity() {

    private val viewModel: MainViewModel by viewModels {
        viewModelFactory {
            initializer {
                val external = getExternalFilesDir(null)
                    ?: error("getExternalFilesDir(null) devolvió null")
                val storage = ModelStorage.fromExternalFilesDir(external)
                MainViewModel(
                    backend = OnnxRuntimeBackend(storage),
                    modelInstaller = ModelInstaller(applicationContext, storage),
                )
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            TinyOmniTheme {
                val state by viewModel.uiState.collectAsStateWithLifecycle()
                MainScreen(
                    state = state,
                    onDescribe = { imagePath ->
                        viewModel.run(InferenceMode.DESCRIBIR, imagePath = imagePath)
                    },
                    onAsk = { imagePath, audioPath ->
                        viewModel.run(
                            InferenceMode.PREGUNTAR,
                            imagePath = imagePath,
                            audioPath = audioPath,
                        )
                    },
                    onCancel = { viewModel.cancel() },
                    onRetryPrepare = { viewModel.prepareModel() },
                )
            }
        }
    }
}
