package com.tinyomni.app.ui

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.viewModels
import androidx.compose.runtime.getValue
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import com.tinyomni.app.domain.InferenceMode
import com.tinyomni.app.inference.MockBackend
import com.tinyomni.app.ui.theme.TinyOmniTheme

class MainActivity : ComponentActivity() {

    private val viewModel: MainViewModel by viewModels {
        viewModelFactory {
            initializer { MainViewModel(MockBackend()) }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            TinyOmniTheme {
                val state by viewModel.uiState.collectAsStateWithLifecycle()
                MainScreen(
                    state = state,
                    onDescribe = { viewModel.run(InferenceMode.DESCRIBIR) },
                    onAsk = { viewModel.run(InferenceMode.PREGUNTAR) },
                )
            }
        }
    }
}
