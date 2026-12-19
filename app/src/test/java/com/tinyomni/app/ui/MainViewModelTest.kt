package com.tinyomni.app.ui

import com.tinyomni.app.domain.InferenceMode
import com.tinyomni.app.inference.MockBackend
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.resetMain
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.test.setMain
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class MainViewModelTest {

    private val dispatcher = StandardTestDispatcher()

    @Before
    fun setUp() {
        Dispatchers.setMain(dispatcher)
    }

    @After
    fun tearDown() {
        Dispatchers.resetMain()
    }

    @Test
    fun run_pasa_por_cargando_y_termina_con_la_respuesta() = runTest(dispatcher) {
        val viewModel = MainViewModel(MockBackend(describeDelayMs = 100, askDelayMs = 100))

        assertFalse(viewModel.uiState.value.isRunning)
        assertEquals("MockBackend", viewModel.uiState.value.backendName)

        viewModel.run(InferenceMode.DESCRIBIR)
        runCurrent()

        assertTrue(viewModel.uiState.value.isRunning)
        assertEquals(InferenceMode.DESCRIBIR, viewModel.uiState.value.lastMode)

        advanceUntilIdle()

        val finalState = viewModel.uiState.value
        assertFalse(finalState.isRunning)
        assertEquals(MockBackend.RESPUESTA_DESCRIBIR, finalState.response)
        assertNull(finalState.error)
    }

    @Test
    fun ignorar_una_segunda_peticion_mientras_corre_la_primera() = runTest(dispatcher) {
        val viewModel = MainViewModel(MockBackend(describeDelayMs = 100, askDelayMs = 100))

        viewModel.run(InferenceMode.PREGUNTAR)
        runCurrent()
        viewModel.run(InferenceMode.DESCRIBIR)
        advanceUntilIdle()

        assertEquals(MockBackend.RESPUESTA_PREGUNTAR, viewModel.uiState.value.response)
        assertEquals(InferenceMode.PREGUNTAR, viewModel.uiState.value.lastMode)
    }
}
