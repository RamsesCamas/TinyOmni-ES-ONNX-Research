package com.tinyomni.app.ui

import com.tinyomni.app.domain.InferenceMode
import com.tinyomni.app.domain.InferenceRequest
import com.tinyomni.app.domain.InferenceResult
import com.tinyomni.app.inference.InferenceBackend
import com.tinyomni.app.inference.MockBackend
import kotlinx.coroutines.CompletableDeferred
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

    @Test
    fun cancelar_detiene_la_inferencia_en_curso() = runTest(dispatcher) {
        val viewModel = MainViewModel(MockBackend(describeDelayMs = 10_000, askDelayMs = 10_000))

        viewModel.run(InferenceMode.DESCRIBIR)
        runCurrent()
        assertTrue(viewModel.uiState.value.isRunning)

        viewModel.cancel()
        runCurrent()

        val finalState = viewModel.uiState.value
        assertFalse(finalState.isRunning)
        assertNull(finalState.response)
        assertNull(finalState.error)
    }

    @Test
    fun run_pasa_las_rutas_de_la_foto_y_el_audio_al_backend() = runTest(dispatcher) {
        var captured: InferenceRequest? = null
        val backend = object : InferenceBackend {
            override val name: String = "Falso"
            override suspend fun run(
                request: InferenceRequest,
                onTextDelta: ((String) -> Unit)?,
            ): InferenceResult {
                captured = request
                return InferenceResult(text = "ok")
            }
        }
        val viewModel = MainViewModel(backend)

        viewModel.run(
            InferenceMode.PREGUNTAR,
            imagePath = "/tmp/foto.jpg",
            audioPath = "/tmp/pregunta.wav",
        )
        advanceUntilIdle()

        assertEquals(InferenceMode.PREGUNTAR, captured?.mode)
        assertEquals("/tmp/foto.jpg", captured?.imagePath)
        assertEquals("/tmp/pregunta.wav", captured?.audioPath)
        assertEquals("ok", viewModel.uiState.value.response)
    }

    @Test
    fun run_muestra_la_respuesta_parcial_mientras_genera() = runTest(dispatcher) {
        val gate = CompletableDeferred<Unit>()
        val backend = object : InferenceBackend {
            override val name: String = "Falso"
            override suspend fun run(
                request: InferenceRequest,
                onTextDelta: ((String) -> Unit)?,
            ): InferenceResult {
                onTextDelta?.invoke("Túnel de ")
                gate.await()
                onTextDelta?.invoke("madera")
                return InferenceResult(text = "Túnel de madera", isMock = false)
            }
        }
        val viewModel = MainViewModel(backend)

        viewModel.run(InferenceMode.DESCRIBIR)
        runCurrent()

        assertTrue(viewModel.uiState.value.isRunning)
        assertEquals("Túnel de ", viewModel.uiState.value.response)

        gate.complete(Unit)
        advanceUntilIdle()

        assertFalse(viewModel.uiState.value.isRunning)
        assertEquals("Túnel de madera", viewModel.uiState.value.response)
        assertNull(viewModel.uiState.value.error)
    }

    @Test
    fun cancelar_borra_la_respuesta_parcial() = runTest(dispatcher) {
        val gate = CompletableDeferred<Unit>()
        val backend = object : InferenceBackend {
            override val name: String = "Falso"
            override suspend fun run(
                request: InferenceRequest,
                onTextDelta: ((String) -> Unit)?,
            ): InferenceResult {
                onTextDelta?.invoke("Texto a medias")
                gate.await()
                return InferenceResult(text = "Texto completo", isMock = false)
            }
        }
        val viewModel = MainViewModel(backend)

        viewModel.run(InferenceMode.DESCRIBIR)
        runCurrent()
        assertEquals("Texto a medias", viewModel.uiState.value.response)

        viewModel.cancel()
        runCurrent()

        assertFalse(viewModel.uiState.value.isRunning)
        assertNull(viewModel.uiState.value.response)
        assertNull(viewModel.uiState.value.error)
    }
}
