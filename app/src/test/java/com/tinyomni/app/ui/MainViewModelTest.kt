package com.tinyomni.app.ui

import com.tinyomni.app.domain.InferenceMode
import com.tinyomni.app.domain.InferenceRequest
import com.tinyomni.app.domain.InferenceResult
import com.tinyomni.app.domain.ModelState
import com.tinyomni.app.inference.InferenceBackend
import com.tinyomni.app.inference.MockBackend
import com.tinyomni.app.inference.ModelLifecycle
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.first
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

    @Test
    fun run_espera_si_el_modelo_todavia_no_esta_listo() = runTest(dispatcher) {
        var calls = 0
        val backend = object : InferenceBackend {
            override val name: String = "Falso"
            override suspend fun run(
                request: InferenceRequest,
                onTextDelta: ((String) -> Unit)?,
            ): InferenceResult {
                calls++
                onTextDelta?.invoke("respuesta ")
                return InferenceResult(text = "respuesta lista")
            }
        }
        val lifecycle = FakeModelLifecycle(ModelState.LoadingEngine)
        val viewModel = MainViewModel(backend, lifecycle)

        viewModel.run(InferenceMode.DESCRIBIR)
        runCurrent()

        // El toque llegó antes de Listo: la consulta espera y el backend aún no corre.
        assertTrue(viewModel.uiState.value.isRunning)
        assertTrue(viewModel.uiState.value.isWaitingForModel)
        assertEquals(ModelState.LoadingEngine, viewModel.uiState.value.modelState)
        assertEquals(0, calls)
        assertEquals(1, lifecycle.startCalls)

        lifecycle.mutableState.value = ModelState.Ready
        advanceUntilIdle()

        assertEquals(1, calls)
        val finalState = viewModel.uiState.value
        assertFalse(finalState.isRunning)
        assertFalse(finalState.isWaitingForModel)
        assertEquals(ModelState.Ready, finalState.modelState)
        assertEquals("respuesta lista", finalState.response)
        assertNull(finalState.error)
    }

    @Test
    fun cancelar_mientras_espera_al_modelo_no_ejecuta_la_consulta() = runTest(dispatcher) {
        var calls = 0
        val backend = object : InferenceBackend {
            override val name: String = "Falso"
            override suspend fun run(
                request: InferenceRequest,
                onTextDelta: ((String) -> Unit)?,
            ): InferenceResult {
                calls++
                return InferenceResult(text = "no debería llegar")
            }
        }
        val lifecycle = FakeModelLifecycle(ModelState.PreparingModel("Copiando…"))
        val viewModel = MainViewModel(backend, lifecycle)

        viewModel.run(InferenceMode.PREGUNTAR)
        runCurrent()
        assertTrue(viewModel.uiState.value.isWaitingForModel)

        viewModel.cancel()
        runCurrent()
        lifecycle.mutableState.value = ModelState.Ready
        advanceUntilIdle()

        assertEquals(0, calls)
        assertFalse(viewModel.uiState.value.isRunning)
        assertFalse(viewModel.uiState.value.isWaitingForModel)
        assertNull(viewModel.uiState.value.response)
        assertNull(viewModel.uiState.value.error)
    }

    @Test
    fun con_el_modelo_en_error_no_se_lanza_la_consulta() = runTest(dispatcher) {
        var calls = 0
        val backend = object : InferenceBackend {
            override val name: String = "Falso"
            override suspend fun run(
                request: InferenceRequest,
                onTextDelta: ((String) -> Unit)?,
            ): InferenceResult {
                calls++
                return InferenceResult(text = "no debería llegar")
            }
        }
        val lifecycle = FakeModelLifecycle(ModelState.Failed("Sin memoria"))
        val viewModel = MainViewModel(backend, lifecycle)
        advanceUntilIdle()

        viewModel.run(InferenceMode.DESCRIBIR)
        advanceUntilIdle()

        assertEquals(0, calls)
        assertFalse(viewModel.uiState.value.isRunning)
        assertEquals(ModelState.Failed("Sin memoria"), viewModel.uiState.value.modelState)
    }

    @Test
    fun retryModel_pide_reintentar_la_carga() = runTest(dispatcher) {
        val lifecycle = FakeModelLifecycle(ModelState.Failed("Sin memoria"))
        val viewModel = MainViewModel(MockBackend(), lifecycle)
        advanceUntilIdle()

        viewModel.retryModel()
        advanceUntilIdle()

        assertEquals(1, lifecycle.retryCalls)
        assertEquals(ModelState.Idle, viewModel.uiState.value.modelState)
    }

    /** Ciclo de vida falso para probar la espera del ViewModel sin motor real. */
    private class FakeModelLifecycle(initial: ModelState) : ModelLifecycle {
        val mutableState = MutableStateFlow(initial)
        override val state: StateFlow<ModelState> = mutableState
        var startCalls = 0
        var retryCalls = 0

        override fun start() {
            startCalls++
        }

        override fun retry() {
            retryCalls++
            if (mutableState.value is ModelState.Failed) mutableState.value = ModelState.Idle
        }

        override suspend fun awaitReady() {
            val settled = mutableState.first {
                it is ModelState.Ready || it is ModelState.Failed
            }
            if (settled is ModelState.Failed) {
                throw IllegalStateException("No se pudo cargar el modelo: ${settled.message}")
            }
        }
    }
}
