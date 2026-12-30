package com.tinyomni.app.inference

import com.tinyomni.app.domain.ModelState
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.async
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

/**
 * Pruebas de la carga única del motor con un motor falso que cuenta llamadas
 * (equivalente a MockBackend): no usa Android ni ONNX Runtime.
 */
@OptIn(ExperimentalCoroutinesApi::class)
class ModelRuntimeTest {

    private class FakeEngine

    private class Calls {
        var prepare = 0
        var create = 0
        var warmUp = 0
        var close = 0
        val order = ArrayList<String>()
    }

    private fun loader(
        scope: CoroutineScope,
        dispatcher: CoroutineDispatcher,
        calls: Calls,
        filesReady: () -> Boolean = { true },
        create: suspend () -> FakeEngine = { FakeEngine() },
        warmUp: suspend (FakeEngine) -> String = { "ok" },
        logs: MutableList<String> = ArrayList(),
        errors: MutableList<String> = ArrayList(),
    ): ModelRuntime<FakeEngine> = ModelRuntime(
        scope = scope,
        dispatcher = dispatcher,
        modelFilesReady = filesReady,
        prepareModel = { onProgress ->
            calls.prepare++
            calls.order.add("prepare")
            onProgress("Copiando datos del modelo…")
        },
        createEngine = {
            calls.create++
            calls.order.add("create")
            create()
        },
        warmUp = { engine ->
            calls.warmUp++
            calls.order.add("warmup")
            warmUp(engine)
        },
        closeEngine = {
            calls.close++
            calls.order.add("close")
        },
        logInfo = { logs.add(it) },
        logError = { message, _ -> errors.add(message) },
        clockMs = { 0L },
    )

    @Test
    fun carga_una_sola_vez_aunque_se_inicie_varias_veces() = runTest {
        val dispatcher = StandardTestDispatcher(testScheduler)
        val calls = Calls()
        val runtime = loader(this, dispatcher, calls)

        runtime.start()
        runtime.start()
        runtime.retry()
        runtime.start()
        advanceUntilIdle()

        assertEquals(ModelState.Ready, runtime.state.value)
        assertEquals(1, calls.create)
        assertEquals(1, calls.warmUp)
        assertEquals(0, calls.prepare)
        assertEquals(0, calls.close)

        // Ya listo: volver a pedir la carga no vuelve a crear el motor.
        runtime.start()
        runtime.retry()
        advanceUntilIdle()
        assertEquals(1, calls.create)
        assertEquals(1, calls.warmUp)
    }

    @Test
    fun prepara_crea_y_calienta_en_orden_antes_de_listo() = runTest {
        val dispatcher = StandardTestDispatcher(testScheduler)
        val calls = Calls()
        val logs = ArrayList<String>()
        var filesReady = false
        var stateDuringPrepare: ModelState? = null
        var stateDuringCreate: ModelState? = null
        var stateDuringWarmUp: ModelState? = null
        lateinit var runtime: ModelRuntime<FakeEngine>
        runtime = ModelRuntime(
            scope = this,
            dispatcher = dispatcher,
            modelFilesReady = { filesReady },
            prepareModel = { onProgress ->
                calls.prepare++
                calls.order.add("prepare")
                onProgress("Copiando datos del modelo…")
                stateDuringPrepare = runtime.state.value
                filesReady = true
            },
            createEngine = {
                calls.create++
                calls.order.add("create")
                stateDuringCreate = runtime.state.value
                FakeEngine()
            },
            warmUp = {
                calls.warmUp++
                calls.order.add("warmup")
                stateDuringWarmUp = runtime.state.value
                "ok ms=12 tokens=1"
            },
            closeEngine = { calls.close++ },
            logInfo = { logs.add(it) },
            clockMs = { 0L },
        )

        runtime.start()
        advanceUntilIdle()

        assertEquals(ModelState.Ready, runtime.state.value)
        assertEquals(listOf("prepare", "create", "warmup"), calls.order)
        val preparing = stateDuringPrepare as ModelState.PreparingModel
        assertEquals("Copiando datos del modelo…", preparing.message)
        assertEquals(ModelState.LoadingEngine, stateDuringCreate)
        assertEquals(ModelState.LoadingEngine, stateDuringWarmUp)
        assertTrue(logs.single().contains("modelo_listo"))
        assertTrue(logs.single().contains("ok ms=12 tokens=1"))
    }

    @Test
    fun awaitEngine_espera_hasta_que_termine_la_carga() = runTest {
        val dispatcher = StandardTestDispatcher(testScheduler)
        val calls = Calls()
        val gate = CompletableDeferred<Unit>()
        val runtime = loader(
            this,
            dispatcher,
            calls,
            create = {
                gate.await()
                FakeEngine()
            },
        )

        val waiting = async { runtime.awaitEngine() }
        runCurrent()

        assertFalse(waiting.isCompleted)
        assertEquals(ModelState.LoadingEngine, runtime.state.value)
        assertEquals(1, calls.create)

        gate.complete(Unit)
        advanceUntilIdle()

        assertTrue(waiting.isCompleted)
        assertNotNull(waiting.await())
        assertEquals(ModelState.Ready, runtime.state.value)
    }

    @Test
    fun fallo_al_crear_queda_en_error_y_el_reintento_recupera() = runTest {
        val dispatcher = StandardTestDispatcher(testScheduler)
        val calls = Calls()
        val errors = ArrayList<String>()
        var attempts = 0
        val runtime = loader(
            this,
            dispatcher,
            calls,
            create = {
                attempts++
                if (attempts == 1) throw IllegalStateException("Sin memoria")
                FakeEngine()
            },
            errors = errors,
        )

        runtime.start()
        advanceUntilIdle()

        assertEquals(ModelState.Failed("Sin memoria"), runtime.state.value)
        assertEquals(1, calls.create)
        assertEquals(0, calls.warmUp)
        assertTrue(errors.single().contains("Sin memoria"))

        // start() no reintenta solo: hace falta retry() (botón Reintentar).
        runtime.start()
        advanceUntilIdle()
        assertEquals(1, calls.create)

        runtime.retry()
        advanceUntilIdle()

        assertEquals(ModelState.Ready, runtime.state.value)
        assertEquals(2, calls.create)
        assertEquals(1, calls.warmUp)
        assertEquals(0, calls.prepare)
    }

    @Test
    fun fallo_en_el_calentamiento_cierra_el_motor_y_el_reintento_recupera() = runTest {
        val dispatcher = StandardTestDispatcher(testScheduler)
        val calls = Calls()
        var warmAttempts = 0
        val runtime = loader(
            this,
            dispatcher,
            calls,
            warmUp = {
                warmAttempts++
                if (warmAttempts == 1) throw IllegalStateException("calentamiento falló")
                "ok"
            },
        )

        runtime.start()
        advanceUntilIdle()

        assertEquals(ModelState.Failed("calentamiento falló"), runtime.state.value)
        assertEquals(1, calls.create)
        assertEquals(1, calls.close)

        runtime.retry()
        advanceUntilIdle()

        assertEquals(ModelState.Ready, runtime.state.value)
        assertEquals(2, calls.create)
        assertEquals(2, calls.warmUp)
        assertEquals(1, calls.close)
    }

    @Test
    fun awaitReady_avisa_si_la_carga_termino_en_error() = runTest {
        val dispatcher = StandardTestDispatcher(testScheduler)
        val calls = Calls()
        val runtime = loader(
            this,
            dispatcher,
            calls,
            create = { throw IllegalStateException("Modelo corrupto") },
        )
        runtime.start()
        advanceUntilIdle()

        try {
            runtime.awaitReady()
            fail("Debió lanzar IllegalStateException")
        } catch (e: IllegalStateException) {
            assertTrue(e.message.orEmpty().contains("Modelo corrupto"))
        }
    }
}
