package com.tinyomni.app.inference

import com.tinyomni.app.domain.ModelState
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch

/**
 * Dueño del motor pesado (ONNX Runtime) durante toda la vida del proceso.
 *
 * Garantiza una sola carga por proceso aunque se llame a [start] muchas veces (rotar la
 * pantalla, volver de segundo plano, dos toques seguidos): el job activo y el estado se
 * protegen con [lock]. Orden de la carga: preparar archivos si faltan → crear el motor →
 * calentamiento → [ModelState.Ready]; si algo falla queda [ModelState.Failed] y [retry]
 * permite intentarlo de nuevo.
 *
 * Es genérico y no depende de Android ni de ONNX Runtime, para poder probarlo en la JVM
 * con un motor falso que cuente llamadas.
 */
class ModelRuntime<T>(
    private val scope: CoroutineScope,
    private val dispatcher: CoroutineDispatcher,
    private val modelFilesReady: () -> Boolean,
    private val prepareModel: suspend (onProgress: (String) -> Unit) -> Unit,
    private val createEngine: suspend () -> T,
    private val warmUp: suspend (T) -> String,
    private val closeEngine: (T) -> Unit,
    private val logInfo: (String) -> Unit = {},
    private val logError: (String, Throwable?) -> Unit = { _, _ -> },
    private val clockMs: () -> Long = { System.nanoTime() / 1_000_000L },
) : ModelLifecycle {

    private val _state = MutableStateFlow<ModelState>(ModelState.Idle)
    override val state: StateFlow<ModelState> = _state.asStateFlow()

    private val lock = Any()
    private var job: Job? = null

    @Volatile
    private var engine: T? = null

    override fun start() {
        synchronized(lock) {
            if (job?.isActive == true) return
            if (_state.value is ModelState.Ready) return
            if (_state.value is ModelState.Failed) return
            launchLoad()
        }
    }

    override fun retry() {
        synchronized(lock) {
            if (job?.isActive == true) return
            if (_state.value is ModelState.Ready) return
            launchLoad()
        }
    }

    private fun launchLoad() {
        job = scope.launch(dispatcher) { loadOnce() }
    }

    private suspend fun loadOnce() {
        val t0 = clockMs()
        try {
            if (!modelFilesReady()) {
                _state.value = ModelState.PreparingModel(PREPARING_MESSAGE)
                prepareModel { message ->
                    _state.value = ModelState.PreparingModel(message)
                }
                if (!modelFilesReady()) {
                    throw IllegalStateException("No se pudo preparar el modelo")
                }
            }
            val tPrepare = clockMs() - t0

            _state.value = ModelState.LoadingEngine
            val tCreate0 = clockMs()
            val newEngine = createEngine()
            val tCreate = clockMs() - tCreate0

            val tWarm0 = clockMs()
            val warmResult = try {
                warmUp(newEngine)
            } catch (t: Throwable) {
                // Si falla o se cancela el calentamiento, el motor recién creado se libera.
                runCatching { closeEngine(newEngine) }
                throw t
            }
            val tWarm = clockMs() - tWarm0

            engine = newEngine
            val total = clockMs() - t0
            _state.value = ModelState.Ready
            logInfo(
                "modelo_listo carga_engine_ms=$tCreate warmup_ms=$tWarm t_load_ms=$total " +
                    "prepara_ms=$tPrepare calentamiento=$warmResult",
            )
        } catch (e: CancellationException) {
            throw e
        } catch (t: Throwable) {
            logError("modelo_error: ${t.message ?: t::class.java.simpleName}", t)
            _state.value = ModelState.Failed(t.message ?: "No se pudo cargar el modelo")
        }
    }

    /**
     * Espera a que el motor esté listo y lo devuelve.
     * Lanza [IllegalStateException] si la carga terminó en error.
     */
    suspend fun awaitEngine(): T {
        if (_state.value is ModelState.Idle) start()
        val settled = awaitSettled()
        if (settled is ModelState.Failed) {
            throw IllegalStateException("No se pudo cargar el modelo: ${settled.message}")
        }
        return engine ?: throw IllegalStateException("El motor no está disponible")
    }

    override suspend fun awaitReady() {
        if (_state.value is ModelState.Idle) start()
        val settled = awaitSettled()
        if (settled is ModelState.Failed) {
            throw IllegalStateException("No se pudo cargar el modelo: ${settled.message}")
        }
    }

    private suspend fun awaitSettled(): ModelState =
        _state.first { it is ModelState.Ready || it is ModelState.Failed }

    /** Cancela la carga en curso y libera el motor. Solo para pruebas o cierre controlado. */
    fun close() {
        synchronized(lock) {
            job?.cancel()
            job = null
            engine?.let { runCatching { closeEngine(it) } }
            engine = null
            _state.value = ModelState.Idle
        }
    }

    companion object {
        const val PREPARING_MESSAGE = "Preparando el modelo…"
    }
}
