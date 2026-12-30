package com.tinyomni.app.ui

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.tinyomni.app.accessibility.ProcessingFeedback
import com.tinyomni.app.accessibility.SpeechChunker
import com.tinyomni.app.accessibility.TtsSpeaker
import com.tinyomni.app.capture.AudioRecorder
import com.tinyomni.app.capture.CameraBinder
import com.tinyomni.app.capture.CameraPreview
import com.tinyomni.app.capture.captureTo
import com.tinyomni.app.domain.InferenceMode
import com.tinyomni.app.domain.ModelState
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@Composable
fun MainScreen(
    state: MainUiState,
    onDescribe: (imagePath: String) -> Unit,
    onAsk: (imagePath: String, audioPath: String) -> Unit,
    onCancel: () -> Unit,
    onRetryPrepare: () -> Unit = {},
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val scope = rememberCoroutineScope()

    var hasCamera by remember { mutableStateOf(hasPermission(context, Manifest.permission.CAMERA)) }
    var hasMic by remember {
        mutableStateOf(hasPermission(context, Manifest.permission.RECORD_AUDIO))
    }
    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions(),
    ) {
        hasCamera = hasPermission(context, Manifest.permission.CAMERA)
        hasMic = hasPermission(context, Manifest.permission.RECORD_AUDIO)
    }

    LaunchedEffect(Unit) {
        if (!hasCamera || !hasMic) {
            permissionLauncher.launch(
                arrayOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO),
            )
        }
    }

    val binder = remember { CameraBinder(context, lifecycleOwner) }
    val recorder = remember { AudioRecorder() }
    val capturesDir = remember { File(context.filesDir, "capturas").apply { mkdirs() } }
    val speaker = remember { TtsSpeaker(context) }
    val feedback = remember { ProcessingFeedback(context) }
    val chunker = remember { SpeechChunker() }

    var cameraError by remember { mutableStateOf<String?>(null) }
    var isCapturing by remember { mutableStateOf(false) }
    var isRecording by remember { mutableStateOf(false) }
    var pendingAudio by remember { mutableStateOf<String?>(null) }

    DisposableEffect(Unit) {
        onDispose {
            recorder.cancel()
            binder.unbind()
            speaker.shutdown()
            feedback.release()
        }
    }

    LaunchedEffect(state.isRunning) {
        if (state.isRunning) binder.pause() else binder.resume()
    }

    // Aviso accesible al empezar (tono + vibración) y silencio si se cancela o falla.
    LaunchedEffect(state.isRunning) {
        if (state.isRunning) {
            speaker.stop()
            chunker.reset()
            feedback.processingStart()
        } else if (state.response == null) {
            speaker.stop()
        }
    }

    // Lee en voz alta la respuesta por trozos conforme llega; al terminar lee el resto.
    LaunchedEffect(state.response, state.isRunning) {
        val text = state.response ?: return@LaunchedEffect
        val chunk = chunker.next(text, final = !state.isRunning) ?: return@LaunchedEffect
        speaker.speak(chunk)
    }

    // Anuncia cada fase del modelo (preparando, cargando motor, listo o error).
    // Los cambios de mensaje dentro de PreparingModel no repiten el aviso.
    val modelAnnouncement = when (val ms = state.modelState) {
        ModelState.Idle -> null
        is ModelState.PreparingModel -> "Preparando el modelo"
        ModelState.LoadingEngine -> "Cargando el motor"
        ModelState.Ready -> "Modelo listo"
        is ModelState.Failed -> "No se pudo cargar el modelo. ${ms.message}"
    }
    LaunchedEffect(modelAnnouncement) {
        if (modelAnnouncement != null) speaker.speak(modelAnnouncement, flush = true)
    }

    // Si se toca Describir o Preguntar antes de Listo, se avisa que la consulta queda en espera.
    LaunchedEffect(state.isWaitingForModel) {
        if (state.isWaitingForModel) {
            speaker.speak(
                "El modelo todavía se está cargando. Tu consulta se hará en cuanto esté listo.",
                flush = true,
            )
        }
    }

    fun stamp(): String = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(Date())

    fun describe() {
        if (state.isRunning || isCapturing || isRecording) return
        val capture = binder.imageCapture
        if (capture == null) {
            cameraError = "La cámara todavía no está lista"
            return
        }
        isCapturing = true
        cameraError = null
        scope.launch {
            try {
                val file = File(capturesDir, "foto_${stamp()}.jpg")
                capture.captureTo(file, ContextCompat.getMainExecutor(context))
                onDescribe(file.absolutePath)
            } catch (e: Exception) {
                cameraError = e.message ?: "No se pudo tomar la foto"
            } finally {
                isCapturing = false
            }
        }
    }

    fun ask() {
        if (state.isRunning || isCapturing) return
        if (!isRecording) {
            // Graba primero: así la pregunta se captura completa desde el primer toque.
            val audio = File(capturesDir, "pregunta_${stamp()}.wav")
            cameraError = null
            try {
                speaker.stop()
                recorder.start(audio)
            } catch (e: Exception) {
                cameraError = e.message ?: "No se pudo iniciar la grabación"
                return
            }
            pendingAudio = audio.absolutePath
            isRecording = true
            feedback.recordingStart()
        } else {
            isRecording = false
            feedback.recordingStop()
            val audioPath = pendingAudio
            pendingAudio = null
            isCapturing = true
            cameraError = null
            scope.launch {
                try {
                    // La foto se toma al terminar la pregunta: coincide con lo que se está mostrando.
                    val audio = withContext(Dispatchers.IO) { recorder.stop() }
                    val capture = binder.imageCapture
                    if (audio == null || audioPath == null) {
                        cameraError = "No se alcanzó a grabar audio"
                    } else if (capture == null) {
                        cameraError = "La cámara todavía no está lista"
                    } else {
                        val photo = File(capturesDir, "foto_${stamp()}.jpg")
                        capture.captureTo(photo, ContextCompat.getMainExecutor(context))
                        onAsk(photo.absolutePath, audio.absolutePath)
                    }
                } catch (e: Exception) {
                    cameraError = e.message ?: "No se pudo tomar la foto"
                } finally {
                    isCapturing = false
                }
            }
        }
    }

    // Mientras el modelo se prepara o carga, los botones siguen activos: el toque queda en
    // espera y la consulta se hace al llegar a Listo. Solo se bloquean si la carga falló.
    val modelFailed = state.modelState is ModelState.Failed
    val canDescribe = !modelFailed && hasCamera && !state.isRunning && !isCapturing && !isRecording
    val canAsk = if (isRecording) {
        true
    } else {
        !modelFailed && hasCamera && hasMic && !state.isRunning && !isCapturing
    }

    val scrollState = rememberScrollState()
    LaunchedEffect(state.response) {
        if (state.response != null) {
            withFrameNanos { }
            scrollState.animateScrollTo(scrollState.maxValue)
        }
    }

    Scaffold(modifier = modifier.fillMaxSize()) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .padding(16.dp)
                .verticalScroll(scrollState),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Text(
                text = "TinyOmni-ES",
                style = MaterialTheme.typography.headlineMedium,
            )
            Text(
                text = "Motor: ${state.backendName}",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Text(
                text = when (state.modelState) {
                    ModelState.Ready -> "Modelo listo"
                    is ModelState.Failed -> "Error al cargar el modelo"
                    ModelState.Idle, is ModelState.PreparingModel, ModelState.LoadingEngine ->
                        "Cargando el modelo…"
                },
                style = MaterialTheme.typography.bodyMedium,
                color = if (state.modelState is ModelState.Ready) {
                    MaterialTheme.colorScheme.primary
                } else {
                    MaterialTheme.colorScheme.onSurfaceVariant
                },
            )

            Box(modifier = Modifier.fillMaxWidth().aspectRatio(3f / 4f)) {
                CameraPreview(
                    binder = binder,
                    modifier = Modifier.fillMaxSize(),
                    onError = { cameraError = it.message ?: "Error de cámara" },
                )
            }

            if (state.modelState !is ModelState.Ready) {
                Card(
                    colors = CardDefaults.cardColors(
                        containerColor = MaterialTheme.colorScheme.secondaryContainer,
                    ),
                ) {
                    Column(
                        modifier = Modifier.padding(12.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        when (val ms = state.modelState) {
                            is ModelState.PreparingModel -> {
                                Text(
                                    text = "Preparando el modelo (solo la primera vez)…",
                                    style = MaterialTheme.typography.bodyMedium,
                                )
                                Text(
                                    text = ms.message,
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                                LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                            }
                            ModelState.Idle, ModelState.LoadingEngine -> {
                                Text(
                                    text = "Cargando el motor…",
                                    style = MaterialTheme.typography.bodyMedium,
                                )
                                Text(
                                    text = "Creando las sesiones y calentando el modelo. " +
                                        "Ya puedes tocar Describir o Preguntar: la consulta espera a que esté listo.",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                                LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                            }
                            is ModelState.Failed -> {
                                Text(
                                    text = "No se pudo cargar el modelo: ${ms.message}",
                                    style = MaterialTheme.typography.bodyMedium,
                                )
                                TextButton(onClick = onRetryPrepare) {
                                    Text("Reintentar")
                                }
                            }
                            ModelState.Ready -> Unit
                        }
                    }
                }
            }

            if (!hasCamera || !hasMic) {
                Card(
                    colors = CardDefaults.cardColors(
                        containerColor = MaterialTheme.colorScheme.secondaryContainer,
                    ),
                ) {
                    Column(
                        modifier = Modifier.padding(12.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Text(
                            text = if (!hasCamera) {
                                "Falta permiso de cámara."
                            } else {
                                "Falta permiso de micrófono."
                            },
                            style = MaterialTheme.typography.bodyMedium,
                        )
                        TextButton(
                            onClick = {
                                permissionLauncher.launch(
                                    arrayOf(
                                        Manifest.permission.CAMERA,
                                        Manifest.permission.RECORD_AUDIO,
                                    ),
                                )
                            },
                        ) {
                            Text("Dar permiso")
                        }
                    }
                }
            }

            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                Button(
                    onClick = { describe() },
                    enabled = canDescribe,
                    modifier = Modifier.weight(1f),
                ) {
                    Text("Describir")
                }
                Button(
                    onClick = { ask() },
                    enabled = canAsk,
                    modifier = Modifier.weight(1f),
                ) {
                    Text(if (isRecording) "Detener y preguntar" else "Preguntar")
                }
            }

            if (state.isRunning) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    CircularProgressIndicator(
                        modifier = Modifier.size(24.dp),
                        strokeWidth = 3.dp,
                    )
                    Text(
                        text = when {
                            state.isWaitingForModel ->
                                "Esperando a que el modelo esté listo… tu consulta se hará en cuanto termine."
                            state.response != null -> "Generando respuesta…"
                            else -> "Procesando…"
                        },
                        style = MaterialTheme.typography.bodyMedium,
                        modifier = Modifier.weight(1f),
                    )
                    TextButton(onClick = onCancel) {
                        Text("Cancelar")
                    }
                }
            } else if (isRecording) {
                Text(
                    text = "Grabando… habla ahora. Toca «Detener y preguntar» cuando termines (máx. 10 s).",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.primary,
                )
            } else if (isCapturing) {
                Text(
                    text = "Tomando foto…",
                    style = MaterialTheme.typography.bodyMedium,
                )
            }

            (cameraError ?: state.error)?.let { error ->
                Card(
                    colors = CardDefaults.cardColors(
                        containerColor = MaterialTheme.colorScheme.errorContainer,
                    ),
                ) {
                    Text(
                        text = "Error: $error",
                        modifier = Modifier.padding(16.dp),
                        color = MaterialTheme.colorScheme.onErrorContainer,
                    )
                }
            }

            state.response?.let { response ->
                val modeLabel = if (state.lastMode == InferenceMode.PREGUNTAR) {
                    "Preguntar"
                } else {
                    "Describir"
                }
                Card(modifier = Modifier.fillMaxWidth()) {
                    Column(
                        modifier = Modifier.padding(16.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        Text(
                            text = if (state.isRunning) {
                                "Respondiendo ($modeLabel)…"
                            } else {
                                "Respuesta ($modeLabel)"
                            },
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.primary,
                        )
                        Text(
                            text = response,
                            style = MaterialTheme.typography.bodyLarge,
                        )
                    }
                }
            }
        }
    }
}

private fun hasPermission(context: Context, permission: String): Boolean =
    ContextCompat.checkSelfPermission(context, permission) == PackageManager.PERMISSION_GRANTED
