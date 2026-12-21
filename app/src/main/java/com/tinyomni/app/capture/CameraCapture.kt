package com.tinyomni.app.capture

import android.content.Context
import android.view.ViewGroup
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import kotlinx.coroutines.suspendCancellableCoroutine
import java.io.File
import java.util.concurrent.Executor
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

/**
 * Mantiene la sesión de CameraX (preview + ImageCapture) ligada al ciclo de vida de la Activity.
 * Se crea con `remember` en la pantalla y se libera con `unbind()` al salir.
 * Mientras corre una inferencia se puede llamar a [pause] para soltar la cámara y [resume] después.
 */
class CameraBinder(
    private val context: Context,
    private val lifecycleOwner: LifecycleOwner,
) {
    @Volatile
    var imageCapture: ImageCapture? = null
        private set

    private var provider: ProcessCameraProvider? = null
    private var previewView: PreviewView? = null
    private var onError: (Throwable) -> Unit = {}
    private var paused = false

    fun bind(previewView: PreviewView, onError: (Throwable) -> Unit) {
        this.previewView = previewView
        this.onError = onError
        if (!paused) bindInternal(previewView)
    }

    private fun bindInternal(view: PreviewView) {
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            if (paused) return@addListener
            try {
                val p = future.get()
                provider = p
                val preview = Preview.Builder().build().also {
                    it.setSurfaceProvider(view.surfaceProvider)
                }
                val capture = ImageCapture.Builder()
                    .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                    .build()
                p.unbindAll()
                p.bindToLifecycle(
                    lifecycleOwner,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    capture,
                )
                imageCapture = capture
            } catch (t: Throwable) {
                onError(t)
            }
        }, ContextCompat.getMainExecutor(context))
    }

    /** Suelta la cámara mientras la app piensa (libera CPU y memoria del preview). */
    fun pause() {
        paused = true
        imageCapture = null
        provider?.unbindAll()
    }

    /** Vuelve a enlazar el preview después de la inferencia. */
    fun resume() {
        if (!paused) return
        paused = false
        val view = previewView ?: return
        bindInternal(view)
    }

    fun unbind() {
        paused = true
        imageCapture = null
        provider?.unbindAll()
        provider = null
        previewView = null
    }
}

@Composable
fun CameraPreview(
    binder: CameraBinder,
    modifier: Modifier = Modifier,
    onError: (Throwable) -> Unit = {},
) {
    AndroidView(
        modifier = modifier,
        factory = { ctx ->
            PreviewView(ctx).apply {
                layoutParams = ViewGroup.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.MATCH_PARENT,
                )
                scaleType = PreviewView.ScaleType.FIT_CENTER
                implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                binder.bind(this, onError)
            }
        },
    )
}

/** Toma una foto JPEG y la guarda en [file]. */
suspend fun ImageCapture.captureTo(file: File, executor: Executor): File =
    suspendCancellableCoroutine { cont ->
        val options = ImageCapture.OutputFileOptions.Builder(file).build()
        takePicture(options, executor, object : ImageCapture.OnImageSavedCallback {
            override fun onImageSaved(outputFileResults: ImageCapture.OutputFileResults) {
                if (cont.isActive) cont.resume(file)
            }

            override fun onError(exception: ImageCaptureException) {
                if (cont.isActive) cont.resumeWithException(exception)
            }
        })
    }
