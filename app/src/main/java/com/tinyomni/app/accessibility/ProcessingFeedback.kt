package com.tinyomni.app.accessibility

import android.content.Context
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.util.Log

/**
 * Aviso breve de «estoy procesando» para quien no puede ver la pantalla: un tono corto y una
 * vibración. Se usa antes de empezar a leer la respuesta por TTS.
 */
class ProcessingFeedback(context: Context) {

    private val appContext = context.applicationContext
    private val vibrator: Vibrator? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        appContext.getSystemService(VibratorManager::class.java)?.defaultVibrator
    } else {
        @Suppress("DEPRECATION")
        appContext.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
    }
    private val tone: ToneGenerator? = runCatching {
        ToneGenerator(AudioManager.STREAM_NOTIFICATION, 70)
    }.getOrNull()

    fun processingStart() {
        Log.d(TAG, "aviso de procesando")
        runCatching { tone?.startTone(ToneGenerator.TONE_PROP_BEEP, 150) }
        runCatching { vibrate(longArrayOf(0, 80), -1) }
    }

    /** Doble pulso corto: el micrófono ya está grabando y se puede hablar. */
    fun recordingStart() {
        Log.d(TAG, "aviso de grabando")
        runCatching { vibrate(longArrayOf(0, 45, 90, 45), -1) }
    }

    /** Un pulso corto: la grabación terminó y la app va a tomar la foto y procesar. */
    fun recordingStop() {
        Log.d(TAG, "aviso de fin de grabación")
        runCatching { vibrate(longArrayOf(0, 35), -1) }
    }

    private fun vibrate(pattern: LongArray, repeat: Int) {
        val v = vibrator ?: return
        if (v.hasVibrator()) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                v.vibrate(VibrationEffect.createWaveform(pattern, repeat))
            } else {
                @Suppress("DEPRECATION")
                v.vibrate(pattern, repeat)
            }
        }
    }

    fun release() {
        runCatching { tone?.release() }
    }

    companion object {
        private const val TAG = "ProcessingFeedback"
    }
}
