package com.tinyomni.app.accessibility

import android.content.Context
import android.speech.tts.TextToSpeech
import android.util.Log
import java.util.Locale

/**
 * Lee la respuesta en voz alta con el TTS de Android. Si el teléfono no tiene voz en español
 * intenta con el idioma del sistema; si aun así falla, la app sigue funcionando sin voz y deja
 * el aviso en logcat.
 */
class TtsSpeaker(context: Context) : TextToSpeech.OnInitListener {

    private var tts: TextToSpeech? = TextToSpeech(context.applicationContext, this)
    private var ready = false
    private var pendingText: String? = null
    private var utterance = 0

    override fun onInit(status: Int) {
        if (status != TextToSpeech.SUCCESS) {
            Log.w(TAG, "TTS no disponible (status=$status)")
            ready = false
            pendingText = null
            return
        }
        val engine = tts ?: return
        var result = engine.setLanguage(Locale.forLanguageTag("es-ES"))
        if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
            result = engine.setLanguage(Locale.getDefault())
        }
        if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
            Log.w(TAG, "No hay voz disponible para leer la respuesta")
            ready = false
            pendingText = null
            return
        }
        engine.setSpeechRate(1.0f)
        ready = true
        Log.i(TAG, "TTS listo")
        val pending = pendingText
        pendingText = null
        if (pending != null) speak(pending, flush = true)
    }

    /** Encola [text] para leerlo. Si [flush] es true, corta lo que se esté diciendo. */
    fun speak(text: String, flush: Boolean = false) {
        val clean = text.trim()
        if (clean.isEmpty()) return
        val engine = tts
        if (engine == null || !ready) {
            pendingText = when {
                flush || pendingText == null -> clean
                else -> pendingText + " " + clean
            }
            return
        }
        Log.d(TAG, "leer: $clean")
        val mode = if (flush) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
        engine.speak(clean, mode, null, "tinyomni-${utterance++}")
    }

    /** Calla la voz actual y descarta lo que estuviera en cola. */
    fun stop() {
        pendingText = null
        if (ready) tts?.stop()
    }

    fun shutdown() {
        pendingText = null
        if (ready) tts?.stop()
        ready = false
        tts?.shutdown()
        tts = null
    }

    companion object {
        private const val TAG = "TtsSpeaker"
    }
}
