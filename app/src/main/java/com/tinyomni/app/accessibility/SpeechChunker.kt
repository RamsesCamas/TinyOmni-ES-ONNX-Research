package com.tinyomni.app.accessibility

/**
 * Parte la respuesta en trozos que se puedan mandar a TTS conforme llega el texto.
 *
 * Mientras el modelo genera, se corta en el primer punto (o coma si ya hay suficiente texto);
 * al terminar la inferencia ([next] con `final = true`) se entrega el resto. Así no se repite
 * nada y se empieza a oír la respuesta antes de que el modelo termine.
 */
class SpeechChunker(
    private val minChars: Int = 20,
    private val maxChars: Int = 160,
) {
    private var consumed = 0

    fun reset() {
        consumed = 0
    }

    /** Devuelve el siguiente trozo listo para leer, o null si todavía conviene esperar más texto. */
    fun next(text: String, final: Boolean): String? {
        if (consumed >= text.length) {
            if (final) consumed = text.length
            return null
        }
        val pending = text.substring(consumed)
        val cut = if (final) pending.length else findCut(pending)
        if (cut <= 0) return null
        consumed += cut
        return pending.substring(0, cut).trim().takeIf { it.isNotEmpty() }
    }

    private fun findCut(pending: String): Int {
        var weak = -1
        for ((i, c) in pending.withIndex()) {
            when (c) {
                '.', '!', '?', '…', '\n' -> return i + 1
                ',', ';', ':' -> if (i + 1 >= minChars) weak = i + 1
            }
            if (i + 1 >= maxChars) {
                val window = pending.substring(0, i + 1)
                val space = window.lastIndexOf(' ')
                return if (space >= minChars) space + 1 else i + 1
            }
        }
        return weak
    }
}
