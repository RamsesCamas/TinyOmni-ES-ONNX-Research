package com.tinyomni.app.accessibility

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SpeechChunkerTest {

    @Test
    fun espera_si_el_texto_es_corto_y_corta_en_la_coma() {
        val chunker = SpeechChunker()
        assertNull(chunker.next("Túnel de madera", final = false))

        val parcial = "Túnel de madera con libros, una televisión"
        assertEquals(
            "Túnel de madera con libros,",
            chunker.next(parcial, final = false),
        )
        assertEquals("una televisión", chunker.next(parcial, final = true))
        assertNull(chunker.next(parcial, final = true))
    }

    @Test
    fun corta_en_punto_aunque_sea_una_frase_corta() {
        val chunker = SpeechChunker()
        assertEquals("Hola.", chunker.next("Hola. Esto sigue", final = false))
        assertEquals("Esto sigue", chunker.next("Hola. Esto sigue", final = true))
    }

    @Test
    fun no_repite_texto_entre_actualizaciones_parciales() {
        val chunker = SpeechChunker()
        val p1 = "Túnel de madera con libros, una televisión"
        assertEquals("Túnel de madera con libros,", chunker.next(p1, final = false))

        val p2 = "$p1 con un gato."
        assertEquals("una televisión con un gato.", chunker.next(p2, final = false))
        assertNull(chunker.next(p2, final = true))
    }

    @Test
    fun parte_texto_largo_sin_puntuacion_sin_pasarse_del_maximo() {
        val chunker = SpeechChunker(minChars = 10, maxChars = 30)
        val texto = "palabra ".repeat(30).trim()
        val partes = mutableListOf<String>()

        while (true) {
            val trozo = chunker.next(texto, final = false) ?: break
            partes.add(trozo)
        }
        chunker.next(texto, final = true)?.let(partes::add)

        assertTrue(partes.size > 1)
        partes.forEach { assertTrue("Trozo demasiado largo: $it", it.length <= 30) }
        assertEquals(texto, partes.joinToString(" ").replace(Regex("\\s+"), " "))
    }

    @Test
    fun si_el_texto_final_es_mas_corto_no_vuelve_a_leer() {
        val chunker = SpeechChunker()
        val hablado = chunker.next("Hola mundo. Extra", final = false)
        assertNotNull(hablado)
        assertEquals("Hola mundo.", hablado)
        assertNull(chunker.next("Hola mundo.", final = true))
    }
}
