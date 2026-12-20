package com.tinyomni.app.inference

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class GreedyRulesTest {

    @Test
    fun freno_de_repeticiones_corta_al_inicio_de_la_segunda_aparicion() {
        val brake = RepetitionBrake(ngram = 4, count = 3)
        val tokens = ArrayList<Int>()
        val sequence = listOf(1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5)
        var cutAt = -1
        for ((i, tok) in sequence.withIndex()) {
            tokens.add(tok)
            val cut = brake.onToken(tokens)
            if (cut >= 0) {
                cutAt = cut
                break
            }
            // Hasta la tercera aparición no debe cortar.
            assertEquals("no debería cortar en el paso $i", -1, cut)
        }
        // El 4-grama (1,2,3,4) aparece en los índices 0, 5 y 10; se corta en occurrences[1] = 5.
        assertEquals(5, cutAt)
        val finalTokens = tokens.take(cutAt)
        assertEquals(listOf(1, 2, 3, 4, 5), finalTokens)
    }

    @Test
    fun el_freno_no_salta_con_menos_de_k_apariciones_ni_con_otro_ngrama() {
        val brake2 = RepetitionBrake(ngram = 4, count = 3)
        val tokens = ArrayList<Int>()
        for (t in listOf(1, 2, 3, 4, 9, 1, 2, 3, 4, 9, 9, 9)) {
            tokens.add(t)
            assertEquals(-1, brake2.onToken(tokens))
        }
        // N-grama distinto que aparece 3 veces: (9,9,9) no tiene 4 elementos; usamos 4-grama nuevo.
        val tokens2 = ArrayList<Int>()
        val brake3 = RepetitionBrake(ngram = 4, count = 3)
        var cut = -1
        for (t in listOf(7, 7, 7, 7, 8, 7, 7, 7, 7, 8, 7, 7, 7, 7)) {
            tokens2.add(t)
            cut = brake3.onToken(tokens2)
            if (cut >= 0) break
        }
        assertEquals(5, cut)
    }

    @Test
    fun parametros_invalidos_del_freno() {
        assertThrows(IllegalArgumentException::class.java) { RepetitionBrake(0, 3) }
        assertThrows(IllegalArgumentException::class.java) { RepetitionBrake(4, 1) }
    }

    @Test
    fun argmax_desempata_por_el_primero() {
        assertEquals(0, GreedyMath.argmax(floatArrayOf(1f, 1f, 1f)))
        assertEquals(2, GreedyMath.argmax(floatArrayOf(-5f, 0.5f, 3f, 2.9f)))
        assertEquals(1, GreedyMath.argmax(floatArrayOf(-2f, -1f, -3f)))
        assertThrows(IllegalArgumentException::class.java) { GreedyMath.argmax(FloatArray(0)) }
    }

    @Test
    fun top_two_y_top_k_ordenan_de_mayor_a_menor() {
        val logits = floatArrayOf(0.1f, 3.5f, -1f, 3.4f, 2f, 0.1f)
        val two = GreedyMath.topTwo(logits)
        assertEquals(1, two.first)
        assertEquals(3, two.second)
        assertEquals(0.1f, two.margin, 1e-6f)

        assertArrayEquals(intArrayOf(1, 3, 4, 0, 5), GreedyMath.topK(logits, 5))
        assertArrayEquals(intArrayOf(1, 3), GreedyMath.topK(logits, 2))
        assertArrayEquals(intArrayOf(1, 3, 4, 0, 5, 2), GreedyMath.topK(logits, 10))
        assertTrue(GreedyMath.topK(logits, 0).isEmpty())
        // Empate: gana el índice menor.
        assertArrayEquals(intArrayOf(0, 2, 1), GreedyMath.topK(floatArrayOf(1f, 0.5f, 1f), 3))
    }
}
