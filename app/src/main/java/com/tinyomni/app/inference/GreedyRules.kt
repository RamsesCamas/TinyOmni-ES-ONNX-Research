package com.tinyomni.app.inference

/** Paso de la traza de generación: dos mayores logits (índices en `logits`) y su margen. */
data class GenerationTraceStep(val first: Int, val second: Int, val margin: Float)

/**
 * Freno de repeticiones del bucle greedy: si el n-grama que termina en el token recién añadido
 * aparece por k-ésima vez, la salida se corta al inicio de su segunda aparición.
 *
 * Es la misma regla que `reference.py` (`generation.repetition_stop`, por defecto 4-grama × 3).
 * Se separa en una clase pura para poder probarla en la JVM sin ONNX Runtime.
 */
class RepetitionBrake(private val ngram: Int, private val count: Int) {
    private val seen = HashMap<List<Int>, MutableList<Int>>()

    init {
        require(ngram >= 1) { "ngram debe ser >= 1" }
        require(count >= 2) { "count debe ser >= 2 (se corta al inicio de la segunda aparición)" }
    }

    /**
     * Registra el estado actual de [tokens] (que ya incluye el token nuevo).
     * Devuelve el nuevo tamaño al que debe recortarse la lista, o -1 si no hay que cortar.
     */
    fun onToken(tokens: List<Int>): Int {
        if (tokens.size < ngram) return -1
        val start = tokens.size - ngram
        val g = tokens.subList(start, tokens.size).toList()
        val occurrences = seen.getOrPut(g) { ArrayList(count) }
        occurrences.add(start)
        return if (occurrences.size == count) occurrences[1] else -1
    }
}

/** Operaciones puras sobre logits: argmax, dos máximos (traza) y top-k. */
object GreedyMath {

    /** Índice del mayor valor (el primero en caso de empate, como `np.argmax`). */
    fun argmax(values: FloatArray): Int {
        require(values.isNotEmpty()) { "argmax de un arreglo vacío" }
        var best = 0
        var bestV = values[0]
        for (i in 1 until values.size) {
            val v = values[i]
            if (v > bestV) {
                bestV = v
                best = i
            }
        }
        return best
    }

    /** Dos mayores valores de `logits` y su margen (equivalente a `note()` de reference.py). */
    fun topTwo(values: FloatArray): GenerationTraceStep {
        require(values.size >= 2) { "topTwo necesita al menos 2 valores" }
        var i1 = -1
        var v1 = Float.NEGATIVE_INFINITY
        var i2 = -1
        var v2 = Float.NEGATIVE_INFINITY
        for (i in values.indices) {
            val v = values[i]
            if (v > v1) {
                i2 = i1
                v2 = v1
                i1 = i
                v1 = v
            } else if (v > v2) {
                i2 = i
                v2 = v
            }
        }
        return GenerationTraceStep(i1, i2, v1 - v2)
    }

    /** Índices de los [k] mayores valores, de mayor a menor (desempate: menor índice primero). */
    fun topK(values: FloatArray, k: Int): IntArray {
        require(k >= 0) { "k negativo" }
        val out = IntArray(minOf(k, values.size)) { -1 }
        for (i in values.indices) {
            val v = values[i]
            var at = out.size
            for (j in out.indices) {
                val b = out[j]
                if (b == -1 || v > values[b] || (v == values[b] && i < b)) {
                    at = j
                    break
                }
            }
            if (at < out.size) {
                for (j in out.size - 1 downTo at + 1) out[j] = out[j - 1]
                out[at] = i
            }
        }
        return out
    }
}
