# 09 · H6: poda del vocabulario de salida (`lm_head`)

**Fecha:** 2026-12-17 · **Script:** `export/63_vocab_prune.py` · **Crudos:** `mediciones/h6_vocab_*.json`

## Pregunta
`lm_head` (1024 × 248 320) es ≈ 25 % de cada paso de decode y 163 MB del decoder q4. La app solo produce español. ¿Se puede limitar la salida a un subconjunto del vocabulario sin cambiar lo que el modelo escribe?

## Método
1. **Subconjunto en español:** tokens que aparecen al tokenizar las 1 082 334 frases de `validated_sentences.tsv` de Common Voice ES y los 3600 captions en español de XM3600, con y sin espacio inicial. Se añaden los 256 tokens de un byte (cualquier texto sigue siendo representable) y todos los tokens añadidos (EOS incluidos).
2. **Cobertura**, medida sobre texto que no se usó para construirlo: las salidas de PyTorch fp32 en VizWiz-val (100 ejecuciones) y XM3600 (100). Se mide la fracción de tokens fuera del subconjunto, la masa de probabilidad fuera en cada paso (con *teacher forcing*) y los pasos con el argmax fuera.
3. **Grafo:** se recortan las filas de `lm_head` (MatMulNBits; las filas son independientes, así que el recorte es exacto también sobre GPTQ). Se añade `next_token = vocab_map[ArgMax(logits)]`, en ids originales.

## Resultados
| Subconjunto | Tokens | % del vocabulario | Tokens de PyTorch fuera | Pasos con argmax fuera | Masa fuera (media / máx.) | Decoder q4 |
|---|---|---|---|---|---|---|
| completo | 248 320 | 100 % | — | — | — | 486 MB |
| solo español (CV + XM3600) | 45 937 | 18.5 % | 16 / 3740 (0.43 %) | 15 / 1538 (1 %) | 1.7 % / **99.5 %** | 354 MB (−27 %) |
| **español ∪ tokens solo-ASCII** | **131 525** | 53 % | **0 / 3740** | **0 / 1538** | 0.26 % / 4.4 % | **411 MB (−16 %)** |

Los tokens que el subconjunto «solo español» pierde son justamente los importantes para el caso de uso:
- texto leído en la imagen: «TEXAS», «MLB», «DVD», «CD», «SSD», «Outstanding»;
- préstamos del inglés: «Laptop», «T-shirt».

La masa de 99.5 % fuera del subconjunto corresponde a un paso en el que el modelo quería escribir una de esas palabras.

## Lectura
1. **Un vocabulario construido solo con español rompe la lectura de etiquetas y marcas**, la función más útil de la app para una persona ciega. Se descarta.
2. **Con la unión de los tokens solo-ASCII, la cobertura es total** en las 200 ejecuciones. El ahorro baja a 16 % del decoder (≈ 76 MB menos por token leído). El vocabulario de Qwen tiene ≈ 128 k tokens ASCII (inglés, código), así que la unión no puede ser mucho más chica sin volver a perder texto en inglés.
3. Es una restricción de salida: **cambia el comportamiento**. El modelo ya no puede escribir caracteres de otros alfabetos (CJK, cirílico, árabe…), lo cual es deseable en una app en español. En lo medido, no cambia ningún token.

## Pendiente
- Evaluación completa de GPTQ + poda contra GPTQ sin poda (en curso: `calidad.jsonl`, `dec_gptq_vp__enc_q8`).
- Ganancia de velocidad en ARM (ronda A: `dec_threads_q4r_gptq_vp`).

## Decisión (punto de control A)
Recomendación: poda «español ∪ ASCII», con la salida `next_token` (la app ya no necesita leer 1 MB de logits por paso). La aprueba Ramsés.
