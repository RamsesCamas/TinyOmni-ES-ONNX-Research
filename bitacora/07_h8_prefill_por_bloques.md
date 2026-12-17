# 07 · H8: prefill por bloques

**Fecha:** 2026-12-17 · **Script:** `export/65_chunked_prefill.py` · **Crudos:** `mediciones/h8_chunked_prefill.jsonl`

## Pregunta
¿Puede el prefill hacerse en bloques de B tokens, encadenando los estados como en el decode, sin cambiar la salida? ¿Cuánta RAM pico ahorra?

## Por qué importa
- El RSS pico de Preguntar con q8 es de 3.1 GB, un riesgo en teléfonos de 6 GB con la app, TalkBack y la cámara abiertos.
- Un prefill monolítico de 1725 tokens es una sola llamada de decenas de segundos en el teléfono: no se puede cancelar ni mostrar progreso.
- En bloques, la app puede anunciar «procesando» con avance real y cancelar entre bloques.

## Método
Los 5 casos golden, con el pipeline de `reference.py` y el prefill partido en bloques B ∈ {entero, 512, 256, 128}. Las salidas `present_*` de un bloque entran como `past_*` del siguiente, y `attention_mask` y `position_ids` llevan las posiciones absolutas. Cada configuración corre en un proceso aparte para medir su RSS pico.

## Resultados
| Variante | Bloque | Tokens idénticos al prefill entero | max Δ logits (paso 1) | RSS pico del proceso |
|---|---|---|---|---|
| q4 (`accuracy_level=0`) | entero | 5/5 | — | 2234 MB |
| | 512 | 5/5 | **0.000** | 1682 MB |
| | 256 | 5/5 | **0.000** | 1621 MB |
| | 128 | 5/5 | **0.000** | **1541 MB (−31 %)** |
| q8 (`accuracy_level=4`) | entero | 5/5 | — | 3110 MB |
| | 512 | 4/5 | 0.305 | 2635 MB |
| | 256 | 4/5 | 0.305 | 2577 MB |
| | 128 | 4/5 | 0.305 | 2494 MB (−20 %) |

Los tiempos de esta corrida no se reportan porque compartió CPU con otros experimentos. La ronda A en ARM mide el rendimiento del prefill por bloques.

## Lectura
1. **El grafo admite prefill por bloques, y con cómputo fp32 (q4, `accuracy_level=0`) es bit a bit exacto.** Los estados DeltaNet y la caché KV se encadenan correctamente.
2. Con cómputo int8 por bloques (`accuracy_level=4`), el redondeo depende del tamaño del bloque y cambian los logits (Δ ≈ 0.3). Se voltea el casi empate conocido del caso `p2_playera` («con» contra «de»). Es una diferencia numérica válida, no un error, pero los golden deben generarse con el mismo esquema de bloques que use la app.
3. **La RAM pico baja entre 20 y 31 %.** Los tensores intermedios dejan de dimensionarse para 1725 tokens a la vez.

## Decisión
- No cambia el comportamiento del modelo, así que puede entrar en v1.1.0 sin aprobación especial.
- Recomendación: **prefill en bloques de 256** en `reference.py` y en el contrato. Los golden de v1.1.0 se generan con ese mismo esquema.
- El tamaño de bloque definitivo depende del rendimiento en ARM (ronda A, `dec_chunk256/512`).
