# 06 · H11: freno de repeticiones en el bucle greedy

**Fecha:** 2026-12-17 · **Script:** `export/67_repetition_stop.py` · **Crudos:** `mediciones/h11_repetition_stop.json`

## Pregunta
El modelo entra en bucles («Cartón de cartón con cajas de cartón de cartón de cartón…») hasta agotar `max_new_tokens = 200`. ¿Con qué frecuencia pasa, cuánto tiempo cuesta y se puede cortar sin perder calidad?

## Hallazgo previo
**Los bucles son una propiedad del modelo con greedy, no de la exportación:** PyTorch fp32 con audio de 30 s entra en bucle en 4/100 descripciones de XM3600, y ONNX q8 en las mismas 4. En el teléfono, cada bucle significa hasta 200 tokens (20–40 s a 5–10 tok/s) de texto sin sentido leído en voz alta.

## Regla
Al generar el token t: si el 4-grama que termina en t aparece por **tercera** vez, se detiene la generación y la salida se corta al inicio de su **segunda** aparición. Así queda una sola copia de la frase repetida. Se implementa en Kotlin en pocas líneas: un mapa de 4-gramas a sus posiciones. Además se probaron topes de `max_new_tokens` de 64 y 48.

## Método
El greedy es determinista: aplicar el freno equivale a truncar la salida ya generada. Se aplicó a las 100 descripciones de XM3600 (hasta 200 tokens) de q8, q4 y PyTorch, y se midió el keyword overlap contra el caption real antes y después.

## Resultados
| Salidas | Frenadas | Tokens generados (100 imágenes) | Ahorro | Keyword overlap antes → después |
|---|---|---|---|---|
| PyTorch fp32 | 4 | 2300 → 1547 | **32.7 %** | 0.2715 → 0.2716 |
| ONNX q8 v1.0.0 | 4 | 2289 → 1535 | **32.9 %** | 0.2757 → 0.2758 |
| ONNX q4 v1.0.0 | 3 | 2154 → 1596 | 25.9 % | 0.2335 → 0.2335 |

Con el freno puesto, ninguna salida pasa de 48 tokens: los topes de 64 y 48 no cambian nada adicional.

### Efecto sobre el WER (transcripción, 100 clips; `mediciones/h11_wer_con_freno.md`)
| Variante | WER sin freno | WER con freno | Salidas frenadas |
|---|---|---|---|
| q8 v1.0.0 | 19.31 % | 19.31 % | 0 |
| GPTQ (encoders de q8) | 19.61 % | 19.61 % | 0 |
| GPTQ + 8 bits sensibles (`mixL`) | **31.71 %** | **19.72 %** | 1 |

Un solo bucle («la casa de la ciudad de la ciudad de la ciudad…», 128 tokens) sumaba +12 pp de WER a una variante cuya transcripción es, por lo demás, igual de buena. Sin el freno, las métricas de una variante dependen de si le toca o no un bucle, y una comparación entre variantes puede decidirse por ruido.

## Lectura
1. **El freno ahorra un tercio de todo el decode en este conjunto sin costo de calidad.** Los 4 bucles se comían ≈ 750 de los ≈ 2300 tokens.
2. Acota el peor caso de latencia: el tiempo total de una respuesta deja de depender de si el modelo entra o no en un bucle.
3. Un tope de `max_new_tokens = 64` (C2, hoy 200) no cambia ninguna salida de este conjunto y sirve de seguro adicional.
4. **El freno también estabiliza la evaluación:** los bucles son raros y aleatorios entre variantes, y sin freno dominan el WER de quien los sufre.

## Decisión (pendiente: punto de control A)
Recomendación: freno de repeticiones (4-grama × 3) + `max_new_tokens = 64` en `reference.py`, `prompts.json` y el contrato de v1.1.0. Cambia las salidas en los casos de bucle (las mejora), así que lo aprueba Ramsés.

## Amenazas a la validez
- 100 imágenes y 4 bucles: la frecuencia de bucles (4 %) tiene un intervalo ancho (≈ 1–10 %).
- Una enumeración legítima podría repetir un 4-grama tres veces («de color rojo, de color azul, de color…»). No apareció en estos datos, pero la regla la cortaría.
