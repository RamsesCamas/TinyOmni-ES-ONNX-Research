# 05 · H7: ventana de audio más corta en Preguntar

**Fecha:** 2026-12-17 · **Scripts:** `export/64_audio_window.py`, `export/66_audio_window_xm.py` · **Crudos:** `mediciones/h7_audio_window*.json(l)`, `mediciones/h7b_audio_window_xm*.json(l)`

## Pregunta
¿Se puede reducir la ventana de audio de 30 s, que fija 1500 tokens de audio y un prefill de 1725 en Preguntar, sin dañar el comportamiento del modelo?

## Por qué importa
En el teléfono, el tiempo al primer token de Preguntar lo dominan el prefill de 1725 tokens y el encoder de audio de 30 s. En x86 con 4 hilos son ≈ 6–8 s solo de prefill; en un teléfono, varias veces más.

## Antecedente
Recortar el audio **a su duración exacta** (sin relleno) destruye el EOS en la transcripción: WER de 21 % a 168 % (`00_estado_v1.0.0.md`, H-c). El modelo se entrenó siempre con 30 s rellenos de ceros. Aquí se prueba algo distinto: una ventana **fija** de W segundos, también rellena con ceros, con W·50 tokens de audio.

## Método
PyTorch fp32 + Whisper fp16 (como en el entrenamiento); log-mel calculado sobre W segundos; encoder de Whisper recortable (`TrimmableWhisperEncoder`); texto A y posiciones 1D (como el paquete). W ∈ {30, 20, 15, 10, 8, 5}.
1. **VizWiz-val, 50 fotos con pregunta hablada** (sin referencia): EOS, bucles y cambio de la respuesta contra W = 30.
2. **XM3600, 100 imágenes con pregunta hablada**: es la misma tarea del entrenamiento (las 8 plantillas de pregunta de la Phase 2). Keyword overlap contra el caption real, diferencia pareada contra W = 30 e IC 95 % por *bootstrap*.
3. **Transcripción, 100 clips de Common Voice ES:** WER y EOS para cada W.

## Resultados

### Preguntar contra la referencia (XM3600, 100 imágenes)
| W | Prefill | Keyword overlap | Δ contra 30 s (IC 95 %) | EOS | Bucles | Tokens medios |
|---|---|---|---|---|---|---|
| 30 | 1725 | 0.267 | — | 98 | 2 | 18.2 |
| 20 | 1225 | 0.271 | +0.004 (−0.012, +0.021) | 98 | 2 | 18.1 |
| 15 | 975 | 0.268 | +0.001 (−0.014, +0.017) | 99 | 1 | 16.2 |
| **10** | **725** | **0.273** | **+0.006 (−0.008, +0.019)** | 99 | 1 | 16.3 |

### Preguntar sin referencia (VizWiz-val, 50 fotos)
| W | EOS | Bucles | Respuesta idéntica a W = 30 | Keyword overlap contra la respuesta de W = 30 |
|---|---|---|---|---|
| 30 | 50 | 0 | — | — |
| 20 | 49 | 1 | 22/50 | 0.77 |
| 15 | 49 | 1 | 20/50 | 0.77 |
| 10 | 48 | 2 | 18/50 | 0.76 |
| 8 | 49 | 1 | 14/50 | 0.73 |
| 5 | 49 | 1 | 17/50 | 0.74 |

### Transcripción (Common Voice ES)
| W | Clips (≤ W s) | WER | EOS |
|---|---|---|---|
| 30 | 100 | 20.1 % | 100 |
| 20 | 100 | **20.3 %** | 100 |
| 15 | 100 | 33.3 % | 99 |
| 10 | 99 | 32.8 % | 97 |
| 8 | 88 | 72.4 % | 84 |
| 5 | 25 | 170 % | 23 |

## Lectura
1. **En Preguntar, la ventana corta no degrada la calidad medible.** Con 10 s, el keyword overlap contra los captions reales es igual al de 30 s (Δ = +0.006, IC −0.008 a +0.019), el EOS se mantiene (99/100) y los bucles no aumentan.
2. Las respuestas **cambian de redacción** en más de la mitad de los casos (VizWiz: 18/50 idénticas con 10 s), pero son paráfrasis de calidad equivalente. Los ejemplos están en `mediciones/h7_audio_window_items.jsonl`: «Etiqueta de un producto con letras en inglés…» frente a «Etiqueta de un producto de la marca Kirkland».
3. **La transcripción sí depende de la ventana:** con 20 s no cambia (20.3 %), pero con 15 s o menos el WER sube ≈ 13 pp. La transcripción no es un modo de la app. Aun así, indica que la representación del audio se degrada fuera de la distribución del entrenamiento. En Preguntar casi no se nota porque el modelo apenas usa la pregunta: responde con un caption (H-d).
4. Ganancia: con W = 10 el prefill baja de 1725 a 725 tokens (2.4× menos), el encoder de audio procesa 10 s en vez de 30 (≈ 3× menos) y la caché KV del decode es 2.4 veces más chica.

## Decisión (pendiente: punto de control A)
Opciones, de más a menos conservadora:
- **W = 20 s:** mantiene incluso la transcripción. Prefill de 1225 (−29 %).
- **W = 10 s (recomendada):** misma calidad medible en Preguntar, prefill de 725 (−58 %). La app tendría que limitar la grabación a 10 s; el PDF decía 30 s.
- W = 30 s: sin cambios.

Cambia la restricción C6 y el plan de la app (grabación máxima), así que lo decide Ramsés.

## Amenazas a la validez
- XM3600 se usó en el entrenamiento: la tarea está en la distribución, pero no mide generalización.
- Las preguntas son las 8 plantillas sintéticas del entrenamiento; con voces reales (otras personas, ruido de fondo) el efecto podría ser distinto. Falta probarlo con grabaciones reales en la pasantía.
- 100 imágenes: el IC de la diferencia pareada es de ± 0.015, así que no se detectarían pérdidas más pequeñas.
