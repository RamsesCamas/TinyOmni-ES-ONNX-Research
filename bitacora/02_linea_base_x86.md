# 02 · Línea base de velocidad en x86

**Fecha:** 2026-12-17 · **Equipo:** Intel Core Ultra 7 265KF (20 núcleos, WSL2), ONNX Runtime 1.32.0 CPU EP · **Crudos:** `mediciones/x86_decoder_base.jsonl` (+ `.md`)

> x86 **no** es el objetivo: sirve para comparar variantes entre sí y para depurar. Las conclusiones sobre el teléfono salen de la ronda A en ARM.

## Pregunta
¿Cuánto tarda cada parte del decoder publicado, y qué variantes vale la pena llevar al teléfono?

## Método
`bench/bench.py decoder`: prefill sintético de S tokens (embeddings aleatorios) + 32 pasos de decode sin parar en EOS. 5 repeticiones + 2 de calentamiento; mediana. Variantes: `q8_pub` (8 bits, `accuracy_level=4`), `q4_pub` (4 bits, `accuracy_level=0`, como el publicado) y `q4_acc4` (H1: 4 bits con `accuracy_level=4`). Comando:
```
.venv/bin/python -P bench/bench.py decoder --graph work/cand/<v>/decoder.onnx --threads 1,2,4,8 --contexts 216,725,1725 --out bitacora/mediciones/x86_decoder_base.jsonl
```

## Resultados

### Decode (tok/s, mediana)
| Variante | Contexto | 1 hilo | 2 hilos | 4 hilos | 8 hilos |
|---|---|---|---|---|---|
| q8_pub | 216 | 18.4 | 24.6 | 28.5 | 24.6 |
| q8_pub | 725 | 17.4 | 23.1 | 26.9 | 26.1 |
| q8_pub | 1725 | 15.4 | 21.0 | 24.6 | 23.5 |
| q4_pub | 216 | 13.9 | 23.4 | 37.2 | 33.2 |
| q4_pub | 725 | 13.1 | 22.2 | 24.5* | 33.4 |
| q4_pub | 1725 | 11.5 | 19.0 | 25.0* | 28.7 |
| q4_acc4 | 216 | **21.5** | **36.8** | 38.3* | — |
| q4_acc4 | 725 | 20.8 | 34.1 | 35.0* | — |
| q4_acc4 | 1725 | 21.1 | 22.0* | — | — |

### Prefill (s, mediana)
| Variante | Contexto | 1 hilo | 2 hilos | 4 hilos | 8 hilos |
|---|---|---|---|---|---|
| q8_pub | 216 | 1.89 | 1.07 | 0.72 | 0.74 |
| q8_pub | 1725 | 16.18 | 9.05 | 6.21 | 6.22 |
| q4_pub | 216 | 2.26 | 1.30 | 0.83 | 0.75 |
| q4_pub | 1725 | 19.34 | 11.37 | 7.57 | 6.48 |
| q4_acc4 | 216 | 1.89 | 1.04 | 0.91* | — |
| q4_acc4 | 1725 | 15.52 | 11.26* | — | — |

\* Filas medidas mientras corrían otros trabajos (la caché de referencia de PyTorch y una prueba del emulador); se repetirán en limpio. El resto se midió sin otra carga.

### Desglose de un paso de decode (q8_pub, 4 hilos, S=216; medición aislada en memoria)
| Parte | ms/token | % |
|---|---|---|
| Paso completo | ≈ 35–38 | 100 % |
| `lm_head` solo (MatMulNBits 1024 × 248 320) | 9.0 | ≈ 25 % |
| Resto (24 capas) | ≈ 27 | ≈ 75 % |

En q4 publicado, `lm_head` cuesta 5.8 de ≈ 28 ms. Pasar los estados sin copiarlos (OrtValue) casi no cambia el tiempo en Python (35.3 contra 37.7 ms).

## Lectura
1. **H1 se sostiene en x86:** con 1 y 2 hilos, `accuracy_level=4` hace al q4 ≈ 55 % más rápido (21.5 contra 13.9 tok/s con 1 hilo; 36.8 contra 23.4 con 2). Es la ruta de cómputo int8 de MLAS, la que tiene kernels NEON en ARM (instrucciones *dot product* / *i8mm*).
2. **El decode escala mal con hilos** (q8: 18 → 28 tok/s de 1 a 4 hilos, y empeora con 8): está limitado por el ancho de banda de memoria, no por cómputo. En el teléfono, con menos ancho de banda, **los bytes por token mandan**: q4 lee ≈ 0.49 GB por token y q8 ≈ 0.87 GB.
3. **`lm_head` es un cuarto del decode** porque el vocabulario es enorme (248 320). Por eso vale la pena H6 (poda del vocabulario).
4. **El prefill de Preguntar (1725 tokens) cuesta 6–8 s incluso en x86 con 4 hilos.** En un teléfono será varias veces más: H7 (ventana de audio corta) y H8 (prefill por bloques) atacan el TTFT.
5. Estimación grosera para el teléfono (sin medir): si el ancho de banda efectivo es 3–5 veces menor, q4 con `accuracy_level=4` quedaría en ≈ 8–13 tok/s y q8 en ≈ 5–9 tok/s. Esto es solo una hipótesis para la ronda A.

## Amenazas a la validez
- WSL2 sobre un procesador híbrido (núcleos P y E) sin afinidad fija: la escala por hilos depende de qué núcleos asigne Windows.
- El decode sintético usa embeddings aleatorios; la tasa no depende del contenido, pero el prefill real incluye además los encoders.
