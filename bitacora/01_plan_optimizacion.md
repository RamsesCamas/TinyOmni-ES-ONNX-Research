# 01 · Plan de optimización para CPU de smartphone

**Fecha:** 2026-12-17 · **Punto de partida:** `v1.0.0` · **SPEC:** `../SPEC_OPTIMIZACION.md`

## Pregunta
¿Qué hace falta para que TinyOmni-ES-0.8B, corriendo solo con ONNX Runtime en la CPU de un teléfono, genere a **≥ 5 tok/s (mínimo) y ≥ 15 tok/s (meta)** y responda en un tiempo razonable, sin perder calidad respecto de v1.0.0?

## Por qué no basta con la cifra de x86
En x86 (Core Ultra 7 265KF) el paquete publicado ya decodifica a 23–28 tok/s (q8) y 30–36 tok/s (q4). Pero:
1. La velocidad del decode depende de que exista un **kernel optimizado** para el formato del peso en la arquitectura. En x86, q8 sin `accuracy_level=4` caía a 1.2 tok/s; en la build x86_64 de Android, incluso q4 decodificó a 0.6 tok/s en el emulador. **En ARM no sabemos todavía qué formatos tienen kernel NEON rápido.**
2. Un teléfono tiene de 3 a 10 veces menos ancho de banda de memoria y menos núcleos grandes. El decode de un LLM lee todos los pesos una vez por token: con 0.75 B parámetros, q8 lee ≈ 0.87 GB por token y q4 ≈ 0.49 GB.
3. Las respuestas son cortas (≈ 10–25 tokens), así que el **tiempo al primer token (TTFT)** pesa tanto como la tasa: en Preguntar el prefill es de 1725 tokens (6.3 s en x86).

## Hipótesis (cada una con su experimento y su reporte)

| Id | Hipótesis | Cambia el comportamiento | Experimento |
|---|---|---|---|
| H1 | q4 con `accuracy_level=4` (cómputo int8 por bloques) es la ruta más rápida en ARM (kernels NEON dot/i8mm) | numérico, leve | ronda A + calidad |
| H2 | Hilos = núcleos grandes, afinidad y *spinning* cambian la tasa de forma apreciable | no | ronda A |
| H3 | Devolver `next_token` desde el grafo evita mover 1 MB de logits por token a Java | no | x86 + contrato |
| H4 | Pasar `present_*` → `past_*` sin copias a Java es obligatorio en la app | no | contrato |
| H5 | Una receta de 4 bits mejor (algoritmo, bloque, precisión mixta) da la velocidad de q4 con calidad cercana a q8 | numérico | `61_*`, `62_*` |
| H6 | Podar el vocabulario de `lm_head` (248 320 → subconjunto en español) quita hasta ~25 % del decode | **sí** | `63_*` |
| H7 | Una ventana de audio más corta (p. ej. 10 s) mantiene el comportamiento en Preguntar y reduce el prefill 2.4× | **sí** (cambia C6) | `64_*` |
| H8 | El prefill por bloques da tokens idénticos y acota la RAM pico | no | `65_*` |
| H9 | La variante del ViT y del audio debe elegirse por su velocidad en ARM (fp16 puede no tener kernels) | numérico | ronda A |
| H10 | El tiempo de carga de sesiones se reduce con grafos preoptimizados | no | ronda A |

## Instrumentos
- `bench/bench.py` (Python) y `bench/tinyomni_bench.cpp` (C++ con la API de ORT; el mismo binario para Android arm64 y Linux x64). Ambos reproducen el pipeline de `reference.py`; el binario C++ reproduce los 10/10 casos golden en x86 y en el emulador de Android.
- `bench/run_android.sh`: la ronda completa en un teléfono por adb (un comando). `bench/run_rpi.sh`: la misma ronda en una Raspberry Pi 5.
- `bench/summarize.py`: JSONL → tablas Markdown.
- `export/60_eval_quality.py`: calidad contra PyTorch fp32 (en construcción).

## Rondas en ARM (las corre Ramsés)
- **Ronda A:** variantes existentes y candidatas que solo cambian el grafo: tasa por hilos, contexto, prefill por bloques, encoders y paquetes completos sobre golden (equivale a G0).
- **Ronda B:** el paquete v1.1.0 final.

## Puntos de decisión
- **A:** con la ronda A y los experimentos de calidad, Ramsés elige la variante por defecto y si se aprueban H6 y H7.
- **B:** con la ronda B, se publica v1.1.0.
