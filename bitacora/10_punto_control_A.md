# 10 · Punto de control A: decisiones para v1.1.0

**Fecha:** 2026-12-17 · Estado: **decidido** (2026-12-17), salvo lo que depende de ARM (variante del ViT e hilos), que espera la ronda A.

## Lo que ya se sabe (x86 y calidad)
| # | Optimización | Efecto medido | ¿Cambia el comportamiento? | Reporte |
|---|---|---|---|---|
| H1 | `accuracy_level=4` en 4 bits | +55 % de decode con 1–2 hilos en x86; calidad idéntica (keyword overlap 0.231 contra 0.233) | no (numérico, sin efecto medible) | 02, 04 |
| H5 | **GPTQ** en vez de RTN para el decoder de 4 bits | keyword overlap 0.270 contra 0.260 (RTN) y 0.271 (PyTorch); KL 2.5–3× menor; WER 19.6 % | numérico | 08 |
| H6 | Vocabulario de salida español ∪ ASCII (131 525) + `next_token` | −16 % de bytes del decoder q4; 0 tokens fuera en 200 ejecuciones | **sí** (no puede escribir otros alfabetos) | 09 |
| H7 | Ventana de audio de 10 s | prefill de Preguntar 1725 → 725 (−58 %); encoder de audio 3× más barato; keyword overlap igual (Δ +0.006, IC −0.008/+0.019) | **sí** (C6; grabación máx. 10 s) | 05 |
| H8 | Prefill por bloques de 256 | exacto en fp32; −20–31 % de RAM pico | no | 07 |
| H11 | Freno de repeticiones (4-grama × 3) + `max_new_tokens = 64` | −33 % de tokens generados en XM3600 sin pérdida de keyword overlap; acota el peor caso | **sí** (corta los bucles) | 06 |
| — | ViT q4 de onnx-community | causa la mayor parte de la pérdida del paquete q4 v1.0.0 | — | 08 |

## Paquete candidato v1.1.0-rc (`staging/v1.1.0-rc/`, sin publicar)
| Variante | decoder | image_encoder | audio_encoder | embed | Total |
|---|---|---|---|---|---|
| **q4** (propuesta por defecto) | GPTQ 4 bits + podado + `next_token`, `accuracy_level=4` (410 MB) | ViT fp16 (205 MB)* | w8, ventana de 10 s (127 MB) | q4 (163 MB) | 0.93 GB |
| q8 | 8 bits + podado + `next_token`, `accuracy_level=4` | ViT fp16* | w8, 10 s | q4 | 1.25 GB |

\* Pendiente de la ronda A: si el ViT fp16 es lento en ARM, se cambia a w8 + int8 (7/10 tokens iguales a fp32) o a fp32.

`prompts.json` v2: ventana de 10 s (500 tokens de audio), `generation = {max_new_tokens: 64, prefill_chunk: 256, repetition_stop: {ngram: 4, count: 3}}`. `reference.py` v1.1.0 implementa todo esto; el contrato se regenera con las nuevas E/S (`next_token`) y la nueva sección de trampas.

## Resultado en x86 del candidato (`12_v100_contra_rc_x86.md`)
- rc q4 contra el q8 publicado: decode de 30.9 → 52.3 tok/s (4 hilos) y de 20.3 → 31.1 tok/s (1 hilo); TTFT de Preguntar de 7.1 → 2.9 s; RAM pico de 3.1 → 1.7 GB; tamaño de 1.37 → 0.93 GB.
- Paridad: 5/5 en q4 y q8, en x86 (Python y C++) y en el emulador de Android. Usa la paridad con *teacher forcing* y tolerancia a casi empates (`11_paridad_tolerante.md`).

## Decisiones que necesito de Ramsés
1. **Ventana de audio (H7):** 10 s (recomendada), 20 s o seguir con 30 s.
2. **Freno de repeticiones + tope de 64 tokens (H11):** sí (recomendado) o no.
3. **Poda de vocabulario (H6):** español ∪ ASCII (recomendada) o vocabulario completo.
4. **Variante por defecto:** q4 GPTQ (recomendada; misma calidad medida que q8 con el 56 % de los bytes por token) o q8.
5. **Criterio de calidad del SPEC:** cambiar «32 tokens idénticos ≥ q8 − 2» (inalcanzable para cualquier 4 bits) por «keyword overlap en XM3600 dentro del IC pareado de PyTorch y WER ≤ q8 + 1 pp», con la KL como métrica secundaria.
6. **Criterio de paridad de los golden:** paridad con *teacher forcing* y `tie_margin = 0.5` (`11_paridad_tolerante.md`), en vez de «32 tokens idénticos».
7. **Ronda A en el teléfono:** ya incluye el candidato (`bash bench/run_android.sh`). La necesito para cerrar el ViT, los hilos y las cifras de tok/s y TTFT en ARM.

## Decisión de Ramsés (2026-12-17)
Se aprobaron las recomendaciones 1–6:
- ventana de 10 s;
- freno de repeticiones + `max_new_tokens = 64`;
- poda español ∪ ASCII;
- **q4 GPTQ por defecto** (q8 como opción);
- criterio de calidad por keyword overlap y WER;
- paridad con *teacher forcing* y `tie_margin = 0.5`.

El ViT y los hilos se deciden con la ronda A.
