# 12 · v1.0.0 contra el candidato v1.1.0-rc en x86 (medición limpia)

**Fecha:** 2026-12-17 · **Equipo:** Intel Core Ultra 7 265KF (WSL2), sin otra carga · **Binario:** `bench/tinyomni_bench.cpp` compilado contra ORT 1.32.0 (el mismo código que corre en Android) · **Crudos:** `mediciones/x86_v100_vs_rc_limpio.jsonl` (+ `.md`)

## Qué se compara
- **v1.0.0 q8** (publicado, por defecto): decoder de 8 bits con `accuracy_level=4`, ViT fp16, audio w8 de 30 s, vocabulario completo, prefill entero y `max_new_tokens = 200`.
- **v1.0.0 q4**: decoder q4 RTN con `accuracy_level=0` y ViT q4 de onnx-community.
- **v1.1.0-rc q4**: decoder GPTQ de 4 bits podado + `next_token` con `accuracy_level=4` (H1, H5, H6), ViT fp16, audio w8 de **10 s** (H7), prefill por bloques de 256 (H8), freno de repeticiones y `max_new_tokens = 64` (H11).
- **v1.1.0-rc q8**: el decoder q8 podado, con lo demás igual que el rc q4.

## Decode (decoder sintético, contexto de 216, tok/s, mediana de 5)
| Decoder | 1 hilo | 2 hilos | 4 hilos | RSS |
|---|---|---|---|---|
| v1.0.0 q8 | 20.3 | 27.6 | 30.9 | 1.37 GB |
| v1.0.0 q4 (RTN, `accuracy_level=0`) | 14.8 | 25.4 | 37.4 | 0.66 GB |
| q4 RTN + `accuracy_level=4` (H1) | 27.1 | 39.7 | 47.0 | 0.88 GB |
| **rc q4: GPTQ + poda + `accuracy_level=4`** | **31.1** | **42.6** | **52.3** | 0.73 GB |
| rc q8: 8 bits + poda | 22.8 | 29.5 | 34.2 | 1.10 GB |

Contribución en q4 con 1 hilo: RTN 14.8 → `accuracy_level=4` 27.1 (**+83 %**) → poda 31.1 (**+15 %**). GPTQ no cambia la velocidad, solo la calidad, porque usa el mismo formato.

## Paquete completo sobre los 5 casos golden (4 hilos, mediana de 3)
| Paquete | Modo | image_encoder | audio_encoder | Prefill (tokens) | **TTFT** | Decode | RSS pico | Paridad |
|---|---|---|---|---|---|---|---|---|
| v1.0.0 q8 | Describir | 374 ms | — | 670 ms (216) | **1.04 s** | 28 tok/s | 1.81 GB | 5/5 |
| v1.0.0 q8 | Preguntar | 376 ms | 822 ms | 5.93 s (1725) | **7.13 s** | 23 tok/s | 3.08 GB | |
| v1.0.0 q4 | Describir | 346 ms | — | 776 ms (216) | 1.12 s | 37 tok/s | 0.86 GB | 5/5 |
| v1.0.0 q4 | Preguntar | 350 ms | 828 ms | 6.70 s (1725) | 7.89 s | 30 tok/s | 2.13 GB | |
| **rc q4** | Describir | 410 ms | — | 727 ms (216) | **1.14 s** | **45 tok/s** | 1.36 GB | **5/5 (paridad forzada completa)** |
| **rc q4** | Preguntar | 381 ms | **217 ms** | **2.35 s (725)** | **2.94 s** | **46 tok/s** | **1.66 GB** | |
| rc q8 | Describir | 393 ms | — | 698 ms (216) | 1.09 s | 31 tok/s | 1.67 GB | 5/5 |
| rc q8 | Preguntar | 374 ms | 217 ms | 2.29 s (725) | 2.89 s | 30 tok/s | 2.00 GB | |

## Lectura
1. **Preguntar es 2.4 veces más rápido hasta el primer token** (7.1 s → 2.9 s). Lo explica casi todo la ventana de audio de 10 s: prefill de 1725 a 725 tokens y encoder de audio de 822 a 217 ms.
2. **El decode de la variante por defecto propuesta (rc q4) es 1.5–1.7 veces el del q8 publicado**, con calidad medida igual a la de PyTorch (`08_h5_cuantizacion.md`).
3. **La RAM pico de Preguntar baja 46 %** (3.08 → 1.66 GB): decoder más chico, menos contexto y prefill por bloques.
4. Describir no cambia: su prefill ya era corto (216). Su TTFT lo dominan el ViT (≈ 0.4 s) y el prefill (≈ 0.7 s).
5. En x86 todo supera de sobra la meta de 15 tok/s. La pregunta abierta es el factor de ARM: con un teléfono 3–5 veces más lento, rc q4 quedaría en ≈ 10–17 tok/s y el q8 publicado en ≈ 6–10. La ronda A lo responde.

## Paridad en otros runtimes
- Binario C++ en x86 (q4 y q8 del rc): 10/10 casos con todos los pasos idénticos.
- Emulador Android x86_64 (la `libonnxruntime.so` del AAR): 5/5 en rc q4. Un caso (`d2_almohada`) cambia su secuencia libre por un casi empate en el paso 0 y pasa la paridad forzada. Es justo la situación para la que se diseñó el criterio (`11_paridad_tolerante.md`).
- Dato lateral: en el emulador x86_64 el decode es de ≈ 1 tok/s. La build x86_64 de ORT para Android no trae los kernels rápidos de MatMulNBits. No afecta a los teléfonos (ARM), pero confirma que la velocidad depende de la build y la arquitectura.
