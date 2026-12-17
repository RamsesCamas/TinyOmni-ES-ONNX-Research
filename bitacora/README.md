# Bitácora · TinyOmni-ES en la CPU de un smartphone

Registro cronológico del trabajo sobre el paquete ONNX de TinyOmni-ES-0.8B, escrito para servir de base al capítulo de despliegue de la tesis MCIT. Cada documento cita los comandos y los archivos de mediciones de los que salen sus cifras.

| # | Documento | Qué contiene |
|---|---|---|
| 00 | [`00_estado_v1.0.0.md`](00_estado_v1.0.0.md) | Cómo se construyó y validó el paquete publicado v1.0.0, hallazgos sobre el modelo y la cuantización |
| 01 | [`01_plan_optimizacion.md`](01_plan_optimizacion.md) | Pregunta, hipótesis H1–H10, instrumentos y rondas de medición |
| 02 | [`02_linea_base_x86.md`](02_linea_base_x86.md) | Desglose de la velocidad en x86 (referencia, no es el teléfono) |
| 03 | [`03_ronda_A_instrucciones.md`](03_ronda_A_instrucciones.md) | Cómo correr la medición en ARM (teléfono por adb o RPi 5). Resultados: pendientes |
| 04 | [`04_calidad_linea_base.md`](04_calidad_linea_base.md) | Calidad de v1.0.0 con el evaluador ampliado (VizWiz 100, XM3600 100, WER 100) |
| 05 | [`05_h7_ventana_audio.md`](05_h7_ventana_audio.md) | H7: con una ventana de 10 s, Preguntar mantiene la calidad y el prefill baja 2.4× |
| 06 | [`06_h11_freno_repeticiones.md`](06_h11_freno_repeticiones.md) | H11: el freno de repeticiones quita el 33 % del decode sin perder calidad |
| 07 | [`07_h8_prefill_por_bloques.md`](07_h8_prefill_por_bloques.md) | H8: el prefill por bloques es exacto y baja la RAM pico 20–31 % |
| 08 | [`08_h5_cuantizacion.md`](08_h5_cuantizacion.md) | H5: sensibilidad por capa; GPTQ en formato MatMulNBits = q4 sin pérdida medible |
| 09 | [`09_h6_poda_vocabulario.md`](09_h6_poda_vocabulario.md) | H6: vocabulario español ∪ ASCII, −16 % de bytes y 0 tokens perdidos |
| 10 | [`10_punto_control_A.md`](10_punto_control_A.md) | Decisiones pendientes para v1.1.0 |
| 11 | [`11_paridad_tolerante.md`](11_paridad_tolerante.md) | Paridad tolerante a empates con *teacher forcing* y controles negativos |
| 12 | [`12_v100_contra_rc_x86.md`](12_v100_contra_rc_x86.md) | v1.0.0 contra el candidato v1.1.0-rc en x86 (medición limpia) |
| — | [`mediciones/`](mediciones/) | JSONL crudos (velocidad, calidad) y resúmenes Markdown generados con `bench/summarize.py` |
| — | `RESULTADOS.md` | Síntesis final para la tesis (al cierre) |

Convenciones:
- **Velocidad:** mediana de ≥ 3 repeticiones (descartando el calentamiento), con IQR; tok/s de decode sin contar el primer token; TTFT desglosado por etapa.
- **Calidad:** siempre contra TinyOmni-ES en PyTorch fp32 (`export/60_eval_quality.py`).
- **Versiones:** `v1.0.0` es la etiqueta git del paquete publicado el 2026-12-17; el SPEC de esta fase es `../SPEC_OPTIMIZACION.md`.

## Tabla resumen viva

| Variante | Dispositivo | Decode tok/s (4 hilos, S=216) | TTFT Describir | TTFT Preguntar | Calidad (32 tokens = PyTorch, VizWiz 100) | Tamaño |
|---|---|---|---|---|---|---|
| q8 v1.0.0 (publicado) | x86 Core Ultra 7 265KF | 30.9 | 1.04 s | 7.13 s | 60/100; keyword overlap 0.276 | 1.37 GB |
| q4 v1.0.0 | x86 | 37.4 | 1.12 s | 7.89 s | 2/100; keyword overlap 0.233 | 0.84 GB |
| **v1.1.0-rc q4** (GPTQ + poda + 10 s + freno) | x86 | **52.3** | **1.14 s** | **2.94 s** | 13/100 exactos; keyword overlap **0.272** (PyTorch 0.271) | **0.93 GB** |
| v1.1.0-rc q8 | x86 | 34.2 | 1.09 s | 2.89 s | (q8) | 1.25 GB |
| (ronda en ARM) | teléfono de [pasante] (`telefono.py medir`, paquete de la pasantía) | pendiente | | | | |

La concordancia exacta de 32 tokens no sirve para comparar variantes de 4 bits (ver 08); la métrica de calidad de la tesis es el keyword overlap (y el WER).
