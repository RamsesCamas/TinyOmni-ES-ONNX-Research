# Bitácora · TinyOmni-ES en la CPU de un smartphone

Registro cronológico del trabajo sobre el paquete ONNX de TinyOmni-ES-0.8B, escrito para servir de base al capítulo de despliegue de la tesis MCIT. Cada documento cita los comandos y los archivos de mediciones de los que salen sus cifras.

| # | Documento | Qué contiene |
|---|---|---|
| 00 | [`00_estado_v1.0.0.md`](00_estado_v1.0.0.md) | Cómo se construyó y validó el paquete publicado v1.0.0, hallazgos sobre el modelo y la cuantización |
| 01 | [`01_plan_optimizacion.md`](01_plan_optimizacion.md) | Pregunta, hipótesis H1–H10, instrumentos y rondas de medición |
| 02 | [`02_linea_base_x86.md`](02_linea_base_x86.md) | Desglose de la velocidad en x86 (referencia, no es el teléfono) |
| 03 | `03_ronda_A_arm.md` | Primera medición en ARM (pendiente: la corre Ramsés) |
| … | un reporte por experimento | plantilla: pregunta · hipótesis · método · resultados · lectura · decisión · amenazas a la validez |
| — | [`mediciones/`](mediciones/) | JSONL crudos (velocidad, calidad) y resúmenes Markdown generados con `bench/summarize.py` |
| — | `RESULTADOS.md` | Síntesis final para la tesis (al cierre) |

Convenciones:
- **Velocidad:** mediana de ≥ 3 repeticiones (descartando el calentamiento), con IQR; tok/s de decode sin contar el primer token; TTFT desglosado por etapa.
- **Calidad:** siempre contra TinyOmni-ES en PyTorch fp32 (`export/60_eval_quality.py`).
- **Versiones:** `v1.0.0` es la etiqueta git del paquete publicado el 2026-12-17; el SPEC de esta fase es `../SPEC_OPTIMIZACION.md`.

## Tabla resumen viva

| Variante | Dispositivo | Decode tok/s (4 hilos, S=216) | TTFT Describir | TTFT Preguntar | Calidad (32 tokens = PyTorch, VizWiz 100) | Tamaño |
|---|---|---|---|---|---|---|
| q8 v1.0.0 | x86 Core Ultra 7 265KF | ver 02 | ver 02 | ver 02 | pendiente | 1.37 GB |
| q4 v1.0.0 | x86 Core Ultra 7 265KF | ver 02 | ver 02 | ver 02 | pendiente | 0.84 GB |
| (ronda A) | teléfono de Ramsés | pendiente | | | | |
