# 08 · H5: una cuantización de 4 bits que conserve la calidad

**Fecha:** 2026-12-17 · **Scripts:** `export/62_quant_lab.py` (sensibilidad y recetas RTN), `export/68_gptq.py` (GPTQ) · **Crudos:** `mediciones/h5_sens.jsonl`, `mediciones/h5_recipes.jsonl`, `mediciones/calidad.jsonl`

## Pregunta
q4 (RTN, bloque 32) es el formato más rápido para el teléfono: lee ≈ 0.49 GB por token contra 0.87 GB de q8. Pero pierde ≈ 14 % de keyword overlap (`04_calidad_linea_base.md`). ¿Se puede recuperar la calidad **sin salir del formato `MatMulNBits` estándar**, el que tiene kernels rápidos en ORT (incluido `accuracy_level=4`)?

## Restricción de diseño
Se descartaron HQQ (produce ceros flotantes, sin la ruta int8 rápida) y el k-quant de ORT (depende de `neural_compressor`). Todas las recetas escriben pesos uint4, escalas fp32 y ceros uint4 por bloque de 32, igual que el cuantizador de ORT. Así, la velocidad por byte es la misma que la de q4.

## Métrica rápida
KL(PyTorch ‖ ONNX) del siguiente token con *teacher forcing* sobre los primeros 32 tokens de PyTorch, en 20 casos de calibración (10 Describir y 10 Preguntar de VizWiz-val). Las finalistas pasan además por la evaluación completa (`60_eval_quality.py`).

## 1. Sensibilidad por grupo
Todo el decoder a 8 bits salvo un grupo a 4 bits (RTN, `accuracy_level=4`).

| Configuración | Parámetros a 4 bits | MB | KL media | ΔKL contra todo-8 bits | ΔKL por 100 M parámetros | 32 tokens = PyTorch |
|---|---|---|---|---|---|---|
| todo a 8 bits | 0 | 874 | 0.0031 | — | — | 12/20 |
| todo a 4 bits | 751.9 M | 486 | 0.1110 | +0.1079 | 0.0144 | 0/20 |
| DeltaNet `in_proj_qkv` | 113.2 M | 816 | 0.0072 | +0.0041 | 0.0036 | 9/20 |
| DeltaNet `in_proj_z` | 37.7 M | 854 | 0.0073 | +0.0042 | 0.0111 | 8/20 |
| DeltaNet `in_proj_a/b` | 0.6 M | 874 | 0.0034 | +0.0003 | (ruido) | 9/20 |
| DeltaNet `out_proj` | 37.7 M | 854 | 0.0189 | +0.0158 | 0.0420 | 3/20 |
| atención `q/k/v_proj` | 31.5 M | 858 | 0.0097 | +0.0066 | 0.0211 | 4/20 |
| atención `o_proj` | 12.6 M | 868 | 0.0144 | +0.0113 | **0.0901** | 7/20 |
| MLP `gate/up_proj` | 176.2 M | 783 | 0.0307 | +0.0276 | 0.0157 | 3/20 |
| MLP `down_proj` | 88.1 M | 829 | 0.0220 | +0.0189 | 0.0214 | 6/20 |
| `lm_head` | 254.3 M | 743 | 0.0193 | +0.0162 | 0.0064 | 6/20 |
| capas 0–3 (todo) | 82.9 M | 831 | 0.0213 | +0.0182 | 0.0219 | 8/20 |
| capas 20–23 (todo) | 82.9 M | 831 | 0.0316 | +0.0285 | **0.0344** | 4/20 |

Lectura:
- **Los daños son casi aditivos:** la suma de los grupos disjuntos (0.105) ≈ todo a 4 bits (0.108).
- **Lo más sensible por parámetro:**
  - las proyecciones de **salida**: atención `o_proj` (0.090) y DeltaNet `out_proj` (0.042);
  - las **últimas capas** (20–23, 0.034).
- **Lo menos sensible:** `in_proj_qkv` de DeltaNet (0.004) y `lm_head` (0.006). Por su tamaño, `lm_head` sigue aportando ΔKL = 0.016.
- **El daño está repartido:** con precisión mixta pura, reducir la KL a la mitad exige ≈ 170 M parámetros a 8 bits (+88 MB).

## 2. Recetas en el mismo formato
| Receta | Decoder MB | KL | 32 tokens = PyTorch (20) |
|---|---|---|---|
| RTN (= q4 v1.0.0) | 486 | 0.111 | 0 |
| RTN + búsqueda de recorte por MSE en cada bloque | 486 | 0.107 | 2 |
| **GPTQ** (grupos de 32, asimétrico, con búsqueda de recorte por grupo) | **486** | **0.037** | 4 |
| GPTQ + 8 bits en `o_proj` y `out_proj` | pendiente | | |
| GPTQ + 8 bits en capas 20–23, `o_proj` y `out_proj` | pendiente | | |

GPTQ (Frantar et al., 2023): cada columna se cuantiza y su error se compensa en las columnas que faltan, usando el Hessiano H = XᵀX de las entradas reales de la capa.
- Calibración: 80 secuencias de la app con su respuesta (64 Describir y 16 Preguntar, 42 660 tokens), con imágenes de XM3600 **distintas** de las de evaluación (índices 100–179) y las preguntas habladas del entrenamiento.
- Variante no secuencial: los Hessianos salen del modelo en precisión completa.
- Sin *act-order*, para no requerir `g_idx`.
- Tiempo: 3 min en la GPU.

**GPTQ reduce el error a la tercera parte con exactamente el mismo tamaño y formato**, así que la misma velocidad que q4.

## 3. Evaluación completa de las finalistas
(en curso: `calidad.jsonl`)

## Amenazas a la validez
- La KL de calibración usa 20 casos de VizWiz-val, que también forman parte del conjunto de evaluación completo. Las finalistas se juzgan por la evaluación completa (VizWiz, XM3600 y WER), no por la KL. La calibración de GPTQ no usa ninguna imagen de evaluación.
- Una sola corrida de GPTQ: no se midió su variación con otra muestra de calibración.
