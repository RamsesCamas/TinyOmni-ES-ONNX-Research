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
| RTN + 8 bits en `o_proj` y `out_proj` (50 M parámetros) | 512 | 0.081 | 1 |
| RTN + 8 bits en `o_proj`, `out_proj`, `down_proj` y atención `q/k/v` (170 M) | 574 | 0.060 | 2 |
| la anterior + búsqueda de recorte | 574 | 0.057 | 0 |
| GPTQ + 8 bits en `o_proj` y `out_proj` | 512 | 0.028 | 3 |
| GPTQ + 8 bits en capas 20–23, `o_proj` y `out_proj` (125 M) | 551 | **0.022** | 6 |

GPTQ (Frantar et al., 2023): cada columna se cuantiza y su error se compensa en las columnas que faltan, usando el Hessiano H = XᵀX de las entradas reales de la capa.
- Calibración: 80 secuencias de la app con su respuesta (64 Describir y 16 Preguntar, 42 660 tokens), con imágenes de XM3600 **distintas** de las de evaluación (índices 100–179) y las preguntas habladas del entrenamiento.
- Variante no secuencial: los Hessianos salen del modelo en precisión completa.
- Sin *act-order*, para no requerir `g_idx`.
- Tiempo: 3 min en la GPU.

**GPTQ reduce el error a la tercera parte con exactamente el mismo tamaño y formato**, así que la misma velocidad que q4.

## 3. Evaluación completa: aislar el decoder

**Hallazgo importante.** La primera evaluación completa de GPTQ se lanzó por error con los encoders del paquete q4, cuyo ViT es el q4 de onnx-community. Con ese ViT, la KL de GPTQ en Describir salía 0.110, no 0.04. Se repitió con los encoders del paquete q8 (ViT fp16, audio w8 y embeddings q4), los mismos de la KL de calibración. Así **cada diferencia es solo del decoder**. La corrida mezclada se descartó (`work/descartado_*`).

| Decoder (encoders de q8) | MB | VizWiz D: 32 = PT | VizWiz P: 32 = PT | KL D / P | Keyword overlap XM3600 | Δ contra PyTorch (pareado) | WER |
|---|---|---|---|---|---|---|---|
| q8 v1.0.0 | 873 | 34/50 | 26/50 | 0.003 / 0.003 | 0.2757 | +0.004 (−0.012, +0.021) | 19.31 % |
| **q4 GPTQ** | **486** | 9/50 | 4/50 | **0.043 / 0.036** | **0.2704** | **−0.001 (−0.021, +0.019)** | **19.61 %** |
| q4 RTN (`accuracy_level=4`) | 486 | 3/50 | 2/50 | 0.103 / 0.108 | 0.2597 | −0.012 (−0.039, +0.015) | 20.43 % |
| *paquete q4 v1.0.0 (RTN + ViT q4)* | 841 en total | 2/50 | 0/50 | 0.170 / 0.212 | 0.2335 | **−0.038 (−0.068, −0.008)** | 20.73 % |

Pareado contra q8 v1.0.0: GPTQ Δ −0.005 (−0.027, +0.017); RTN Δ −0.016 (−0.042, +0.012); paquete q4 Δ −0.042 (−0.070, −0.012). Crudos en `mediciones/h5_pareado_xm.txt`.

## Lectura
1. **El decoder q4 GPTQ no se distingue de PyTorch ni de q8 en las métricas de la tesis** (keyword overlap y WER), con el tamaño y el formato de q4. Su KL (~0.04) es 2.5–3 veces menor que la de RTN.
2. **La pérdida del paquete q4 v1.0.0 venía sobre todo del ViT q4 de onnx-community** (−0.026 de keyword overlap), no del decoder RTN (−0.012). La variante de ViT debe elegirse con la ronda A en ARM (fp16, fp32, w8 o w8 + int8). El ViT q4 de onnx-community queda descartado.
3. **La coincidencia exacta de 32 tokens no sirve como criterio para 4 bits:** ninguna receta de 4 bits pasa de 9/50, aunque la calidad medida sea igual a la de PyTorch. Mide fidelidad numérica, no calidad. El criterio `[propuesto]` del SPEC («32 tokens idénticos ≥ q8 − 2») era demasiado estricto. Se propone sustituirlo por keyword overlap y WER, con la KL como métrica secundaria. Lo decide Ramsés.
4. **Precisión mixta sobre GPTQ (`mixL`, 551 MB, +13 % de bytes por token):**
   - KL de 0.025 (Describir) y 0.023 (Preguntar), ≈ 40 % menos que GPTQ solo; concordancia en Preguntar de 9/50 contra 4/50.
   - Keyword overlap de 0.2678, igual dentro del ruido.
   - WER de 31.7 % sin freno, por un único bucle; 19.7 % con el freno de H11.
   - Conclusión: mejora la fidelidad numérica, pero no las métricas de la tesis. Queda como opción, no como variante por defecto.
5. **GPTQ + poda de vocabulario (H6, 410 MB):** keyword overlap de 0.2719 (contra 0.2704 sin poda), mismos tokens en VizWiz (9/50 y 4/50) y mismo top-1. La poda no cambia nada medible.

## Amenazas a la validez
- La KL de calibración usa 20 casos de VizWiz-val, que también forman parte del conjunto de evaluación completo. Las finalistas se juzgan por la evaluación completa (VizWiz, XM3600 y WER), no por la KL. La calibración de GPTQ no usa ninguna imagen de evaluación.
- Una sola corrida de GPTQ: no se midió su variación con otra muestra de calibración.
