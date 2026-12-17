# Resultados: optimización de TinyOmni-ES-0.8B para CPU de smartphone

*Síntesis para el capítulo de despliegue de la tesis. Estado: 2026-12-17. Cifras en x86 completas; la columna de ARM se completa con la ronda A (`03_ronda_A_instrucciones.md`).*

## 1. Problema
TinyOmni-ES-0.8B (Qwen3.5-0.8B con 18 capas Gated DeltaNet y 6 de atención, más Whisper-small y un proyector de audio) debe correr en la CPU de un teléfono con ONNX Runtime para una app de asistencia visual. La meta es generar a ≥ 5 tok/s, idealmente 15, con un tiempo al primer token tolerable y sin perder calidad. El paquete inicial (v1.0.0) se construyó primero para ser fiel a PyTorch; esta fase lo optimiza.

## 2. Método
- **Velocidad:** benchmark nativo en C++ (`bench/tinyomni_bench.cpp`). Es el mismo código para Android arm64 y x64, con la `libonnxruntime.so` 1.32.0 del AAR oficial. Mide prefill, decode y tiempo al primer token por etapa, y RSS; mediana de ≥ 3 repeticiones tras calentamiento.
- **Calidad** contra PyTorch fp32, siempre con la tubería ONNX completa (`export/60_eval_quality.py`):
  - keyword overlap en XM3600 (100 imágenes, la métrica del artículo), con IC 95 % pareado por *bootstrap*;
  - WER en Common Voice ES (100 clips);
  - en VizWiz-val (50 fotos × 2 modos): KL del siguiente token con *teacher forcing* y concordancia exacta de 32 tokens.
- **Protocolo de integridad:** SPEC congelado, registro de restricciones (`CONSTRAINTS.md`) y un reporte por experimento con su comando y sus datos crudos (`bitacora/00–12`, `mediciones/`).

## 3. Hallazgos principales
1. **La disponibilidad de kernels manda sobre la teoría.** El mismo q8 decodificaba a 1.2 tok/s o a 25 tok/s en x86 según `accuracy_level`. En la build x86_64 de Android, el q4 no pasa de ≈ 1 tok/s. La velocidad depende del formato del peso y de que exista un kernel para la arquitectura; por eso la medición en ARM es imprescindible.
2. **El decode está limitado por la memoria, no por el cómputo.** Escala poco con los hilos (q8: 18 → 28 tok/s de 1 a 4 hilos). Reducir los bytes leídos por token (4 bits y poda de `lm_head`) es la palanca principal.
3. **Cuantización:** la pérdida de calidad del paquete q4 de v1.0.0 (−0.038 de keyword overlap, significativa) venía sobre todo del **ViT q4 de onnx-community** (−0.026), y menos del decoder RTN (−0.012). **GPTQ en el formato estándar `MatMulNBits`** (grupos de 32, asimétrico, calibrado con 80 secuencias de la app) deja al decoder de 4 bits sin pérdida medible: Δ = +0.000, IC −0.021/+0.022. Tiene el mismo tamaño y la misma velocidad que RTN y una KL 2.5–3× menor.
4. **La sensibilidad a la cuantización es heterogénea:**
   - las proyecciones de salida (atención `o_proj`: 0.090 de ΔKL por 100 M parámetros; DeltaNet `out_proj`: 0.042) y las últimas capas (0.034) son las más sensibles;
   - DeltaNet `in_proj_qkv` (0.004) y `lm_head` (0.006) son las menos sensibles;
   - los daños por grupo son aditivos.
5. **La ventana de audio se puede acortar si se mantiene el relleno.** Recortar el audio a su duración exacta destruye el EOS (WER 21 % → 168 %). Una ventana **fija** de 10 s rellena con ceros conserva la calidad de Preguntar (Δ keyword overlap +0.006, IC −0.008/+0.019) y reduce el prefill de 1725 a 725 tokens. La transcripción sí se degrada por debajo de 20 s: el modelo depende de la longitud de audio vista en el entrenamiento.
6. **El modelo base entra en bucles** en ≈ 4 % de las respuestas, con greedy y en PyTorch también. Un freno de repeticiones (4-grama × 3) quita el 33 % de los tokens generados sin pérdida de calidad y estabiliza las métricas: un solo bucle sumaba +12 pp de WER a una variante.
7. **La paridad exacta de tokens no es un criterio robusto** con cómputo int8 y kernels distintos, porque los golden tienen casi empates (márgenes de 0.03 a 0.2 logits). La paridad con *teacher forcing* y tolerancia a casi empates acepta los volteos legítimos y detecta los errores de implementación reales (BGR, estados mal encadenados).
8. **El decoder es casi insensible a la posición absoluta durante el decode:** desplazar o congelar las posiciones de los tokens generados no cambia la salida. Es coherente con el *rotary* parcial (64 de 256 dimensiones), θ = 10⁷ y solo 6 capas de atención.

## 4. Resultado: v1.0.0 contra v1.1.0

| Métrica | v1.0.0 q8 (publicado) | **v1.1.0 q4** | x86 | ARM (teléfono) |
|---|---|---|---|---|
| Decode, 1 hilo | 20.3 tok/s | **31.1 tok/s** | ✓ | pendiente |
| Decode, 4 hilos | 30.9 tok/s | **52.3 tok/s** | ✓ | pendiente |
| Tiempo al primer token, Describir | 1.04 s | 1.14 s | ✓ | pendiente |
| Tiempo al primer token, Preguntar | 7.13 s | **2.94 s** | ✓ | pendiente |
| RAM pico, Preguntar | 3.08 GB | **1.66 GB** | ✓ | pendiente |
| Tamaño del paquete | 1.37 GB | **0.93 GB** | | |
| Keyword overlap XM3600 (PyTorch 0.2715) | 0.2757 | **0.2719** | | |
| WER CV-ES | 19.3 % | 19.6 % | | |

### Ablación acumulada del decode (x86, 1 hilo, contexto de 216)
| Paso | tok/s | Δ |
|---|---|---|
| q4 RTN, `accuracy_level=0` (v1.0.0) | 14.8 | — |
| + `accuracy_level=4` (H1) | 27.1 | +83 % |
| + GPTQ (H5) | ≈ 27.1 | 0 % (misma velocidad, mejor calidad) |
| + poda de vocabulario (H6) | 31.1 | +15 % |
| Freno de repeticiones (H11) | — | −33 % de tokens a generar en promedio |

### Tiempo al primer token de Preguntar (x86, 4 hilos)
| Paso | Prefill | Audio | TTFT |
|---|---|---|---|
| v1.0.0 q8 (30 s de audio) | 5.93 s (1725 tokens) | 822 ms | 7.13 s |
| v1.1.0 q4 (10 s de audio, prefill por bloques) | 2.35 s (725 tokens) | 217 ms | **2.94 s** |

## 5. Lo que no funcionó o se descartó
- **ViT q4 de onnx-community:** degrada las features (coseno mínimo 0.43) y cambia el contenido de las descripciones (2/10 casos iguales).
- **int8 dinámico en Whisper:** WER 33.5 %. Se sustituyó por pesos de 8 bits con activaciones fp32 (20.7 %).
- **Búsqueda de recorte por MSE sin GPTQ:** mejora marginal (KL 0.111 → 0.107).
- **Precisión mixta sobre GPTQ (`mixL`, +13 % de bytes):** KL −40 %, pero sin mejora en las métricas de la tesis.
- **Vocabulario solo en español (45 937 tokens):** perdía texto en inglés leído de la imagen («TEXAS», «DVD», «T-shirt»), crítico para el caso de uso; se amplió con los tokens ASCII.
- **Recortar el audio a su duración exacta:** rompe el EOS.

## 6. Amenazas a la validez
- Cifras de velocidad en x86 (WSL2, procesador híbrido); las de ARM están pendientes.
- XM3600 se usó en el entrenamiento: mide fidelidad, no generalización. VizWiz-val sí es externo, pero sin referencias para Preguntar.
- 100 imágenes y 100 clips: los IC de ±0.02 de keyword overlap no detectan pérdidas menores.
- Las preguntas habladas son sintéticas (edge-tts); con voces reales y ruido el efecto de la ventana de audio podría ser distinto.

## 7. Trabajo futuro (requiere reentrenar)
- Reducir los tokens de audio con el `downsample_factor` del proyector, entrenado para ello.
- Entrenar Preguntar sin la pregunta en texto, para que responda a la pregunta y no con un caption.
- Entrenar con ventanas de audio cortas, para recuperar la transcripción por debajo de 20 s.
