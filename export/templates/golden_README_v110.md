# Casos golden (v1.1.0)

Generados con `reference.py` v1.1.0 sobre los `.onnx` de este paquete, en **ONNX Runtime 1.32.0 CPU, 4 hilos y `ORT_ENABLE_ALL`** (x86-64), con los parámetros de `prompts.json` → `generation`: prefill por bloques de 256, `max_new_tokens = 64` y freno de repeticiones 4-grama × 3. Ventana de audio: la de `prompts.json` (`audio_samples`).

```
cases.json                         id, modo, origen de la imagen y pregunta
inputs/<id>/image_u8.npy           uint8 [1,448,448,3] (NHWC, RGB): entrada exacta de image_encoder
inputs/<id>/image.png              la misma imagen, para verla
inputs/<id>/pcm.npy                float32 [1,audio_samples]: entrada exacta de audio_encoder (solo Preguntar)
inputs/<id>/question.wav|.txt      la pregunta hablada (16 kHz, mono, PCM16) y su texto
<variante>/tolerances.json         tolerancias por etapa, tie_margin y criterio de aprobación
<variante>/<id>/image_features.npy, audio_features.npy, inputs_embeds.npy, position_ids.npy
<variante>/<id>/expected.json      tokens, texto, motivo de parada y trace_32 = [argmax, segundo, margen] de los
                                   primeros 32 pasos (índices de `logits`, es decir, del vocabulario podado)
detok_cases.json                   casos ids → texto para el detokenizador
```

**Criterio** (ver `docs/io_contract.md` y `bitacora/11_paridad_tolerante.md`):
1. Las salidas de los encoders y los embeddings quedan dentro de `tolerances.json`.
2. **Paridad con teacher forcing:** se alimentan al decoder los tokens de `expected.json`. En cada paso k, el argmax de `logits` debe ser `trace_32[k][0]`; se acepta `trace_32[k][1]` solo si `trace_32[k][2] < tie_margin` (casi empate).
3. El paquete pasa con ≥ 4 de 5 casos.

Los golden tienen casi empates (márgenes de 0.03 a 0.2 logits en algunos pasos): con otros kernels (ARM, otro número de hilos) es normal que se elija el segundo candidato en esos pasos.

Imágenes: VizWiz (CC BY 4.0). Preguntas: voz sintética edge-tts es-MX-DaliaNeural, la misma del entrenamiento.
