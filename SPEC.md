# SPEC: paquete ONNX de TinyOmni-ES-0.8B para Android (paquete del asesor)

Estado: **congelado** en el punto de control 1 (2026-12-16; aprobado por Ramsés). Ver `reports/decisiones.md`.

## Objetivo
Generar el paquete de modelo cerrado que pide el plan de la pasantía (PDF del 14 dic 2026, sección "Lo que entrega el asesor antes del día 1"). Con ese paquete, una app Android en Kotlin ejecuta TinyOmni-ES-0.8B con ONNX Runtime en CPU, en dos modos: **Describir** (foto → descripción) y **Preguntar** (foto + pregunta hablada → respuesta). El paquete incluye una referencia dorada verificable.

Criterio de aceptación (G0): `reference.py --check golden/` pasa 5/5 casos en x86 y en Raspberry Pi 5 (ARM64, CPU), y el decoder fp32 con los pesos intercambiados genera los mismos 32 tokens greedy que PyTorch en los 5 casos.

Lo que refutaría el enfoque: que el intercambio de pesos no encuentre todos los tensores de la LoRA, o que el fp32 intercambiado no reproduzca a PyTorch. En ese caso se detiene el trabajo y se reporta.

## Fuentes (fijadas)
| Fuente | Revisión |
|---|---|
| RamsesCamas/TinyOmni-ES-0.8B | `defdeb8a17557305777b12da48e447480f8fabae`. SHA-256 verificado: `model.safetensors` af58567d…, `audio_projector.pt` e3a72439…, `tokenizer.json` 87a7830d… |
| onnx-community/Qwen3.5-0.8B-ONNX (el que enlaza el PDF) | `8fe9dbe3fb39fe902e18df9be84b6a0ac77ae0f6` |
| Qwen/Qwen3.5-0.8B (copia local en `MultimodalUnifiedEncoders/models/Qwen3.5-0.8B`) | `2fc06364715b967f1860aea9cf38778875588b17` |
| openai/whisper-small (copia local) | `973afd24965f72e36ca33b3055d56a652f456b4d` |

`onnx-community/Qwen3.5-0.8B-ONNX-OPT` no se usa. Existe y está marcado como `new_version`, pero el PDF enlaza la versión sin OPT. Usarlo sería una desviación que requiere aprobación.

## Decisiones congeladas
- **Runtime:** onnxruntime **1.32.0**, la misma versión en Python (golden) y Android (`com.microsoft.onnxruntime:onnxruntime-android:1.32.0`), con el CPU EP. `[propuesto por el agente]`: el plan decía "la última 1.27.x"; 1.32.0 es la última y cumple el "≥1.27.0" del PDF.
- **Partición:** 4 grafos con los nombres del PDF: `audio_encoder.onnx`, `image_encoder.onnx`, `embed_tokens.onnx` y `decoder.onnx`. Cada uno lleva su propio `.onnx_data`, dentro de `onnx/q8/` y `onnx/q4/`. Las E/S son idénticas entre variantes (float32 en las fronteras).
- **Variantes numéricas (decisión del 2026-12-16, tras medir; `reports/24-28`):** dos paquetes en `onnx/<variante>/`.
  - **q8 (por defecto):** decoder MatMulNBits de 8 bits (bloque 32, asimétrico, **`accuracy_level=4`**: cómputo int8 por bloques; sin él, el decode en CPU cae a 1.2 tok/s; 13/20 contra 16/20 en concordancia, decisión del 2026-12-17); ViT fp16 de onnx-community; audio con los pesos de Whisper en 8 bits (MatMulNBits, activaciones fp32) y el proyector en fp32; embeddings q4. ≈ 1.36 GB.
  - **q4 (la del PDF):** decoder MatMulNBits de 4 bits; ViT q4 de onnx-community; el mismo audio w8; embeddings q4. ≈ 0.83 GB. La mide el asesor importándola desde carpeta.
  - Medido contra PyTorch fp32: decoder q4 = 1/20 casos con 32 tokens idénticos y q8 = 16/20 (top-1 20/20); ViT q4 = 2/10 y fp16 = 9/10; audio int8 dinámico WER 33.54 % y w8 20.73 % (PyTorch 21.24 %). El int8 dinámico del plan se descarta.
  - q4f16 y XNNPACK quedan fuera de este paquete (PDF).
- **Imagen:** RGB uint8 `[1,448,448,3]` (NHWC), grid `[1,28,28]`, 196 tokens. La normalización y los parches van dentro del grafo.
- **Audio:** PCM float32 mono a 16 kHz, **fijo `[1,480000]`** (30 s, se rellena con ceros) → 1500 tokens. Si se recorta, el WER pasa de 21.24 % a 167.89 % (`reports/14_audio_trim_n100.json`).
- **Orden de la secuencia:** el mismo del entrenamiento (`tinyomni_unified.py:222-305`). Preguntar: `<|audio_start|> <|audio_pad|>×N <|audio_end|>` seguido de la plantilla de chat (user: imagen + texto) y `add_generation_prompt`. Describir: la plantilla de chat (user: imagen + texto) sin audio.
- **Describir:** texto «Describe esta imagen en español.» con posiciones **M-RoPE** (`get_rope_index`), como en el entrenamiento de visión. Aprobado.
- **Preguntar:** texto «Responde en español a la pregunta del audio sobre la imagen.» con posiciones **1D secuenciales**, que es lo que vio la Phase 2 en audio+imagen (`reports/15_preguntar.md`). Aprobado.
- **Sin system prompt.**
- **Logits:** el decoder devuelve solo los del último token, `[B,1,248320]`, con un Gather antes de `lm_head` (propuesta del PDF).
- **Decodificación:** greedy (argmax), `max_new_tokens = 200`, paro en `<|im_end|>` (248046) o `<|endoftext|>` (248044); se confirman con el tokenizer en 2.5.
- **Golden:** las entradas se comparten (`golden/inputs/`) y hay salidas esperadas por variante (`golden/q8/` y `golden/q4/`). 5 casos de VizWiz-val (CC BY 4.0, con atribución; sin personas). Describir: `VizWiz_val_00000170` y `VizWiz_val_00000057`. Preguntar: `VizWiz_val_00002311`, `VizWiz_val_00000302` y `VizWiz_val_00000203`, con la pregunta sintetizada por edge-tts es-MX-DaliaNeural. Se generan con `reference.py` sobre los `.onnx` finales en ORT 1.32.0 CPU. La paridad se mide sobre los primeros 32 tokens.

## Zonas protegidas
`SPEC.md`, `package/golden/`, `package/reference.py`, `package/golden/tolerances.json` y todo `MultimodalUnifiedEncoders/`, que es solo lectura.

## Baseline de referencia
- La salida greedy de PyTorch (TinyOmni bf16→fp32, CPU/GPU) en los 5 casos.
- El WER publicado: 21.24 % en Common Voice ES (`bitacora/grpo_unified_final.md`).
- Prueba rápida de onnx-community q4 en ORT 1.32.0: prefill de 20 tokens en 0.32 s y 40 tokens en 2.9 s en x86 (`reports/00_smoke.log`).

## Pesos fuente
`work/tinyomni_fixed/`: el checkpoint publicado con las claves renombradas y los tensores bit a bit iguales (`export/13_fix_keys_local.py`). En el paso 5 se resube al repo original con las claves corregidas (aprobado).

## Fuera de alcance
- Código Kotlin (decisión del usuario: solo contrato y pseudocódigo).
- q4f16 y XNNPACK.
- Reentrenar.
- Keystore.
- La app.
