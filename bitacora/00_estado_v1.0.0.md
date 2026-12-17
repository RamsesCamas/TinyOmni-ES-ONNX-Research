# 00 · Estado de partida: paquete v1.0.0

**Fecha:** 2026-12-16/17 · **Etiqueta git:** `v1.0.0` · **Hugging Face:** `RamsesCamas/TinyOmni-ES-0.8B-ONNX@692e3698` y `RamsesCamas/TinyOmni-ES-0.8B@133724e0`

Este documento resume cómo se construyó el paquete ONNX de TinyOmni-ES-0.8B para Android, qué se encontró en el camino y qué cifras sirven de línea base para la optimización. Los detalles y las salidas completas están en `reports/` (enlazados abajo).

## 1. Contexto

El plan de la pasantía de la app móvil (PDF del 14 dic 2026) suponía que el asesor entregaba antes del día 1 un paquete cerrado: 4 grafos ONNX, el contrato de E/S, casos dorados y una referencia en Python. Ese paquete no existía: el repo del modelo solo tenía pesos PyTorch. Se construyó desde cero entre el 16 y el 17 de diciembre.

## 2. Hallazgos sobre el modelo

| # | Hallazgo | Evidencia | Consecuencia |
|---|---|---|---|
| H-a | El checkpoint publicado (`defdeb8`) guardaba las claves con prefijos duplicados; `from_pretrained` dejaba el LLM y el ViT **inicializados al azar** (474 claves faltantes, en transformers 5.2 y 5.27.1). Los tensores eran correctos: `pub ≈ bf16(base + 2·B@A)` del adaptador GRPO final. | `reports/12_published_weights.md` | Se corrigió y se resubió (commit `133724e0`, carga con 0 faltantes). Cualquier evaluación hecha con `from_pretrained` sobre `defdeb8` no es válida. |
| H-b | La LoRA solo tocó el LLM: ViT y embeddings son **idénticos** a Qwen3.5-0.8B; difieren 120 tensores (q/v_proj, in_proj_qkv/z, gate/up/down_proj). | `reports/11_diff_tensors.md`, `12_…` | Se reutilizan el ViT y los embeddings de onnx-community; solo se reexporta el decoder. |
| H-c | **El audio no puede recortarse.** Relleno a 30 s, el WER reproduce exactamente el publicado (21.24 %); recortado a su duración real, sube a 167.89 %: transcribe bien, pero no emite EOS y entra en bucles. | `reports/14_audio_trim_n100.json` | Audio fijo `[1,480000]` → 1500 tokens. Prefill de Preguntar: **1725 tokens**. |
| H-d | En la Phase 2, los ejemplos de audio + imagen entraron solo como `inputs_embeds` (sin `input_ids`), así que usaron **posiciones 1D**, no M-RoPE (verificado contra el commit de transformers del entrenamiento). Además, la pregunta iba también como texto y la respuesta siempre fue un caption. | `reports/15_preguntar.md` | Preguntar: texto «Responde en español a la pregunta del audio sobre la imagen.» con posiciones 1D. El modelo responde con un caption, no con una respuesta directa (limitación documentada). |
| H-e | La tarjeta original decía «20 DeltaNet + 4 de atención»; son 18 + 6 (`full_attention_interval: 4`). | `config.json` | Corregido. |

## 3. Cómo se construyó cada grafo

- **decoder:** grafo fp32 de `onnx-community/Qwen3.5-0.8B-ONNX@8fe9dbe` con los 120 tensores de la LoRA reemplazados. Antes se verificó que los 187 pesos MatMul del grafo base fueran bit a bit los de Qwen3.5^T. Se insertó un `Slice` antes de `lm_head` (logits solo del último token). **fp32 contra PyTorch: 20/20 casos con 32 tokens idénticos, Δlogits ≈ 0** (`reports/22_decoder.md`, `26_decoder.md`).
- **image_encoder:** preproceso propio (Δ = 0 contra `Qwen2VLImageProcessor`) + ViT de onnx-community.
- **audio_encoder:** exportación propia: log-mel como convolución con base DFT (Δ ≤ 2.3e-5 contra `WhisperFeatureExtractor`) + Whisper-small + AudioProjector.
- **embed_tokens:** q4 de onnx-community.

## 4. Cuantización: lo que se midió

Referencia: PyTorch fp32. Imágenes de VizWiz-val (no vistas en el entrenamiento), 2 modos, greedy de 32 tokens.

| Componente | Variante | Resultado |
|---|---|---|
| Cuantizador | `MatMulNBitsQuantizer` RTN, bloque 32, asimétrico | Reproduce el q4 de onnx-community: mismo error, 99.7–99.9 % de pesos idénticos (`reports/21_quantizer.md`) |
| Decoder solo | q4 / q8 / q8 `accuracy_level=4` | 1/20 · 16/20 · 13/20 (`reports/27_…`, `46_…`) |
| ViT solo | q4 (oc) / w8 / fp16 / fp32 | 2/10 · 7/10 · 9/10 · 9/10 (`reports/25_vit_variants.md`) |
| Audio (WER, 100 clips) | int8 dinámico / pesos de 8 bits | 33.54 % · 20.73 % (PyTorch: 21.24 %) (`reports/28_audio_encoder.md`) |
| **Paquete completo** | **q8** / q4 | **16/20** (top-1 19/20) · 0/20 (top-1 12/20) (`reports/41_e2e.md`) |

Decisión (aprobada): dos paquetes. **q8 por defecto** (decoder 8 bits con `accuracy_level=4`, ViT fp16, audio w8, embeddings q4; 1.37 GB) y **q4** como el del PDF (0.84 GB).

## 5. El problema de velocidad que abre esta fase

Con `accuracy_level` por defecto, el decoder q8 decodificaba a **1.2 tok/s** en x86: ORT 1.32 no tiene kernel rápido de 8 bits en esa ruta y descuantiza todos los pesos en cada paso. Con `accuracy_level=4` (cómputo int8 por bloques) sube a ≈ 25 tok/s en x86, a costa de bajar de 16/20 a 13/20 la concordancia del decoder solo.

Esa cifra es de un Intel Core Ultra 7 265KF. **No existe todavía ninguna medición en ARM**, que es donde correrá la app.

## 6. Validación del paquete publicado

- `reference.py --check golden/`: 5/5 en q8 y 5/5 en q4 (x86, `reports/45_check_x86_*.txt`).
- Detokenizador: 248 077/248 077 ids y 2000/2000 secuencias iguales a la librería `tokenizers` (`reports/30_detok.md`).
- Hub: 93 archivos coinciden en tamaño y SHA-256 con `manifest.json` (`reports/50_publish.json`).
- Casi empate conocido en el golden `p2_playera` (q8): el tercer token cambia con el número de hilos (`package/golden/README.md`).

## 7. Pendientes heredados

- G0 en Raspberry Pi 5 (lo absorbe la ronda A de esta fase).
- Keystore y `applicationId`, repo de GitHub de la app, fecha de inicio.
- Restricciones sin aprobar: C2 (`max_new_tokens = 200`), C4 (`sdpa` al reproducir el WER), C9 (tolerancias medidas solo en x86).
