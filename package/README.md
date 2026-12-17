---
language:
  - es
license: apache-2.0
base_model: RamsesCamas/TinyOmni-ES-0.8B
library_name: onnxruntime
pipeline_tag: image-text-to-text
tags:
  - onnx
  - onnxruntime
  - android
  - on-device
  - multimodal
  - audio
  - vision
  - accessibility
  - spanish
---

# TinyOmni-ES-0.8B · ONNX para el dispositivo (ONNX Runtime, CPU)

Paquete de inferencia en el teléfono de [TinyOmni-ES-0.8B](https://huggingface.co/RamsesCamas/TinyOmni-ES-0.8B), un modelo multimodal en español (audio, imagen y texto en un solo transformer). Es el paquete que usa la app Android de la pasantía de TinyOmni-ES y el instrumento de medición en smartphones de la tesis MCIT:
- **Describir**: foto → descripción en español.
- **Preguntar**: foto + pregunta hablada → respuesta. El audio entra directo al modelo, sin un ASR aparte.

Todo corre en CPU con ONNX Runtime **1.32.0** (`com.microsoft.onnxruntime:onnxruntime-android:1.32.0` en Android). La red solo se usa para descargar el paquete una vez.

## Contenido

| Ruta | Qué es |
|---|---|
| `onnx/q8/` | **Variante por defecto** (≈ 1.37 GB): `image_encoder`, `audio_encoder`, `embed_tokens` y `decoder`, cada uno con su `.onnx_data` |
| `onnx/q4/` | Variante de 4 bits del plan original (≈ 0.84 GB), para comparar latencia y calidad |
| `prompts.json` | Ids de la plantilla de cada modo, tramos de los placeholders, `position_ids` del prefill y `next_position` |
| `tokenizer.json` | Vocabulario byte-level (solo para decodificar) |
| `manifest.json` | Archivos de cada variante con tamaño y SHA-256 (lo que descarga la app) |
| `docs/io_contract.md` | **Contrato** de cada tensor de los 4 grafos y **pseudocódigo** del ensamblado, del bucle y del detokenizador |
| `reference.py` | Especificación ejecutable (solo `numpy` + `onnxruntime`) |
| `golden/` | 5 casos con la entrada y la salida esperada de cada etapa, por variante, más casos del detokenizador |

## Arquitectura en 4 sesiones

```
Cámara → 448×448 RGB uint8 ─► image_encoder ─► [196,1024] ─┐
Micrófono → 16 kHz, 30 s ───► audio_encoder ─► [1500,1024] ─┤  copiar filas sobre <|image_pad|> y <|audio_pad|>
prompts.json (ids) ─────────► embed_tokens ──► [S,1024] ────┘
                                    │
                                    ▼
             decoder (Qwen3.5: 18 Gated DeltaNet + 6 de atención; greedy)
             prefill → logits del último token → 1 token por paso (estados conv/recurrente/KV)
                                    │
                                    ▼
                        detokenizador byte-level (búfer UTF-8)
```

| Grafo | Entradas → salidas |
|---|---|
| `image_encoder.onnx` | `image` uint8 `[1,448,448,3]` (NHWC, RGB) → `image_features` float32 `[196,1024]` |
| `audio_encoder.onnx` | `pcm` float32 `[1,480000]` (16 kHz, relleno con ceros a 30 s) → `audio_features` float32 `[1,1500,1024]` |
| `embed_tokens.onnx` | `input_ids` int64 `[1,S]` → `inputs_embeds` float32 `[1,S,1024]` |
| `decoder.onnx` | `inputs_embeds`, `attention_mask` int64 `[1,T]`, `position_ids` int64 `[3,1,S]` + 48 estados → `logits` `[1,1,248320]` + 48 estados |

El detalle completo, con las formas de los estados, sus valores iniciales y las trampas conocidas, está en **[`docs/io_contract.md`](docs/io_contract.md)**.

## Modos (congelados en `prompts.json`)

| Modo | Secuencia | Texto | Posiciones | Prefill |
|---|---|---|---|---|
| Describir | plantilla de chat (imagen + texto) | «Describe esta imagen en español.» | M-RoPE (`next_position` = 34) | 216 tokens |
| Preguntar | `<|audio_start|>` + 1500 × `<|audio_pad|>` + `<|audio_end|>` + plantilla (imagen + texto) | «Responde en español a la pregunta del audio sobre la imagen.» | 1D secuenciales | 1725 tokens |

El orden y las posiciones reproducen el entrenamiento: en la Phase 2, los ejemplos de audio + imagen entraron solo como `inputs_embeds`, con posiciones 1D. Greedy, `max_new_tokens = 200`, paro en `<|im_end|>` (248046) o `<|endoftext|>` (248044).

## Probarlo en Python

```bash
pip install "onnxruntime==1.32.0" numpy pillow
hf download RamsesCamas/TinyOmni-ES-0.8B-ONNX --local-dir tinyomni-onnx && cd tinyomni-onnx
python reference.py --describe foto.jpg                     # Describir
python reference.py --ask foto.jpg pregunta.wav             # Preguntar (WAV PCM de 16 bits, mono, 16 kHz)
python reference.py --check golden/ --variant q8            # paridad: «RESULTADO [q8]: 5/5 casos OK»
```

## En Android

Esta tarjeta trae el contrato y el pseudocódigo; la implementación en Kotlin es parte de la pasantía. En resumen:
1. Descargar los archivos de `manifest.json` (variante `q8`) a `getExternalFilesDir("models")`, verificando el SHA-256 de cada uno. En desarrollo, copiarlos con `adb push`.
2. Crear 4 `OrtSession` **desde la ruta del archivo**, para que ORT encuentre cada `.onnx_data`, con el CPU EP.
3. Ensamblar la secuencia y correr el bucle greedy como en `docs/io_contract.md` y `reference.py`.
4. Demostrar la paridad contra `golden/` (criterio: 32 tokens idénticos en al menos 4 de 5 casos).

## Variantes y calidad medida

Referencia: TinyOmni-ES en PyTorch fp32. Imágenes de VizWiz-val (fotos tomadas por personas ciegas, que no se usaron en el entrenamiento) en los dos modos, con greedy de 32 tokens. WER en 100 clips de Common Voice ES (los mismos del 21.24 % publicado).

| Componente | q8 (por defecto) | q4 |
|---|---|---|
| decoder | MatMulNBits de 8 bits, `accuracy_level=4` · 873 MB | MatMulNBits de 4 bits · 485 MB |
| image_encoder (ViT) | fp16 de onnx-community · 205 MB | q4 de onnx-community · 65 MB |
| audio_encoder | Whisper con pesos de 8 bits + proyector fp32 · 127 MB | igual |
| embed_tokens | q4 de onnx-community · 163 MB | igual |
| **Paquete completo contra PyTorch: 32 tokens idénticos** | **16/20** (top-1 del primer paso 19/20; las diferencias son paráfrasis) | **0/20** (top-1 12/20; errores de contenido, p. ej. una playera descrita como «Taza de cerveza») |
| WER del audio | 21.04 % (PyTorch: 21.24 %) | igual |

Mediciones de cada componente:
- Decoder solo: q4 = 1/20; q8 = 16/20 con `accuracy_level=0` y 13/20 con `accuracy_level=4`. Sin ese atributo, ORT 1.32 no tiene kernel rápido de 8 bits en CPU y el decode cae a 1.2 tok/s; con él, sube a ≈ 25 tok/s.
- ViT solo: q4 = 2/10 y fp16 = 9/10.
- Audio con int8 dinámico (pesos y activaciones): WER 33.54 %. Por eso se descartó.

Cuantización: RTN asimétrica de bloque 32 (`MatMulNBitsQuantizer` de ORT). Con la misma configuración reproduce el q4 de onnx-community: mismo error y 99.7–99.9 % de los pesos idénticos.

### Latencia de referencia (x86, **no** es la del teléfono)

Intel Core Ultra 7 265KF, 4 hilos, ORT 1.32.0 CPU, promedio de los casos de `golden/`. Sirve para comparar variantes, no para predecir el teléfono.

| Variante | Modo | image_encoder | audio_encoder | Prefill | Decode | RSS pico |
|---|---|---|---|---|---|---|
| q8 | Describir | 428 ms | — | 216 tok · 734 ms | 24.5 tok/s | 1.9 GB |
| q8 | Preguntar | 409 ms | 927 ms | 1725 tok · 6.3 s | 20.2 tok/s | 3.2 GB |
| q4 | Describir | 383 ms | — | 216 tok · 854 ms | 32.9 tok/s | 0.9 GB |
| q4 | Preguntar | 372 ms | 891 ms | 1725 tok · 7.3 s | 27.5 tok/s | 2.2 GB |

## Limitaciones conocidas

- **Preguntar responde con un caption, no con una respuesta directa.** En el entrenamiento, la pregunta hablada iba acompañada de la misma pregunta en texto, y la respuesta siempre fue un caption de XM3600. Por ejemplo, a «¿De qué denominación es este billete?» responde «Foto de un billete de 20 dólares», y a «¿De qué color es esto?» no dice el color.
- **El audio siempre ocupa 30 s (1500 tokens).** Si se recorta a la duración real, el modelo no emite EOS y entra en bucles (WER 21 % → 168 %). El prefill de Preguntar es de 1725 tokens: la latencia en el teléfono es justo lo que mide la tesis.
- Las descripciones son cortas (≈ 13 palabras), como en el modelo original.
- Las tolerancias de `golden/` se midieron en x86; la confirmación en ARM64 (Raspberry Pi 5) está pendiente. En q8 hay un caso con casi empate que cambia según el número de hilos (ver `golden/README.md`).
- Todavía no se valida en teléfonos (lo hace la pasantía).

## Cómo se construyó

1. **Pesos:** `RamsesCamas/TinyOmni-ES-0.8B@defdeb8`, con las claves corregidas. Ese checkpoint guardaba prefijos duplicados; los tensores no cambiaron.
2. **Decoder:** el grafo fp32 de [onnx-community/Qwen3.5-0.8B-ONNX@8fe9dbe](https://huggingface.co/onnx-community/Qwen3.5-0.8B-ONNX), con:
   - los **120 tensores de la LoRA** reemplazados (q/v_proj, in_proj_qkv/z, gate/up/down_proj). Antes se verificó que los 187 pesos MatMul del grafo base fueran bit a bit Qwen3.5-0.8B^T;
   - un `Slice` antes de `lm_head`, para devolver solo los logits del último token.

   Validación: el fp32 resultante genera los **mismos 32 tokens que PyTorch en 20/20 casos** (Δ logits ≈ 0).
3. **ViT y embeddings:** idénticos a Qwen3.5-0.8B (diff tensor por tensor), así que se reutilizan los de onnx-community. Al ViT se le antepone el preproceso, que reproduce bit a bit los `pixel_values` de `Qwen2VLImageProcessor`.
4. **Audio:** exportación propia (`torch.onnx`). El log-mel de Whisper se implementa como convolución con base DFT (Δ ≤ 2.3e-5 contra `WhisperFeatureExtractor`), seguido de Whisper-small y el AudioProjector.

## Licencias y atribución

- TinyOmni-ES-0.8B y Qwen3.5-0.8B: Apache-2.0. Los grafos derivan de onnx-community/Qwen3.5-0.8B-ONNX (Apache-2.0).
- Encoder de audio: Whisper-small de OpenAI (MIT).
- Imágenes de `golden/`: [VizWiz](https://vizwiz.org) (CC BY 4.0). Gurari et al., «VizWiz Grand Challenge: Answering Visual Questions from Blind People», CVPR 2018.
- Preguntas de `golden/`: voz sintética (edge-tts, es-MX-DaliaNeural), la misma voz que se usó en el entrenamiento.

```bibtex
@misc{tinyomni-es-2026,
  title={TinyOmni-ES: Unified Multimodal Encoder for Spanish Audio-Visual-Text Processing},
  author={Ramses Camas},
  year={2026},
  url={https://huggingface.co/RamsesCamas/TinyOmni-ES-0.8B}
}
```
