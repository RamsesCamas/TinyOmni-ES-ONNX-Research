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
  - gptq
---

# TinyOmni-ES-0.8B · ONNX para el dispositivo (ONNX Runtime, CPU) · v1.1.0

Paquete de inferencia en el teléfono de [TinyOmni-ES-0.8B](https://huggingface.co/RamsesCamas/TinyOmni-ES-0.8B), un modelo multimodal en español (audio, imagen y texto en un solo transformer). Es el paquete que usa la app Android de la pasantía de TinyOmni-ES y el instrumento de medición en smartphones de la tesis MCIT:
- **Describir**: foto → descripción en español.
- **Preguntar**: foto + pregunta hablada (≤ 10 s) → respuesta. El audio entra directo al modelo, sin un ASR aparte.

Todo corre en CPU con ONNX Runtime **1.32.0** (`com.microsoft.onnxruntime:onnxruntime-android:1.32.0`). La red solo se usa para descargar el paquete una vez.

## Novedades de v1.1.0 (optimizado para CPU de smartphone)
| Cambio | Efecto medido | Detalle |
|---|---|---|
| Decoder de 4 bits con **GPTQ** (por defecto) en vez de RTN | misma calidad que PyTorch con el tamaño de q4 | keyword overlap XM3600 0.272 (PyTorch 0.271); WER 19.6 % |
| `accuracy_level=4` (cómputo int8 por bloques) | +83 % de decode con 1 hilo (x86) | kernel int8 de MLAS |
| **Vocabulario de salida podado** a español ∪ ASCII (131 525 tokens) + salida `next_token` | −16 % de bytes por token; 0 tokens perdidos en 200 ejecuciones | el modelo ya no escribe otros alfabetos |
| **Ventana de audio de 10 s** (antes 30 s) | prefill de Preguntar 1725 → 725 tokens | keyword overlap sin cambio (Δ +0.006, IC −0.008/+0.019) |
| **Prefill por bloques** de 256 | −20–31 % de RAM pico; permite cancelar y mostrar avance | exacto en cómputo fp32 |
| **Freno de repeticiones** (4-grama × 3) + `max_new_tokens = 64` | −33 % de tokens generados sin pérdida de calidad | el modelo base entra en bucles en ≈ 4 % de las respuestas |

En x86 (Core Ultra 7, 4 hilos), contra el q8 de v1.0.0: decode de 30.9 → **52.3 tok/s**, TTFT de Preguntar de 7.1 → **2.9 s** y RAM pico de 3.1 → **1.7 GB**. Las cifras en teléfonos están en la sección de latencia.

## Contenido
| Ruta | Qué es |
|---|---|
| `onnx/q4/` | **Variante por defecto** (≈ 0.93 GB): decoder GPTQ de 4 bits, ViT, audio de 10 s y embeddings |
| `onnx/q8/` | Variante de 8 bits (≈ 1.25 GB), para comparar en la tesis |
| `prompts.json` | Ids de cada modo, tramos de los placeholders, `position_ids` del prefill, `next_position` y `generation` (tope de tokens, bloque de prefill, freno) |
| `tokenizer.json` | Vocabulario byte-level (solo para decodificar) |
| `manifest.json` | Archivos de cada variante con tamaño y SHA-256 (lo que descarga la app) |
| `docs/io_contract.md` | **Contrato** de cada tensor y **pseudocódigo** del ensamblado, el prefill por bloques, el bucle con freno y el detokenizador |
| `reference.py` | Especificación ejecutable (solo `numpy` + `onnxruntime`) |
| `golden/` | 5 casos con la entrada y la salida esperada de cada etapa, la traza de los primeros 32 pasos y las tolerancias |

## Arquitectura en 4 sesiones
```
Cámara → 448×448 RGB uint8 ─► image_encoder ─► [196,1024] ─┐
Micrófono → 16 kHz, ≤10 s ──► audio_encoder ─► [500,1024] ──┤  copiar filas sobre <|image_pad|> y <|audio_pad|>
prompts.json (ids) ─────────► embed_tokens ──► [S,1024] ────┘
                                    │
                                    ▼
       decoder (Qwen3.5: 18 Gated DeltaNet + 6 de atención; prefill por bloques de 256)
       → next_token (id) + logits del último token (vocabulario podado) + estados conv/recurrente/KV
                                    │
                                    ▼
          freno de repeticiones · detokenizador byte-level (búfer UTF-8)
```

| Grafo | Entradas → salidas |
|---|---|
| `image_encoder.onnx` | `image` uint8 `[1,448,448,3]` (NHWC, RGB) → `image_features` float32 `[196,1024]` |
| `audio_encoder.onnx` | `pcm` float32 `[1,160000]` (16 kHz, relleno con ceros a 10 s) → `audio_features` float32 `[1,500,1024]` |
| `embed_tokens.onnx` | `input_ids` int64 `[1,S]` → `inputs_embeds` float32 `[1,S,1024]` |
| `decoder.onnx` | `inputs_embeds`, `attention_mask` int64 `[1,T]`, `position_ids` int64 `[3,1,S]` + 48 estados → `next_token` int64 `[1,1]`, `logits` `[1,1,131525]` + 48 estados |

El detalle completo está en **[`docs/io_contract.md`](docs/io_contract.md)**.

## Modos (congelados en `prompts.json`)
| Modo | Secuencia | Texto | Posiciones | Prefill |
|---|---|---|---|---|
| Describir | plantilla de chat (imagen + texto) | «Describe esta imagen en español.» | M-RoPE (`next_position` = 34) | 216 tokens |
| Preguntar | `<|audio_start|>` + 500 × `<|audio_pad|>` + `<|audio_end|>` + plantilla (imagen + texto) | «Responde en español a la pregunta del audio sobre la imagen.» | 1D secuenciales | 725 tokens |

Greedy; para en `<|im_end|>` (248046) o `<|endoftext|>` (248044), en 64 tokens, o con el freno de repeticiones.

## Probarlo en Python
```bash
pip install "onnxruntime==1.32.0" numpy pillow
hf download RamsesCamas/TinyOmni-ES-0.8B-ONNX --local-dir tinyomni-onnx && cd tinyomni-onnx
python reference.py --describe foto.jpg                     # Describir (variante q4 por defecto)
python reference.py --ask foto.jpg pregunta.wav             # Preguntar (WAV PCM de 16 bits, mono, 16 kHz, ≤ 10 s)
python reference.py --check golden/ --variant q4            # paridad: «RESULTADO [q4]: 5/5 casos OK»
```

## En Android
Esta tarjeta trae el contrato y el pseudocódigo; la implementación en Kotlin es parte de la pasantía. En resumen:
1. Descargar los archivos de `manifest.json` (variante `q4`) a `getExternalFilesDir("models")`, verificando el SHA-256 de cada uno. En desarrollo, copiarlos con `adb push`.
2. Crear 4 `OrtSession` **desde la ruta del archivo**, para que ORT encuentre cada `.onnx_data`, con el CPU EP. Opciones de sesión recomendadas: ver la sección de latencia.
3. Ensamblar la secuencia y correr el prefill por bloques y el bucle greedy con freno como en `docs/io_contract.md` y `reference.py`. Usar `next_token`, no el argmax de `logits`.
4. Demostrar la paridad contra `golden/` con *teacher forcing* (criterio: todos los pasos en ≥ 4 de 5 casos; ver `golden/README.md`).

## Calidad medida (contra PyTorch fp32)
Imágenes de VizWiz-val (fotos tomadas por personas ciegas, que no se usaron en el entrenamiento) y XM3600; WER en Common Voice ES.

| Variante | Keyword overlap XM3600 (100) | Δ pareado contra PyTorch (IC 95 %) | WER (100 clips) | KL del siguiente token (VizWiz) |
|---|---|---|---|---|
| PyTorch fp32 | 0.2715 | — | 21.2 %† | — |
| **q4 v1.1.0 (GPTQ + poda)** | **0.2719** | +0.000 (≈ −0.02, +0.02) | **19.6 %** | 0.043 / 0.036 |
| q8 v1.0.0 | 0.2757 | +0.004 (−0.012, +0.021) | 19.3 % | 0.003 / 0.003 |
| q4 v1.0.0 (RTN + ViT q4 de onnx-community) | 0.2335 | −0.038 (−0.068, −0.008) | 20.7 % | 0.170 / 0.212 |

† `generate()` de transformers, que solo para en `<|endoftext|>`.

## Latencia en teléfonos
*(pendiente: ronda de medición en ARM con `bench/tinyomni_bench`)*

## Limitaciones conocidas
- **Preguntar responde con un caption, no con una respuesta directa.** En el entrenamiento, la pregunta hablada iba acompañada de la misma pregunta en texto, y la respuesta siempre fue un caption de XM3600.
- **La pregunta hablada debe durar como máximo 10 s.** El audio se rellena con ceros hasta 10 s. Recortarlo a su duración exacta rompe el EOS; la ventana fija de 10 s se validó contra 30 s.
- El freno de repeticiones corta las salidas en bucle. Una enumeración que repitiera un 4-grama tres veces también se cortaría (no se observó).
- El vocabulario de salida solo incluye español y ASCII: el modelo no escribe CJK, cirílico, árabe, etc.
- Las descripciones son cortas (≈ 13 palabras), como en el modelo original.

## Cómo se construyó
1. **Pesos:** `RamsesCamas/TinyOmni-ES-0.8B@133724e0`.
2. **Decoder:** el grafo fp32 de [onnx-community/Qwen3.5-0.8B-ONNX@8fe9dbe](https://huggingface.co/onnx-community/Qwen3.5-0.8B-ONNX), con:
   - los 120 tensores de la LoRA reemplazados (fp32 = PyTorch en 20/20 casos);
   - logits solo del último token.

   Después:
   - **GPTQ:** calibrado con 80 secuencias de la app de imágenes de XM3600 que no están en la evaluación; grupos de 32, asimétrico y con búsqueda de recorte; escrito en formato `MatMulNBits`.
   - **Poda de `lm_head`** a 131 525 filas, más la salida `next_token`.
3. **ViT y embeddings:** idénticos a Qwen3.5-0.8B, así que se reutilizan los de onnx-community. Al ViT se le antepone el preproceso (bit a bit igual a `Qwen2VLImageProcessor`).
4. **Audio:** log-mel como convolución con base DFT, Whisper-small con pesos de 8 bits y AudioProjector fp32, todo exportado para una ventana fija de 10 s.

El registro completo (hipótesis, mediciones y decisiones) está en la bitácora del proyecto.

## Licencias y atribución
- TinyOmni-ES-0.8B y Qwen3.5-0.8B: Apache-2.0. Los grafos derivan de onnx-community/Qwen3.5-0.8B-ONNX (Apache-2.0).
- Encoder de audio: Whisper-small de OpenAI (MIT).
- Imágenes de `golden/`: [VizWiz](https://vizwiz.org) (CC BY 4.0). Gurari et al., «VizWiz Grand Challenge: Answering Visual Questions from Blind People», CVPR 2018.
- Preguntas de `golden/`: voz sintética (edge-tts, es-MX-DaliaNeural), la misma del entrenamiento.

```bibtex
@misc{tinyomni-es-2026,
  title={TinyOmni-ES: Unified Multimodal Encoder for Spanish Audio-Visual-Text Processing},
  author={Ramses Camas},
  year={2026},
  url={https://huggingface.co/RamsesCamas/TinyOmni-ES-0.8B}
}
```
