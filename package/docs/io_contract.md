# Contrato de entradas y salidas: TinyOmni-ES-0.8B en ONNX Runtime

Este documento lo genera `export/43_io_contract.py` a partir de los `.onnx` publicados. Las tablas salen de `onnxruntime 1.32.0` (`get_inputs()`/`get_outputs()`). Verifícalas abriendo cada grafo en [Netron](https://netron.app): los nombres deben coincidir letra por letra.

La especificación ejecutable es `reference.py`. Si este documento y `reference.py` difieren, manda `reference.py`.

## Archivos

- `onnx/q8/` (**por defecto**) y `onnx/q4/`: mismos 4 grafos, mismas entradas y salidas, distinta cuantización.
- Cada `X.onnx` necesita su `X.onnx_data` **en la misma carpeta y con ese mismo nombre**. En Android, crea la sesión desde la **ruta del archivo** (`OrtEnvironment.createSession(path, options)`), no desde un `ByteArray`: así ORT encuentra los datos externos.
- `prompts.json`: ids de cada modo, tramos de los placeholders, `position_ids` del prefill y `next_position`.
- `tokenizer.json`: solo para decodificar (el vocabulario byte-level).

## `image_encoder.onnx`

Preproceso (normalización (x−127.5)/127.5 y parches de 16 px, igual que Qwen2VLImageProcessor) + ViT de Qwen3.5 + merge 2×2. 448×448 → 28×28 parches → 196 tokens.

**Entradas**

| Nombre | Forma | Tipo |
|---|---|---|
| `image` | `[1, 448, 448, 3]` | `uint8` |

**Salidas**

| Nombre | Forma | Tipo |
|---|---|---|
| `image_features` | `[196, 1024]` | `float` |

<details><summary>Operadores (q8 ∪ q4, incluyendo subgrafos)</summary>

`ai.onnx::Add`, `ai.onnx::Cast`, `ai.onnx::Concat`, `ai.onnx::Constant`, `ai.onnx::Cos`, `ai.onnx::CumSum`, `ai.onnx::Div`, `ai.onnx::Equal`, `ai.onnx::Expand`, `ai.onnx::Floor`, `ai.onnx::Gather`, `ai.onnx::Gelu`, `ai.onnx::GreaterOrEqual`, `ai.onnx::LayerNormalization`, `ai.onnx::MatMul`, `ai.onnx::Max`, `ai.onnx::Min`, `ai.onnx::Mod`, `ai.onnx::Mul`, `ai.onnx::Range`, `ai.onnx::ReduceMax`, `ai.onnx::ReduceSum`, `ai.onnx::Reshape`, `ai.onnx::Shape`, `ai.onnx::Sin`, `ai.onnx::Slice`, `ai.onnx::Split`, `ai.onnx::Squeeze`, `ai.onnx::Sub`, `ai.onnx::Transpose`, `ai.onnx::Unsqueeze`, `ai.onnx::Where`, `com.microsoft::GatherBlockQuantized`, `com.microsoft::MatMulNBits`, `com.microsoft::MultiHeadAttention`, `com.microsoft::RotaryEmbedding`

</details>

## `audio_encoder.onnx`

Log-mel de Whisper (n_fft 400, hop 160, 80 bandas) + encoder de Whisper-small + AudioProjector (768→1024). Siempre 30 s: se rellena con ceros hasta 480 000 muestras → 1500 tokens.

**Entradas**

| Nombre | Forma | Tipo |
|---|---|---|
| `pcm` | `[1, 480000]` | `float` |

**Salidas**

| Nombre | Forma | Tipo |
|---|---|---|
| `audio_features` | `[1, 1500, 1024]` | `float` |

<details><summary>Operadores (q8 ∪ q4, incluyendo subgrafos)</summary>

`ai.onnx::Add`, `ai.onnx::Clip`, `ai.onnx::Conv`, `ai.onnx::Div`, `ai.onnx::Gelu`, `ai.onnx::LayerNormalization`, `ai.onnx::Log`, `ai.onnx::MatMul`, `ai.onnx::Max`, `ai.onnx::Mul`, `ai.onnx::Pad`, `ai.onnx::ReduceMax`, `ai.onnx::Reshape`, `ai.onnx::Slice`, `ai.onnx::Softmax`, `ai.onnx::Sub`, `ai.onnx::Transpose`, `ai.onnx::Unsqueeze`, `com.microsoft::MatMulNBits`

</details>

## `embed_tokens.onnx`

Tabla de embeddings (q4). Se usa para la plantilla y para cada token generado.

**Entradas**

| Nombre | Forma | Tipo |
|---|---|---|
| `input_ids` | `[batch_size, sequence_length]` | `int64` |

**Salidas**

| Nombre | Forma | Tipo |
|---|---|---|
| `inputs_embeds` | `[batch_size, sequence_length, 1024]` | `float` |

<details><summary>Operadores (q8 ∪ q4, incluyendo subgrafos)</summary>

`com.microsoft::GatherBlockQuantized`

</details>

## `decoder.onnx`

Qwen3.5-0.8B con los pesos de TinyOmni-ES: 24 capas, 18 Gated DeltaNet (estados conv + recurrente) y 6 de atención completa (caché KV), en las capas 3, 7, 11, 15, 19 y 23. Devuelve los logits **solo del último token**.

**Entradas**

| Nombre | Forma | Tipo |
|---|---|---|
| `inputs_embeds` | `[batch_size, sequence_length, 1024]` | `float` |
| `attention_mask` | `[batch_size, total_sequence_length]` | `int64` |
| `position_ids` | `[3, batch_size, sequence_length]` | `int64` |

Más 48 entradas de estado (ver la tabla de estados).

**Salidas**

| Nombre | Forma | Tipo |
|---|---|---|
| `logits` | `[batch_size, 1, 248320]` | `float` |

Más 48 salidas de estado.

### Estados del decoder

| Entrada (past) | Salida (present) | Forma | Capas | Valor inicial |
|---|---|---|---|---|
| `past_key_values.N.key` / `.value` | `present.N.key` / `.value` | `[batch_size, 2, past_sequence_length, 256]` | 3, 7, 11, 15, 19, 23 | `[1, 2, 0, 256]` (longitud 0) |
| `past_conv.N` | `present_conv.N` | `[batch_size, 6144, 4]` | 0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22 | ceros `[1, 6144, 4]` |
| `past_recurrent.N` | `present_recurrent.N` | `[batch_size, 16, 128, 128]` | 0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22 | ceros `[1, 16, 128, 128]` |

Todos los estados son `float32`. `present.N.key/value` ya incluye el pasado más el token nuevo (no concatenes tú); `present_conv`/`present_recurrent` **reemplazan** al estado anterior.

<details><summary>Operadores (q8 ∪ q4, incluyendo subgrafos)</summary>

`ai.onnx::Add`, `ai.onnx::Cast`, `ai.onnx::Concat`, `ai.onnx::Conv`, `ai.onnx::Cos`, `ai.onnx::Equal`, `ai.onnx::Exp`, `ai.onnx::Expand`, `ai.onnx::Gather`, `ai.onnx::Identity`, `ai.onnx::If`, `ai.onnx::MatMul`, `ai.onnx::Mul`, `ai.onnx::Neg`, `ai.onnx::Range`, `ai.onnx::Reciprocal`, `ai.onnx::ReduceMean`, `ai.onnx::ReduceSum`, `ai.onnx::Reshape`, `ai.onnx::Scan`, `ai.onnx::Shape`, `ai.onnx::Sigmoid`, `ai.onnx::SimplifiedLayerNormalization`, `ai.onnx::Sin`, `ai.onnx::Slice`, `ai.onnx::Softplus`, `ai.onnx::Split`, `ai.onnx::Sqrt`, `ai.onnx::Squeeze`, `ai.onnx::Sub`, `ai.onnx::Transpose`, `ai.onnx::Unsqueeze`, `com.microsoft::GroupQueryAttention`, `com.microsoft::MatMulNBits`, `com.microsoft::RotaryEmbedding`, `com.microsoft::SkipSimplifiedLayerNormalization`

</details>

## `prompts.json`

| Campo | Describir | Preguntar |
|---|---|---|
| `text` | «Describe esta imagen en español.» | «Responde en español a la pregunta del audio sobre la imagen.» |
| `length` (S) | 216 | 1725 |
| `audio_pad_span` [inicio, fin) | — | `[1, 1501]` |
| `image_pad_span` [inicio, fin) | `[4, 200]` | `[1506, 1702]` |
| `positions_scheme` | `mrope` (M-RoPE) | `1d` (secuencial) |
| `next_position` | **34** | 1725 |

`eos_token_ids` = `[248046, 248044]` (`<|im_end|>`, `<|endoftext|>`), `max_new_tokens` = 200.
`position_ids` es `[3][S]`; la app lo envía como tensor `int64 [3, 1, S]`.

## Pseudocódigo

```text
# --- una vez ---
sesiones ← crear 4 sesiones de ORT (CPU EP, intra_op_num_threads = hilos)
P ← leer prompts.json ; V ← vocabulario byte-level de tokenizer.json

# --- por consulta ---
img ← foto RGB recortada al cuadrado central y escalada a 448×448 → uint8 [1,448,448,3] (NHWC, R,G,B)
F_img ← image_encoder(image = img)                                  # float32 [196,1024]
si modo == preguntar:
    pcm ← AudioRecord 16 kHz mono PCM16 / 32768.0, máximo 30 s, RELLENO con ceros hasta 480000
    F_aud ← audio_encoder(pcm = pcm[1,480000])                       # float32 [1,1500,1024]

m ← P.modes[modo]
E ← embed_tokens(input_ids = m.input_ids como int64 [1,S])         # float32 [1,S,1024]
E[0, m.image_pad_span[0] : m.image_pad_span[1], :] ← F_img          # copiar 196 filas
si modo == preguntar: E[0, m.audio_pad_span[0] : m.audio_pad_span[1], :] ← F_aud[0]   # 1500 filas

estado ← { past_key_values.N.key/value: ceros [1,2,0,256] ; past_conv.N: ceros [1,6144,4] ;
           past_recurrent.N: ceros [1,16,128,128] }

# prefill
out ← decoder(inputs_embeds = E, attention_mask = unos int64 [1,S],
              position_ids = m.position_ids como int64 [3,1,S], **estado)
pos ← m.next_position ; total ← S ; generados ← []
repetir hasta max_new_tokens:
    t ← argmax(out.logits[0, 0, :])                                 # greedy; logits es [1,1,248320]
    si t ∈ eos_token_ids: terminar
    generados.agregar(t) ; emitir(detok.push(bytes(t)))
    estado ← { past_* ← present_* correspondiente }                 # present.N.key → past_key_values.N.key
    total ← total + 1
    out ← decoder(inputs_embeds = embed_tokens([[t]]),               # [1,1,1024]
                  attention_mask = unos int64 [1,total],
                  position_ids = [[[pos]],[[pos]],[[pos]]] (int64 [3,1,1]), **estado)
    pos ← pos + 1
emitir(detok.flush())
```

### Detokenizador (byte-level de Qwen)

```text
bytes_to_unicode: la tabla de GPT-2 (256 bytes ↔ 256 caracteres imprimibles); se invierte una vez.
Para cada (token, id) en tokenizer.json.model.vocab: bytes[id] ← [byte_decoder[c] para c en token].
added_tokens con special=true → no producen texto; con special=false → su `content` en UTF-8.
ids 248077…248319 (relleno del vocabulario) → sin texto.

push(b): buf ← pendiente + b ; si buf termina con un carácter UTF-8 incompleto (lead byte 110xxxxx,
         1110xxxx o 11110xxx sin todos sus bytes de continuación 10xxxxxx), guárdalo en pendiente
         y devuelve solo la parte completa decodificada. flush(): decodifica lo pendiente.
```

`golden/detok_cases.json` trae casos `ids → texto` con ñ, á, ¿ y «» (2 de ellos con tokens que por sí solos no son UTF-8 válido).

## Trampas conocidas

1. **La posición del decode no es S.** En Describir la imagen comprime las posiciones (M-RoPE): con S = 216, el primer token generado usa la posición **34**. Usa siempre `next_position`.
2. **Preguntar usa posiciones secuenciales (1D)**, Describir usa M-RoPE. Es lo que vio el modelo en el entrenamiento: no «corrijas» Preguntar a M-RoPE.
3. **El audio siempre va relleno a 30 s.** Si se recorta a su duración, el modelo no emite EOS y entra en bucles (WER 21 % → 168 %). La latencia del prefill de Preguntar (1725 tokens) es un hallazgo para la tesis, no un bug.
4. **Logits solo del último token** (`[1,1,248320]`): no hay logits por posición.
5. `attention_mask` crece 1 en cada paso: su longitud es la de la secuencia total (S + tokens ya enviados).
6. Imagen en **NHWC, RGB, uint8**. En Android, `Bitmap.getPixels` da ARGB empaquetado: extrae R, G y B y descarta alfa. No mandes BGR ni normalices tú: el grafo normaliza.
7. Todas las fronteras son `float32`/`int64`/`uint8`; el fp16 del ViT de q8 es interno.
8. El EOS principal es `<|im_end|>` (248046). `generation_config.json` del modelo solo lista 248044: por eso `generate()` de transformers sigue después de `<|im_end|>`. La app para en ambos.
9. Cancelación: comprueba la bandera entre pasos del decoder (cada `run` es atómico).
10. Memoria por consulta (además de los pesos): los estados DeltaNet ocupan 18 × 16×128×128×4 B ≈ 18.9 MB (fijo); la caché KV, 6 capas × 2 × 2×L×256×4 B ≈ 24 KB por token (≈ 46 MB a 1925 tokens).

## Cómo verificar tu implementación

1. Abre los 4 `.onnx` en Netron y compara los nombres y formas con este documento.
2. Corre `python reference.py --check golden/ --variant q8` en tu PC: debe decir `5/5 casos OK`.
3. En Android, carga `golden/inputs/<id>/`, ejecuta cada etapa y compara contra `golden/q8/<id>/` con las tolerancias de `golden/q8/tolerances.json`. Criterio del plan: 32 tokens idénticos en al menos 4 de 5 casos.
