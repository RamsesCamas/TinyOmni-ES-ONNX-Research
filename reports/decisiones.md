# Punto de control 1: las 5 decisiones del PDF, antes de exportar

Fecha: 2026-12-16. Cada cifra sale de un script de `export/` y su salida está en `reports/`.

## Hallazgo previo: el checkpoint publicado no carga
`RamsesCamas/TinyOmni-ES-0.8B/model.safetensors` guarda las claves con el prefijo equivocado:
`model.language_model.language_model.language_model.*` en el LLM y `model.language_model.visual.*` en el ViT.
Con `from_pretrained` quedan **474 claves MISSING y 473 UNEXPECTED**, tanto en transformers 5.2.0 como en 5.27.1. Es decir, el LLM y el ViT se inicializan al azar y los quickstart de la tarjeta no reproducen el modelo.
- Los tensores en sí están bien. Al renombrarlos cuadran 1:1 con la base, y los 120 tensores LoRA cumplen `pub ≈ bf16(base + 2·B@A)` del adaptador `checkpoints/grpo_unified/final` (89 % de los elementos son exactamente iguales y el resto difiere en el último bit de bf16). Ver `12_published_weights.md`.
- Para exportar se usa `work/tinyomni_fixed`: las mismas claves renombradas, con 0 faltantes, 0 inesperadas y todos los tensores idénticos al archivo (`13_fix_keys_local.py`).

## 1. ViT y embeddings (decisión 5): cerrada
Los 153 tensores de `visual` y el de `embed_tokens` son **idénticos** a Qwen3.5-0.8B. Solo difieren los objetivos de la LoRA (q/v_proj, in_proj_qkv/z y gate/up/down_proj): 120 tensores.
→ Se reutilizan `vision_encoder_q4` y `embed_tokens_q4` de onnx-community. Solo se reexporta el decoder (y el audio, que es nuevo).

## 2. Longitud del audio (decisión 1): cerrada → **fija a 30 s**
Se midió en Common Voice ES, en los mismos 100 clips del 21.24 % publicado (`14_eval_audio_trim.py`):

| Condición | WER | Tokens de audio |
|---|---|---|
| Relleno a 30 s | **21.24 %** (reproduce el publicado al 0.0001) | 1500 |
| Recortado a la duración | 167.89 % | 303 de media |

Con el audio recortado, la transcripción suele ser correcta, pero el modelo **no emite EOS** y entra en bucles ("en la cocina y en la cocina…"). Aprendió a parar apoyándose en el relleno. Por la regla del PDF (Δ ≤ 1 pp), la entrada queda fija en `[1, 480000]` → 1500 tokens. **Prefill de Preguntar = 1725 tokens.**

## 3. Plantilla de Preguntar: **necesita tu elección**
Hallazgo: en la Phase 2, los casos de audio+imagen entraron solo con `inputs_embeds` y sin `input_ids`. Por eso usaron **posiciones 1D**, no M-RoPE. Lo verifiqué en el commit de transformers del entrenamiento (`8213e0d`). Describir sí usó M-RoPE.

Se comparó texto {A, B} × posiciones {1d, mrope} en 10 fotos de VizWiz-val con la pregunta hablada (`15_preguntar.md`). Respuestas que contienen el dato preguntado (mi conteo; puedes revisarlo en la tabla):

| | 1d | mrope |
|---|---|---|
| A «Responde en español a la pregunta del audio sobre la imagen.» | 6/10 | 6/10 |
| B «¿Qué puedes ver en esta imagen?» | 5/10 | 5/10 |

- A gana un caso: falda azul. B dice «tablero de madera».
- 1d y mrope dan prácticamente el mismo texto.
- **En todas las condiciones el modelo responde con un caption**, nunca con una respuesta directa: ningún caso dice «blanco», «Dog Years» o «BlackBerry». Es lo esperado, porque en el entrenamiento la respuesta siempre fue un caption de XM3600. Va a la tarjeta como limitación.
- Aun así, Preguntar suele quedar más centrado que Describir. Ejemplos: «billete de 20 dólares» contra «número de dinero», y «mujer» contra «personas».

Recomendación: **A + posiciones 1d**. Empata con mrope, pero es lo que el modelo vio en el entrenamiento para este modo.

## 4. Plantilla de Describir: confirmar
`[propuesto]` «Describe esta imagen en español.», sin system prompt y con M-RoPE. Es el de la tarjeta y el de `run_phase3_v2.py:341`. No encontré el script exacto que produjo 0.2792 KW. Alternativas que también vio el modelo: «…de forma concisa.» (SFT de Phase 2) y «…en una oración concisa.» (`eval_robust`).

## 5. Logits del decoder: cerrada
Se corta en el último token antes de `lm_head` (propuesta del PDF). El grafo de onnx-community devuelve `[B,S,248320]`; con 1725 tokens serían 1.7 GB.

## Restricciones y decisiones pendientes de aprobación (CONSTRAINTS.md)
- C2: `max_new_tokens = 200`.
- C4: `sdpa` en vez de flash-attn al reproducir el WER (el baseline salió igual).
- C5: uso de `work/tinyomni_fixed`.
- C6: audio fijo a 30 s.
- ORT 1.32.0 en Python y Android `[propuesto]`.
- Imágenes golden: 5 de estos casos de VizWiz-val (CC BY 4.0, con atribución) `[propuesto]`.
- Tolerancias = 10× la variación medida entre 1, 4 y 6 hilos `[propuesto]`.
