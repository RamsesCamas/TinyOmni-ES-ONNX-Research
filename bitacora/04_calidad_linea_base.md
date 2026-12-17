# 04 · Calidad de la línea base (v1.0.0) con el evaluador ampliado

**Fecha:** 2026-12-17 · **Script:** `export/60_eval_quality.py` · **Crudos:** `mediciones/calidad.jsonl`, `mediciones/calidad_<variante>_items.jsonl`

## Pregunta
¿Cuánto se aleja cada variante ONNX de TinyOmni-ES en PyTorch fp32, medido con más casos que en v1.0.0 (20) y con métricas continuas, que permitan comparar recetas de cuantización?

## Método
- **Referencia:** PyTorch fp32 (Whisper fp16, como en el entrenamiento), calculada una vez y guardada en `work/pt_cache/`.
- **VizWiz-val, 50 fotos × 2 modos.** Son las primeras 50 respondibles con consenso ≥ 5 y no se usaron en el entrenamiento. En Preguntar, la pregunta hablada rota entre 10 plantillas en español, sintetizadas con la voz del entrenamiento.
  - Métricas: casos con los primeros 32 tokens idénticos, top-1 del primer paso, y **KL(PyTorch ‖ ONNX) del siguiente token**, promediada sobre los 32 pasos con *teacher forcing* (el decoder ONNX recibe los tokens de PyTorch).
- **XM3600:** las primeras 100 de `xm3600_es.json`, el subconjunto de la evaluación publicada (`run_phase3_v2.py:324`). Describir, greedy hasta 200 tokens, **keyword overlap** (`rewards_v2.reward_keyword_overlap`, la métrica del artículo) con IC 95 % por *bootstrap*.
- **WER:** 100 clips de Common Voice ES (los del 21.24 % publicado), transcripción con la tubería **ONNX completa** (encoder de audio, embeddings y decoder). Paro en `<|im_end|>` o `<|endoftext|>`.
- Todo corre con la tubería de `reference.py` (ORT 1.32.0 CPU), desde las entradas crudas (foto 448×448 uint8 y PCM).

## Resultados

| Variante | VizWiz Describir: 32 tokens = PyTorch | VizWiz Preguntar: 32 tokens = PyTorch | top-1 (D / P) | KL media (D / P) | Keyword overlap XM3600 | WER CV-ES |
|---|---|---|---|---|---|---|
| PyTorch fp32 (referencia) | — | — | — | — | 0.271 (IC 0.234–0.312) | 21.24 %† |
| **q8 v1.0.0** | **34/50** | **26/50** | 45 / 48 | **0.0030 / 0.0027** | **0.276** (IC 0.236–0.316) | **19.31 %** |
| q4 v1.0.0 | 2/50 | 0/50 | 28 / 26 | 0.170 / 0.212 | 0.233 (IC 0.195–0.273) | 20.73 % |

† Con `generate()` de transformers, que solo para en `<|endoftext|>`. Las filas ONNX paran también en `<|im_end|>`, como la app; por eso no son estrictamente comparables con la referencia, pero sí entre sí.

## Lectura
1. **q8 es indistinguible de PyTorch en la métrica de la tesis** (0.276 contra 0.271). Su KL (~0.003 nats) es ≈ 60 veces menor que la de q4.
2. **q4 (RTN, bloque 32) pierde ≈ 14 % de keyword overlap** (0.233 contra 0.271) y casi nunca reproduce los primeros 32 tokens. Coincide con lo visto en v1.0.0 con 20 casos (0/20).
3. El audio sufre poco con 4 bits en el decoder (WER +1.4 pp contra q8): el daño de q4 está sobre todo en la descripción visual.
4. La KL resulta mucho más sensible que la concordancia exacta, así que se usa como métrica rápida para filtrar recetas de cuantización (H5), y la evaluación completa queda para las finalistas.

## Amenazas a la validez
- 100 imágenes de XM3600 dan intervalos anchos (± 0.04). La comparación entre variantes sobre las mismas imágenes debe hacerse pareada (se añade en el reporte de H5).
- XM3600 se usó en el entrenamiento (SFT y GRPO): mide fidelidad al modelo, no generalización. VizWiz-val sí es externo.
- Las preguntas de Preguntar son plantillas, no las preguntas reales de VizWiz traducidas: se mide fidelidad a PyTorch, no exactitud de VQA (el modelo responde con captions, ver `00_estado_v1.0.0.md`, H-d).
