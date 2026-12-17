# SPEC: optimización para CPU de smartphone (v1.0.0 → v1.1.0)

Estado: **congelado** el 2026-12-17 (plan aprobado por Ramsés). Lo marcado `[propuesto]` necesita aprobación antes de usarse para decidir.

## Objetivo e hipótesis
Que la app corra TinyOmni-ES-0.8B en la CPU de un smartphone con **decode ≥ 5 tok/s (mínimo) y ≥ 15 tok/s (meta)**, y con el menor tiempo al primer token posible, sin perder calidad respecto de q8 v1.0.0. La app de la pasantía solo carga los `.onnx`: toda optimización vive en los grafos, en `prompts.json` o en opciones de sesión documentadas en el contrato.

Hipótesis principal: en ARM el decode está limitado por ancho de banda de memoria. Lo que reduce bytes leídos por token (4 bits en vez de 8, `lm_head` más chico) sube los tok/s casi linealmente, siempre que exista kernel NEON para el formato.

Refutación: si en ARM el q4 con `accuracy_level=4` no supera 5 tok/s con 4 hilos en núcleos grandes, la meta no es alcanzable sin cambiar la arquitectura (eso queda en trabajo futuro, no se improvisa).

## Fijo (no se mueve sin aprobación)
- Modelo: TinyOmni-ES-0.8B `@133724e0`; grafos derivados de v1.0.0 (`git tag v1.0.0`).
- Runtime: ONNX Runtime 1.32.0, CPU EP (Python y `onnxruntime-android:1.32.0`). Sin NNAPI, XNNPACK ni QNN en esta fase.
- Plantillas, orden de la secuencia y posiciones de `prompts.json` v1.0.0. Greedy, `max_new_tokens = 200`, EOS {248046, 248044}.
- Audio fijo a 30 s, **salvo que H7 se apruebe en el punto de control A** (cambiaría C6).

## Métricas
- **Velocidad:** `decode_tok_s` (sin contar el primer token), `ttft_ms` desglosado por etapa (imagen, audio, ensamblado, prefill), `t_load_ms`, RSS pico y tamaño en disco.
- **Calidad contra PyTorch fp32 (`export/60_eval_quality.py`):**
  - casos con 32 tokens idénticos;
  - KL media del siguiente token en modo *teacher forcing* sobre la salida de PyTorch;
  - WER en 100 clips de Common Voice ES;
  - keyword overlap en XM3600 (100 imágenes, métrica del artículo: `rewards_v2.reward_keyword_overlap`).
- **Conjuntos:** 50 imágenes de VizWiz-val × 2 modos (preguntas en español, edge-tts es-MX-DaliaNeural) y 100 de XM3600. Los 10 casos de v1.0.0 son un subconjunto.

## Protocolo de medición de velocidad
- ≥ 5 repeticiones, 2 de calentamiento descartadas; se reporta mediana e IQR.
- Hilos fijos por fila; se registran modelo de dispositivo, SoC, núcleos usados y temperatura si está disponible.
- Entradas: los casos de `golden/` (nunca capturas en vivo).
- Crudos en `bitacora/mediciones/*.jsonl`; cada tabla de la bitácora cita su archivo.

## Criterio de calidad para la variante por defecto (aprobado el 2026-12-17)
Keyword overlap en XM3600 con diferencia pareada contra PyTorch fp32 cuyo IC 95 % (*bootstrap*) contenga el 0, y WER ≤ WER de q8 + 1 pp. La KL del siguiente token es métrica secundaria. La concordancia exacta de 32 tokens se reporta, pero no decide: ninguna variante de 4 bits la alcanza (bitacora/08). El criterio original `[propuesto]` («32 tokens idénticos ≥ q8 − 2») queda descartado.

## Decisiones del punto de control A (2026-12-17, Ramsés)
- Ventana de audio de **10 s** (500 tokens; la app graba como máximo 10 s). Sustituye a C6.
- **Freno de repeticiones** (4-grama × 3) y **`max_new_tokens = 64`**.
- **Vocabulario de salida español ∪ ASCII** (131 525 tokens) con la salida `next_token`.
- **Variante por defecto q4 = GPTQ** (bloque 32, asimétrico, `accuracy_level=4`); q8 se mantiene como opción.
- **Paridad de los golden con *teacher forcing*** y `tie_margin = 0.5` (bitacora/11).
- Pendiente de ARM (ronda A): variante del ViT (fp16, w8a4 o fp32) e hilos recomendados.

## Zonas protegidas
`package/` de v1.0.0 (se regenera solo en el paso 4), `package/golden/`, `export/26_*`, `export/41_*`, `export/60_*` una vez congelado, este SPEC y `MultimodalUnifiedEncoders/` (solo lectura).

## Fuera de alcance
Reentrenar, destilar o cambiar `downsample_factor` del proyector; otros execution providers; código Kotlin para la persona pasante.
