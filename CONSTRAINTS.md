# CONSTRAINTS

| ID | Archivo:línea | Qué limita | Por qué | Origen | Estado |
|----|---------------|------------|---------|--------|--------|
| C1 | SPEC.md | Imagen fija de 448×448 (196 tokens) | Formas constantes y posiciones precalculables | PDF | aprobada |
| C2 | SPEC.md | `max_new_tokens = 200` (v1.0.0) → 64 en v1.1.0 | H11: con el freno, ninguna salida pasa de 48 tokens | agente; usuario | aprobada (64 en v1.1.0, 2026-12-17) |
| C3 | SPEC.md | Logits solo del último token | Memoria en el prefill (PDF, decisión 2) | PDF | aprobada |
| C4 | export/14_eval_audio_trim.py | Atención `sdpa` en vez de `flash_attention_2` en la reproducción de WER | flash_attn no está instalado (wheel de terceros); el baseline se reprodujo igual: 21.2398 % | agente | pendiente |
| C5 | export/13_fix_keys_local.py | Se usa `work/tinyomni_fixed` (claves renombradas, tensores bit a bit iguales) en vez del checkpoint publicado | El publicado no carga en transformers 5.2 ni 5.27.1 (474 claves MISSING) | agente | aprobada |
| C6 | SPEC.md | Audio fijo `[1,480000]` → 1500 tokens (v1.0.0) | Decisión 1 del PDF: el recorte sube el WER de 21.24 % a 167.89 % (n=100) | PDF + medición | sustituida en v1.1.0 por C11 |
| C7 | export/28_build_audio_encoder.py | Audio con pesos de 8 bits (MatMulNBits) en vez de int8 dinámico | El int8 dinámico sube el WER a 33.54 %; w8 da 20.73 % | medición; usuario | aprobada |
| C8 | SPEC.md | Dos paquetes (q8 por defecto, q4 como el PDF); ViT fp16 en q8 | q4 degrada el decoder (1/20) y el ViT (2/10) | medición; usuario | aprobada |
| C9 | export/42_make_golden.py | Tolerancias = 10 × la variación observada entre hilos {1,4,6} × optimización {ALL,BASIC} en x86, con piso de 1e-4 | El PDF deja la tolerancia al asesor; falta confirmarla en ARM | agente | pendiente (G0 en la RPi) |
| C10 | export/40_assemble_variants.py | Decoder q8 con accuracy_level=4 (activaciones int8 por bloque en el cómputo) | Sin él: 1.2 tok/s; con él: 28.6 tok/s; concordancia de 16/20 a 13/20 | medición; usuario | aprobada |
| C11 | (v1.1.0) prompts.json / reference.py | Ventana de audio de Preguntar W = 10 s (500 tokens de audio; prefill 725) en vez de 30 s | H7: keyword overlap igual (Δ +0.006, IC −0.008/+0.019); prefill 2.4× menor. Cambia C6 y la grabación máxima de la app | medición; agente | aprobada (2026-12-17) |
| C12 | (v1.1.0) reference.py / contrato | Freno de repeticiones (4-grama ×3) + max_new_tokens = 64 | H11: −33 % de tokens generados sin pérdida de keyword overlap; acota el peor caso | medición; agente | aprobada (2026-12-17) |
| C13 | (v1.1.0) decoder | Vocabulario de salida podado a 131 525 tokens (español de CV+XM3600 ∪ ASCII) con salida next_token | H6: 0 tokens fuera en lo medido; −16 % de bytes del decoder q4 | medición; agente | aprobada (2026-12-17) |
| C14 | (v1.1.0) decoder | Prefill por bloques de 256 | H8: exacto en q4/fp32; −20–31 % de RAM pico | medición; agente | aprobada (no cambia el comportamiento) |
| C15 | (v1.1.0) decoder | Receta de 4 bits GPTQ (+8 bits en grupos sensibles) | H5: KL 3× menor que RTN con el mismo tamaño | medición; agente | aprobada: GPTQ 4 bits por defecto (2026-12-17) |
| C16 | (v1.1.0) golden / reference.py | Paridad con teacher forcing y tie_margin = 0.5 en vez de 32 tokens idénticos | Los golden tienen casi empates que el cómputo int8 y otros kernels voltean (bitacora/11) | medición; usuario | aprobada (2026-12-17) |
