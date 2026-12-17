# CONSTRAINTS

| ID | Archivo:línea | Qué limita | Por qué | Origen | Estado |
|----|---------------|------------|---------|--------|--------|
| C1 | SPEC.md | Imagen fija de 448×448 (196 tokens) | Formas constantes y posiciones precalculables | PDF | aprobada |
| C2 | SPEC.md | `max_new_tokens = 200` | Coincide con la evaluación de visión (`max_new_tokens=200`) | agente | pendiente |
| C3 | SPEC.md | Logits solo del último token | Memoria en el prefill (PDF, decisión 2) | PDF | aprobada |
| C4 | export/14_eval_audio_trim.py | Atención `sdpa` en vez de `flash_attention_2` en la reproducción de WER | flash_attn no está instalado (wheel de terceros); el baseline se reprodujo igual: 21.2398 % | agente | pendiente |
| C5 | export/13_fix_keys_local.py | Se usa `work/tinyomni_fixed` (claves renombradas, tensores bit a bit iguales) en vez del checkpoint publicado | El publicado no carga en transformers 5.2 ni 5.27.1 (474 claves MISSING) | agente | aprobada |
| C6 | SPEC.md | Audio fijo `[1,480000]` → 1500 tokens | Decisión 1 del PDF: el recorte sube el WER de 21.24 % a 167.89 % (n=100) | PDF + medición | aprobada (regla del PDF) |
