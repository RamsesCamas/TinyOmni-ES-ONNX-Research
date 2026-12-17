# CONSTRAINTS

| ID | Archivo:línea | Qué limita | Por qué | Origen | Estado |
|----|---------------|------------|---------|--------|--------|
| C1 | SPEC.md | Imagen fija de 448×448 (196 tokens) | Formas constantes y posiciones precalculables | PDF | aprobada |
| C2 | SPEC.md | `max_new_tokens = 200` | Coincide con la evaluación de visión (`max_new_tokens=200`) | agente | pendiente |
| C3 | SPEC.md | Logits solo del último token | Memoria en el prefill (PDF, decisión 2) | PDF | aprobada |
