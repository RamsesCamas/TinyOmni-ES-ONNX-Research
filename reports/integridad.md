## Reporte de integridad: paquete del asesor (pasos 0 a 5)

- **Commits:** `git log --oneline` en este repo (de `dbd72ee`, paso 0, a la publicación). En Hugging Face: -ONNX `692e3698`; original `133724e0`.

- **Desviaciones del SPEC/plan, todas aprobadas por el usuario:**
  - Preguntar con el texto A y posiciones 1D.
  - Dos paquetes: q8 por defecto y q4. El plan decía q4.
  - ViT fp16 en q8.
  - Audio con pesos de 8 bits en vez de int8 dinámico.
  - q8 con `accuracy_level=4`.
  - ORT 1.32.0 en vez de «la última 1.27.x» (cumple el ≥1.27.0 del PDF).
  - Se resubió el checkpoint original.

- **Restricciones nuevas:**
  - C2 (`max_new_tokens = 200`): agente, pendiente.
  - C4 (`sdpa`): agente, pendiente.
  - C5 (`tinyomni_fixed`): aprobada.
  - C6 (audio de 30 s): aprobada por la regla del PDF.
  - C7, C8 y C10: aprobadas.
  - C9 (tolerancias): agente, pendiente de G0 en ARM.

- **Zonas protegidas:**
  - `MultimodalUnifiedEncoders/` intacto: solo lectura, sin ediciones.
  - `golden/` y `tolerances.json` regenerados solo con `42_make_golden.py`, tras cambios aprobados.

- **Verificación ejecutada:**
  - Decoder fp32 con pesos intercambiados contra PyTorch: 20/20 casos con 32 tokens idénticos (`reports/26_decoder.md`).
  - Paquete completo q8 contra PyTorch: 16/20, top-1 19/20. q4: 0/20, top-1 12/20 (`reports/41_e2e.md`).
  - WER del audio final: 21.04 % (PyTorch: 21.24 %).
  - `reference.py --check golden/`: 5/5 en q8 y 5/5 en q4 (`reports/45_check_x86_*.txt`).
  - Detokenizador: 248 077/248 077 ids y 2000/2000 secuencias iguales a tokenizers (`reports/30_detok.md`).
  - Hub: 93 archivos coinciden con el manifest, y el original carga con 0 claves faltantes (`reports/50_publish.json`).

- **No verificado:**
  - ARM64: la Raspberry Pi 5 y el teléfono (lo hace el usuario).
  - La velocidad de q8 con `accuracy_level=4` en ARM.
  - Una descarga completa del repo -ONNX desde cero (se verificaron los tamaños y SHA-256 en el Hub, no se volvió a bajar).

- **Contra baseline:**
  - WER publicado 21.24 %, reproducido exactamente.
  - Prueba rápida de onnx-community q4: decode de ~14 tok/s (40 tokens en 2.9 s, con texto corto).
  - Paquete q4 en el modo Describir: 32.9 tok/s.
  - Paquete q8 con `accuracy_level=4`: 24.5 tok/s en Describir. Sin ese atributo: 1.2 tok/s.

- **Reglas propias adoptadas en la sesión** (para podar):
  - Usar `python -P` en vez de `-I` (con `-I` se pierden los paquetes de `~/.local`).
  - Validar los grafos con una sesión de ORT en vez de `onnx.checker` (el checker no conoce los ops de ORT).
  - Floor de 1e-4 en las tolerancias.
  - Mapear los pesos del proyector por forma (dimensión 2048).

- **Rechazos, fallbacks o fallas de subagentes:** ninguno.
  - edge-tts 7.2.8 devolvía 403; se actualizó a 7.4.2 (misma voz).
  - El `HF_TOKEN` de `.env` es inválido; se usó el login guardado.
