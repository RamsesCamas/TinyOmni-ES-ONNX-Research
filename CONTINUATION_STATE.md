# Estado al 2026-12-17

## Hecho
- `RamsesCamas/TinyOmni-ES-0.8B-ONNX` publicado (commit `692e3698`): paquetes q8 (por defecto, 1.37 GB) y q4 (0.84 GB), `prompts.json`, `tokenizer.json`, `manifest.json`, `docs/io_contract.md`, `reference.py`, `golden/` y la tarjeta.
- `RamsesCamas/TinyOmni-ES-0.8B` corregido (commit `133724e0`): `model.safetensors` con claves corregidas (tensores idénticos) y tarjeta con 18 DeltaNet + 6 y enlace al repo ONNX. Desde el Hub carga con 0 faltantes y 0 inesperadas.
- Material de arranque local: `pasantia/diagnostico.md` y `pasantia/bienvenida.md` (no enviados).

## Pendiente
1. **G0 en la Raspberry Pi 5** (`reports/rpi5.md`). Confirma: operadores en ARM64, tolerancias (C9) y que exista el kernel int8 de 8 bits en ARM, del que depende la velocidad de q8.
   - Si q8 resulta lento en ARM → proponer q4 por defecto.
   - Si las tolerancias fallan sin cambiar los tokens → regenerar `golden/*/tolerances.json` con la variación de ARM.
2. Keystore de release y `applicationId`: no se eligieron en esta sesión; el PDF los pide antes del día 1.
3. Repo privado de GitHub para la app e invitación a [pasante] (`gh` no está instalado aquí).
4. Fecha de inicio y horas por día (pendientes en el PDF).
5. `HF_TOKEN` en `MultimodalUnifiedEncoders/.env` es inválido (401); la publicación usó el login guardado.

## Restricciones pendientes de aprobación (CONSTRAINTS.md)
- C2: `max_new_tokens = 200`.
- C4: `sdpa` en la reproducción del WER.
- C9: tolerancias de golden, pendientes de ARM.

## Reproducir
`export/` en orden numérico con `.venv/bin/python -P`.
- Fuentes fijadas en `export/common.py`.
- Paquete final: `40_assemble_variants.py` → `42_make_golden.py` → `43_io_contract.py` → `44_manifest.py`.
