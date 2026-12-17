# Estado al 2026-12-17 (fase de optimización)

## Hecho
- v1.0.0 publicado y congelado (etiqueta git `v1.0.0`; HF -ONNX `692e3698`, original `133724e0`).
- Fase de optimización (SPEC: `SPEC_OPTIMIZACION.md`; bitácora: `bitacora/00–12`):
  - Instrumentos: `bench/` (`bench.py`, `tinyomni_bench.cpp` para Android y x64, `run_android.sh`, `run_rpi.sh`, `summarize.py`) y `export/60_eval_quality.py`.
  - Experimentos cerrados: H1 (`accuracy_level=4`), H5 (sensibilidad y GPTQ), H6 (poda español ∪ ASCII), H7 (ventana de audio), H8 (prefill por bloques), H11 (freno de repeticiones) y la paridad con *teacher forcing*.
  - Candidato `staging/v1.1.0-rc/` (sin publicar), armado con `export/80_build_rc.py`. Paridad 5/5 en x86 y en el emulador.

## Pendiente
1. **Punto de control A** (`bitacora/10_punto_control_A.md`): Ramsés decide la ventana de audio, el freno, la poda, la variante por defecto, el criterio de calidad y el de paridad.
2. **Ronda A en ARM:** `bash bench/run_android.sh` (o `run_rpi.sh`). Decide el ViT (fp16, fp32, w8 o w8a4), los hilos recomendados y las cifras en el teléfono.
3. Con esas decisiones: rearmar con `80_build_rc.py`, cambiar la tarjeta (README) y `manifest.json`, regenerar `package/` como v1.1.0 y publicar (punto de control B).
4. Heredados: keystore y `applicationId`, repo de GitHub de la app, fecha de inicio.
5. Restricciones pendientes de aprobación: C2, C4, C9, C11–C15 (`CONSTRAINTS.md`).

## Reproducir
- `export/` en orden numérico con `.venv/bin/python -P`.
- Candidato: `python -P export/80_build_rc.py --window 10 --vit fp16`.
- Con `TINYOMNI_PKG=<dir>`, los scripts 31/42/43/44 trabajan sobre otro paquete. Sin la variable reproducen v1.0.0 exactamente (verificado para `prompts.json` y el contrato).
