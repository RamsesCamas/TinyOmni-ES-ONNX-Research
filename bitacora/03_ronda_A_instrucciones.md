# 03 · Ronda A en ARM: instrucciones (la corre Ramsés)

Mide en tu teléfono lo que x86 no puede responder:
- qué variantes tienen kernels rápidos en ARM;
- cuántos tok/s y cuánto TTFT dan;
- cómo escalan con los hilos y los núcleos grandes;
- cuánto cuestan los encoders.

También corre los paquetes completos sobre los casos golden, así que **sirve de G0** (paridad en ARM).

## Opción 1 · Teléfono Android por USB (recomendada)
1. En el teléfono: Ajustes → Acerca del teléfono → toca 7 veces «Número de compilación» → Opciones de desarrollador → activa **Depuración USB**.
2. Conéctalo a la PC por USB y acepta el diálogo «¿Permitir depuración USB?». Desde WSL, el teléfono tiene que verse con `adb devices`: si no aparece, usa el `adb.exe` de Windows o `usbipd`. Dímelo y lo resolvemos.
3. Deja la pantalla encendida, el teléfono sobre una superficie fresca y, si puedes, **sin cargador** (si está cargando, solo anótalo).
4. Primero la prueba rápida (≈ 5 min, verifica que todo funciona):
   ```bash
   cd ~/Research/TinyOmni-ES-ONNX
   QUICK=1 bash bench/run_android.sh
   ```
5. Después, la ronda completa (≈ 50–70 min; copia ≈ 4 GB a `/data/local/tmp/tinyomni`, necesita ≈ 5.2 GB libres):
   ```bash
   bash bench/run_android.sh
   ```
6. Al final imprime dónde dejó `bitacora/mediciones/rondaA_<modelo>_<fecha>.jsonl` y su resumen `.md`. Con decirme «listo» basta: yo los leo de ahí.

Para borrar los archivos del teléfono al terminar: `adb shell rm -rf /data/local/tmp/tinyomni`

## Opción 2 · Raspberry Pi 5
```bash
# En la PC
bash bench/run_rpi.sh --pack                    # crea work/rpi_bundle.tar (≈ 3.7 GB)
scp work/rpi_bundle.tar pi@<ip>:~/
# En la RPi
tar xf rpi_bundle.tar && cd tinyomni_bench && bash bench/run_rpi.sh
# De vuelta en la PC
scp pi@<ip>:~/tinyomni_bench/mediciones/*.jsonl ~/Research/TinyOmni-ES-ONNX/bitacora/mediciones/
```

## Qué mide (en este orden)
1. Decode por variante (`q4_acc4`, `q4r_gptq_vp` = GPTQ con vocabulario podado, q4 y q8) con 1, 2, 4, 6 y 8 hilos.
2. Afinidad a los 4 núcleos más rápidos y *spinning* desactivado.
3. Contextos de 725 y 1725 tokens, y prefill por bloques de 256 y 512.
4. Encoders: ViT fp16, q4, fp32, w8 y w8+int8; audio a 30 s, con int8 y con ventana de 10 s.
5. Los paquetes q8, q4, `q4_acc4` y GPTQ podado (con los encoders de q8) completos sobre los 5 casos golden: TTFT por etapa, tasa y paridad.

Entre bloques espera 45 s para enfriar, y registra la temperatura de la batería al inicio de cada uno.
