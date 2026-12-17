# G0: prueba en la Raspberry Pi 5 (ARM64, solo CPU)

La ejecuta Ramsés. Confirma que todos los operadores existen en el CPU EP de ARM64 y que las salidas caen dentro de las tolerancias, que se fijaron midiendo en x86. También da la primera latencia en ARM.

## 1. Entorno (una vez)
```bash
# Raspberry Pi OS de 64 bits o Ubuntu ARM64, Python ≥ 3.10
python3 -m venv ~/tinyomni-venv
~/tinyomni-venv/bin/pip install "onnxruntime==1.32.0" numpy
~/tinyomni-venv/bin/python -c "import onnxruntime, platform; print(onnxruntime.__version__, platform.machine())"
# debe imprimir: 1.32.0 aarch64
```

## 2. Copiar el paquete (≈ 2.4 GB con las dos variantes y golden/)
Opción A, desde la PC (WSL) por la red local, antes de publicar:
```bash
rsync -avh --progress /home/ramses/Research/TinyOmni-ES-ONNX/package/ pi@<ip-de-la-pi>:~/tinyomni/
```
Opción B, ya publicado:
```bash
~/tinyomni-venv/bin/pip install "huggingface_hub>=1.31"
~/tinyomni-venv/bin/hf download RamsesCamas/TinyOmni-ES-0.8B-ONNX --local-dir ~/tinyomni
```

## 3. Correr la paridad (las dos variantes)
```bash
cd ~/tinyomni
~/tinyomni-venv/bin/python reference.py --check golden/ --variant q8 --threads 4 | tee g0_q8.txt
~/tinyomni-venv/bin/python reference.py --check golden/ --variant q4 --threads 4 | tee g0_q4.txt
```
Cada comando imprime una línea JSON por caso (`ok`, diferencias por etapa, tiempos y RSS) y al final `RESULTADO [q8]: N/5 casos OK`.

## 4. Qué revisar
- **G0 aprobado:** `RESULTADO` con ≥ 4/5 en q8, sin errores al crear las sesiones.
- Si alguna sesión falla con «Could not find an implementation for…», falta un operador en ARM64: anota el operador y el grafo.
- Si `ok` es falso solo por `image_max_abs`, `audio_max_abs` o `embeds_max_abs` (no por tokens), la tolerancia de x86 es demasiado estrecha para ARM: pega los valores y lo ajustamos.
- Pega aquí `g0_q8.txt` y `g0_q4.txt`.
