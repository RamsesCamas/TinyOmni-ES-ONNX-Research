# Resumen de mediciones

Archivos: /home/ramses/Research/TinyOmni-ES-ONNX/bitacora/mediciones/prueba_emulador_sdk_gphone64_x86_64_20261217_0611.jsonl

Dispositivo: `{"machine": "x86_64", "model": "sdk_gphone64_x86_64", "soc": "ranchu", "platform": "", "cpu": " Android virtual processor", "cpu_parts": "", "ort": "1.32.0"}`

## Decoder (sintético)

| Etiqueta | Grafo | Hilos | Contexto | Bloque prefill | Prefill ms (med) | Decode tok/s (med) | IQR tok/s | RSS MB |
|---|---|---|---|---|---|---|---|---|
| quick_decoder | onnx/q4 | 4 | 216 | — | 1950 | **1.0** | 1.0–1.0 | 1129 |

## Pipeline sobre golden

| Etiqueta | Caso | Hilos | image ms | audio ms | prefill (tokens) ms | TTFT ms | Decode tok/s | 32 tokens = golden | paridad forzada | RSS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| quick_pipeline | d1_falda | 4 | 489 | 0 | (216) 2083 | **2581** | **0.9** | True | 10/10 | 1677 |
| quick_pipeline | d2_almohada | 4 | 495 | 0 | (216) 1979 | **2482** | **0.9** | False | 25/25 | 1752 |
| quick_pipeline | p1_billete | 4 | 479 | 385 | (725) 6036 | **6909** | **0.9** | True | 15/15 | 1965 |
| quick_pipeline | p2_playera | 4 | 483 | 374 | (725) 6049 | **6916** | **0.9** | True | 18/18 | 2023 |
| quick_pipeline | p3_laptop | 4 | 470 | 363 | (725) 6079 | **6921** | **0.9** | True | 14/14 | 2036 |

## Temperatura de batería al inicio de cada bloque

quick_decoder: 25 °C · quick_pipeline: 25 °C

