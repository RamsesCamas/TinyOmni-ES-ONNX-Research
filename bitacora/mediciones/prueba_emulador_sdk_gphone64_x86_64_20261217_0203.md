# Resumen de mediciones

Archivos: /home/ramses/Research/TinyOmni-ES-ONNX/bitacora/mediciones/prueba_emulador_sdk_gphone64_x86_64_20261217_0203.jsonl

Dispositivo: `{"machine": "x86_64", "model": "sdk_gphone64_x86_64", "soc": "ranchu", "platform": "", "cpu": " Android virtual processor", "cpu_parts": "", "ort": "1.32.0"}`

## Decoder (sintético)

| Etiqueta | Grafo | Hilos | Contexto | Bloque prefill | Prefill ms (med) | Decode tok/s (med) | IQR tok/s | RSS MB |
|---|---|---|---|---|---|---|---|---|
| quick_decoder | cand/q4_acc4 | 4 | 216 | — | 2868 | **0.6** | 0.6–0.6 | 1658 |

## Pipeline sobre golden

| Etiqueta | Caso | Hilos | image ms | audio ms | prefill (tokens) ms | TTFT ms | Decode tok/s | 32 tokens = golden | RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| quick_pipeline | d1_falda | 4 | 888 | 0 | (216) 2925 | **3822** | **0.6** | True | 1821 |
| quick_pipeline | d2_almohada | 4 | 779 | 0 | (216) 2733 | **3523** | **0.6** | True | 1856 |
| quick_pipeline | p1_billete | 4 | 604 | 1439 | (1725) 10102 | **12170** | **0.7** | True | 2685 |
| quick_pipeline | p2_playera | 4 | 587 | 1186 | (1725) 9455 | **11242** | **0.7** | True | 3118 |
| quick_pipeline | p3_laptop | 4 | 606 | 1140 | (1725) 9459 | **11216** | **0.7** | True | 3121 |

## Temperatura de batería al inicio de cada bloque

quick_decoder: 25 °C · quick_pipeline: 25 °C

