# Casos golden

Generados con `reference.py` sobre los `.onnx` de este repo, en **ONNX Runtime 1.32.0 CPU, 4 hilos y `ORT_ENABLE_ALL`** (x86-64). Son 5 casos: 2 de Describir y 3 de Preguntar.

```
cases.json                         id, modo, origen de la imagen y pregunta
inputs/<id>/image_u8.npy           uint8 [1,448,448,3] (NHWC, RGB): entrada exacta de image_encoder
inputs/<id>/image.png              la misma imagen, para verla
inputs/<id>/pcm.npy                float32 [1,480000]: entrada exacta de audio_encoder (solo Preguntar)
inputs/<id>/question.wav|.txt      la pregunta hablada (16 kHz, mono, PCM16) y su texto
<variante>/tolerances.json         tolerancias por etapa y criterio de aprobación
<variante>/<id>/image_features.npy, audio_features.npy, inputs_embeds.npy, position_ids.npy
<variante>/<id>/expected.json      tokens, texto, primeros 32 tokens y top-5 del primer paso
detok_cases.json                   casos ids → texto para el detokenizador
```

**Criterio** (plan de la pasantía): en al menos 4 de 5 casos, los primeros 32 tokens son idénticos y las salidas de los encoders quedan dentro de `tolerances.json`.

Las tolerancias valen 10 × la variación observada entre {1, 4, 6} hilos × {ALL, BASIC} en x86. Falta confirmarlas en ARM64 (Raspberry Pi 5 y teléfono); si ARM las excede sin cambiar los tokens, se ajustan en una nueva revisión.

**Casi empate conocido (q8, `p2_playera`):** en el tercer token, «con» y «de» quedan prácticamente empatados. Con 4 y 6 hilos sale el golden («T-shirt con logotipo de Minnesota Twins 91»); con 1, 2 u 8 hilos sale «T-shirt de un equipo de fútbol con el logo de Minnesota y el texto "91 Wins"», que es justo la salida de PyTorch. Las dos son correctas. El cómputo int8 por bloques del decoder q8 (`accuracy_level=4`) depende del reparto entre hilos. Por eso el criterio es 4 de 5 y no 5 de 5.

Imágenes: VizWiz (CC BY 4.0). Preguntas: voz sintética edge-tts es-MX-DaliaNeural, la misma del entrenamiento.
