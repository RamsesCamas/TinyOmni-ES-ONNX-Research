# 2.3 audio_encoder.onnx

- log-mel torch contra WhisperFeatureExtractor (5 clips): max abs Δ = 2.265e-05
- AudioEncoder torch contra HF Whisper fp32 + proyector: max abs Δ = 3.930e-04
- fp32 exportado: E/S [('pcm', [1, 480000], 'tensor(float)')] → [('audio_features', [1, 1500, 1024], 'tensor(float)')]
- ORT fp32 contra torch fp32: max abs Δ = 2.230e-04
- MatMul/Gemm del proyector excluidos de la cuantización: []

## WER en Common Voice ES (hf_test, primeros 100 clips, mismo LLM bf16 y mismo protocolo que eval_final)

| Ruta de audio | Tamaño (MB) | WER | max abs Δ contra torch fp16 | ms/clip ORT CPU (x86) |
|---|---|---|---|---|
| torch Whisper fp16 (como en el entrenamiento) | — | 21.24 % | — | — |
| ONNX fp32 | 368.8 | 20.83 % | 1.422 | 789 |
| ONNX dyn8 | 102.9 | 33.54 % | 5.872 | 590 |
| ONNX w8 | 116.7 | 20.73 % | 2.752 | 869 |
