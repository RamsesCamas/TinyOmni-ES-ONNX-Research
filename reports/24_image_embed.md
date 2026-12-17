# 2.1–2.2 embed_tokens.onnx e image_encoder.onnx

- vision_encoder_q4: initializers duplicados eliminados: 9 (contenido idéntico entre copias: True)
- vision_encoder_q4: entradas que eran initializers, quitadas de graph.input: 0
- image_encoder E/S: [('image', [1, 448, 448, 3], 'tensor(uint8)')] → [('image_features', [196, 1024], 'tensor(float)')]
- pixel_values (grafo) contra Qwen2VLImageProcessorFast, 10 imágenes: max abs Δ = 0.000e+00
- image_features q4 contra PyTorch fp32: max abs Δ = 3.2528; coseno mínimo por token = 0.43493
- embed_tokens q4 contra PyTorch, 512 ids al azar: max abs Δ = 0.0063; coseno mínimo = 0.99588
  - decoder.onnx: 0.9 MB
  - decoder.onnx_data: 485.4 MB
  - embed_tokens.onnx: 0.0 MB
  - embed_tokens.onnx_data: 162.9 MB
  - image_encoder.onnx: 0.2 MB
  - image_encoder.onnx_data: 64.9 MB
