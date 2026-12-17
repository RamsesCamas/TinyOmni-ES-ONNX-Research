# Paquetes q8 y q4

- decoder q4 reconstruido; SHA-256 del .onnx_data igual al de 22: True
- image_encoder q8: preproceso + vision_encoder_fp16.onnx (entradas que eran initializers, quitadas de graph.input: 0)
- image_encoder q4: preproceso + vision_encoder_q4.onnx (initializers duplicados eliminados: 9 (contenido idéntico entre copias: True); entradas que eran initializers, quitadas de graph.input: 0)
- audio_encoder (q8 = q4): 72 MatMulNBits de 8 bits; proyector en fp32 (excluidos: ['node_MatMul_716', 'node_MatMul_718'])

| Variante | Archivo | MB | SHA-256 |
|---|---|---|---|
| q8 | audio_encoder.onnx | 0.7 | `294c72e235038676…` |
| q8 | audio_encoder.onnx_data | 126.5 | `2e4d6fd397f986bc…` |
| q8 | decoder.onnx | 0.9 | `23fa70dd9b2cbf1d…` |
| q8 | decoder.onnx_data | 873.1 | `cac05710491a2711…` |
| q8 | embed_tokens.onnx | 0.0 | `33ab7e101b39950d…` |
| q8 | embed_tokens.onnx_data | 162.9 | `9210b1d26eb14136…` |
| q8 | image_encoder.onnx | 0.2 | `2760b83f1c6d1b43…` |
| q8 | image_encoder.onnx_data | 204.8 | `83a2b4babd9a146d…` |
| q8 | **total** | **1369** | |
| q4 | audio_encoder.onnx | 0.7 | `294c72e235038676…` |
| q4 | audio_encoder.onnx_data | 126.5 | `2e4d6fd397f986bc…` |
| q4 | decoder.onnx | 0.9 | `eab925fdfd09115e…` |
| q4 | decoder.onnx_data | 485.4 | `c35807f0cbfaf027…` |
| q4 | embed_tokens.onnx | 0.0 | `33ab7e101b39950d…` |
| q4 | embed_tokens.onnx_data | 162.9 | `9210b1d26eb14136…` |
| q4 | image_encoder.onnx | 0.2 | `a3a0932b42872c77…` |
| q4 | image_encoder.onnx_data | 64.9 | `7d3365eadf3db52c…` |
| q4 | **total** | **841** | |
