# 2.4 Construcción de decoder.onnx

- Pesos MatMul mapeados y verificados bit a bit contra la base: 187
- Reemplazados por TinyOmni: 120
- Objetivos LoRA que difieren de la base en el checkpoint: 120
- Chequeo duro: el conjunto reemplazado coincide exactamente con los 120 objetivos LoRA ✔
- Insertado `Slice(starts=-1, axes=1)` antes de `/lm_head/MatMul`: logits `[batch, 1, 248320]`
- fp32: `/home/ramses/Research/TinyOmni-ES-ONNX/work/decoder_fp32/decoder.onnx` (sesión de ORT CPU creada sin errores)
- q4: `package/onnx/decoder.onnx` + `.onnx_data`, 486.3 MB, 187 MatMulNBits (sesión de ORT CPU creada sin errores)
