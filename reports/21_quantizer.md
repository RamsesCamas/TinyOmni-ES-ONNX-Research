# 2.4a ¿El cuantizador de ORT reproduce el q4 de onnx-community?

Configuración: MatMulNBitsQuantizer {'block_size': 32, 'is_symmetric': False, 'accuracy_level': None}, RTN (DEFAULT), ORT 1.32.0

- MatMulNBits propios: 187, de onnx-community: 187, comunes: 187
- Atributos (bits, block_size, K, N) distintos: 0
- Arreglos idénticos bit a bit: quant 0/187, scales 186/187, zp 27/187
- Peor error relativo de scales: 1.000e+00 (model.layers.0.gdn.in_proj_qkv.MatMul.weight)

## Comparación de los pesos descuantizados (3 tensores representativos)
| Tensor | max abs(deq_ORT − W) | media | max abs(deq_oc − W) | media | elementos idénticos ORT contra oc |
|---|---|---|---|---|---|
| layers.0.gdn.in_proj_qkv | 0.02578 | 0.001089 | 0.02578 | 0.001089 | 99.65 % |
| layers.5.mlp.down_proj | 0.01305 | 0.0005623 | 0.01305 | 0.0005623 | 99.88 % |
| lm_head | 0.009949 | 0.001371 | 0.009949 | 0.001371 | 99.88 % |

Conclusión: es el mismo esquema (RTN asimétrico, 4 bits, bloque 32, zp uint4) con el mismo error contra fp32. La falta de igualdad bit a bit viene de cómo cada implementación desempata el redondeo en ~0.1–0.35 % de los elementos, que quedan a un paso de cuantización. Se usa MatMulNBitsQuantizer de ORT 1.32.0 con esta configuración.
