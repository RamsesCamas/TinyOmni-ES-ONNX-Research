# 1.1b Verificación del checkpoint publicado

Adaptador: `/home/ramses/Research/MultimodalUnifiedEncoders/checkpoints/grpo_unified/final` (r=16, alpha=32, escala=2.0, objetivos=['in_proj_qkv', 'v_proj', 'up_proj', 'down_proj', 'in_proj_z', 'gate_proj', 'q_proj'])

| Grupo | Tensores | Idénticos a la base | Con LoRA | max abs(pub − (base + s·B@A)) | max (error / max abs LoRA Δ) |
|---|---|---|---|---|---|
| LLM.A_log | 18 | 18 | 0 | 0.000e+00 | 0.000e+00 |
| LLM.conv1d | 18 | 18 | 0 | 0.000e+00 | 0.000e+00 |
| LLM.down_proj | 24 | 0 | 24 | 2.765e-04 | 5.907e-01 |
| LLM.dt_bias | 18 | 18 | 0 | 0.000e+00 | 0.000e+00 |
| LLM.gate_proj | 24 | 0 | 24 | 5.075e-04 | 4.867e-01 |
| LLM.in_proj_a | 18 | 18 | 0 | 0.000e+00 | 0.000e+00 |
| LLM.in_proj_b | 18 | 18 | 0 | 0.000e+00 | 0.000e+00 |
| LLM.in_proj_qkv | 18 | 0 | 18 | 8.226e-04 | 4.758e-01 |
| LLM.in_proj_z | 18 | 0 | 18 | 4.881e-04 | 4.632e-01 |
| LLM.input_layernorm | 24 | 24 | 0 | 0.000e+00 | 0.000e+00 |
| LLM.k_norm | 6 | 6 | 0 | 0.000e+00 | 0.000e+00 |
| LLM.k_proj | 6 | 6 | 0 | 0.000e+00 | 0.000e+00 |
| LLM.norm | 19 | 1 | 0 | 0.000e+00 | 0.000e+00 |
| LLM.o_proj | 6 | 6 | 0 | 0.000e+00 | 0.000e+00 |
| LLM.out_proj | 18 | 18 | 0 | 0.000e+00 | 0.000e+00 |
| LLM.post_attention_layernorm | 24 | 24 | 0 | 0.000e+00 | 0.000e+00 |
| LLM.q_norm | 6 | 6 | 0 | 0.000e+00 | 0.000e+00 |
| LLM.q_proj | 6 | 0 | 6 | 4.945e-04 | 3.847e-01 |
| LLM.up_proj | 24 | 0 | 24 | 5.057e-04 | 2.968e-01 |
| LLM.v_proj | 6 | 0 | 6 | 4.296e-04 | 4.847e-01 |
| embed_tokens | 1 | 1 | 0 | 0.000e+00 | 0.000e+00 |
| visual | 153 | 153 | 0 | 0.000e+00 | 0.000e+00 |

Tensores LoRA sin pareja en el publicado: 0 []
Claves solo en la base tras remapear (15): ['mtp.fc.weight', 'mtp.layers.0.input_layernorm.weight', 'mtp.layers.0.mlp.down_proj.weight', 'mtp.layers.0.mlp.gate_proj.weight', 'mtp.layers.0.mlp.up_proj.weight', 'mtp.layers.0.post_attention_layernorm.weight'] …
