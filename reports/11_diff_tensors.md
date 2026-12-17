# 1.1 Diff de tensores: TinyOmni-ES-0.8B contra Qwen3.5-0.8B

- TinyOmni: `/home/ramses/Research/TinyOmni-ES-ONNX/third_party/TinyOmni-ES-0.8B/model.safetensors`
- Base: `/home/ramses/Research/MultimodalUnifiedEncoders/models/Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors`

| Grupo | Iguales | Distintos | max abs Δ |
|---|---|---|---|

Solo en TinyOmni (473): ['model.language_model.language_model.language_model.embed_tokens.weight', 'model.language_model.language_model.language_model.layers.0.input_layernorm.weight', 'model.language_model.language_model.language_model.layers.0.linear_attn.A_log', 'model.language_model.language_model.language_model.layers.0.linear_attn.conv1d.weight', 'model.language_model.language_model.language_model.layers.0.linear_attn.dt_bias', 'model.language_model.language_model.language_model.layers.0.linear_attn.in_proj_a.weight', 'model.language_model.language_model.language_model.layers.0.linear_attn.in_proj_b.weight', 'model.language_model.language_model.language_model.layers.0.linear_attn.in_proj_qkv.weight', 'model.language_model.language_model.language_model.layers.0.linear_attn.in_proj_z.weight', 'model.language_model.language_model.language_model.layers.0.linear_attn.norm.weight']
Solo en base (488): ['model.language_model.embed_tokens.weight', 'model.language_model.layers.0.input_layernorm.weight', 'model.language_model.layers.0.linear_attn.A_log', 'model.language_model.layers.0.linear_attn.conv1d.weight', 'model.language_model.layers.0.linear_attn.dt_bias', 'model.language_model.layers.0.linear_attn.in_proj_a.weight', 'model.language_model.layers.0.linear_attn.in_proj_b.weight', 'model.language_model.layers.0.linear_attn.in_proj_qkv.weight', 'model.language_model.layers.0.linear_attn.in_proj_z.weight', 'model.language_model.layers.0.linear_attn.norm.weight'] …
