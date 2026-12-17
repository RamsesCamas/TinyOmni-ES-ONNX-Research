"""Paso 2.4: decoder.onnx de TinyOmni-ES.

1. Parte del decoder fp32 de onnx-community (misma partición y mismas E/S).
2. Mapea cada peso MatMul de ONNX (W^T) a su tensor de PyTorch y verifica que, en el grafo base, sea bit a
   bit igual a Qwen3.5-0.8B^T. Así se prueba el mapeo.
3. Reemplaza los tensores donde TinyOmni difiere de la base. Chequeo duro: deben ser exactamente los 120
   objetivos de la LoRA (q/v_proj, in_proj_qkv/z, gate/up/down_proj); si falta o sobra alguno, se detiene.
4. Inserta Slice(-1) en el eje de secuencia antes de lm_head: logits [B,1,V] (decisión 2 del PDF).
5. Guarda fp32 en work/decoder_fp32/. Los decoders q4/q8 de los paquetes los arma 40_assemble_variants.py.
"""
import re
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper, TensorProto
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OC_ONNX, PKG_ONNX, QWEN_BASE_LOCAL, REPORTS, WORK  # noqa: E402
import importlib  # noqa: E402

quantize_q4 = importlib.import_module("21_validate_quantizer").quantize_q4

BASE = QWEN_BASE_LOCAL / "model.safetensors-00001-of-00001.safetensors"
TINY = WORK / "tinyomni_fixed" / "model.safetensors"
LORA_TARGETS = ("q_proj", "v_proj", "in_proj_qkv", "in_proj_z", "gate_proj", "up_proj", "down_proj")


def torch_key(onnx_name: str) -> str | None:
    m = re.fullmatch(r"model\.layers\.(\d+)\.gdn\.(\w+)\.MatMul\.weight", onnx_name)
    if m:
        return f"model.language_model.layers.{m[1]}.linear_attn.{m[2]}.weight"
    m = re.fullmatch(r"model\.layers\.(\d+)\.attn\.(\w+)\.MatMul\.weight", onnx_name)
    if m:
        return f"model.language_model.layers.{m[1]}.self_attn.{m[2]}.weight"
    m = re.fullmatch(r"model\.layers\.(\d+)\.mlp\.(\w+)\.MatMul\.weight", onnx_name)
    if m:
        return f"model.language_model.layers.{m[1]}.mlp.{m[2]}.weight"
    if onnx_name == "lm_head.MatMul.weight":
        return "model.language_model.embed_tokens.weight"  # tie_word_embeddings
    return None


def ort_check(path):
    """onnx.checker no conoce los ops de ORT que usa el grafo de onnx-community (SimplifiedLayerNormalization en
    el dominio ai.onnx); la validación real es que ORT CPU cree la sesión."""
    import onnxruntime as ort
    ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def main():
    log = ["# 2.4 Construcción de decoder.onnx", ""]
    model = onnx.load(str(OC_ONNX / "decoder_model_merged.onnx"))
    g = model.graph
    fb, ft = safe_open(str(BASE), "pt"), safe_open(str(TINY), "pt")

    n_map, n_swap, swapped = 0, 0, []
    for init in g.initializer:
        k = torch_key(init.name)
        if k is None:
            continue
        n_map += 1
        cur = numpy_helper.to_array(init)
        b = fb.get_tensor(k).float().T.contiguous().numpy()
        if cur.shape != b.shape or not np.array_equal(cur, b):
            raise SystemExit(f"MAPEO FALLIDO: {init.name} no es igual a base[{k}]^T")
        t = ft.get_tensor(k)
        if torch.equal(t, fb.get_tensor(k)):
            continue
        new = t.float().T.contiguous().numpy()
        init.CopyFrom(numpy_helper.from_array(new, init.name))
        n_swap += 1
        swapped.append(k)

    expected = sorted(k for k in ft.keys() if k.startswith("model.language_model.layers.")
                      and any(f".{t}.weight" in k for t in LORA_TARGETS)
                      and not torch.equal(ft.get_tensor(k), fb.get_tensor(k)))
    log += [f"- Pesos MatMul mapeados y verificados bit a bit contra la base: {n_map}",
            f"- Reemplazados por TinyOmni: {n_swap}",
            f"- Objetivos LoRA que difieren de la base en el checkpoint: {len(expected)}"]
    if sorted(swapped) != expected or n_swap != 120:
        raise SystemExit(f"CHEQUEO DURO FALLIDO: reemplazados={n_swap}, esperados={len(expected)}")
    log.append("- Chequeo duro: el conjunto reemplazado coincide exactamente con los 120 objetivos LoRA ✔")

    # --- logits solo del último token ---
    lm = [n for n in g.node if "logits" in n.output]
    assert len(lm) == 1 and lm[0].op_type == "MatMul", lm
    lm = lm[0]
    x = lm.input[0]
    for name, val in (("last_tok_starts", [-1]), ("last_tok_ends", [np.iinfo(np.int64).max]), ("last_tok_axes", [1])):
        g.initializer.append(numpy_helper.from_array(np.array(val, dtype=np.int64), name))
    sl = helper.make_node("Slice", [x, "last_tok_starts", "last_tok_ends", "last_tok_axes"], [x + "/last_token"],
                          name="/lm_head/LastTokenSlice")
    idx = list(g.node).index(lm)
    g.node.insert(idx, sl)
    lm.input[0] = x + "/last_token"
    out = [o for o in g.output if o.name == "logits"][0]
    dims = out.type.tensor_type.shape.dim
    dims[1].ClearField("dim_param")
    dims[1].dim_value = 1
    log.append("- Insertado `Slice(starts=-1, axes=1)` antes de `/lm_head/MatMul`: logits `[batch, 1, 248320]`")

    fp32_dir = WORK / "decoder_fp32"
    fp32_dir.mkdir(parents=True, exist_ok=True)
    for f in fp32_dir.glob("decoder.onnx*"):
        f.unlink()
    onnx.save_model(model, str(fp32_dir / "decoder.onnx"), save_as_external_data=True, all_tensors_to_one_file=True,
                    location="decoder.onnx_data", size_threshold=1024)
    ort_check(fp32_dir / "decoder.onnx")
    log.append(f"- fp32: `{fp32_dir / 'decoder.onnx'}` (sesión de ORT CPU creada sin errores)")

    QDIR = WORK / "decoder_q4_22"  # solo para el reporte histórico; los paquetes finales los arma 40_assemble_variants.py
    q = quantize_q4(onnx.load(str(fp32_dir / "decoder.onnx")))
    QDIR.mkdir(parents=True, exist_ok=True)
    for f in QDIR.glob("decoder.onnx*"):
        f.unlink()
    onnx.save_model(q, str(QDIR / "decoder.onnx"), save_as_external_data=True, all_tensors_to_one_file=True,
                    location="decoder.onnx_data", size_threshold=1024)
    ort_check(QDIR / "decoder.onnx")
    sz = sum(f.stat().st_size for f in QDIR.glob("decoder.onnx*"))
    nb = sum(1 for n in q.graph.node if n.op_type == "MatMulNBits")
    log.append(f"- q4: `work/decoder_q4_22/decoder.onnx` (el de los paquetes lo regenera 40), {sz / 1e6:.1f} MB, {nb} MatMulNBits (sesión de ORT CPU creada sin errores)")
    print("\n".join(log))
    (REPORTS / "22_decoder.md").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
