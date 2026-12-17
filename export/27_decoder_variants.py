"""Paso 2.4c (diagnóstico, no cambia el paquete): variantes de cuantización del decoder.

  q4        : MatMulNBits de 4 bits, bloque 32, asimétrico (como onnx-community); ya construido en package/onnx
  q4_head8  : igual, pero lm_head en 8 bits
  q8        : todos los MatMul en 8 bits, bloque 32, asimétrico
Mismo protocolo que 26 (PyTorch fp32 como referencia, embeddings exactos, greedy de 32 tokens, 10 imágenes × 2 modos).
Escribe reports/27_decoder_variants.md.
"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
from onnxruntime.quantization.quant_utils import QuantFormat
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PKG_ONNX, REPORTS, WORK  # noqa: E402
from tinyomni_torch_ref import TorchRef  # noqa: E402

v26 = importlib.import_module("26_validate_decoder")
N = 32


def quantize(bits, exclude=(), out_name=""):
    out = WORK / "decoder_variants" / out_name / "decoder.onnx"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    m = onnx.load(str(WORK / "decoder_fp32" / "decoder.onnx"))
    algo = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=False, accuracy_level=None,
                                        quant_format=QuantFormat.QOperator, bits=bits)
    q = MatMulNBitsQuantizer(m, block_size=32, is_symmetric=False, accuracy_level=None, algo_config=algo,
                             nodes_to_exclude=list(exclude))
    q.process()
    qm = q.model.model
    if exclude and bits == 4:  # segunda pasada: lo excluido, a 8 bits
        algo8 = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=False, accuracy_level=None,
                                             quant_format=QuantFormat.QOperator, bits=8)
        q2 = MatMulNBitsQuantizer(qm, block_size=32, is_symmetric=False, accuracy_level=None, algo_config=algo8,
                                  nodes_to_include=list(exclude))
        q2.process()
        qm = q2.model.model
    onnx.save_model(qm, str(out), save_as_external_data=True, all_tensors_to_one_file=True,
                    location="decoder.onnx_data", size_threshold=1024)
    return out


def main():
    variants = {"q4": PKG_ONNX / "decoder.onnx",
                "q4_head8": quantize(4, ["/lm_head/MatMul"], "q4_head8"),
                "q8": quantize(8, (), "q8")}
    sizes = {k: sum(f.stat().st_size for f in p.parent.glob("decoder.onnx*")) / 1e6 for k, p in variants.items()}
    ref = TorchRef(llm_dtype=torch.float32)
    table = ref.model.model.get_input_embeddings().weight.detach().float().cpu().numpy()
    runners = {k: v26.DecOnly(p, lambda ids: table[ids], ref.eos) for k, p in variants.items()}
    cmp_dir = WORK / "preguntar_cmp"
    res = {k: {"eq32": 0, "top1": 0, "texts": []} for k in variants}
    n = 0
    for png in sorted(cmp_dir.glob("*.png")):
        img = Image.open(png).convert("RGB")
        pcm = np.load(cmp_dir / f"{png.stem}_pcm16k.npy")
        for mode, (text, pos) in v26.TEXT.items():
            p = ref.prepare(img, text, pcm if mode == "preguntar" else None, pos)
            pt, ptl = ref.greedy(p, N, return_first_logits=True)
            n += 1
            for k, r in runners.items():
                toks, fl = r.generate(p.inputs_embeds.cpu().numpy(), p.position_ids.cpu().numpy(), p.next_position, N)
                res[k]["eq32"] += toks == pt
                res[k]["top1"] += int(fl.argmax()) == int(ptl.argmax())
                res[k]["texts"].append((png.stem, mode, ref.decode(pt), ref.decode(toks)))
            print(png.stem, mode, {k: res[k]["eq32"] for k in res})
    lines = ["# 2.4c Variantes de cuantización del decoder (10 imágenes × 2 modos, greedy de 32 tokens, embeddings exactos)", "",
             "| Variante | decoder.onnx_data (MB) | 32 tokens idénticos a PyTorch fp32 | top-1 del primer paso igual |", "|---|---|---|---|"]
    for k in variants:
        lines.append(f"| {k} | {sizes[k]:.0f} | {res[k]['eq32']}/{n} | {res[k]['top1']}/{n} |")
    lines += ["", "## Textos distintos de PyTorch", ""]
    for k in variants:
        lines.append(f"### {k}")
        for img, mode, a, b in res[k]["texts"]:
            if a != b:
                lines.append(f"- {img}/{mode}: PT «{a}» → «{b}»")
        lines.append("")
    (REPORTS / "27_decoder_variants.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:7]))


if __name__ == "__main__":
    main()
